"""Load the original Pi0.5 Lite bundle into SM110 block-scaled GEMMs."""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F

from flash_rt.frontends.torch import _pi05_fused_nvfp4_weights as fused
from flash_rt.frontends.torch._pi05_fused_lite_weights import wide_components
from flash_rt.models.pi05 import pipeline_rtx_fused_nvfp4 as P


class Product(NamedTuple):
    pairs: torch.Tensor
    scales: torch.Tensor
    unit: float

    @property
    def shape(self):
        return self.pairs.shape[0], 2 * self.pairs.shape[1]


def swizzle(scales):
    """SFA/SFB atom order for scale vectors of 16. All these shapes tile exactly."""
    n, blocks = scales.shape
    return scales.reshape(n // 128, 4, 32, blocks // 4, 4).permute(0, 3, 2, 1, 4).contiguous()


def repack(packed, n, k, device, *, gate_up=False):
    """Move the existing E2M1 codes and UE4M3 scales without requantizing."""
    data, unit = packed
    pairs, scales = wide_components(data.to(device), n, k)
    if gate_up:
        # Fitted products alternate eight gate rows and eight up rows.
        def interleave(x):
            return x.view(n // 16, 2, 8, -1).transpose(1, 2).reshape(n, -1)

        pairs, scales = interleave(pairs), interleave(scales)
    return Product(pairs.contiguous(), swizzle(scales), float(unit))


def quantize(weight, kernel, *, skip_rows=0):
    """The 17-point FP32 scale search, writing directly into Thor layout."""
    # Keep the QKV scale for layer 17 even though its Q projection is dead.
    n, k = weight.shape
    if skip_rows < 0 or skip_rows >= n or skip_rows % 128:
        raise ValueError("skip_rows must leave at least one full row tile")
    if n % 128 or k % 64 or weight.dtype != torch.float32 or not weight.is_cuda:
        raise ValueError(f"expected FP32 CUDA weight with N % 128 = K % 64 = 0, got {weight.shape}")
    unit = float(weight.abs().amax()) / 6 / 448
    weight = weight[skip_rows:].contiguous()
    n -= skip_rows
    pairs = torch.empty((n, k // 2), dtype=torch.uint8, device=weight.device)
    scales = torch.empty(n * k // 16, dtype=torch.uint8, device=weight.device)
    if not 0 < unit < float("inf"):
        raise ValueError("expected a finite, nonzero weight")
    kernel.launch(
        torch.cuda.current_stream().cuda_stream,
        grid=(n * k // 1024, 1, 1),
        input=weight.data_ptr(),
        pairs=pairs.data_ptr(),
        sf=scales.data_ptr(),
        unit=unit,
        k=k,
    )
    return Product(pairs, scales, unit)


class Weights:
    """Per-instance tensors. Projection shifts use the original FP32 matrices."""

    def __init__(self, checkpoint, grid, store, kernels):
        self.device = checkpoint.device
        self._quant = kernels["thor_weight"]
        self.store = store
        if store is not None:
            store.verify(checkpoint)
            self.directions = store.rows["direction"].to(self.device).contiguous()
            self.bias = store.rows["bias"]
        patch, bias, position = checkpoint.patches()
        self.patch = F.pad(patch.permute(0, 2, 3, 1).flatten(1), (0, 20)).T.contiguous().half()
        self.position = (position + bias).repeat(P.VIEWS, 1).contiguous()
        self.vision = [self._vision(checkpoint.vision_layer(i)) for i in range(P.V_LAYERS)]
        (self.final_norm, shift), (w, b) = checkpoint.vision_end()
        self.projection = self._product(w)
        self.projection_bias = w @ shift + b
        self.table = checkpoint.token_table().contiguous()
        self.vocabulary = len(self.table)
        self.language = [self._language(checkpoint.language_layer(i), i) for i in range(P.LAYERS)]
        self._expert(checkpoint, grid)

    def _product(self, x):
        return quantize(x, self._quant)

    def _vision(self, layer):
        (gamma, shift), (gamma2, shift2) = layer["norm1"], layer["norm2"]
        qkv = torch.cat([layer[c][0] for c in "qkv"])
        bias = torch.cat([layer[c][1] for c in "qkv"])
        up, b = layer["up"]
        pad = P.V_FFN - len(b)
        return dict(
            norm=gamma,
            qkv=self._product(qkv),
            shift=qkv @ shift + bias,
            o=self._product(layer["o"][0]),
            o_bias=layer["o"][1],
            norm2=gamma2,
            up=self._product(F.pad(up, (0, 0, 0, pad))),
            up_bias=F.pad(up @ shift2 + b, (0, pad)),
            down=self._product(F.pad(layer["down"][0], (0, pad))),
            down_bias=layer["down"][1],
        )

    def _language(self, layer, index):
        packed = None
        if self.store is not None:
            packed = self.store.compact(index)
            layer = (
                self.store.attention_layer(layer, index)
                if packed is not None
                else self.store.language_layer(layer, index, packed=True)
            )
        qkv = torch.cat([layer[c] for c in "qkv"])
        if index == P.LAYERS - 1:
            return dict(norm=layer["norm1"], qkv=quantize(qkv, self._quant, skip_rows=P.L_WIDTH))
        result = dict(norm=layer["norm1"], qkv=self._product(qkv))
        width = self.store.channels[index] if self.store is not None else P.L_FFN
        if packed is not None:
            up = repack(packed[0], 2 * width, P.L_WIDTH, self.device, gate_up=True)
            down = packed[1]
        else:
            up = self._product(torch.stack((layer["gate"], layer["up"]), dim=1).flatten(0, 1))
            down = layer["down"]
        if isinstance(down, tuple):
            down = repack(down, P.L_WIDTH, width, self.device)
        else:
            down = self._product(down)
        return dict(result, norm2=layer["norm2"], o=self._product(layer["o"]), up=up, down=down)

    def _expert(self, checkpoint, grid):
        ends = checkpoint.expert_ends()
        styles = fused._timesteps(ends, grid, self.device)
        enc, self.enc_bias = ends["action_in_proj"]
        self.encode = enc.T.contiguous()
        dec, bias = ends["action_out_proj"]
        self.decode = dec.bfloat16().contiguous()
        self.steps = []
        for t, (_, dt) in zip(styles, grid):
            scale, shift, _ = F.linear(t, *ends["style"]).chunk(3)
            self.steps.append(dict(dt=dt, layers=[], norm=1 + scale, bias=fused._exact(dec, shift, bias)))
        self.expert = []
        for i in range(P.LAYERS):
            layer = checkpoint.expert_layer(i)
            qkv = torch.cat([layer[c] for c in "qkv"])
            up = torch.cat([layer["gate"], layer["up"]])
            self.expert.append(
                dict(
                    qkv=self._product(qkv),
                    o=self._product(layer["o"]),
                    up=self._product(up),
                    down=self._product(layer["down"]),
                )
            )
            for t, step in zip(styles, self.steps):
                scale1, shift1, gate1 = F.linear(t, *layer["style1"]).chunk(3)
                scale2, shift2, gate2 = F.linear(t, *layer["style2"]).chunk(3)
                step["layers"].append(
                    dict(
                        norm=(1 + scale1) * (fused.EXPERT_GAIN if i == 0 else 1.0),
                        qkv_shift=fused._exact(qkv, shift1),
                        gate=gate1,
                        norm2=1 + scale2,
                        up_shift=fused._exact(up, shift2),
                        gate2=gate2,
                    )
                )

    def arguments(self, gains):
        self.gains = gains
        return self


def prompt_tables(layout, device):
    cos, sin = fused.rope(layout.full_rows + P.HORIZON, 0, device)
    return {"rope": torch.stack((cos, sin), -1).contiguous()}
