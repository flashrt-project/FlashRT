"""SM110 Pi0.5 graph, using Thor's native block-scaled CUTLASS products.

The input copy, row choice, graph switch, readout and return value are
shared with SM120. A captured chain handles each of the four stretches
of work (prefix plus first evaluation, and three possible continuations).
All prompt lengths of a model reuse the same scratch buffers.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import NamedTuple

from flash_rt.models.pi05 import pipeline_rtx_fused_nvfp4 as P
from flash_rt.models.pi05.pipeline_rtx_fused_lite import KEEP, SCORE_LAYER

BUILD = ("-DGPU_ARCH=110 -DFLASHRT_ENABLE_PI05_THOR=ON "
         "-DFLASHRT_ENABLE_PI05_THOR_LITE=ON")
_KERNELS = {
    "copy", "actions_to_host", "lite_row_choice", "thor_weight", "thor_patches", "thor_residual",
    "thor_scores", "thor_gather", "thor_vision_qkv", "thor_quant", "thor_activation", "thor_qkv",
    "thor_encode", "thor_gate", "thor_decode", "thor_attention", "thor_merge",
}
EXPERT_GAIN = 16.0


def load_kernels():
    from flash_rt import flash_rt_kernels as fvk
    from flash_rt.runtime.kernel_launch import load_kernel

    entries = getattr(fvk, "pi05_thor_lite_kernels", lambda: {})()
    missing = _KERNELS - entries.keys()
    if missing:
        raise RuntimeError(f"rebuild flash_rt_kernels with {BUILD}, missing {sorted(missing)}")
    kernels = {}
    for name in _KERNELS:
        parameters, threads = entries[name]
        grid = ((P.INPUT_BYTES + 4095) // 4096, 1, 1) if name == "copy" else (1, 1, 1)
        kernels[name] = load_kernel(
            name, parameters, threads, handle=fvk.pi05_thor_lite_kernel_handle, grid=grid, block=threads,
            shared_bytes=2048 if name == "lite_row_choice" else 0,
        )
    return kernels


class Layout(NamedTuple):
    tokens: int
    images: int

    @property
    def rows(self):
        return self.images + self.tokens

    @property
    def full_rows(self):
        return P.IMAGE_TOKENS + self.tokens


def _buffers(images):
    rows = images + P.MAX_TOKENS
    m = max(rows, P.IMAGE_TOKENS)
    return {
        "inputs": P.INPUT_BYTES, "patches": P.IMAGE_TOKENS * 608 * 2,
        "residual": m * P.L_WIDTH * 2, "inv": m * 4,
        "pairs": m * P.V_FFN // 2, "sf": ((m + 127) // 128 * 128) * P.V_FFN // 16,
        "hidden": rows * P.L_FFN // 2, "hidden_sf": ((rows + 127) // 128 * 128) * P.L_FFN // 16,
        "product": m * P.V_FFN * 2, "context": m * P.L_WIDTH * 2,
        "scores": P.IMAGE_TOKENS * 4, "kept": (rows + 15) // 16 * 16 * 4,
        "selected": images * P.V_WIDTH // 2, "selected_sf": images * P.V_WIDTH // 16,
        "selected_inv": images * 4,
        "keys": P.LAYERS * (rows + P.HORIZON) * P.HEAD * 2,
        "values": P.LAYERS * (rows + P.HORIZON) * P.HEAD * 2,
        "logits": rows * P.HEADS * (rows + P.HORIZON) * 2,
        "stats": ((rows + P.HORIZON + 63) // 64) * 80 * 8,
        "a_x": P.NOISE_BYTES, "a_residual": P.HORIZON * P.A_WIDTH * 4, "a_end_stats": P.HORIZON * 128,
    }


class Pipeline:
    def __init__(self, use_fa4):
        import torch
        from flash_rt import flash_rt_kernels as fvk
        try:
            from flash_rt import flash_rt_pi05_thor as ops
        except ImportError as exc:
            raise RuntimeError(f"build flash_rt_pi05_thor with {BUILD}") from exc

        if not all(hasattr(ops, name) for name in ("pi05_lite_geglu", "pi05_lite_expert_gemm")):
            raise RuntimeError(f"rebuild flash_rt_pi05_thor with {BUILD}")
        self.images = sum(KEEP)
        self.BUFFERS = _buffers(self.images)
        self.use_fa4 = use_fa4
        self.fvk, self.ops, self.ctx = fvk, ops, fvk.FvkContext()
        self.capture = torch.cuda.Stream()
        if use_fa4:
            from flash_rt.hardware.thor import fa4_backend
            if not fa4_backend.is_available():
                raise RuntimeError(f"Pi0.5 Lite requested Thor FA4: {fa4_backend.status()}")
        else:
            default = Path(fvk.__file__).with_name("libfmha_fp16_strided.so")
            path = os.environ.get("FLASHRT_FMHA_LIBRARY") or str(default)
            if not Path(path).is_file() or fvk.load_fmha_strided_library(path) != 0:
                raise RuntimeError(f"build fmha_fp16_strided for Thor or set FLASHRT_FMHA_LIBRARY (tried {path})")

    load_kernels = staticmethod(load_kernels)

    def Layout(self, tokens):
        if not 1 <= tokens <= P.MAX_TOKENS:
            raise ValueError("expected 1 to 200 Pi0.5 prompt tokens")
        return Layout(tokens, self.images)

    def policy(self, graph, kernels, b, w, prompt, layout, *, host, adaptive, state):
        import torch

        chain = _Chain(self, kernels, b, w, prompt, layout, adaptive=adaptive is not None)
        stream = self.capture.cuda_stream
        # Resolve cuBLAS, FMHA and any first-use GEMM state outside capture.
        # Inputs are zero-initialized, then always overwritten by the host copy.
        torch.cuda.synchronize()
        with torch.cuda.stream(self.capture):
            chain.first(stream)
            self.capture.synchronize()
            ready = graph.add(kernels["copy"], count=P.INPUT_BYTES // 16, input=host["inputs"], output=b["inputs"])
            first = graph.add_captured(chain.first, stream=stream, after=[ready])
            if adaptive is None:
                graph.add(kernels["actions_to_host"], after=[first], count=P.NOISE_BYTES // 16,
                          input=b["a_x"], output=host["actions"], done=host["done"])
                return

            def continuation(code, body):
                return body.add_captured(lambda s: chain.tail(code), stream=stream)

            adaptive.branch(graph, kernels, b, host, first, state, continuation)


def _ptr(t):
    return 0 if t is None else t.data_ptr()


class _Chain:
    """Record native launches in stream order. Only device addresses enter a replay."""

    def __init__(self, pipeline, kernels, b, w, prompt, layout, *, adaptive=False, stream=None):
        from flash_rt.hardware.thor.attn_backend import ThorFlashAttnBackend, make_pi05_attention_spec

        self.pipe, self.kernels, self.b, self.w = pipeline, kernels, b, w
        self.layout, self.rope = layout, prompt["rope"]
        self.stream = pipeline.capture.cuda_stream if stream is None else stream
        self.adaptive = adaptive
        self.stride = (layout.rows + P.HORIZON) * P.HEAD * 2
        if not pipeline.use_fa4:
            return
        slots = dict(Q_O=b["context"], Kc=b["keys"], Vc=b["values"], logits=b["logits"],
                     layer_stride=self.stride, scale=P.HEAD ** -0.5)
        self.attn = ThorFlashAttnBackend(
            make_pi05_attention_spec(num_views=P.VIEWS, enc_seq_max=layout.rows), pipeline.ctx,
            siglip_slots=dict(qkv=b["product"], O=b["context"], D=P.V_WIDTH),
            encoder_slots=slots, decoder_slots=slots, use_fa4=pipeline.use_fa4,
        )

    def launch(self, name, m, *, y=1, early=False, **kwargs):
        self.kernels[name].launch(self.stream, grid=(m, y, 1), early_start=early, **kwargs)

    def gemm(self, weight, m, gain, *, source="pairs"):
        b = self.b
        n, k = weight.shape
        a, sf = b[source], b["sf" if source == "pairs" else source + "_sf"]
        operands = (a, sf, weight.pairs.data_ptr(), weight.scales.data_ptr(), b["product"])
        if m == P.HORIZON:
            # The expert overlaps weight prefetch with the preceding activation.
            # This does not change the preset's process-wide launch switch.
            rc = self.pipe.ops.pi05_lite_expert_gemm(*operands, n, k, weight.unit / gain, self.stream)
        else:
            # Variant 49 swaps operands in a 2-SM GEMM. Tiles 4 and 7
            # cover the narrower outputs.
            if k == 1152:
                variant = 4 if n == 1152 else 49
            else:
                variant = 49 if k == 2048 or m > 512 else 7
            rc = self.pipe.ops.pi05_cutlass_fp4_gemm_variant(
                variant, *operands, m, n, k, weight.unit / gain, 0.0, self.stream,
            )
        if rc:
            raise RuntimeError(f"Thor NVFP4 GEMM (M={m}, N={n}, K={k}) failed rc={rc}")

    def geglu(self, weight, m, gains):
        b = self.b
        n, k = weight.shape
        rc = self.pipe.ops.pi05_lite_geglu(
            b["pairs"], b["sf"], weight.pairs.data_ptr(), weight.scales.data_ptr(),
            b["product"], b["hidden"], b["hidden_sf"], m, n, k, weight.unit / gains["up"],
            b["inv"], gains["down"], self.stream,
        )
        if rc:
            raise RuntimeError(f"Thor GeGLU (M={m}, N={n}, K={k}) failed rc={rc}")

    def residual(self, m, norm, gain, bias=None, *, add=True, patch=False, projection=0):
        b = self.b
        self.launch("thor_residual", m, input=b["product"], bias=_ptr(bias), norm=_ptr(norm),
                    residual=b["residual"], output=b["pairs"], sf=b["sf"], inv=b["inv"], gain=gain,
                    k=norm.numel(), add=int(add), bias_stride=P.V_WIDTH if patch else 0,
                    projection_inv=projection, table=_ptr(self.w.table) if projection else 0,
                    tokens=b["inputs"] + P.TOKENS_AT, image_rows=self.layout.images)

    def quant(self, m, k, gain):
        b = self.b
        self.launch("thor_quant", m, input=b["context"], output=b["pairs"], sf=b["sf"], k=k, gain=gain)

    def activation(self, m, k, gain, *, gated=True, shift=None):
        b = self.b
        self.launch("thor_activation", (k + 1023) // 1024, y=m, early=gated, input=b["product"], shift=_ptr(shift),
                    inv=b["inv"], output=b["pairs"], sf=b["sf"], gain=gain, k=k, gated=int(gated))

    def vision(self, *, stop=None):
        b, w, layout = self.b, self.w, self.layout
        m, d = P.IMAGE_TOKENS, P.V_WIDTH
        gains = w.gains["vision"]
        self.launch("thor_patches", m, input=b["inputs"], patches=b["patches"], pitch=P.TOKENS_AT // P.VIEWS)
        self.pipe.fvk.gmm_fp16(self.pipe.ctx, b["patches"], _ptr(w.patch), b["product"], m, d, 608, 0., self.stream)
        self.residual(m, w.vision[0]["norm"], gains[0]["qkv"], w.position, add=False, patch=True)
        for i, (layer, g) in enumerate(zip(w.vision, gains)):
            if i == stop:  # Offline fitting reads the residual entering this layer.
                return
            if w.store is not None and i == SCORE_LAYER:
                self.launch("thor_scores", m, residual=b["residual"], directions=_ptr(w.directions),
                            inv=b["inv"], scores=b["scores"])
                self.launch("lite_row_choice", 1, scores=b["scores"], kept=b["kept"], keep_first=KEEP[0],
                            keep_second=KEEP[1], bias=w.bias, words=layout.tokens)
            self.gemm(layer["qkv"], m, g["qkv"])
            self.launch("thor_vision_qkv", m * 3 * d // 1024, qkv=b["product"], inv=b["inv"],
                        shift=_ptr(layer["shift"]))
            if self.pipe.use_fa4:
                self.attn.run("siglip", i, q_seq=256, stream=self.stream)
            else:
                q = b["product"]
                rc = self.pipe.fvk.fmha_strided_full(q, q + d * 2, q + d * 4, b["context"],
                                                     2, 256, 256, 16, 16, 72, 3 * d, 3 * d, self.stream)
                if rc:
                    raise RuntimeError(f"Thor SigLIP attention layer {i} failed rc={rc}")
            self.quant(m, d, g["o"])
            self.gemm(layer["o"], m, g["o"])
            self.residual(m, layer["norm2"], g["up"], layer["o_bias"])
            self.gemm(layer["up"], m, g["up"])
            self.activation(m, P.V_FFN, g["down"], gated=False, shift=layer["up_bias"])
            self.gemm(layer["down"], m, g["down"])
            if i + 1 < P.V_LAYERS:
                norm, gain = w.vision[i + 1]["norm"], gains[i + 1]["qkv"]
            else:
                norm, gain = w.final_norm, w.gains["vision_end"]
            self.residual(m, norm, gain, layer["down_bias"])
        selected = w.store is not None
        if selected:
            self.launch("thor_gather", layout.images, kept=b["kept"], input=b["pairs"], sf=b["sf"], inv=b["inv"],
                        output=b["selected"], scales=b["selected_sf"], out_inv=b["selected_inv"])
        self.gemm(w.projection, layout.images, w.gains["vision_end"], source="selected" if selected else "pairs")
        self.residual(layout.rows, w.language[0]["norm"], w.gains["language"][0]["qkv"], w.projection_bias,
                      add=False, projection=b["selected_inv" if selected else "inv"])

    def attention(self, layer, *, shift=None, last=False):
        b, layout = self.b, self.layout
        expert = shift is not None
        m = P.HORIZON if expert else layout.rows
        pos = layout.full_rows if expert else 0
        kv_offset = layer * self.stride + (layout.rows * P.HEAD * 2 if expert else 0)
        self.launch("thor_qkv", m, y=5 if expert else 1, early=expert, input=b["product"], inv=b["inv"], shift=_ptr(shift),
                    rope=self.rope + pos * P.HEAD * 4,
                    kept=b["kept"] if not expert and self.w.store is not None else 0,
                    query=b["context"], key=b["keys"] + kv_offset, value=b["values"] + kv_offset,
                    kv_only=int(last))
        if last:
            return
        if expert:
            length = layout.rows + P.HORIZON
            parts = (length + 63) // 64
            offset = layer * self.stride
            self.launch("thor_attention", parts, y=5, early=True, query=b["context"], key=b["keys"] + offset,
                        value=b["values"] + offset, length=length, partial=b["logits"], stats=b["stats"])
            self.launch("thor_merge", 80, early=True, partial=b["logits"], stats=b["stats"], parts=parts,
                        gain=EXPERT_GAIN, output=b["pairs"], sf=b["sf"])
        elif self.pipe.use_fa4:
            self.attn.run("encoder", layer, q_seq=m, kv_seq=m, stream=self.stream)
        else:
            # Half2 softmax needs an even pitch. Pad the logits only:
            # duplicating a token would change attention and expert positions.
            offset = layer * self.stride
            self.pipe.fvk.attention_qkv_fp16_padded(
                self.pipe.ctx, b["context"], b["keys"] + offset, b["values"] + offset,
                b["logits"], b["context"], m, m,
                P.HEADS, P.HEAD, P.HEAD ** -0.5, self.stream,
            )

    def language_attention(self, i):
        layer, m, g = self.w.language[i], self.layout.rows, self.w.gains["language"][i]
        last = i + 1 == P.LAYERS
        self.gemm(layer["qkv"], m, g["qkv"])
        self.attention(i, last=last)
        if not last:
            self.quant(m, P.L_WIDTH, g["o"])
            self.gemm(layer["o"], m, g["o"])
            self.residual(m, layer["norm2"], g["up"])

    def language_down(self, i):
        w, m = self.w, self.layout.rows
        gains = w.gains["language"]
        self.gemm(w.language[i]["down"], m, gains[i]["down"], source="hidden")
        self.residual(m, w.language[i + 1]["norm"], gains[i + 1]["qkv"])

    def language(self):
        for i, layer in enumerate(self.w.language):
            self.language_attention(i)
            if i + 1 < P.LAYERS:
                self.geglu(layer["up"], self.layout.rows, self.w.gains["language"][i])
                self.language_down(i)

    def gate(self, weight, norm):
        b = self.b
        self.launch("thor_gate", P.HORIZON, early=True, input=b["product"], gate=_ptr(weight), residual=b["a_residual"],
                    norm=_ptr(norm), output=b["pairs"], sf=b["sf"], inv=b["inv"],
                    stats=b["a_end_stats"] if norm is None else 0)

    def expert(self, step):
        w, b, m = self.w, self.b, P.HORIZON
        styles = w.steps[step]["layers"]
        self.launch("thor_encode", m, early=True, x=b["a_x"] if step else b["inputs"] + P.NOISE_AT,
                    weight=_ptr(w.encode), bias=_ptr(w.enc_bias), residual=b["a_residual"],
                    norm=_ptr(styles[0]["norm"]), output=b["pairs"], sf=b["sf"], inv=b["inv"])
        for i, (layer, style) in enumerate(zip(w.expert, styles)):
            self.gemm(layer["qkv"], m, EXPERT_GAIN if i == 0 else 1)
            self.attention(i, shift=style["qkv_shift"])
            self.gemm(layer["o"], m, EXPERT_GAIN)
            self.gate(style["gate"], style["norm2"])
            self.gemm(layer["up"], m, 1)
            self.activation(m, P.A_FFN, EXPERT_GAIN, shift=style["up_shift"])
            self.gemm(layer["down"], m, EXPERT_GAIN)
            self.gate(style["gate2"], styles[i + 1]["norm"] if i + 1 < P.LAYERS else None)

    def decode(self, step, dt):
        b, w = self.b, self.w
        style = w.steps[step]
        self.launch("thor_decode", 4, y=P.HORIZON, early=True, base=b["a_x"] if step else b["inputs"] + P.NOISE_AT,
                    x=b["a_x"], residual=b["a_residual"], inv=b["inv"], norm=_ptr(style["norm"]),
                    weight=_ptr(w.decode), bias=_ptr(style["bias"]), dt=dt)

    def first(self, stream):
        self.vision()
        self.language()
        self.expert(0)
        if self.adaptive:
            self.decode(0, -1.)
        else:
            for i, step in enumerate(self.w.steps):
                if i:
                    self.expert(i)
                self.decode(i, step["dt"])

    def tail(self, code):
        ticks = (*map(int, code), 10)
        for i, j in zip(ticks, ticks[1:]):
            if i:
                self.expert(i)
            self.decode(i, (i - j) / 10)
