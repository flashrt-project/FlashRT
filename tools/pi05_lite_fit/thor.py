"""Offline fitting on the same SM110 operands that the deployment graph uses."""

from __future__ import annotations

import numpy as np
import torch

from flash_rt.frontends.torch import _pi05_fused_lite_weights as lite
from flash_rt.frontends.torch import _pi05_thor_lite_weights as thor
from flash_rt.frontends.torch.pi05_rtx_fused_nvfp4 import _FusedFrontend
from flash_rt.frontends.torch.pi05_thor_lite import Pi05TorchFrontendThorLite
from flash_rt.models.pi05 import pipeline_rtx_fused_nvfp4 as P
from flash_rt.models.pi05 import pipeline_thor_lite as T
from flash_rt.runtime.kernel_graph import KernelGraph


class FitFrontend(Pi05TorchFrontendThorLite):
    """A compact prefix with fixed schedules, only for fitting the two readouts."""

    def __init__(self, checkpoint, store, use_fa4):
        self.use_fa4 = use_fa4
        _FusedFrontend.__init__(self, checkpoint, lite_store=store)


class _VisionFrontend(Pi05TorchFrontendThorLite):
    """Offline selector features: vision tower and projection without a fitted store."""

    def __init__(self, checkpoint, use_fa4):
        self.use_fa4 = use_fa4
        _FusedFrontend.__init__(self, checkpoint)


def _pointers(tensors):
    return {k: v.data_ptr() for k, v in tensors.items()}


def _images(data, pictures):
    for offset, image in zip(P._OFFSETS, pictures):
        data[offset : offset + P.PICTURE_BYTES].copy_(image.flatten())


@torch.no_grad()
def features(checkpoint, fixture, images, indices, prompt, use_fa4):
    """Record both camera residuals immediately before SigLIP layer 24."""
    model = _VisionFrontend(checkpoint, use_fa4)
    model.set_prompt(prompt)
    with np.load(fixture, allow_pickle=False) as f:
        model.calibrate([{"image": f[f"img_{i}"], "wrist_image": f[f"wrist_{i}"]} for i in range(int(f["n"]))])
    pipe, b = model._pipeline, model._buffers
    layout = pipe.Layout(model.current_prompt_len)
    tables = thor.prompt_tables(layout, model.device)
    chain = T._Chain(pipe, model._kernels, _pointers(b), model._weights, _pointers(tables), layout)
    graph = KernelGraph()
    torch.cuda.synchronize()
    with torch.cuda.stream(pipe.capture):
        graph.add_captured(lambda s: chain.vision(stop=T.SCORE_LAYER), stream=chain.stream)
        graph.build()
    stream = torch.cuda.current_stream().cuda_stream
    x = torch.empty(len(indices), 512, 1152, dtype=torch.float32, device=model.device)
    for j, i in enumerate(indices):
        _images(b["inputs"], torch.from_numpy(images[i]))
        graph.launch(stream)
        residual = b["residual"].view(torch.half)[: 512 * 1152].view(512, 1152)
        x[j] = residual * b["inv"].view(torch.float32)[:512, None]
    if not torch.isfinite(x).all() or (x.square().mean(-1) - 1).abs().max().item() > 0.005:
        raise ValueError("unexpected RMS or nonfinite Thor V24 activations")
    return x.view(-1, 2, 256, 1152)


class _Prefix(thor.Weights):
    """The current layer receives a new Gate/Up and Down for each candidate."""

    def _expert(self, checkpoint, grid):
        pass

    def _language(self, layer, index):
        layer = self.store.attention_layer(layer, index)
        if index == P.LAYERS - 1:  # Only the next RMS weight is needed after FFN 16.
            return dict(norm=layer["norm1"])
        return dict(
            norm=layer["norm1"],
            norm2=layer["norm2"],
            o=self._product(layer["o"]),
            qkv=self._product(torch.cat([layer[c] for c in "qkv"])),
        )


def _hidden(workspace, rows, k, ids):
    """Gather only sampled activation rows before expanding the FP4 pairs."""
    pairs = workspace["hidden"][: rows * k // 2].view(rows, k // 2)[ids]
    count = ((rows + 127) // 128) * 128 * k // 16
    blocks = workspace["hidden_sf"][:count].view(-1, k // 64, 32, 4, 4)
    scales = blocks[ids // 128, :, ids % 32, ids // 32 % 4, :].reshape(len(ids), k // 16)
    return lite._decode(pairs, scales)


class ThorReplay:
    """Per-frame residual, packed input and selected positions. The larger
    FFN outputs, attention buffers and candidate scratch are shared.
    """

    persistent = ("residual", "inv", "pairs", "sf", "kept")

    def __init__(self, checkpoint, store, frames, fit, held, options, row_weights):
        self.fit, self.held, self.device = fit, held, checkpoint.device
        if options.max_rows < len(frames):
            raise ValueError("--max-rows should allow at least one row per frame")
        self.pipe = T.Pipeline(options.use_fa4)
        self.kernels = self.pipe.load_kernels()
        self.prefix = _Prefix(checkpoint, (), store, self.kernels)
        chosen = [(frames[i]["pictures"], frames[i]["ids"]) for i in fit[: options.gain_frames]]
        self.gains = lite.measure(checkpoint, chosen, store)
        self.prefix.arguments(self.gains)
        self.workspace = {
            name: torch.zeros(size, dtype=torch.uint8, device=self.device) for name, size in self.pipe.BUFFERS.items()
        }
        self.tables, self.states, self.counts = {}, [], []
        generator = torch.Generator().manual_seed(options.seed)
        data = self.workspace["inputs"]
        for frame in frames:
            ids = frame["ids"]
            if int(ids.long().max()) >= self.prefix.vocabulary:
                raise ValueError("prompt id exceeds vocabulary")
            layout = self.pipe.Layout(len(ids))
            if layout not in self.tables:
                self.tables[layout] = thor.prompt_tables(layout, self.device)
            _images(data, frame["pictures"])
            data[P.TOKENS_AT : P.TOKENS_AT + 4 * len(ids)].view(torch.int32).copy_(ids.int())
            own = {k: torch.zeros_like(self.workspace[k]) for k in self.persistent}
            chain = self._chain(layout, own)
            chain.vision()
            kept = own["kept"].view(torch.int32)[: layout.rows]
            sample = torch.randperm(layout.rows, generator=generator)[: options.max_rows // len(frames)]
            sample = sample.sort().values.to(self.device)
            importance = row_weights(frame, kept, layout.rows, self.device)[sample]
            self.states.append((own, chain, sample, importance))
            self.counts.append(len(sample))

    def _chain(self, layout, own):
        return T._Chain(
            self.pipe,
            self.kernels,
            _pointers({**self.workspace, **own}),
            self.prefix,
            _pointers(self.tables[layout]),
            layout,
            stream=torch.cuda.current_stream().cuda_stream,
        )

    def _up(self, index, layer, kept=None):
        gate, up = layer["gate"], layer["up"]
        if kept is not None:
            gate, up = gate.index_select(0, kept), up.index_select(0, kept)
        self.prefix.language[index]["up"] = self.prefix._product(torch.stack((gate, up), 1).flatten(0, 1))

    def _down(self, index, packed, unit):
        k = self.prefix.language[index]["up"].shape[0] // 2
        self.prefix.language[index]["down"] = thor.repack((packed, unit), P.L_WIDTH, k, self.device)

    def _ffn(self, index, sample, stage, *, output=False, down=False, shadow=False):
        own, chain, ids, _ = self.states[sample]
        layout, layer = chain.layout, self.prefix.language[index]
        if shadow:
            # Candidate evaluation must leave each frame's next input untouched.
            for k in self.persistent:
                self.workspace[k].copy_(own[k])
            own = self.workspace
            chain = self._chain(layout, {})
        if output:
            chain.language_attention(index)
        if layer["up"].shape[0] != 2 * lite.STAGES[stage][index]:
            raise ValueError("wrong FFN width for Thor replay stage")
        chain.geglu(layer["up"], layout.rows, self.gains["language"][index])
        if down:
            chain.language_down(index)
        return own["residual"].view(torch.half).view(-1, P.L_WIDTH), ids, layout.rows

    def hidden(self, index, samples, *, stage, output=False):
        values, inputs = [], []
        for j in samples:
            x, ids, rows = self._ffn(index, j, stage, output=output)
            values.append(_hidden(self.workspace, rows, lite.STAGES[stage][index], ids))
            if output:
                inputs.append(x[ids].float())
        h = torch.cat(values).div_(self.gains["language"][index]["down"])
        return h, torch.cat(inputs) if output else None

    def ff_result(self, index, samples, stage):
        out = []
        for j in samples:
            x, ids, _ = self._ffn(index, j, stage, down=True, shadow=True)
            out.append(x[ids].float())
        return torch.cat(out)
