"""The MolmoAct2 frontend as LeRobot drives it.

The native frontend takes three camera frames, a state and a task, and returns robot actions. LeRobot's processor has
tokenised the prompt (the state is in it) and cut the pictures into patches before the policy is called, and
un-normalises afterwards: :class:`HostMolmoAct2Mixin` takes the token ids, the patches and the noise and gives back the
flow's sample. One pipeline, made for the longest prompt, serves every prompt; a graph is captured for each layout (the
prompt's length and where the pictures sit in it).

Four things LeRobot's model does and the native pipeline does not are done here:

- two cameras: the native modules have three written in, so this module works on a copy of them with two;
- a token of a picture sees every token of both pictures, also those behind it (``token_type_ids``); the native
  prefill is causal throughout. The attention of the text layers is put together from blocks here, in 16 bits;
- the flow does not see the prompt's end tokens (``action_mode`` "both");
- the image projector's activation is SiLU, as the checkpoints' ``adapter_config`` says; the native one is GELU.

The class reads the native frontend's and pipeline's internals (the buffers in ``bufs``, the stages of
``run_pipeline``, the kernels it launches), so a change there is followed here.
"""

from __future__ import annotations

import collections
import contextlib
import functools
import hashlib
import importlib.util
import json
import os
import pathlib
import tempfile
import types

import numpy as np
import torch

from flash_rt.core.cuda_buffer import CudaBuffer
from flash_rt.models.molmoact2 import action_mk
from flash_rt.models.molmoact2 import pipeline_rtx as P

CAMERAS = 2
PICTURE = P.POOL_TOKENS + 2     # a picture in the prompt: its patches between a start and an end token
PROMPT_MAX = 704                # the longest context the flow's kernel reads; it takes no shorter row stride either
ACTIONS_MAX = 32                # the action rows of the flow's kernel
STEPS_MAX = 23                  # the denoising steps the native table of activation scales has room for
LAYOUTS_MAX = 16                # prompt layouts whose graph is kept


class _Kernels:
    """The model's kernel module as this pipeline launches it."""

    def __init__(self, module, pipeline):
        self._module, self._pipeline = module, pipeline

    def __getattr__(self, name):
        return getattr(self._module, name)

    def fmha_fp8_causal_gqa_q64_nhd_d128_fp4out(self, q, k, v, out, out_sf, *shape_and_stream) -> int:
        """The text attention of the calibrated tiers."""
        self._pipeline.attend_quantized(out, out_sf, shape_and_stream[-1])
        return 0

    def gelu_inplace(self, x, n, stream=0) -> None:
        fvk = self._module
        activation = fvk.silu_bf16 if x == self._pipeline.bufs["proj1"].ptr.value else fvk.gelu_inplace
        activation(x, n, stream=stream)

    def nvfp4_gelu_mul_quant(self, gate, up, out, out_sf, one, rows, cols, stream) -> int:
        """Only the image projector calls it."""
        fvk = self._module
        return fvk.silu_mul_to_nvfp4_swizzled_bf16(gate, up, out, out_sf, rows, cols, stream)


class HostPipelineMixin:
    """The native pipeline on what the host writes into its buffers, for the layout :meth:`lay_out` was given last."""

    def __init__(self, gemm, fvk, fa2, weights, **kwargs):
        super().__init__(gemm, _Kernels(fvk, self), fa2, weights, **kwargs)
        # the prefill keeps its queries, keys and values in 16 bits too, and calls the attention entry taken over above
        self.skip_bf16_qkv, self.attn_q64, self.attn_wsp = False, True, False
        for name in ("picture_K", "picture_V"):
            self._alloc(name, self.S * P.TXT_KV_DIM, P.BF16)

    def _written_by_the_host(self, stream: int = 0) -> None:
        """Nothing to compute: the inputs are written, and the sample read, as they are."""

    upload_inputs = image_preprocess = discretize_state = postprocess = download_actions = _written_by_the_host

    def lay_out(self, layout) -> None:
        self.layout, self.S = layout, layout.tokens
        self.S_pad128 = (layout.tokens + 127) // 128 * 128
        self.weights["precomputed"]["img_row_start"] = [first + 1 for first, _ in layout.pictures]
        self.bufs["seqused_k"] = layout.seen
        if self.act_mk is not None:
            for step, block in enumerate(self.act_mk.params):
                params = action_mk._Params.from_buffer_copy(block)
                params.ctx_len = layout.context
                self.act_mk.params[step] = bytes(params)

    # ── the text attention ──

    def prefill_layer(self, i: int, stream: int = 0, x_in: int = 0) -> None:
        self._text_layer = i
        super().prefill_layer(i, stream, x_in)

    def _fa2(self, q, k, v, out, lse, batch, sq, sk, nq, nkv, hd, causal, stream) -> None:
        if causal:
            return self._attend(q, k, v, out, stream)
        super()._fa2(q, k, v, out, lse, batch, sq, sk, nq, nkv, hd, causal, stream)

    def attend_quantized(self, out: int, out_sf: int, stream: int) -> None:
        """The attention with its output as the NVFP4 operand of the projection behind it."""
        b, fvk = self.bufs, self.fvk
        rows, cache = b["O"].ptr.value, self._text_layer * self.S * P.TXT_KV_DIM * 2
        self._attend(b["Q"].ptr.value, b["K_cache"].ptr.value + cache, b["V_cache"].ptr.value + cache, rows, stream)
        fvk.nvfp4_quant(rows, P.TXT_Q_DIM, out, out_sf, b["nv_one"].ptr.value, self.S, P.TXT_Q_DIM, stream=stream)

    def _attend(self, q: int, k: int, v: int, out: int, stream: int) -> None:
        """Text sees what is before it; a picture's token sees what is before the picture's end, and both pictures."""
        (a1, b1), (a2, b2) = self.layout.pictures
        q_row, kv_row = P.TXT_Q_DIM * 2, P.TXT_KV_DIM * 2           # bytes
        lse, hd = self.bufs["lse_txt"].ptr.value, P.TXT_HD

        def block(kernel, first, last, keys, values, length):
            rows, at = last - first, first * q_row
            qs, kvs = (rows * P.TXT_Q_DIM, P.TXT_Q_DIM, hd), (length * P.TXT_KV_DIM, P.TXT_KV_DIM, hd)
            kernel(q + at, keys, values, out + at, lse, 0, 0, 1, rows, length, P.TXT_NH, P.TXT_NKV, hd,
                   qs, kvs, kvs, qs, 1.0 / hd ** 0.5, 0, stream)

        fa2 = self.fa2
        # causal is counted from the last row and the last key: a block of rows ending where its keys end is causal in
        # the whole prompt. The first one covers the first picture too, which is computed over below.
        block(fa2.fwd_bf16_causal, 0, a2, k, v, a2)
        block(fa2.fwd_bf16, a2, b2, k, v, b2)
        block(fa2.fwd_bf16_causal, b2, self.S, k, v, self.S)
        # the first picture sees the second one, but not the text between the two: keys without that text
        near = [self.bufs[name].ptr.value for name in ("picture_K", "picture_V")]
        for target, source in zip(near, (k, v)):
            self._memcpy_d2d(target, source, b1 * kv_row, stream)
            self._memcpy_d2d(target + b1 * kv_row, source + a2 * kv_row, (b2 - a2) * kv_row, stream)
        block(fa2.fwd_bf16, a1, b1, *near, b1 + b2 - a2)

    # ── the flow's context ──

    def action_context(self, stream: int = 0) -> None:
        """The last rows of the context take the places of the ones the flow does not see. (Its cross-attention has no
        positions, so the order of the keys does not matter.)"""
        super().action_context(stream)
        layers, pad = P.TXT_LAYERS, self.kv_pad
        if self.act_mk is not None:             # [layer][head][row]
            tables, blocks, row = ("ctxK_hm", "ctxV_hm"), layers * P.ACT_NH, P.ACT_MK_CTX_STRIDE * 2
        else:                                   # [layer][row]
            tables, blocks, row = ("ctxK", "ctxV"), layers, P.ACT_KV_DIM * 2
        for name in tables:
            table = self.bufs[name].ptr.value
            for hidden, taken in self.layout.moves:
                self._memcpy2d_d2d(table + hidden * row, pad * row, table + taken * row, pad * row, row, blocks, stream)


def _of_two_cameras(name: str) -> types.ModuleType:
    """A copy of the native module ``name`` for :data:`CAMERAS` cameras; the module itself stays as it is."""
    spec = importlib.util.find_spec(name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.NUM_VIEWS = CAMERAS
    module.TOTAL_PATCHES = CAMERAS * P.POS_TOKENS
    module.TOTAL_POOLED = CAMERAS * P.POOL_TOKENS
    module.VIS_PAD = (module.TOTAL_PATCHES + 127) // 128 * 128
    return module


class _Weights:
    """The policy's tensors where the native frontend reads a checkpoint's."""

    def __init__(self, tensors):
        self.tensors, self.used = tensors, []

    def get(self, name: str) -> torch.Tensor:
        self.used.append(name)
        return self.tensors[name]

    def digest(self, device) -> str:
        """A digest of the tensors that were read: names, shapes, types and the sum of their bits."""
        from flash_rt.hosts.lerobot._checkpoint import digest

        class OnDevice(dict):
            def __getitem__(self, name):
                return super().__getitem__(name).to(device)

        return digest(OnDevice({name: self.tensors[name] for name in self.used}))


@contextlib.contextmanager
def _nvfp4_scope(scope: "str | None"):
    """The native constructor reads from the environment which stages nvfp4 covers, and derives more from it."""
    name = "FLASHRT_MOLMO_NVFP4_SCOPE"
    before = os.environ.get(name)
    if scope is not None:
        os.environ[name] = scope
    try:
        yield
    finally:
        os.environ.pop(name, None)
        if before is not None:
            os.environ[name] = before


Prompt = collections.namedtuple("Prompt", "ids pictures hidden")
Prompt.__doc__ = """A row's tokens without the padding: ids on the device, the (first, last + 1) rows of each picture,
the rows the flow does not see."""


class HostMolmoAct2Mixin:
    """See the module's text; mixed in front of the native class."""

    CALIBRATION_FORMAT = 1
    # The scales are this many times the largest values measured. In the flow those differ up to 4 times from one frame
    # to the next, and what is above its scale is cut off; one bit of FP8's exponent less costs nothing.
    ROOM = 2.0

    def __init__(self, tensors, *, precision: str, scope: "str | None", action_rows: int, action_dim: int,
                 num_steps: int, tokens: dict, **kwargs):
        self._policy_weights = _Weights(tensors)
        self._host_stats = action_rows, action_dim
        self._layouts = collections.OrderedDict()
        self._scales = self._how = None
        with tempfile.TemporaryDirectory(prefix="flashrt-policy-") as root, _nvfp4_scope(scope):
            root = pathlib.Path(root)
            (root / "model.safetensors.index.json").write_text('{"weight_map": {}}')
            (root / "config.json").write_text(json.dumps(tokens))
            super().__init__(root, precision=precision, num_steps=num_steps, **kwargs)
            self.set_prompt("a host's prompt")
        self._digest = self._policy_weights.digest(self.device) if precision != "bf16" else None
        # gigabytes of the policy's, read once
        self._policy_weights = self._reader = self._mod_weights = self._time_embed = self._final_mod = None
        torch.cuda.empty_cache()                # what quantising the weights took, about 3 GB

    # ── what the native constructor reads ──

    def _load_stats(self) -> dict:
        """The host normalises: only the shapes are read of these."""
        rows, width = self._host_stats
        out = {"mode": "q01_q99", "setup_type": "", "control_mode": "", "action_horizon": rows,
               "n_action_steps": rows}
        for kind, size in (("state", 1), ("action", width)):
            out |= {f"{kind}_q01": -np.ones(size, np.float32), f"{kind}_q99": np.ones(size, np.float32),
                    f"{kind}_mask": np.ones(size, np.int8), f"{kind}_zero_mask": np.zeros(size, np.int8)}
        return out

    def _load_tokenizer(self) -> None:
        return None

    def _load_weights(self) -> None:
        self._reader = self._policy_weights
        super()._load_weights()

    def _prompt_ids(self, task: str, state):
        """The native pipeline is made for one prompt: the longest, whose buffers have room for every other."""
        return np.zeros(PROMPT_MAX, np.int64), 0, [0] * CAMERAS

    # ── the calibration: the activation scales of the FP8 stages, the flow's for each denoising step ──

    @property
    def holds_calibration(self) -> bool:
        return self.precision == "bf16" or self._scales is not None

    def calibrate_samples(self, samples, *, percentile: float = 99.9) -> None:
        """Measure on every sample (``prompt``, ``patches``, ``noise``); of several, each scale is the ``percentile``
        of its values. Each is held :attr:`ROOM` times as large."""
        from flash_rt.core.calibration import accumulate_amax

        samples = list(samples)
        if not samples:
            raise ValueError("calibrate_samples needs at least one sample")
        if self.precision == "bf16":
            return
        pipe, previous = self.pipeline, self._scales
        self._drop_layouts()
        try:
            pipe.fp8_calibrated, pipe.act_mk = False, None
            pipe.fp8_scales.clear()
            measured = []
            for sample in samples:
                for scale in pipe.fp8_scales.values():
                    scale.zero_()
                pipe.lay_out(self._new_layout(sample.prompt))
                self._write(sample.prompt.ids, sample.patches, sample.noise)
                pipe.run_pipeline(self._stream_int)
                torch.cuda.synchronize()
                names = sorted(pipe.fp8_scales)
                scales = [pipe.fp8_scales[name] for name in names]
                measured.append(np.array([scale.download_new((1,), np.float32)[0] for scale in scales]))
            final = measured[0] if len(measured) == 1 else accumulate_amax(measured, percentile=percentile)
            self._install({name: float(value) * self.ROOM for name, value in zip(names, final)})
        except BaseException:
            if previous is not None:
                self._install(previous)
            raise
        self._how = {"method": "single_sample" if len(samples) == 1 else "percentile", "samples": len(samples),
                     "percentile": None if len(samples) == 1 else float(percentile)}

    def _install(self, scales: dict) -> None:
        """Compute with these scales from here on, in every layout."""
        pipe = self.pipeline
        self._drop_layouts()
        pipe.fp8_scales.clear()
        pipe.fp8_scale_host.clear()
        for name, value in scales.items():
            pipe.fp8_scales[name] = CudaBuffer.from_numpy(np.array([value], np.float32))
        pipe.fp8_calibrated = True
        pipe.prepare_scale_host()
        pipe.prepare_skinny_scales()
        pipe.prepare_vis_gelu_inv_scales()
        pipe.prepare_action_kernel()
        self._scales = scales

    def _identity(self) -> dict:
        # which weights are in which precision decides which activations have a scale
        held = [sorted(table) for table in (self._nvfp4, self._fp8, self._skinny)]
        return {"model": "molmoact2", "quantized": hashlib.sha256(json.dumps(held).encode()).hexdigest(),
                "num_steps": self.num_steps, "action_rows": self._host_stats[0], "weights": self._digest}

    def calibration_state(self) -> dict:
        if self._scales is None:
            raise RuntimeError("calibration_state needs a calibration")
        return {"format": self.CALIBRATION_FORMAT, "identity": self._identity(), "scales": dict(self._scales),
                **self._how}

    def load_calibration_state(self, state: dict) -> None:
        if self.precision == "bf16":
            raise ValueError("bf16 has nothing to calibrate")
        if state.get("format") != self.CALIBRATION_FORMAT or not state.get("scales"):
            raise ValueError("not a calibration of the MolmoAct2 pipeline")
        mine, theirs = self._identity(), state.get("identity", {})
        for key, value in mine.items():
            if theirs.get(key) != value:
                raise ValueError(f"calibration was measured with {key}={theirs.get(key)!r}; "
                                 f"this frontend has {key}={value!r}")
        self._install({name: float(value) for name, value in state["scales"].items()})
        self._how = {key: state.get(key) for key in ("method", "samples", "percentile")}

    # ── prompts ──

    def _drop_layouts(self) -> None:
        torch.cuda.synchronize()
        self._layouts.clear()

    def _new_layout(self, prompt: Prompt) -> types.SimpleNamespace:
        tokens = len(prompt.ids)
        context = tokens - len(prompt.hidden)
        seen = [row for row in range(context, tokens) if row not in prompt.hidden]
        return types.SimpleNamespace(
            tokens=tokens, pictures=prompt.pictures, context=context, graph=None,
            moves=list(zip([row for row in prompt.hidden if row < context], seen)),
            seen=CudaBuffer.from_numpy(np.array([context, 0], np.int32)))

    def _layout(self, prompt: Prompt) -> types.SimpleNamespace:
        """The layout of ``prompt``; its inputs are written already."""
        key = (len(prompt.ids), prompt.pictures, prompt.hidden)
        layout = self._layouts.get(key)
        if layout is None:
            if len(self._layouts) >= LAYOUTS_MAX:
                torch.cuda.synchronize()
                self._layouts.popitem(last=False)
            layout = self._new_layout(prompt)
            self.pipeline.lay_out(layout)
            stream = torch.cuda.Stream(self.device)
            torch.cuda.synchronize()
            layout.graph = torch.cuda.CUDAGraph()
            with torch.cuda.stream(stream):
                self.pipeline.run_pipeline(stream.cuda_stream)
                stream.synchronize()
                layout.graph.capture_begin()
                self.pipeline.run_pipeline(stream.cuda_stream)
                layout.graph.capture_end()
            stream.synchronize()
            self._layouts[key] = layout
        self._layouts.move_to_end(key)
        return layout

    # ── a chunk ──

    @property
    def _stream_int(self) -> int:
        return torch.cuda.current_stream(self.device).cuda_stream

    def _write(self, ids, patches, noise) -> None:
        patches = torch.nn.functional.pad(patches.to(torch.bfloat16), (0, P.PATCH_DIM_PAD - P.PATCH_DIM))
        for name, value in (("ids", ids.to(torch.int64)), ("patches", patches), ("noise", noise.to(torch.bfloat16))):
            value = value.to(self.device).contiguous()
            target = self.pipeline.bufs[name].ptr.value
            self.pipeline._memcpy_d2d(target, value.data_ptr(), value.nbytes, self._stream_int)

    @torch.no_grad()
    def predict(self, prompt: Prompt, patches, noise) -> torch.Tensor:
        """A row's prompt, the patches of its pictures [1458, 588] and the noise [rows, 32] -> the flow's sample
        [rows, 32], on the device in the caller's stream order."""
        if not self.holds_calibration:
            raise RuntimeError(f"{self.precision} computes nothing before it is calibrated")
        self._write(prompt.ids, patches, noise)
        self._layout(prompt).graph.replay()
        sample = torch.empty(self._host_stats[0], P.ACT_MAX_DIM, dtype=torch.bfloat16, device=self.device)
        source = self.pipeline.bufs["traj"].ptr.value
        self.pipeline._memcpy_d2d(sample.data_ptr(), source, sample.nbytes, self._stream_int)
        return sample


@functools.lru_cache(maxsize=None)
def host_frontend_class(native: type) -> type:
    """The native MolmoAct2 frontend class ``native`` as LeRobot drives it."""
    if getattr(native, "__name__", None) != "MolmoAct2TorchFrontendRtx":
        raise TypeError(f"{native!r} is not a MolmoAct2 frontend")
    frontend, pipeline = _of_two_cameras(native.__module__), _of_two_cameras(P.__name__)
    frontend.MolmoAct2Pipeline = type("HostMolmoAct2Pipeline", (HostPipelineMixin, pipeline.MolmoAct2Pipeline),
                                      {"__module__": __name__})
    return type(f"Host{native.__name__}", (HostMolmoAct2Mixin, getattr(frontend, native.__name__)),
                {"__module__": __name__, "native": native})
