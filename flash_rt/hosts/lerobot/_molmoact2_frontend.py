"""The MolmoAct2 frontend as LeRobot drives it.

The native frontend takes three camera frames, a state and a task, and returns robot actions. LeRobot's processor has
tokenised the prompt (the state is in it) and cut the pictures into patches before the policy is called, and
un-normalises afterwards: :class:`HostMolmoAct2Mixin` takes the token ids, the patches and the noise and gives back the
flow's sample. One pipeline serves every prompt (a longer one than it has room for has it made again, larger); a graph
is captured for each layout (the prompt's length and where the pictures sit in it).

Three things LeRobot's model does and the native pipeline does not are done here:

- a token of a picture sees every token of every picture, also those behind it (``token_type_ids``); the native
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
import json
import pathlib
import tempfile
import types

import numpy as np
import torch

from flash_rt.core.cuda_buffer import CudaBuffer
from flash_rt.frontends.torch import molmoact2_rtx as native_module
from flash_rt.hosts.lerobot import _rtc
from flash_rt.models.molmoact2 import action_mk
from flash_rt.models.molmoact2 import pipeline_rtx as P

PICTURE = P.POOL_TOKENS + 2     # a picture in the prompt: its patches between a start and an end token
CONTEXT_MAX = 704               # the longest context the flow's kernel reads; it takes no shorter row stride either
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

    # ── the flow, with the chunk before in it while ``blend`` is set ──

    blend = None
    flow_kernel = None              # the flow's kernel, where the tier has it

    def prepare_action_kernel(self) -> None:
        super().prepare_action_kernel()
        self.flow_kernel = self.act_mk

    def flow_step(self, step: int, stream: int = 0) -> None:
        if self.blend is not None and step:
            self.blend.step(step - 1)
        super().flow_step(step, stream)

    def flow_loop(self, stream: int = 0) -> None:
        super().flow_loop(stream)
        if self.blend is not None:
            self.blend.step(self.num_steps - 1)

    def lay_out(self, layout) -> None:
        self.layout, self.S = layout, layout.tokens
        self.S_pad128 = (layout.tokens + 127) // 128 * 128
        self.weights["precomputed"]["img_row_start"] = [first + 1 for first, _ in layout.pictures]
        self.bufs["seqused_k"] = layout.seen
        # a longer context than the kernel reads is computed by the kernels it stands for, launched one by one
        self.act_mk = self.flow_kernel if layout.context <= CONTEXT_MAX else None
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
        """Text sees what is before it; a picture's token sees what is before the picture's end, and every picture."""
        *others, (start, end) = self.layout.pictures
        q_row, kv_row = P.TXT_Q_DIM * 2, P.TXT_KV_DIM * 2           # bytes
        lse, hd = self.bufs["lse_txt"].ptr.value, P.TXT_HD

        def block(kernel, first, last, keys, values, length):
            if first == last:
                return
            rows, at = last - first, first * q_row
            qs, kvs = (rows * P.TXT_Q_DIM, P.TXT_Q_DIM, hd), (length * P.TXT_KV_DIM, P.TXT_KV_DIM, hd)
            kernel(q + at, keys, values, out + at, lse, 0, 0, 1, rows, length, P.TXT_NH, P.TXT_NKV, hd,
                   qs, kvs, kvs, qs, 1.0 / hd ** 0.5, 0, stream)

        fa2 = self.fa2
        # causal is counted from the last row and the last key: a block of rows ending where its keys end is causal in
        # the whole prompt. The first one covers the pictures before the last too, which are computed over below.
        block(fa2.fwd_bf16_causal, 0, start, k, v, start)
        block(fa2.fwd_bf16, start, end, k, v, end)
        block(fa2.fwd_bf16_causal, end, self.S, k, v, self.S)
        # those see the pictures behind them, but not the text between: keys without that text
        near = [self.bufs[name].ptr.value for name in ("picture_K", "picture_V")]
        for i, (first, last) in enumerate(others):
            keys = 0
            for a, b in ((0, last), *self.layout.pictures[i + 1:]):
                for target, source in zip(near, (k, v)):
                    self._memcpy_d2d(target + keys * kv_row, source + a * kv_row, (b - a) * kv_row, stream)
                keys += b - a
            block(fa2.fwd_bf16, first, last, *near, keys)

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


class HostPipeline(HostPipelineMixin, P.MolmoAct2Pipeline):
    """The native pipeline as the host drives it."""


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


Prompt = collections.namedtuple("Prompt", "ids pictures hidden")
Prompt.__doc__ = """A row's tokens without the padding: ids on the device, the (first, last + 1) rows of each picture,
the rows the flow does not see."""


class HostMolmoAct2Mixin:
    """See the module's text; mixed in front of the native class."""

    CALIBRATION_FORMAT = 1
    # The scales are this many times the largest values measured. In the flow those differ up to 4 times from one frame
    # to the next, and what is above its scale is cut off; one bit of FP8's exponent less costs nothing.
    ROOM = 2.0

    def __init__(self, tensors, *, precision: str, action_rows: int, action_dim: int, tokens: dict, **kwargs):
        self._policy_weights = _Weights(tensors)
        self._host_stats = action_rows, action_dim
        self._layouts = collections.OrderedDict()
        self._scales = self._how = self._blend = self._tables = None
        self._room = CONTEXT_MAX                # the longest prompt the pipeline has buffers for
        self._tokens = tokens
        with self._native_reads() as root:
            super().__init__(root, precision=precision, **kwargs)
            self.set_prompt("a host's prompt")
        self._digest = self._policy_weights.digest(self.device) if precision != "bf16" else None
        # gigabytes of the policy's, read once
        self._policy_weights = self._reader = self._mod_weights = self._time_embed = self._final_mod = None
        torch.cuda.empty_cache()                # what quantising the weights took, about 3 GB

    # ── what the native constructor reads ──

    @contextlib.contextmanager
    def _native_reads(self):
        """The directory the native frontend takes for the checkpoint's."""
        with tempfile.TemporaryDirectory(prefix="flashrt-policy-") as root:
            self.checkpoint_dir = root = pathlib.Path(root)
            (root / "model.safetensors.index.json").write_text('{"weight_map": {}}')
            (root / "config.json").write_text(json.dumps(self._tokens))
            yield root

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
        return np.zeros(self._room, np.int64), 0, [0] * self.num_views

    def set_prompt(self, task: str, **kwargs) -> None:
        """The native one, with :class:`HostPipeline` over the weights of the pipeline it makes."""
        super().set_prompt(task, **kwargs)
        made, self.pipeline = self.pipeline, None
        weights, sizes = made.weights, {"prompt_len": made.S, "num_steps": made.num_steps, "use_fp8": made.use_fp8,
                                        "act_dim": made.act_dim, "action_horizon": made.horizon,
                                        "vis_fused": bool(self._vis_fused_layers), "num_views": made.num_views}
        del made                                # its buffers go before the others are made
        self.pipeline = HostPipeline(native_module.fvk.GemmRunner(), native_module.fvk, native_module.fa2, weights,
                                     **sizes)

    def _precompute(self, ids, state_id_offset, img_starts) -> dict:
        """The tables of the first pipeline serve a larger one: none is of the prompt but the pictures' places."""
        if self._tables is None:
            self._tables = super()._precompute(ids, state_id_offset, img_starts)
        return dict(self._tables)

    def _make_room(self, tokens: int) -> None:
        """Have a pipeline whose buffers take a prompt this long."""
        if tokens <= self._room:
            return
        self._drop_layouts()
        self.pipeline = self._blend = None
        self._room = (tokens + 127) // 128 * 128
        with self._native_reads():
            self.set_prompt("a host's prompt")
        if self._scales is not None:
            self._install(self._scales)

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
        self._make_room(max(len(sample.prompt.ids) for sample in samples))
        pipe, previous = self.pipeline, self._scales
        self._drop_layouts()
        try:
            pipe.fp8_calibrated, pipe.act_mk, pipe.flow_kernel = False, None, None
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
            tokens=tokens, pictures=prompt.pictures, context=context, graph=None, guided=None,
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
            layout.graph = self._captured(layout)
            self._layouts[key] = layout
        self._layouts.move_to_end(key)
        return layout

    def _captured(self, layout):
        """The pipeline's pass over ``layout`` as a graph."""
        self.pipeline.lay_out(layout)
        stream, graph = torch.cuda.Stream(self.device), torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.stream(stream):
            self.pipeline.run_pipeline(stream.cuda_stream)
            stream.synchronize()
            graph.capture_begin()
            self.pipeline.run_pipeline(stream.cuda_stream)
            graph.capture_end()
        stream.synchronize()
        return graph

    def prepare_guidance(self, prompt: Prompt) -> None:
        """Capture what a call with ``guidance`` replays for the layout of ``prompt``, if it is not there yet."""
        layout, pipe = self._layout(prompt), self.pipeline
        if layout.guided is not None:
            return
        if self._blend is None:
            state = _rtc.view(pipe.bufs["traj"].ptr.value, (self._host_stats[0], P.ACT_MAX_DIM), torch.bfloat16)
            self._blend = _rtc.Blend(state, pipe.num_steps)
        pipe.blend = self._blend
        try:
            layout.guided = self._captured(layout)
        finally:
            pipe.blend = None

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
    def predict(self, prompt: Prompt, patches, noise, guidance=None) -> torch.Tensor:
        """A row's prompt, the patches of its pictures [729 a camera, 588] and the noise [rows, 32] -> the flow's sample
        [rows, 32], on the device in the caller's stream order. ``guidance``
        (:class:`flash_rt.hosts.lerobot._rtc.Guidance`): the chunk these actions continue."""
        if not self.holds_calibration:
            raise RuntimeError(f"{self.precision} computes nothing before it is calibrated")
        self._make_room(len(prompt.ids))
        self._write(prompt.ids, patches, noise)
        if guidance is None:
            self._layout(prompt).graph.replay()
        else:
            self.prepare_guidance(prompt)
            self._blend.load(guidance, noise.to(self.device))
            self._layout(prompt).guided.replay()
        sample = torch.empty(self._host_stats[0], P.ACT_MAX_DIM, dtype=torch.bfloat16, device=self.device)
        source = self.pipeline.bufs["traj"].ptr.value
        self.pipeline._memcpy_d2d(sample.data_ptr(), source, sample.nbytes, self._stream_int)
        return sample


@functools.lru_cache(maxsize=None)
def host_frontend_class(native: type) -> type:
    """The native MolmoAct2 frontend class ``native`` as LeRobot drives it."""
    if not (isinstance(native, type) and issubclass(native, native_module.MolmoAct2TorchFrontendRtx)):
        raise TypeError(f"{native!r} is not a MolmoAct2 frontend")
    return type(f"Host{native.__name__}", (HostMolmoAct2Mixin, native), {"__module__": __name__, "native": native})
