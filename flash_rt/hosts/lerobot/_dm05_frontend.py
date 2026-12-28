"""The DM05 frontend as LeRobot drives it.

The native frontend loads the model, its tokenizer and its picture transforms with the package that trained it.
LeRobot's policy has all of these, so :class:`HostDm05Mixin` takes the policy's model and what the policy feeds it:

* the native pipeline reads a model of the training package; :func:`model_view` is the policy's under the names it
  reads, with parameters of its own (the pipeline empties the ones it has quantized; the policy keeps its weights);
* the time conditioning of every denoising step is computed by the policy's own function, on the times its loop has;
* the FP8 products run on algorithms that give one result. The native frontend takes the fastest it finds by timing,
  whatever its bits, so its actions may differ between processes;
* the scales of the static FP8 and NVFP4 products as a calibration held as a value: measured on samples, saved, loaded.
"""

from __future__ import annotations

import copy
import functools
import types

import numpy as np
import torch

from flash_rt.frontends.torch import dm05_rtx as native_module
from flash_rt.hosts.lerobot._checkpoint import digest

INT8_ROWS = 16              # actions of a chunk the expert's INT8 kernels take
GRAPHS = 16                 # prompt shapes whose graph is kept; one more replaces the oldest
UNSPLIT_ROWS = 4096         # rows for which cuBLASLt's first choice sums each output's terms in one order
_PREFIX = ("q", "k", "v", "o", "gate", "up", "down")


def pipeline_config(tier: str, chunk: int, layers: int):
    """The native pipeline's configuration of ``tier``: "nvfp4" is the native frontend's (the prefix's feed-forward
    and its last layers' attention in NVFP4), "fp8" has the whole prefix in FP8. Vision is FP8 in both, and the action
    expert has INT8 weights, or bfloat16 ones for chunks longer than the INT8 kernels take."""
    from flash_rt import flash_rt_dm05
    from flash_rt.models.dm05.pipeline_rtx import Dm05Config

    options = {}
    if not flash_rt_dm05.dm05_ae_decode_attn_supports_r(2 * chunk):     # two query heads share a key head
        options["ae_decode_splits"] = 0         # FlashAttention: the expert's own kernel has few chunk lengths
    if chunk > INT8_ROWS:
        options.update(action_int8=(), prefix_fuse_qkv=False)   # (its bfloat16 products take the cache unfused)
    if tier == "fp8":
        options.update(prefix_nvfp4={}, prefix_fp8={kind: (0, layers - 1) for kind in _PREFIX})
    return Dm05Config(**options)


def _unsplit_gemm(site, native, out, m: int, stream: int, slot: int = 0, act=None) -> None:
    """``site.gemm``, in a graph on the algorithm cuBLASLt picks for :data:`UNSPLIT_ROWS` rows: its pick for a prompt's
    rows splits the sums of the feed-forward's products and takes twice the time. (Outside a graph the runner would
    first time the variants of that algorithm, for 2 s at every new prompt length.)"""
    from flash_rt.models.dm05 import fp8

    a = site if act is None else act
    if a.calibrating or not torch.cuda.is_current_stream_capturing():
        native(out, m, stream, slot, act)
        return
    fp8._gemm().fp8_nt_dev_at(a.a8.data_ptr(), site.w8.data_ptr(), out.data_ptr(), m, site.N, site.K,
                              a.a_scale[slot:slot + 1].data_ptr(), site.w_scale.data_ptr(), UNSPLIT_ROWS, stream)


def time_modulations(model, steps: int, dtype) -> tuple:
    """The scale, shift and gate of every layer at every denoising step, as LeRobot's sampling loop computes them:
    (conditioning [step], input [step][layer], mlp [step][layer], final [step])."""
    from lerobot.policies.dm05.core.modeling import build_action_adarms_cond

    expert, time, out = model.action_expert, 1.0, ([], [], [], [])
    for _ in range(steps):
        cond = build_action_adarms_cond(
            action_in_proj=model.action_in_proj, time_mlp_in=model.time_mlp_in, time_mlp_out=model.time_mlp_out,
            time=torch.full((1,), time, device="cuda", dtype=dtype), dtype=dtype)
        for held, value in zip(out, (cond, [m(cond) for m in expert.input_time_modulators],
                                     [m(cond) for m in expert.mlp_time_modulators],
                                     expert.final_time_modulator(cond))):
            held.append(value)
        time += -1.0 / steps
    return out


def model_view(core):
    """The policy's model as ``Dm05PipelineRtx`` reads one, its parameters copied to the GPU in bfloat16."""
    model = core.model
    memo = {id(p): torch.nn.Parameter(p.detach().to("cuda", torch.bfloat16, copy=True), requires_grad=False)
            for p in model.vlm.model.parameters()}
    for part in (model.action_expert, model.action_in_proj, model.action_out_proj, model.time_mlp_in,
                 model.time_mlp_out):
        memo.update({id(p): torch.nn.Parameter(p.detach().to("cuda", torch.bfloat16, copy=True), requires_grad=False)
                     for p in part.parameters()})
    # not read: the head of the language model, and what LeRobot compiled for its own forward
    memo[id(model.vlm.lm_head)] = None
    memo[id(getattr(model.action_expert, "_compiled_suffix_layers", None))] = None
    model = copy.deepcopy(model, memo)
    tower = model.vlm.model.vision_tower
    if not hasattr(tower, "vision_model"):          # transformers 5 has the encoder in the tower itself
        object.__setattr__(tower, "vision_model", tower)
    return types.SimpleNamespace(model=model, config=core.config,
                                 precompute_suffix_modulations=functools.partial(time_modulations, model))


class _VisionKernels:
    """The kernels module as the vision tower's uncalibrated pass needs it: that pass gives the second norm of a layer
    no output (a null pointer; the kernel faults), and the product behind it reads ``xn``."""

    def __init__(self, module, xn: int):
        self._module, self._xn = module, xn

    def __getattr__(self, name):
        return getattr(self._module, name)

    def layer_norm(self, x, weight, bias, out, rows, width, eps, stream):
        self._module.layer_norm(x, weight, bias, out or self._xn, rows, width, eps, stream)


def _uncalibrated_vision(vision, stream: int) -> None:
    """``vision.forward(stream)`` with :class:`_VisionKernels`, the native module left as it is."""
    forward = type(vision).forward
    names = {**forward.__globals__, "fvk": _VisionKernels(forward.__globals__["fvk"], vision.xn.data_ptr())}
    types.FunctionType(forward.__code__, names)(vision, stream)


class HostDm05Mixin:
    """See the module's text; mixed in front of the native class, whose constructor needs the training package."""

    CALIBRATION_FORMAT = 1
    # The scales (NVFP4: the caps of a block's own maximum) are this many times the largest values measured: from one
    # frame to the next those differ up to 2.9 times, and what is above is cut off; the room itself costs nothing.
    ROOM = 2.0
    calibration_provisional = False

    def __init__(self, core, *, tier: str, num_views: int, num_steps: int, chunk: int, max_prompt: int, width: int):
        """``core``: the policy's model. ``width``: the action values the policy has, of the model's."""
        from flash_rt import _extensions
        from flash_rt.models.dm05.pipeline_rtx import Dm05PipelineRtx

        _extensions.require("flash_rt_dm05", config="dm05")
        self._graphs, self._graph_stream, self._calibrating = {}, torch.cuda.Stream(), False
        self._how = self._prompt = None
        with torch.no_grad():
            view = model_view(core)
            self._identity = {"model": "dm05", "tier": tier, "num_views": num_views,
                              "weights": digest(dict(view.model.named_parameters()))}
            self._native = Dm05PipelineRtx(view, num_views=num_views, max_prefix=max_prompt,
                                           steps=num_steps, chunk=chunk, invalidate_graphs=self._graphs.clear)
            self._native.configure(pipeline_config(tier, chunk, self._native.prefix.L))
        prefix, vision = self._native.prefix, self._native.vision
        for site in (*prefix.fp4.values(), *prefix.qkv_fused.values(), *vision.fp8.values()):
            if hasattr(site, "w8"):                     # (the others are NVFP4)
                site.autotune, site.gemm = False, functools.partial(_unsplit_gemm, site, site.gemm)
        self._native.dm05 = view = None             # with the weights nothing reads any more
        torch.cuda.empty_cache()
        self.num_views, self.num_steps, self.chunk_size, self.width = num_views, num_steps, chunk, width
        self.max_prompt = max_prompt
        mask = torch.zeros(self._native.A, device="cuda")
        mask[:width] = 1
        self._native.action.set_action_mask(mask)

    # ── one observation ──

    def _bind(self, sample) -> None:
        from flash_rt.models.dm05.pipeline_rtx import segments_from_token_types

        n, prompt = self._native, (sample["ids"], sample["types"])
        if prompt != self._prompt:
            n.prefix.set_prompt(torch.tensor(prompt[0], device="cuda"), n.image_token_id,
                                segments_from_token_types(torch.tensor(prompt[1])))
            self._prompt = prompt
        n.vision.pixels.copy_(sample["images"])

    @torch.no_grad()
    def chunk(self, sample, noise) -> torch.Tensor:
        """The actions [chunk, width] of one observation: ``ids`` and ``types`` (token ids and types, as tuples),
        ``images`` [views, 3, 448, 448] as the policy's processor makes them, noise [chunk, the model's width]."""
        if not self.holds_calibration:
            raise RuntimeError("chunk needs a calibration (calibrate_samples or load_calibration_state)")
        self._bind(sample)
        self._native.action.set_noise(noise)
        self._execute()
        if len(self._graphs) > GRAPHS:
            torch.cuda.synchronize()                    # the chunk just launched may run on it
            del self._graphs[next(iter(self._graphs))]
        return self._native.action.x_t[:, :self.width].clone()

    # ── the scales of the static products as a calibration ──

    @property
    def holds_calibration(self) -> bool:
        return self._how is not None

    def _measured(self) -> dict:
        return {name: value.numpy() for name, value in self._native.calibration_state().items()}

    @torch.no_grad()
    def calibrate_samples(self, samples, *, percentile: float = 99.9) -> None:
        """Measure the products' largest inputs on samples (as :meth:`chunk` takes them); of several, each is their
        ``percentile``. Each is held :attr:`ROOM` times as large."""
        from flash_rt.core.calibration import accumulate_amax

        samples = list(samples)
        if not samples:
            raise ValueError("calibrate_samples needs at least one sample")
        native, measured, self._how = self._native, [], None
        for sample in samples:
            native.begin_calibration()
            self._bind(sample)
            # every one of these products is in the vision tower or the prefix
            stream = torch.cuda.current_stream().cuda_stream
            _uncalibrated_vision(native.vision, stream)
            native.prefix.forward(native.vision.out, stream)
            measured.append(self._measured())
        names = list(measured[0])
        ends = np.cumsum([measured[0][name].size for name in names])[:-1]
        found = np.split(np.asarray(accumulate_amax(
            [np.concatenate([m[name] for name in names]) for m in measured],
            percentile=100.0 if len(samples) == 1 else percentile), np.float32) * self.ROOM, ends)
        for (_, _, site), values in zip(native._static_sites(), found):
            (site.a_scale if hasattr(site, "a_scale") else site.group_amax).copy_(torch.from_numpy(values))
        native.finish_calibration()
        self._how = {"method": "single_sample" if len(samples) == 1 else "percentile", "samples": len(samples),
                     "percentile": None if len(samples) == 1 else float(percentile)}

    def calibration_state(self) -> dict:
        if self._how is None:
            raise RuntimeError("calibration_state needs a calibration")
        return {"format": self.CALIBRATION_FORMAT, "identity": dict(self._identity), **self._how,
                "scales": {name: value.tolist() for name, value in self._measured().items()}}

    def load_calibration_state(self, state: dict) -> None:
        own = self._measured()
        scales = state.get("scales") or {}
        if state.get("format") != self.CALIBRATION_FORMAT or (
                {name: len(value) for name, value in scales.items()} != {name: v.size for name, v in own.items()}):
            raise ValueError("not a calibration of the dm05 pipeline")
        theirs = state.get("identity", {})
        for key, value in self._identity.items():
            if theirs.get(key) != value:
                raise ValueError(f"calibration was measured with {key}={theirs.get(key)!r}; "
                                 f"this frontend has {key}={value!r}")
        self._native.load_calibration_state({name: torch.tensor(value) for name, value in scales.items()})
        self._how = {key: state.get(key) for key in ("method", "samples", "percentile")}


@functools.lru_cache(maxsize=None)
def host_frontend_class(native: type) -> type:
    """The native DM05 frontend class ``native`` as LeRobot drives it."""
    if not (isinstance(native, type) and issubclass(native, native_module.Dm05TorchFrontendRtx)):
        raise TypeError(f"{native!r} is not a DM05 frontend")
    return type(f"Host{native.__name__}", (HostDm05Mixin, native), {"__module__": __name__, "native": native})
