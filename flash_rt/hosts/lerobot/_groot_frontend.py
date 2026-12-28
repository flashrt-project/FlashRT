"""The GR00T N1.7 frontends as a host drives them: a frontend per prompt layout, one calibration as a value.

A host sees prompts of several layouts (lengths, image placement) over one model: :meth:`HostGrootMixin.fork`
gives a frontend for another layout that shares the weights, what is derived from them and the calibration. The
calibration is held as a value: measured on samples (:meth:`calibrate_samples`), saved
(:meth:`calibration_state`) and loaded (:meth:`load_calibration_state`), the same in every process; a held
calibration is baked where the native frontend would measure (the backbone at the first prompt, the action head at
the first inference, on NVFP4 the cross K/V). :func:`host_frontend_class` mixes this into the native class; the
native frontends do not know about it. It reads their internals, so a change there is followed here (the host's
tests and bit-for-bit checks say where).
"""

from __future__ import annotations

import functools
import gc
import weakref

import torch

from flash_rt.frontends.torch.groot_n17_rtx_fp8 import (
    GrootN17TorchFrontendRtxFP8FP16DiT,
    _GrootN17FP8BackboneMixin,
)
from flash_rt.frontends.torch.groot_n17_thor_fp8 import GrootN17TorchFrontendThorFP8
from flash_rt.hosts.lerobot import _rtc


def _amax_keys():
    from flash_rt.models.groot_n17.calibration import AMAX_KEYS

    return AMAX_KEYS


class HostGrootMixin:
    """What a host adds to a GR00T N1.7 FP8/NVFP4 frontend; mixed in front of the native class."""

    CALIBRATION_FORMAT = 1

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Shared with every fork: the calibration held as a value, the
        # frontends that set a prompt (their graphs carry its scales), and the
        # action head's quantized weights (made once, by the first to need them).
        self._host = {"calibration": {"backbone": None, "dit": None, "cross_kv": None, "how": None},
                      "prompted": weakref.WeakSet()}
        # what a fork takes from the frontend it comes from
        self._construction_keys = (frozenset(self.__dict__) | {"_construction_keys"}) - {
            "_fp16_shadow_weights", "latency_records"}

    def set_prompt(self, *, aux: dict, prompt: "str | None" = None) -> None:
        self._host["prompted"].add(self)
        super().set_prompt(aux=aux, prompt=prompt)

    # ── a chunk that continues the one before (flash_rt.hosts.lerobot._rtc) ──

    def infer(self, state_normalized, *, guidance=None, **kwargs):
        """The native call; with ``guidance`` it replays the action head's graph that has a blend behind every step."""
        if guidance is None:
            return super().infer(state_normalized, **kwargs)
        self.prepare_guidance()
        blend, graph = self._guided[1:]
        blend.load(guidance, kwargs["initial_noise"].reshape(blend.state.shape).to(blend.state.device))
        native, self._k_dit_graph = self._k_dit_graph, graph
        try:
            return super().infer(state_normalized, **kwargs)
        finally:
            self._k_dit_graph = native

    _guided = None

    def prepare_guidance(self) -> None:
        """Capture that graph, if it is not there yet. The action head is built at the first inference, not before."""
        if not hasattr(self, "_k_dit_graph"):
            raise RuntimeError("a frontend continues a chunk after its first inference")
        if self._guided is not None and self._guided[0] is self._k_dit_graph:
            return
        encode_state, denoise = self._kdit_fwd
        blend = _rtc.Blend(self._k_actions, self._k_nsteps)
        graph, stream = torch.cuda.CUDAGraph(), torch.cuda.Stream(self.device)
        torch.cuda.synchronize()
        with torch.cuda.stream(stream):
            handle = stream.cuda_stream
            graph.capture_begin()
            self._cross_kv_fwd(handle)
            encode_state(handle)
            for step in range(blend.steps):
                denoise(step, handle)
                blend.step(step)
            graph.capture_end()
        torch.cuda.synchronize()
        self._guided = (self._k_dit_graph, blend, graph)

    # ── a held calibration where the native frontend measures ──

    def _ensure_act_scales(self, aux: dict) -> None:
        """The backbone's scales: held ones as they are; else the native way
        (the disk cache or the shadow), and what it baked is then held."""
        if getattr(self, "_own_image_embeds", False):
            super()._ensure_act_scales(aux)       # -> _calibrate_own_image_embeds
            return
        calib = self._host["calibration"]
        if calib["backbone"] is not None:
            self._bake_calibration(*self._cache_to_stage_dicts(calib["backbone"]))
            if hasattr(self, "_fp16_shadow_weights"):
                del self._fp16_shadow_weights
                torch.cuda.empty_cache()
            return
        record = self.__dict__["_host_recording"] = {}
        try:
            super()._ensure_act_scales(aux)
        finally:
            self.__dict__.pop("_host_recording", None)
        if "backbone" in record:
            calib["backbone"] = record["backbone"]
            calib["how"] = record.get("how") or {"method": "single_sample", "samples": 1, "percentile": None}

    def _load_calibration_cache(self):
        cached = super()._load_calibration_cache()
        record = self.__dict__.get("_host_recording")
        if cached is not None and record is not None:
            record["how"] = {"method": "disk_cache", "samples": None, "percentile": None}
        return cached

    def _bake_calibration(self, out_vit, out_ds, out_llm, out_vlsa) -> None:
        record = self.__dict__.get("_host_recording")
        if record is not None:
            merged = {**out_vit, **out_ds, **out_llm, **out_vlsa}
            record["backbone"] = {k: [float(v) for v in merged[k]] for k in _amax_keys()}
        super()._bake_calibration(out_vit, out_ds, out_llm, out_vlsa)

    def _calibrate_own_image_embeds(self, aux: dict) -> None:
        calib = self._host["calibration"]
        if calib["backbone"] is None:
            calib["backbone"] = self._measure_own_amax(aux)
            calib["how"] = {"method": "single_sample", "samples": 1, "percentile": None}
        self._bake_calibration(*self._cache_to_stage_dicts(calib["backbone"]))
        self._settle_shadow()

    def _measure_dit_ffn_amax(self, *args, **kwargs):
        calib = self._host["calibration"]
        held = calib["dit"]
        if held is not None:
            return tuple(list(held[k]) for k in ("act_fc1", "act_fc2", "act_qkv"))
        act_fc1, act_fc2, act_qkv = super()._measure_dit_ffn_amax(*args, **kwargs)
        calib["dit"] = {"act_fc1": list(act_fc1), "act_fc2": list(act_fc2), "act_qkv": list(act_qkv)}
        return act_fc1, act_fc2, act_qkv

    def _cross_kv_act_amax(self, name: str, src) -> torch.Tensor:
        calib = self._host["calibration"]
        held = calib.get("cross_kv")
        if held is not None:
            return torch.tensor([held[name]], dtype=torch.float32, device=self.device)
        amax = super()._cross_kv_act_amax(name, src)
        measured = self.__dict__.setdefault("_host_cross_kv", {})
        measured[name] = float(amax.item())
        if {"text", "image"} <= set(measured):
            calib["cross_kv"] = dict(measured)
            del self.__dict__["_host_cross_kv"]
        return amax

    # ── what a calibration holds ──

    def _dit_needs_amax(self) -> bool:
        """Whether the action head measures FP8 activation scales of its own
        (the bf16 DiT with FP8 FFN/QKV does; the fp16 and NVFP4 DiTs do not)."""
        return bool(not isinstance(self, GrootN17TorchFrontendRtxFP8FP16DiT)
                    and getattr(self, "_DIT_USE_FP8", True) and getattr(self, "_DIT_QUANT", "fp8") == "fp8")

    def _needs_cross_kv_scales(self) -> bool:
        """Whether the action head's cross K/V runs on NVFP4 with static
        activation scales (the NVFP4 tier), which a calibration then holds."""
        if not getattr(self, "_CK_NVFP4", False):
            return False
        import flash_rt.flash_rt_kernels as fvk
        return hasattr(fvk, "nvfp4_gemm_bias_res_bf16out")

    # ── the action head's quantized weights, made once for a frontend and its forks ──

    def _quantize_dit_fp8(self, act_fc1, act_fc2, act_qkv, use_sm120_safe, fp8_layout):
        key = (bool(use_sm120_safe), fp8_layout, tuple(act_fc1), tuple(act_fc2), tuple(act_qkv))
        made = self._host.get("dit_fp8")
        if made is None or made[0] != key:
            made = self._host["dit_fp8"] = (key, *super()._quantize_dit_fp8(
                act_fc1, act_fc2, act_qkv, use_sm120_safe, fp8_layout))
        return made[1], made[2]

    def _quantize_dit_nvfp4(self):
        made = self._host.get("dit_nvfp4")
        if made is None:
            made = self._host["dit_nvfp4"] = super()._quantize_dit_nvfp4()
        return made

    def _cross_kv_nvfp4_weights(self, name: str) -> tuple:
        made = self._host.setdefault("cross_kv_nvfp4", {})
        if name not in made:
            made[name] = super()._cross_kv_nvfp4_weights(name)
        return made[name]

    @property
    def holds_calibration(self) -> bool:
        """Whether this frontend (and its forks) hold a complete calibration."""
        calib = self._host["calibration"]
        return (calib["backbone"] is not None
                and (calib["dit"] is not None or not self._dit_needs_amax())
                and (calib.get("cross_kv") is not None or not self._needs_cross_kv_scales()))

    def _fork(self):
        child = object.__new__(type(self))
        child.__dict__.update(
            {k: self.__dict__[k] for k in self._construction_keys if k in self.__dict__})
        child.latency_records = []
        return child

    def fork(self):
        """A frontend over this one's weights and calibration with no prompt
        set, for another prompt layout: it builds its own buffers and graphs
        at its :meth:`set_prompt` and shares everything else. The
        calibration must be complete first (:meth:`load_calibration_state`,
        :meth:`calibrate_samples`, or a prompt set and one inference run),
        so every fork runs the same scales."""
        if not self.holds_calibration:
            raise RuntimeError(
                "fork() needs a complete calibration: load_calibration_state(), "
                "calibrate_samples(), or set a prompt and run one inference first")
        return self._fork()

    def _prompted_frontends(self) -> list:
        prompted = self._host["prompted"]
        if not prompted:
            return []
        gc.collect()        # a dropped frontend's graph closures hold it in a cycle
        return list(prompted)

    def _refuse_if_prompted(self, what: str) -> None:
        if hasattr(self, "_backbone_features") or self._prompted_frontends():
            raise RuntimeError(
                f"{what} after a prompt was set here or on a fork: their graphs "
                "carry the scales they were built with; do it on a frontend "
                "with no prompted forks alive")

    def weights_digest(self) -> str:
        """A digest of the model as loaded: every weight tensor's name,
        shape, dtype and the integer sum of its bits, and the numbers the
        loader derived (weight scales, the embodiment slot)."""
        import hashlib

        h = hashlib.sha256()
        ints = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}

        def feed(name, v):
            if isinstance(v, torch.Tensor):
                flat = v.detach().contiguous().view(-1)
                if flat.dtype == torch.bool:
                    flat = flat.view(torch.uint8)
                bits = flat.view(ints[flat.element_size()])
                total = 0
                for part in bits.split(1 << 26):
                    total += int(torch.sum(part, dtype=torch.int64))
                h.update(f"{name}:{tuple(v.shape)}:{v.dtype}:{total};".encode())
            elif isinstance(v, (list, tuple)):
                for i, x in enumerate(v):
                    feed(f"{name}[{i}]", x)
            elif isinstance(v, (bool, int, float)):
                h.update(f"{name}={v!r};".encode())

        # the same digest on either FP8 layout: the [N, K] weights as loaded, [K, N]
        nk = set(self._FP8_BACKBONE_LISTS) | {f"_dsm{j}_{p}_w" for j in range(3) for p in ("fc1", "fc2")}
        for name in sorted(self._construction_keys - {"_derived", "_host", "_weights_mapping", "fp8_layout",
                                                      "_fp8_backbone_nk", "_image_embeds_from_pixels"}):
            v = self.__dict__.get(name)
            if self._fp8_backbone_nk and name in nk:
                v = [w.t() for w in v] if isinstance(v, list) else v.t()
            feed(name, v)
        return h.hexdigest()

    def _calibration_identity(self) -> dict:
        major, minor = torch.cuda.get_device_capability(self.device)
        return {
            "model": "groot_n17",
            "frontend": type(self).native.__name__,
            "arch": f"sm_{major}{minor}",
            "image_path": "fp16" if self._image_path_fp16 else "fp8",
            "num_views": int(self.num_views),
            "embodiment_tag": self.embodiment_tag,
            "weights": self.weights_digest(),
        }

    def calibration_state(self) -> dict:
        """The calibration as a plain dict (JSON-safe): the backbone's and
        the action head's activation maxima by name, how they were measured,
        and the identity of what they were measured on."""
        if not self.holds_calibration:
            raise RuntimeError("calibration_state needs a complete calibration")
        calib = self._host["calibration"]
        how = calib["how"] or {"method": "unknown", "samples": None, "percentile": None}
        scales = {"backbone": {k: list(v) for k, v in calib["backbone"].items()},
                  "dit": None if calib["dit"] is None else {k: list(v) for k, v in calib["dit"].items()}}
        if self._needs_cross_kv_scales():
            scales["cross_kv"] = dict(calib["cross_kv"])
        return {"format": self.CALIBRATION_FORMAT, "identity": self._calibration_identity(),
                "scales": scales, **how}

    def load_calibration_state(self, state: dict) -> None:
        """Take a calibration from :meth:`calibration_state`, before any
        prompt is set. The identity must be this frontend's (class, GPU
        arch, image path, views, embodiment, weights) or it is refused with
        the first field that differs; every fork made afterwards runs it."""
        if int(state.get("format", -1)) != self.CALIBRATION_FORMAT:
            raise ValueError(f"calibration format {state.get('format')!r}, "
                             f"expected {self.CALIBRATION_FORMAT}")
        mine = self._calibration_identity()
        theirs = state.get("identity", {})
        for key in mine:
            if theirs.get(key) != mine[key]:
                raise ValueError(f"calibration was measured with {key}={theirs.get(key)!r}; "
                                 f"this frontend has {key}={mine[key]!r}")
        scales = state.get("scales") or {}
        backbone = scales.get("backbone") or {}
        if set(backbone) != set(_amax_keys()):
            raise ValueError("calibration backbone scales do not match this frontend's: "
                             f"{sorted(set(backbone) ^ set(_amax_keys()))}")
        dit = scales.get("dit")
        if self._dit_needs_amax() and dit is None:
            raise ValueError("calibration carries no action-head scales; this frontend needs them")
        cross_kv = scales.get("cross_kv")
        if self._needs_cross_kv_scales() and (cross_kv is None or set(cross_kv) != {"text", "image"}):
            raise ValueError("calibration carries no cross K/V scales (text, image); this frontend needs them")
        self._refuse_if_prompted("load_calibration_state")
        self._host["calibration"] = {
            "backbone": {k: [float(x) for x in backbone[k]] for k in _amax_keys()},
            "dit": None if dit is None else {k: [float(x) for x in dit[k]]
                                             for k in ("act_fc1", "act_fc2", "act_qkv")},
            "cross_kv": ({k: float(cross_kv[k]) for k in ("text", "image")}
                         if self._needs_cross_kv_scales() else None),
            "how": {k: state.get(k) for k in ("method", "samples", "percentile")}}
        self._host.pop("dit_fp8", None)
        self._settle_shadow()

    def calibrate_samples(self, samples, *, percentile: float = 99.9, num_inference_timesteps: int = 4) -> None:
        """Calibrate on frames, each with its own prompt layout, before any
        prompt is set. ``samples`` holds aux dicts as :meth:`set_prompt`
        takes them with ``pixel_values``. The backbone's maxima are measured
        on every sample by the shadow; each scale is the ``percentile`` of
        its per-sample values (one sample: its value). The action head's
        (and on the NVFP4 tier its cross K/V's) are measured as at a first
        inference, on the first sample, over ``num_inference_timesteps``
        denoising steps (the policy's)."""
        from flash_rt.core.calibration import accumulate_amax
        import numpy as np

        samples = list(samples)
        if not samples:
            raise ValueError("calibrate_samples needs at least one sample")
        if not 0.0 <= percentile <= 100.0:
            raise ValueError(f"percentile must be in [0, 100], got {percentile}")
        if not self._image_embeds_from_pixels:
            raise ValueError("calibrate_samples measures on frames' pixel_values: construct the frontend "
                             "with image_embeds_from_pixels=True")
        if any("pixel_values" not in s for s in samples):
            raise ValueError("calibrate_samples takes frames with pixel_values")
        self._refuse_if_prompted("calibrate_samples")
        previous = self._host["calibration"]
        per_sample = [self._measure_own_amax(s) for s in samples]
        if len(per_sample) == 1:
            final = per_sample[0]
            how = {"method": "single_sample", "samples": 1, "percentile": None}
        else:
            final = {k: accumulate_amax([np.asarray(p[k], dtype=np.float32) for p in per_sample],
                                        percentile=percentile).astype(np.float32).tolist()
                     for k in _amax_keys()}
            how = {"method": "percentile", "samples": len(per_sample),
                   "percentile": float(percentile)}
        self._host["calibration"] = {"backbone": final, "dit": None, "cross_kv": None, "how": how}
        self._host.pop("dit_fp8", None)
        try:
            self._settle_shadow()
            if self._dit_needs_amax() or self._needs_cross_kv_scales():
                probe = self._fork()
                probe.set_prompt(aux=samples[0])
                probe.infer(torch.zeros(1, 1, 132), aux=samples[0],
                            initial_noise=torch.zeros(1, 40, 132),
                            num_inference_timesteps=num_inference_timesteps)
                del probe
                gc.collect()
        except BaseException:
            self._host["calibration"] = previous
            self._host.pop("dit_fp8", None)
            raise


@functools.lru_cache(maxsize=None)
def host_frontend_class(native: type) -> type:
    """The native GR00T N1.7 frontend class ``native`` (an RTX FP8 one, or one of Thor's) as a host drives it."""
    if isinstance(native, type) and issubclass(native, _GrootN17FP8BackboneMixin):
        bases = (HostGrootMixin, native)
    elif isinstance(native, type) and issubclass(native, GrootN17TorchFrontendThorFP8):
        from flash_rt.hosts.lerobot._groot_thor import ThorFrames

        bases = (HostGrootMixin, ThorFrames, native)
    else:
        raise TypeError(f"{native!r} is not a GR00T N1.7 RTX FP8 or Thor frontend")
    return type(f"Host{native.__name__}", bases, {"__module__": __name__, "native": native})
