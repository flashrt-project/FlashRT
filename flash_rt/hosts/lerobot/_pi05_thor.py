"""The pi0.5 Jetson AGX Thor frontends as a host drives them.

Thor's native frontends are a pipeline of their own (``pi05_thor`` and ``pi05_thor_fp4``), not the RTX one, so what a
host adds is here: the weights from memory, prompts as token ids, views the policy's processor prepared, a horizon
other than the native 10 rows, the caller's noise, the actions normalised on the device, and the calibration as a
value. :class:`ThorHost` is mixed in front of the native classes and reads their internals; they do not know about it.
"""

from __future__ import annotations

import base64
import contextlib
import ctypes
import gc
import hashlib
import itertools
import tempfile
import threading
from pathlib import Path

import numpy as np
import torch

from flash_rt.core.utils.pi05_prompt import PI05_STATE_PROMPT_MAX_LEN
from flash_rt.frontends.torch.pi05_thor import Pi05TorchFrontendThor
from flash_rt.frontends.torch.pi05_thor_fp4 import Pi05TorchFrontendThorFP4Optimized
from flash_rt.hosts.lerobot import _rtc
from flash_rt.hosts.lerobot._pi05_frontend import check_identity, check_token_ids, check_views
from flash_rt.models.pi05 import pipeline_thor

IMAGE_SHAPE = (224, 224, 3)
ACTION_WIDTH = 32
_loading = threading.Lock()


class _Handle:
    """A mapping of tensors read as ``safetensors.safe_open`` reads a file."""

    def __init__(self, weights):
        self._weights = weights

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None

    def keys(self):
        return list(self._weights.keys())

    def get_tensor(self, name):
        return self._weights[name].to("cuda")


@contextlib.contextmanager
def _file_reads_as(path: Path, weights):
    """While the native loader runs, ``path`` opens as ``weights``; every other file opens as it is."""
    import safetensors

    with _loading:
        opened = safetensors.safe_open

        def safe_open(name, *args, **kwargs):
            return _Handle(weights) if str(name) == str(path) else opened(name, *args, **kwargs)

        safetensors.safe_open = safe_open
        try:
            yield
        finally:
            safetensors.safe_open = opened


@contextlib.contextmanager
def _behind_every_step(blend):
    """While the native decoder is captured, a blend behind each of its denoising steps: it calls ``_copy_rtc_prefix``
    before and behind each (with a prefix of no rows, nothing to do)."""
    calls = itertools.count()

    def around_a_step(bufs, dims, stream, prefix_len):
        call = next(calls) % (2 * blend.steps)
        if call % 2:
            blend.step(call // 2)

    with _loading:
        native, pipeline_thor._copy_rtc_prefix = pipeline_thor._copy_rtc_prefix, around_a_step
        try:
            yield
        finally:
            pipeline_thor._copy_rtc_prefix = native


class ThorHost:
    """What a host adds to a Thor frontend; mixed in front of the native class. One observation at a time."""

    CALIBRATION_FORMAT = 1
    calibration_provisional = False

    def __init__(self, weights, *, num_views: int, chunk_size: int, num_steps: int = 10):
        self._chunk_size = int(chunk_size)
        self._held = None
        self._applied = None
        self._guided = None
        self._weights, self._digest = weights, _digest(weights)
        with tempfile.TemporaryDirectory(prefix="flashrt-") as directory:
            self._weights_path = Path(directory) / "model.safetensors"
            self._weights_path.touch()                      # the native constructor looks for the file
            with _file_reads_as(self._weights_path, weights):
                super().__init__(directory, num_views=num_views, use_fp8=True, autotune=0, num_steps=num_steps,
                                 state_prompt_mode="fixed", **self._native_options())

    def _native_options(self) -> dict:
        """The native constructor's options beyond those every tier here takes."""
        return {}

    def set_num_views(self, views: int) -> None:
        """Take ``views`` cameras from here on. The native constructor sizes everything by the count, so the frontend
        is built again from the same weights; a calibration measured on the other count goes."""
        check_views(views)
        if views == self.num_views:
            return
        weights, sizes = self._weights, {"chunk_size": self._chunk_size, "num_steps": self.steps}
        host = {k: v for k, v in vars(self).items() if k.startswith("lerobot_")}
        torch.cuda.synchronize()
        self.__dict__.clear()
        gc.collect()                                        # the native object refers to itself (runtime owner)
        torch.cuda.empty_cache()
        self.__init__(weights, num_views=views, **sizes)
        self.__dict__.update(host)

    def _load_norm_stats(self, checkpoint_dir) -> None:
        self.norm_stats = None                              # actions leave normalised

    def _load_weights(self, path) -> None:
        super()._load_weights(path)
        if self._chunk_size != self.Sa:
            self._set_horizon(self._chunk_size)

    def _set_horizon(self, rows: int) -> None:
        """The buffers the native loader sizes for its own horizon, for ``rows`` action rows."""
        fp16, u8 = torch.float16, torch.uint8
        zeros = lambda *shape, dtype=fp16: torch.zeros(*shape, dtype=dtype, device="cuda")     # noqa: E731
        self.Sa = rows
        keys = self.Se_max + rows
        self._Kc, self._Vc = zeros(self.Le, keys, self.HDe), zeros(self.Le, keys, self.HDe)
        self._enc_logits = zeros(self.Se_max * self.NHe, keys)
        self._dec_rope = zeros(rows, 256)
        self._ae_x, self._ae_xn, self._ae_gate = (zeros(rows, self.Da) for _ in range(3))
        self._ae_qkv = zeros(rows, 2560)
        self._ae_logits = zeros(rows * 8, keys)
        self._ae_attn = zeros(rows * 8, 256)
        self._ae_hid, self._ae_fg = zeros(rows, 2 * self.Ha), zeros(rows, 2 * self.Ha)
        self._ae_action_f32 = zeros(rows, ACTION_WIDTH, dtype=torch.float32)
        self._ae_xn_fp8 = zeros(rows * self.Da, dtype=u8)
        self._ae_hid_fp8 = zeros(rows * self.Ha, dtype=u8)
        self._ae_ctx_fp8 = zeros(rows * 8 * 256, dtype=u8)
        self._g_noise = zeros(rows, ACTION_WIDTH)

    def effective_precision(self) -> dict:
        return {"fp8": True, "int8": False, "prefix": "fp8", "decoder": "fp8", "decoder_kernel": "thor"}

    # ── prompt ──

    def set_prompt_tokens(self, token_ids, *, per_frame: bool = True) -> None:
        """The prompt as ids a host produced. One graph takes every length up to the state prompt's capacity."""
        ids = [int(t) for t in token_ids]
        if not 1 <= len(ids) <= PI05_STATE_PROMPT_MAX_LEN:
            raise ValueError(f"a prompt takes 1 to {PI05_STATE_PROMPT_MAX_LEN} tokens, got {len(ids)}")
        check_token_ids(ids, self.embedding_weight)
        with _generators_kept():
            self.set_prompt(ids, state=True)                # a state prompt: the fixed-shape graph
        self._apply()

    # ── calibration ──

    @property
    def holds_calibration(self) -> bool:
        return self._held is not None

    def _identity(self) -> dict:
        return {"model": "pi05", "hardware": "thor", "num_views": self.num_views, "chunk_size": self.Sa,
                "num_steps": self.steps, "weights": self._digest}

    def calibration_state(self) -> dict:
        if self._held is None:
            raise RuntimeError("calibration_state needs a calibrated frontend")
        if self.calibration_provisional:
            raise RuntimeError("only blank images have been seen: no calibration on a real observation yet")
        return {"format": self.CALIBRATION_FORMAT, "identity": self._identity(),
                "scales": {k: list(v) for k, v in self._held["scales"].items()}, **self._held["how"],
                **self._more_to_save()}

    def load_calibration_state(self, state: dict) -> None:
        if int(state.get("format", -1)) != self.CALIBRATION_FORMAT:
            raise ValueError(f"calibration format {state.get('format')!r}, expected {self.CALIBRATION_FORMAT}")
        theirs = state.get("identity", {})
        check_identity(theirs, self._identity(), any_views=not self.holds_calibration)
        self.set_num_views(theirs["num_views"])
        scales = {k: [float(x) for x in state["scales"][k]] for k in ("encoder", "decoder")}
        sizes = {"encoder": self._enc_calib_scales.numel(), "decoder": self._ae_calib_scales.numel()}
        if {k: len(v) for k, v in scales.items()} != sizes:
            raise ValueError(f"the calibration's scales are not this frontend's ({sizes})")
        self._held = {"scales": scales, "how": {k: state.get(k) for k in ("method", "samples", "percentile")},
                      **self._more_from(state)}
        self.calibration_provisional = False
        if self.graph_captured:
            self._apply()

    def calibrate_samples(self, samples, *, percentile: float = 99.9) -> None:
        """Measure on host-prepared samples (``prompt_tokens``, ``image_tensors``), each with its own prompt; a scale
        is the ``percentile`` of its per-sample values."""
        from flash_rt.core.calibration import accumulate_amax

        samples = list(samples)
        if not samples:
            raise ValueError("calibrate_samples needs at least one sample")
        if not 0.0 <= percentile <= 100.0:
            raise ValueError(f"percentile must be in [0, 100], got {percentile}")
        measured: dict = {"encoder": [], "decoder": []}
        self._applied = None
        for sample in samples:
            check_token_ids(sample["prompt_tokens"], self.embedding_weight)
            with _generators_kept():
                torch.manual_seed(0)
                self.set_prompt([int(t) for t in sample["prompt_tokens"]], state=True)
                self._see(sample["image_tensors"])
                self._recalibrate_with_real_data()
            measured["encoder"].append(self._enc_calib_scales.cpu().numpy())
            measured["decoder"].append(self._ae_calib_scales.cpu().numpy())
        one = len(samples) == 1
        self._held = {
            "scales": {k: (v[0] if one else accumulate_amax(v, percentile=percentile)).astype(np.float32).tolist()
                       for k, v in measured.items()},
            "how": {"method": "single_sample" if one else "percentile", "samples": len(samples),
                    "percentile": None if one else float(percentile)}}
        self.calibration_provisional = False
        self._apply()

    def _more_to_save(self) -> dict:
        """What a tier's calibration holds beside the scales, for the saved state, and back from one."""
        return {}

    def _more_from(self, state: dict) -> dict:
        return {}

    def _calibrate(self, Se) -> None:
        """The native first prompt measures on blank images, or reads a cache kept by checkpoint file. Neither is
        wanted here: the graph starts on unit scales, and the held calibration replaces them before any inference."""
        self._enc_calib_scales = torch.ones(self.Le * 4, dtype=torch.float32, device="cuda")
        self._ae_calib_scales = torch.ones(self.steps * self.La * 4, dtype=torch.float32, device="cuda")
        self._enc_alpha_host = self._enc_w_dev.tolist()

    def _apply(self) -> None:
        """The held scales into the captured graph (its FP8 GEMMs hold them as host constants)."""
        if self._held is None or self._applied is self._held or not self.graph_captured:
            return
        scales = self._held["scales"]
        self._enc_calib_scales.copy_(torch.tensor(scales["encoder"], dtype=torch.float32))
        self._ae_calib_scales.copy_(torch.tensor(scales["decoder"], dtype=torch.float32))
        self._enc_alpha_host = [float(np.float32(a) * np.float32(w))
                                for a, w in zip(self._enc_calib_scales.tolist(), self._enc_w_dev.tolist())]
        torch.cuda.synchronize()
        self._guided = None
        with _generators_kept():
            self._capture_enc_ae_graph()
        self._real_data_calibrated = True
        self._applied = self._held

    # ── inference ──

    def _see(self, views: torch.Tensor) -> None:
        """Views in [-1, 1] through the vision tower into the prefix."""
        shape = (self.num_views, *IMAGE_SHAPE)
        if tuple(views.shape) != shape:
            raise ValueError(f"image_tensors must be {shape}, got {tuple(views.shape)}")
        views = views.to("cuda", torch.float16).contiguous()
        self._cudart_copy(self._img_buf.ptr, views)
        torch.cuda.synchronize()
        self._siglip_graph.replay()
        torch.cuda.synchronize()

    @staticmethod
    def _cudart_copy(ptr, tensor) -> None:
        from flash_rt.core.cuda_buffer import _cudart

        torch.cuda.synchronize()                            # what made the tensor ran on the caller's stream
        code = _cudart.cudaMemcpy(ptr, ctypes.c_void_p(tensor.data_ptr()), tensor.numel() * tensor.element_size(), 3)
        if code:
            raise RuntimeError(f"cudaMemcpy failed ({code})")

    def infer_normalized(self, observation: dict, *, noise, guidance=None) -> torch.Tensor:
        """The model's actions for one observation, normalised, on the device: ``(chunk_size, 32)``. ``guidance``
        (:class:`flash_rt.hosts.lerobot._rtc.Guidance`): the chunk these actions continue."""
        if self._held is None:
            raise RuntimeError("infer_normalized needs a calibration")
        graph, finished = self._enc_ae_graph, None
        if guidance is not None:
            self.prepare_guidance()
            graph, blend, finished = self._guided["graph"], self._guided["blend"], self._guided["finished"]
            blend.load(guidance, noise.to("cuda"))
            finished.take(guidance.fixed if guidance.clean else 0)
        self._see(observation["image_tensors"])
        self._g_noise.copy_(noise)
        torch.cuda.synchronize()
        graph.replay()
        torch.cuda.synchronize()
        if finished is not None:
            finished.take(0)
        return self._g_noise.clone()

    def prepare_guidance(self) -> None:
        """Capture what a call with ``guidance`` replays, if it is not there yet."""
        if self._guided is not None and self._guided["native"] is self._enc_ae_graph:
            return
        self._guided = None
        blend, native = _rtc.Blend(self._g_noise, self.steps), dict(self.__dict__)
        finished = _rtc.FinishedRows(self._styles())
        try:
            with _generators_kept(), _behind_every_step(blend):
                self._capture_enc_ae_graph()
            graph, reads = self._enc_ae_graph, dict(self.__dict__)      # buffers the native method made for this graph
        finally:
            self.__dict__.clear()
            self.__dict__.update(native)
        self._guided = {"native": self._enc_ae_graph, "graph": graph, "blend": blend, "finished": finished,
                        "reads": reads}

    def _styles(self) -> list:
        """The norms' style tables by row, each with its style at the flow's end (time 0: sin 0 = 0, cos 0 = 1), made as
        the native tables are for the steps' times."""
        def silu(x):
            x = x.float()
            return (x * torch.sigmoid(x)).to(torch.float16)

        half = self.Da // 2
        embedding = torch.cat([torch.zeros(1, half), torch.ones(1, half)], dim=1).to("cuda", torch.float16)
        hidden = silu(embedding @ self._time_mlp_in_w.t() + self._time_mlp_in_b)
        hidden = silu(hidden @ self._time_mlp_out_w.t() + self._time_mlp_out_b)
        by_layer = [torch.stack([hidden @ w.t() + b for w, b in zip(weights, biases)])
                    for weights, biases in ((self._attn_mod_w, self._attn_mod_b), (self._ffn_mod_w, self._ffn_mod_b))]
        shape = (self.steps, self.La, self.Sa, 3 * self.Da)
        return [(self._sa_all.view(shape), by_layer[0]), (self._sf_all.view(shape), by_layer[1]),
                (self._fs_all.view(self.steps, self.Sa, 3 * self.Da),
                 hidden @ self._final_mod_w.t() + self._final_mod_b)]


class HostPi05Thor(ThorHost, Pi05TorchFrontendThor):
    """FP8 throughout."""


class HostPi05ThorFP4(ThorHost, Pi05TorchFrontendThorFP4Optimized):
    """NVFP4 in the encoder's feed-forward and output projections, the vision tower's feed-forward and the decoder; FP8
    elsewhere. The options are those the native tier is published with (docs/thor/pi05.md), without FA4: that attention
    does not take the fixed-shape prompt a state in the prompt needs. The native NVFP4 decoder computes 10 action rows;
    a policy with another chunk_size gets the FP8 decoder.

    Its weights are scaled per input channel by the activations' maxima (AWQ), so the calibration holds those too and
    the weights are quantized again when it is applied."""

    MAXIMA = ("gate_up", "down", "vision_up")
    FP4_DECODER_ROWS = 10

    def __init__(self, weights, **sizes):
        super().__init__(weights, **sizes)
        # the native first frame would measure these on itself
        self._awq_calibrated = self._sig_awq_calibrated = True

    def _native_options(self) -> dict:
        return {"use_fp4_encoder_ffn": True, "fp4_layers": tuple(range(17)), "use_awq": True, "awq_alpha": 0.5,
                "use_p1_split_gu": True, "encoder_p1_combiner": "epilogue_hw_nod", "encoder_down_variant": 8,
                "use_fp4_encoder_attn": True, "use_fp4_siglip_ffn": True,
                "use_fp4_decoder": self._chunk_size == self.FP4_DECODER_ROWS}

    def effective_precision(self) -> dict:
        return {**super().effective_precision(), "prefix": "nvfp4",
                "decoder": "nvfp4" if self._chunk_size == self.FP4_DECODER_ROWS else "fp8"}

    def _identity(self) -> dict:
        return {**super()._identity(), "precision": "nvfp4"}

    def calibrate_samples(self, samples, *, percentile: float = 99.9) -> None:
        """The FP8 scales, then the channel maxima with those scales in place (the native order)."""
        from flash_rt.core.calibration import accumulate_amax

        samples = list(samples)
        # the vision tower as it was built: what is measured depends on the samples only, not on an earlier calibration
        self._requant_sig_fp4_weights_with_awq(
            {layer: torch.ones(w.shape[1], device="cuda") for layer, w in self._sig_fp4_up_fp16.items()})
        super().calibrate_samples(samples, percentile=percentile)
        seen: dict = {name: {} for name in self.MAXIMA}
        for sample in samples:
            with _generators_kept():
                self.set_prompt([int(t) for t in sample["prompt_tokens"]], state=True)
            self._see(sample["image_tensors"])
            gate_up, down = self._collect_awq_activation_amax()
            for name, of_layers in zip(self.MAXIMA, (gate_up, down, self._collect_siglip_awq_amax())):
                for layer, amax in of_layers.items():
                    seen[name].setdefault(int(layer), []).append(amax.float().cpu().numpy())
        maxima = {name: {layer: (v[0] if len(v) == 1 else accumulate_amax(v, percentile=percentile)).astype(np.float32)
                         for layer, v in of_layers.items()} for name, of_layers in seen.items()}
        self._held = {**self._held, "maxima": maxima}
        self._apply()

    def _apply(self) -> None:
        if self._held is not None and self._applied is not self._held and "maxima" in self._held:
            # in place: the captured graphs read the same addresses
            gate_up, down, vision_up = ({layer: torch.from_numpy(v).cuda() for layer, v in self._held["maxima"][n].items()}
                                        for n in self.MAXIMA)
            with _file_reads_as(self._weights_path, self._weights):
                self._requant_fp4_weights_with_awq(gate_up, down)
            self._requant_sig_fp4_weights_with_awq(vision_up)
        super()._apply()

    def _more_to_save(self) -> dict:
        return {"maxima": {name: {str(layer): base64.b64encode(v.astype("<f4").tobytes()).decode()
                                  for layer, v in of_layers.items()} for name, of_layers in self._held["maxima"].items()}}

    def _more_from(self, state: dict) -> dict:
        maxima = {name: {int(layer): np.frombuffer(base64.b64decode(v), dtype="<f4").astype(np.float32)
                         for layer, v in state["maxima"][name].items()} for name in self.MAXIMA}
        sizes = {"gate_up": dict.fromkeys(self._fp4_layers, self.De), "down": dict.fromkeys(self._fp4_layers, self.He),
                 "vision_up": dict.fromkeys(self._sig_fp4_weights, self.sig_D)}
        if {name: {layer: len(v) for layer, v in of_layers.items()} for name, of_layers in maxima.items()} != sizes:
            raise ValueError("the calibration's channel maxima are not this frontend's")
        return {"maxima": maxima}


def _generators_kept():
    """The native code draws from the global generators while it warms up; the host's come back as they were."""
    return torch.random.fork_rng(devices=[torch.cuda.current_device()])


def _digest(weights) -> str:
    """The weights by name, shape, dtype and the integer sum of their bits."""
    h = hashlib.sha256()
    ints = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
    for name in sorted(weights.keys()):
        t = weights[name]
        bits = t.detach().contiguous().view(-1).view(ints[t.element_size()])
        total = sum(int(part.sum(dtype=torch.int64)) for part in bits.split(1 << 26))
        h.update(f"{name}:{tuple(t.shape)}:{t.dtype}:{total};".encode())
    return h.hexdigest()
