"""The X-VLA frontend as LeRobot drives it.

The native frontend is written for one robot: LIBERO's domain, its end-effector action space, two raw 256x256 frames,
30 actions and a noise that is zero. :class:`HostXVLAMixin` takes from the caller what differs between robots: the
domain, the pictures as the policy prepares them, the state at its width, the channels the action space zeroes, the
number of denoising steps and the noise. The sizes (:class:`Shape`) are constants of the native module, so each has a
pipeline from a copy of it; the weights are one set. The class reads the native frontend's and pipeline's internals
(``W``, ``B``, the kernels the pipeline launches), so a change there is followed here.
"""

from __future__ import annotations

import collections
import functools
from typing import NamedTuple

import torch

from flash_rt.frontends.torch import xvla_rtx as native_module
from flash_rt.hosts.lerobot._shapes import with_constants
from flash_rt.models.xvla import pipeline_rtx as P

NATIVE_DOMAIN = 3           # the row the native loader takes of every per-domain table
SHAPES_MAX = 2              # shapes whose pipeline is kept
_AT = "model.transformer."
_LM = "model.vlm.language_model.model.encoder."


class Shape(NamedTuple):
    """The sizes of a call: the pictures there are, the camera slots of the model (behind the pictures they are
    empty), the tokens of the prompt and the actions of the chunk."""

    cameras: int
    slots: int
    text: int
    chunk: int

    @property
    def positions(self) -> int:
        """The rows of the flow's transformer that have a position."""
        return self.chunk + self.text + self.slots * P.VISION_TOKENS


class _Kernels:
    """The kernels module as this policy's pipeline launches it."""

    def __init__(self, module, zeroed: tuple):
        self._module, self._zeroed = module, zeroed

    def __getattr__(self, name):
        return getattr(self._module, name)

    def xvla_vision_resize(self, *args):
        """The pictures come resized: they are written where this kernel would write them."""

    def xvla_proprio_bf16(self, *args):
        *args, _, _, stream = args
        self._module.xvla_proprio_bf16(*args, *self._zeroed, stream)

    def xvla_flow_step_bf16(self, *args):
        self._module.xvla_flow_step_bf16(*args[:8], *self._zeroed, *args[10:])

    def xvla_finalize_bf16(self, *args):
        *args, _, _, stream = args
        self._module.xvla_finalize_bf16(*args, -1, -1, stream)      # the action space's own step follows


def _tiles(rows: int) -> int:
    return (rows + 127) // 128 * 128


@functools.lru_cache(maxsize=None)
def _pipeline_class(shape: Shape) -> type:
    """The native pipeline for ``shape``."""
    # the native tower runs on all of its views but the last, the empty one; the slots behind the pictures are the
    # auxiliary views it does not count there
    module = with_constants(P.__name__, N_VIEWS=shape.cameras + 1, AUX_VIEWS=shape.slots - 1, TEXT_LEN=shape.text,
                            CHUNK=shape.chunk, FP4OUT_M=_tiles(shape.positions + P.N_SOFT),
                            FP4OUT_M_LAST=_tiles(shape.chunk))

    class HostXVLAPipeline(module.XVLARTXPipeline):
        def __init__(self, *args, steps: int, **kwargs):
            super().__init__(*args, **kwargs)
            self.times = P.denoise_schedule(steps)
            self.B["time_tab"] = P.timestep_table(self.times, P.DIM_TIME)

        def _allocate(self) -> None:
            super()._allocate()
            held = self.B["vision_tokens"]
            self.B["vision_tokens"] = held.new_zeros(shape.slots, *held.shape[1:])

        def _gemm_bias(self, a, *args, **kwargs) -> None:
            if len(a):                                      # no auxiliary view, nothing to project
                super()._gemm_bias(a, *args, **kwargs)

        def denoise_forward(self) -> None:
            for step in range(len(self.times)):
                self.denoise_step(step)
            self.fvk.xvla_finalize_bf16(self._p(self.B["action"]), self._p(self.B["out"]), shape.chunk, P.ACTION_DIM,
                                        P.ACTION_DIM, *P.GRIPPER, self._st())

    return HostXVLAPipeline


class HostXVLAMixin:
    """See the module's text; mixed in front of the native class."""

    holds_calibration = True        # nothing to calibrate: activation scales are computed in the graph

    def __init__(self, checkpoint_dir: str, *, precision: str, state_width: int, zeroed: tuple, steps: int, **kwargs):
        super().__init__(checkpoint_dir, precision=precision, **kwargs)
        native, self.pipeline, self.B = self.pipeline, None, None
        self._kernels = _Kernels(native.fvk, (*zeroed, -1, -1)[:2])
        self._options = {"num_sms": native.num_sms, "use_fp8": native.use_fp8, "use_fp4": native.use_fp4,
                         "steps": steps}
        del native
        torch.cuda.empty_cache()
        self._pipelines = collections.OrderedDict()         # shape -> (pipeline, its graph)
        self.W["n_state"] = state_width
        self.domain = NATIVE_DOMAIN
        # the prompt is embedded on the device: a batch's token ids are there
        self._embed_tokens = self._embed_tokens.to(self.device, torch.bfloat16)

    def _load_weights(self, path, precision: str = "bf16") -> dict:
        from safetensors import safe_open

        names = [f"{_AT}{n}.weight" for n in ("soft_prompt_hub", "action_encoder.fc", "action_encoder.bias",
                                              "action_decoder.fc", "action_decoder.bias")]
        with safe_open(str(path), framework="pt") as f:
            soft, enc_w, enc_b, dec_w, dec_b = (f.get_tensor(n).to("cuda", torch.bfloat16) for n in names)
            # the native loader takes the rows of its own sizes
            positions = {"pos_emb": f.get_tensor(f"{_AT}pos_emb")[0],
                         "enc_pos": f.get_tensor(f"{_LM}embed_positions.weight")[2:]}
        domains = soft.shape[0]
        enc_w, dec_w = enc_w.view(domains, -1, P.HIDDEN), dec_w.view(domains, P.HIDDEN, P.ACTION_DIM)
        # what the native loader takes of a domain, for all of them
        self._domains = {"soft": soft.view(domains, P.N_SOFT, P.HIDDEN),
                         "action_encoder_w": enc_w.transpose(1, 2), "action_encoder_b": enc_b,
                         "action_decoder_w": dec_w.transpose(1, 2), "action_decoder_b": dec_b,
                         "action_decoder_wt": dec_w}
        weights = super()._load_weights(path, precision)
        weights.update({name: table.to("cuda", torch.bfloat16).contiguous() for name, table in positions.items()})
        return weights

    def set_domain(self, domain: int) -> None:
        """The robot (LeRobot's ``domain_id``) the next chunks are for. Its weights are written where the graph
        reads them, behind the calls already made on this stream."""
        if domain != self.domain:
            for name, table in self._domains.items():
                self.W[name].copy_(table[domain])
            self.domain = domain

    def _take_shape(self, shape: Shape) -> None:
        """Have the pipeline of ``shape`` as the current one."""
        if shape not in self._pipelines:
            if shape.positions > len(self.W["pos_emb"]):
                raise ValueError(f"{shape} is {shape.positions} rows; the policy has {len(self.W['pos_emb'])} "
                                 "positions")
            if len(self._pipelines) >= SHAPES_MAX:
                torch.cuda.synchronize()
                self._pipelines.popitem(last=False)
                self.pipeline = self.B = self._graph = None
            weights = {**self.W, "text_emb": self.W["text_emb"].new_zeros(shape.text, P.HIDDEN)}
            pipeline = _pipeline_class(shape)(self.gemm, self._kernels, native_module.fa2, weights, **self._options)
            self._pipelines[shape] = pipeline, None
        self._pipelines.move_to_end(shape)
        self.pipeline, self._graph = self._pipelines[shape]
        self.B = self.pipeline.B

    @torch.no_grad()
    def chunk(self, ids, images, state, noise, slots: int) -> torch.Tensor:
        """Token ids, the pictures there are [cameras, 3, 224, 224] and state as the policy prepares them, noise
        [chunk, 20] -> the chunk [chunk, 20] before the action space's postprocessing, on the device in the caller's
        stream order. ``slots``: the views the model has a place for."""
        self._require_current_device()
        shape = Shape(len(images), slots, len(ids), len(noise))
        self._take_shape(shape)
        self.pipeline.W["text_emb"].copy_(self._embed_tokens[ids])
        self._prompt_set = True
        self.B["vimg"].copy_(images.permute(0, 2, 3, 1))
        self.B["state_in"][:state.numel()].copy_(state)
        self.B["x1"].copy_(noise)
        if self._graph is None:
            self.capture()
            self._pipelines[shape] = self.pipeline, self._graph
        self._graph.replay()
        return self.B["out"].clone()


@functools.lru_cache(maxsize=None)
def host_frontend_class(native: type) -> type:
    """The native X-VLA frontend class ``native`` as LeRobot drives it."""
    if not (isinstance(native, type) and issubclass(native, native_module.XVLATorchFrontendRtx)):
        raise TypeError(f"{native!r} is not an X-VLA frontend")
    return type(f"Host{native.__name__}", (HostXVLAMixin, native), {"__module__": __name__, "native": native})
