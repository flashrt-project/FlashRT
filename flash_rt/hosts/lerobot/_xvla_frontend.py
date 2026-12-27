"""The X-VLA frontend as LeRobot drives it.

The native frontend is written for one robot: LIBERO's domain, its end-effector action space, raw 256x256 frames and
a noise that is zero. :class:`HostXVLAMixin` takes from the caller what differs between robots: the domain, the
pictures as the policy prepares them, the state at its width, the channels the action space zeroes, the number of
denoising steps and the noise. It reads the native frontend's and pipeline's internals (``W``, ``B``, the kernels the
pipeline launches), so a change there is followed here.
"""

from __future__ import annotations

import functools

import torch

from flash_rt.frontends.torch import xvla_rtx as native_module
from flash_rt.models.xvla import pipeline_rtx as P

NATIVE_DOMAIN = 3           # the row the native loader takes of every per-domain table
_AT = "model.transformer."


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


class _Pipeline(P.XVLARTXPipeline):
    """The native pipeline with the number of denoising steps the policy asks for."""

    def set_steps(self, steps: int) -> None:
        self.times = P.denoise_schedule(steps)
        self.B["time_tab"] = P.timestep_table(self.times, P.DIM_TIME)

    def denoise_forward(self) -> None:
        for step in range(len(self.times)):
            self.denoise_step(step)
        self.fvk.xvla_finalize_bf16(self._p(self.B["action"]), self._p(self.B["out"]), P.CHUNK, P.ACTION_DIM,
                                    P.ACTION_DIM, *P.GRIPPER, self._st())


class HostXVLAMixin:
    """See the module's text; mixed in front of the native class."""

    holds_calibration = True        # nothing to calibrate: activation scales are computed in the graph

    def __init__(self, checkpoint_dir: str, *, precision: str, state_width: int, zeroed: tuple, steps: int, **kwargs):
        super().__init__(checkpoint_dir, precision=precision, **kwargs)
        self.pipeline.__class__ = _Pipeline
        self.pipeline.fvk = _Kernels(self.pipeline.fvk, (*zeroed, -1, -1)[:2])
        self.pipeline.set_steps(steps)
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
        domains = soft.shape[0]
        enc_w, dec_w = enc_w.view(domains, -1, P.HIDDEN), dec_w.view(domains, P.HIDDEN, P.ACTION_DIM)
        # what the native loader takes of a domain, for all of them
        self._domains = {"soft": soft.view(domains, P.N_SOFT, P.HIDDEN),
                         "action_encoder_w": enc_w.transpose(1, 2), "action_encoder_b": enc_b,
                         "action_decoder_w": dec_w.transpose(1, 2), "action_decoder_b": dec_b,
                         "action_decoder_wt": dec_w}
        return super()._load_weights(path, precision)

    def set_domain(self, domain: int) -> None:
        """The robot (LeRobot's ``domain_id``) the next chunks are for. Its weights are written where the graph
        reads them, behind the calls already made on this stream."""
        if domain != self.domain:
            for name, table in self._domains.items():
                self.W[name].copy_(table[domain])
            self.domain = domain

    @torch.no_grad()
    def chunk(self, ids, images, state, noise) -> torch.Tensor:
        """Token ids [50], pictures [2, 3, 224, 224] and state as the policy prepares them, noise [30, 20] -> the
        chunk [30, 20] before the action space's postprocessing, on the device in the caller's stream order."""
        self._require_current_device()
        self.W["text_emb"].copy_(self._embed_tokens[ids])
        self._prompt_set = True
        self.B["vimg"].copy_(images.permute(0, 2, 3, 1))
        self.B["state_in"][:state.numel()].copy_(state)
        self.B["x1"].copy_(noise)
        if self._graph is None:
            self.capture()
        self._graph.replay()
        return self.B["out"].clone()


@functools.lru_cache(maxsize=None)
def host_frontend_class(native: type) -> type:
    """The native X-VLA frontend class ``native`` as LeRobot drives it."""
    if not (isinstance(native, type) and issubclass(native, native_module.XVLATorchFrontendRtx)):
        raise TypeError(f"{native!r} is not an X-VLA frontend")
    return type(f"Host{native.__name__}", (HostXVLAMixin, native), {"__module__": __name__, "native": native})
