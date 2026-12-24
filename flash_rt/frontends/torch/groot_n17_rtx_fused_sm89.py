"""GR00T N1.7 RTX frontend on fused kernels: camera pictures to actions in one graph (SM89).

``GrootN17TorchFrontendRtxFusedSm89`` (``config="groot_n17"`` on ``rtx_sm89``
with ``FLASHRT_GROOT_N17_KERNEL_MODE=fused``) is
:class:`~flash_rt.frontends.torch.groot_n17_rtx_fused.GrootN17TorchFrontendRtxFused`
on the kernels of :mod:`flash_rt.models.groot_n17.pipeline_rtx_fused_sm89`: the
same calls (``infer_pictures`` from and to host memory, ``infer`` with tensors on
the device), the same limits (one sample, two views, up to 32 text tokens, 40
actions). The backbone runs on INT8, the action head on INT4 weights; both are
made from the checkpoint's tensors, and there is no calibration: nothing is kept
from the scales of ``set_prompt``'s frame. State, noise and actions are FP32 in the
graph's buffers, so those are the types :meth:`infer` only copies.
"""

from __future__ import annotations

import torch

from flash_rt.frontends.torch._fused_sm89_device import check_device
from flash_rt.frontends.torch.groot_n17_rtx_fused import GrootN17TorchFrontendRtxFused, _line
from flash_rt.models.groot_n17 import pipeline_rtx_fused_sm89 as P


class _HostMemory:
    """Page-locked memory a call goes through: what comes in, what goes out (state, noise and actions in FP32)."""

    def __init__(self):
        state_bytes = P.ACTION_VALUES * 4
        state, noise = _line(P.PICTURE_BYTES), _line(P.PICTURE_BYTES) + _line(state_bytes)
        done = _line(P.ACTION_BYTES)
        self._into = torch.zeros(noise + _line(P.ACTION_BYTES), dtype=torch.uint8).pin_memory()
        self._out = torch.zeros(done + 256, dtype=torch.uint8).pin_memory()
        self.pictures = self._into[:P.PICTURE_BYTES].numpy().reshape(P.VIEWS, P.SIDE, P.SIDE, 3)
        self.state = self._into[state:state + state_bytes].view(torch.float32)
        self.noise = self._into[noise:noise + P.ACTION_BYTES].view(torch.float32)
        self.actions = self._out[:P.ACTION_BYTES].view(torch.float32)
        self.done = self._out[done:].view(torch.int32).numpy()
        base, back = self._into.data_ptr(), self._out.data_ptr()
        self.pointers = {"pictures": base, "state": base + state, "noise": base + noise, "actions": back,
                         "done": back + done}


class GrootN17TorchFrontendRtxFusedSm89(GrootN17TorchFrontendRtxFused):
    """See the module's text."""

    _DIT_QUANT = "int4_fused"

    def __init__(self, checkpoint_path: "str | None", *, num_views: int = 2,
                 embodiment_tag: str = "oxe_droid_relative_eef_relative_joint", device: str = "cuda:0", weights=None):
        from flash_rt.models.groot_n17.pipeline_rtx_fused import check_shapes
        check_shapes(views=[(1, 16, 16)] * int(num_views))
        check_device("GR00T N1.7", torch.device(device))
        import flash_rt.flash_rt_kernels as fvk
        if not hasattr(fvk, "fused_sm89_kernels"):
            raise RuntimeError(f"the fused GR00T N1.7 pipeline needs {P.BUILD}")
        self._fvk = fvk
        # Past the SM120 frontend's constructor, which asks for that device's kernels
        super(GrootN17TorchFrontendRtxFused, self).__init__(
            checkpoint_path, num_views=num_views, embodiment_tag=embodiment_tag, device=device, weights=weights,
            fp8_layout="kn", image_embeds_from_pixels=True)

    # ── Weights ───────────────────────────────────────────────────────────

    def _load_weights(self) -> None:
        """What a prompt is prepared from. The weights of the products come from
        the checkpoint when they are made (:meth:`_make_weights`)."""
        get = self._tensor_getter()
        self._embed_tokens_w = get("backbone.model.model.language_model.embed_tokens.weight").half().contiguous()
        self._vit_pos_embed = get("backbone.model.model.visual.pos_embed.weight").float()

    def _make_weights(self, position: torch.Tensor, steps: int) -> None:
        """Every weight the kernels read, once per frontend."""
        from flash_rt.frontends.torch._groot_n17_fused_weights import _Held, backbone_weights
        from flash_rt.frontends.torch._groot_n17_fused_weights_sm89 import action_weights, balanced, in_order_of_use
        get, held = self._tensor_getter(), _Held()
        w = backbone_weights(balanced(get), held, position=position, vit_cos=self._vit_cos, vit_sin=self._vit_sin)
        w.update(action_weights(get, held, steps=steps, embodiment=self._embodiment_id))
        in_order_of_use(held, w)
        w["embed_tokens"] = self._embed_tokens_w.data_ptr()
        self._weights, self._weights_held = w, held
        torch.cuda.empty_cache()             # what the weights were made from

    # ── Prompt ────────────────────────────────────────────────────────────

    def _make(self, layout: dict, image: torch.Tensor, runs: list, placeholder: int, steps: int, aux: dict) -> None:
        from flash_rt.frontends.torch._groot_n17_fused_weights import rope_table
        from flash_rt.frontends.torch._groot_n17_fused_weights_sm89 import FusedBuffers
        from flash_rt.runtime.kernel_graph import StreamLaunches

        device = self.device
        self._kernels = P.load_kernels()
        self._make_weights(layout["pe_pos"], steps)
        self._buffers, self._host = FusedBuffers(device), _HostMemory()
        self._layout_tensors = [
            rope_table(layout["mrope_cos"], layout["mrope_sin"], P.TOKENS),
            *((mask.nonzero()[:, 0].to(torch.uint32).contiguous().to(device)) for mask in (~image, image))]
        rope, text_rows, image_rows = (t.data_ptr() for t in self._layout_tensors)
        self._dims = {"tokens": self.Se, "text_tokens": int((~image).sum()), "image_runs": runs, "steps": steps,
                      "t_rope": rope, "text_rows": text_rows, "image_rows": image_rows,
                      "vocabulary": self._embed_tokens_w.shape[0], "placeholder": placeholder}
        self._k_nsteps = steps
        self._stream = torch.cuda.Stream(device)
        # This frame's patches, token ids and features, for calls that bring none
        self._stage(aux)
        torch.cuda.synchronize()
        P.backbone(StreamLaunches(self._stream.cuda_stream), self._kernels, self._buffers.pointers, self._weights,
                   self._dims, frame=True)
        torch.cuda.synchronize()
        self._graphs: dict = {}
        self._graph("host")

    def _graph(self, source: str):
        """The call as a graph, made on first use; ``source`` as in the base class."""
        if source not in self._graphs:
            from flash_rt.runtime.kernel_graph import KernelGraph
            with torch.cuda.device(self.device):
                graph = KernelGraph()
                P.policy(graph, self._kernels, self._buffers.pointers, self._weights, self._dims,
                         host=self._host.pointers if source == "host" else None, frame=source == "device")
                self._graphs[source] = graph.build()
        return self._graphs[source]

    # ── Calls ─────────────────────────────────────────────────────────────

    def infer_pictures(self, pictures, state_normalized, *, initial_noise=None, input_ids=None):
        return super().infer_pictures(pictures, state_normalized, initial_noise=initial_noise,
                                      input_ids=input_ids).copy()          # the next call writes over the host memory

    infer_pictures.__doc__ = GrootN17TorchFrontendRtxFused.infer_pictures.__doc__


__all__ = ["GrootN17TorchFrontendRtxFusedSm89"]
