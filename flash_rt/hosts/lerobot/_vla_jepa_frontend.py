"""The VLA-JEPA frontend as LeRobot drives it.

The native frontend takes LIBERO's raw 256x256 frames, tokenizes the prompt itself and applies the checkpoint's
normalization. A LeRobot policy arrives with all three done, so :class:`HostVlaJepaMixin` starts the native pipeline
behind them: at the pictures the policy resized, the normalized state and the policy's own token ids; and it ends
before the postprocessing. It reads the pipeline's internals (its buffers, its stages, the prompt's geometry), so a
change there is followed here.
"""

from __future__ import annotations

import functools
import gc
from collections import OrderedDict

import torch

from flash_rt.frontends.torch import vla_jepa_rtx as native_module
from flash_rt.frontends.torch._qwen3_vl_vision_rtx import Qwen3VlVisionRtx
from flash_rt.models.vla_jepa.pipeline_rtx import VlaJepaRtxPipeline

PROMPTS = 16        # prompts kept on the device
WARMUPS = 3         # runs before a graph is captured, as the native frontend does

# what ``stage_prompt`` and ``set_embodied_positions`` leave behind for one prompt
_BUFFERS = ("input_ids", "mcos", "msin", "pos_embeds", "vcos", "vsin", "emb_idx", "h0")
_GEOMETRY = ("text_len", "vision_spans", "_tail_row0")


class _Pipeline(VlaJepaRtxPipeline):
    """The native pipeline between the policy's own pre- and postprocessing."""

    def preprocess_stage(self, stream: int) -> None:
        """The pictures as the policy resized them (``pre_area``) -> the processor's patches."""
        views, (height, width), (rows, columns), patch = self.num_views, self.resize_images_to, self.vis_grid, 16
        kernels = self._kernels()
        size = (rows * patch, columns * patch)
        tail = (2, patch, self.merge, float(self.img_mean), float(self.img_std), stream)
        if kernels.vla_frames_bicubic_patchify(self.pre_area.data_ptr(), self.pix.data_ptr(), views, 3, height, width,
                                               *size, *tail):
            return
        kernels.vla_frames_bicubic_resize(self.pre_area.data_ptr(), self.pre_bic.data_ptr(), views * 3, height, width,
                                          *size, stream)
        kernels.vla_frames_patchify(self.pre_bic.data_ptr(), self.pix.data_ptr(), views, 3, *size, *tail)

    def state_stage(self, stream: int) -> None:
        """The state comes normalized: it is written to ``state_norm``."""

    def postprocess_stage(self, stream: int) -> None:
        """The chunk is ``actions``, normalized: the policy's postprocessor follows."""


class HostVlaJepaMixin:
    """See the module's text; mixed in front of the native class."""

    holds_calibration = True        # nothing to calibrate: activation scales are computed in the graph

    def __init__(self, checkpoint_dir: str, *, bf16_vision: bool = False, **kwargs):
        """``bf16_vision``: the vision tower in BF16 too (the native pipeline runs it in NVFP4 whatever the precision
        of the rest)."""
        super().__init__(checkpoint_dir, qwen_dir=checkpoint_dir, device=f"cuda:{torch.cuda.current_device()}",
                         **kwargs)
        self._options = {**kwargs, "bf16_vision": bf16_vision}
        self.pipe.__class__ = _Pipeline
        if bf16_vision:
            native = self.pipe.vision
            self.pipe.vision = None
            self.pipe.vision = Qwen3VlVisionRtx(checkpoint_dir, device=native.device, fp8=False,
                                                attention_backend=native._attention_backend,
                                                bf16_backend=native._bf16_backend)
        self._prompts, self._staged, self._graphs = OrderedDict(), None, {}

    def lengthen(self, checkpoint_dir: str, seq_len: int) -> None:
        """Build the pipeline again, from the same weights, for prompts of up to ``seq_len`` tokens."""
        torch.cuda.synchronize()
        self._graphs.clear()
        self._prompts.clear()
        self.pipe = None
        gc.collect()
        torch.cuda.empty_cache()
        self.__init__(checkpoint_dir, **{**self._options, "seq_len": seq_len})

    def _build_tokenizer(self) -> None:
        self.processor = None       # the policy tokenizes

    def _load_norm_stats(self) -> None:
        self.state_mean = self.state_std = self.action_min = self.action_max = None     # the policy normalizes
        self.state_eps = 0.0

    def holds_prompt(self, prompt) -> bool:
        return prompt in self._prompts

    def add_prompt(self, prompt, ids, grid, embodied_token: int) -> None:
        """Keep ``prompt`` (any key) as the token ids [n] and the picture grid [views, 3] it stands for."""
        pipe = self.pipe
        self._staged = None
        pipe.stage_prompt(ids, grid)
        pipe.set_embodied_positions(embodied_token)
        self._prompts[prompt] = ({name: getattr(pipe, name).clone() for name in _BUFFERS},
                                 {name: getattr(pipe, name) for name in _GEOMETRY})
        self._staged = prompt
        while len(self._prompts) > PROMPTS:
            self._prompts.popitem(last=False)

    def _stage(self, prompt) -> None:
        self._prompts.move_to_end(prompt)
        if prompt != self._staged:
            buffers, geometry = self._prompts[prompt]
            for name, value in buffers.items():
                getattr(self.pipe, name).copy_(value)
            vars(self.pipe).update(geometry)
            self._staged = prompt

    def _captured(self):
        """The graph for the staged prompt's geometry (every prompt of up to ``seq_len`` tokens shares one)."""
        pipe = self.pipe
        geometry = (tuple(pipe.vision_spans), pipe._tail_row0)
        if geometry not in self._graphs:
            torch.cuda.current_stream().synchronize()
            with torch.cuda.stream(self._graph_stream):
                for _ in range(WARMUPS):
                    pipe.forward(stream=self._graph_stream.cuda_stream)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=self._graph_stream):
                pipe.forward()
            self._graphs[geometry] = graph
        return self._graphs[geometry]

    @torch.no_grad()
    def chunk(self, prompt, images, state, noise) -> torch.Tensor:
        """A kept prompt, pictures [views, 3, 224, 224] in [0, 1], the normalized state and the noise [chunk, width]
        -> the chunk [chunk, width] before the policy's postprocessing, in the caller's stream order."""
        pipe = self.pipe
        self._stage(prompt)
        pipe.pre_area.copy_(images)
        pipe.state_norm.copy_(state.view_as(pipe.state_norm))
        graph = self._captured()
        pipe.actions.copy_(noise)       # the graph integrates it in place
        graph.replay()
        return pipe.actions.float()


@functools.lru_cache(maxsize=None)
def host_frontend_class(native: type) -> type:
    """The native VLA-JEPA frontend class ``native`` as LeRobot drives it."""
    if not (isinstance(native, type) and issubclass(native, native_module.VlaJepaTorchFrontendRtx)):
        raise TypeError(f"{native!r} is not a VLA-JEPA frontend")
    return type(f"Host{native.__name__}", (HostVlaJepaMixin, native), {"__module__": __name__, "native": native})
