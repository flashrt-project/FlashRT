"""The LaWAM frontend as LeRobot drives it.

The native frontend takes camera frames and a task and returns robot actions. LeRobot's processor has tokenised the
prompt and normalised the pictures before the policy is called, and un-normalises afterwards:
:class:`HostLawamMixin` takes what the policy takes (token ids, patch rows, the picture of the latent action model, the
noise, the action rate) and gives back the flow's sample. A graph is made for one prompt layout (its length, where the
pictures and the queries sit) and kept; a prompt of a layout that is known only has its embeddings written.

The flow's kernel computes 24 action rows. A policy that predicts fewer takes the first ones: the self-attention's
keys end at the policy's horizon, as LeRobot masks them, so the rows behind it take part in nothing. The class reads
the native frontend's and pipeline's internals (``B``, the flow kernel's op table, the kernels the pipeline
launches), so a change there is followed here.
"""

from __future__ import annotations

import collections
import contextlib
import functools
import math
import types

import torch

from flash_rt.frontends.torch import lawam_rtx as native_module
from flash_rt.models.lawam import pipeline_rtx as P

FLOW_ROWS = 24              # the action rows the flow's kernel computes
QUERY = -1                  # stands for a query's place in the token ids a prompt is given as
LAYOUTS_MAX = 16            # prompt layouts kept, about 100 MB each
PROMPT_BUCKET = 4           # the prompt lengths (in 64 rows, rounded up) the native GEMM plans were measured for
VIEWS = 2                   # and the cameras: 256 rows of the vision tower and 64 of its merger each


class _Kernels:
    """The model's kernel module as this pipeline launches it."""

    def __init__(self, module):
        self._module = module

    def __getattr__(self, name):
        return getattr(self._module, name)

    def preprocess_u8(self, *args) -> int:
        """The pictures come as patch rows: they are written where this kernel would write them."""
        return 0


@contextlib.contextmanager
def _plans(rows: int, views: int):
    """The native GEMM plans, also for a prompt of ``rows`` tokens and for ``views`` cameras. The native table has the
    shapes it was measured for and times the kernels of any other on first use, so two processes could compute with
    different ones."""
    plans = P.F16ACC_PLANS
    buckets = {PROMPT_BUCKET: (rows + 63) // 64, 4 * VIEWS: 4 * views, VIEWS: views}
    added = {(buckets[key[0]], *key[1:]): plan for key, plan in plans.items() if key[0] in buckets}
    added = {key: plan for key, plan in added.items() if key not in plans}
    plans.update(added)
    try:
        yield
    finally:
        for key in added:
            del plans[key]


def action_times(rows: int, width: int, hz: float) -> torch.Tensor:
    """The positional embedding of ``rows`` actions at ``hz`` a second."""
    t, half = torch.arange(rows, dtype=torch.float64) / hz, width // 2
    angles = t[:, None] * torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float64) / (half - 1))
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)


class HostLawamMixin:
    """See the module's text; mixed in front of the native class."""

    holds_calibration = True        # the tiers offered have no static activation scales

    def __init__(self, checkpoint_dir: str, *, views: int, horizon: int, **kwargs):
        self.policy_horizon = horizon
        self._layouts = collections.OrderedDict()
        super().__init__(checkpoint_dir, **kwargs)
        self.num_views = views      # read when a prompt's buffers are made (the native constructor takes two)
        self.lk = _Kernels(self.lk)
        self._ph_id = QUERY
        self._times, = (t for t in self._keep if t.data_ptr() == self.tables["pos"])
        self._hz = self.action_hz

    # ── prompts ──

    def _tokenize(self, task: str):
        """For the native ``set_prompt``: the prompt the host tokenised."""
        return self._host_prompt

    def _embeddings(self, ids: tuple) -> torch.Tensor:
        ids = torch.tensor(ids)
        queries = (ids == QUERY).nonzero().flatten()
        rows = self._embed_tokens[ids.clamp_min(0)].float()
        rows[queries] = torch.cat([self._act_query, self._flow_query])
        rows[ids == native_module._IMAGE_TOKEN] = 0.0
        return rows.to(torch.float16)

    def _alloc(self, S: int) -> None:
        super()._alloc(S)
        held = {t.data_ptr(): t for t in self._prompt_keep}
        B = self.B
        # the graph copies the noise from here: on the device, where the caller has it
        self.noise_host = torch.zeros(self.horizon, 32, device=self.device)
        self._current = types.SimpleNamespace(
            keep=self._prompt_keep, noise=self.noise_host, patches=held[B["vit"]["patch"]],
            picture=held[B["dino"]["patch"]], sample=held[B["dit"]["x"]],
            embeds=torch.empty(S, 2048, dtype=torch.float16, device=self.device), ids=None)
        self.llm["embeds"] = self._current.embeds.data_ptr()
        if self._dit_persistent and self.policy_horizon < FLOW_ROWS:
            ints = self._dit_ops[:, :64].view(torch.int32)
            own = (ints[:, P._I_KIND] == P._OP_ATTN) & (ints[:, P._I_KLD] == P.D_DIT)
            ints[own, P._I_KVLEN] = self.policy_horizon

    def _capture(self) -> None:
        stream = torch.cuda.Stream(self.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream), _plans(self.Se, self.num_views):
            self._forward(stream.cuda_stream, host_io=False)
            stream.synchronize()
            graph.capture_begin()
            self._forward(stream.cuda_stream, host_io=False)
            graph.capture_end()
        stream.synchronize()
        self.graph = self._current.graph = graph

    def _layout(self, ids: tuple) -> types.SimpleNamespace:
        marks = tuple(i if i in (QUERY, native_module._IMAGE_TOKEN) else None for i in ids)
        layout = self._layouts.get(marks)
        if layout is None:
            if len(self._layouts) >= LAYOUTS_MAX:
                torch.cuda.synchronize()
                self._layouts.popitem(last=False)
            self._host_prompt = torch.tensor(ids), torch.tensor([[1, 16, 16]] * self.num_views)
            self.set_prompt("a host's prompt", capture=False)
            self._current.embeds.copy_(self._embeddings(ids))
            self._current.ids = ids
            self._capture()
            layout = self._layouts[marks] = self._current
        self._layouts.move_to_end(marks)
        if layout.ids != ids:
            layout.embeds.copy_(self._embeddings(ids))
            layout.ids = ids
        return layout

    # ── a chunk ──

    @torch.no_grad()
    def predict(self, ids, patches, picture, noise, hz: float) -> torch.Tensor:
        """Token ids (:data:`QUERY` where a query goes), the pictures' patch rows [256 a camera, 1536] and the picture
        of the latent action model [3, 256, 256] as the policy takes them, noise [rows, 32], actions a second -> the
        flow's sample [horizon, 32], on the device in the caller's stream order."""
        layout = self._layout(tuple(ids))
        if hz != self._hz:
            self._times.copy_(action_times(self.horizon, P.D_DIT, hz))
            self._hz = hz
        # a still picture fills both frames of a patch; the native embedding has the two folded into one
        layout.patches.copy_(patches.view(-1, 3, 2, 256)[:, :, 0].flatten(1))
        layout.picture.copy_(picture.view(3, 16, 16, 16, 16).permute(1, 3, 0, 2, 4).reshape(256, 768))
        layout.noise[:self.policy_horizon].copy_(noise[:self.policy_horizon])
        layout.graph.replay()
        return layout.sample[:self.policy_horizon].clone()


@functools.lru_cache(maxsize=None)
def host_frontend_class(native: type) -> type:
    """The native LaWAM frontend class ``native`` as LeRobot drives it."""
    if not (isinstance(native, type) and issubclass(native, native_module.LawamTorchFrontendRtx)):
        raise TypeError(f"{native!r} is not a LaWAM frontend")
    return type(f"Host{native.__name__}", (HostLawamMixin, native), {"__module__": __name__, "native": native})
