"""Reference / debugging execution of the Qwen3.5-family vision tower: the transformers module itself, replayed per
image grid as a CUDA graph. The frontend selects it with vision="hf" (to tell a vision-side difference from a
decoder-side one); the serving path is vision_rtx (FlashRT kernels, closer to FP32 than this module in BF16).
"""
from __future__ import annotations

import torch

BF16 = torch.bfloat16


class TransformersVisionGraphs:
    """The vision tower per image grid: the grid-dependent tensors (position interpolation, rotary ids, attention
    lengths) are computed once, patch embedding -> blocks -> merger is captured as a CUDA graph and replayed
    (same kernels as the eager module, so the same bits)."""

    def __init__(self, model, device, max_grids=4):
        self.m, self.dev, self.max_grids = model, device, max_grids
        self.graphs = {}
        self.pool = None

    @torch.no_grad()
    def __call__(self, pixel_values: torch.Tensor, grid) -> torch.Tensor:
        key = tuple(int(x) for x in grid)
        g = self.graphs.get(key)
        if g is None:
            if len(self.graphs) >= self.max_grids:
                self.graphs.pop(next(iter(self.graphs)))
            g = self.graphs[key] = self._capture(key, pixel_values.shape[1])
        buf, out, graph, _keep = g
        buf.copy_(pixel_values)
        graph.replay()
        return out

    def _capture(self, key, channels):
        from transformers.models.qwen3_5 import modeling_qwen3_5 as M
        m = self.m
        grid = torch.tensor([key], device=self.dev)
        idx, wts = M.get_vision_interpolation_indices_and_weights(
            grid, num_grid_per_side=m.num_grid_per_side, mode=m.interpolation_mode,
            align_corners=m.interpolation_align_corners, spatial_merge_size=m.config.spatial_merge_size, kwargs={})
        position_ids = M.get_vision_position_ids(grid, m.spatial_merge_size, kwargs={})
        cu, max_len = M.get_vision_attention_seqlens(grid, m.config, kwargs={})
        cu = cu.cpu()   # the SDPA path splits by cu_seqlens on the host
        pos = (m.pos_embed(idx) * wts[:, :, None]).sum(1)
        buf = torch.zeros(key[0] * key[1] * key[2], channels, dtype=BF16, device=self.dev)

        def fwd():
            h = m.patch_embed(buf)
            h = h + pos.to(h.dtype)
            pe = m.rotary_pos_emb(h, position_ids)
            h = h.reshape(h.shape[0], -1)
            for blk in m.blocks:
                h = blk(h, cu_seqlens=cu, max_seqlen=max_len, position_embeddings=pe)
            return m.merger(h)

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            fwd()
        torch.cuda.current_stream().wait_stream(s)
        graph = torch.cuda.CUDAGraph()
        if self.pool is None:
            self.pool = torch.cuda.graph_pool_handle()
        with torch.cuda.graph(graph, pool=self.pool):
            out = fwd()
        # tensors made outside the capture that the graph reads must outlive it
        return buf, out, graph, (pos, position_ids, idx, wts)
