"""Qwen3.5-family vision tower on FlashRT kernels (RTX SM120).

Per block: LayerNorm (+ MXFP8 quantization) -> qkv GEMM (+ bias) -> 2D rotary in place -> attention (torch SDPA,
flash) -> proj GEMM (+ bias, added onto the residual stream by the GEMM) -> LayerNorm (+ quantization) -> fc1 GEMM
(+ bias) -> GELU (tanh) (+ quantization) -> fc2 GEMM (+ bias, onto the residual). Patch embedding is a GEMM over the
processor's flattened patches added onto the interpolated position embedding; the patch merger reads 4 rows as one.

GEMMs run through cuBLASLt (frt_hy_lt_gemm): MXFP8 (weights and activations E4M3 with a UE8M0 scale per 32, both
quantized by the same encoder) or BF16. The intermediate size is padded to a multiple of 32 (zero rows / columns).
Grid-dependent tensors (position embedding, rotary cos / sin, buffers) are made once per image grid and the whole
tower is captured as one CUDA graph per grid.
"""
from __future__ import annotations

import ctypes

import torch
import torch.nn.functional as F

from flash_rt.hardware.blackwell import hybrid_sm120 as hy

BF16, F32, U8 = torch.bfloat16, torch.float32, torch.uint8


def _p(t):
    return t.data_ptr() if t is not None else None


def _sf_bytes(rows: int, k: int) -> int:
    return (rows + 127) // 128 * ((k // 32 + 3) // 4) * 512


class _Q8:
    """An MXFP8 operand: E4M3 bytes [rows][k] and tiled UE8M0 block scales (padding rows 127)."""

    def __init__(self, rows: int, k: int, dev):
        self.rows, self.k = rows, k
        self.q = torch.empty(rows * k, dtype=U8, device=dev)
        self.sf = torch.full((_sf_bytes(rows, k),), 127, dtype=U8, device=dev)


class VisionRtx:
    def __init__(self, hf_vision, device="cuda", fp8: bool = True, max_grids: int = 4):
        m = hf_vision
        c = m.config
        self.m, self.dev, self.fp8, self.max_grids = m, torch.device(device), fp8, max_grids
        self.D, self.H = c.hidden_size, c.num_heads
        self.Dh = self.D // self.H
        self.I = c.intermediate_size
        self.Ip = (self.I + 31) // 32 * 32   # MXFP8 blocks of 32 along K; BF16 GEMMs are faster at 4320 than 4304
        self.merge = c.spatial_merge_size ** 2
        self.Dm = self.D * self.merge
        self.out_dim = c.out_hidden_size
        self.eps = 1e-6
        dev = self.dev
        self._scratch = dict(rmax=torch.empty(1 << 16, dtype=F32, device=dev),
                             xscale=torch.empty(1, dtype=F32, device=dev))
        self.one = torch.ones(1, dtype=F32, device=dev)
        # its own cuBLASLt workspace: the tower runs on a side stream while the prefill's GEMMs run (a shared
        # workspace raced: split-K state of two concurrent GEMMs, a hung kernel, 2026-12-18)
        self.ws = torch.empty(32 << 20, dtype=U8, device=dev)
        pe = m.patch_embed.proj
        self.Kp = pe.weight[0].numel()
        self.patch = self._linear(pe.weight.reshape(pe.weight.shape[0], -1), pe.bias)
        self.blocks = []
        for blk in m.blocks:
            mlp = blk.mlp
            w1, b1, w2 = mlp.linear_fc1.weight, mlp.linear_fc1.bias, mlp.linear_fc2.weight
            if self.Ip != self.I:   # zero rows / columns up to a multiple of 32
                w1 = torch.cat([w1, w1.new_zeros(self.Ip - self.I, self.D)])
                b1 = torch.cat([b1, b1.new_zeros(self.Ip - self.I)])
                w2 = torch.cat([w2, w2.new_zeros(self.D, self.Ip - self.I)], 1)
                if not fp8:   # the module keeps views of the padded weights (one copy in memory)
                    mlp.linear_fc1.weight.data = w1[: self.I]
                    mlp.linear_fc1.bias.data = b1[: self.I]
                    mlp.linear_fc2.weight.data = w2[:, : self.I]
            self.blocks.append(dict(
                ln1=(blk.norm1.weight, blk.norm1.bias), ln2=(blk.norm2.weight, blk.norm2.bias),
                qkv=self._linear(blk.attn.qkv.weight, blk.attn.qkv.bias),
                proj=self._linear(blk.attn.proj.weight, blk.attn.proj.bias),
                fc1=self._linear(w1, b1), fc2=self._linear(w2, mlp.linear_fc2.bias)))
        mg = m.merger
        self.mln = (mg.norm.weight, mg.norm.bias)
        self.mfc1 = self._linear(mg.linear_fc1.weight, mg.linear_fc1.bias)
        self.mfc2 = self._linear(mg.linear_fc2.weight, mg.linear_fc2.bias)
        self.graphs = {}
        self.pool = None

    # ------------------------------------------------------------------------------------------ weights
    def _linear(self, w, b):
        w = w.detach().to(self.dev, BF16).contiguous()
        N, K = w.shape
        d = dict(N=N, K=K, b=b.detach().to(self.dev, BF16).contiguous(), w=w)
        if self.fp8:
            q = _Q8(N, K, self.dev)
            self._quant(w, K, N, K, q)
            d["q"] = q
            del d["w"]
        return d

    def _quant(self, x, ldx, M, K, q: _Q8, stream=None):
        s = (stream or torch.cuda.current_stream()).cuda_stream
        hy.call("frt_hy_lt_quant", hy.FP8, _p(x), ldx, M, K, _p(self._scratch["rmax"]), _p(q.q), _p(q.sf),
                _p(self._scratch["xscale"]), None, None, s, 1)

    # ------------------------------------------------------------------------------------------ GEMM
    def _gemm(self, lin, x_bf16, ldx, xq: "_Q8 | None", M, y, ldy, accumulate=False):
        a = hy.LtGemmArgs()
        a.format = hy.FP8 if self.fp8 else hy.BF16
        if self.fp8:
            a.w, a.w_sf, a.x, a.ldx, a.x_sf = _p(lin["q"].q), _p(lin["q"].sf), _p(xq.q), lin["K"], _p(xq.sf)
        else:
            a.w, a.x, a.ldx = _p(lin["w"]), _p(x_bf16), ldx
        a.alpha = _p(self.one)
        a.M, a.N, a.K = M, lin["N"], lin["K"]
        a.y, a.ldy, a.out_f32, a.accumulate, a.bias = _p(y), ldy, 0, int(accumulate), _p(lin["b"])
        a.ws, a.ws_bytes = _p(self.ws), self.ws.numel()
        rc = hy.lib().frt_hy_lt_gemm(ctypes.byref(a), torch.cuda.current_stream().cuda_stream)
        if rc:
            raise RuntimeError(f"frt_hy_lt_gemm failed ({rc})")

    # ------------------------------------------------------------------------------------------ per grid
    def _prepare(self, key, channels):
        from transformers.models.qwen3_5 import modeling_qwen3_5 as M
        m, dev = self.m, self.dev
        grid = torch.tensor([key], device=dev)
        idx, wts = M.get_vision_interpolation_indices_and_weights(
            grid, num_grid_per_side=m.num_grid_per_side, mode=m.interpolation_mode,
            align_corners=m.interpolation_align_corners, spatial_merge_size=m.config.spatial_merge_size, kwargs={})
        position_ids = M.get_vision_position_ids(grid, m.spatial_merge_size, kwargs={})
        S = key[0] * key[1] * key[2]
        with torch.no_grad():
            pos = (m.pos_embed(idx) * wts[:, :, None]).sum(1).to(BF16).contiguous()
            cos, sin = m.rotary_pos_emb(torch.empty(S, self.D, device=dev, dtype=BF16), position_ids)
        g = dict(S=S, pix=torch.zeros(S, channels, dtype=BF16, device=dev), pos=pos,
                 cos=cos.float().contiguous(), sin=sin.float().contiguous(),
                 h=torch.empty(S, self.D, dtype=BF16, device=dev),
                 qkv=torch.empty(S, 3 * self.D, dtype=BF16, device=dev),
                 f1=torch.empty(S, self.Ip, dtype=BF16, device=dev),
                 mf1=torch.empty(S // self.merge, self.Dm, dtype=BF16, device=dev),
                 out=torch.empty(S // self.merge, self.out_dim, dtype=BF16, device=dev))
        if self.fp8:
            g.update(qp=_Q8(S, channels, dev), qd=_Q8(S, self.D, dev), qi=_Q8(S, self.Ip, dev),
                     qm=_Q8(S // self.merge, self.Dm, dev), qm2=_Q8(S // self.merge, self.Dm, dev))
        else:
            g["xn"] = torch.empty(S, self.D, dtype=BF16, device=dev)
            g["mx"] = torch.empty(S // self.merge, self.Dm, dtype=BF16, device=dev)
        return g

    def _forward(self, g):
        S, D, H, Dh = g["S"], self.D, self.H, self.Dh
        s = torch.cuda.current_stream().cuda_stream
        fp8 = self.fp8

        def ln(x, wb, merge=1, q=None, y=None, rows=S):
            hy.call("frt_hy_layernorm", _p(x), D, rows, D, _p(wb[0]), _p(wb[1]), self.eps, _p(y),
                    D if y is not None else 0, _p(q.q) if q else None, _p(q.sf) if q else None, merge, s, 1)

        # patch embedding onto the position embedding
        g["h"].copy_(g["pos"])
        if fp8:
            self._quant(g["pix"], g["pix"].shape[1], S, g["pix"].shape[1], g["qp"])
        self._gemm(self.patch, g["pix"], g["pix"].shape[1], g.get("qp"), S, g["h"], D, accumulate=True)
        qkv = g["qkv"]
        for b in self.blocks:
            if fp8:
                ln(g["h"], b["ln1"], q=g["qd"])
            else:
                ln(g["h"], b["ln1"], y=g["xn"])
            self._gemm(b["qkv"], g.get("xn"), D, g.get("qd"), S, qkv, 3 * D)
            hy.call("frt_hy_rotary_2d", _p(qkv), 3 * D, S, H, Dh, _p(g["cos"]), _p(g["sin"]), s, 1)
            q = qkv[:, :D].view(1, S, H, Dh).transpose(1, 2)
            k = qkv[:, D:2 * D].view(1, S, H, Dh).transpose(1, 2)
            v = qkv[:, 2 * D:].view(1, S, H, Dh).transpose(1, 2)
            o = F.scaled_dot_product_attention(q, k, v, scale=Dh ** -0.5).transpose(1, 2).reshape(S, D)
            if fp8:
                hy.call("frt_hy_act_quant", _p(o), o.stride(0), S, D, 0, 0, _p(g["qd"].q), _p(g["qd"].sf), s, 1)
            self._gemm(b["proj"], o, o.stride(0), g.get("qd"), S, g["h"], D, accumulate=True)
            if fp8:
                ln(g["h"], b["ln2"], q=g["qd"])
            else:
                ln(g["h"], b["ln2"], y=g["xn"])
            self._gemm(b["fc1"], g.get("xn"), D, g.get("qd"), S, g["f1"], self.Ip)
            hy.call("frt_hy_act_quant", _p(g["f1"]), self.Ip, S, self.Ip, 1, int(not fp8),
                    _p(g["qi"].q) if fp8 else None, _p(g["qi"].sf) if fp8 else None, s, 1)
            self._gemm(b["fc2"], g["f1"], self.Ip, g.get("qi"), S, g["h"], D, accumulate=True)
        # patch merger: 4 rows as one
        Sm = S // self.merge
        if fp8:
            ln(g["h"], self.mln, merge=self.merge, q=g["qm"])
        else:
            ln(g["h"], self.mln, y=g["mx"].view(S, D))
        self._gemm(self.mfc1, g.get("mx"), self.Dm, g.get("qm"), Sm, g["mf1"], self.Dm)
        hy.call("frt_hy_act_quant", _p(g["mf1"]), self.Dm, Sm, self.Dm, 2, int(not fp8),
                _p(g["qm2"].q) if fp8 else None, _p(g["qm2"].sf) if fp8 else None, s, 1)
        self._gemm(self.mfc2, g["mf1"], self.Dm, g.get("qm2"), Sm, g["out"], self.out_dim)
        return g["out"]

    @torch.no_grad()
    def __call__(self, pixel_values: torch.Tensor, grid) -> torch.Tensor:
        """Merged image embeddings [tokens, out_dim] (a graph-owned buffer: copy it out before the next call)."""
        key = tuple(int(x) for x in grid)
        e = self.graphs.get(key)
        if e is None:
            if len(self.graphs) >= self.max_grids:
                self.graphs.pop(next(iter(self.graphs)))
            g = self._prepare(key, pixel_values.shape[1])
            g["pix"].copy_(pixel_values)
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                self._forward(g)   # warm (cuBLASLt plans, SDPA)
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            if self.pool is None:
                self.pool = torch.cuda.graph_pool_handle()
            with torch.cuda.graph(graph, pool=self.pool):
                out = self._forward(g)
            e = self.graphs[key] = (g, out, graph)
        g, out, graph = e
        g["pix"].copy_(pixel_values)
        graph.replay()
        return out
