"""Ora attention on Jetson AGX Thor (SM 11.0): the AttentionSpec of the model and a pipeline-owned backend.

Sites (``make_ora_attention_spec``):

* ``vision``  -- the ViT's bidirectional attention within each camera image (16 heads x 72, 27 layers); one call per
  group of images with the same grid. FA4 (vendored CuTe-DSL forward, tcgen05) reading q / k / v straight out of the
  tower's interleaved qkv rows ``[N][3][heads][72]`` and writing ``[N][heads * 72]``.
* ``prefill`` -- causal GQA attention of R new decoder rows over the cached prefix plus themselves (16 / 4 heads x 256,
  8 layers), keys / values in the decoder's cache ``[layer][slot][kv_heads][256]``; FA4's bottom-right causal mask is
  the append semantics (row r sees slots < T - R + r + 1).
* ``rows``    -- decode / verification rows (<= 16): the split-KV rows kernel of the hybrid library, fused with the
  output gate inside the decoder's rows program (``frt_hy_attn_rows_gated``); listed for the spec, dispatched there.

Storage is pipeline-owned (``docs``: backend.py): the pipeline binds its buffers once (``bind_vision`` /
``bind_prefill``); ``run`` takes the active lengths and returns the output pointer. FA4 is required (no silent
fallback): construction raises if the runtime is not importable. FA4 launches on the current torch stream; ``run``
checks that ``stream`` is that stream. No call allocates (outputs bound, one split, no LSE).
"""
from __future__ import annotations

import torch

from flash_rt.hardware.backend import AttentionSpec


def make_ora_attention_spec(*, vision_groups, vision_heads: int, vision_head_dim: int, vision_layers: int,
                            heads: int, kv_heads: int, head_dim: int, attn_layers: int, max_rows: int,
                            max_seq: int, verify_rows: int = 16, vision_fa4: dict | None = None,
                            prefill_fa4: dict | None = None) -> AttentionSpec:
    """vision_groups: [(first row, images, patches per image)] of the tower's camera grids. vision_fa4 / prefill_fa4:
    FA4 forward options of the site (e.g. tile_mn); None: FA4's defaults."""
    spec = AttentionSpec()
    P = max(p for _, _, p in vision_groups)
    spec.add_site("vision", num_layers=vision_layers, num_q_heads=vision_heads, num_kv_heads=vision_heads,
                  head_dim=vision_head_dim, max_q_seq=P, batch_axis=max(n for _, n, _ in vision_groups),
                  extra={"kernel": "fa4", "groups": tuple(vision_groups), "fa4": dict(vision_fa4 or {})})
    spec.add_site("prefill", num_layers=attn_layers, num_q_heads=heads, num_kv_heads=kv_heads, head_dim=head_dim,
                  max_q_seq=max_rows, max_kv_seq=max_seq, causal=True,
                  extra={"kernel": "fa4", "fa4": dict(prefill_fa4 or {})})
    spec.add_site("rows", num_layers=attn_layers, num_q_heads=heads, num_kv_heads=kv_heads, head_dim=head_dim,
                  max_q_seq=verify_rows, max_kv_seq=max_seq, causal=True,
                  extra={"kernel": "frt_hy_attn_rows_gated"})
    return spec


class ThorAttnBackendOra:
    def __init__(self, spec: AttentionSpec):
        from flash_rt.hardware.thor import fa4_backend
        self.spec = spec
        self._fwd = fa4_backend.fa4_fwd()
        if self._fwd is None:
            raise RuntimeError("Ora on Thor needs the FA4 runtime (pip extra thor-fa4: nvidia-cutlass-dsl==4.5.1, "
                               f"quack-kernels==0.4.1): {fa4_backend.status()}")
        self._vision = None
        self._prefill = None

    def sites(self) -> tuple[str, ...]:
        return tuple(self.spec.sites)

    # ------------------------------------------------------------------------------------------ binding
    def bind_vision(self, qkv: torch.Tensor, out: torch.Tensor):
        """qkv [N, 3 * heads * hd] (rows as the tower writes them), out [N, heads * hd]; both stay allocated."""
        s = self.spec.site("vision")
        Hh, hd = s.num_q_heads, s.head_dim
        N = qkv.shape[0]
        assert qkv.shape[1] == 3 * Hh * hd and out.shape == (N, Hh * hd) and qkv.stride(1) == 1 and out.stride(1) == 1
        q3 = qkv.view(N, 3, Hh, hd)
        o4 = out.view(N, Hh, hd)
        calls = []
        for o0, n_img, P in s.extra["groups"]:
            sl = slice(o0, o0 + n_img * P)
            calls.append(tuple(q3[sl, i].view(n_img, P, Hh, hd) for i in range(3)) + (o4[sl].view(n_img, P, Hh, hd),))
        self._vision = (calls, hd ** -0.5, out, dict(s.extra.get("fa4", {})))

    def bind_prefill(self, q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, out: torch.Tensor,
                     scale: float):
        """q [Rm, heads, D], k_cache / v_cache [layers, slots, kv_heads, D], out [Rm, >= heads * D] (row stride)."""
        s = self.spec.site("prefill")
        H, D = s.num_q_heads, s.head_dim
        assert q.shape[1:] == (H, D) and k_cache.shape[2:] == (s.num_kv_heads, D) and out.stride(1) == 1
        o = out.as_strided((out.shape[0], H, D), (out.stride(0), D, 1))
        self._prefill = (q, k_cache, v_cache, o, scale, dict(s.extra.get("fa4", {})))

    def get_slot_ptrs(self, site: str, layer_idx: int) -> dict[str, int]:
        if site == "prefill" and self._prefill is not None:
            q, kc, vc, o = self._prefill[:4]
            return {"Q": q.data_ptr(), "K": kc[layer_idx].data_ptr(), "V": vc[layer_idx].data_ptr(), "O": o.data_ptr()}
        if site == "vision" and self._vision is not None:
            q, k, v, o = self._vision[0][0]
            return {"Q": q.data_ptr(), "K": k.data_ptr(), "V": v.data_ptr(), "O": self._vision[2].data_ptr()}
        raise KeyError(f"site {site!r} is not bound (or is dispatched by the pipeline)")

    # ------------------------------------------------------------------------------------------ dispatch
    def run(self, site: str, layer_idx: int, q_seq: int, *, kv_seq: int | None = None, stream: int = 0,
            state_nk=None, seqused=None, rows=None) -> int:
        """seqused (prefill): a device int32 [1] holding kv_seq, read by the kernel when it runs instead of a host
        value fixed at the launch (the call can then be part of a CUDA graph replayed at any context length).
        rows (prefill): (first row, k_cache, v_cache) -- the queries and the output are the rows from that one on
        of the bound buffers and the keys another sequence's caches (rows of several sequences in one program)."""
        if stream and stream != torch.cuda.current_stream().cuda_stream:
            raise ValueError("FA4 launches on the current torch stream; run() was given another stream")
        if site == "vision":
            calls, scale, out, kw = self._vision
            for q, k, v, o in calls:
                self._fwd(q, k, v, softmax_scale=scale, causal=False, out=o, **kw)
            return out.data_ptr()
        if site == "prefill":
            q, kc, vc, o, scale, kw = self._prefill
            if rows is not None:
                r0, kc, vc = rows
                q, o = q[r0:], o[r0:]
            R, T = q_seq, kv_seq
            if seqused is not None:
                self._fwd(q[:R].unsqueeze(0), kc[layer_idx].unsqueeze(0), vc[layer_idx].unsqueeze(0), seqused_k=seqused,
                          softmax_scale=scale, causal=True, out=o[:R].unsqueeze(0), **kw)
                return o.data_ptr()
            if T is None or T < R:
                raise ValueError("prefill: kv_seq (cached + new rows) must be >= q_seq")
            self._fwd(q[:R].unsqueeze(0), kc[layer_idx, :T].unsqueeze(0), vc[layer_idx, :T].unsqueeze(0),
                      softmax_scale=scale, causal=True, out=o[:R].unsqueeze(0), **kw)
            return o.data_ptr()
        raise KeyError(f"site {site!r} is dispatched inside the decoder's rows program, not by run()")
