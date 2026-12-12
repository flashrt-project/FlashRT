"""FlashRT — RDT2-FM flow-expert attention backend (RTX, sm90).

The RDT2 flow expert runs two attentions per block over its 28-token
sequence (24 action + 4 register):

* ``rdt_self``  — unmasked self-attention, 28 x 28;
* ``rdt_cross`` — unmasked cross-attention into the Qwen2.5-VL-7B
                  per-layer K/V cache (28 x ctx). Expert layer i reads
                  VLM layer i (``selected_layers`` [0..13]); the cache
                  is staged into the per-layer K/V slabs once per
                  ``infer()`` and reused across all 5 denoise steps.

Both sites are GQA: 8 Q heads / 4 KV heads of dim 128. FA2 maps Q head
h to KV head h // 2 — exactly the grouping of upstream ``repeat_kv``
(expand + reshape), so no K/V head materialization is needed.

Slab layout: self Q/O are (28, 1024), self K/V (28, 512); cross Q/O
(28, 1024) shared across layers; cross K/V per-layer
(14, max_ctx, 512), exposed as the ``cross_k`` / ``cross_v`` tensors so
the frontend can stage the VLM cache eagerly before graph replay
(stable pointers — the DreamZero stale-pointer lesson).

All sites: non-causal, scale 128**-0.5, vendored FA2 ``fwd_bf16``.
Attention math adapted from RDT2 (Apache-2.0, thu-ml/RDT2)
``models/rdt/attention.py``.
"""

from __future__ import annotations

import logging

import torch

from flash_rt.hardware.backend import AttentionBackendBase, AttentionSpec

logger = logging.getLogger(__name__)

SITE_SELF = "rdt_self"
SITE_CROSS = "rdt_cross"

_BF16 = torch.bfloat16


def make_rdt2_attention_spec(
    *,
    num_layers: int = 14,
    num_q_heads: int = 8,
    num_kv_heads: int = 4,
    head_dim: int = 128,
    seq_len: int = 28,
    max_ctx: int = 2048,
) -> AttentionSpec:
    """Build the 2-site RDT2-FM attention spec (deploy shapes)."""
    spec = AttentionSpec()
    spec.add_site(SITE_SELF, num_layers=num_layers, num_q_heads=num_q_heads,
                  num_kv_heads=num_kv_heads, head_dim=head_dim,
                  max_q_seq=seq_len, max_kv_seq=seq_len)
    spec.add_site(SITE_CROSS, num_layers=num_layers, num_q_heads=num_q_heads,
                  num_kv_heads=num_kv_heads, head_dim=head_dim,
                  max_q_seq=seq_len, max_kv_seq=max_ctx)
    return spec


class Rdt2AttnBackend(AttentionBackendBase):
    """BF16 FA2 backend for the RDT2-FM flow-expert denoise loop.

    Owns every attention buffer; pointers are stable for the object's
    lifetime and safe to bake into CUDA graphs (keep the backend alive
    as long as any captured graph uses it).
    """

    def __init__(self, spec: AttentionSpec) -> None:
        super().__init__(spec)
        expected = {SITE_SELF, SITE_CROSS}
        if set(spec.sites.keys()) != expected:
            raise ValueError(
                f"Rdt2AttnBackend expects sites {sorted(expected)}, "
                f"got {sorted(spec.sites.keys())}")
        s = spec.site(SITE_SELF)
        self.num_layers = int(s.num_layers)
        self.num_q_heads_ = int(s.num_q_heads)
        self.num_kv_heads_ = int(s.num_kv_heads)
        self.head_dim_ = int(s.head_dim)
        if self.num_q_heads_ % self.num_kv_heads_ != 0:
            raise ValueError("num_q_heads must be divisible by num_kv_heads")
        if self.head_dim_ != 128:
            raise ValueError(f"head_dim must be 128, got {self.head_dim_}")
        self.q_row = self.num_q_heads_ * self.head_dim_     # 1024
        self.kv_row = self.num_kv_heads_ * self.head_dim_   # 512
        self.seq_rows = int(s.max_q_seq)                    # 28
        self.max_ctx = int(spec.site(SITE_CROSS).max_kv_seq)
        self.scale = float(self.head_dim_) ** -0.5

        try:
            import flash_rt.flash_rt_fa2 as _fa2
        except ImportError as e:  # pragma: no cover
            raise RuntimeError(
                "Rdt2AttnBackend requires the vendored flash_rt_fa2 "
                "(bf16, head_dim 128). Rebuild with -DGPU_ARCH=90 "
                "-DFA2_DTYPES='bf16' -DFA2_HDIMS='128'.") from e
        if not hasattr(_fa2, "fwd_bf16"):
            raise RuntimeError(
                "flash_rt_fa2 lacks fwd_bf16; rebuild with "
                "-DFA2_DTYPES='bf16' -DFA2_HDIMS='128'.")
        self._fa2_fwd = _fa2.fwd_bf16

        dev = "cuda"
        # Self-attention slabs (shared across layers; attention is
        # sequential within the layer loop).
        self._sq = torch.zeros(self.seq_rows, self.q_row, dtype=_BF16, device=dev)
        self._sk = torch.zeros(self.seq_rows, self.kv_row, dtype=_BF16, device=dev)
        self._sv = torch.zeros_like(self._sk)
        self._so = torch.zeros_like(self._sq)
        # Cross-attention: shared Q/O, per-layer K/V staged per infer().
        self._cq = torch.zeros(self.seq_rows, self.q_row, dtype=_BF16, device=dev)
        self._co = torch.zeros_like(self._cq)
        self.cross_k = torch.zeros(self.num_layers, self.max_ctx, self.kv_row,
                                   dtype=_BF16, device=dev)
        self.cross_v = torch.zeros_like(self.cross_k)
        # FA2 LSE scratch (fp32, rows rounded up to 128).
        lse_rows = ((self.seq_rows + 127) // 128) * 128
        self._lse = torch.zeros(1, self.num_q_heads_, lse_rows,
                                dtype=torch.float32, device=dev)

        logger.info(
            "Rdt2AttnBackend: L=%d %dq/%dkv hd=%d seq=%d max_ctx=%d slabs=%.1f MB",
            self.num_layers, self.num_q_heads_, self.num_kv_heads_,
            self.head_dim_, self.seq_rows, self.max_ctx,
            (self._sq.numel() * 2 + self._sk.numel() * 2
             + self._cq.numel() * 2 + self.cross_k.numel() * 2) * 2 / 2 ** 20)

    # ------------------------------------------------------------------

    def _check_layer(self, layer_idx: int) -> None:
        if not 0 <= layer_idx < self.num_layers:
            raise IndexError(
                f"layer_idx {layer_idx} out of range [0, {self.num_layers})")

    @property
    def row_bytes(self) -> int:
        return self.q_row * 2

    def get_slot_ptrs(self, site: str, layer_idx: int) -> dict[str, int]:
        self._check_layer(layer_idx)
        if site == SITE_SELF:
            return {"Q": self._sq.data_ptr(), "K": self._sk.data_ptr(),
                    "V": self._sv.data_ptr(), "O": self._so.data_ptr()}
        if site == SITE_CROSS:
            off = layer_idx * self.max_ctx * self.kv_row * 2
            return {"Q": self._cq.data_ptr(), "O": self._co.data_ptr(),
                    "K": self.cross_k.data_ptr() + off,
                    "V": self.cross_v.data_ptr() + off}
        raise KeyError(f"unknown site {site!r}")

    # ------------------------------------------------------------------

    def run(self, site: str, layer_idx: int, q_seq: int, *,
            kv_seq: int | None = None, stream: int = 0,
            state_nk: int | None = None) -> int:
        self._check_layer(layer_idx)
        s = self._spec.site(site)
        if kv_seq is None:
            kv_seq = q_seq
        if not 0 < q_seq <= int(s.max_q_seq):
            raise ValueError(f"{site}: q_seq {q_seq} > max {s.max_q_seq}")
        if not 0 < kv_seq <= int(s.max_kv_seq):
            raise ValueError(f"{site}: kv_seq {kv_seq} > max {s.max_kv_seq}")
        ptrs = self.get_slot_ptrs(site, layer_idx)
        q, k, v, o = ptrs["Q"], ptrs["K"], ptrs["V"], ptrs["O"]
        qr, kr, hd = self.q_row, self.kv_row, self.head_dim_
        self._fa2_fwd(
            q, k, v, o, self._lse.data_ptr(), 0, 0,
            batch=1, seqlen_q=q_seq, seqlen_k=kv_seq,
            num_heads_q=self.num_q_heads_, num_heads_kv=self.num_kv_heads_,
            head_dim=hd,
            q_strides=(q_seq * qr, qr, hd),
            k_strides=(kv_seq * kr, kr, hd),
            v_strides=(kv_seq * kr, kr, hd),
            o_strides=(q_seq * qr, qr, hd),
            softmax_scale=self.scale, num_sms=0, stream=stream)
        return o


__all__ = ["Rdt2AttnBackend", "make_rdt2_attention_spec",
           "SITE_SELF", "SITE_CROSS"]