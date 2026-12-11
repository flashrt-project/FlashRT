"""FlashRT — DreamZero causal KV-cache attention backend (RTX, sm90).

DreamZero's KV-cache inference path runs ONE unmasked self-attention per
layer (the blockwise-causal masks only apply in training / no-cache
paths). With the AgiBot deploy contract the attention decomposes as:

* ``dz_self``      — q = [new video (1760), action+state register (49)];
                     kv = [cached observation video K/V (0..6160 rows),
                     new video K/V, register K/V]. Only video K/V are
                     cached; the register rides the slab tail and is
                     overwritten by the next prefill.
* ``dz_cross_txt`` — I2V cross-attn into the 512-row text context;
* ``dz_cross_img`` — I2V cross-attn into the 257-row CLIP context.
  The two cross outputs are SUMMED before the o projection (upstream
  ``WanI2VCrossAttention``), so the img site writes a second O slab.

Slab layout (zero concat copies)
--------------------------------
Per CFG branch (cond / uncond) and layer the backend owns a K and V
cache slab of ``(7969, 5120)`` BF16 rows. Row map for a forward with
``cache_rows = C``::

    rows      0:C        cached observation video K/V
    rows      C:C+1760   new video K/V (written by the qkv GEMMs)
    rows C+1760:C+1809   register K/V (denoise only)

``cache_rows`` advances 0 -> 880 -> 2640 -> 4400 -> 6160 across the AR
cycle (reset at local_attn_size 9); the denoised video never enters the
cache, so the next prefill overwrites the denoise's new-video rows.
Self-attn Q/O and cross Q/O/O2 are shared across layers and branches
(attention is sequential within the layer loop). Cross K/V are
per-layer per-branch, computed once per call by
``dreamzero_context_forward``.

All sites: MHA 40 heads x 128, non-causal, scale 128**-0.5, vendored
FA2 ``fwd_bf16``. Cache semantics adapted from DreamZero (Apache-2.0)
``groot/vla/model/dreamzero/modules/wan_video_dit_action_casual_chunk.py``
(``CausalWanSelfAttention`` kv_cache branch).
"""

from __future__ import annotations

import logging

import torch

from flash_rt.hardware.backend import AttentionBackendBase, AttentionSpec

logger = logging.getLogger(__name__)

SITE_SELF = "dz_self"
SITE_CTXT = "dz_cross_txt"
SITE_CIMG = "dz_cross_img"

_BF16 = torch.bfloat16


def make_dreamzero_attention_spec(
    *,
    num_layers: int = 40,
    num_heads: int = 40,
    head_dim: int = 128,
    max_q: int = 1809,
    max_kv: int = 7969,
    text_ctx: int = 512,
    img_ctx: int = 257,
) -> AttentionSpec:
    """Build the 3-site DreamZero attention spec (AgiBot deploy shapes)."""
    spec = AttentionSpec()
    spec.add_site(SITE_SELF, num_layers=num_layers, num_q_heads=num_heads,
                  num_kv_heads=num_heads, head_dim=head_dim,
                  max_q_seq=max_q, max_kv_seq=max_kv)
    spec.add_site(SITE_CTXT, num_layers=num_layers, num_q_heads=num_heads,
                  num_kv_heads=num_heads, head_dim=head_dim,
                  max_q_seq=max_q, max_kv_seq=text_ctx)
    spec.add_site(SITE_CIMG, num_layers=num_layers, num_q_heads=num_heads,
                  num_kv_heads=num_heads, head_dim=head_dim,
                  max_q_seq=max_q, max_kv_seq=img_ctx)
    return spec


class DreamzeroAttnBackend(AttentionBackendBase):
    """Per-branch KV-cache BF16 FA2 backend for the DreamZero causal loop.

    Owns every attention buffer; pointers are stable for the object's
    lifetime and safe to bake into CUDA graphs (keep the backend alive
    as long as any captured graph uses it).
    """

    def __init__(self, spec: AttentionSpec, *, num_branches: int = 2) -> None:
        super().__init__(spec)
        expected = {SITE_SELF, SITE_CTXT, SITE_CIMG}
        if set(spec.sites.keys()) != expected:
            raise ValueError(
                f"DreamzeroAttnBackend expects sites {sorted(expected)}, "
                f"got {sorted(spec.sites.keys())}")
        s = spec.site(SITE_SELF)
        self.num_layers = int(s.num_layers)
        self.num_heads_ = int(s.num_q_heads)
        self.head_dim_ = int(s.head_dim)
        if int(s.num_kv_heads) != self.num_heads_:
            raise ValueError("DreamZero attention is MHA (num_kv_heads == num_q_heads)")
        if self.head_dim_ != 128:
            raise ValueError(f"head_dim must be 128, got {self.head_dim_}")
        self.num_branches = int(num_branches)
        self.row = self.num_heads_ * self.head_dim_          # 5120
        self.max_q = int(s.max_q_seq)                        # 1809
        self.max_kv = int(s.max_kv_seq)                      # 7969
        self.text_ctx = int(spec.site(SITE_CTXT).max_kv_seq)  # 512
        self.img_ctx = int(spec.site(SITE_CIMG).max_kv_seq)   # 257
        self.scale = float(self.head_dim_) ** -0.5

        try:
            import flash_rt.flash_rt_fa2 as _fa2
        except ImportError as e:  # pragma: no cover
            raise RuntimeError(
                "DreamzeroAttnBackend requires the vendored flash_rt_fa2 "
                "(bf16, head_dim 128). Rebuild with -DGPU_ARCH=90 "
                "-DFA2_DTYPES='bf16' -DFA2_HDIMS='128'.") from e
        if not hasattr(_fa2, "fwd_bf16"):
            raise RuntimeError(
                "flash_rt_fa2 lacks fwd_bf16; rebuild with "
                "-DFA2_DTYPES='bf16' -DFA2_HDIMS='128'.")
        self._fa2_fwd = _fa2.fwd_bf16

        dev = "cuda"
        # Shared self-attn Q/O and cross Q/O/O2 (row map in docstring).
        self._sq = torch.zeros(self.max_q, self.row, dtype=_BF16, device=dev)
        self._so = torch.zeros_like(self._sq)
        self._cq = torch.zeros_like(self._sq)
        self._co = torch.zeros_like(self._sq)
        self._co2 = torch.zeros_like(self._sq)
        # Per-branch per-layer self-attn KV cache slabs.
        self._ck = [torch.zeros(self.num_layers, self.max_kv, self.row,
                                dtype=_BF16, device=dev)
                    for _ in range(self.num_branches)]
        self._cv = [torch.zeros_like(self._ck[0])
                    for _ in range(self.num_branches)]
        # Per-branch per-layer cross K/V (text + CLIP).
        self._ck_txt = [torch.zeros(self.num_layers, self.text_ctx, self.row,
                                    dtype=_BF16, device=dev)
                        for _ in range(self.num_branches)]
        self._cv_txt = [torch.zeros_like(self._ck_txt[0])
                        for _ in range(self.num_branches)]
        self._ck_img = [torch.zeros(self.num_layers, self.img_ctx, self.row,
                                    dtype=_BF16, device=dev)
                        for _ in range(self.num_branches)]
        self._cv_img = [torch.zeros_like(self._ck_img[0])
                        for _ in range(self.num_branches)]
        # FA2 LSE scratch (fp32, rows rounded up to 128).
        lse_rows = ((self.max_q + 127) // 128) * 128
        self._lse = torch.zeros(1, self.num_heads_, lse_rows,
                                dtype=torch.float32, device=dev)

        logger.info(
            "DreamzeroAttnBackend: L=%d %dh hd=%d branches=%d max_q=%d "
            "max_kv=%d ctx=%d+%d slabs=%.2f GB",
            self.num_layers, self.num_heads_, self.head_dim_,
            self.num_branches, self.max_q, self.max_kv,
            self.text_ctx, self.img_ctx,
            (self._ck[0].numel() * 2 * self.num_branches
             + self._ck_txt[0].numel() * 2 * self.num_branches
             + self._ck_img[0].numel() * 2 * self.num_branches
             + self._sq.numel() * 5) * 2 / 2 ** 30)

    # ------------------------------------------------------------------

    def _check_layer(self, layer_idx: int) -> None:
        if not 0 <= layer_idx < self.num_layers:
            raise IndexError(
                f"layer_idx {layer_idx} out of range [0, {self.num_layers})")

    def _check_branch(self, branch: int) -> None:
        if not 0 <= branch < self.num_branches:
            raise IndexError(
                f"branch {branch} out of range [0, {self.num_branches})")

    @property
    def row_bytes(self) -> int:
        return self.row * 2

    def get_slot_ptrs(self, site: str, layer_idx: int,
                      branch: int = 0) -> dict[str, int]:
        self._check_layer(layer_idx)
        self._check_branch(branch)
        rb = self.row_bytes
        if site == SITE_SELF:
            off = layer_idx * self.max_kv * rb
            return {"Q": self._sq.data_ptr(), "O": self._so.data_ptr(),
                    "K": self._ck[branch].data_ptr() + off,
                    "V": self._cv[branch].data_ptr() + off}
        if site == SITE_CTXT:
            off = layer_idx * self.text_ctx * rb
            return {"Q": self._cq.data_ptr(), "O": self._co.data_ptr(),
                    "K": self._ck_txt[branch].data_ptr() + off,
                    "V": self._cv_txt[branch].data_ptr() + off}
        if site == SITE_CIMG:
            off = layer_idx * self.img_ctx * rb
            return {"Q": self._cq.data_ptr(), "O": self._co2.data_ptr(),
                    "K": self._ck_img[branch].data_ptr() + off,
                    "V": self._cv_img[branch].data_ptr() + off}
        raise KeyError(f"unknown site {site!r}")

    # ------------------------------------------------------------------

    def run(self, site: str, layer_idx: int, q_seq: int, *,
            kv_seq: int | None = None, stream: int = 0,
            branch: int = 0) -> int:
        self._check_layer(layer_idx)
        s = self._spec.site(site)
        if kv_seq is None:
            kv_seq = q_seq
        if not 0 < q_seq <= int(s.max_q_seq):
            raise ValueError(f"{site}: q_seq {q_seq} > max {s.max_q_seq}")
        if not 0 < kv_seq <= int(s.max_kv_seq):
            raise ValueError(f"{site}: kv_seq {kv_seq} > max {s.max_kv_seq}")
        ptrs = self.get_slot_ptrs(site, layer_idx, branch=branch)
        q, k, v, o = ptrs["Q"], ptrs["K"], ptrs["V"], ptrs["O"]
        r, hd = self.row, self.head_dim_
        self._fa2_fwd(
            q, k, v, o, self._lse.data_ptr(), 0, 0,
            batch=1, seqlen_q=q_seq, seqlen_k=kv_seq,
            num_heads_q=self.num_heads_, num_heads_kv=self.num_heads_,
            head_dim=hd,
            q_strides=(q_seq * r, r, hd),
            k_strides=(kv_seq * r, r, hd),
            v_strides=(kv_seq * r, r, hd),
            o_strides=(q_seq * r, r, hd),
            softmax_scale=self.scale, num_sms=0, stream=stream)
        return o


__all__ = [
    "DreamzeroAttnBackend", "make_dreamzero_attention_spec",
    "SITE_SELF", "SITE_CTXT", "SITE_CIMG",
]