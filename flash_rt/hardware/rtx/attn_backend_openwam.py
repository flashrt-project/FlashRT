"""FlashRT — OpenWAM-alpha joint attention backend (RTX, sm90).

OpenWAM's MoT denoise layer runs ONE masked self-attention over the
concatenated [video(1080), action(32)] sequence plus two cross-attentions
into the (text + proprio) context. With the LIBERO deploy mask
(``attention_mask_mode=mutual`` + ``video_attention_mask_mode=
first_frame_causal``) the self-attention decomposes EXACTLY into two
unmasked attentions:

* ``owam_ff``    — first-frame video rows [0:120] attend only to
                   themselves (120 x 120);
* ``owam_joint`` — rows [video[120:], action] (992) attend to the full
                   [video, action] sequence (1112).

Unified-slab layout (zero concat copies)
----------------------------------------
Per role (Q/K/V/O) the backend owns ONE ``(1112, 3072)`` BF16 slab shared
by both self-attention sites and all 30 layers (attention is sequential
within a layer loop, so no per-layer storage is needed — same precedent
as ``ChameleonAttnBackend.Q_buf``). Row map::

    rows    0:120   first-frame video   (owam_ff Q/K/V/O)
    rows  120:1080  remaining video     (owam_joint Q / K/V)
    rows 1080:1112  action              (owam_joint Q / K/V)

``owam_ff`` uses the slab base; ``owam_joint`` uses Q/O at +120 rows and
K/V at the base. The pipeline's video GEMMs write rows 0:1080 and action
GEMMs rows 1080:1112, so both FA2 calls are pure pointer offsets.

Cross-attention K/V ARE per-layer (each block has its own k/v weights)
but are computed once per ``infer()`` and reused across all denoise
steps: the compact context (``seq_len`` text tokens + 1 proprio token)
is constant for the whole loop. Q/O cross slabs are shared.

All sites: MHA 24 heads x 128, non-causal, scale 128**-0.5, vendored
FA2 ``fwd_bf16`` (num_splits=1). Mask semantics adapted from OpenWAM
(Apache-2.0) ``openwam/model/architectures/utils/mask_modes.py`` and
``openwam/model/video_backbone/wan_backbone.py``.
"""

from __future__ import annotations

import logging

import torch

from flash_rt.hardware.backend import AttentionBackendBase, AttentionSpec

logger = logging.getLogger(__name__)

SITE_FF = "owam_ff"
SITE_JOINT = "owam_joint"
SITE_VCROSS = "wan_cross"
SITE_ACROSS = "act_cross"

_BF16 = torch.bfloat16


def make_openwam_attention_spec(
    *,
    num_layers: int = 30,
    num_heads: int = 24,
    head_dim: int = 128,
    video_tokens: int = 1080,
    first_frame_tokens: int = 120,
    action_tokens: int = 32,
    max_ctx: int = 513,
) -> AttentionSpec:
    """Build the 4-site OpenWAM attention spec (LIBERO deploy shapes)."""
    joint_q = video_tokens - first_frame_tokens + action_tokens
    joint_kv = video_tokens + action_tokens
    spec = AttentionSpec()
    spec.add_site(SITE_FF, num_layers=num_layers, num_q_heads=num_heads,
                  num_kv_heads=num_heads, head_dim=head_dim,
                  max_q_seq=first_frame_tokens, max_kv_seq=first_frame_tokens)
    spec.add_site(SITE_JOINT, num_layers=num_layers, num_q_heads=num_heads,
                  num_kv_heads=num_heads, head_dim=head_dim,
                  max_q_seq=joint_q, max_kv_seq=joint_kv)
    spec.add_site(SITE_VCROSS, num_layers=num_layers, num_q_heads=num_heads,
                  num_kv_heads=num_heads, head_dim=head_dim,
                  max_q_seq=video_tokens, max_kv_seq=max_ctx)
    spec.add_site(SITE_ACROSS, num_layers=num_layers, num_q_heads=num_heads,
                  num_kv_heads=num_heads, head_dim=head_dim,
                  max_q_seq=action_tokens, max_kv_seq=max_ctx)
    return spec


class OpenwamAttnBackend(AttentionBackendBase):
    """Unified-slab BF16 FA2 backend for the OpenWAM joint DiT loop.

    Owns every attention buffer; pointers are stable for the object's
    lifetime and safe to bake into CUDA graphs (keep the backend alive
    as long as any captured graph uses it).
    """

    def __init__(self, spec: AttentionSpec) -> None:
        super().__init__(spec)
        expected = {SITE_FF, SITE_JOINT, SITE_VCROSS, SITE_ACROSS}
        if set(spec.sites.keys()) != expected:
            raise ValueError(
                f"OpenwamAttnBackend expects sites {sorted(expected)}, "
                f"got {sorted(spec.sites.keys())}")
        s = spec.site(SITE_JOINT)
        self.num_layers = int(s.num_layers)
        self.num_heads_ = int(s.num_q_heads)
        self.head_dim_ = int(s.head_dim)
        if int(s.num_kv_heads) != self.num_heads_:
            raise ValueError("OpenWAM attention is MHA (num_kv_heads == num_q_heads)")
        if self.head_dim_ != 128:
            raise ValueError(f"head_dim must be 128, got {self.head_dim_}")
        self.row = self.num_heads_ * self.head_dim_          # 3072
        self.ff_rows = int(spec.site(SITE_FF).max_q_seq)     # 120
        self.joint_q_rows = int(s.max_q_seq)                 # 992
        self.joint_kv_rows = int(s.max_kv_seq)               # 1112
        self.video_rows = self.joint_kv_rows - int(spec.site(SITE_ACROSS).max_q_seq)
        self.action_rows = int(spec.site(SITE_ACROSS).max_q_seq)
        self.max_ctx = int(spec.site(SITE_VCROSS).max_kv_seq)
        self.scale = float(self.head_dim_) ** -0.5

        try:
            import flash_rt.flash_rt_fa2 as _fa2
        except ImportError as e:  # pragma: no cover
            raise RuntimeError(
                "OpenwamAttnBackend requires the vendored flash_rt_fa2 "
                "(bf16, head_dim 128). Rebuild with -DGPU_ARCH=90 "
                "-DFA2_DTYPES='bf16' -DFA2_HDIMS='128'.") from e
        if not hasattr(_fa2, "fwd_bf16"):
            raise RuntimeError(
                "flash_rt_fa2 lacks fwd_bf16; rebuild with "
                "-DFA2_DTYPES='bf16' -DFA2_HDIMS='128'.")
        self._fa2_fwd = _fa2.fwd_bf16

        dev = "cuda"
        # Shared self-attention slabs (see module docstring for the row map).
        self._sq = torch.zeros(self.joint_kv_rows, self.row, dtype=_BF16, device=dev)
        self._sk = torch.zeros_like(self._sq)
        self._sv = torch.zeros_like(self._sq)
        self._so = torch.zeros_like(self._sq)
        # Cross-attention: shared Q/O, per-layer cached K/V per stream.
        self._cq_v = torch.zeros(self.video_rows, self.row, dtype=_BF16, device=dev)
        self._co_v = torch.zeros_like(self._cq_v)
        self._cq_a = torch.zeros(self.action_rows, self.row, dtype=_BF16, device=dev)
        self._co_a = torch.zeros_like(self._cq_a)
        self._ck_v = torch.zeros(self.num_layers, self.max_ctx, self.row,
                                 dtype=_BF16, device=dev)
        self._cv_v = torch.zeros_like(self._ck_v)
        self._ck_a = torch.zeros_like(self._ck_v)
        self._cv_a = torch.zeros_like(self._ck_v)
        # FA2 LSE scratch (fp32, rows rounded up to 128).
        lse_rows = ((self.video_rows + 127) // 128) * 128
        self._lse = torch.zeros(1, self.num_heads_, lse_rows,
                                dtype=torch.float32, device=dev)

        logger.info(
            "OpenwamAttnBackend: L=%d %dh hd=%d video=%d(ff=%d) action=%d "
            "max_ctx=%d slabs=%.1f MB",
            self.num_layers, self.num_heads_, self.head_dim_, self.video_rows,
            self.ff_rows, self.action_rows, self.max_ctx,
            (self._sq.numel() * 4 + self._ck_v.numel() * 4
             + self._cq_v.numel() * 2 + self._cq_a.numel() * 2) * 2 / 2 ** 20)

    # ------------------------------------------------------------------

    def _check_layer(self, layer_idx: int) -> None:
        if not 0 <= layer_idx < self.num_layers:
            raise IndexError(
                f"layer_idx {layer_idx} out of range [0, {self.num_layers})")

    @property
    def row_bytes(self) -> int:
        return self.row * 2

    def get_slot_ptrs(self, site: str, layer_idx: int) -> dict[str, int]:
        self._check_layer(layer_idx)
        rb = self.row_bytes
        if site == SITE_FF:
            return {"Q": self._sq.data_ptr(), "K": self._sk.data_ptr(),
                    "V": self._sv.data_ptr(), "O": self._so.data_ptr()}
        if site == SITE_JOINT:
            off = self.ff_rows * rb
            return {"Q": self._sq.data_ptr() + off,
                    "K": self._sk.data_ptr(), "V": self._sv.data_ptr(),
                    "O": self._so.data_ptr() + off}
        if site == SITE_VCROSS:
            off = layer_idx * self.max_ctx * rb
            return {"Q": self._cq_v.data_ptr(), "O": self._co_v.data_ptr(),
                    "K": self._ck_v.data_ptr() + off,
                    "V": self._cv_v.data_ptr() + off}
        if site == SITE_ACROSS:
            off = layer_idx * self.max_ctx * rb
            return {"Q": self._cq_a.data_ptr(), "O": self._co_a.data_ptr(),
                    "K": self._ck_a.data_ptr() + off,
                    "V": self._cv_a.data_ptr() + off}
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
    "OpenwamAttnBackend", "make_openwam_attention_spec",
    "SITE_FF", "SITE_JOINT", "SITE_VCROSS", "SITE_ACROSS",
]