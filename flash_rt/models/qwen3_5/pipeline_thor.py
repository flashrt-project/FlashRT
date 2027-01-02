"""Qwen3.5-family hybrid decoder (gated DeltaNet + gated attention) on Jetson AGX Thor (SM 11.0).

The decoder program is the RTX one (models/qwen3_5/pipeline_rtx.py: ``rows(R, mode)``, COMMIT / PEEK / fold, the
same state layout and the same hybrid-library kernels, built for sm_110a by
:mod:`flash_rt.hardware.thor.hybrid_sm110`). What differs on Thor goes through here:

* long-row causal attention (prefill) through the Thor attention backend (``site="prefill"``: FA4 on tcgen05; the
  RTX kernel ``frt_hy_attn_prefill`` is built on mma.sync, which runs at a quarter of the tensor-core rate here);
* 9..16-row NVFP4 calls on cuBLASLt W4A4 (the rows FP4 kernel needs SM 12's warp-level block-scaled MMA): chosen by
  the model's ``LinearOptions.fp4_rows = 0`` (so no units copies: no decode gate|up + SiLU kernel either, which
  reads the units scales; its persistent form was slower on Thor's 20 SMs anyway);
* long-row attention prep with 8 rows per block (``frt_hy_attn_prep_rows``, same values);
* long rows: the input projections' per-row scales applied by their readers on load instead of an in-place pass
  (``_defer_rowscale``, same values);
* long DeltaNet runs in the two-kernel WY form (``frt_hy_gdn_recur_wyf``: the values of the three-kernel form without
  its S0 / v_new round trip through DRAM);
* long rows, ``DecoderOptions.fused_epilogues``: GEMMs (CUTLASS SM100) that take the next step into their epilogue,
  the same values without an intermediate's round trip through DRAM -- gate|up + SwiGLU + the down projection's
  NVFP4 operand (``frt_hy_gu_swiglu_fp4``), the per-row-scaled output projection + the residual update
  (``frt_hy_gemm_res_rowscale``).
"""
from __future__ import annotations

import ctypes

import torch

from flash_rt.hardware.blackwell import hybrid_sm120 as hy
from flash_rt.models.qwen3_5.pipeline_rtx import DecoderOptions, HybridDecoderRtx
from flash_rt.models.qwen3_5.weights_rtx import DecoderWeights


class HybridDecoderThor(HybridDecoderRtx):
    ROWS_FP4 = False   # a W4A4 rows GEMM on this target (SM 11.0: none; LinearOptions.fp4_rows must be 0)
    # the long-row attention reads the cache length on the device (kv_len + R, self.attn_len) instead of taking the
    # host's count at the launch: the long rows are then a fixed kernel sequence, which a CUDA graph can replay at any
    # context length (OraRtx captures the observation's rows where this is set)
    dynamic_prefill = False

    def __init__(self, w: DecoderWeights, max_seq: int, prefill_chunk: int = 1024, taps=(), device="cuda",
                 opt: DecoderOptions | None = None, attn=None):
        if opt is None or not opt.prefill_attn:
            raise ValueError("HybridDecoderThor: the long-row attention runs on the Thor backend (prefill_attn=True)")
        if opt.linear.fp4_rows and not self.ROWS_FP4:
            raise ValueError("HybridDecoderThor: no rows FP4 kernel on SM 11.0 (LinearOptions.fp4_rows must be 0)")
        if attn is None:
            raise ValueError("HybridDecoderThor needs the Thor attention backend (attn=ThorAttnBackendOra)")
        super().__init__(w, max_seq, prefill_chunk=prefill_chunk, taps=taps, device=device, opt=opt)
        g = self.g
        if not (g.heads == 4 * g.kv_heads and g.head_dim == 256):
            raise ValueError("the long-row attention path covers heads == 4 kv_heads, head_dim 256")
        self.attn = attn
        attn.bind_prefill(self.q, self.k_cache, self.v_cache, self.mix, self.scale)
        self.attn_len = torch.zeros(1, dtype=torch.int32, device=self.h.device)
        if opt.gdn_long == "wy":   # the two-kernel WY form (csrc/hybrid_sm110/gdn_wy_fused.cu): same values, no
            from flash_rt.hardware.blackwell import hybrid_sm120 as hy   # S0 / v_new round trip through DRAM
            if hy.lib().frt_hy_gdn_wyf_ws_bytes(self.Rm, g.lin_v_heads) > self.gdn_wy_ws.numel():
                raise RuntimeError("gdn_wyf workspace exceeds the WY workspace")
            self.gdn_wy_fn = "frt_hy_gdn_recur_wyf"
            if opt.seg_parallel and max(k * self._wy_run_bytes(self.Rm // k) for k in (2, 3, 4)) > self.gdn_wy_ws.numel():
                raise RuntimeError("gdn_wyf workspaces of runs side by side exceed the WY workspace")
        self._defer_rowscale()
        if opt.silu_table:   # the long-row gated norms' SiLU by lookup (same values)
            from flash_rt.hardware.thor import hybrid_sm110
            hybrid_sm110.use_silu_table(True, device)
        if opt.linear.rows_gu:
            raise ValueError("HybridDecoderThor: no units copies without the rows FP4 path (LinearOptions.rows_gu)")
        self.mlp_op = None
        if opt.fused_epilogues and opt.mlp_fused_quant and opt.norm_quant:
            self._mlp_gu_setup()

    def _mlp_gu_setup(self):
        """Buffers of the down projection's operand as the fused gate|up kernel writes it: the scratch's operand
        buffers hold gate|up's own operand, which that kernel is still reading."""
        sc = next((gm["gu"].scratch for gm in self.gemms if gm["gu"].scratch is not None), None)
        if sc is None:
            return
        I, mp = self.g.inter, (sc.max_rows + 127) // 128 * 128
        dev = self.h.device
        self.mlp_op = (torch.empty(sc.max_rows * I // 2, dtype=torch.uint8, device=dev),
                       torch.zeros(mp * ((I // 16 + 3) // 4 * 4), dtype=torch.uint8, device=dev),
                       torch.empty(1, dtype=torch.float32, device=dev), torch.empty(4, dtype=torch.float32, device=dev))

    def _out_fused(self, lin, R) -> bool:
        """The long-row output projection runs as frt_hy_gemm_res_rowscale (see _out_long)."""
        if lin is None or not self.opt.fused_epilogues:
            return False
        pw, d = lin.parts[0].w, lin.scratch
        return not (pw.dense_rows is not None or pw.N % 128 or pw.K % 128 or R > d.max_rows or self.h.stride(0) % 8
                    or ((pw.N + 127) // 128 * 128) * ((pw.K // 32 + 3) // 4 * 4) > d.unit_sf.numel())

    def _out_operand(self, lin, R, K):
        """(xq, xsf, xscale, alpha, seg) of lin's MXFP8 operand in the scratch, when lin is a fused output projection
        of K inputs that will read it; else None."""
        if not self._out_fused(lin, R) or lin.parts[0].w.K != K:
            return None
        d = lin.scratch
        return (d.xq.data_ptr(), d.xsf.data_ptr(), d.xscale.data_ptr(), d.alpha.data_ptr(),
                (ctypes.c_float * 4)(*lin.parts[0].w.seg_scale))

    def _out_long(self, lin, x, R, s):
        """Long rows of the per-row-scaled FP8 output projection: frt_hy_gemm_res_rowscale adds the scaled product
        into the residual in its epilogue, so the post norm reads h alone -- the values of the FP32 product +
        frt_hy_norm_quant's update without the product's round trip through DRAM (15 MB per layer at 920 rows). Its
        MXFP8 operand comes from the gated norm / attention gate when they wrote it (_prequant)."""
        pre, self._prequant = self._prequant, None
        if not self._out_fused(lin, R):
            if pre is not None:
                raise RuntimeError("output projection operand prepared for a path that did not run")
            return super()._out_long(lin, x, R, s)
        pw, d = lin.parts[0].w, lin.scratch
        if pre is not lin:
            seg = (ctypes.c_float * 4)(*pw.seg_scale)
            hy.call("frt_hy_lt_quant", pw.fmt, x.data_ptr(), x.stride(0), R, pw.K, d.rmax.data_ptr(),
                    d.xq.data_ptr(), d.xsf.data_ptr(), d.xscale.data_ptr(), seg, d.alpha.data_ptr(), s.cuda_stream, 1)
        hy.call("frt_hy_gemm_res_rowscale", d.xq.data_ptr(), d.xsf.data_ptr(), pw.data.data_ptr(), d.unit_sf.data_ptr(),
                d.alpha.data_ptr(), pw.row_scale.data_ptr(), self.h.data_ptr(), self.h.stride(0), R, pw.N, pw.K,
                s.cuda_stream, 1)
        return None, None

    def _mlp_long(self, L, gm, R, s) -> bool:
        """Long rows: frt_hy_gu_swiglu_fp4 (gate|up NVFP4 GEMM whose epilogue writes the down projection's static
        NVFP4 operand: the values of the gate|up GEMM + frt_hy_silu_mul_quant_static, without the BF16 product's
        round trip through DRAM), then the down GEMM on that operand. False (nothing done) for weights it does not
        cover: one static NVFP4 gate|up weight in one segment or gate / up segments, I % 128 == 0, K % 256 == 0."""
        if self.mlp_op is None or L.down_pqs is None:
            return False
        gu, dn = gm["gu"], gm["down"]
        if len(gu.parts) != 1 or len(dn.parts) != 1 or gu.scratch is None:
            return False
        pg, pd = gu.parts[0].w, dn.parts[0].w
        I = pg.N // 2
        segs = pg.segments
        if len(segs) == 1:
            ig, iu = 0, 0
        elif len(segs) == 2 and segs[0][0] == I and segs[0][1] is not None and segs[1][1] is not None:
            ig, iu = 0, 1
        else:
            return False
        if not (gu._static(pg) and dn._static(pd)) or I % 128 or pg.K % 256 or pd.K != I or R > gu.scratch.max_rows:
            return False
        d = gu.scratch
        xq, xsf, xs, al = self.mlp_op
        seg = (ctypes.c_float * 4)(*pd.seg_scale)
        hy.call("frt_hy_gu_swiglu_fp4", d.xq.data_ptr(), d.xsf.data_ptr(), pg.data.data_ptr(), pg.sf.data_ptr(),
                d.alpha.data_ptr() + 4 * ig, d.alpha.data_ptr() + 4 * iu, L.down_pqs.data_ptr(),
                pd.act_scale.data_ptr(), xq.data_ptr(), xsf.data_ptr(), xs.data_ptr(), al.data_ptr(), seg, R, I, pg.K,
                s.cuda_stream, 1)
        dn.long_prequant(self.h, R, hy.EPI_ADD, s, operand=(xq.data_ptr(), xsf.data_ptr(), al.data_ptr()))
        return True

    # long rows: 8 rows per block (frt_hy_attn_prep_rows: the one-row kernel's values without 18400 tiny blocks)
    ATTN_PREP_RB = 8
    _prequant = None   # the output projection whose MXFP8 operand the gated norm / attention gate wrote

    def _defer_rowscale(self):
        """Long rows: the input projections (qkvz / qkv: one per-row-scaled FP8 segment) leave their BF16 output
        unscaled and the readers form bf16(y * rs[n]) on load, the value frt_hy_rowscale_bf16 would have written in
        place (45 MB of traffic per layer at 920 rows). Readers: the conv run, the WY prep (gates), the gated norm,
        the attention prep and the attention gate; every long-row reader goes through these hooks."""
        if self.opt.gdn_long != "wy" or not self.opt.linear.rowscale_bf16:
            return
        for gm in self.gemms:
            for k in ("qkvz", "qkv"):
                lin = gm.get(k)
                if lin is None or len(lin.parts) != 1:
                    continue
                pw = lin.parts[0].w
                if pw.fmt == hy.FP8 and pw.row_scale is not None and len(pw.segments) == 1 and pw.segments[0][1] is None:
                    lin.defer_rowscale = True

    def _rs(self, lin, R, col=0):
        """Device pointer to the deferred row scales of lin's output from column col, or None (rows <= 16 take the
        rows GEMM, whose epilogue applies them)."""
        if R <= hy.Linear.ROWS_MAX or not lin.defer_rowscale:
            return None
        return lin.parts[0].w.row_scale.data_ptr() + 4 * col

    def rows(self, R, mode, pos3=False, parity=0, pending=None, snaps=(), last_row_out=False, bound=None, segs=None,
             run=1):
        if snaps and R > hy.Linear.ROWS_MAX and any(gm.get("qkvz") is not None and gm["qkvz"].defer_rowscale
                                                    for gm in self.gemms):
            raise ValueError("long rows with state snapshots read the projection outside the scaling readers")
        return super().rows(R, mode, pos3=pos3, parity=parity, pending=pending, snaps=snaps,
                            last_row_out=last_row_out, bound=bound, segs=segs, run=run)

    attn_runs_parallel = True      # FA4 and the rows prep keep no scratch between calls

    def _wy_run_bytes(self, R: int) -> int:
        if self.gdn_wy_fn != "frt_hy_gdn_recur_wyf":
            return super()._wy_run_bytes(R)
        return (int(hy.lib().frt_hy_gdn_wyf_ws_bytes(R, self.g.lin_v_heads)) + 255) // 256 * 256

    def _attn_prep(self, lin, R, *args):
        if R > hy.Linear.ROWS_MAX:
            hy.call("frt_hy_attn_prep_rows", *args[:-1], self.ATTN_PREP_RB, self._rs(lin, R), args[-1], 1)
        else:
            hy.call("frt_hy_attn_prep", *args, 1)

    def _gdn_conv_run(self, lin, R, *args):
        rs = self._rs(lin, R)
        if rs is None and not self._long_state("conv", R):
            return super()._gdn_conv_run(lin, R, *args)
        x, ldx, w, state, qk, qk_bf16, vb, ldv, R_, C, kh, mode, sh = args
        if qk_bf16 != 1 or mode != hy.COMMIT:
            raise ValueError("deferred row scales: committed runs with BF16 q / k only")
        hy.call("frt_hy_gdn_conv_run_rs", x, ldx, rs, w, state, qk, vb, ldv, R_, C, kh, sh, 1)

    def _gdn_wy(self, lin, R, ab_col, *args):
        if self.gdn_wy_fn != "frt_hy_gdn_recur_wyf":
            return super()._gdn_wy(lin, R, ab_col, *args)
        rs = self._rs(lin, R, ab_col) if self.ab_fused else None
        hy.call(self.gdn_wy_fn, *args[:-1], rs, args[-1], 1)

    def _gated_norm(self, lin, R, z_col, *args, to=None):
        rs = self._rs(lin, R, z_col)
        if rs is None and not self._long_state("gated", R):   # (without row scales: the generic kernel's values)
            return super()._gated_norm(lin, R, z_col, *args, to=to)
        o, z, ldz, w, out, R_, heads, eps, sh = args
        op = self._out_operand(to, R, heads * 128)
        if op is not None:   # straight into the output projection's MXFP8 operand (frt_hy_lt_quant's values)
            hy.call("frt_hy_gated_norm_rs_mx8", o, z, ldz, rs, w, R_, heads, eps, *op, sh, 1)
            self._prequant = to
        else:
            hy.call("frt_hy_gated_norm_rs", o, z, ldz, rs, w, out, R_, heads, eps, sh, 1)

    def _attn_gate(self, lin, R, *args, to=None):
        rs = self._rs(lin, R)
        if rs is None:
            return super()._attn_gate(lin, R, *args, to=to)
        o, qg, ldq, out, R_, heads, D, sh = args
        op = self._out_operand(to, R, heads * D)
        if op is not None:
            hy.call("frt_hy_attn_gate_rs_mx8", o, qg, ldq, rs, R_, heads, D, *op, sh, 1)
            self._prequant = to
        else:
            hy.call("frt_hy_attn_gate_rs", o, qg, ldq, rs, out, R_, heads, D, sh, 1)

    def _prefill_attn(self, j, R, T, sh, seg=None):
        if seg is not None:                                   # a run of rows on its sequence's caches
            r0, b, si = seg
            rows = (r0, b.k_cache, b.v_cache)
            if not self.dynamic_prefill:
                self.attn.run("prefill", j, R, kv_seq=T, stream=sh, rows=rows)
                return
            lens = self.__dict__.setdefault("attn_lens", {})
            if si not in lens:
                lens[si] = torch.zeros(1, dtype=torch.int32, device=self.h.device)
            if j == 0:
                torch.add(b.kv_len, R, out=lens[si])
            self.attn.run("prefill", j, R, stream=sh, seqused=lens[si], rows=rows)
            return
        if not self.dynamic_prefill:
            self.attn.run("prefill", j, R, kv_seq=T, stream=sh)
            return
        if j == 0:
            torch.add(self.kv_len, R, out=self.attn_len)      # the rows' keys: the cached ones and their own
        self.attn.run("prefill", j, R, stream=sh, seqused=self.attn_len)
