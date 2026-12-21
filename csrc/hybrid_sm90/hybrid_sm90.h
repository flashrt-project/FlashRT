// SPDX-License-Identifier: Apache-2.0
//
// C ABI of the SM90-only kernels of libflashrt_hybrid_sm90 (H100 / H200); the entries shared with the other builds
// are in hybrid_sm120/hybrid_sm120.h and hybrid_sm80/hybrid_sm80.h. Device pointers, a CUDA stream, 0 on success.
#pragma once

#include <cuda_runtime_api.h>
#include <stdint.h>

#include "hybrid_sm120/hybrid_sm120.h"
#include "hybrid_sm80/hybrid_sm80.h"

#ifdef __cplusplus
extern "C" {
#endif

// frt_hy_gemm_bf16 / frt_hy_gemm_s8 (hybrid_sm80.h: the same arguments, operands and epilogues) on warpgroup MMA with
// the operands and the output tile moved by TMA (csrc/hybrid_sm90/gemm.cu). INT8: the same values bit for bit (integer
// sums; the same FP32 epilogue). BF16: FP32 sums in the order wgmma takes them. `tile`: 0: by shape; else
// 1000 * groups + columns: a block covers 64 * groups rows (1..3) x `columns` output columns (128, 192, 256).
// Returns 1 for a call it does not take (shape, alignment): run the SM80 entry.
int frt_hy_gemm90_bf16(const frt_hy_gemm_bf16_args* a, cudaStream_t s);
int frt_hy_gemm90_s8(const frt_hy_gemm_s8_args* a, cudaStream_t s);
// the tile a shape takes (1000 * groups + columns) and its blocks; K in elements, format 0: BF16, 1: INT8, 2: FP8
int frt_hy_gemm90_plan(int M, int N, int K, int format, int* blocks);

// Long rows on the FP8 tensor cores (E4M3 x E4M3, FP32 accumulate, the INT8 rate):
//   y[m][n] = epilogue( (xq[m] . wq[n]) * (xs[m] * ws[n]) )
// wq [N][K]: E4M3 weights with FP32 row scales ws [N] -- an FP8 checkpoint's codes and row scales as they are;
// xq [M][ldx] / xs [M]: E4M3 activations with one scale per row (frt_hy_e4m3_quant_rows). The arguments are
// frt_hy_gemm_s8_args with wo = xo = null. The sum is one FP32 accumulator per output, k ascending in 32-element
// steps; the two scales are multiplied first, each FP32 operation rounded on its own.
int frt_hy_gemm90_e4m3(const frt_hy_gemm_s8_args* a, cudaStream_t s);
// E4M3 activations of BF16 rows x [R][ldx]: per row m = max |x|, xs = m / 448, xq [R][ldq] = e4m3(x * (448 / m))
// (round to nearest even, saturating; a zero row: xs = 0, xq = 0). K % 16 == 0, 16-byte aligned x and xq,
// ldx % 8 == 0, ldq % 16 == 0.
int frt_hy_e4m3_quant_rows(const void* x, int ldx, int R, int K, void* xq, int ldq, float* xs, cudaStream_t s);

// frt_hy_rows_gemm / frt_hy_rows_gemm_norm (hybrid_sm120.h: R <= 16 rows, weight-only, BF16 activations) for an FP8
// weight through the FP16 tensor-core format (csrc/hybrid_sm90/rows_f16.cu): the same arguments. The codes become
// FP16 exactly, in one instruction per two; the activations are converted to FP16 -- exactly when their magnitude is
// in [2^-17, 65504] or zero, and then the outputs are frt_hy_rows_gemm's bit for bit; a smaller one is rounded to a
// multiple of 2^-24, a larger one saturates. Returns 1 for a weight that is not FP8 (run the library entry).
int frt_hy_rows_f16(const frt_hy_rows_gemm_args* a, cudaStream_t s);
int frt_hy_rows_f16_norm(const frt_hy_rows_gemm_args* a, const void* norm_w, float eps, float offset, cudaStream_t s);
// frt_hy_rows_gu / frt_hy_rows_gu_norm for an FP8 gate | up weight w [2 I][K] with row scales [2 I], through FP16:
// act[r][c] = bf16(bf16(bf16(silu(g)) * u) * pqs[c]) with g, u the values frt_hy_rows_f16 gives for gate row c and
// up row I + c at one tile per block (the decode gate|up projection straight into the MLP activation; with the norm:
// frt_hy_rmsnorm_strided of the residual stream first). R <= 8 (norm: R <= 4, K <= 5120), I % 8 == 0,
// K % 128 == 0, K >= 1024.
int frt_hy_rows_f16_gu(const void* w, const float* row_scale, const void* x, int ldx, int R, int I, int K,
                       const void* pqs, void* act, int lda, cudaStream_t s, int pdl);
int frt_hy_rows_f16_gu_norm(const void* w, const float* row_scale, const void* x, int ldx, int R, int I, int K,
                            const void* pqs, void* act, int lda, const void* norm_w, float eps, float offset,
                            cudaStream_t s, int pdl);

#ifdef __cplusplus
}
#endif
