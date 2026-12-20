// SPDX-License-Identifier: Apache-2.0
//
// C ABI of the SM90-only kernels of libflashrt_hybrid_sm90 (H100 / H200); the entries shared with the other builds
// are in hybrid_sm120/hybrid_sm120.h and hybrid_sm80/hybrid_sm80.h. Device pointers, a CUDA stream, 0 on success.
#pragma once

#include <cuda_runtime_api.h>
#include <stdint.h>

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

#ifdef __cplusplus
}
#endif
