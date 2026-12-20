// SPDX-License-Identifier: Apache-2.0
//
// C ABI of the SM80-only kernels of libflashrt_hybrid_sm80 (A100 / A800); the entries shared with the SM120 build
// are in hybrid_sm120/hybrid_sm120.h. Device pointers, a CUDA stream, 0 on success.
#pragma once

#include <cuda_runtime_api.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Long rows on the BF16 tensor cores: y[M][N] = epilogue(x[M][K] . w[N][K]^T), one FP32 accumulator per output (K in
// ascending 16-element steps), BF16 operands. w is a weight's exact BF16 image (hybrid_sm120.py nvfp4_bf16 / the E4M3
// values); scale [N] multiplies the accumulator per output column (segment scales and per-row scales), null: 1.
// K % 64 == 0, ldx % 8 == 0, ldy % 2 == 0, 16-byte aligned x and w.
typedef struct {
  const void* w;       // BF16 [N][K]
  const void* x;       // BF16 [M][ldx]
  int ldx;
  int M, N, K;
  void* y;             // BF16 [M][ldy]
  int ldy;
  const float* scale;  // FP32 [N] or null
  int epilogue;        // FRT_HY_EPI_BF16: y = bf16(acc * scale); FRT_HY_EPI_ADD: y = bf16(y + bf16(acc * scale))
  int tile;            // 0: by shape (whole waves over the SMs); else 10 * mw + nw: a block covers 64 mw rows x
                       // 32 nw columns (mw 3..4, nw 2..4)
} frt_hy_gemm_bf16_args;
int frt_hy_gemm_bf16(const frt_hy_gemm_bf16_args* a, cudaStream_t s);
// the tile frt_hy_gemm_bf16 takes for a shape (10 * mw + nw) and its blocks
int frt_hy_gemm_bf16_plan(int M, int N, int* blocks);

#ifdef __cplusplus
}
#endif
