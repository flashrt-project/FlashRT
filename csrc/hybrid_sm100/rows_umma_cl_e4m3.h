// SPDX-License-Identifier: Apache-2.0
//
// C ABI of the tcgen05 rows GEMM of FP8 weights with BF16 activations (SM 10.0), next to csrc/hybrid_sm100/rows_umma_cl.h.
#pragma once

#include <cuda_runtime_api.h>

#ifdef __cplusplus
extern "C" {
#endif

// y[R, N] = x[R, K] . W[N, K]^T, R <= 16: FP8 (E4M3) weights as stored, BF16 rows as they are -- the product of
// frt_hy_rows_gemm in format FRT_HY_FP8. The split over blocks is frt_hy_rows_umma_cl's: a row's bits are a function of
// N, K and `ctas`, not of R or of the other rows; the FP32 sums run in another order than frt_hy_rows_gemm's.
typedef struct {
  const void* w;          // [N][K] E4M3, K % 128 == 0
  const void* x;          // BF16 [R][ldx], 16-byte aligned, ldx % 8 == 0
  int ldx;
  int R, N, K;
  const void* norm_w;     // null, or BF16 [K]: the product is of bf16(x * rsqrt(mean(x^2) + eps) * (offset + norm_w)),
  float eps, offset;      // frt_hy_rmsnorm_strided's values; K <= 5120, R <= FRT_HY_UMMA_E4M3_NORM_ROWS
  void* y;
  int ldy;
  int epilogue;           // FRT_HY_EPI_*
  int seg_end[4];
  float seg_scale[4];
  const void* row_scale;  // FP32 [N] or null
  int ctas;               // blocks per tile, 1..8; 0: by the shape
  int pdl;
} frt_hy_rows_umma_cl_e4m3_args;
#define FRT_HY_UMMA_E4M3_NORM_ROWS 4
int frt_hy_rows_umma_cl_e4m3(const frt_hy_rows_umma_cl_e4m3_args* a, cudaStream_t s);

// Experiments, as frt_hy_rows_umma_cl_knob: the knobs FRT_HY_UMMA_CL_STAGES .. _ISSUERS of this kernel (environment:
// FRT_HY_UMMA_E4M3_<name>). Only ISSUERS changes a value. Returns the old value.
int frt_hy_rows_umma_cl_e4m3_knob(int knob, int value);

#ifdef __cplusplus
}
#endif
