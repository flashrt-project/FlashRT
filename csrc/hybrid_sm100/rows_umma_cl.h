// SPDX-License-Identifier: Apache-2.0
//
// C ABI of the tcgen05 rows GEMM with a CTA cluster per output tile (SM 10.0), next to csrc/hybrid_sm100/rows_umma.h.
#pragma once

#include <cuda_runtime_api.h>

#ifdef __cplusplus
extern "C" {
#endif

// epilogue, besides FRT_HY_EPI_F32 / _BF16 / _ADD (hybrid_sm120.h): the NVFP4 operand of the product after a gated MLP's
// [gate | up] (N = 2 I): the values frt_hy_silu_quant_rows_fp4_static makes from this product's BF16 rows
#define FRT_HY_UMMA_CL_SWIGLU_FP4 16
// ... or its BF16 rows, bf16(bf16(silu(gate)) * up) (frt_hy_silu_mul's values), times pqs where given
// (frt_hy_silu_mul_scaled's)
#define FRT_HY_UMMA_CL_SWIGLU_BF16 17

// y[R, N] = act[R, K] . W[N, K]^T, R <= 16: the operands, scales and formats of frt_hy_rows_umma in mode FRT_HY_UMMA_Q
// (csrc/hybrid_sm100/rows_umma.h). A 128-row tile of W belongs to one cluster of `ctas` blocks, which split its K evenly
// and add their sums in block order through distributed shared memory: a row's bits are a function of N, K, the format
// and `ctas`, not of R or of the other rows. They are not frt_hy_rows_umma's bits (another split of K).
typedef struct {
  int format;             // FRT_HY_NVFP4 (N % 128 == 0, K % 256 == 0) / FRT_HY_FP8 (K % 128 == 0) / FRT_HY_BF16 (w [N][K]
                          // BF16, K % 64 == 0: a product of the BF16 values, nothing quantized)
  const void* w;
  const void* w_sf;
  int R, N, K;
  const void* xq;         // [16 rows][K / 2] or [16 rows][K]; BF16: the rows [R][ldx], 16-byte aligned, ldx % 8 == 0
  const void* xsf;        // 16-byte aligned
  const float* xgs;       // NVFP4
  int ldx;                // BF16
  void* y;                // not written by FRT_HY_UMMA_CL_SWIGLU_FP4
  int ldy;
  int epilogue;
  int seg_end[4];
  float seg_scale[4];
  const void* row_scale;  // FP32 [N] or null
  int ctas;               // blocks per tile, 1..8 (FRT_HY_UMMA_CL_SWIGLU_FP4: 1, 2 or 4); 0: by the shape
  // FRT_HY_UMMA_CL_SWIGLU_FP4: v = bf16(bf16(bf16(silu(gate)) * up) * pqs), NVFP4 on the static global *gs
  const void* pqs;        // BF16 [N / 2]
  const float* gs;        // device scalar
  void* oq;               // [R][N / 4]; SWIGLU_BF16: BF16 [R][ldo], ldo >= N / 2, ldo % 8 == 0
  void* osf;              // [R][N / 32]
  float* ogs;             // [R]: *gs
  int ldo;
  int pdl;
} frt_hy_rows_umma_cl_args;
int frt_hy_rows_umma_cl(const frt_hy_rows_umma_cl_args* a, cudaStream_t s);
// with the interfaces of frt_hy_rows_fp4 (frt_hy_rows_fp4_args, hybrid_sm120.h) -- frt_hy_rows_fp4_umma_cl -- and of
// frt_hy_rows_mx8_umma (rows_umma.h); the blocks per tile by the shape
int frt_hy_rows_mx8_umma_cl(const void* w, const void* xq, const void* xsf, int R, int N, int K, void* y, int ldy,
                            int epilogue, const int* seg_end, const float* seg_scale, const void* row_scale,
                            cudaStream_t s, int pdl);

// Experiments: how the blocks of the following launches are laid out and paced. Only ISSUERS (and which kernel a call
// takes: MIN_ROWS) changes a value.
// The defaults come from the environment (FRT_HY_UMMA_CL_<name>), a call sets one for the process; returns the old value.
#define FRT_HY_UMMA_CL_STAGES 0    // stages in flight per block at most (4; 6 fit the TMEM)
#define FRT_HY_UMMA_CL_PER_SM 1    // blocks that share an SM's shared memory (2)
#define FRT_HY_UMMA_CL_SMEM 2      // percent of an SM's shared memory they take (100); 50 lets the next kernel's blocks in
#define FRT_HY_UMMA_CL_EARLY 3     // before the wait for the previous kernel: 1 the first weight stages, 2 the TMEM allocation (3)
#define FRT_HY_UMMA_CL_COMMIT 4    // 0: a commit after every stage; 1: only where the stage's buffer is filled again
#define FRT_HY_UMMA_CL_ISSUERS 5   // threads of a block that issue MMAs, 1 or 2 (0: by the shape); changes the sums' split
#define FRT_HY_UMMA_CL_MIN_ROWS 6  // the entries with the shared interfaces send fewer rows to frt_hy_rows_umma (1)
int frt_hy_rows_umma_cl_knob(int knob, int value);

#ifdef __cplusplus
}
#endif
