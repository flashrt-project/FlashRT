// SPDX-License-Identifier: Apache-2.0
//
// C ABI of the tcgen05 rows GEMMs (SM 10.0), next to csrc/hybrid_sm120/hybrid_sm120.h.
#pragma once

#include <cuda_runtime_api.h>

#ifdef __cplusplus
extern "C" {
#endif

// where the activation operand comes from
#define FRT_HY_UMMA_Q 0     // quantized rows: xq / xsf (/ xgs)
#define FRT_HY_UMMA_BF16 1  // BF16 rows x, quantized in the kernel
#define FRT_HY_UMMA_NORM 2  // the RMSNorm of BF16 rows x (frt_hy_rmsnorm_strided's values), quantized in the kernel
#define FRT_HY_UMMA_SILU 3  // bf16(bf16(bf16(silu(g)) * u) * pqs) of x = [g | u] (frt_hy_silu_mul_scaled's values)

// y[R, N] = act[R, K] . W[N, K]^T, R <= 16.
//   format FRT_HY_NVFP4: w [N][K/2] as stored, w_sf its block scales in 128 x 4 tiles (frt_hy_repack_fp4_umma);
//     N % 128 == 0, K % 256 == 0. The activation is NVFP4 on a per-row global: xq [16 rows][K/2], xsf [R][K/16],
//     xgs [R] (frt_hy_quant_rows_fp4), or made in the kernel on the static global *gs
//     (frt_hy_quant_rows_fp4_static's values). y = acc * (the weight's scale) * (the row's global).
//   format FRT_HY_FP8: w [N][K] E4M3 as stored (unit block scales); K % 128 == 0. The activation is MXFP8:
//     xq [16 rows][K], xsf 128 x 4 tiled UE8M0 per 32 (frt_hy_quant_mx8), or made in the kernel (the same values).
//     y = acc * (the weight's scale).
// The weight's scale of output n: row_scale[n], or seg_scale of the first segment with n < seg_end (the last else).
typedef struct {
  int format;
  const void* w;
  const void* w_sf;
  int R, N, K;
  int mode;               // FRT_HY_UMMA_*
  const void* x;          // modes BF16 / NORM: [R][ldx]; mode SILU: [R][ldx] = [g | u], K columns each
  int ldx;
  const void* norm_w;     // mode NORM: BF16 [K]; out = bf16(x * rsqrt(mean(x^2) + eps) * (offset + norm_w)), K <= 5120
  float eps, offset;
  void* xn;               // mode NORM: the normed rows are also written here, BF16 [R][ldn] (null: not written)
  int ldn;
  const void* pqs;        // mode SILU: BF16 [K]
  const float* gs;        // NVFP4, modes other than Q: the static global scale (device scalar)
  const void* xq;         // mode Q
  const void* xsf;
  const float* xgs;
  void* y;
  int ldy;
  int epilogue;           // FRT_HY_EPI_*
  int seg_end[4];
  float seg_scale[4];
  const void* row_scale;  // FP32 [N] or null
  int pdl;
} frt_hy_rows_umma_args;
int frt_hy_rows_umma(const frt_hy_rows_umma_args* a, cudaStream_t s);

// frt_hy_repack_fp4 for these kernels: units = w, units_sf = the block scales tiled
int frt_hy_repack_fp4_umma(const void* w, const void* sf, void* units, void* units_sf, int N, int K, cudaStream_t s);
// frt_hy_rows_fp4's interface (frt_hy_rows_fp4_args, hybrid_sm120.h), mode Q: frt_hy_rows_fp4_umma
// W8A8 with the operand of frt_hy_quant_mx8: mode Q
int frt_hy_rows_mx8_umma(const void* w, const void* xq, const void* xsf, int R, int N, int K, void* y, int ldy,
                         int epilogue, const int* seg_end, const float* seg_scale, const void* row_scale,
                         cudaStream_t s, int pdl);

#ifdef __cplusplus
}
#endif
