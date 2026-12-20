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
// K % 64 == 0, N % 8 == 0, ldx % 8 == 0, ldy % 8 == 0, 16-byte aligned x, w and y.
typedef struct {
  const void* w;       // BF16 [N][K]
  const void* x;       // BF16 [M][ldx]
  int ldx;
  int M, N, K;
  void* y;             // BF16 [M][ldy]
  int ldy;
  const float* scale;  // FP32 [N] or null
  int epilogue;        // FRT_HY_EPI_BF16: y = bf16(v); FRT_HY_EPI_ADD: y = bf16(y + bf16(v)); v = acc * scale
                       // (+ bias[n])
  int tile;            // 0: by shape (whole waves over the SMs); else 10 * mw + nw: a block covers 64 mw rows x
                       // 32 nw columns (mw 3..4, nw 2..4)
  const void* bias;    // BF16 [N] or null
} frt_hy_gemm_bf16_args;
int frt_hy_gemm_bf16(const frt_hy_gemm_bf16_args* a, cudaStream_t s);
// the tile frt_hy_gemm_bf16 (s8 0) / frt_hy_gemm_s8 (s8 1) take for a shape and epilogue (10 * mw + nw), its blocks
int frt_hy_gemm_plan(int M, int N, int K, int s8, int epilogue, int* blocks);

// Long rows on the INT8 tensor cores (twice the multiply-adds per mma of the BF16 ones), INT32 accumulate:
//   y[m][n] = epilogue( float(xq[m] . wq[n]) * (xs[m] * ws[n]) + float(xo[m] . wo[n]) * (xos[m] * wos[n]) )
// xq [M][K] / wq [N][K]: INT8 activations and weights with FP32 row scales xs [M], ws [N] (ws includes the weight's
// own segment / row scales). xo [M][32] / wo [N][32] (or null): a second group of 32 input channels with its own row
// scales -- the channels of largest magnitude, which are zero in xq (frt_hy_s8_quant, frt_hy_s8_outlier_weights).
// Every FP32 operation is rounded on its own. K % 128 == 0, N % 8 == 0, ldx % 16 == 0, ldy % 8 == 0, 16-byte
// aligned operands and y.
typedef struct {
  const void* wq;      // INT8 [N][K]
  const float* ws;     // FP32 [N]
  const void* xq;      // INT8 [M][ldx]
  const float* xs;     // FP32 [M]
  int ldx;
  int M, N, K;
  const void* wo;      // INT8 [N][32] or null
  const float* wos;    // FP32 [N]
  const void* xo;      // INT8 [M][32] or null
  const float* xos;    // FP32 [M]
  void* y;             // BF16 [M][ldy]
  int ldy;
  int epilogue;        // FRT_HY_EPI_BF16: y = bf16(v); FRT_HY_EPI_ADD: y = bf16(y + bf16(v))
  int tile;            // as frt_hy_gemm_bf16_args.tile
} frt_hy_gemm_s8_args;
int frt_hy_gemm_s8(const frt_hy_gemm_s8_args* a, cudaStream_t s);

// Operands of frt_hy_gemm_s8 from BF16 rows x [R][ldx] (csrc/hybrid_sm80/quant_s8.cu), G = 32:
// the 32 channels of largest magnitude over the R rows (ties: the lower channel) -> idx [32] (ascending) and
// flag [K] = place in idx + 1 (0 for the others); cmax [K] is scratch (the channel maxima as float bits)
int frt_hy_s8_select(const void* x, int ldx, int R, int K, uint32_t* cmax, int* idx, uint8_t* flag, cudaStream_t s);
// per row: xs = max |x| over the unflagged channels / 127, xq [R][ldq] = rint(x * (127 / max)) in [-127, 127] with
// the flagged channels 0; the row's 32 flagged values the same way -> xo [R][32], xos [R]
int frt_hy_s8_quant(const void* x, int ldx, int R, int K, const uint8_t* flag, const int* idx, void* xq, int ldq,
                    float* xs, void* xo, float* xos, cudaStream_t s);
// the weights of the 32 channels from the weight's K-major BF16 image wt [K][N]: per output row n
// wo [N][32] = rint(w * (127 / max)), wos [N] = max / 127 * scale[n] (scale null: 1)
int frt_hy_s8_outlier_weights(const void* wt, int N, const int* idx, const float* scale, void* wo, float* wos,
                              cudaStream_t s);
// the same values from the weight's own codes in K-major order instead of the image: format FRT_HY_NVFP4 -- codes
// ct [K / 2][N] (the checkpoint's bytes transposed: low nibble = even column) and block scales st [K / 16][N] (E4M3);
// FRT_HY_FP8 -- ct [K][N] (E4M3), st unused; FRT_HY_BF16 -- ct is the image
int frt_hy_s8_outlier_weights_packed(const void* ct, const void* st, int format, int N, const int* idx,
                                     const float* scale, void* wo, float* wos, cudaStream_t s);

// frt_hy_attn_prefill (hybrid_sm120.h: causal attention of R new rows over a KV cache, head_dim 256, 4 query heads per
// KV head) with 32 query rows per block (csrc/hybrid_sm80/attn_prefill.cu): the same arguments and arithmetic, FP32
// sums in another order. Scratch: o_part >= max(2 * SMs * 128, 4 * R * heads) x 256 FP32, ml_part the same x 2,
// counters >= ceil(R / 16) * kv_heads ints zeroed once (left zero). Without a cached prefix of at least R / 2 keys,
// or with less than 135 KB of shared memory per block, it runs frt_hy_attn_prefill.
int frt_hy_attn_prefill_sm80(const void* q, int ldq, const void* k, const void* v, void* out, int ldo, float* o_part,
                             float* ml_part, int* counters, int R, int T, int heads, int kv_heads, int D, int splits,
                             float scale, cudaStream_t s, int pdl);

#ifdef __cplusplus
}
#endif
