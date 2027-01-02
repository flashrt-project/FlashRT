// SPDX-License-Identifier: Apache-2.0
//
// C ABI of the long rows' state kernels (prefill) made for a card of many SMs (SM 10.0 build), next to
// csrc/hybrid_sm120/hybrid_sm120.h. Each gives the bits of the kernels it replaces.
#pragma once

#include <cuda_runtime_api.h>

#ifdef __cplusplus
extern "C" {
#endif

// R committed rows of one DeltaNet layer from the input projection's rows on: the values of frt_hy_gdn_conv_run_rs
// (BF16 q / k) + frt_hy_gdn_recur_wyf bit for bit, conv state and recurrent state advanced, in two launches with the
// products on tcgen05.mma. q, k and v stay inside (the workspace holds q and k in a layout of its own).
typedef struct {
  const void* x;            // [R][ldx] BF16: kh q, kh k, vh v groups of 128 channels
  int ldx;
  const float* rs;          // per-column scales of x applied on load (the deferred frt_hy_rowscale_bf16), or null
  const void* conv_w;       // [C][4] BF16, C = (2 kh + vh) * 128
  void* conv_state;         // [3][C] BF16
  const void* ab;           // [R][ldab] BF16: a [vh], b [vh]; ab_lo > 0: their low parts from column ab_lo
  int ldab, ab_lo;
  const float* ab_rs;       // per-column scales of ab, or null
  const float* neg_exp_a;
  const float* dt_bias;
  float* rec_state;         // [vh][128][128] FP32
  void* out;                // [R][vh][128] BF16
  void* ws;                 // frt_hy_gdn_long_umma_ws_bytes(R, kh, vh)
  int R, kh, vh;            // vh == 2 kh (else 1 is returned and nothing is launched)
  int vb;                   // state rows per block of the scan, 32 or 64 (0: the default)
  int stage;                // 0; tests: 1 the chunk operands alone, 2 the scan alone
  int pdl;
} frt_hy_gdn_long_umma_args;
int frt_hy_gdn_long_umma(const frt_hy_gdn_long_umma_args* a, cudaStream_t s);
size_t frt_hy_gdn_long_umma_ws_bytes(int R, int kh, int vh);

// frt_hy_attn_prep_rows (csrc/hybrid_sm110/attn_prep_rows.cu) without its rows per block: D 256, rot 64 (else 1)
int frt_hy_attn_prep_long(const void* qkv, int ldq, const void* q_norm, const void* k_norm, void* q_out, void* k_cache,
                          void* v_cache, const int* kv_len, const int* pos3, const int* pos_base, const float* inv_freq,
                          int R, int heads, int kv_heads, int D, int rot, float eps, const float* rs, cudaStream_t s,
                          int pdl);

// frt_hy_gated_norm_rs / frt_hy_gated_norm_rs_mx8 (csrc/hybrid_sm110/rowscale_consumers.cu): the same arguments
int frt_hy_gated_norm_long(const void* o, const void* z, int ldz, const float* rs_z, const void* w, void* out, int R,
                           int heads, float eps, cudaStream_t s, int pdl);
int frt_hy_gated_norm_long_mx8(const void* o, const void* z, int ldz, const float* rs_z, const void* w, int R, int heads,
                               float eps, void* xq, void* xsf, float* xscale, float* alpha, const float* seg,
                               cudaStream_t s, int pdl);
// *out (device int) = the BF16 values whose FP32 SiLU in the kernels above differs from z / (1 + expf(-z)) (tests: 0)
int frt_hy_silu_f32_mismatches(int* out, cudaStream_t s);

#ifdef __cplusplus
}
#endif
