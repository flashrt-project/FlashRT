// SPDX-License-Identifier: Apache-2.0
//
// C ABI of the rows attention fed by TMA (SM 10.0 build), next to csrc/hybrid_sm120/hybrid_sm120.h.
#pragma once

#include <cuda_runtime_api.h>

#ifdef __cplusplus
extern "C" {
#endif

// Attention of R <= 16 new rows over a K / V cache or a ring, the values of frt_hy_attn_rows(_gated) /
// frt_hy_attn_ring(_causal) with the same chunk and max_splits (target_splits 0): the same key splits, the same
// arithmetic per split, the same merge order. heads == 4 kv_heads, D 256 (cache) or 128 (ring).
//   qkv != null: the queries, keys and values are made here from the projection's output, the values of
//     frt_hy_attn_prep (cache) or frt_hy_df_qk (ring), and the new rows' K / V are written to the cache / ring.
//     qkv [R][ldq]: cache: heads x [q D | gate D], kv_heads x D (k), kv_heads x D (v); out is gated by the gate;
//     ring: q (heads x D) at 0, k at k_off, v at v_off.
//   qkv == null: q [R][heads][D] ready, the new rows' K / V in the cache already; gate (or null) as
//     frt_hy_attn_rows_gated's qg / ldq.
typedef struct {
  const void* q;
  const void* qkv;
  int ldq;
  int k_off, v_off;         // ring, qkv != null
  const void* q_norm;
  const void* k_norm;
  void* k;                  // [slots][kv_heads][D] BF16
  void* v;
  int slots;                // rows of the cache, or the ring (a power of two)
  const int* base;          // cache: cached rows; ring: the position of row 0
  const int* pos3;          // cache: [R][3] rope positions, or null: *pos + r
  const int* pos;           // cache: rope position of row 0
  const float* inv_freq;    // cache: [rot / 2]; ring: [D / 2]
  int rot;
  float eps;
  void* out;                // [R][heads][D] BF16
  const void* gate;         // qkv == null
  int ldg;
  float* o_part;            // [max_splits][R * heads][D]
  float* ml_part;           // [max_splits][R * heads][2]
  int R, heads, kv_heads, D, chunk, max_splits;
  float scale;
  int window;               // ring: a row sees the window positions before it; cache: -1
  int causal;               // ring: a row sees the block's rows up to itself (else all of them)
  int pdl;
} frt_hy_attn_rows_tma_args;
int frt_hy_attn_rows_tma(const frt_hy_attn_rows_tma_args* a, cudaStream_t s);

// *out (device int) = the (position < positions, frequency) pairs whose BF16 cos / sin from sincosf differ from cosf's /
// sinf's: 0 wherever the rope of this kernel equals frt_hy_attn_prep's (tests)
int frt_hy_sincos_bf16_mismatches(const float* inv_freq, int freqs, int positions, int* out, cudaStream_t s);

#ifdef __cplusplus
}
#endif
