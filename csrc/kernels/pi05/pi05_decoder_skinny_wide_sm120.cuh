// SPDX-License-Identifier: Apache-2.0
#pragma once

// The skinny FP8 decoder family (pi05_decoder_skinny_fp8_sm120.cuh) for more
// rows than one 16-row tile: an action chunk of up to 64 rows (chunk 50, or a
// few samples of a short chunk) in one CTA.
//
// gemm: one CTA streams its BN x KC weight slice into registers once and runs
// it over tiles_per_cta (1 to 4) 16-row activation tiles; the skinny gemm
// re-reads the slice for every tile. Each tile's accumulation is the skinny
// gemm's, in the same order, so the partials ([K / k_chunk][M][N] fp32) are
// its bits and the family's consumers take them unchanged. Configurations are
// the skinny gemm's (pi05_dec_skinny::config_*).
//
// attn: the decoder cross-attention for up to 64 query rows a sample. One CTA
// per (64 keys, head, group of tiles_per_cta 16-row query tiles, sample)
// stages its keys and values once and runs its query tiles over them; a
// tile's arithmetic is the skinny attn's, so with at most 16 rows the result
// is the skinny attn's bits. The combine is one CTA per (row, head, sample).
// Both launches can join the PDL chain.
// scratch holds attn_scratch_floats(splits, samples, heads) floats.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace flash_rt {
namespace pi05_dec_skinny_wide {

constexpr int MAX_ROWS = 64;   // query rows a sample (attn); activation rows a CTA (gemm)

// tiles_per_cta (1 to 4): the 16-row tiles one CTA runs its weight slice over.
int gemm(const void* A, const void* W, float* partials, int M, int N, int K, int cfg, int tiles_per_cta, bool pdl,
         cudaStream_t stream);
int gemm_bf16_act(const __nv_bfloat16* A, const float* a_scale, const void* W, float* partials, int M, int N,
                  int K, int cfg, int tiles_per_cta, bool pdl, cudaStream_t stream);

// tiles_per_cta (1 to 4): the 16-row query tiles one CTA runs over its keys.
int attn_splits(int kv_len);
size_t attn_scratch_floats(int splits, int samples, int heads);
int attn(const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V, __nv_bfloat16* O,
         int rows_per_sample, int samples, int heads, int q_row_stride, int kv_len, const int* seqused,
         long long kv_sample_stride, float scale, float* scratch, int tiles_per_cta, bool pdl,
         cudaStream_t stream);

}  // namespace pi05_dec_skinny_wide
}  // namespace flash_rt
