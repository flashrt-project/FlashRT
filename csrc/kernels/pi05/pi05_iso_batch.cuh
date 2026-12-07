// SPDX-License-Identifier: Apache-2.0
#pragma once

// Passes of a batch of Pi0.5 samples whose keys and values live in one slab a
// sample (train_isomorphic, several observations a call).
//
// qkv_split_rope_slab is qkv_split_rope (pi05_decoder_fused_bf16.cuh) over B
// samples of `rows_per_sample` rows: the same arithmetic per element (the
// shared rope_chunk), Q written contiguous, K and V of sample b's row r to
// row b * slab + offsets[b] + r of the cache (offsets null: 0), so a sample's
// action rows follow its own valid prefix. The rotary table holds one row a
// row of the projection. Returns 0, a cudaError_t value, or REFUSED (nothing
// launched) for operands it cannot take (16-byte chunks).

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace flash_rt {
namespace pi05_iso_batch {

constexpr int REFUSED = -1;

// Keys from the rotary-pair order this pipeline keeps them in (a head's dims 2j, 2j + 1 = the model's j, j + hd/2) to
// the model's column order: dst[r, h * hd + half * hd/2 + j] = src[r, h * hd + 2 j + half], `rows` rows of `heads`
// heads. A copy of the bits.
int keys_model_order(const __nv_bfloat16* src, __nv_bfloat16* dst, long long rows, int heads, int head_dim,
                     cudaStream_t stream);

int qkv_split_rope_slab(const __nv_bfloat16* qkv, const __nv_bfloat16* rope, __nv_bfloat16* Q,
                        __nv_bfloat16* K, __nv_bfloat16* V, const int* offsets, int samples,
                        int rows_per_sample, int slab, int heads, int head_dim, cudaStream_t stream);

}  // namespace pi05_iso_batch
}  // namespace flash_rt
