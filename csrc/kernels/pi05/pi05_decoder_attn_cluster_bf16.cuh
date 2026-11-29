// SPDX-License-Identifier: Apache-2.0
// Attention of the Pi0.5 action rows over the cached prefix, one launch.
//
// Every query head of the action rows (256 wide) against one shared K/V
// head. Q and O are [rows, heads, 256], K and V are [kv_len, 256]; keys
// [0, valid) are attended, valid = *seqused if given else kv_len.
//
// One thread-block cluster per 16 queries, its CTAs splitting the keys.
// A CTA scores its keys, takes the softmax relative to its own maximum
// and leaves P V with that maximum and the probability sum in `scratch`;
// after the cluster's barrier the CTAs share out the queries' dims and
// combine the partials in key order. Scores and softmax are FP32; the
// probabilities enter P V as BF16 and the output is BF16, as in the
// backend's attention, which this follows within the rounding of the
// probabilities.
//
// Needs thread-block clusters (SM90 and later); validated on SM90.
// Plain launch: no programmatic dependent launch.
#pragma once

#include <cstddef>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace flash_rt {
namespace pi05_dec_attn_cluster {

// Largest kv_len a launch serves.
int max_kv_len();
// Floats of scratch a call needs (0 when the shape is not served).
size_t scratch_floats(int rows, int heads, int kv_len);
// Returns a cudaError_t value (0 on success). Q, K, V and scratch are
// 16-byte aligned, and at least one key is valid.
int attn(const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
         __nv_bfloat16* O, int rows, int heads, int head_dim, int kv_len,
         const int* seqused, float scale, float* scratch, cudaStream_t stream);


// The same attention straight from the action rows' QKV projection, in
// place of qkv_split_rope followed by attn. qkv is [rows, (heads + 2) * 256]
// (Q heads, K, V) and rope [rows, 256] the rows' (cos, sin) pairs; queries
// and the rows' K get their RoPE here, by the expressions of qkv_split_rope.
// K and V hold the prefix keys [0, prefix) and are not written: the action
// rows are keys [prefix, prefix + rows), read from the projection.
// prefix = *prefix if given (prefix_len is then not read), else prefix_len;
// kv_len bounds prefix + rows, and keys past it are not attended.
int attn_qkv(const __nv_bfloat16* qkv, const __nv_bfloat16* rope,
             const __nv_bfloat16* K, const __nv_bfloat16* V, __nv_bfloat16* O,
             int rows, int heads, int head_dim, int kv_len, const int* prefix,
             int prefix_len, float scale, float* scratch, cudaStream_t stream);
}  // namespace pi05_dec_attn_cluster
}  // namespace flash_rt
