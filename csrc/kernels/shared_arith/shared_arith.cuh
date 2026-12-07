// SPDX-License-Identifier: Apache-2.0
// Kernels of stated arithmetic: every operation is written as the IEEE
// instruction it is, so a training engine that compiles the same source
// (linear.cuh, attention.cuh, kept byte for byte the same on both sides)
// computes the same bits. This translation unit is built with the
// compiler's default math flags, not flash_rt_kernels' (flush-to-zero and
// fast division would change expf and the divisions the source leaves to
// the device library).
//
// Built with -DFLASHRT_ENABLE_SHARED_ARITH=ON. Every function returns 0, or
// the CUDA error code of its launch.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace flash_rt {
namespace shared_arith_kernels {

// out [rows, out_features] FP32: per output element the sum over k of
// x[r, k] * w[o, k] in `lanes` lanes, 1 or 32. A lane is the chain
// p = fma(x[r, k], w[o, k], p) from +0 over its columns ascending (every
// column, or k = c, c + 32, ... for lane c); 32 lanes are added pairwise in
// index order, five levels; then bias[o], when bias is not null. x [rows, in_features] FP32, or BF16
// when x_bf16 (widened exactly); w [out_features, in_features] FP32.
int linear_ordered(const void* x, bool x_bf16, const float* w, const float* bias, float* out,
                   long long rows, int in_features, int out_features, int lanes, cudaStream_t stream);

// out = x / (1 + expf(-x)) over n FP32 elements; out may be in.
int silu(const float* in, float* out, long long n, cudaStream_t stream);

// out = x + dt * v over n FP32 elements (the product rounded, then the sum);
// out may be x. out_bf16, when not null, receives the result rounded to BF16.
int euler_step(const float* x, const float* v, float dt, float* out, uint16_t* out_bf16,
               long long n, cudaStream_t stream);

// out = (a x + b v) + sigma eps over n FP32 elements (the products rounded,
// their sum rounded, then sigma eps rounded and the sum rounded); a, b and
// sigma one FP32 value each on the device. eps null: the mean alone. out may
// be x; out_bf16, when not null, receives the result rounded to BF16.
int affine_step(const float* x, const float* v, const float* eps, const float* a, const float* b,
                const float* sigma, float* out, uint16_t* out_bf16, long long n, cudaStream_t stream);

// out = the n BF16 values as FP32.
int widen_bf16(const uint16_t* in, float* out, long long n, cudaStream_t stream);

// Softmax attention of stated arithmetic (attention.cuh): out = the attention
// of every query row over its group's first `count` keys and values; a row's
// bits depend on that row and those keys and values alone. The sums over the
// keys fall into segments of 128 keys added in ascending order, so a launch
// spreads a row tile's keys over the blocks of a cluster (SM90). q, out [groups,
// rows, minor, head_dim] BF16 (q_group elements a group); k, v [groups, keys,
// minor, head_dim] (kv_group elements a group); `minor` interleaved heads
// share the rows. counts: an int per group on the device, or null: `count`
// for every group. head_dim a multiple of 8, at most 256. pairs: q and k are
// stored with their rotary pairs adjacent (stored column 2 j is the model's
// column j, 2 j + 1 its column head_dim / 2 + j); the dot products run in the
// model's column order either way.
int attention(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out, const int* counts,
              int count, float scale, int groups, int minor, int rows, int head_dim, long long q_group,
              long long kv_group, bool pairs, cudaStream_t stream);

// The same attention with a test's view of it: w (BF16 [groups, minor,
// rows, w_pitch], the keys of the segments walked; may be null only with l
// null), l, M (FP32 [groups, minor, rows]), t (FP32, w's layout), the
// segments' sums l_j (FP32 [groups, minor, rows, seg_pitch]) and partial
// products A_j (FP32 [groups, minor, rows, seg_pitch, head_dim]); every
// output but w and l may be null. spread (the blocks a row tile's segments
// are spread over, 1 .. 8) and block_rows (32 or 64) are the launch's
// choices, 0 to let it pick; out's bits are the same with any of them.
int attention_view(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out, const int* counts,
                   int count, float scale, int groups, int minor, int rows, int head_dim, long long q_group,
                   long long kv_group, bool pairs, uint16_t* w, float* l, float* t, float* m, float* l_seg,
                   float* a_seg, int w_pitch, int seg_pitch, int spread, int block_rows, cudaStream_t stream);

// The same attention in a launch form the caller names: form 1 the walk (a
// block a row tile walks its segments), 2 the split (a device without
// clusters: a block a segment of a row tile, two launches), 0 the launch's
// own choice; out's bits are the same with any of them.
// Whether this device runs a launch choice of the attention (spread,
// block_rows as attention_view's; 0 the launch's own choice).
bool attention_launch_available(int spread, int block_rows);

int attention_form(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out, const int* counts,
                   int count, float scale, int groups, int minor, int rows, int head_dim, long long q_group,
                   long long kv_group, bool pairs, int form, cudaStream_t stream);

// Attention of a SigLIP tower (vision_attention.cuh): q, k, v, out [batch,
// 256, heads, 72] BF16, the arithmetic of a training engine's fused vision
// attention. row_m, row_l: FP32 scratch [batch * heads * 256] each.
int vision_attention(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out, float* row_m,
                     float* row_l, float scale, int batch, int tokens, int heads, int head_dim,
                     cudaStream_t stream);

}  // namespace shared_arith_kernels
}  // namespace flash_rt
