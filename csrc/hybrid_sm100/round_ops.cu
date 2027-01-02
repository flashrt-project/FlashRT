// SPDX-License-Identifier: Apache-2.0
//
// Small kernels of a verify round's program: the round's result to a polling host, the first rows of the next draft block.
#include "hybrid_sm100/round_ops.h"
#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/launch.cuh"

namespace frt_hybrid {
namespace {

__global__ void __launch_bounds__(64) put_host_seq_kernel(const long long* __restrict__ src, long long* dst, int n,
                                                          long long* __restrict__ seq) {
  pdl_wait();
  const int i = threadIdx.x;
  if (i < n) dst[i] = src[i];
  __threadfence_system();          // the words before the count, for the host
  __syncthreads();
  if (i == 0) {
    const long long k = *seq + 1;
    *seq = k;
    dst[n] = k;
    __threadfence_system();
  }
}

// block r: row r of the block. Row 0 repeats rmsnorm_kernel's arithmetic: a thread holds columns tid + 256 i, FP32
// squares added in that order, the warps' butterflies, the eight sums in order.
__global__ void __launch_bounds__(256) block_begin_kernel(const long long* __restrict__ anchor,
                                                          const long long* __restrict__ anchor_pos,
                                                          const int* __restrict__ map, const __nv_bfloat16* __restrict__ cache,
                                                          const __nv_bfloat16* __restrict__ table,
                                                          const __nv_bfloat16* __restrict__ x_mask,
                                                          const __nv_bfloat16* __restrict__ hb_mask,
                                                          const __nv_bfloat16* __restrict__ w, float eps,
                                                          __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ hb,
                                                          int* __restrict__ pos32, int H) {
  constexpr int PER = 20;
  __shared__ float red[8];
  const int r = blockIdx.x, tid = threadIdx.x;
  if (r > 0) {
    uint4 a[3], b[3];
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      const int u = tid + 256 * i;
      if (u < H / 8) {
        a[i] = reinterpret_cast<const uint4*>(x_mask)[u];
        b[i] = reinterpret_cast<const uint4*>(hb_mask)[u];
      }
    }
    pdl_wait();
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      const int u = tid + 256 * i;
      if (u < H / 8) {
        reinterpret_cast<uint4*>(x + (size_t)r * H)[u] = a[i];
        reinterpret_cast<uint4*>(hb + (size_t)r * H)[u] = b[i];
      }
    }
    return;
  }
  float wv[PER];
#pragma unroll
  for (int i = 0; i < PER; ++i) wv[i] = tid + 256 * i < H ? 0.f + bf2f(w[tid + 256 * i]) : 0.f;
  pdl_wait();
  const long long id = *anchor;
  if (tid == 0) *pos32 = (int)*anchor_pos;
  const int slot = map && cache ? map[id] : -1;
  const __nv_bfloat16* src = slot >= 0 ? cache + (size_t)slot * H : table + (size_t)id * H;
  __nv_bfloat16 e[PER];
#pragma unroll
  for (int i = 0; i < PER; ++i) if (tid + 256 * i < H) e[i] = src[tid + 256 * i];
  float v[PER], ss = 0.f;
#pragma unroll
  for (int i = 0; i < PER; ++i) {
    v[i] = tid + 256 * i < H ? bf2f(e[i]) : 0.f;
    ss = fmaf(v[i], v[i], ss);
  }
  ss = warp_sum(ss);
  if ((tid & 31) == 0) red[tid >> 5] = ss;
  __syncthreads();
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) s += red[i];
  const float inv = rsqrtf(s / H + eps);
#pragma unroll
  for (int i = 0; i < PER; ++i) {
    const int c = tid + 256 * i;
    if (c < H) {
      x[c] = e[i];
      hb[c] = __float2bfloat16_rn(v[i] * inv * wv[i]);
    }
  }
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

extern "C" int frt_hy_put_host_seq(const void* src, void* host_dst, int n, void* seq, cudaStream_t s, int pdl) {
  if (n < 1 || n > 64) return 1;
  return rc_of(launch_k(put_host_seq_kernel, dim3(1), dim3(64), 0, s, pdl, (const long long*)src, (long long*)host_dst, n,
                        (long long*)seq));
}

extern "C" int frt_hy_df_block_begin(const void* anchor, const void* anchor_pos, const int* map, const void* cache,
                                     const void* table, const void* x_mask, const void* hb_mask, const void* norm_w,
                                     float eps, void* x, void* hb, int* pos32, int B, int H, cudaStream_t s, int pdl) {
  if (H % 8 || H > 5120 || B < 1) return 1;
  return rc_of(launch_k(block_begin_kernel, dim3(B), dim3(256), 0, s, pdl, (const long long*)anchor,
                        (const long long*)anchor_pos, map, (const __nv_bfloat16*)cache, (const __nv_bfloat16*)table,
                        (const __nv_bfloat16*)x_mask, (const __nv_bfloat16*)hb_mask, (const __nv_bfloat16*)norm_w, eps,
                        (__nv_bfloat16*)x, (__nv_bfloat16*)hb, pos32, H));
}
