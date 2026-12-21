// SPDX-License-Identifier: Apache-2.0
//
// Attention prep (q / k RMSNorm, rotary, q out, k / v into the cache) for long row counts on Thor: the arithmetic of
// csrc/hybrid_sm120/rows_ops.cu attn_prep_kernel, with each block walking RB rows of its head instead of one. The
// one-row form launches rows x (heads + kv_heads) blocks of 256 threads (18400 at 920 rows), and on 20 SMs the
// block turnover, not the 30 MB it moves, sets its time. Per row the reduction (warp sums, then the 8 partials in
// order) and every rounding are the one-row kernel's: same values.
#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/launch.cuh"

namespace frt_hybrid {
namespace {

struct AttnPrepRows {
  const __nv_bfloat16* qkv;
  int ldq;
  const __nv_bfloat16* q_norm;
  const __nv_bfloat16* k_norm;
  __nv_bfloat16* q_out;
  __nv_bfloat16* k_cache;
  __nv_bfloat16* v_cache;
  const int* kv_len;
  const int* pos3;
  const int* pos_base;
  const float* inv_freq;
  int heads, kv_heads, D, rot, R, rb;
  float eps;
  const float* rs;   // per-column scales of qkv applied on load (the deferred frt_hy_rowscale_bf16), or null
};

__device__ __forceinline__ float block_sum8(float v, float* red) {
  v = warp_sum(v);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  __syncthreads();
  if (l == 0) red[w] = v;
  __syncthreads();
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) s += red[i];
  return s;
}

__global__ void __launch_bounds__(256) attn_prep_rows_kernel(const __grid_constant__ AttnPrepRows p) {
  __shared__ float red[8];
  __shared__ float xs[512];
  const int hh = blockIdx.y, d = threadIdx.x;
  const bool is_q = hh < p.heads;
  const int h = is_q ? hh : hh - p.heads;
  const float wn = 1.f + bf2f((is_q ? p.q_norm : p.k_norm)[d]);
  pdl_wait();
  const int r_end = min(p.R, (blockIdx.x + 1) * p.rb);
  for (int r = blockIdx.x * p.rb; r < r_end; ++r) {
    const int slot = *p.kv_len + r;
    const __nv_bfloat16* src = is_q ? p.qkv + (size_t)r * p.ldq + (size_t)h * 2 * p.D
                                    : p.qkv + (size_t)r * p.ldq + (size_t)p.heads * 2 * p.D + (size_t)h * p.D;
    const int col = is_q ? h * 2 * p.D + d : p.heads * 2 * p.D + h * p.D + d;
    const float x = p.rs ? round_bf16(bf2f(src[d]) * p.rs[col]) : bf2f(src[d]);
    const float ss = block_sum8(x * x, red);
    const float y = round_bf16(x * rsqrtf(ss / p.D + p.eps) * wn);
    __syncthreads();   // xs of the previous row consumed
    xs[d] = y;
    __syncthreads();
    float outv = y;
    if (d < p.rot) {
      const int half = p.rot / 2;
      const int j = d < half ? d : d - half;
      int pos;
      if (p.pos3) {
        const int comp = j % 3;
        pos = p.pos3[r * 3 + comp];
      } else {
        pos = *p.pos_base + r;
      }
      const float f = (float)pos * p.inv_freq[j];
      const float c = round_bf16(cosf(f)), s = round_bf16(sinf(f));
      outv = d < half ? y * c - xs[d + half] * s : y * c + xs[d - half] * s;
    }
    if (is_q) {
      p.q_out[((size_t)r * p.heads + h) * p.D + d] = __float2bfloat16_rn(outv);
    } else {
      p.k_cache[((size_t)slot * p.kv_heads + h) * p.D + d] = __float2bfloat16_rn(outv);
      const __nv_bfloat16* vsrc =
          p.qkv + (size_t)r * p.ldq + (size_t)p.heads * 2 * p.D + (size_t)(p.kv_heads + h) * p.D;
      const int vcol = p.heads * 2 * p.D + (p.kv_heads + h) * p.D + d;
      p.v_cache[((size_t)slot * p.kv_heads + h) * p.D + d] =
          p.rs ? __float2bfloat16_rn(bf2f(vsrc[d]) * p.rs[vcol]) : vsrc[d];
    }
  }
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

// frt_hy_attn_prep's arguments; rb rows per block; rs: qkv's per-column scales applied on load (or null)
extern "C" int frt_hy_attn_prep_rows(const void* qkv, int ldq, const void* q_norm, const void* k_norm, void* q_out,
                                     void* k_cache, void* v_cache, const int* kv_len, const int* pos3,
                                     const int* pos_base, const float* inv_freq, int R, int heads, int kv_heads, int D,
                                     int rot, float eps, int rb, const float* rs, cudaStream_t s, int pdl) {
  if (D != 256 || rot > D || rot % 2 || rb < 1) return 1;
  AttnPrepRows p{(const __nv_bfloat16*)qkv, ldq, (const __nv_bfloat16*)q_norm, (const __nv_bfloat16*)k_norm,
                 (__nv_bfloat16*)q_out, (__nv_bfloat16*)k_cache, (__nv_bfloat16*)v_cache, kv_len, pos3, pos_base,
                 inv_freq, heads, kv_heads, D, rot, R, rb, eps, rs};
  return rc_of(launch_k(attn_prep_rows_kernel, dim3((R + rb - 1) / rb, heads + kv_heads), dim3(D), 0, s, pdl, p));
}
