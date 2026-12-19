// SPDX-License-Identifier: Apache-2.0
//
// Row-parallel operations of the hybrid decoder (any number of rows): embedding gather, RMSNorm, SiLU x up,
// attention output gate, attention input preparation (per-head RMSNorm, partial interleaved M-RoPE, KV write),
// the DeltaNet output norm (gated RMSNorm) and row argmax. FP32 inside, BF16 between operations; the roundings
// follow the reference (transformers Qwen3.5) where it rounds between elementwise operations.
#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/hybrid_sm120.h"
#include "hybrid_sm120/launch.cuh"

namespace frt_hybrid {
namespace {

template <int NW>
__device__ __forceinline__ float block_sum(float v, float* red) {
  v = warp_sum(v);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  __syncthreads();
  if (l == 0) red[w] = v;
  __syncthreads();
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < NW; ++i) s += red[i];
  return s;
}

// ------------------------------------------------------------------------------------------------ embedding
// n 64-bit words to host-mapped (pinned) memory by plain stores: no copy engine, so a small per-cycle readback is
// never queued behind a large asynchronous copy (a capsule's device-to-host transfer); visible to the host once the
// stream has synchronized
__global__ void __launch_bounds__(128) put_host_kernel(const long long* __restrict__ src, long long* dst, int n) {
  pdl_wait();
  for (int i = threadIdx.x; i < n; i += 128) dst[i] = src[i];
}

__global__ void __launch_bounds__(256) embed_kernel(const int* __restrict__ ids, const __nv_bfloat16* __restrict__ table,
                                                    __nv_bfloat16* __restrict__ out, int ldo, int H) {
  pdl_wait();
  const int r = blockIdx.x;
  const long id = ids[r];
  const uint4* src = reinterpret_cast<const uint4*>(table + id * H);
  uint4* dst = reinterpret_cast<uint4*>(out + (size_t)r * ldo);
  for (int i = threadIdx.x; i < H / 8; i += blockDim.x) dst[i] = src[i];
}

// rows whose id is skip_id (e.g. image placeholders, overwritten by the vision tower) are left untouched
__global__ void __launch_bounds__(256) embed_skip_kernel(const int* __restrict__ ids,
                                                         const __nv_bfloat16* __restrict__ table,
                                                         __nv_bfloat16* __restrict__ out, int ldo, int H, int skip_id) {
  pdl_wait();
  const int r = blockIdx.x;
  const long id = ids[r];
  if (id == skip_id) return;
  const uint4* src = reinterpret_cast<const uint4*>(table + id * H);
  uint4* dst = reinterpret_cast<uint4*>(out + (size_t)r * ldo);
  for (int i = threadIdx.x; i < H / 8; i += blockDim.x) dst[i] = src[i];
}

// rows of ids with a device copy (slot = map[id] >= 0) read it; the rest come from the (host) table
__global__ void __launch_bounds__(256) embed_cached_kernel(const int* __restrict__ ids, const int* __restrict__ map,
                                                           const __nv_bfloat16* __restrict__ cache,
                                                           const __nv_bfloat16* __restrict__ table,
                                                           __nv_bfloat16* __restrict__ out, int ldo, int H,
                                                           int skip_id) {
  pdl_wait();
  const int r = blockIdx.x;
  const int id = ids[r];
  if (id == skip_id) return;
  const int slot = map[id];
  const uint4* src = reinterpret_cast<const uint4*>(slot >= 0 ? cache + (size_t)slot * H : table + (size_t)id * H);
  uint4* dst = reinterpret_cast<uint4*>(out + (size_t)r * ldo);
  for (int i = threadIdx.x; i < H / 8; i += blockDim.x) dst[i] = src[i];
}

// ------------------------------------------------------------------------------------------------ RMSNorm
// out = bf16(x * rsqrt(mean(x^2) + eps) * (offset + w))   (offset 1: Qwen3.5 norms, 0: plain weight)
template <int PER>
__global__ void __launch_bounds__(256) rmsnorm_kernel(const __nv_bfloat16* __restrict__ x, int ldx,
                                                      const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ out,
                                                      int ldo, int H, float eps, float offset) {
  __shared__ float red[8];
  const int r = blockIdx.x;
  float wv[PER];
#pragma unroll
  for (int i = 0; i < PER; ++i) {
    const int c = threadIdx.x + i * 256;
    wv[i] = c < H ? offset + bf2f(w[c]) : 0.f;
  }
  pdl_wait();
  float v[PER], ss = 0.f;
#pragma unroll
  for (int i = 0; i < PER; ++i) {
    const int c = threadIdx.x + i * 256;
    v[i] = c < H ? bf2f(x[(size_t)r * ldx + c]) : 0.f;
    ss += v[i] * v[i];
  }
  ss = block_sum<8>(ss, red);
  const float inv = rsqrtf(ss / H + eps);
#pragma unroll
  for (int i = 0; i < PER; ++i) {
    const int c = threadIdx.x + i * 256;
    if (c < H) out[(size_t)r * ldo + c] = __float2bfloat16_rn(v[i] * inv * wv[i]);
  }
}

// Same, thread per 8 consecutive columns (16-byte loads; H % 8 == 0, H / 8 <= 1024).
__global__ void __launch_bounds__(1024) rmsnorm_vec_kernel(const __nv_bfloat16* __restrict__ x, int ldx,
                                                           const __nv_bfloat16* __restrict__ w,
                                                           __nv_bfloat16* __restrict__ out, int ldo, int H, float eps,
                                                           float offset) {
  __shared__ float red[32];
  const int r = blockIdx.x, c0 = threadIdx.x * 8;
  const bool on = c0 < H;
  float wv[8];
  if (on) {
    const uint4 wb = *reinterpret_cast<const uint4*>(w + c0);
    const __nv_bfloat16* ws = reinterpret_cast<const __nv_bfloat16*>(&wb);
#pragma unroll
    for (int i = 0; i < 8; ++i) wv[i] = offset + bf2f(ws[i]);
  }
  pdl_wait();
  float v[8], ss = 0.f;
  if (on) {
    const uint4 xb = *reinterpret_cast<const uint4*>(x + (size_t)r * ldx + c0);
    const __nv_bfloat16* xs = reinterpret_cast<const __nv_bfloat16*>(&xb);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[i] = bf2f(xs[i]);
      ss += v[i] * v[i];
    }
  }
  ss = warp_sum(ss);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
  __syncthreads();
  float t = 0.f;
  const int nw = blockDim.x >> 5;
  for (int i = 0; i < nw; ++i) t += red[i];
  const float inv = rsqrtf(t / H + eps);
  if (on) {
    uint4 o;
    o.x = pack_bf16x2(v[0] * inv * wv[0], v[1] * inv * wv[1]);
    o.y = pack_bf16x2(v[2] * inv * wv[2], v[3] * inv * wv[3]);
    o.z = pack_bf16x2(v[4] * inv * wv[4], v[5] * inv * wv[5]);
    o.w = pack_bf16x2(v[6] * inv * wv[6], v[7] * inv * wv[7]);
    *reinterpret_cast<uint4*>(out + (size_t)r * ldo + c0) = o;
  }
}

// ------------------------------------------------------------------------------------------------ SiLU x up
// gu [R][2I] = [gate | up]; out = bf16(bf16(silu(gate)) * up)
__global__ void __launch_bounds__(256) silu_mul_kernel(const __nv_bfloat16* __restrict__ gu, int ldg,
                                                       __nv_bfloat16* __restrict__ out, int ldo, int I) {
  pdl_wait();
  const int r = blockIdx.y;
  for (int c = (blockIdx.x * 256 + threadIdx.x) * 2; c < I; c += gridDim.x * 256 * 2) {
    const __nv_bfloat162 g = *reinterpret_cast<const __nv_bfloat162*>(gu + (size_t)r * ldg + c);
    const __nv_bfloat162 u = *reinterpret_cast<const __nv_bfloat162*>(gu + (size_t)r * ldg + I + c);
    const float g0 = __low2float(g), g1 = __high2float(g);
    const float s0 = round_bf16(g0 / (1.f + expf(-g0))), s1 = round_bf16(g1 / (1.f + expf(-g1)));
    *reinterpret_cast<__nv_bfloat162*>(out + (size_t)r * ldo + c) = __floats2bfloat162_rn(s0 * __low2float(u), s1 * __high2float(u));
  }
}

// out = bf16(bf16(bf16(silu(g)) * u) * scale[c]): SwiGLU followed by the next linear's per-channel input scale
// (AWQ pre_quant_scale), in the order of the BF16 reference (each product rounded)
__global__ void __launch_bounds__(256) silu_mul_scale_kernel(const __nv_bfloat16* __restrict__ gu, int ldg,
                                                             const __nv_bfloat16* __restrict__ scale,
                                                             __nv_bfloat16* __restrict__ out, int ldo, int I) {
  pdl_wait();
  const int r = blockIdx.y;
  for (int c = (blockIdx.x * 256 + threadIdx.x) * 2; c < I; c += gridDim.x * 256 * 2) {
    const __nv_bfloat162 g = *reinterpret_cast<const __nv_bfloat162*>(gu + (size_t)r * ldg + c);
    const __nv_bfloat162 u = *reinterpret_cast<const __nv_bfloat162*>(gu + (size_t)r * ldg + I + c);
    const __nv_bfloat162 sc = *reinterpret_cast<const __nv_bfloat162*>(scale + c);
    const float g0 = __low2float(g), g1 = __high2float(g);
    const float s0 = round_bf16(g0 / (1.f + expf(-g0))), s1 = round_bf16(g1 / (1.f + expf(-g1)));
    const float m0 = round_bf16(s0 * __low2float(u)), m1 = round_bf16(s1 * __high2float(u));
    *reinterpret_cast<__nv_bfloat162*>(out + (size_t)r * ldo + c) =
        __floats2bfloat162_rn(m0 * __low2float(sc), m1 * __high2float(sc));
  }
}

// ------------------------------------------------------------------------------------------------ attention gate
// out[r][h*D + d] = bf16(o * bf16(sigmoid(gate))), gate = qg[r][h][D + d] (the q projection keeps [q | gate] per head);
// 8 elements per thread (D % 8 == 0)
__global__ void __launch_bounds__(256) attn_gate_kernel(const __nv_bfloat16* __restrict__ o, const __nv_bfloat16* __restrict__ qg,
                                                        int ldq, __nv_bfloat16* __restrict__ out, int heads, int D) {
  pdl_wait();
  const int r = blockIdx.y;
  const int n8 = heads * D / 8;
  for (int i = blockIdx.x * 256 + threadIdx.x; i < n8; i += gridDim.x * 256) {
    const int e = i * 8, h = e / D, d = e - h * D;
    const uint4 ov = *reinterpret_cast<const uint4*>(o + (size_t)r * heads * D + e);
    const uint4 gv = *reinterpret_cast<const uint4*>(qg + (size_t)r * ldq + (size_t)h * 2 * D + D + d);
    const uint32_t* op = reinterpret_cast<const uint32_t*>(&ov);
    const uint32_t* gp = reinterpret_cast<const uint32_t*>(&gv);
    uint4 res;
    uint32_t* rp = reinterpret_cast<uint32_t*>(&res);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float g0 = bf16lo(gp[k]), g1 = bf16hi(gp[k]);
      const float s0 = round_bf16(1.f / (1.f + expf(-g0))), s1 = round_bf16(1.f / (1.f + expf(-g1)));
      rp[k] = pack_bf16x2(bf16lo(op[k]) * s0, bf16hi(op[k]) * s1);
    }
    *reinterpret_cast<uint4*>(out + (size_t)r * heads * D + e) = res;
  }
}

// ------------------------------------------------------------------------------------------------ attention prep
struct AttnPrep {
  const __nv_bfloat16* qkv;  // [R][ldq]: heads x [q D | gate D], then kv_heads x D (k), then kv_heads x D (v)
  int ldq;
  const __nv_bfloat16* q_norm;
  const __nv_bfloat16* k_norm;
  __nv_bfloat16* q_out;  // [R][heads][D]
  __nv_bfloat16* k_cache;  // [slots][kv_heads][D]
  __nv_bfloat16* v_cache;
  const int* kv_len;   // device: slot of row 0
  const int* pos3;     // [R][3] (T, H, W) or null: all = *pos_base + r
  const int* pos_base;
  const float* inv_freq;  // [rot/2]
  int heads, kv_heads, D, rot;
  float eps;
};

// One block (D threads) per (row, head); blockIdx.y < heads: query heads, else key / value heads.
__global__ void __launch_bounds__(256) attn_prep_kernel(const __grid_constant__ AttnPrep p) {
  __shared__ float red[8];
  __shared__ float xs[512];
  const int r = blockIdx.x, hh = blockIdx.y, d = threadIdx.x;
  const bool is_q = hh < p.heads;
  const int h = is_q ? hh : hh - p.heads;
  const float wn = 1.f + bf2f((is_q ? p.q_norm : p.k_norm)[d]);
  pdl_wait();
  const int slot = *p.kv_len + r;
  const __nv_bfloat16* src = is_q ? p.qkv + (size_t)r * p.ldq + (size_t)h * 2 * p.D
                                  : p.qkv + (size_t)r * p.ldq + (size_t)p.heads * 2 * p.D + (size_t)h * p.D;
  const float x = bf2f(src[d]);
  const float ss = block_sum<8>(x * x, red);
  const float y = round_bf16(x * rsqrtf(ss / p.D + p.eps) * wn);  // bf16 norm output
  xs[d] = y;
  __syncthreads();
  float outv = y;
  if (d < p.rot) {
    const int half = p.rot / 2;
    const int j = d < half ? d : d - half;
    int pos;
    if (p.pos3) {
      const int comp = j % 3;  // interleaved M-RoPE (sections 11 / 11 / 10 over 32 frequencies)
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
    const __nv_bfloat16* vsrc = p.qkv + (size_t)r * p.ldq + (size_t)p.heads * 2 * p.D + (size_t)(p.kv_heads + h) * p.D;
    p.v_cache[((size_t)slot * p.kv_heads + h) * p.D + d] = vsrc[d];
  }
}

// ------------------------------------------------------------------------------------------------ gated RMSNorm
// out[r][h][d] = bf16(bf16(w * bf16(o * rsqrt(mean(o^2) + eps))) * silu(z)); one warp per (row, head), D = 128
__global__ void __launch_bounds__(256) gated_norm_kernel(const __nv_bfloat16* __restrict__ o, const __nv_bfloat16* __restrict__ z,
                                                         int ldz, const __nv_bfloat16* __restrict__ w,
                                                         __nv_bfloat16* __restrict__ out, int R, int heads, float eps) {
  constexpr int D = 128;
  const int lane = threadIdx.x & 31;
  const int item = blockIdx.x * 8 + (threadIdx.x >> 5);
  float wv[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) wv[i] = bf2f(w[lane * 4 + i]);
  pdl_wait();
  if (item < R * heads) {
    const int r = item / heads, h = item - r * heads;
    const __nv_bfloat16* op = o + ((size_t)r * heads + h) * D + lane * 4;
    const __nv_bfloat16* zp = z + (size_t)r * ldz + h * D + lane * 4;
    float v[4], ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) { v[i] = bf2f(op[i]); ss += v[i] * v[i]; }
    ss = warp_sum(ss);
    const float inv = rsqrtf(ss / D + eps);
    __nv_bfloat16* dst = out + ((size_t)r * heads + h) * D + lane * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float nrm = round_bf16(v[i] * inv);
      const float y = round_bf16(wv[i] * nrm);
      const float zz = bf2f(zp[i]);
      dst[i] = __float2bfloat16_rn(y * (zz / (1.f + expf(-zz))));
    }
  }
}

// ------------------------------------------------------------------------------------------------ argmax
// out[r] = first index of the maximum of x[r][0..V) (FP32); per (row, slice) partials, the last block per row merges.
__global__ void __launch_bounds__(256) argmax_kernel(const float* __restrict__ x, int ldx, int V, int* __restrict__ out,
                                                     float* __restrict__ pv, int* __restrict__ pi, int* __restrict__ counters) {
  __shared__ float sv[8];
  __shared__ int si[8];
  __shared__ int s_last;
  pdl_wait();
  const int r = blockIdx.y, nb = gridDim.x;
  const int per = (V + nb - 1) / nb;
  const int lo = blockIdx.x * per, hi = min(V, lo + per);
  float bv = -INFINITY;
  int bi = 0x7fffffff;
  for (int i = lo + threadIdx.x; i < hi; i += 256) {
    const float v = x[(size_t)r * ldx + i];
    if (v > bv) { bv = v; bi = i; }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = bv; si[threadIdx.x >> 5] = bi; }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int w = 1; w < 8; ++w)
      if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) { bv = sv[w]; bi = si[w]; }
    pv[r * nb + blockIdx.x] = bv;
    pi[r * nb + blockIdx.x] = bi;
    __threadfence();
    s_last = atomicAdd(&counters[r], 1) == nb - 1;
  }
  __syncthreads();
  if (s_last && threadIdx.x == 0) {
    __threadfence();
    float v = -INFINITY;
    int ix = 0x7fffffff;
    for (int b = 0; b < nb; ++b) {
      const float ov = __ldcg(pv + r * nb + b);
      const int oi = __ldcg(pi + r * nb + b);
      if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }
    }
    out[r] = ix;
    counters[r] = 0;
  }
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

extern "C" {

int frt_hy_put_host(const void* src, void* host_dst, int n_words, cudaStream_t s, int pdl) {
  if (n_words < 1 || n_words > 4096) return 1;
  return rc_of(launch_k(put_host_kernel, dim3(1), dim3(128), 0, s, pdl, (const long long*)src, (long long*)host_dst,
                        n_words));
}

int frt_hy_embed(const int* ids, const void* table, void* out, int ldo, int R, int H, cudaStream_t s, int pdl) {
  return rc_of(launch_k(embed_kernel, dim3(R), dim3(256), 0, s, pdl, ids, (const __nv_bfloat16*)table,
                        (__nv_bfloat16*)out, ldo, H));
}

int frt_hy_embed_skip(const int* ids, const void* table, void* out, int ldo, int R, int H, int skip_id, cudaStream_t s,
                      int pdl) {
  if (H % 8 || ldo % 8) return 1;
  return rc_of(launch_k(embed_skip_kernel, dim3(R), dim3(256), 0, s, pdl, ids, (const __nv_bfloat16*)table,
                        (__nv_bfloat16*)out, ldo, H, skip_id));
}

int frt_hy_embed_cached(const int* ids, const int* map, const void* cache, const void* table, void* out, int ldo, int R,
                        int H, int skip_id, cudaStream_t s, int pdl) {
  if (H % 8 || ldo % 8 || !map || !cache) return 1;
  return rc_of(launch_k(embed_cached_kernel, dim3(R), dim3(256), 0, s, pdl, ids, map, (const __nv_bfloat16*)cache,
                        (const __nv_bfloat16*)table, (__nv_bfloat16*)out, ldo, H, skip_id));
}

int frt_hy_rmsnorm(const void* x, int ldx, const void* w, void* out, int ldo, int R, int H, float eps, float offset,
                   cudaStream_t s, int pdl) {
  if (H % 8 == 0 && H / 8 <= 1024 && ldx % 8 == 0 && ldo % 8 == 0) {
    const int threads = ((H / 8 + 31) / 32) * 32;
    return rc_of(launch_k(rmsnorm_vec_kernel, dim3(R), dim3(threads), 0, s, pdl, (const __nv_bfloat16*)x, ldx,
                          (const __nv_bfloat16*)w, (__nv_bfloat16*)out, ldo, H, eps, offset));
  }
  return frt_hy_rmsnorm_strided(x, ldx, w, out, ldo, R, H, eps, offset, s, pdl);
}

int frt_hy_rmsnorm_strided(const void* x, int ldx, const void* w, void* out, int ldo, int R, int H, float eps,
                           float offset, cudaStream_t s, int pdl) {
  const auto* xx = (const __nv_bfloat16*)x;
  const auto* ww = (const __nv_bfloat16*)w;
  auto* oo = (__nv_bfloat16*)out;
  if (H <= 256 * 4) return rc_of(launch_k(rmsnorm_kernel<4>, dim3(R), dim3(256), 0, s, pdl, xx, ldx, ww, oo, ldo, H, eps, offset));
  if (H <= 256 * 20) return rc_of(launch_k(rmsnorm_kernel<20>, dim3(R), dim3(256), 0, s, pdl, xx, ldx, ww, oo, ldo, H, eps, offset));
  if (H <= 256 * 32) return rc_of(launch_k(rmsnorm_kernel<32>, dim3(R), dim3(256), 0, s, pdl, xx, ldx, ww, oo, ldo, H, eps, offset));
  return 1;
}

int frt_hy_silu_mul(const void* gu, int ldg, void* out, int ldo, int R, int I, cudaStream_t s, int pdl) {
  const int bx = (I / 2 + 255) / 256;
  return rc_of(launch_k(silu_mul_kernel, dim3(bx, R), dim3(256), 0, s, pdl, (const __nv_bfloat16*)gu, ldg,
                        (__nv_bfloat16*)out, ldo, I));
}

int frt_hy_silu_mul_scaled(const void* gu, int ldg, const void* scale, void* out, int ldo, int R, int I, cudaStream_t s,
                           int pdl) {
  const int bx = (I / 2 + 255) / 256;
  return rc_of(launch_k(silu_mul_scale_kernel, dim3(bx, R), dim3(256), 0, s, pdl, (const __nv_bfloat16*)gu, ldg,
                        (const __nv_bfloat16*)scale, (__nv_bfloat16*)out, ldo, I));
}

int frt_hy_attn_gate(const void* o, const void* qg, int ldq, void* out, int R, int heads, int D, cudaStream_t s, int pdl) {
  const int bx = (heads * D / 8 + 255) / 256;
  return rc_of(launch_k(attn_gate_kernel, dim3(bx, R), dim3(256), 0, s, pdl, (const __nv_bfloat16*)o,
                        (const __nv_bfloat16*)qg, ldq, (__nv_bfloat16*)out, heads, D));
}

int frt_hy_attn_prep(const void* qkv, int ldq, const void* q_norm, const void* k_norm, void* q_out, void* k_cache,
                     void* v_cache, const int* kv_len, const int* pos3, const int* pos_base, const float* inv_freq,
                     int R, int heads, int kv_heads, int D, int rot, float eps, cudaStream_t s, int pdl) {
  if (D != 256 || rot > D || rot % 2) return 1;
  AttnPrep p{(const __nv_bfloat16*)qkv, ldq, (const __nv_bfloat16*)q_norm, (const __nv_bfloat16*)k_norm,
             (__nv_bfloat16*)q_out, (__nv_bfloat16*)k_cache, (__nv_bfloat16*)v_cache, kv_len, pos3, pos_base,
             inv_freq, heads, kv_heads, D, rot, eps};
  return rc_of(launch_k(attn_prep_kernel, dim3(R, heads + kv_heads), dim3(D), 0, s, pdl, p));
}

int frt_hy_gated_norm(const void* o, const void* z, int ldz, const void* w, void* out, int R, int heads, float eps,
                      cudaStream_t s, int pdl) {
  const int items = R * heads;
  return rc_of(launch_k(gated_norm_kernel, dim3((items + 7) / 8), dim3(256), 0, s, pdl, (const __nv_bfloat16*)o,
                        (const __nv_bfloat16*)z, ldz, (const __nv_bfloat16*)w, (__nv_bfloat16*)out, R, heads, eps));
}

// partial scratch: pv / pi [R][slices], counters [R] zero.
int frt_hy_argmax(const float* x, int ldx, int R, int V, int* out, float* pv, int* pi, int* counters, int slices,
                  cudaStream_t s, int pdl) {
  return rc_of(launch_k(argmax_kernel, dim3(slices, R), dim3(256), 0, s, pdl, x, ldx, V, out, pv, pi, counters));
}

}  // extern "C"
