// SPDX-License-Identifier: Apache-2.0
//
// Causal attention of R <= 16 new rows over a KV cache (decode / verification), head_dim 256, GQA.
//
// The new rows' keys / values are already in the cache at slots kv_len .. kv_len + R - 1 (*kv_len read on the
// device, so the call can sit in a CUDA graph whose length changes every replay). Row r sees slots
// 0 .. kv_len + r. Split-KV: block (kv head, split) covers keys [split * chunk, +chunk); its warps each take 16 of
// the group's query rows (query index = row * group + head in group), 16-key tiles double-buffered through shared
// memory, scores and P.V on mma.m16n8k16 (BF16 in, FP32 accumulate, P rounded to BF16 as in the reference),
// online softmax in FP32. Partials (unnormalised O, running max, sum) go to a scratch; attn_rows_combine merges
// the splits in order (deterministic).
#include <algorithm>
#include <cstdlib>

#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/hybrid_sm120.h"
#include "hybrid_sm120/launch.cuh"

namespace frt_hybrid {
namespace {

constexpr int kKeys = 16;  // keys per tile
constexpr int kNS = 2;     // K / V pipeline stages (attn_rows_kernel default; NS template parameter)

// Key ranges: MODE 0 (cache, causal): keys [0, *base + R), row r sees keys <= *base + r.
//             MODE 1 (ring, window, block bidirectional): keys [max(0, p - window), p + R) with p = *base, row r
//             sees keys >= p + r - window; key k lives in slot k & ring_mask.
//             MODE 2 (ring, window, block causal): as MODE 1, but row r sees block keys <= p + r only.
struct AttnRows {
  const __nv_bfloat16* q;  // [R][heads][D]
  const __nv_bfloat16* k;  // [slots][kv_heads][D]
  const __nv_bfloat16* v;
  const int* base;
  float* o_part;    // [splits][R * heads][D]
  float* ml_part;   // [splits][R * heads][2]  (max in log2 units, sum)
  int R, heads, kv_heads, chunk, max_splits;
  float scale_log2;  // softmax scale * log2(e)
  int window, ring_mask;
  int target_splits;  // > 0: keys per split from the live key count (about this many splits), else `chunk`
};

// Keys per split: fixed, or sized on the device from the live key count n so the grid's active blocks stay about
// target_splits per kv head however long the context (the combine computes the same).
__device__ __forceinline__ int split_chunk(const AttnRows& p, int n) {
  if (p.target_splits <= 0) return p.chunk;
  int c = (n + p.target_splits - 1) / p.target_splits;
  c = max(c, (n + p.max_splits - 1) / p.max_splits);
  return max(16, (c + 15) / 16 * 16);
}

template <int MODE>
__device__ __forceinline__ void key_range(const AttnRows& p, int base, int& lo, int& hi) {
  if (MODE == 0) { lo = 0; hi = base + p.R; }
  else { lo = max(0, base - p.window); hi = base + p.R; }
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t r[4], const void* smem) {
  uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a));
}

// NS: K / V tiles in flight (stages); the per-split arithmetic does not depend on it
template <int MT, int kD, int MODE, int NS = kNS>
__global__ void __launch_bounds__(MT * 32) attn_rows_kernel(const __grid_constant__ AttnRows p) {
  constexpr int kLd = kD + 8;  // padded smem row (bf16)
  extern __shared__ __align__(16) uint8_t smem_raw[];
  // Q is staged through the start of the K / V area once, then held in registers (A fragments)
  __nv_bfloat16* sq = reinterpret_cast<__nv_bfloat16*>(smem_raw);              // [MT*16][kLd] (transient)
  __nv_bfloat16* sk = reinterpret_cast<__nv_bfloat16*>(smem_raw);             // [NS][kKeys][kLd]
  __nv_bfloat16* sv = sk + NS * kKeys * kLd;                                   // [NS][kKeys][kLd]
  const int g = blockIdx.x, split = blockIdx.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int group = p.heads / p.kv_heads;
  const int nq = p.R * group;
  pdl_wait();
  const int base = *p.base;
  int lo, T;
  key_range<MODE>(p, base, lo, T);
  const int chunk = split_chunk(p, T - lo);
  const int k0 = lo + split * chunk;
  if (k0 >= T) return;
  const int k1 = min(T, k0 + chunk);
  // stage Q rows of this kv head: query index qi = r * group + j -> q[r][g * group + j]
  for (int c = threadIdx.x; c < MT * 16 * (kD / 8); c += MT * 32) {
    const int qi = c / (kD / 8), cc = c % (kD / 8);
    uint4 val = make_uint4(0, 0, 0, 0);
    if (qi < nq) {
      const int r = qi / group, j = qi % group;
      val = *reinterpret_cast<const uint4*>(p.q + ((size_t)r * p.heads + g * group + j) * kD + cc * 8);
    }
    *reinterpret_cast<uint4*>(sq + qi * kLd + cc * 8) = val;
  }
  __syncthreads();
  uint32_t qf[kD / 16][4];
  {
    const __nv_bfloat16* qa0 = sq + (warp * 16 + (lane & 15)) * kLd + 8 * (lane >> 4);
#pragma unroll
    for (int ks = 0; ks < kD / 16; ++ks) ldmatrix_x4(qf[ks], qa0 + ks * 16);
  }
  __syncthreads();
  auto load_tile = [&](int buf, int kt) {
    for (int c = threadIdx.x; c < kKeys * (kD / 8); c += MT * 32) {
      const int kk = c / (kD / 8), cc = c % (kD / 8);
      int key = min(kt + kk, T - 1);
      if (MODE != 0) key &= p.ring_mask;
      cp_async16(sk + (buf * kKeys + kk) * kLd + cc * 8, p.k + ((size_t)key * p.kv_heads + g) * kD + cc * 8);
      cp_async16(sv + (buf * kKeys + kk) * kLd + cc * 8, p.v + ((size_t)key * p.kv_heads + g) * kD + cc * 8);
    }
    asm volatile("cp.async.commit_group;");
  };
  // prologue: NS - 1 tiles in flight (empty groups keep the group count uniform)
#pragma unroll
  for (int st = 0; st < NS - 1; ++st) {
    if (k0 + st * kKeys < k1) load_tile(st, k0 + st * kKeys);
    else asm volatile("cp.async.commit_group;");
  }

  const int gid = lane >> 2, t = lane & 3;
  const int qr0 = warp * 16 + gid, qr1 = qr0 + 8;  // this thread's two query rows
  // visible keys per row: [low, lim]; rows past nq see nothing useful
  int low0, low1, lim0, lim1;
  if (MODE == 0) {
    low0 = low1 = 0;
    lim0 = qr0 < nq ? base + qr0 / group : -1;
    lim1 = qr1 < nq ? base + qr1 / group : -1;
  } else {
    low0 = base + qr0 / group - p.window;
    low1 = base + qr1 / group - p.window;
    lim0 = qr0 < nq ? (MODE == 2 ? base + qr0 / group : T - 1) : -1;
    lim1 = qr1 < nq ? (MODE == 2 ? base + qr1 / group : T - 1) : -1;
  }
  constexpr int NO = kD / 8;
  float o[NO][4];
#pragma unroll
  for (int i = 0; i < NO; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;

  int buf = 0, it = 0;
  for (int kt = k0; kt < k1; kt += kKeys, ++it, buf = (buf + 1 == NS ? 0 : buf + 1)) {
    {
      const int nk = kt + (NS - 1) * kKeys;
      const int nb = (it + NS - 1) % NS;
      if (nk < k1) load_tile(nb, nk);
      else asm volatile("cp.async.commit_group;");
      asm volatile("cp.async.wait_group %0;" ::"n"(NS - 1) : "memory");
    }
    __syncthreads();
    // scores: 16 query rows x 16 keys (2 n-tiles of 8)
    float s[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    const __nv_bfloat16* kb = sk + (buf * kKeys + (lane & 7) + 8 * (lane >> 4)) * kLd + 8 * ((lane >> 3) & 1);
#pragma unroll
    for (int ks = 0; ks < kD / 16; ++ks) {
      uint32_t b[4];
      const uint32_t* a = qf[ks];
      // b: keys 0..7 (dims ks*16 + 0..7, 8..15), keys 8..15 (same dims)
      ldmatrix_x4(b, kb + ks * 16);
      mma_bf16_16816(s[0], a, b[0], b[1]);
      mma_bf16_16816(s[1], a, b[2], b[3]);
    }
    // mask + online softmax (log2 domain)
    float mx0 = m0, mx1 = m1;
#pragma unroll
    for (int n = 0; n < 2; ++n) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int key = kt + n * 8 + 2 * t + e;
        s[n][e] = (key >= low0 && key <= lim0 && key < k1) ? s[n][e] * p.scale_log2 : -INFINITY;
        s[n][2 + e] = (key >= low1 && key <= lim1 && key < k1) ? s[n][2 + e] * p.scale_log2 : -INFINITY;
        mx0 = fmaxf(mx0, s[n][e]);
        mx1 = fmaxf(mx1, s[n][2 + e]);
      }
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
    const float c0 = mx0 == -INFINITY ? 1.f : exp2f(m0 - mx0);
    const float c1 = mx1 == -INFINITY ? 1.f : exp2f(m1 - mx1);
    m0 = mx0;
    m1 = mx1;
    float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
    for (int n = 0; n < 2; ++n) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        s[n][e] = mx0 == -INFINITY ? 0.f : exp2f(s[n][e] - mx0);
        s[n][2 + e] = mx1 == -INFINITY ? 0.f : exp2f(s[n][2 + e] - mx1);
        ps0 += s[n][e];
        ps1 += s[n][2 + e];
      }
    }
    l0 = l0 * c0 + ps0;  // per-thread partial sums (quad-reduced at the end)
    l1 = l1 * c1 + ps1;
#pragma unroll
    for (int i = 0; i < NO; ++i) {
      o[i][0] *= c0; o[i][1] *= c0; o[i][2] *= c1; o[i][3] *= c1;
    }
    // P (BF16) as the A operand over the 16 keys
    uint32_t pa[4];
    pa[0] = pack_bf16x2(s[0][0], s[0][1]);
    pa[1] = pack_bf16x2(s[0][2], s[0][3]);
    pa[2] = pack_bf16x2(s[1][0], s[1][1]);
    pa[3] = pack_bf16x2(s[1][2], s[1][3]);
    // V as B (keys x dims): ldmatrix.trans of the [key][dim] tile, 2 n-tiles (16 dims) per x4
    const __nv_bfloat16* vb = sv + (buf * kKeys + (lane & 7) + 8 * ((lane >> 3) & 1)) * kLd + 8 * (lane >> 4);
#pragma unroll
    for (int nd = 0; nd < kD / 16; ++nd) {
      uint32_t b[4];
      ldmatrix_x4_trans(b, vb + nd * 16);
      mma_bf16_16816(o[2 * nd], pa, b[0], b[1]);
      mma_bf16_16816(o[2 * nd + 1], pa, b[2], b[3]);
    }
    __syncthreads();
  }
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  // partials: query index qi -> (r, head g*group + j) -> flat r * heads + head
  auto flat = [&](int qi) { return (qi / group) * p.heads + g * group + qi % group; };
  if (qr0 < nq) {
    float* dst = p.o_part + ((size_t)split * p.R * p.heads + flat(qr0)) * kD;
#pragma unroll
    for (int i = 0; i < NO; ++i) *reinterpret_cast<float2*>(dst + i * 8 + 2 * t) = make_float2(o[i][0], o[i][1]);
    if (t == 0) *reinterpret_cast<float2*>(p.ml_part + ((size_t)split * p.R * p.heads + flat(qr0)) * 2) = make_float2(m0, l0);
  }
  if (qr1 < nq) {
    float* dst = p.o_part + ((size_t)split * p.R * p.heads + flat(qr1)) * kD;
#pragma unroll
    for (int i = 0; i < NO; ++i) *reinterpret_cast<float2*>(dst + i * 8 + 2 * t) = make_float2(o[i][2], o[i][3]);
    if (t == 0) *reinterpret_cast<float2*>(p.ml_part + ((size_t)split * p.R * p.heads + flat(qr1)) * 2) = make_float2(m1, l1);
  }
}

// Decode form of attn_rows_kernel (one warp, <= 16 query rows, 32-key splits, MODE 0), same arithmetic per split:
// the K / V tiles are issued first (K0, V0, K1; V1 reuses K0's slot once tile 0 is done: 25 KB instead of 34, so 3
// blocks per SM instead of 2), the Q fragments come straight from global memory (the values ldmatrix gives from
// the staged rows; no staging round trip before the K / V loads).
template <int kD>
__global__ void __launch_bounds__(32) attn_rows_dec_kernel(const __grid_constant__ AttnRows p) {
  constexpr int kLd = kD + 8;
  extern __shared__ __align__(16) uint8_t smem_raw[];
  __nv_bfloat16* slot[3];
  slot[0] = reinterpret_cast<__nv_bfloat16*>(smem_raw);
  slot[1] = slot[0] + kKeys * kLd;
  slot[2] = slot[1] + kKeys * kLd;
  const int g = blockIdx.x, split = blockIdx.y;
  const int lane = threadIdx.x;
  const int group = p.heads / p.kv_heads;
  const int nq = p.R * group;
  pdl_wait();
  const int base = *p.base;
  const int T = base + p.R;
  const int k0 = split * p.chunk;
  if (k0 >= T) return;
  const int k1 = min(T, k0 + p.chunk);
  const bool two = k0 + kKeys < k1;
  auto load = [&](__nv_bfloat16* dst, const __nv_bfloat16* src, int kt) {
    for (int c = lane; c < kKeys * (kD / 8); c += 32) {
      const int kk = c / (kD / 8), cc = c % (kD / 8);
      const int key = min(kt + kk, T - 1);
      cp_async16(dst + kk * kLd + cc * 8, src + ((size_t)key * p.kv_heads + g) * kD + cc * 8);
    }
  };
  load(slot[0], p.k, k0);
  load(slot[2], p.v, k0);
  cp_async_commit();
  if (two) load(slot[1], p.k, k0 + kKeys);
  cp_async_commit();
  const int gid = lane >> 2, t = lane & 3;
  // A fragments of query rows gid, gid + 8 (qi = r * group + j -> q[r][g * group + j]; rows >= nq are zero)
  uint32_t qf[kD / 16][4];
  {
    const __nv_bfloat16* q0 = nullptr;
    const __nv_bfloat16* q1 = nullptr;
    if (gid < nq) q0 = p.q + ((size_t)(gid / group) * p.heads + g * group + gid % group) * kD;
    if (gid + 8 < nq) q1 = p.q + ((size_t)((gid + 8) / group) * p.heads + g * group + (gid + 8) % group) * kD;
#pragma unroll
    for (int ks = 0; ks < kD / 16; ++ks) {
      qf[ks][0] = q0 ? *reinterpret_cast<const uint32_t*>(q0 + ks * 16 + 2 * t) : 0u;
      qf[ks][1] = q1 ? *reinterpret_cast<const uint32_t*>(q1 + ks * 16 + 2 * t) : 0u;
      qf[ks][2] = q0 ? *reinterpret_cast<const uint32_t*>(q0 + ks * 16 + 8 + 2 * t) : 0u;
      qf[ks][3] = q1 ? *reinterpret_cast<const uint32_t*>(q1 + ks * 16 + 8 + 2 * t) : 0u;
    }
  }
  const int qr0 = gid, qr1 = gid + 8;
  const int lim0 = qr0 < nq ? base + qr0 / group : -1;
  const int lim1 = qr1 < nq ? base + qr1 / group : -1;
  constexpr int NO = kD / 8;
  float o[NO][4];
#pragma unroll
  for (int i = 0; i < NO; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
  uint32_t pa[4];
  // scores, mask, online softmax, rescale, P (attn_rows_kernel's loop body up to the P.V products)
  auto scores = [&](const __nv_bfloat16* sk, int kt) {
    float s[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    const __nv_bfloat16* kb = sk + ((lane & 7) + 8 * (lane >> 4)) * kLd + 8 * ((lane >> 3) & 1);
#pragma unroll
    for (int ks = 0; ks < kD / 16; ++ks) {
      uint32_t b[4];
      const uint32_t* a = qf[ks];
      ldmatrix_x4(b, kb + ks * 16);
      mma_bf16_16816(s[0], a, b[0], b[1]);
      mma_bf16_16816(s[1], a, b[2], b[3]);
    }
    float mx0 = m0, mx1 = m1;
#pragma unroll
    for (int n = 0; n < 2; ++n) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int key = kt + n * 8 + 2 * t + e;
        s[n][e] = (key >= 0 && key <= lim0 && key < k1) ? s[n][e] * p.scale_log2 : -INFINITY;
        s[n][2 + e] = (key >= 0 && key <= lim1 && key < k1) ? s[n][2 + e] * p.scale_log2 : -INFINITY;
        mx0 = fmaxf(mx0, s[n][e]);
        mx1 = fmaxf(mx1, s[n][2 + e]);
      }
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
    const float c0 = mx0 == -INFINITY ? 1.f : exp2f(m0 - mx0);
    const float c1 = mx1 == -INFINITY ? 1.f : exp2f(m1 - mx1);
    m0 = mx0;
    m1 = mx1;
    float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
    for (int n = 0; n < 2; ++n) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        s[n][e] = mx0 == -INFINITY ? 0.f : exp2f(s[n][e] - mx0);
        s[n][2 + e] = mx1 == -INFINITY ? 0.f : exp2f(s[n][2 + e] - mx1);
        ps0 += s[n][e];
        ps1 += s[n][2 + e];
      }
    }
    l0 = l0 * c0 + ps0;
    l1 = l1 * c1 + ps1;
#pragma unroll
    for (int i = 0; i < NO; ++i) {
      o[i][0] *= c0; o[i][1] *= c0; o[i][2] *= c1; o[i][3] *= c1;
    }
    pa[0] = pack_bf16x2(s[0][0], s[0][1]);
    pa[1] = pack_bf16x2(s[0][2], s[0][3]);
    pa[2] = pack_bf16x2(s[1][0], s[1][1]);
    pa[3] = pack_bf16x2(s[1][2], s[1][3]);
  };
  auto pv = [&](const __nv_bfloat16* sv) {
    const __nv_bfloat16* vb = sv + ((lane & 7) + 8 * ((lane >> 3) & 1)) * kLd + 8 * (lane >> 4);
#pragma unroll
    for (int nd = 0; nd < kD / 16; ++nd) {
      uint32_t b[4];
      ldmatrix_x4_trans(b, vb + nd * 16);
      mma_bf16_16816(o[2 * nd], pa, b[0], b[1]);
      mma_bf16_16816(o[2 * nd + 1], pa, b[2], b[3]);
    }
  };
  cp_async_wait<1>();   // K0, V0
  __syncwarp();
  scores(slot[0], k0);
  pv(slot[2]);
  if (two) {
    __syncwarp();          // K0 consumed: V1 takes its slot
    load(slot[0], p.v, k0 + kKeys);
    cp_async_commit();
    cp_async_wait<1>();    // K1
    __syncwarp();
    scores(slot[1], k0 + kKeys);
    cp_async_wait<0>();    // V1
    __syncwarp();
    pv(slot[0]);
  }
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  auto flat = [&](int qi) { return (qi / group) * p.heads + g * group + qi % group; };
  if (qr0 < nq) {
    float* dst = p.o_part + ((size_t)split * p.R * p.heads + flat(qr0)) * kD;
#pragma unroll
    for (int i = 0; i < NO; ++i) *reinterpret_cast<float2*>(dst + i * 8 + 2 * t) = make_float2(o[i][0], o[i][1]);
    if (t == 0) *reinterpret_cast<float2*>(p.ml_part + ((size_t)split * p.R * p.heads + flat(qr0)) * 2) = make_float2(m0, l0);
  }
  if (qr1 < nq) {
    float* dst = p.o_part + ((size_t)split * p.R * p.heads + flat(qr1)) * kD;
#pragma unroll
    for (int i = 0; i < NO; ++i) *reinterpret_cast<float2*>(dst + i * 8 + 2 * t) = make_float2(o[i][2], o[i][3]);
    if (t == 0) *reinterpret_cast<float2*>(p.ml_part + ((size_t)split * p.R * p.heads + flat(qr1)) * 2) = make_float2(m1, l1);
  }
}

// Key-group variant: the block's warps are KG key groups x MT row warps. Each group walks every KG-th 16-key tile
// of the split with its own double-buffered K / V stages (named barrier per group) and its own online softmax; the
// groups' (m, l, O) meet in shared memory at the end (tree, then the same partials as above). More warps on the
// same rows hide the per-tile latency chain (scores -> softmax -> P.V) that bounds the one-group kernel.
template <int MT, int KG, int kD, int MODE>
__global__ void __launch_bounds__(MT * KG * 32, 1) attn_rows_kg_kernel(const __grid_constant__ AttnRows p) {
  constexpr int kLd = kD + 8;
  constexpr int NO = kD / 8;
  constexpr int kGroupThreads = MT * 32;
  extern __shared__ __align__(16) uint8_t smem_raw[];
  __nv_bfloat16* sq = reinterpret_cast<__nv_bfloat16*>(smem_raw);   // [MT*16][kLd] (transient)
  const int g = blockIdx.x, split = blockIdx.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int kg = warp / MT, w = warp % MT;
  const int gt = threadIdx.x - kg * kGroupThreads;                 // thread index inside the key group
  __nv_bfloat16* sk = reinterpret_cast<__nv_bfloat16*>(smem_raw) + (size_t)kg * kNS * 2 * kKeys * kLd;
  __nv_bfloat16* sv = sk + kNS * kKeys * kLd;
  const int group = p.heads / p.kv_heads;
  const int nq = p.R * group;
  pdl_wait();
  const int base = *p.base;
  int lo, T;
  key_range<MODE>(p, base, lo, T);
  const int chunk = split_chunk(p, T - lo);
  const int k0 = lo + split * chunk;
  if (k0 >= T) return;
  const int k1 = min(T, k0 + chunk);
  for (int c = threadIdx.x; c < MT * 16 * (kD / 8); c += MT * KG * 32) {
    const int qi = c / (kD / 8), cc = c % (kD / 8);
    uint4 val = make_uint4(0, 0, 0, 0);
    if (qi < nq) {
      const int r = qi / group, j = qi % group;
      val = *reinterpret_cast<const uint4*>(p.q + ((size_t)r * p.heads + g * group + j) * kD + cc * 8);
    }
    *reinterpret_cast<uint4*>(sq + qi * kLd + cc * 8) = val;
  }
  __syncthreads();
  uint32_t qf[kD / 16][4];
  {
    const __nv_bfloat16* qa0 = sq + (w * 16 + (lane & 15)) * kLd + 8 * (lane >> 4);
#pragma unroll
    for (int ks = 0; ks < kD / 16; ++ks) ldmatrix_x4(qf[ks], qa0 + ks * 16);
  }
  __syncthreads();
  auto gbar = [&]() { asm volatile("bar.sync %0, %1;" ::"r"(1 + kg), "r"(kGroupThreads) : "memory"); };
  auto load_tile = [&](int buf, int kt) {
    for (int c = gt; c < kKeys * (kD / 8); c += kGroupThreads) {
      const int kk = c / (kD / 8), cc = c % (kD / 8);
      int key = min(kt + kk, T - 1);
      if (MODE != 0) key &= p.ring_mask;
      cp_async16(sk + (buf * kKeys + kk) * kLd + cc * 8, p.k + ((size_t)key * p.kv_heads + g) * kD + cc * 8);
      cp_async16(sv + (buf * kKeys + kk) * kLd + cc * 8, p.v + ((size_t)key * p.kv_heads + g) * kD + cc * 8);
    }
    asm volatile("cp.async.commit_group;");
  };
  const int step = KG * kKeys;
  const int first = k0 + kg * kKeys;
#pragma unroll
  for (int st = 0; st < kNS - 1; ++st) {
    if (first + st * step < k1) load_tile(st, first + st * step);
    else asm volatile("cp.async.commit_group;");
  }
  const int gid = lane >> 2, t = lane & 3;
  const int qr0 = w * 16 + gid, qr1 = qr0 + 8;
  int low0, low1, lim0, lim1;
  if (MODE == 0) {
    low0 = low1 = 0;
    lim0 = qr0 < nq ? base + qr0 / group : -1;
    lim1 = qr1 < nq ? base + qr1 / group : -1;
  } else {
    low0 = base + qr0 / group - p.window;
    low1 = base + qr1 / group - p.window;
    lim0 = qr0 < nq ? (MODE == 2 ? base + qr0 / group : T - 1) : -1;
    lim1 = qr1 < nq ? (MODE == 2 ? base + qr1 / group : T - 1) : -1;
  }
  float o[NO][4];
#pragma unroll
  for (int i = 0; i < NO; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
  int buf = 0, it = 0;
  for (int kt = first; kt < k1; kt += step, ++it, buf = (buf + 1 == kNS ? 0 : buf + 1)) {
    {
      const int nk = kt + (kNS - 1) * step;
      const int nb = (it + kNS - 1) % kNS;
      if (nk < k1) load_tile(nb, nk);
      else asm volatile("cp.async.commit_group;");
      asm volatile("cp.async.wait_group %0;" ::"n"(kNS - 1) : "memory");
    }
    gbar();
    float s[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    const __nv_bfloat16* kb = sk + (buf * kKeys + (lane & 7) + 8 * (lane >> 4)) * kLd + 8 * ((lane >> 3) & 1);
#pragma unroll
    for (int ks = 0; ks < kD / 16; ++ks) {
      uint32_t b[4];
      ldmatrix_x4(b, kb + ks * 16);
      mma_bf16_16816(s[0], qf[ks], b[0], b[1]);
      mma_bf16_16816(s[1], qf[ks], b[2], b[3]);
    }
    float mx0 = m0, mx1 = m1;
#pragma unroll
    for (int n = 0; n < 2; ++n) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int key = kt + n * 8 + 2 * t + e;
        s[n][e] = (key >= low0 && key <= lim0 && key < k1) ? s[n][e] * p.scale_log2 : -INFINITY;
        s[n][2 + e] = (key >= low1 && key <= lim1 && key < k1) ? s[n][2 + e] * p.scale_log2 : -INFINITY;
        mx0 = fmaxf(mx0, s[n][e]);
        mx1 = fmaxf(mx1, s[n][2 + e]);
      }
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
    const float c0 = mx0 == -INFINITY ? 1.f : exp2f(m0 - mx0);
    const float c1 = mx1 == -INFINITY ? 1.f : exp2f(m1 - mx1);
    m0 = mx0;
    m1 = mx1;
    float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
    for (int n = 0; n < 2; ++n) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        s[n][e] = mx0 == -INFINITY ? 0.f : exp2f(s[n][e] - mx0);
        s[n][2 + e] = mx1 == -INFINITY ? 0.f : exp2f(s[n][2 + e] - mx1);
        ps0 += s[n][e];
        ps1 += s[n][2 + e];
      }
    }
    l0 = l0 * c0 + ps0;
    l1 = l1 * c1 + ps1;
#pragma unroll
    for (int i = 0; i < NO; ++i) {
      o[i][0] *= c0; o[i][1] *= c0; o[i][2] *= c1; o[i][3] *= c1;
    }
    uint32_t pa[4];
    pa[0] = pack_bf16x2(s[0][0], s[0][1]);
    pa[1] = pack_bf16x2(s[0][2], s[0][3]);
    pa[2] = pack_bf16x2(s[1][0], s[1][1]);
    pa[3] = pack_bf16x2(s[1][2], s[1][3]);
    const __nv_bfloat16* vb = sv + (buf * kKeys + (lane & 7) + 8 * ((lane >> 3) & 1)) * kLd + 8 * (lane >> 4);
#pragma unroll
    for (int nd = 0; nd < kD / 16; ++nd) {
      uint32_t b[4];
      ldmatrix_x4_trans(b, vb + nd * 16);
      mma_bf16_16816(o[2 * nd], pa, b[0], b[1]);
      mma_bf16_16816(o[2 * nd + 1], pa, b[2], b[3]);
    }
    gbar();
  }
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  // merge the key groups into group 0: halve the live groups each round through shared memory
  float* xo = reinterpret_cast<float*>(smem_raw);                      // [KG/2][MT][NO*4][32]
  float* xm = xo + (size_t)((KG + 1) / 2) * MT * NO * 4 * 32;         // [KG/2][MT][4][32]: m0 m1 l0 l1
#pragma unroll
  for (int live = KG; live > 1; live = (live + 1) / 2) {
    const int half = (live + 1) / 2;
    __syncthreads();
    if (kg >= half && kg < live) {
      const int slot = (kg - half) * MT + w;
      float* d = xo + (size_t)slot * NO * 4 * 32;
#pragma unroll
      for (int i = 0; i < NO; ++i)
#pragma unroll
        for (int e = 0; e < 4; ++e) d[(i * 4 + e) * 32 + lane] = o[i][e];
      float* dm = xm + (size_t)slot * 4 * 32;
      dm[lane] = m0; dm[32 + lane] = m1; dm[64 + lane] = l0; dm[96 + lane] = l1;
    }
    __syncthreads();
    if (kg < live - half) {
      const int slot = kg * MT + w;
      const float* d = xo + (size_t)slot * NO * 4 * 32;
      const float* dm = xm + (size_t)slot * 4 * 32;
      const float bm0 = dm[lane], bm1 = dm[32 + lane], bl0 = dm[64 + lane], bl1 = dm[96 + lane];
      const float M0 = fmaxf(m0, bm0), M1 = fmaxf(m1, bm1);
      const float a0 = M0 == -INFINITY ? 0.f : exp2f(m0 - M0), b0 = M0 == -INFINITY ? 0.f : exp2f(bm0 - M0);
      const float a1 = M1 == -INFINITY ? 0.f : exp2f(m1 - M1), b1 = M1 == -INFINITY ? 0.f : exp2f(bm1 - M1);
#pragma unroll
      for (int i = 0; i < NO; ++i) {
        o[i][0] = o[i][0] * a0 + d[(i * 4 + 0) * 32 + lane] * b0;
        o[i][1] = o[i][1] * a0 + d[(i * 4 + 1) * 32 + lane] * b0;
        o[i][2] = o[i][2] * a1 + d[(i * 4 + 2) * 32 + lane] * b1;
        o[i][3] = o[i][3] * a1 + d[(i * 4 + 3) * 32 + lane] * b1;
      }
      l0 = l0 * a0 + bl0 * b0;
      l1 = l1 * a1 + bl1 * b1;
      m0 = M0;
      m1 = M1;
    }
  }
  if (kg != 0) return;
  auto flat = [&](int qi) { return (qi / group) * p.heads + g * group + qi % group; };
  if (qr0 < nq) {
    float* dst = p.o_part + ((size_t)split * p.R * p.heads + flat(qr0)) * kD;
#pragma unroll
    for (int i = 0; i < NO; ++i) *reinterpret_cast<float2*>(dst + i * 8 + 2 * t) = make_float2(o[i][0], o[i][1]);
    if (t == 0) *reinterpret_cast<float2*>(p.ml_part + ((size_t)split * p.R * p.heads + flat(qr0)) * 2) = make_float2(m0, l0);
  }
  if (qr1 < nq) {
    float* dst = p.o_part + ((size_t)split * p.R * p.heads + flat(qr1)) * kD;
#pragma unroll
    for (int i = 0; i < NO; ++i) *reinterpret_cast<float2*>(dst + i * 8 + 2 * t) = make_float2(o[i][2], o[i][3]);
    if (t == 0) *reinterpret_cast<float2*>(p.ml_part + ((size_t)split * p.R * p.heads + flat(qr1)) * 2) = make_float2(m1, l1);
  }
}

// out[r][h][d] = sum_s exp2(m_s - M) O_s / sum_s exp2(m_s - M) l_s over the splits that saw keys
template <int kD, int MODE>
__global__ void __launch_bounds__(256) attn_rows_combine_kernel(const __grid_constant__ AttnRows p,
                                                                __nv_bfloat16* __restrict__ out,
                                                                const __nv_bfloat16* __restrict__ qg, int ldq) {
  pdl_wait();
  const float* o_part = p.o_part;
  const float* ml_part = p.ml_part;
  const int R = p.R, heads = p.heads;
  const int item = blockIdx.x;  // r * heads + h
  int lo, T;
  key_range<MODE>(p, *p.base, lo, T);
  const int chunk = split_chunk(p, T - lo);
  const int ns = (T - lo + chunk - 1) / chunk;
  // split weights: all (m, l) loaded at once, max and normalisers from shared memory
  __shared__ float sw[512];
  __shared__ float s_red[2];
  const int d = threadIdx.x;
  for (int s = d; s < ns; s += kD) sw[s] = ml_part[((size_t)s * R * heads + item) * 2];
  __syncthreads();
  if (d < 32) {
    float m = -INFINITY;
    for (int s = d; s < ns; s += 32) m = fmaxf(m, sw[s]);
    m = warp_max(m);
    if (d == 0) s_red[0] = m;
  }
  __syncthreads();
  const float M = s_red[0];
  for (int s = d; s < ns; s += kD) {
    const float m = sw[s];
    sw[s] = m == -INFINITY ? 0.f : exp2f(m - M);
  }
  __syncthreads();
  if (d < 32) {
    float L = 0.f;
    for (int s = d; s < ns; s += 32) L += sw[s] * ml_part[((size_t)s * R * heads + item) * 2 + 1];
    L = warp_sum(L);
    if (d == 0) s_red[1] = L;
  }
  __syncthreads();
  const float L = s_red[1];
  float acc = 0.f;
  const float* op = o_part + (size_t)item * kD + d;
  const size_t stride = (size_t)R * heads * kD;
#pragma unroll 8
  for (int s = 0; s < ns; ++s) acc += sw[s] * op[s * stride];
  const __nv_bfloat16 o = __float2bfloat16_rn(acc / L);
  if (qg) {   // output gate (the arithmetic of attn_gate): o * bf16(sigmoid(gate)), gate after the head's q in qg
    const int r = item / heads, h = item - r * heads;
    const float g = __bfloat162float(qg[(size_t)r * ldq + (size_t)h * 2 * kD + kD + d]);
    const float sg = round_bf16(1.f / (1.f + expf(-g)));
    out[(size_t)item * kD + d] = __float2bfloat16_rn(__bfloat162float(o) * sg);
  } else {
    out[(size_t)item * kD + d] = o;
  }
}

// Many splits (short chunks for decode-size calls): the same merge spread over blocks of (item, 32 dims) and 8
// groups of splits per block (attn_rows_combine_kernel walks every split in one thread: a long dependent chain).
// Values differ from attn_rows_combine_kernel only in the FP32 summation order of the weighted partials.
template <int kD, int MODE>
__global__ void __launch_bounds__(256) attn_rows_combine_wide_kernel(const __grid_constant__ AttnRows p,
                                                                     __nv_bfloat16* __restrict__ out,
                                                                     const __nv_bfloat16* __restrict__ qg, int ldq) {
  pdl_wait();
  const int R = p.R, heads = p.heads;
  const int item = blockIdx.x, dg = blockIdx.y;   // item = r * heads + h; dims dg * 32 ..
  const int tid = threadIdx.x, dd = tid & 31, sgp = tid >> 5;
  int lo, T;
  key_range<MODE>(p, *p.base, lo, T);
  const int chunk = split_chunk(p, T - lo);
  const int ns = (T - lo + chunk - 1) / chunk;
  __shared__ float sw[512];
  __shared__ float s_red[2];
  __shared__ float part[8][33];
  for (int s = tid; s < ns; s += 256) sw[s] = p.ml_part[((size_t)s * R * heads + item) * 2];
  __syncthreads();
  if (tid < 32) {
    float m = -INFINITY;
    for (int s = tid; s < ns; s += 32) m = fmaxf(m, sw[s]);
    m = warp_max(m);
    if (tid == 0) s_red[0] = m;
  }
  __syncthreads();
  const float M = s_red[0];
  for (int s = tid; s < ns; s += 256) {
    const float m = sw[s];
    sw[s] = m == -INFINITY ? 0.f : exp2f(m - M);
  }
  __syncthreads();
  if (tid < 32) {
    float L = 0.f;
    for (int s = tid; s < ns; s += 32) L += sw[s] * p.ml_part[((size_t)s * R * heads + item) * 2 + 1];
    L = warp_sum(L);
    if (tid == 0) s_red[1] = L;
  }
  const size_t stride = (size_t)R * heads * kD;
  const float* op = p.o_part + (size_t)item * kD + dg * 32 + dd;
  float acc = 0.f;
#pragma unroll 4
  for (int s = sgp; s < ns; s += 8) acc += sw[s] * op[s * stride];
  part[sgp][dd] = acc;
  __syncthreads();
  if (sgp == 0) {
    float a = 0.f;
#pragma unroll
    for (int g = 0; g < 8; ++g) a += part[g][dd];
    const int d = dg * 32 + dd;
    const __nv_bfloat16 o = __float2bfloat16_rn(a / s_red[1]);
    if (qg) {   // output gate, as attn_rows_combine_kernel
      const int r = item / heads, h = item - r * heads;
      const float g = __bfloat162float(qg[(size_t)r * ldq + (size_t)h * 2 * kD + kD + d]);
      const float sg = round_bf16(1.f / (1.f + expf(-g)));
      out[(size_t)item * kD + d] = __float2bfloat16_rn(__bfloat162float(o) * sg);
    } else {
      out[(size_t)item * kD + d] = o;
    }
  }
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

static int g_attn_dec = getenv("FRT_HY_ATTN_DEC") ? atoi(getenv("FRT_HY_ATTN_DEC")) : 1;   // attn_rows_dec_kernel
static int g_combine_wide_from = -1;   // splits at which decode-size calls take the wide merge (FRT_HY_COMBINE_WIDE)
extern "C" void frt_hy_set_combine_wide(int from) { g_combine_wide_from = from; }   // 0: off (experiments)
extern "C" void frt_hy_set_attn_dec(int on) { g_attn_dec = on; }
// K / V stages of the 4-warp rows kernel (verification rows, drafter blocks): 4 (default; 2, 3)
static int g_attn_ns = getenv("FRT_HY_ATTN_NS") ? atoi(getenv("FRT_HY_ATTN_NS")) : 4;
extern "C" void frt_hy_set_attn_ns(int ns) { g_attn_ns = ns; }

template <int kD, int MODE>
static int attn_rows_launch(const AttnRows& p, void* out, cudaStream_t s, int pdl,
                            const __nv_bfloat16* qg = nullptr, int ldq = 0) {
  const int group = p.heads / p.kv_heads;
  int mt = (p.R * group + 15) / 16;
  const dim3 grid(p.kv_heads, p.max_splits);
  if (p.target_splits > 0 && mt <= 4) {
    static bool kg_attr[5] = {false, false, false, false, false};
    auto go_kg = [&](auto kern, int MT, int KG) {
      constexpr int kLd = kD + 8;
      const size_t q = (size_t)MT * 16 * kLd * 2;
      const size_t kv = (size_t)KG * kNS * 2 * kKeys * kLd * 2;
      const size_t mg = (size_t)((KG + 1) / 2) * MT * ((kD / 8) * 4 * 32 + 4 * 32) * 4;
      const size_t smem = std::max(q, std::max(kv, mg));
      if (!kg_attr[MT]) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        kg_attr[MT] = true;
      }
      return launch_k(kern, grid, dim3(MT * KG * 32), smem, s, pdl, p);
    };
    cudaError_t e;
    switch (mt) {
      // at most two warps per SMSP (16 K registers each: the FP32 O of a 256-wide head needs ~240 per thread) and
      // double-buffered K / V of at most 3 groups (99 KB, the sm_120 per-block limit)
      case 1: e = go_kg(attn_rows_kg_kernel<1, 3, kD, MODE>, 1, 3); break;
      case 2: e = go_kg(attn_rows_kg_kernel<2, 3, kD, MODE>, 2, 3); break;
      case 3: e = go_kg(attn_rows_kg_kernel<3, 2, kD, MODE>, 3, 2); break;
      default: e = go_kg(attn_rows_kg_kernel<4, 2, kD, MODE>, 4, 2); break;
    }
    if (e != cudaSuccess) return rc_of(e);
    return rc_of(launch_k(attn_rows_combine_kernel<kD, MODE>, dim3(p.R * p.heads), dim3(kD), 0, s, pdl, p,
                          (__nv_bfloat16*)out, qg, ldq));
  }
  static bool attr_done[7][5] = {};
  cudaError_t e;
  auto go = [&](auto kern, int MT, int NS = kNS) {
    const size_t smem = (size_t)(max(MT * 16, 2 * NS * kKeys)) * (kD + 8) * sizeof(__nv_bfloat16);
    if (!attr_done[MT][NS]) {
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      attr_done[MT][NS] = true;
    }
    return launch_k(kern, grid, dim3(MT * 32), smem, s, pdl, p);
  };
  if (MODE == 0 && mt == 1 && p.target_splits <= 0 && p.chunk == 2 * kKeys && g_attn_dec) {
    const size_t smem = (size_t)3 * kKeys * (kD + 8) * sizeof(__nv_bfloat16);
    e = launch_k(attn_rows_dec_kernel<kD>, grid, dim3(32), smem, s, pdl, p);
    mt = 0;
  }
  switch (mt) {
    case 0: break;
    case 1: e = go(attn_rows_kernel<1, kD, MODE>, 1); break;
    case 2: e = go(attn_rows_kernel<2, kD, MODE>, 2); break;
    case 3: e = go(attn_rows_kernel<3, kD, MODE>, 3); break;
    case 4:
      e = g_attn_ns == 4 ? go(attn_rows_kernel<4, kD, MODE, 4>, 4, 4)
        : g_attn_ns == 3 ? go(attn_rows_kernel<4, kD, MODE, 3>, 4, 3) : go(attn_rows_kernel<4, kD, MODE>, 4);
      break;
    case 5: e = go(attn_rows_kernel<5, kD, MODE>, 5); break;
    case 6: e = go(attn_rows_kernel<6, kD, MODE>, 6); break;
    default: return 2;
  }
  if (e != cudaSuccess) return rc_of(e);
  if (g_combine_wide_from < 0) {
    const char* env = getenv("FRT_HY_COMBINE_WIDE");
    g_combine_wide_from = env ? atoi(env) : 128;   // decode-size calls (32-key chunks: 512 splits); verify keeps the narrow merge
  }
  if (g_combine_wide_from > 0 && p.max_splits >= g_combine_wide_from && kD % 32 == 0)
    return rc_of(launch_k(attn_rows_combine_wide_kernel<kD, MODE>, dim3(p.R * p.heads, kD / 32), dim3(256), 0, s, pdl,
                          p, (__nv_bfloat16*)out, qg, ldq));
  return rc_of(launch_k(attn_rows_combine_kernel<kD, MODE>, dim3(p.R * p.heads), dim3(kD), 0, s, pdl, p,
                        (__nv_bfloat16*)out, qg, ldq));
}

extern "C" int frt_hy_attn_rows(const void* q, const void* k_cache, const void* v_cache, const int* kv_len, void* out,
                                float* o_part, float* ml_part, int R, int heads, int kv_heads, int D, int chunk,
                                int max_splits, int target_splits, float scale, cudaStream_t s, int pdl) {
  if (D != 256 || R < 1 || R > 16 || heads % kv_heads || chunk % kKeys) return 1;
  AttnRows p{(const __nv_bfloat16*)q, (const __nv_bfloat16*)k_cache, (const __nv_bfloat16*)v_cache, kv_len, o_part,
             ml_part, R, heads, kv_heads, chunk, max_splits, scale * 1.4426950408889634f, 0, 0, target_splits};
  return attn_rows_launch<256, 0>(p, out, s, pdl);
}

// frt_hy_attn_rows with the output gate of the gated attention fused into the combine: out = o * bf16(sigmoid(g)),
// g at qg[r * ldq + h * 2D + D + d] (the head's gate after its q, as attn_gate reads it). Same values as attn_rows
// then attn_gate.
extern "C" int frt_hy_attn_rows_gated(const void* q, const void* k_cache, const void* v_cache, const int* kv_len,
                                      void* out, float* o_part, float* ml_part, int R, int heads, int kv_heads, int D,
                                      int chunk, int max_splits, int target_splits, float scale, const void* qg,
                                      int ldq, cudaStream_t s, int pdl) {
  if (D != 256 || R < 1 || R > 16 || heads % kv_heads || chunk % kKeys || !qg) return 1;
  AttnRows p{(const __nv_bfloat16*)q, (const __nv_bfloat16*)k_cache, (const __nv_bfloat16*)v_cache, kv_len, o_part,
             ml_part, R, heads, kv_heads, chunk, max_splits, scale * 1.4426950408889634f, 0, 0, target_splits};
  return attn_rows_launch<256, 0>(p, out, s, pdl, (const __nv_bfloat16*)qg, ldq);
}

// Ring + sliding window, block keys bidirectional (DFlash drafters): keys at positions
// [max(0, *pos - window), *pos + R), stored in slot (position & (ring - 1)); row r sees positions >= *pos + r - window.
extern "C" int frt_hy_attn_ring(const void* q, const void* k_ring, const void* v_ring, const int* pos, void* out,
                                float* o_part, float* ml_part, int R, int heads, int kv_heads, int D, int window,
                                int ring, int chunk, int max_splits, int target_splits, float scale, cudaStream_t s,
                                int pdl) {
  if (R < 1 || R > 16 || heads % kv_heads || chunk % kKeys || (ring & (ring - 1))) return 1;
  if ((long)max_splits * chunk < window + R) return 3;
  AttnRows p{(const __nv_bfloat16*)q, (const __nv_bfloat16*)k_ring, (const __nv_bfloat16*)v_ring, pos, o_part,
             ml_part, R, heads, kv_heads, chunk, max_splits, scale * 1.4426950408889634f, window, ring - 1,
             target_splits};
  if (D == 128) return attn_rows_launch<128, 1>(p, out, s, pdl);
  if (D == 256) return attn_rows_launch<256, 1>(p, out, s, pdl);
  return 1;
}

// As frt_hy_attn_ring, block keys causal: row r sees positions in [*pos + r - window, *pos + r] (DFlash 2 sliding
// layers of Ora's drafter).
extern "C" int frt_hy_attn_ring_causal(const void* q, const void* k_ring, const void* v_ring, const int* pos,
                                       void* out, float* o_part, float* ml_part, int R, int heads, int kv_heads, int D,
                                       int window, int ring, int chunk, int max_splits, int target_splits, float scale,
                                       cudaStream_t s, int pdl) {
  if (R < 1 || R > 16 || heads % kv_heads || chunk % kKeys || (ring & (ring - 1))) return 1;
  if ((long)max_splits * chunk < window + R) return 3;
  AttnRows p{(const __nv_bfloat16*)q, (const __nv_bfloat16*)k_ring, (const __nv_bfloat16*)v_ring, pos, o_part,
             ml_part, R, heads, kv_heads, chunk, max_splits, scale * 1.4426950408889634f, window, ring - 1,
             target_splits};
  if (D == 128) return attn_rows_launch<128, 2>(p, out, s, pdl);
  return 1;
}
