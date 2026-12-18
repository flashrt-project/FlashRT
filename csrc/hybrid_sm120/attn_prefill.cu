// SPDX-License-Identifier: Apache-2.0
//
// Causal attention of R new rows over a KV cache (prefill), head_dim 256, 4 query heads per KV head.
//
// The R rows' keys / values are the last R of the cache's T keys (P = T - R before them); row r sees keys
// 0 .. P + r. A block takes 16 query rows of the 4 query heads of one KV head, so each K / V tile it stages serves
// 64 query-head rows; its 8 warps are 4 heads x 2 halves of the head dimension: a warp holds Q[16][its 128 dims] in
// registers, forms the partial scores over its half, the two halves meet in shared memory (S = lo + hi, the same
// value in both warps), and each warp accumulates P.V for its 128 output dims (BF16 P, FP32 accumulation, online
// softmax in FP32, base 2). K / V tiles of 32 keys, cp.async double-buffered; V's B fragments by ldmatrix.trans.
//
// The blocks fill whole SMs (64K registers, 99 KB shared memory), so the kernel neither releases its successor early
// (pdl_wait_only: an early-placed successor block would keep the next wave off its SM) nor should it be launched as
// an early-released dependent (it would hold SMs its predecessor still needs): launch it with pdl = 0.
//
// The key range of a (16-row, KV-head) tile is cut into `splits` chunks so the grid fills the SMs in several waves
// despite the causal spread; with more than one chunk the unnormalised partials (O, running max, sum) go to a
// scratch and attn_prefill_combine merges them in chunk order (deterministic).
#include <algorithm>
#include <cstdlib>

#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/hybrid_sm120.h"
#include "hybrid_sm120/launch.cuh"

namespace frt_hybrid {
namespace {

constexpr int kD = 256, kKT = 32, kQR = 16, kGrp = 4;
constexpr int kLdK = kD + 8;   // bf16 per K / V row in shared memory (528 B: conflict-free fragment rows)
constexpr int kLdX = kKT + 4;  // fp32 per score-exchange row
constexpr size_t kKVBytes = (size_t)2 * 2 * kKT * kLdK * 2;   // 2 stages x (K, V)
constexpr size_t kSmemPf = kKVBytes + (size_t)8 * kQR * kLdX * 4;
static_assert(kSmemPf <= 101376, "sm_120: <= 99 KB per block");

struct AttnPrefill {
  const __nv_bfloat16* q;  // [R][ldq], head h at h * 256
  int ldq;
  const __nv_bfloat16* k;  // [T][kv_heads][256]
  const __nv_bfloat16* v;
  __nv_bfloat16* out;      // [R][ldo], head h at h * 256
  int ldo;
  float* o_part;           // [splits][R * heads][256]
  float* ml_part;          // [splits][R * heads][2] (max in log2 units, sum)
  int* counters;           // [q tiles][kv_heads] zero (variant 3: chunks done; reset by the merging block)
  int R, P, heads, kv_heads, chunk, splits;
  float scale_log2;
};

__device__ __forceinline__ uint32_t ldg32(const __nv_bfloat16* p) { return *reinterpret_cast<const uint32_t*>(p); }

// B fragment (16 x 8) from [n][k] rows (k contiguous) at (n0, k0)
__device__ __forceinline__ void frag_b_nk(uint32_t& b0, uint32_t& b1, const __nv_bfloat16* base, int ld, int n0, int k0,
                                          int g, int tq) {
  b0 = *reinterpret_cast<const uint32_t*>(base + (n0 + g) * ld + k0 + 2 * tq);
  b1 = *reinterpret_cast<const uint32_t*>(base + (n0 + g) * ld + k0 + 2 * tq + 8);
}
// B fragment (16 x 8) from [k][n] rows (n contiguous) at (k0, n0): ldmatrix.x2.trans
__device__ __forceinline__ void frag_b_kn(uint32_t& b0, uint32_t& b1, const __nv_bfloat16* base, int ld, int k0, int n0,
                                          int lane) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(base + (size_t)(k0 + (lane & 15)) * ld + n0);
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(a));
}

__global__ void __launch_bounds__(256, 1) attn_prefill_kernel(const __grid_constant__ AttnPrefill p) {
  extern __shared__ __align__(16) uint8_t smem[];
  __nv_bfloat16* sKV = reinterpret_cast<__nv_bfloat16*>(smem);
  float* sx = reinterpret_cast<float*>(smem + kKVBytes);   // [warp][16][kLdX] partial scores
  const int split = blockIdx.x, kvh = blockIdx.y, qt = blockIdx.z;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
  const int hg = warp >> 1, dh = warp & 1;
  const int head = kvh * kGrp + hg;
  const int r0 = qt * kQR, nrows = min(kQR, p.R - r0);
  const int kend = p.P + r0 + nrows;   // keys visible to the tile's last row
  const int kb = split * p.chunk, ke = min(kb + p.chunk, kend);
  const int ntiles = ke > kb ? (ke - kb + kKT - 1) / kKT : 0;
  pdl_wait_only();
  auto load_tile = [&](int t, int st) {
    const int k0 = kb + t * kKT;
    __nv_bfloat16* dK = sKV + (size_t)st * 2 * kKT * kLdK;
    __nv_bfloat16* dV = dK + kKT * kLdK;
#pragma unroll
    for (int i = 0; i < (2 * kKT * kD / 8) / 256; ++i) {
      const int e = tid + i * 256;
      const int which = e / (kKT * kD / 8), ee = e % (kKT * kD / 8);
      const int kr = ee / (kD / 8), c8 = (ee % (kD / 8)) * 8;
      const int key = k0 + kr;
      __nv_bfloat16* dst = (which ? dV : dK) + kr * kLdK + c8;
      if (key < ke) cp_async16(dst, (which ? p.v : p.k) + ((size_t)key * p.kv_heads + kvh) * kD + c8);
      else *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);   // past the range: zero (P is 0 there)
    }
    cp_async_commit();
  };
  if (ntiles > 0) load_tile(0, 0);
  // Q fragments: rows g, g + 8 of the tile, this warp's 128 dims
  uint32_t qa[8][4];
  {
    const bool v0 = g < nrows, v1 = g + 8 < nrows;
    const __nv_bfloat16* q0 = p.q + (size_t)(r0 + (v0 ? g : 0)) * p.ldq + head * kD + dh * 128 + 2 * tq;
    const __nv_bfloat16* q1 = p.q + (size_t)(r0 + (v1 ? g + 8 : 0)) * p.ldq + head * kD + dh * 128 + 2 * tq;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      qa[ks][0] = v0 ? ldg32(q0 + ks * 16) : 0u;
      qa[ks][1] = v1 ? ldg32(q1 + ks * 16) : 0u;
      qa[ks][2] = v0 ? ldg32(q0 + ks * 16 + 8) : 0u;
      qa[ks][3] = v1 ? ldg32(q1 + ks * 16 + 8) : 0u;
    }
  }
  float o[16][4];
#pragma unroll
  for (int n = 0; n < 16; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
  const int row0 = r0 + g, row1 = r0 + g + 8;   // global query rows of this thread's two accumulator rows
  float* mine = sx + (size_t)warp * kQR * kLdX;
  const float* other = sx + (size_t)(warp ^ 1) * kQR * kLdX;
  for (int t = 0; t < ntiles; ++t) {
    const int st = t & 1;
    if (t + 1 < ntiles) load_tile(t + 1, st ^ 1);
    else cp_async_commit();
    cp_async_wait<1>();
    __syncthreads();
    const __nv_bfloat16* sK = sKV + (size_t)st * 2 * kKT * kLdK;
    const __nv_bfloat16* sV = sK + kKT * kLdK;
    // partial scores over this warp's half of the head dimension
    float s[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks)
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        uint32_t b0, b1;
        frag_b_nk(b0, b1, sK, kLdK, nt * 8, dh * 128 + ks * 16, g, tq);
        mma_bf16_16816(s[nt], qa[ks], b0, b1);
      }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
      for (int e = 0; e < 4; ++e) mine[(g + (e >= 2 ? 8 : 0)) * kLdX + nt * 8 + 2 * tq + (e & 1)] = s[nt][e];
    asm volatile("bar.sync %0, %1;" ::"r"(1 + hg), "r"(64) : "memory");
    const int k0 = kb + t * kKT;
    const bool edge = k0 + kKT > ke || k0 + kKT > p.P + r0 + 1;   // tile reaches masked keys for some row
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float oth = other[(g + (e >= 2 ? 8 : 0)) * kLdX + nt * 8 + 2 * tq + (e & 1)];
        float x = (dh == 0 ? s[nt][e] + oth : oth + s[nt][e]) * p.scale_log2;
        if (edge) {
          const int key = k0 + nt * 8 + 2 * tq + (e & 1), row = e >= 2 ? row1 : row0;
          if (key >= ke || key > p.P + row) x = -INFINITY;
        }
        s[nt][e] = x;
        if (e < 2) mx0 = fmaxf(mx0, x);
        else mx1 = fmaxf(mx1, x);
      }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
    const float n0 = fmaxf(m0, mx0), n1 = fmaxf(m1, mx1);
    const float a0 = n0 == -INFINITY ? 1.f : exp2f(m0 - n0), a1 = n1 == -INFINITY ? 1.f : exp2f(m1 - n1);
    const float b0s = n0 == -INFINITY ? 0.f : n0, b1s = n1 == -INFINITY ? 0.f : n1;
    m0 = n0;
    m1 = n1;
    float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      s[nt][0] = exp2f(s[nt][0] - b0s);
      s[nt][1] = exp2f(s[nt][1] - b0s);
      s[nt][2] = exp2f(s[nt][2] - b1s);
      s[nt][3] = exp2f(s[nt][3] - b1s);
      sum0 += s[nt][0] + s[nt][1];
      sum1 += s[nt][2] + s[nt][3];
    }
    l0 = l0 * a0 + sum0;
    l1 = l1 * a1 + sum1;
#pragma unroll
    for (int n = 0; n < 16; ++n) {
      o[n][0] *= a0; o[n][1] *= a0;
      o[n][2] *= a1; o[n][3] *= a1;
    }
    uint32_t pa[2][4];
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      pa[kk][0] = pack_bf16x2(s[2 * kk][0], s[2 * kk][1]);
      pa[kk][1] = pack_bf16x2(s[2 * kk][2], s[2 * kk][3]);
      pa[kk][2] = pack_bf16x2(s[2 * kk + 1][0], s[2 * kk + 1][1]);
      pa[kk][3] = pack_bf16x2(s[2 * kk + 1][2], s[2 * kk + 1][3]);
    }
#pragma unroll
    for (int kk = 0; kk < 2; ++kk)
#pragma unroll
      for (int n = 0; n < 16; ++n) {
        uint32_t b0, b1;
        frag_b_kn(b0, b1, sV, kLdK, kk * 16, dh * 128 + n * 8, lane);
        mma_bf16_16816(o[n], pa[kk], b0, b1);
      }
    __syncthreads();   // this stage is refilled by the next iteration's prefetch
  }
  cp_async_wait<0>();
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  const bool w0 = g < nrows, w1 = g + 8 < nrows;
  if (p.splits == 1) {
    const float i0 = 1.f / l0, i1 = 1.f / l1;
#pragma unroll
    for (int n = 0; n < 16; ++n) {
      const int d = head * kD + dh * 128 + n * 8 + 2 * tq;
      if (w0) *reinterpret_cast<uint32_t*>(p.out + (size_t)row0 * p.ldo + d) = pack_bf16x2(o[n][0] * i0, o[n][1] * i0);
      if (w1) *reinterpret_cast<uint32_t*>(p.out + (size_t)row1 * p.ldo + d) = pack_bf16x2(o[n][2] * i1, o[n][3] * i1);
    }
    return;
  }
  const size_t it0 = ((size_t)split * p.R + row0) * p.heads + head, it1 = ((size_t)split * p.R + row1) * p.heads + head;
#pragma unroll
  for (int n = 0; n < 16; ++n) {
    const int d = dh * 128 + n * 8 + 2 * tq;
    if (w0) *reinterpret_cast<float2*>(p.o_part + it0 * kD + d) = make_float2(o[n][0], o[n][1]);
    if (w1) *reinterpret_cast<float2*>(p.o_part + it1 * kD + d) = make_float2(o[n][2], o[n][3]);
  }
  if (dh == 0 && tq == 0) {
    if (w0) *reinterpret_cast<float2*>(p.ml_part + it0 * 2) = make_float2(m0, l0);
    if (w1) *reinterpret_cast<float2*>(p.ml_part + it1 * 2) = make_float2(m1, l1);
  }
}

// ---------------------------------------------------------------------------------------------- variant 2
// FA2-style core with the GQA packing: 4 warps, warp = one query head of the KV head (16 rows, all 256 dims); Q tile
// (64 query-head rows), K and V tiles of 64 keys in shared memory (3 x 64 x 528 B = the 99 KB limit), single-buffered
// and interleaved: V(t) lands while QK(t) runs, K(t + 1) while PV(t) runs; two block barriers per 64 keys.
constexpr int kKT2 = 64;
constexpr size_t kSmem2 = (size_t)3 * 64 * kLdK * 2;
static_assert(kSmem2 <= 101376, "sm_120: <= 99 KB per block");

__device__ __forceinline__ void ldsm_x4(uint32_t r[4], const __nv_bfloat16* p) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t r[4], const __nv_bfloat16* p) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

__global__ void __launch_bounds__(128, 1) attn_prefill2_kernel(const __grid_constant__ AttnPrefill p) {
  extern __shared__ __align__(16) uint8_t smem[];
  __nv_bfloat16* sQ = reinterpret_cast<__nv_bfloat16*>(smem);   // [64][kLdK]: row w * 16 + i = (q row i, head w)
  __nv_bfloat16* sK = sQ + 64 * kLdK;                            // [64 keys][kLdK]
  __nv_bfloat16* sV = sK + 64 * kLdK;
  const int split = blockIdx.x, kvh = blockIdx.y, qt = blockIdx.z;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
  const int head = kvh * kGrp + warp;
  const int r0 = qt * kQR, nrows = min(kQR, p.R - r0);
  const int kend = p.P + r0 + nrows;
  const int kb = split * p.chunk, ke = min(kb + p.chunk, kend);
  const int ntiles = ke > kb ? (ke - kb + kKT2 - 1) / kKT2 : 0;
  pdl_wait_only();
  auto load_kv = [&](__nv_bfloat16* dst, const __nv_bfloat16* src, int t) {
    const int k0 = kb + t * kKT2;
#pragma unroll
    for (int i = 0; i < (kKT2 * kD / 8) / 128; ++i) {
      const int e = tid + i * 128, kr = e / (kD / 8), c8 = (e % (kD / 8)) * 8, key = k0 + kr;
      if (key < ke) cp_async16(dst + kr * kLdK + c8, src + ((size_t)key * p.kv_heads + kvh) * kD + c8);
      else *reinterpret_cast<uint4*>(dst + kr * kLdK + c8) = make_uint4(0u, 0u, 0u, 0u);
    }
  };
#pragma unroll
  for (int i = 0; i < (64 * kD / 8) / 128; ++i) {   // Q tile (rows past R: zero)
    const int e = tid + i * 128, qr = e / (kD / 8), c8 = (e % (kD / 8)) * 8;
    const int hw = qr >> 4, ri = qr & 15;
    if (ri < nrows) cp_async16(sQ + qr * kLdK + c8, p.q + (size_t)(r0 + ri) * p.ldq + (kvh * kGrp + hw) * kD + c8);
    else *reinterpret_cast<uint4*>(sQ + qr * kLdK + c8) = make_uint4(0u, 0u, 0u, 0u);
  }
  if (ntiles > 0) load_kv(sK, p.k, 0);
  cp_async_commit();
  float o[32][4];
#pragma unroll
  for (int n = 0; n < 32; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
  const int row0 = r0 + g, row1 = r0 + g + 8;
  const __nv_bfloat16* qbase = sQ + (warp * 16 + (lane & 15)) * kLdK + (lane >> 4) * 8;
  for (int t = 0; t < ntiles; ++t) {
    cp_async_wait<0>();          // K(t) (and Q)
    __syncthreads();             // also: every warp is past PV(t - 1), V is free
    load_kv(sV, p.v, t);
    cp_async_commit();
    float s[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
    for (int ks = 0; ks < 16; ++ks) {
      uint32_t a[4];
      ldsm_x4(a, qbase + ks * 16);
#pragma unroll
      for (int np = 0; np < 4; ++np) {   // key-tile pairs: x4 = (keys np*16 + 0..7 | +8..15) x (dims k0 | k0 + 8)
        uint32_t b[4];
        ldsm_x4(b, sK + (np * 16 + (lane & 7) + ((lane >> 4) << 3)) * kLdK + ks * 16 + ((lane >> 3) & 1) * 8);
        mma_bf16_16816(s[2 * np], a, b[0], b[1]);
        mma_bf16_16816(s[2 * np + 1], a, b[2], b[3]);
      }
    }
    const int k0 = kb + t * kKT2;
    const bool edge = k0 + kKT2 > ke || k0 + kKT2 > p.P + r0 + 1;
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        float x = s[nt][e] * p.scale_log2;
        if (edge) {
          const int key = k0 + nt * 8 + 2 * tq + (e & 1), row = e >= 2 ? row1 : row0;
          if (key >= ke || key > p.P + row) x = -INFINITY;
        }
        s[nt][e] = x;
        if (e < 2) mx0 = fmaxf(mx0, x);
        else mx1 = fmaxf(mx1, x);
      }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
    const float n0 = fmaxf(m0, mx0), n1 = fmaxf(m1, mx1);
    const float a0 = n0 == -INFINITY ? 1.f : exp2f(m0 - n0), a1 = n1 == -INFINITY ? 1.f : exp2f(m1 - n1);
    const float b0s = n0 == -INFINITY ? 0.f : n0, b1s = n1 == -INFINITY ? 0.f : n1;
    m0 = n0;
    m1 = n1;
    float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      s[nt][0] = exp2f(s[nt][0] - b0s);
      s[nt][1] = exp2f(s[nt][1] - b0s);
      s[nt][2] = exp2f(s[nt][2] - b1s);
      s[nt][3] = exp2f(s[nt][3] - b1s);
      sum0 += s[nt][0] + s[nt][1];
      sum1 += s[nt][2] + s[nt][3];
    }
    l0 = l0 * a0 + sum0;
    l1 = l1 * a1 + sum1;
#pragma unroll
    for (int n = 0; n < 32; ++n) {
      o[n][0] *= a0; o[n][1] *= a0;
      o[n][2] *= a1; o[n][3] *= a1;
    }
    uint32_t pa[4][4];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      pa[kk][0] = pack_bf16x2(s[2 * kk][0], s[2 * kk][1]);
      pa[kk][1] = pack_bf16x2(s[2 * kk][2], s[2 * kk][3]);
      pa[kk][2] = pack_bf16x2(s[2 * kk + 1][0], s[2 * kk + 1][1]);
      pa[kk][3] = pack_bf16x2(s[2 * kk + 1][2], s[2 * kk + 1][3]);
    }
    cp_async_wait<0>();          // V(t)
    __syncthreads();             // also: every warp is past QK(t), K is free
    if (t + 1 < ntiles) load_kv(sK, p.k, t + 1);
    cp_async_commit();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk)
#pragma unroll
      for (int np = 0; np < 16; ++np) {   // dim-tile pairs: x4.trans = (keys kk*16 + 0..7 | 8..15) x (dims np*16 | +8)
        uint32_t b[4];
        ldsm_x4_t(b, sV + (kk * 16 + (lane & 15)) * kLdK + np * 16 + (lane >> 4) * 8);
        mma_bf16_16816(o[2 * np], pa[kk], b[0], b[1]);
        mma_bf16_16816(o[2 * np + 1], pa[kk], b[2], b[3]);
      }
  }
  cp_async_wait<0>();
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  const bool w0 = g < nrows, w1 = g + 8 < nrows;
  if (p.splits == 1) {
    const float i0 = 1.f / l0, i1 = 1.f / l1;
#pragma unroll
    for (int n = 0; n < 32; ++n) {
      const int d = head * kD + n * 8 + 2 * tq;
      if (w0) *reinterpret_cast<uint32_t*>(p.out + (size_t)row0 * p.ldo + d) = pack_bf16x2(o[n][0] * i0, o[n][1] * i0);
      if (w1) *reinterpret_cast<uint32_t*>(p.out + (size_t)row1 * p.ldo + d) = pack_bf16x2(o[n][2] * i1, o[n][3] * i1);
    }
    return;
  }
  const size_t it0 = ((size_t)split * p.R + row0) * p.heads + head, it1 = ((size_t)split * p.R + row1) * p.heads + head;
#pragma unroll
  for (int n = 0; n < 32; ++n) {
    const int d = n * 8 + 2 * tq;
    if (w0) *reinterpret_cast<float2*>(p.o_part + it0 * kD + d) = make_float2(o[n][0], o[n][1]);
    if (w1) *reinterpret_cast<float2*>(p.o_part + it1 * kD + d) = make_float2(o[n][2], o[n][3]);
  }
  if (tq == 0) {
    if (w0) *reinterpret_cast<float2*>(p.ml_part + it0 * 2) = make_float2(m0, l0);
    if (w1) *reinterpret_cast<float2*>(p.ml_part + it1 * 2) = make_float2(m1, l1);
  }
}

__global__ void __launch_bounds__(256, 1) attn_prefill3_kernel(const __grid_constant__ AttnPrefill p) {
  extern __shared__ __align__(16) uint8_t smem[];
  __nv_bfloat16* sQ = reinterpret_cast<__nv_bfloat16*>(smem);   // [64][kLdK]: row w * 16 + i = (q row i, head w)
  __nv_bfloat16* sK = sQ + 64 * kLdK;                            // [64 keys][kLdK]
  __nv_bfloat16* sV = sK + 64 * kLdK;
  const int split = blockIdx.x, kvh = blockIdx.y, qt = gridDim.z - 1 - blockIdx.z;   // the longest key ranges first
  const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, tq = lane & 3;
  const int warp = (tid >> 5) & 3, kh = tid >> 7;   // query head in the group; half of each 64-key tile
  const int head = kvh * kGrp + warp;
  const int r0 = qt * kQR, nrows = min(kQR, p.R - r0);
  const int kend = p.P + r0 + nrows;
  const int kb = split * p.chunk, ke = min(kb + p.chunk, kend);
  const int ntiles = ke > kb ? (ke - kb + kKT2 - 1) / kKT2 : 0;
  pdl_wait_only();
  auto load_kv = [&](__nv_bfloat16* dst, const __nv_bfloat16* src, int t) {
    const int k0 = kb + t * kKT2;
#pragma unroll
    for (int i = 0; i < (kKT2 * kD / 8) / 256; ++i) {
      const int e = tid + i * 256, kr = e / (kD / 8), c8 = (e % (kD / 8)) * 8, key = k0 + kr;
      if (key < ke) cp_async16(dst + kr * kLdK + c8, src + ((size_t)key * p.kv_heads + kvh) * kD + c8);
      else *reinterpret_cast<uint4*>(dst + kr * kLdK + c8) = make_uint4(0u, 0u, 0u, 0u);
    }
  };
#pragma unroll
  for (int i = 0; i < (64 * kD / 8) / 256; ++i) {   // Q tile (rows past R: zero)
    const int e = tid + i * 256, qr = e / (kD / 8), c8 = (e % (kD / 8)) * 8;
    const int hw = qr >> 4, ri = qr & 15;
    if (ri < nrows) cp_async16(sQ + qr * kLdK + c8, p.q + (size_t)(r0 + ri) * p.ldq + (kvh * kGrp + hw) * kD + c8);
    else *reinterpret_cast<uint4*>(sQ + qr * kLdK + c8) = make_uint4(0u, 0u, 0u, 0u);
  }
  if (ntiles > 0) load_kv(sK, p.k, 0);
  cp_async_commit();
  float o[32][4];
#pragma unroll
  for (int n = 0; n < 32; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
  const int row0 = r0 + g, row1 = r0 + g + 8;
  const __nv_bfloat16* qbase = sQ + (warp * 16 + (lane & 15)) * kLdK + (lane >> 4) * 8;
  for (int t = 0; t < ntiles; ++t) {
    cp_async_wait<0>();          // K(t) (and Q)
    __syncthreads();             // also: every warp is past PV(t - 1), V is free
    load_kv(sV, p.v, t);
    cp_async_commit();
    float s[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
    for (int ks = 0; ks < 16; ++ks) {
      uint32_t a[4];
      ldsm_x4(a, qbase + ks * 16);
#pragma unroll
      for (int np = 0; np < 2; ++np) {   // key-tile pairs of this warp's 32 keys
        uint32_t b[4];
        ldsm_x4(b, sK + (kh * 32 + np * 16 + (lane & 7) + ((lane >> 4) << 3)) * kLdK + ks * 16 + ((lane >> 3) & 1) * 8);
        mma_bf16_16816(s[2 * np], a, b[0], b[1]);
        mma_bf16_16816(s[2 * np + 1], a, b[2], b[3]);
      }
    }
    const int k0 = kb + t * kKT2 + kh * 32;
    const bool edge = k0 + 32 > ke || k0 + 32 > p.P + r0 + 1;
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        float x = s[nt][e] * p.scale_log2;
        if (edge) {
          const int key = k0 + nt * 8 + 2 * tq + (e & 1), row = e >= 2 ? row1 : row0;
          if (key >= ke || key > p.P + row) x = -INFINITY;
        }
        s[nt][e] = x;
        if (e < 2) mx0 = fmaxf(mx0, x);
        else mx1 = fmaxf(mx1, x);
      }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
    const float n0 = fmaxf(m0, mx0), n1 = fmaxf(m1, mx1);
    const float a0 = n0 == -INFINITY ? 1.f : exp2f(m0 - n0), a1 = n1 == -INFINITY ? 1.f : exp2f(m1 - n1);
    const float b0s = n0 == -INFINITY ? 0.f : n0, b1s = n1 == -INFINITY ? 0.f : n1;
    m0 = n0;
    m1 = n1;
    float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      s[nt][0] = exp2f(s[nt][0] - b0s);
      s[nt][1] = exp2f(s[nt][1] - b0s);
      s[nt][2] = exp2f(s[nt][2] - b1s);
      s[nt][3] = exp2f(s[nt][3] - b1s);
      sum0 += s[nt][0] + s[nt][1];
      sum1 += s[nt][2] + s[nt][3];
    }
    l0 = l0 * a0 + sum0;
    l1 = l1 * a1 + sum1;
#pragma unroll
    for (int n = 0; n < 32; ++n) {
      o[n][0] *= a0; o[n][1] *= a0;
      o[n][2] *= a1; o[n][3] *= a1;
    }
    uint32_t pa[2][4];
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      pa[kk][0] = pack_bf16x2(s[2 * kk][0], s[2 * kk][1]);
      pa[kk][1] = pack_bf16x2(s[2 * kk][2], s[2 * kk][3]);
      pa[kk][2] = pack_bf16x2(s[2 * kk + 1][0], s[2 * kk + 1][1]);
      pa[kk][3] = pack_bf16x2(s[2 * kk + 1][2], s[2 * kk + 1][3]);
    }
    cp_async_wait<0>();          // V(t)
    __syncthreads();             // also: every warp is past QK(t), K is free
    if (t + 1 < ntiles) load_kv(sK, p.k, t + 1);
    cp_async_commit();
#pragma unroll
    for (int kk = 0; kk < 2; ++kk)
#pragma unroll
      for (int np = 0; np < 16; ++np) {   // dim-tile pairs over this warp's 32 keys
        uint32_t b[4];
        ldsm_x4_t(b, sV + (kh * 32 + kk * 16 + (lane & 15)) * kLdK + np * 16 + (lane >> 4) * 8);
        mma_bf16_16816(o[2 * np], pa[kk], b[0], b[1]);
        mma_bf16_16816(o[2 * np + 1], pa[kk], b[2], b[3]);
      }
  }
  cp_async_wait<0>();
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  // the two key halves of each (rows, head): the second half's (O, m, l) through shared memory (K / V no longer read)
  __syncthreads();
  float* xo = reinterpret_cast<float*>(smem) + (size_t)warp * (32 * 32 * 4 + 64);   // [n][e][lane] + m / l
  if (kh == 1) {
#pragma unroll
    for (int n = 0; n < 32; ++n)
#pragma unroll
      for (int e = 0; e < 4; ++e) xo[(n * 4 + e) * 32 + lane] = o[n][e];
    if (tq == 0) {
      xo[32 * 32 * 4 + g * 4 + 0] = m0; xo[32 * 32 * 4 + g * 4 + 1] = m1;
      xo[32 * 32 * 4 + g * 4 + 2] = l0; xo[32 * 32 * 4 + g * 4 + 3] = l1;
    }
  }
  __syncthreads();
  const bool lead = kh == 0;   // the first key half's warps carry the merged (rows, head) state
  if (lead) {
    const float bm0 = xo[32 * 32 * 4 + g * 4 + 0], bm1 = xo[32 * 32 * 4 + g * 4 + 1];
    const float bl0 = xo[32 * 32 * 4 + g * 4 + 2], bl1 = xo[32 * 32 * 4 + g * 4 + 3];
    const float M0 = fmaxf(m0, bm0), M1 = fmaxf(m1, bm1);
    const float wa0 = m0 == -INFINITY ? 0.f : exp2f(m0 - M0), wb0 = bm0 == -INFINITY ? 0.f : exp2f(bm0 - M0);
    const float wa1 = m1 == -INFINITY ? 0.f : exp2f(m1 - M1), wb1 = bm1 == -INFINITY ? 0.f : exp2f(bm1 - M1);
#pragma unroll
    for (int n = 0; n < 32; ++n) {
      o[n][0] = wa0 * o[n][0] + wb0 * xo[(n * 4 + 0) * 32 + lane];
      o[n][1] = wa0 * o[n][1] + wb0 * xo[(n * 4 + 1) * 32 + lane];
      o[n][2] = wa1 * o[n][2] + wb1 * xo[(n * 4 + 2) * 32 + lane];
      o[n][3] = wa1 * o[n][3] + wb1 * xo[(n * 4 + 3) * 32 + lane];
    }
    l0 = wa0 * l0 + wb0 * bl0;
    l1 = wa1 * l1 + wb1 * bl1;
    m0 = M0;
    m1 = M1;
  }
  const bool w0 = g < nrows, w1 = g + 8 < nrows;
  if (p.splits == 1) {
    if (lead) {
      const float i0 = 1.f / l0, i1 = 1.f / l1;
#pragma unroll
      for (int n = 0; n < 32; ++n) {
        const int d = head * kD + n * 8 + 2 * tq;
        if (w0) *reinterpret_cast<uint32_t*>(p.out + (size_t)row0 * p.ldo + d) = pack_bf16x2(o[n][0] * i0, o[n][1] * i0);
        if (w1) *reinterpret_cast<uint32_t*>(p.out + (size_t)row1 * p.ldo + d) = pack_bf16x2(o[n][2] * i1, o[n][3] * i1);
      }
    }
    return;
  }
  // this chunk's partials; the block that completes the tile's chunks merges them all in chunk order (the same
  // arithmetic whichever block is last) and resets the tile's counter
  const size_t stride = (size_t)p.R * p.heads;
  if (lead) {
    const size_t it0 = split * stride + (size_t)row0 * p.heads + head, it1 = split * stride + (size_t)row1 * p.heads + head;
#pragma unroll
    for (int n = 0; n < 32; ++n) {
      const int d = n * 8 + 2 * tq;
      if (w0) *reinterpret_cast<float2*>(p.o_part + it0 * kD + d) = make_float2(o[n][0], o[n][1]);
      if (w1) *reinterpret_cast<float2*>(p.o_part + it1 * kD + d) = make_float2(o[n][2], o[n][3]);
    }
    if (tq == 0) {
      if (w0) *reinterpret_cast<float2*>(p.ml_part + it0 * 2) = make_float2(m0, l0);
      if (w1) *reinterpret_cast<float2*>(p.ml_part + it1 * 2) = make_float2(m1, l1);
    }
  }
  __threadfence();
  __syncthreads();
  int* flag = reinterpret_cast<int*>(smem + kSmem2 - 16);
  const int ctr = qt * p.kv_heads + kvh;
  if (tid == 0) *flag = atomicAdd(p.counters + ctr, 1) == p.splits - 1;
  __syncthreads();
  if (!*flag) return;
  __threadfence();
  {   // both key-half warps of a head merge, each half of the 32 dim tiles
    const int nb = kh * 16;
    const size_t b0 = (size_t)row0 * p.heads + head, b1 = (size_t)row1 * p.heads + head;
    float M0 = -INFINITY, M1 = -INFINITY;
    for (int sp = 0; sp < p.splits; ++sp) {
      if (w0) M0 = fmaxf(M0, __ldcg(p.ml_part + (sp * stride + b0) * 2));
      if (w1) M1 = fmaxf(M1, __ldcg(p.ml_part + (sp * stride + b1) * 2));
    }
    float L0 = 0.f, L1 = 0.f;
#pragma unroll
    for (int n = 0; n < 16; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
    for (int sp = 0; sp < p.splits; ++sp) {
      const float ma = w0 ? __ldcg(p.ml_part + (sp * stride + b0) * 2) : -INFINITY;
      const float mb = w1 ? __ldcg(p.ml_part + (sp * stride + b1) * 2) : -INFINITY;
      const float wa = ma == -INFINITY ? 0.f : exp2f(ma - M0), wb = mb == -INFINITY ? 0.f : exp2f(mb - M1);
      if (ma != -INFINITY) L0 += wa * __ldcg(p.ml_part + (sp * stride + b0) * 2 + 1);
      if (mb != -INFINITY) L1 += wb * __ldcg(p.ml_part + (sp * stride + b1) * 2 + 1);
      const float* oa = p.o_part + (sp * stride + b0) * kD + nb * 8 + 2 * tq;
      const float* ob = p.o_part + (sp * stride + b1) * kD + nb * 8 + 2 * tq;
#pragma unroll
      for (int n = 0; n < 16; ++n) {
        if (ma != -INFINITY) {
          const float2 x = __ldcg(reinterpret_cast<const float2*>(oa + n * 8));
          o[n][0] += wa * x.x;
          o[n][1] += wa * x.y;
        }
        if (mb != -INFINITY) {
          const float2 x = __ldcg(reinterpret_cast<const float2*>(ob + n * 8));
          o[n][2] += wb * x.x;
          o[n][3] += wb * x.y;
        }
      }
    }
    const float i0 = 1.f / L0, i1 = 1.f / L1;
#pragma unroll
    for (int n = 0; n < 16; ++n) {
      const int d = head * kD + (nb + n) * 8 + 2 * tq;
      if (w0) *reinterpret_cast<uint32_t*>(p.out + (size_t)row0 * p.ldo + d) = pack_bf16x2(o[n][0] * i0, o[n][1] * i0);
      if (w1) *reinterpret_cast<uint32_t*>(p.out + (size_t)row1 * p.ldo + d) = pack_bf16x2(o[n][2] * i1, o[n][3] * i1);
    }
  }
  if (tid == 0) p.counters[ctr] = 0;
}

// ---------------------------------------------------------------------------------------------- variant 4
// Stream-K over the variant-3 core: gridDim.x blocks (one per SM) take equal runs of the work units (one unit = one
// 64-key tile of one (16-row, KV-head) tile; tiles longest first, a tile's units consecutive). A tile wholly inside a
// run is finished in place; a tile cut by run boundaries leaves a partial per run (slot 0: the run's first tile,
// slot 1: its last) and the run that completes it merges the parts in run order (deterministic) and resets its
// counter.
__global__ void __launch_bounds__(256, 1) attn_prefill4_kernel(const __grid_constant__ AttnPrefill p) {
  extern __shared__ __align__(16) uint8_t smem[];
  __nv_bfloat16* sQ = reinterpret_cast<__nv_bfloat16*>(smem);
  __nv_bfloat16* sK = sQ + 64 * kLdK;
  __nv_bfloat16* sV = sK + 64 * kLdK;
  const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, tq = lane & 3;
  const int warp = (tid >> 5) & 3, kh = tid >> 7;
  const int c = blockIdx.x, share = p.chunk;          // chunk: units per run
  const int nqt = (p.R + kQR - 1) / kQR, NT = nqt * p.kv_heads;
  auto tile_nt = [&](int i) {
    const int q_ = nqt - 1 - i / p.kv_heads, nr = min(kQR, p.R - q_ * kQR);
    return (p.P + q_ * kQR + nr + kKT2 - 1) / kKT2;
  };
  pdl_wait_only();
  int u = c * share;
  const int u_end = min(u + share, p.splits);         // splits: total units
  int ti = 0, ts = 0;                                 // tile index and its first unit
  while (ti < NT && ts + tile_nt(ti) <= u) { ts += tile_nt(ti); ++ti; }
  while (u < u_end) {
    const int nti = tile_nt(ti);
    const int t_begin = u - ts, t_end = min(nti, t_begin + (u_end - u));
    const int qt = nqt - 1 - ti / p.kv_heads, kvh = ti % p.kv_heads;
    const int head = kvh * kGrp + warp;
    const int r0 = qt * kQR, nrows = min(kQR, p.R - r0);
    const int kend = p.P + r0 + nrows;
    const int kb = t_begin * kKT2, ke = min(t_end * kKT2, kend);
    const int ntiles = t_end - t_begin;
    __syncthreads();   // the previous tile's shared-memory merge is over
  {
    auto load_kv = [&](__nv_bfloat16* dst, const __nv_bfloat16* src, int t) {
      const int k0 = kb + t * kKT2;
  #pragma unroll
      for (int i = 0; i < (kKT2 * kD / 8) / 256; ++i) {
        const int e = tid + i * 256, kr = e / (kD / 8), c8 = (e % (kD / 8)) * 8, key = k0 + kr;
        if (key < ke) cp_async16(dst + kr * kLdK + c8, src + ((size_t)key * p.kv_heads + kvh) * kD + c8);
        else *reinterpret_cast<uint4*>(dst + kr * kLdK + c8) = make_uint4(0u, 0u, 0u, 0u);
      }
    };
  #pragma unroll
    for (int i = 0; i < (64 * kD / 8) / 256; ++i) {   // Q tile (rows past R: zero)
      const int e = tid + i * 256, qr = e / (kD / 8), c8 = (e % (kD / 8)) * 8;
      const int hw = qr >> 4, ri = qr & 15;
      if (ri < nrows) cp_async16(sQ + qr * kLdK + c8, p.q + (size_t)(r0 + ri) * p.ldq + (kvh * kGrp + hw) * kD + c8);
      else *reinterpret_cast<uint4*>(sQ + qr * kLdK + c8) = make_uint4(0u, 0u, 0u, 0u);
    }
    if (ntiles > 0) load_kv(sK, p.k, 0);
    cp_async_commit();
    float o[32][4];
  #pragma unroll
    for (int n = 0; n < 32; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
    const int row0 = r0 + g, row1 = r0 + g + 8;
    const __nv_bfloat16* qbase = sQ + (warp * 16 + (lane & 15)) * kLdK + (lane >> 4) * 8;
    for (int t = 0; t < ntiles; ++t) {
      cp_async_wait<0>();          // K(t) (and Q)
      __syncthreads();             // also: every warp is past PV(t - 1), V is free
      load_kv(sV, p.v, t);
      cp_async_commit();
      float s[4][4];
  #pragma unroll
      for (int nt = 0; nt < 4; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
  #pragma unroll
      for (int ks = 0; ks < 16; ++ks) {
        uint32_t a[4];
        ldsm_x4(a, qbase + ks * 16);
  #pragma unroll
        for (int np = 0; np < 2; ++np) {   // key-tile pairs of this warp's 32 keys
          uint32_t b[4];
          ldsm_x4(b, sK + (kh * 32 + np * 16 + (lane & 7) + ((lane >> 4) << 3)) * kLdK + ks * 16 + ((lane >> 3) & 1) * 8);
          mma_bf16_16816(s[2 * np], a, b[0], b[1]);
          mma_bf16_16816(s[2 * np + 1], a, b[2], b[3]);
        }
      }
      const int k0 = kb + t * kKT2 + kh * 32;
      const bool edge = k0 + 32 > ke || k0 + 32 > p.P + r0 + 1;
      float mx0 = -INFINITY, mx1 = -INFINITY;
  #pragma unroll
      for (int nt = 0; nt < 4; ++nt)
  #pragma unroll
        for (int e = 0; e < 4; ++e) {
          float x = s[nt][e] * p.scale_log2;
          if (edge) {
            const int key = k0 + nt * 8 + 2 * tq + (e & 1), row = e >= 2 ? row1 : row0;
            if (key >= ke || key > p.P + row) x = -INFINITY;
          }
          s[nt][e] = x;
          if (e < 2) mx0 = fmaxf(mx0, x);
          else mx1 = fmaxf(mx1, x);
        }
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
      const float n0 = fmaxf(m0, mx0), n1 = fmaxf(m1, mx1);
      const float a0 = n0 == -INFINITY ? 1.f : exp2f(m0 - n0), a1 = n1 == -INFINITY ? 1.f : exp2f(m1 - n1);
      const float b0s = n0 == -INFINITY ? 0.f : n0, b1s = n1 == -INFINITY ? 0.f : n1;
      m0 = n0;
      m1 = n1;
      float sum0 = 0.f, sum1 = 0.f;
  #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        s[nt][0] = exp2f(s[nt][0] - b0s);
        s[nt][1] = exp2f(s[nt][1] - b0s);
        s[nt][2] = exp2f(s[nt][2] - b1s);
        s[nt][3] = exp2f(s[nt][3] - b1s);
        sum0 += s[nt][0] + s[nt][1];
        sum1 += s[nt][2] + s[nt][3];
      }
      l0 = l0 * a0 + sum0;
      l1 = l1 * a1 + sum1;
  #pragma unroll
      for (int n = 0; n < 32; ++n) {
        o[n][0] *= a0; o[n][1] *= a0;
        o[n][2] *= a1; o[n][3] *= a1;
      }
      uint32_t pa[2][4];
  #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        pa[kk][0] = pack_bf16x2(s[2 * kk][0], s[2 * kk][1]);
        pa[kk][1] = pack_bf16x2(s[2 * kk][2], s[2 * kk][3]);
        pa[kk][2] = pack_bf16x2(s[2 * kk + 1][0], s[2 * kk + 1][1]);
        pa[kk][3] = pack_bf16x2(s[2 * kk + 1][2], s[2 * kk + 1][3]);
      }
      cp_async_wait<0>();          // V(t)
      __syncthreads();             // also: every warp is past QK(t), K is free
      if (t + 1 < ntiles) load_kv(sK, p.k, t + 1);
      cp_async_commit();
  #pragma unroll
      for (int kk = 0; kk < 2; ++kk)
  #pragma unroll
        for (int np = 0; np < 16; ++np) {   // dim-tile pairs over this warp's 32 keys
          uint32_t b[4];
          ldsm_x4_t(b, sV + (kh * 32 + kk * 16 + (lane & 15)) * kLdK + np * 16 + (lane >> 4) * 8);
          mma_bf16_16816(o[2 * np], pa[kk], b[0], b[1]);
          mma_bf16_16816(o[2 * np + 1], pa[kk], b[2], b[3]);
        }
    }
    cp_async_wait<0>();
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    // the two key halves of each (rows, head): the second half's (O, m, l) through shared memory (K / V no longer read)
    __syncthreads();
    float* xo = reinterpret_cast<float*>(smem) + (size_t)warp * (32 * 32 * 4 + 64);   // [n][e][lane] + m / l
    if (kh == 1) {
  #pragma unroll
      for (int n = 0; n < 32; ++n)
  #pragma unroll
        for (int e = 0; e < 4; ++e) xo[(n * 4 + e) * 32 + lane] = o[n][e];
      if (tq == 0) {
        xo[32 * 32 * 4 + g * 4 + 0] = m0; xo[32 * 32 * 4 + g * 4 + 1] = m1;
        xo[32 * 32 * 4 + g * 4 + 2] = l0; xo[32 * 32 * 4 + g * 4 + 3] = l1;
      }
    }
    __syncthreads();
    const bool lead = kh == 0;   // the first key half's warps carry the merged (rows, head) state
    if (lead) {
      const float bm0 = xo[32 * 32 * 4 + g * 4 + 0], bm1 = xo[32 * 32 * 4 + g * 4 + 1];
      const float bl0 = xo[32 * 32 * 4 + g * 4 + 2], bl1 = xo[32 * 32 * 4 + g * 4 + 3];
      const float M0 = fmaxf(m0, bm0), M1 = fmaxf(m1, bm1);
      const float wa0 = m0 == -INFINITY ? 0.f : exp2f(m0 - M0), wb0 = bm0 == -INFINITY ? 0.f : exp2f(bm0 - M0);
      const float wa1 = m1 == -INFINITY ? 0.f : exp2f(m1 - M1), wb1 = bm1 == -INFINITY ? 0.f : exp2f(bm1 - M1);
  #pragma unroll
      for (int n = 0; n < 32; ++n) {
        o[n][0] = wa0 * o[n][0] + wb0 * xo[(n * 4 + 0) * 32 + lane];
        o[n][1] = wa0 * o[n][1] + wb0 * xo[(n * 4 + 1) * 32 + lane];
        o[n][2] = wa1 * o[n][2] + wb1 * xo[(n * 4 + 2) * 32 + lane];
        o[n][3] = wa1 * o[n][3] + wb1 * xo[(n * 4 + 3) * 32 + lane];
      }
      l0 = wa0 * l0 + wb0 * bl0;
      l1 = wa1 * l1 + wb1 * bl1;
      m0 = M0;
      m1 = M1;
    }

    const bool w0 = g < nrows, w1 = g + 8 < nrows;
    if (t_begin == 0 && t_end == nti) {
      if (lead) {
        const float i0 = 1.f / l0, i1 = 1.f / l1;
#pragma unroll
        for (int n = 0; n < 32; ++n) {
          const int d = head * kD + n * 8 + 2 * tq;
          if (w0) *reinterpret_cast<uint32_t*>(p.out + (size_t)row0 * p.ldo + d) = pack_bf16x2(o[n][0] * i0, o[n][1] * i0);
          if (w1) *reinterpret_cast<uint32_t*>(p.out + (size_t)row1 * p.ldo + d) = pack_bf16x2(o[n][2] * i1, o[n][3] * i1);
        }
      }
    } else {
      const int first_c = ts / share, last_c = (ts + nti - 1) / share;
      const size_t it0 = ((size_t)(c * 2 + (c * share >= ts ? 0 : 1)) * 16 + g) * kGrp + warp;
      const size_t it1 = it0 + 8 * kGrp;
      if (lead) {
#pragma unroll
        for (int n = 0; n < 32; ++n) {
          const int d = n * 8 + 2 * tq;
          *reinterpret_cast<float2*>(p.o_part + it0 * kD + d) = make_float2(o[n][0], o[n][1]);
          *reinterpret_cast<float2*>(p.o_part + it1 * kD + d) = make_float2(o[n][2], o[n][3]);
        }
        if (tq == 0) {
          *reinterpret_cast<float2*>(p.ml_part + it0 * 2) = make_float2(m0, l0);
          *reinterpret_cast<float2*>(p.ml_part + it1 * 2) = make_float2(m1, l1);
        }
      }
      __threadfence();
      __syncthreads();
      int* flag = reinterpret_cast<int*>(smem + kSmem2 - 16);
      if (tid == 0) *flag = atomicAdd(p.counters + ti, 1) == last_c - first_c;
      __syncthreads();
      if (*flag) {
        __threadfence();
        const int nb = kh * 16;
        float M0 = -INFINITY, M1 = -INFINITY;
        for (int cc = first_c; cc <= last_c; ++cc) {
          const size_t j0 = ((size_t)(cc * 2 + (cc * share >= ts ? 0 : 1)) * 16 + g) * kGrp + warp, j1 = j0 + 8 * kGrp;
          M0 = fmaxf(M0, __ldcg(p.ml_part + j0 * 2));
          M1 = fmaxf(M1, __ldcg(p.ml_part + j1 * 2));
        }
        float L0 = 0.f, L1 = 0.f;
#pragma unroll
        for (int n = 0; n < 16; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
        for (int cc = first_c; cc <= last_c; ++cc) {
          const size_t j0 = ((size_t)(cc * 2 + (cc * share >= ts ? 0 : 1)) * 16 + g) * kGrp + warp, j1 = j0 + 8 * kGrp;
          const float ma = __ldcg(p.ml_part + j0 * 2), mb = __ldcg(p.ml_part + j1 * 2);
          const float wa = ma == -INFINITY ? 0.f : exp2f(ma - M0), wb = mb == -INFINITY ? 0.f : exp2f(mb - M1);
          if (ma != -INFINITY) L0 += wa * __ldcg(p.ml_part + j0 * 2 + 1);
          if (mb != -INFINITY) L1 += wb * __ldcg(p.ml_part + j1 * 2 + 1);
          const float* oa = p.o_part + j0 * kD + nb * 8 + 2 * tq;
          const float* ob = p.o_part + j1 * kD + nb * 8 + 2 * tq;
#pragma unroll
          for (int n = 0; n < 16; ++n) {
            if (ma != -INFINITY) {
              const float2 x = __ldcg(reinterpret_cast<const float2*>(oa + n * 8));
              o[n][0] += wa * x.x;
              o[n][1] += wa * x.y;
            }
            if (mb != -INFINITY) {
              const float2 x = __ldcg(reinterpret_cast<const float2*>(ob + n * 8));
              o[n][2] += wb * x.x;
              o[n][3] += wb * x.y;
            }
          }
        }
        const float i0 = 1.f / L0, i1 = 1.f / L1;
#pragma unroll
        for (int n = 0; n < 16; ++n) {
          const int d = head * kD + (nb + n) * 8 + 2 * tq;
          if (w0) *reinterpret_cast<uint32_t*>(p.out + (size_t)row0 * p.ldo + d) = pack_bf16x2(o[n][0] * i0, o[n][1] * i0);
          if (w1) *reinterpret_cast<uint32_t*>(p.out + (size_t)row1 * p.ldo + d) = pack_bf16x2(o[n][2] * i1, o[n][3] * i1);
        }
        if (tid == 0) p.counters[ti] = 0;
      }
    }
  }
    u += ntiles;
    if (t_end == nti) { ts += nti; ++ti; }
  }
}

// out[r][h][d] = sum_s exp2(m_s - M) O_s / sum_s exp2(m_s - M) l_s, chunks in order
__global__ void __launch_bounds__(256) attn_prefill_combine_kernel(const __grid_constant__ AttnPrefill p) {
  pdl_wait_only();
  const int item = blockIdx.x, d = threadIdx.x;   // item = r * heads + h
  const int r = item / p.heads, h = item - r * p.heads;
  const size_t stride = (size_t)p.R * p.heads;
  float M = -INFINITY;
  for (int s = 0; s < p.splits; ++s) M = fmaxf(M, p.ml_part[(s * stride + item) * 2]);
  float L = 0.f, acc = 0.f;
  for (int s = 0; s < p.splits; ++s) {
    const float m = p.ml_part[(s * stride + item) * 2];
    if (m == -INFINITY) continue;
    const float w = exp2f(m - M);
    L += w * p.ml_part[(s * stride + item) * 2 + 1];
    acc += w * p.o_part[(s * stride + item) * kD + d];
  }
  p.out[(size_t)r * p.ldo + h * kD + d] = __float2bfloat16_rn(acc / L);
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

// splits 0: automatic -- with a cached prefix of at least R / 2 keys, variant 4 (stream-K, one block per SM); else
// variant 3 (one block per 16-row tile, longest first) with chunks only to fill one wave. splits > 0: the variant
// chosen by FRT_HY_PF_VAR (default 4) with its own meaning (4: blocks; 1-3: chunks per tile). Scratch: o_part
// >= max(2 * SMs * 64, splits * R * heads) x 256 FP32, ml_part the same x 2, counters >= ceil(R / 16) * kv_heads ints
// zeroed once (the kernels leave them zero).
extern "C" int frt_hy_attn_prefill(const void* q, int ldq, const void* k, const void* v, void* out, int ldo,
                                   float* o_part, float* ml_part, int* counters, int R, int T, int heads, int kv_heads,
                                   int D, int splits, float scale, cudaStream_t s, int pdl) {
  if (D != kD || heads != kGrp * kv_heads || R < 1 || T < R || splits < 0 || ldq % 8 || ldo % 2) return 1;
  if (!o_part || !ml_part || !counters) return 1;
  static bool attr = false;
  static int sms = 0;
  static const int env_var = getenv("FRT_HY_PF_VAR") ? atoi(getenv("FRT_HY_PF_VAR")) : 4;
  if (!attr) {
    cudaFuncSetAttribute(attn_prefill_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmemPf);
    cudaFuncSetAttribute(attn_prefill2_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmem2);
    cudaFuncSetAttribute(attn_prefill3_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmem2);
    cudaFuncSetAttribute(attn_prefill4_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmem2);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    attr = true;
  }
  const int P = T - R, nqt = (R + kQR - 1) / kQR;
  int var = env_var;
  if (splits == 0) {
    if (2 * P >= R) {
      var = 4;
    } else {
      var = 3;
      splits = std::max(1, std::min(4, sms / (nqt * kv_heads)));
    }
  }
  const float sl2 = scale * 1.4426950408889634f;
  if (var == 4) {   // stream-K: splits (0 / 1: SMs) = blocks
    long units = 0;
    for (int q_ = 0; q_ < nqt; ++q_) units += (long)kv_heads * ((P + q_ * kQR + std::min(kQR, R - q_ * kQR) + kKT2 - 1) / kKT2);
    const int blocks = (int)std::min<long>(splits > 1 ? std::min(splits, sms) : sms, units);
    const int share = (int)((units + blocks - 1) / blocks);
    const int nb = (int)((units + share - 1) / share);
    AttnPrefill p4{(const __nv_bfloat16*)q, ldq, (const __nv_bfloat16*)k, (const __nv_bfloat16*)v, (__nv_bfloat16*)out,
                   ldo, o_part, ml_part, counters, R, P, heads, kv_heads, share, (int)units, sl2};
    return rc_of(launch_k(attn_prefill4_kernel, dim3(nb), dim3(256), kSmem2, s, pdl, p4));
  }
  const int kt = var == 1 ? kKT : kKT2;
  const int chunk = ((T + splits - 1) / splits + kt - 1) / kt * kt;
  const int ns = (T + chunk - 1) / chunk;
  AttnPrefill p{(const __nv_bfloat16*)q, ldq, (const __nv_bfloat16*)k, (const __nv_bfloat16*)v, (__nv_bfloat16*)out,
                ldo, o_part, ml_part, counters, R, P, heads, kv_heads, chunk, ns, sl2};
  const dim3 grid(ns, kv_heads, nqt);
  int rc = var == 1 ? rc_of(launch_k(attn_prefill_kernel, grid, dim3(256), kSmemPf, s, pdl, p))
         : var == 2 ? rc_of(launch_k(attn_prefill2_kernel, grid, dim3(128), kSmem2, s, pdl, p))
                    : rc_of(launch_k(attn_prefill3_kernel, grid, dim3(256), kSmem2, s, pdl, p));
  if (rc || ns == 1 || var == 3) return rc;   // variant 3 merges in the kernel
  return rc_of(launch_k(attn_prefill_combine_kernel, dim3(R * heads), dim3(kD), 0, s, pdl, p));
}
