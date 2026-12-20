// SPDX-License-Identifier: Apache-2.0
//
// Causal attention of R new rows over a KV cache (prefill) for SM 8.0: head_dim 256, 4 query heads per KV head.
// The arithmetic and the stream-K form are frt_hy_attn_prefill's (csrc/hybrid_sm120/attn_prefill.cu, variant 4);
// a block takes 32 query rows where that one takes 16.
//
// That kernel is laid out for 99 KB of shared memory: a block holds 16 query rows of the 4 query heads of a KV head
// (Q, one K and one V tile of 64 keys), and its 8 warps are 4 heads x 2 halves of the keys. A K / V tile is
// therefore copied into shared memory once per 16 query rows: with a long cached prefix the copies are 58 times the
// K / V bytes and take three quarters of what L2 can feed the SMs, and the work per tile that is not a product
// (two barriers, the copy loops, the softmax bookkeeping) is a third of the kernel. Measured on an A800 at 12 K keys:
// 132 us per 1000 keys and layer, 36 % of the tensor cores' rate.
//
// SM 8.0 has 164 KB per block. Here the 8 warps are 4 heads x 2 sixteen-row tiles, and each warp scores all 64 keys
// of a tile: the same K / V tile serves twice the products, so the copies and the per-tile work halve per product,
// and the two key halves of a (rows, head) no longer meet through shared memory. Shared memory: Q 128 rows, K 64,
// V 64 of 528 bytes = 135 KB.
//
// Results differ from frt_hy_attn_prefill in FP32 summation order only (64 keys of a tile in one accumulation
// instead of two halves that are merged). Without a cached prefix worth streaming, or on a card with less shared
// memory, the entry runs frt_hy_attn_prefill.
#include <algorithm>

#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/hybrid_sm120.h"
#include "hybrid_sm120/launch.cuh"
#include "hybrid_sm80/hybrid_sm80.h"

namespace frt_hybrid {
namespace {

constexpr int kD = 256, kQR = 32, kGrp = 4, kKT = 64;
constexpr int kLdK = kD + 8;   // bf16 per Q / K / V row in shared memory (528 B: conflict-free fragment rows)
constexpr size_t kSmem = (size_t)(128 + 64 + 64) * kLdK * 2;

struct Attn {
  const __nv_bfloat16* q;  // [R][ldq], head h at h * 256
  int ldq;
  const __nv_bfloat16* k;  // [T][kv_heads][256]
  const __nv_bfloat16* v;
  __nv_bfloat16* out;      // [R][ldo], head h at h * 256
  int ldo;
  float* o_part;           // [runs][2][32 rows][4 heads][256]: a tile cut by run boundaries, per run
  float* ml_part;          // the same x 2 (max in log2 units, sum)
  int* counters;           // [q tiles x kv_heads] zero: runs that left their part (reset by the merging run)
  int R, P, heads, kv_heads, share, units;
  float scale_log2;
};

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

// gridDim.x blocks (one per SM) take equal runs of the work units: one unit = one 64-key tile of one (32-row,
// KV-head) tile; tiles longest first, a tile's units consecutive. A tile wholly inside a run is finished in place; a
// tile cut by run boundaries leaves a part per run (slot 0: the run's first tile, slot 1: its last) and the run
// that completes it adds the parts in run order (deterministic) and resets its counter.
__global__ void __launch_bounds__(256, 1) attn_prefill_sm80_kernel(const Attn p) {
  extern __shared__ __align__(16) uint8_t smem[];
  __nv_bfloat16* sQ = reinterpret_cast<__nv_bfloat16*>(smem);   // [128][kLdK]: row w * 16 + i = row i of warp w
  __nv_bfloat16* sK = sQ + 128 * kLdK;                           // [64 keys][kLdK]
  __nv_bfloat16* sV = sK + 64 * kLdK;
  const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, tq = lane & 3;
  const int warp = tid >> 5, hw = warp & 3, half = warp >> 2;   // query head in the group; 16-row half of the tile
  const int c = blockIdx.x, share = p.share;
  const int nqt = (p.R + kQR - 1) / kQR, NT = nqt * p.kv_heads;
  auto tile_nt = [&](int i) {
    const int q_ = nqt - 1 - i / p.kv_heads, nr = min(kQR, p.R - q_ * kQR);
    return (p.P + q_ * kQR + nr + kKT - 1) / kKT;
  };
  int u = c * share;
  const int u_end = min(u + share, p.units);
  int ti = 0, ts = 0;                                 // tile index and its first unit
  while (ti < NT && ts + tile_nt(ti) <= u) { ts += tile_nt(ti); ++ti; }
  while (u < u_end) {
    const int nti = tile_nt(ti);
    const int t_begin = u - ts, t_end = min(nti, t_begin + (u_end - u));
    const int qt = nqt - 1 - ti / p.kv_heads, kvh = ti % p.kv_heads;
    const int head = kvh * kGrp + hw;
    const int r0 = qt * kQR, nrows = min(kQR, p.R - r0);                       // the tile's rows
    const int rw = r0 + 16 * half, nw = max(0, min(16, nrows - 16 * half));    // this warp's
    const int kend = p.P + r0 + nrows;
    const int kb = t_begin * kKT, ke = min(t_end * kKT, kend);
    const int ntiles = t_end - t_begin;
    __syncthreads();   // every warp is past the last tile's products and its flag
    auto load_kv = [&](__nv_bfloat16* dst, const __nv_bfloat16* src, int t) {
      const int k0 = kb + t * kKT;
#pragma unroll
      for (int i = 0; i < (kKT * kD / 8) / 256; ++i) {
        const int e = tid + i * 256, kr = e / (kD / 8), c8 = (e % (kD / 8)) * 8, key = k0 + kr;
        if (key < ke) cp_async16(dst + kr * kLdK + c8, src + ((size_t)key * p.kv_heads + kvh) * kD + c8);
        else *reinterpret_cast<uint4*>(dst + kr * kLdK + c8) = make_uint4(0u, 0u, 0u, 0u);
      }
    };
#pragma unroll
    for (int i = 0; i < (128 * kD / 8) / 256; ++i) {   // Q tile (rows past R: zero)
      const int e = tid + i * 256, qr = e / (kD / 8), c8 = (e % (kD / 8)) * 8;
      const int w_ = qr >> 4, row = r0 + 16 * (w_ >> 2) + (qr & 15);
      if (row < r0 + nrows) cp_async16(sQ + qr * kLdK + c8, p.q + (size_t)row * p.ldq + (kvh * kGrp + (w_ & 3)) * kD + c8);
      else *reinterpret_cast<uint4*>(sQ + qr * kLdK + c8) = make_uint4(0u, 0u, 0u, 0u);
    }
    if (ntiles > 0) load_kv(sK, p.k, 0);
    cp_async_commit();
    float o[32][4];
#pragma unroll
    for (int n = 0; n < 32; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
    const int row0 = rw + g, row1 = rw + g + 8;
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
        for (int np = 0; np < 4; ++np) {   // pairs of 8-key groups of the tile's 64 keys
          uint32_t b[4];
          ldsm_x4(b, sK + (np * 16 + (lane & 7) + ((lane >> 4) << 3)) * kLdK + ks * 16 + ((lane >> 3) & 1) * 8);
          mma_bf16_16816(s[2 * np], a, b[0], b[1]);
          mma_bf16_16816(s[2 * np + 1], a, b[2], b[3]);
        }
      }
      const int k0 = kb + t * kKT;
      const bool edge = k0 + kKT > ke || k0 + kKT > p.P + rw + 1;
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
      if (a0 != 1.f || a1 != 1.f) {   // a row's maximum moved: its sums so far in the new unit (x 1 otherwise)
#pragma unroll
        for (int n = 0; n < 32; ++n) {
          o[n][0] *= a0; o[n][1] *= a0;
          o[n][2] *= a1; o[n][3] *= a1;
        }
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
        for (int np = 0; np < 16; ++np) {   // pairs of 8-dim groups over 16 of the tile's keys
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

    const bool w0 = g < nw, w1 = g + 8 < nw;
    if (t_begin == 0 && t_end == nti) {
      const float i0 = 1.f / l0, i1 = 1.f / l1;
#pragma unroll
      for (int n = 0; n < 32; ++n) {
        const int d = head * kD + n * 8 + 2 * tq;
        if (w0) *reinterpret_cast<uint32_t*>(p.out + (size_t)row0 * p.ldo + d) = pack_bf16x2(o[n][0] * i0, o[n][1] * i0);
        if (w1) *reinterpret_cast<uint32_t*>(p.out + (size_t)row1 * p.ldo + d) = pack_bf16x2(o[n][2] * i1, o[n][3] * i1);
      }
    } else {
      const int first_c = ts / share, last_c = (ts + nti - 1) / share;
      auto item = [&](int run) {   // (run, slot, this thread's first row, head) in the parts
        return ((size_t)(run * 2 + (run * share >= ts ? 0 : 1)) * kQR + half * 16 + g) * kGrp + hw;
      };
      const size_t it0 = item(c), it1 = it0 + 8 * kGrp;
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
      __threadfence();
      __syncthreads();
      int* flag = reinterpret_cast<int*>(smem + kSmem - 16);   // (the padding of V's last row)
      if (tid == 0) *flag = atomicAdd(p.counters + ti, 1) == last_c - first_c;
      __syncthreads();
      if (*flag) {
        __threadfence();
        float M0 = -INFINITY, M1 = -INFINITY;
        for (int cc = first_c; cc <= last_c; ++cc) {
          const size_t j0 = item(cc), j1 = j0 + 8 * kGrp;
          M0 = fmaxf(M0, __ldcg(p.ml_part + j0 * 2));
          M1 = fmaxf(M1, __ldcg(p.ml_part + j1 * 2));
        }
        float L0 = 0.f, L1 = 0.f;
#pragma unroll
        for (int n = 0; n < 32; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
        for (int cc = first_c; cc <= last_c; ++cc) {
          const size_t j0 = item(cc), j1 = j0 + 8 * kGrp;
          const float ma = __ldcg(p.ml_part + j0 * 2), mb = __ldcg(p.ml_part + j1 * 2);
          const float wa = ma == -INFINITY ? 0.f : exp2f(ma - M0), wb = mb == -INFINITY ? 0.f : exp2f(mb - M1);
          if (ma != -INFINITY) L0 += wa * __ldcg(p.ml_part + j0 * 2 + 1);
          if (mb != -INFINITY) L1 += wb * __ldcg(p.ml_part + j1 * 2 + 1);
          const float* oa = p.o_part + j0 * kD + 2 * tq;
          const float* ob = p.o_part + j1 * kD + 2 * tq;
#pragma unroll
          for (int n = 0; n < 32; ++n) {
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
        for (int n = 0; n < 32; ++n) {
          const int d = head * kD + n * 8 + 2 * tq;
          if (w0) *reinterpret_cast<uint32_t*>(p.out + (size_t)row0 * p.ldo + d) = pack_bf16x2(o[n][0] * i0, o[n][1] * i0);
          if (w1) *reinterpret_cast<uint32_t*>(p.out + (size_t)row1 * p.ldo + d) = pack_bf16x2(o[n][2] * i1, o[n][3] * i1);
        }
        if (tid == 0) p.counters[ti] = 0;
      }
    }
    u += ntiles;
    if (t_end == nti) { ts += nti; ++ti; }
  }
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

extern "C" int frt_hy_attn_prefill_sm80(const void* q, int ldq, const void* k, const void* v, void* out, int ldo,
                                        float* o_part, float* ml_part, int* counters, int R, int T, int heads,
                                        int kv_heads, int D, int splits, float scale, cudaStream_t s, int pdl) {
  if (D != kD || heads != kGrp * kv_heads || R < 1 || T < R || splits < 0 || ldq % 8 || ldo % 2) return 1;
  if (!o_part || !ml_part || !counters) return 1;
  static bool attr = false;
  static int sms = 0, limit = 0;
  if (!attr) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    if (limit >= (int)kSmem)
      cudaFuncSetAttribute(attn_prefill_sm80_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmem);
    attr = true;
  }
  const int P = T - R;
  if (limit < (int)kSmem || !(splits > 0 || 2 * P >= R))   // no prefix worth streaming, or a smaller card
    return frt_hy_attn_prefill(q, ldq, k, v, out, ldo, o_part, ml_part, counters, R, T, heads, kv_heads, D, splits,
                               scale, s, pdl);
  const int nqt = (R + kQR - 1) / kQR;
  long units = 0;
  for (int q_ = 0; q_ < nqt; ++q_) units += (long)kv_heads * ((P + q_ * kQR + std::min(kQR, R - q_ * kQR) + kKT - 1) / kKT);
  const int blocks = (int)std::min<long>(splits > 1 ? std::min(splits, sms) : sms, units);
  const int share = (int)((units + blocks - 1) / blocks);
  const int nb = (int)((units + share - 1) / share);
  Attn p{(const __nv_bfloat16*)q, ldq, (const __nv_bfloat16*)k, (const __nv_bfloat16*)v, (__nv_bfloat16*)out, ldo,
         o_part, ml_part, counters, R, P, heads, kv_heads, share, (int)units, scale * 1.4426950408889634f};
  return rc_of(launch_k(attn_prefill_sm80_kernel, dim3(nb), dim3(256), kSmem, s, 0, p));
}
