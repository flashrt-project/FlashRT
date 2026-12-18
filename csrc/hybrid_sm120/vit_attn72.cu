// SPDX-License-Identifier: Apache-2.0
//
// Vision-tower attention, 16 heads of 72, non-causal per image, stream-K over the SMs.
//
// qkv [images * L][ld]: Q | K | V sections of 16 x 72 each; out [images * L][ldo]. A block (kWarps warps) works on
// kWarps * 16 query rows of one (image, head): a warp holds Q[16][80] (72 + zero pad) in registers. Per 64-key tile: S = Q K^T on
// BF16 tensor cores with FP32 accumulation (K over 80 padded dims), online softmax in FP32 (base 2), and P.V with FP16
// P and V (V converted exactly from BF16 in the normal range) into an FP16 accumulator that is added to the FP32
// output (the arithmetic of the FP16-P.V mode of FlashRT's 16 x 72 ViT kernel); K single-buffered (cp.async, K(t + 1)
// lands during PV(t)), V(t) read into registers during QK(t) and stored as FP16 before PV(t): two barriers per tile.
//
// The grid has 8 / kWarps blocks per SM (default 4 warps x 16 rows, two blocks: independent barriers); the work units (one 64-key tile of one 128-row (image, head) item, items in order,
// an item's units consecutive) are split into equal runs. An item inside a run is finished in place; an item cut by
// run boundaries leaves partials (unnormalised O, running max, sum; slot 0 = the run's first item, slot 1 = its
// last) and the run that completes it merges them in run order (deterministic) and resets its counter.
#include <algorithm>

#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/hybrid_sm120.h"
#include "hybrid_sm120/launch.cuh"

namespace frt_hybrid {
namespace {

constexpr int kH = 16, kHd = 72, kHdP = 80, kLd = 88, kKT = 64;
#ifndef VIT72_WARPS
#define VIT72_WARPS 4
#endif
#ifndef VIT72_PERSM
#define VIT72_PERSM (8 / VIT72_WARPS)
#endif
constexpr int kWarps = VIT72_WARPS, kThr = kWarps * 32, kQT = kWarps * 16, kPerSm = VIT72_PERSM;
constexpr int kNO = kHd / 8;   // 9 output dim tiles
constexpr size_t kSmV = (size_t)kKT * kLd * 2 * 2;   // K (bf16), V (fp16)
constexpr int kVChunks = kKT * (kHd / 8), kVPer = (kVChunks + kThr - 1) / kThr;   // 16-byte V pieces per thread
static_assert(kSmV + 16 <= 101376, "sm_120: <= 99 KB per block");

struct VitAttn {
  const __nv_bfloat16* qkv;
  int ld;
  __nv_bfloat16* out;
  int ldo;
  int images, L, qtiles, ktiles, units, share;
  float scale_log2;
  float* o_part;   // [slot][128][72], slot = run * 2 + (0: the run's first item, 1: its last)
  float* ml_part;  // [slot][128][2]
  int* counters;   // [items]
};

__device__ __forceinline__ void ldsm4(uint32_t r[4], const void* p) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldsm4t(uint32_t r[4], const void* p) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldsm2t(uint32_t& r0, uint32_t& r1, const void* p) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
}
__device__ __forceinline__ void mma_f16acc(uint32_t c[2], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
               : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t h2u(float a, float b) {
  const __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

__global__ void __launch_bounds__(kThr, kPerSm) vit_attn72_kernel(const __grid_constant__ VitAttn p) {
  extern __shared__ __align__(16) uint8_t smem[];
  __nv_bfloat16* sK = reinterpret_cast<__nv_bfloat16*>(smem);   // [64][kLd] (cols 72..79 zero)
  __half* sV = reinterpret_cast<__half*>(sK + kKT * kLd);        // [64][kLd] fp16
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
  const int c = blockIdx.x, share = p.share;
  pdl_wait_only();
  for (int i = tid; i < kKT * (kLd - kHd); i += kThr) {   // K pad columns stay zero
    const int r = i / (kLd - kHd), cc = kHd + i % (kLd - kHd);
    sK[r * kLd + cc] = __float2bfloat16(0.f);
  }
  int u = c * share;
  const int u_end = min(u + share, p.units);
  while (u < u_end) {
    const int item = u / p.ktiles, t_begin = u % p.ktiles;
    const int t_end = min(p.ktiles, t_begin + (u_end - u));
    const int img = item / (kH * p.qtiles), rem = item % (kH * p.qtiles);
    const int head = rem / p.qtiles, qt = rem % p.qtiles;
    const size_t base = (size_t)img * p.L * p.ld;
    const __nv_bfloat16* qp = p.qkv + base + head * kHd;
    const __nv_bfloat16* kp = qp + kH * kHd;
    const __nv_bfloat16* vp = qp + 2 * kH * kHd;
    const int r0 = qt * kQT + warp * 16;
    const int ra = r0 + g, rb = r0 + g + 8;
    __syncthreads();   // previous item's shared-memory use is over
    auto load_k = [&](int t) {
      for (int e = tid; e < kKT * (kHd / 8); e += kThr) {
        const int r = e / (kHd / 8), c8 = (e % (kHd / 8)) * 8, key = t * kKT + r;
        if (key < p.L) cp_async16(sK + r * kLd + c8, kp + (size_t)key * p.ld + c8);
        else *reinterpret_cast<uint4*>(sK + r * kLd + c8) = make_uint4(0u, 0u, 0u, 0u);
      }
    };
    uint4 vreg[kVPer];
    auto load_v = [&](int t) {   // V(t) rows into registers (converted to fp16 when stored)
#pragma unroll
      for (int i = 0; i < kVPer; ++i) {
        const int e = tid + i * kThr, r = e / (kHd / 8), c8 = (e % (kHd / 8)) * 8, key = t * kKT + r;
        vreg[i] = (e < kVChunks && key < p.L) ? *reinterpret_cast<const uint4*>(vp + (size_t)key * p.ld + c8)
                                              : make_uint4(0u, 0u, 0u, 0u);
      }
    };
    auto store_v = [&]() {
#pragma unroll
      for (int i = 0; i < kVPer; ++i) {
        const int e = tid + i * kThr, r = e / (kHd / 8), c8 = (e % (kHd / 8)) * 8;
        if (e < kVChunks) {
          const uint32_t w[4] = {vreg[i].x, vreg[i].y, vreg[i].z, vreg[i].w};
          uint4 y;
          uint32_t* yy = reinterpret_cast<uint32_t*>(&y);
#pragma unroll
          for (int q = 0; q < 4; ++q) yy[q] = h2u(bf16lo(w[q]), bf16hi(w[q]));
          *reinterpret_cast<uint4*>(sV + r * kLd + c8) = y;
        }
      }
    };
    // Q fragments (rows ra, rb; dims ks * 16 + 2 tq (+ 8); dims >= 72 zero)
    uint32_t qa[5][4];
    {
      const bool va = ra < p.L, vb = rb < p.L;
      const __nv_bfloat16* q0 = qp + (size_t)(va ? ra : 0) * p.ld + 2 * tq;
      const __nv_bfloat16* q1 = qp + (size_t)(vb ? rb : 0) * p.ld + 2 * tq;
#pragma unroll
      for (int ks = 0; ks < 5; ++ks) {
        const int d0 = ks * 16, d1 = ks * 16 + 8;
        qa[ks][0] = va ? *reinterpret_cast<const uint32_t*>(q0 + d0) : 0u;
        qa[ks][1] = vb ? *reinterpret_cast<const uint32_t*>(q1 + d0) : 0u;
        qa[ks][2] = (va && d1 < kHd) ? *reinterpret_cast<const uint32_t*>(q0 + d1) : 0u;
        qa[ks][3] = (vb && d1 < kHd) ? *reinterpret_cast<const uint32_t*>(q1 + d1) : 0u;
      }
    }
    load_k(t_begin);
    cp_async_commit();
    float o[kNO][4];
#pragma unroll
    for (int n = 0; n < kNO; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
    for (int t = t_begin; t < t_end; ++t) {
      cp_async_wait<0>();
      __syncthreads();   // K(t) in; every warp past PV(t - 1): the V buffer is free
      load_v(t);
      float s[8][4];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
      for (int ks = 0; ks < 5; ++ks)
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          uint32_t b[4];
          ldsm4(b, sK + (np * 16 + (lane & 7) + ((lane >> 4) << 3)) * kLd + ks * 16 + ((lane >> 3) & 1) * 8);
          mma_bf16_16816(s[2 * np], qa[ks], b[0], b[1]);
          mma_bf16_16816(s[2 * np + 1], qa[ks], b[2], b[3]);
        }
      const int k0 = t * kKT;
      const bool edge = k0 + kKT > p.L;
      float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          float x = s[nt][e] * p.scale_log2;
          if (edge && k0 + nt * 8 + 2 * tq + (e & 1) >= p.L) x = -INFINITY;
          s[nt][e] = x;
          if (e < 2) mx0 = fmaxf(mx0, x);
          else mx1 = fmaxf(mx1, x);
        }
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
      const float n0 = fmaxf(m0, mx0), n1 = fmaxf(m1, mx1);   // every row sees key t * 64 (< L): finite
      const float a0 = exp2f(m0 - n0), a1 = exp2f(m1 - n1);
      m0 = n0;
      m1 = n1;
      float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        s[nt][0] = exp2f(s[nt][0] - n0);
        s[nt][1] = exp2f(s[nt][1] - n0);
        s[nt][2] = exp2f(s[nt][2] - n1);
        s[nt][3] = exp2f(s[nt][3] - n1);
        sum0 += s[nt][0] + s[nt][1];
        sum1 += s[nt][2] + s[nt][3];
      }
      l0 = l0 * a0 + sum0;
      l1 = l1 * a1 + sum1;
#pragma unroll
      for (int n = 0; n < kNO; ++n) {
        o[n][0] *= a0; o[n][1] *= a0;
        o[n][2] *= a1; o[n][3] *= a1;
      }
      uint32_t pa[4][4];
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        pa[kk][0] = h2u(s[2 * kk][0], s[2 * kk][1]);
        pa[kk][1] = h2u(s[2 * kk][2], s[2 * kk][3]);
        pa[kk][2] = h2u(s[2 * kk + 1][0], s[2 * kk + 1][1]);
        pa[kk][3] = h2u(s[2 * kk + 1][2], s[2 * kk + 1][3]);
      }
      store_v();
      __syncthreads();   // V(t) in; every warp past QK(t): K free
      if (t + 1 < t_end) load_k(t + 1);
      cp_async_commit();
      uint32_t ch[kNO][2];
#pragma unroll
      for (int n = 0; n < kNO; ++n) ch[n][0] = ch[n][1] = 0u;
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
        for (int np = 0; np < 4; ++np) {   // dim tiles 2np, 2np + 1
          uint32_t b[4];
          ldsm4t(b, sV + (kk * 16 + (lane & 15)) * kLd + np * 16 + (lane >> 4) * 8);
          mma_f16acc(ch[2 * np], pa[kk], b[0], b[1]);
          mma_f16acc(ch[2 * np + 1], pa[kk], b[2], b[3]);
        }
        uint32_t b0, b1;   // dim tile 8 (dims 64..71)
        ldsm2t(b0, b1, sV + (kk * 16 + (lane & 15)) * kLd + 64);
        mma_f16acc(ch[8], pa[kk], b0, b1);
      }
#pragma unroll
      for (int n = 0; n < kNO; ++n) {
        const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&ch[n][0]));
        const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&ch[n][1]));
        o[n][0] += lo.x; o[n][1] += lo.y;
        o[n][2] += hi.x; o[n][3] += hi.y;
      }
    }
    cp_async_wait<0>();
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const bool wa = ra < p.L, wb = rb < p.L;
    __nv_bfloat16* op = p.out + ((size_t)img * p.L) * p.ldo + head * kHd;
    if (t_begin == 0 && t_end == p.ktiles) {
      const float i0 = 1.f / l0, i1 = 1.f / l1;
#pragma unroll
      for (int n = 0; n < kNO; ++n) {
        const int d = n * 8 + 2 * tq;
        if (wa) *reinterpret_cast<uint32_t*>(op + (size_t)ra * p.ldo + d) = pack_bf16x2(o[n][0] * i0, o[n][1] * i0);
        if (wb) *reinterpret_cast<uint32_t*>(op + (size_t)rb * p.ldo + d) = pack_bf16x2(o[n][2] * i1, o[n][3] * i1);
      }
    } else {
      const int its = item * p.ktiles;
      const int first_c = its / share, last_c = (its + p.ktiles - 1) / share;
      const size_t sl = (size_t)c * 2 + (c * share >= its ? 0 : 1);
      const size_t j0 = sl * kQT + warp * 16 + g, j1 = j0 + 8;
#pragma unroll
      for (int n = 0; n < kNO; ++n) {
        const int d = n * 8 + 2 * tq;
        *reinterpret_cast<float2*>(p.o_part + j0 * kHd + d) = make_float2(o[n][0], o[n][1]);
        *reinterpret_cast<float2*>(p.o_part + j1 * kHd + d) = make_float2(o[n][2], o[n][3]);
      }
      if (tq == 0) {
        *reinterpret_cast<float2*>(p.ml_part + j0 * 2) = make_float2(m0, l0);
        *reinterpret_cast<float2*>(p.ml_part + j1 * 2) = make_float2(m1, l1);
      }
      __threadfence();
      __syncthreads();
      int* flag = reinterpret_cast<int*>(smem + kSmV);
      if (tid == 0) *flag = atomicAdd(p.counters + item, 1) == last_c - first_c;
      __syncthreads();
      if (*flag) {
        __threadfence();
        float M0 = -INFINITY, M1 = -INFINITY;
        for (int cc = first_c; cc <= last_c; ++cc) {
          const size_t s2 = (size_t)cc * 2 + (cc * share >= its ? 0 : 1);
          const size_t i0_ = s2 * kQT + warp * 16 + g, i1_ = i0_ + 8;
          M0 = fmaxf(M0, __ldcg(p.ml_part + i0_ * 2));
          M1 = fmaxf(M1, __ldcg(p.ml_part + i1_ * 2));
        }
        float L0 = 0.f, L1 = 0.f;
#pragma unroll
        for (int n = 0; n < kNO; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
        for (int cc = first_c; cc <= last_c; ++cc) {
          const size_t s2 = (size_t)cc * 2 + (cc * share >= its ? 0 : 1);
          const size_t i0_ = s2 * kQT + warp * 16 + g, i1_ = i0_ + 8;
          const float wa_ = exp2f(__ldcg(p.ml_part + i0_ * 2) - M0), wb_ = exp2f(__ldcg(p.ml_part + i1_ * 2) - M1);
          L0 += wa_ * __ldcg(p.ml_part + i0_ * 2 + 1);
          L1 += wb_ * __ldcg(p.ml_part + i1_ * 2 + 1);
#pragma unroll
          for (int n = 0; n < kNO; ++n) {
            const float2 x = __ldcg(reinterpret_cast<const float2*>(p.o_part + i0_ * kHd + n * 8 + 2 * tq));
            const float2 y = __ldcg(reinterpret_cast<const float2*>(p.o_part + i1_ * kHd + n * 8 + 2 * tq));
            o[n][0] += wa_ * x.x; o[n][1] += wa_ * x.y;
            o[n][2] += wb_ * y.x; o[n][3] += wb_ * y.y;
          }
        }
        const float i0 = 1.f / L0, i1 = 1.f / L1;
#pragma unroll
        for (int n = 0; n < kNO; ++n) {
          const int d = n * 8 + 2 * tq;
          if (wa) *reinterpret_cast<uint32_t*>(op + (size_t)ra * p.ldo + d) = pack_bf16x2(o[n][0] * i0, o[n][1] * i0);
          if (wb) *reinterpret_cast<uint32_t*>(op + (size_t)rb * p.ldo + d) = pack_bf16x2(o[n][2] * i1, o[n][3] * i1);
        }
        if (tid == 0) p.counters[item] = 0;
      }
    }
    u += t_end - t_begin;
  }
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

// Scratch: o_part >= 2 * 2 * SMs * 64 * 72 FP32 (2 slots per block), ml_part the same x 2 / 72, counters >= images * 16 *
// ceil(L / 64) ints zeroed once (left zero). blocks 0: 8 / kWarps per SM.
extern "C" int frt_hy_vit_attn72(const void* qkv, int ld, void* out, int ldo, int images, int L, float scale,
                                 float* o_part, float* ml_part, int* counters, int blocks, cudaStream_t s, int pdl) {
  if (images < 1 || L < 1 || ld % 8 || ldo % 2 || !o_part || !ml_part || !counters) return 1;
  static bool attr = false;
  static int sms = 0;
  if (!attr) {
    cudaFuncSetAttribute(vit_attn72_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)(kSmV + 16));
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    attr = true;
  }
  const int qtiles = (L + kQT - 1) / kQT, ktiles = (L + kKT - 1) / kKT;
  const int units = images * kH * qtiles * ktiles;
  const int nb0 = std::min(blocks > 0 ? std::min(blocks, kPerSm * sms) : kPerSm * sms, units);
  const int share = (units + nb0 - 1) / nb0;
  const int nb = (units + share - 1) / share;
  VitAttn p{(const __nv_bfloat16*)qkv, ld, (__nv_bfloat16*)out, ldo, images, L, qtiles, ktiles, units, share,
            scale * 1.4426950408889634f, o_part, ml_part, counters};
  return rc_of(launch_k(vit_attn72_kernel, dim3(nb), dim3(kThr), kSmV + 16, s, pdl, p));
}
