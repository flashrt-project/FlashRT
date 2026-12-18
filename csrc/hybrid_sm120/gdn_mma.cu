// SPDX-License-Identifier: Apache-2.0
//
// Gated DeltaNet over long COMMIT runs (prefill) in chunks of C = 64 rows on the BF16 tensor cores (WY form).
// Same recurrence as gdn_recur (S <- S e^g; u = beta (v - S k); S <- S + u k^T; o = S q; FP32 state [vh][Dv][Dk]),
// with q / k rounded to BF16 after their l2 norm (as the multi-row path of the TRT-LLM serving runtime). With S0 the
// state entering a chunk and gamma the cumulative log decay inside it:
//   A[t][i] = beta_t e^(gamma_t - gamma_i) (k_t . k_i) (i < t),  T' = (I + A)^-1 diag(beta),
//   P[t][i] = e^(gamma_t - gamma_i) (q_t . k_i) (i <= t),
//   W = V - diag(e^gamma) K S0^T,  U = T' W,  O = diag(e^gamma) Q S0^T + P U,
//   S_C = e^gamma_C S0 + (diag(e^(gamma_C - gamma)) U)^T K.
// gdn_mma_prep: block per (v-head, chunk), all chunks in parallel: K K^T and Q K^T on mma.m16n8k16, T by forward
//   substitution (FP32), T', P, gamma to the workspace.
// gdn_mma_scan: block per (v-head, 32 state rows), chunks in order. The state slice lives in registers as mma
//   accumulators (16 per thread); K S0^T, Q S0^T and the state update run on mma with FP32 operands split into BF16
//   hi + lo (two passes: ~16 significant bits per factor, FP32 accumulate); T' W and P U on the CUDA cores.
#include <cstdlib>

#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/hybrid_sm120.h"
#include "hybrid_sm120/launch.cuh"

namespace frt_hybrid {
namespace {

constexpr int kC = 64, kD = 128, kVs = 32;
constexpr int kLdB = kD + 8;     // bf16 row of 128 (+8 pad: conflict-free 32-bit fragment loads)
constexpr int kLdT = kC + 8;     // bf16 row of 64 (+8)
constexpr int kLdF = kVs + 1;    // fp32 row of 32 (+1)

struct MmaArgs {
  const float* qk;           // [R][2 kh][128]
  const __nv_bfloat16* v;    // [R][ldv]
  int ldv;
  const __nv_bfloat16* ab;   // [R][lda]
  int lda, ab_lo;
  const float* neg_exp_a;
  const float* dt_bias;
  float* state;              // [vh][Dv][Dk]
  __nv_bfloat16* out;        // [R][vh][Dv]
  float* ws;                 // per (head, chunk): T' [C][C], P [C][C], gamma [C]
  int R, kh, vh, nchunks;
  int phase_mask;           // debug: bit 0 loads, 1 W/QS mma, 2 U, 3 O, 4 state update (all set normally)
};

__device__ __forceinline__ float* ws_of(const MmaArgs& p, int h, int c) {
  return p.ws + ((size_t)h * p.nchunks + c) * (2 * kC * kC + kC);
}

__device__ __forceinline__ uint32_t ld32(const __nv_bfloat16* p) { return *reinterpret_cast<const uint32_t*>(p); }

// rows [r0, r0 + 64) of the k-head's q and k (FP32, normalised) -> BF16 smem rows (zero past n)
__device__ __forceinline__ void load_qk_bf16(const MmaArgs& p, int r0, int n, int khead, __nv_bfloat16* sq,
                                             __nv_bfloat16* sk, __nv_bfloat16* skt) {
  for (int e = threadIdx.x; e < kC * (kD / 4); e += 256) {
    const int t = e / (kD / 4), c4 = (e % (kD / 4)) * 4;
    float4 qv = make_float4(0.f, 0.f, 0.f, 0.f), kv = qv;
    if (t < n) {
      const float* row = p.qk + (size_t)(r0 + t) * 2 * p.kh * kD;
      qv = *reinterpret_cast<const float4*>(row + (size_t)khead * kD + c4);
      kv = *reinterpret_cast<const float4*>(row + (size_t)(p.kh + khead) * kD + c4);
    }
    if (sq) {
      *reinterpret_cast<uint32_t*>(sq + t * kLdB + c4) = pack_bf16x2(qv.x, qv.y);
      *reinterpret_cast<uint32_t*>(sq + t * kLdB + c4 + 2) = pack_bf16x2(qv.z, qv.w);
    }
    *reinterpret_cast<uint32_t*>(sk + t * kLdB + c4) = pack_bf16x2(kv.x, kv.y);
    *reinterpret_cast<uint32_t*>(sk + t * kLdB + c4 + 2) = pack_bf16x2(kv.z, kv.w);
    if (skt) {
      skt[(c4 + 0) * kLdT + t] = __float2bfloat16_rn(kv.x);
      skt[(c4 + 1) * kLdT + t] = __float2bfloat16_rn(kv.y);
      skt[(c4 + 2) * kLdT + t] = __float2bfloat16_rn(kv.z);
      skt[(c4 + 3) * kLdT + t] = __float2bfloat16_rn(kv.w);
    }
  }
}

// --------------------------------------------------------------------------------------------------- prep
__global__ void __launch_bounds__(256) gdn_mma_prep_kernel(const __grid_constant__ MmaArgs p) {
  extern __shared__ __align__(16) uint8_t smem[];
  __nv_bfloat16* sq = reinterpret_cast<__nv_bfloat16*>(smem);   // [C][kLdB]
  __nv_bfloat16* sk = sq + kC * kLdB;                            // [C][kLdB]
  float* sA = reinterpret_cast<float*>(sk + kC * kLdB);          // [C][C + 1]: A, then T (lower)
  float* sg = sA + kC * (kC + 1);                                // [C]
  float* sb = sg + kC;                                           // [C]
  const int h = blockIdx.x, c = blockIdx.y, tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
  const int khead = h / (p.vh / p.kh);
  const int r0 = c * kC, n = min(kC, p.R - r0);
  pdl_wait();
  load_qk_bf16(p, r0, n, khead, sq, sk, nullptr);
  if (tid < kC) {
    float gl = 0.f, b = 0.f;
    if (tid < n) {
      const __nv_bfloat16* abr = p.ab + (size_t)(r0 + tid) * p.lda;
      float a = bf2f(abr[h]), bb = bf2f(abr[p.vh + h]);
      if (p.ab_lo) { a += bf2f(abr[p.ab_lo + h]); bb += bf2f(abr[p.ab_lo + p.vh + h]); }
      const float xa = a + p.dt_bias[h];
      const float sp = xa > 20.f ? xa : log1pf(expf(xa));
      gl = p.neg_exp_a[h] * sp;
      b = round_bf16(1.f / (1.f + expf(-bb)));
    }
    sg[tid] = gl;
    sb[tid] = b;
  }
  __syncthreads();
  if (warp == 0) {                     // inclusive scan of the log decays (64 = 2 per lane)
    float a0 = sg[2 * lane], a1 = sg[2 * lane + 1];
    float s = a0 + a1;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const float y = __shfl_up_sync(0xffffffffu, s, o);
      if (lane >= o) s += y;
    }
    const float prev = s - (a0 + a1);
    sg[2 * lane] = prev + a0;
    sg[2 * lane + 1] = prev + a0 + a1;
  }
  __syncthreads();
  float* wsT = ws_of(p, h, c);
  float* wsP = wsT + kC * kC;
  // G = K K^T and P0 = Q K^T: 4 x 8 tiles of 16 x 8; warp -> m-tile warp / 2, n-tiles (warp % 2) * 4 + 0..3
  {
    const int mt = warp >> 1;
    float accG[4][4], accP[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) accG[j][e] = accP[j][e] = 0.f;
#pragma unroll
    for (int ks = 0; ks < kD / 16; ++ks) {
      const int k0 = ks * 16 + 2 * tq;
      uint32_t ak[4], aq[4];
      ak[0] = ld32(sk + (mt * 16 + g) * kLdB + k0);
      ak[1] = ld32(sk + (mt * 16 + g + 8) * kLdB + k0);
      ak[2] = ld32(sk + (mt * 16 + g) * kLdB + k0 + 8);
      ak[3] = ld32(sk + (mt * 16 + g + 8) * kLdB + k0 + 8);
      aq[0] = ld32(sq + (mt * 16 + g) * kLdB + k0);
      aq[1] = ld32(sq + (mt * 16 + g + 8) * kLdB + k0);
      aq[2] = ld32(sq + (mt * 16 + g) * kLdB + k0 + 8);
      aq[3] = ld32(sq + (mt * 16 + g + 8) * kLdB + k0 + 8);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int nt = (warp & 1) * 4 + j;
        const uint32_t b0 = ld32(sk + (nt * 8 + g) * kLdB + k0), b1 = ld32(sk + (nt * 8 + g) * kLdB + k0 + 8);
        mma_bf16_16816(accG[j], ak, b0, b1);
        mma_bf16_16816(accP[j], aq, b0, b1);
      }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int nt = (warp & 1) * 4 + j;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int t = mt * 16 + g + (e >= 2 ? 8 : 0), i = nt * 8 + 2 * tq + (e & 1);
        const float dec = (i <= t && t < n) ? expf(sg[t] - sg[i]) : 0.f;
        sA[t * (kC + 1) + i] = i < t ? sb[t] * dec * accG[j][e] : 0.f;
        wsP[t * kC + i] = dec * accP[j][e];
      }
    }
  }
  __syncthreads();
  // T = (I + A)^-1 (unit lower), row by row: T[t][j] = -sum_{j <= i < t} A[t][i] T[i][j], j < t (threads j);
  // computed in place below the diagonal of sA (row t of A is only read while row t is produced)
  for (int t = 1; t < kC; ++t) {
    float s = 0.f;
    if (tid < t) {
      const int j = tid;
      s = -sA[t * (kC + 1) + j];                         // i = j term (T[j][j] = 1)
      for (int i = j + 1; i < t; ++i) s = fmaf(-sA[t * (kC + 1) + i], sA[i * (kC + 1) + j], s);
    }
    __syncthreads();
    if (tid < t) sA[t * (kC + 1) + tid] = s;
    __syncthreads();
  }
  for (int e = tid; e < kC * kC; e += 256) {
    const int t = e / kC, j = e % kC;
    const float tv = j == t ? 1.f : (j < t ? sA[t * (kC + 1) + j] : 0.f);
    wsT[e] = tv * sb[j];                                 // T' = T diag(beta)
  }
  if (tid < kC) wsT[2 * kC * kC + tid] = sg[tid];
}

// --------------------------------------------------------------------------------------------------- scan
__global__ void __launch_bounds__(256) gdn_mma_scan_kernel(const __grid_constant__ MmaArgs p) {
  extern __shared__ __align__(16) uint8_t smem[];
  __nv_bfloat16* sq = reinterpret_cast<__nv_bfloat16*>(smem);   // [C][kLdB] q (bf16)
  __nv_bfloat16* sk = sq + kC * kLdB;                            // [C][kLdB] k
  __nv_bfloat16* skt = sk + kC * kLdB;                           // [D][kLdT] k^T
  __nv_bfloat16* shi = skt + kD * kLdT;                          // [Vs][kLdB] S0 hi
  __nv_bfloat16* slo = shi + kVs * kLdB;                         // [Vs][kLdB] S0 lo
  __nv_bfloat16* uhi = slo + kVs * kLdB;                         // [Vs][kLdT] U'^T hi
  __nv_bfloat16* ulo = uhi + kVs * kLdT;                         // [Vs][kLdT] U'^T lo
  float* sW = reinterpret_cast<float*>(ulo + kVs * kLdT);        // [C][kLdF] W, then U
  float* sQS = sW + kC * kLdF;                                   // [C][kLdF]
  float* sg = sQS + kC * kLdF;                                   // [C]
  const int h = blockIdx.x, vb = blockIdx.y * kVs, tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
  const int khead = h / (p.vh / p.kh);
  // state registers: tiles (m = warp & 1: v rows m*16 + g, +8) x (n = (warp >> 1) * 4 + j: k cols n*8 + 2 tq, +1)
  const int sm = warp & 1, sn0 = (warp >> 1) * 4;
  float* st = p.state + ((size_t)h * kD + vb) * kD;
  pdl_wait();
  float S[4][4];
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e)
      S[j][e] = st[(sm * 16 + g + (e >= 2 ? 8 : 0)) * kD + (sn0 + j) * 8 + 2 * tq + (e & 1)];
  for (int c = 0; c < p.nchunks; ++c) {
    const int r0 = c * kC, n = min(kC, p.R - r0);
    const float* wsT = ws_of(p, h, c);
    const float* wsP = wsT + kC * kC;
    __syncthreads();
    if (p.phase_mask & 1) load_qk_bf16(p, r0, n, khead, sq, sk, skt);
    // S0 -> hi / lo bf16 rows [v][k]
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int vv = sm * 16 + g + (e >= 2 ? 8 : 0), kk = (sn0 + j) * 8 + 2 * tq + (e & 1);
        const __nv_bfloat16 hi = __float2bfloat16_rn(S[j][e]);
        shi[vv * kLdB + kk] = hi;
        slo[vv * kLdB + kk] = __float2bfloat16_rn(S[j][e] - __bfloat162float(hi));
      }
    if (tid < kC) sg[tid] = wsT[2 * kC * kC + tid];
    __syncthreads();
    // W = V - e^gamma (K S0^T), QS = e^gamma (Q S0^T): [64 t x 32 v], warp -> m-tile warp / 2, n-tiles (warp%2)*2+0..1
    if (p.phase_mask & 2) {
      const int mt = warp >> 1;
      float aw[2][4], aq[2][4];
#pragma unroll
      for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) aw[j][e] = aq[j][e] = 0.f;
#pragma unroll
      for (int ks = 0; ks < kD / 16; ++ks) {
        const int k0 = ks * 16 + 2 * tq;
        uint32_t ak[4], a2[4];
        ak[0] = ld32(sk + (mt * 16 + g) * kLdB + k0);
        ak[1] = ld32(sk + (mt * 16 + g + 8) * kLdB + k0);
        ak[2] = ld32(sk + (mt * 16 + g) * kLdB + k0 + 8);
        ak[3] = ld32(sk + (mt * 16 + g + 8) * kLdB + k0 + 8);
        a2[0] = ld32(sq + (mt * 16 + g) * kLdB + k0);
        a2[1] = ld32(sq + (mt * 16 + g + 8) * kLdB + k0);
        a2[2] = ld32(sq + (mt * 16 + g) * kLdB + k0 + 8);
        a2[3] = ld32(sq + (mt * 16 + g + 8) * kLdB + k0 + 8);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int vr = ((warp & 1) * 2 + j) * 8 + g;
          const uint32_t h0 = ld32(shi + vr * kLdB + k0), h1 = ld32(shi + vr * kLdB + k0 + 8);
          const uint32_t l0 = ld32(slo + vr * kLdB + k0), l1 = ld32(slo + vr * kLdB + k0 + 8);
          mma_bf16_16816(aw[j], ak, h0, h1);
          mma_bf16_16816(aw[j], ak, l0, l1);
          mma_bf16_16816(aq[j], a2, h0, h1);
          mma_bf16_16816(aq[j], a2, l0, l1);
        }
      }
#pragma unroll
      for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int t = mt * 16 + g + (e >= 2 ? 8 : 0), vv = ((warp & 1) * 2 + j) * 8 + 2 * tq + (e & 1);
          float w = 0.f, q = 0.f;
          if (t < n) {
            const float eg = expf(sg[t]);
            w = bf2f(p.v[(size_t)(r0 + t) * p.ldv + h * kD + vb + vv]) - eg * aw[j][e];
            q = eg * aq[j][e];
          }
          sW[t * kLdF + vv] = w;
          sQS[t * kLdF + vv] = q;
        }
    }
    __syncthreads();
    // U = T' W (row t = tid / 4, columns (tid % 4) * 8 + 0..7), then U'^T = (e^(gamma_C - gamma_t) U)^T as hi / lo
    const int t = tid >> 2, c0 = (tid & 3) * 8;
    float u[8];
#pragma unroll
    for (int x = 0; x < 8; ++x) u[x] = 0.f;
    if (p.phase_mask & 4) {
      const float* trow = wsT + t * kC;
      for (int i = 0; i <= t; ++i) {
        const float a = __ldg(trow + i);
        const float* w = sW + i * kLdF + c0;
#pragma unroll
        for (int x = 0; x < 8; ++x) u[x] = fmaf(a, w[x], u[x]);
      }
    }
    const float gC = sg[n - 1];
    {
      const float f = t < n ? expf(gC - sg[t]) : 0.f;
#pragma unroll
      for (int x = 0; x < 8; ++x) {
        const float uu = f * u[x];
        const __nv_bfloat16 hi = __float2bfloat16_rn(uu);
        uhi[(c0 + x) * kLdT + t] = hi;
        ulo[(c0 + x) * kLdT + t] = __float2bfloat16_rn(uu - __bfloat162float(hi));
      }
    }
    __syncthreads();
#pragma unroll
    for (int x = 0; x < 8; ++x) sW[t * kLdF + c0 + x] = u[x];     // sW now holds U
    __syncthreads();
    // O = QS + P U
    if ((p.phase_mask & 8) && t < n) {
      float o[8];
#pragma unroll
      for (int x = 0; x < 8; ++x) o[x] = sQS[t * kLdF + c0 + x];
      const float* prow = wsP + t * kC;
      for (int i = 0; i <= t; ++i) {
        const float a = __ldg(prow + i);
        const float* uu = sW + i * kLdF + c0;
#pragma unroll
        for (int x = 0; x < 8; ++x) o[x] = fmaf(a, uu[x], o[x]);
      }
      __nv_bfloat16* dst = p.out + ((size_t)(r0 + t) * p.vh + h) * kD + vb + c0;
#pragma unroll
      for (int x = 0; x < 8; x += 2)
        *reinterpret_cast<uint32_t*>(dst + x) = pack_bf16x2(o[x], o[x + 1]);
    }
    // S <- e^gamma_C S0 + U'^T K: A = U'^T [v][t] (hi, lo), B[t][k] stored as k^T rows [k][t]
    const float eC = expf(gC);
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) S[j][e] *= eC;
#pragma unroll
    for (int ks = 0; ks < kC / 16; ++ks) {
      if (!(p.phase_mask & 16)) break;
      const int t0 = ks * 16 + 2 * tq;
      uint32_t ah[4], al[4];
      ah[0] = ld32(uhi + (sm * 16 + g) * kLdT + t0);
      ah[1] = ld32(uhi + (sm * 16 + g + 8) * kLdT + t0);
      ah[2] = ld32(uhi + (sm * 16 + g) * kLdT + t0 + 8);
      ah[3] = ld32(uhi + (sm * 16 + g + 8) * kLdT + t0 + 8);
      al[0] = ld32(ulo + (sm * 16 + g) * kLdT + t0);
      al[1] = ld32(ulo + (sm * 16 + g + 8) * kLdT + t0);
      al[2] = ld32(ulo + (sm * 16 + g) * kLdT + t0 + 8);
      al[3] = ld32(ulo + (sm * 16 + g + 8) * kLdT + t0 + 8);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int kr = (sn0 + j) * 8 + g;
        const uint32_t b0 = ld32(skt + kr * kLdT + t0), b1 = ld32(skt + kr * kLdT + t0 + 8);
        mma_bf16_16816(S[j], ah, b0, b1);
        mma_bf16_16816(S[j], al, b0, b1);
      }
    }
  }
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e)
      st[(sm * 16 + g + (e >= 2 ? 8 : 0)) * kD + (sn0 + j) * 8 + 2 * tq + (e & 1)] = S[j][e];
}

constexpr size_t kPrepSmem = 2 * kC * kLdB * 2 + (kC * (kC + 1) + 2 * kC) * 4;
constexpr size_t kScanSmem = (2 * kC * kLdB + kD * kLdT + 2 * kVs * kLdB + 2 * kVs * kLdT) * 2 +
                             (2 * kC * kLdF + kC) * 4;
static_assert(kScanSmem <= 101376 && kPrepSmem <= 101376, "sm_120: at most 99 KB of shared memory per block");

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

extern "C" int frt_hy_gdn_recur_mma(const float* qk, const void* v, int ldv, const void* ab, int lda, int ab_lo,
                                    const float* neg_exp_a, const float* dt_bias, float* state, void* out, int R, int kh,
                                    int vh, float* ws, cudaStream_t s, int pdl) {
  if (R < 1 || vh % kh || !ws) return 1;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(gdn_mma_prep_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kPrepSmem);
    cudaFuncSetAttribute(gdn_mma_scan_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kScanSmem);
    attr = true;
  }
  MmaArgs p{qk, (const __nv_bfloat16*)v, ldv, (const __nv_bfloat16*)ab, lda, ab_lo, neg_exp_a, dt_bias, state,
            (__nv_bfloat16*)out, ws, R, kh, vh, (R + kC - 1) / kC,
            getenv("FRT_HY_GDN_PHASES") ? atoi(getenv("FRT_HY_GDN_PHASES")) : 31};
  int rc = rc_of(launch_k(gdn_mma_prep_kernel, dim3(vh, p.nchunks), dim3(256), kPrepSmem, s, pdl, p));
  if (rc) return rc;
  return rc_of(launch_k(gdn_mma_scan_kernel, dim3(vh, kD / kVs), dim3(256), kScanSmem, s, pdl, p));
}
