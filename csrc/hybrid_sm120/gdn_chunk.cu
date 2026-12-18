// SPDX-License-Identifier: Apache-2.0
//
// Gated DeltaNet over long row runs (prefill, COMMIT) in chunks of C = 64 rows: the same recurrence as gdn_recur
// (S <- S * e^g; u = beta (v - S k); S <- S + u k^T; o = S q; FP32 state [vh][Dv][Dk], q / k l2-normalised FP32),
// evaluated chunk-parallel (WY form). With S0 the state entering a chunk, gamma the cumulative log decay inside it:
//   A[t][i] = beta_t e^(gamma_t - gamma_i) (k_t . k_i) (i < t),  T' = (I + A)^-1 diag(beta),
//   P[t][i] = e^(gamma_t - gamma_i) (q_t . k_i) (i <= t),
//   W = V - diag(e^gamma) K S0^T,  U = T' W,  O = diag(e^gamma) Q S0^T + P U,
//   S_C = e^gamma_C S0 + U^T diag(e^(gamma_C - gamma)) K.
// gdn_chunk_prep: one block per (v-head, chunk), all chunks in parallel (T', P, gamma depend on q, k, a, b only).
// gdn_chunk_scan: one block per (v-head, 32 state columns), chunks in order; thread = (column, 16-wide k segment).
// Results equal the sequential recurrence up to FP32 summation order (validated against it).
#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/hybrid_sm120.h"
#include "hybrid_sm120/launch.cuh"

namespace frt_hybrid {
namespace {

constexpr int kC = 64, kD = 128, kLdK = kD + 4;   // padded rows of q / k in shared memory

struct ChunkArgs {
  const float* qk;           // [R][2 kh][128]: q heads then k heads (normalised; q scaled)
  const __nv_bfloat16* v;    // [R][ldv]
  int ldv;
  const __nv_bfloat16* ab;   // [R][lda]: a (vh), b (vh)
  int lda, ab_lo;
  const float* neg_exp_a;    // [vh]
  const float* dt_bias;      // [vh]
  float* state;              // [vh][Dv][Dk]
  __nv_bfloat16* out;        // [R][vh][Dv]
  float* ws;                 // per (head, chunk): T' [C][C], P [C][C], gamma [C]
  int R, kh, vh, nchunks;
};

__device__ __forceinline__ float* ws_T(const ChunkArgs& p, int h, int c) {
  return p.ws + ((size_t)h * p.nchunks + c) * (2 * kC * kC + kC);
}

// ------------------------------------------------------------------------------------------------ prep
__global__ void __launch_bounds__(256) gdn_chunk_prep_kernel(const __grid_constant__ ChunkArgs p) {
  extern __shared__ __align__(16) float sm[];
  float* sk = sm;                       // [C][kLdK]
  float* sq = sk + kC * kLdK;           // [C][kLdK]
  float* sA = sq + kC * kLdK;           // [C][C+1]: A, then T
  float* sg = sA + kC * (kC + 1);       // [C] gamma
  float* sb = sg + kC;                  // [C] beta
  const int h = blockIdx.x, c = blockIdx.y, tid = threadIdx.x;
  const int khead = h / (p.vh / p.kh);
  const int r0 = c * kC, n = min(kC, p.R - r0);
  pdl_wait();
  for (int e = tid; e < kC * (kD / 4); e += 256) {
    const int t = e / (kD / 4), q4 = e % (kD / 4);
    float4 kv = make_float4(0.f, 0.f, 0.f, 0.f), qv = kv;
    if (t < n) {
      const float* row = p.qk + (size_t)(r0 + t) * 2 * p.kh * kD;
      qv = *reinterpret_cast<const float4*>(row + (size_t)khead * kD + q4 * 4);
      kv = *reinterpret_cast<const float4*>(row + (size_t)(p.kh + khead) * kD + q4 * 4);
    }
    *reinterpret_cast<float4*>(sk + t * kLdK + q4 * 4) = kv;
    *reinterpret_cast<float4*>(sq + t * kLdK + q4 * 4) = qv;
  }
  if (tid < kC) {
    float g = 0.f, b = 0.f;
    if (tid < n) {
      const __nv_bfloat16* abr = p.ab + (size_t)(r0 + tid) * p.lda;
      float a = bf2f(abr[h]), bb = bf2f(abr[p.vh + h]);
      if (p.ab_lo) { a += bf2f(abr[p.ab_lo + h]); bb += bf2f(abr[p.ab_lo + p.vh + h]); }
      const float xa = a + p.dt_bias[h];
      const float sp = xa > 20.f ? xa : log1pf(expf(xa));
      g = p.neg_exp_a[h] * sp;                      // log of the row's decay factor
      b = round_bf16(1.f / (1.f + expf(-bb)));
    }
    sg[tid] = g;
    sb[tid] = b;
  }
  __syncthreads();
  if (tid == 0) {                                   // cumulative log decay
    float s = 0.f;
    for (int t = 0; t < kC; ++t) { s += sg[t]; sg[t] = s; }
  }
  __syncthreads();
  float* out = ws_T(p, h, c);
  float* oP = out + kC * kC;
  // A (strictly lower) and P (lower incl. diagonal): 4096 pairs, 16 per thread
  for (int e = tid; e < kC * kC; e += 256) {
    const int t = e / kC, i = e % kC;
    float a = 0.f, pp = 0.f;
    if (i <= t && t < n) {
      const float* kt = sk + t * kLdK;
      const float* ki = sk + i * kLdK;
      const float* qt = sq + t * kLdK;
      float d0 = 0.f, d1 = 0.f, e0 = 0.f, e1 = 0.f;
#pragma unroll 8
      for (int k = 0; k < kD; k += 2) {
        d0 = fmaf(kt[k], ki[k], d0); d1 = fmaf(kt[k + 1], ki[k + 1], d1);
        e0 = fmaf(qt[k], ki[k], e0); e1 = fmaf(qt[k + 1], ki[k + 1], e1);
      }
      const float dec = expf(sg[t] - sg[i]);
      if (i < t) a = sb[t] * dec * (d0 + d1);
      pp = dec * (e0 + e1);
    }
    sA[t * (kC + 1) + i] = a;
    oP[t * kC + i] = pp;
  }
  __syncthreads();
  // T = (I + A)^-1 by forward substitution, one column per thread (64 columns), in place over A's columns:
  // T[t][j] = -sum_{j <= i < t} A[t][i] T[i][j]  (T[j][j] = 1); columns are independent.
  if (tid < kC) {
    const int j = tid;
    float col[kC];
#pragma unroll
    for (int t = 0; t < kC; ++t) col[t] = 0.f;
    col[j] = 1.f;
    for (int t = j + 1; t < kC; ++t) {
      float s = 0.f;
      for (int i = j; i < t; ++i) s = fmaf(sA[t * (kC + 1) + i], col[i], s);
      col[t] = -s;
    }
    for (int t = 0; t < kC; ++t) out[t * kC + j] = col[t] * sb[j];      // T' = T diag(beta)
  }
  if (tid < kC) out[2 * kC * kC + tid] = sg[tid];
}

// ------------------------------------------------------------------------------------------------ scan
constexpr int kCols2 = 32, kLdS = kD + 4, kLdC = kC + 1;

__global__ void __launch_bounds__(256) gdn_chunk_scan_kernel(const __grid_constant__ ChunkArgs p) {
  extern __shared__ __align__(16) float sm[];
  float* sk = sm;                        // [C][kLdK]
  float* sq = sk + kC * kLdK;            // [C][kLdK]
  float* sT = sq + kC * kLdK;            // [C][kLdC]
  float* sP = sT + kC * kLdC;            // [C][kLdC]
  float* sS = sP + kC * kLdC;            // [32][kLdS] S0 slice
  float* sW = sS + kCols2 * kLdS;        // [C][32] W, then U
  float* sQS = sW + kC * kCols2;         // [C][32]
  float* sg = sQS + kC * kCols2;         // [C]
  const int h = blockIdx.x, cb = blockIdx.y, tid = threadIdx.x;
  const int col = tid >> 3, seg = tid & 7;
  const int khead = h / (p.vh / p.kh);
  float* st = p.state + ((size_t)h * kD + cb * kCols2 + col) * kD + seg * 16;
  pdl_wait();
  float S[16];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float4 v = reinterpret_cast<const float4*>(st)[i];
    S[4 * i] = v.x; S[4 * i + 1] = v.y; S[4 * i + 2] = v.z; S[4 * i + 3] = v.w;
  }
  for (int c = 0; c < p.nchunks; ++c) {
    const int r0 = c * kC, n = min(kC, p.R - r0);
    const float* wsT = ws_T(p, h, c);
    __syncthreads();
    for (int e = tid; e < kC * (kD / 4); e += 256) {
      const int t = e / (kD / 4), q4 = e % (kD / 4);
      float4 kv = make_float4(0.f, 0.f, 0.f, 0.f), qv = kv;
      if (t < n) {
        const float* row = p.qk + (size_t)(r0 + t) * 2 * p.kh * kD;
        qv = *reinterpret_cast<const float4*>(row + (size_t)khead * kD + q4 * 4);
        kv = *reinterpret_cast<const float4*>(row + (size_t)(p.kh + khead) * kD + q4 * 4);
      }
      *reinterpret_cast<float4*>(sk + t * kLdK + q4 * 4) = kv;
      *reinterpret_cast<float4*>(sq + t * kLdK + q4 * 4) = qv;
    }
    for (int e = tid; e < kC * kC; e += 256) {
      const int t = e / kC, i = e % kC;
      sT[t * kLdC + i] = wsT[e];
      sP[t * kLdC + i] = wsT[kC * kC + e];
    }
    if (tid < kC) sg[tid] = wsT[2 * kC * kC + tid];
#pragma unroll
    for (int i = 0; i < 16; ++i) sS[col * kLdS + seg * 16 + i] = S[i];
    __syncthreads();
    // W[t][col] = v - e^gamma_t (S0 k_t); QS[t][col] = e^gamma_t (S0 q_t): rows t = seg, seg + 8, ...
    for (int t = seg; t < kC; t += 8) {
      float ks = 0.f, qs = 0.f;
      if (t < n) {
        const float* s0 = sS + col * kLdS;
        const float* kt = sk + t * kLdK;
        const float* qt = sq + t * kLdK;
        float k0 = 0.f, k1 = 0.f, q0 = 0.f, q1 = 0.f;
#pragma unroll 8
        for (int k = 0; k < kD; k += 2) {
          k0 = fmaf(s0[k], kt[k], k0); k1 = fmaf(s0[k + 1], kt[k + 1], k1);
          q0 = fmaf(s0[k], qt[k], q0); q1 = fmaf(s0[k + 1], qt[k + 1], q1);
        }
        const float eg = expf(sg[t]);
        const float vv = bf2f(p.v[(size_t)(r0 + t) * p.ldv + h * kD + cb * kCols2 + col]);
        ks = vv - eg * (k0 + k1);
        qs = eg * (q0 + q1);
      }
      sW[t * kCols2 + col] = ks;
      sQS[t * kCols2 + col] = qs;
    }
    __syncthreads();
    // U = T' W (rows t of this thread), then O = QS + P U
    float u[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int t = seg + 8 * j;
      float s = 0.f;
      for (int i = 0; i <= t; ++i) s = fmaf(sT[t * kLdC + i], sW[i * kCols2 + col], s);
      u[j] = s;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; ++j) sW[(seg + 8 * j) * kCols2 + col] = u[j];     // sW now holds U
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int t = seg + 8 * j;
      if (t >= n) continue;
      float s = sQS[t * kCols2 + col];
      for (int i = 0; i <= t; ++i) s = fmaf(sP[t * kLdC + i], sW[i * kCols2 + col], s);
      p.out[((size_t)(r0 + t) * p.vh + h) * kD + cb * kCols2 + col] = __float2bfloat16_rn(s);
    }
    // S <- e^gamma_C S0 + sum_t e^(gamma_C - gamma_t) U[t] k_t
    const float gC = sg[n - 1];
    const float eC = expf(gC);
#pragma unroll
    for (int i = 0; i < 16; ++i) S[i] *= eC;
    for (int t = 0; t < n; ++t) {
      const float w = expf(gC - sg[t]) * sW[t * kCols2 + col];
      const float* kt = sk + t * kLdK + seg * 16;
#pragma unroll
      for (int i = 0; i < 16; ++i) S[i] = fmaf(w, kt[i], S[i]);
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i)
    reinterpret_cast<float4*>(st)[i] = make_float4(S[4 * i], S[4 * i + 1], S[4 * i + 2], S[4 * i + 3]);
}

constexpr size_t kPrepSmem = (2 * kC * kLdK + kC * (kC + 1) + 2 * kC) * sizeof(float);
constexpr size_t kScanSmem = (2 * kC * kLdK + 2 * kC * kLdC + kCols2 * kLdS + 2 * kC * kCols2 + kC) * sizeof(float);

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

extern "C" size_t frt_hy_gdn_chunk_ws_bytes(int R, int vh) {
  const int nch = (R + kC - 1) / kC;
  return (size_t)vh * nch * (2 * kC * kC + kC) * sizeof(float);
}

extern "C" int frt_hy_gdn_recur_chunked(const float* qk, const void* v, int ldv, const void* ab, int lda, int ab_lo,
                                        const float* neg_exp_a, const float* dt_bias, float* state, void* out, int R,
                                        int kh, int vh, float* ws, cudaStream_t s, int pdl) {
  if (R < 1 || vh % kh || !ws) return 1;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(gdn_chunk_prep_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kPrepSmem);
    cudaFuncSetAttribute(gdn_chunk_scan_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kScanSmem);
    attr = true;
  }
  ChunkArgs p{qk, (const __nv_bfloat16*)v, ldv, (const __nv_bfloat16*)ab, lda, ab_lo, neg_exp_a, dt_bias, state,
              (__nv_bfloat16*)out, ws, R, kh, vh, (R + kC - 1) / kC};
  int rc = rc_of(launch_k(gdn_chunk_prep_kernel, dim3(vh, p.nchunks), dim3(256), kPrepSmem, s, pdl, p));
  if (rc) return rc;
  return rc_of(launch_k(gdn_chunk_scan_kernel, dim3(vh, kD / kCols2), dim3(256), kScanSmem, s, pdl, p));
}
