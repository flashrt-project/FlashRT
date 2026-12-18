// SPDX-License-Identifier: Apache-2.0
//
// Chunked gated delta rule for long rows (prefill, COMMIT): the recurrence of gdn.cu
//   S <- S * d_t;  u_t = (v_t - S k_t) * beta_t;  S <- S + u_t k_t^T;  o_t = S q_t     (S: [Dv][Dk], FP32)
// over chunks of C = 16 rows. With G_i = sum_{j<=i} log d_j inside a chunk and S0 its starting state:
//   A[i][j] = beta_i e^{G_i - G_j} (k_i . k_j)  (j < i),   T = (I + A)^-1
//   W = T diag(beta e^G) K,  U' = T diag(beta) V        (independent of S0: every chunk in parallel)
//   U = U' - W S0^T                                     (the u_t of the chunk's rows)
//   O = diag(e^G) Q S0^T + M U = Q' S0^T + M U',  M[i][j] = e^{G_i - G_j} (q_i . k_j)  (j <= i),
//       Q' = diag(e^G) Q - M W
//   S_C = e^{G_C} S0 + U^T diag(e^{G_C - G}) K
// gdn_chunk_prep: block per (k-head, chunk), FP32: K K^T and Q K^T (shared by the k-head's value heads), then per
//   value head the decays, A, M, T (16 columns of forward substitution), and the products
//   W = T diag(beta e^G) K,  Q' = diag(e^G) Q - M T diag(beta e^G) K,  Tb = T diag(beta),  MT = M T diag(beta).
//   W, Q', K^T, Tb, MT go out in FP16 (operands of the state kernel).
// gdn_chunk_state: a warp owns 16 value columns x 128 keys of one head's state, in FP32 accumulators, chunks in
//   order on FP16 mma (FP32 accumulation; FP16 keeps the 10 mantissa bits of TF32 at twice the k per instruction).
//   S W^T and S Q'^T take S straight from the accumulators (the m16n8 accumulator pair is the m16n8k16 A
//   fragment); U' = Tb V and M U' = MT V take V (bf16, exact in FP16) from global memory; U = U' - S W^T comes out
//   in the layout of the A fragment of the update U^T diag(tail) K. Nothing is exchanged between warps; W, Q', K,
//   Tb, MT are shared by the block's warps through a 3-stage cp.async ring.
// FP16 operand layouts: inside every 16 keys of W / Q', every 16 rows of K^T and every row of Tb / MT the order
//   is 2l, 2l+1, 2l+8, 2l+9 (l = 0..3), so one 8-byte shared load is a thread's B fragment.
// Rows past R are padding: zero q / k / v, decay 1, beta 0 (no effect on the state). The arithmetic differs from
// the row recurrence by rounding; decode and verification keep the row recurrence.
#include <cuda_fp16.h>

#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/hybrid_sm120.h"
#include "hybrid_sm120/launch.cuh"

namespace frt_hybrid {
namespace {

constexpr int kC = 16;     // rows per chunk
constexpr int kD = 128;    // key / value head dim
constexpr int kMaxG = 4;   // value heads per key head (at most)
#ifndef FRT_HY_GDN_STATE_WARPS
#define FRT_HY_GDN_STATE_WARPS 4
#endif
constexpr int kNW = FRT_HY_GDN_STATE_WARPS;   // warps per state block (16 value columns each)
constexpr int kBV = 16 * kNW;
constexpr int kTl = 20;    // floats per tail record (16-byte multiple)

struct Chunk {
  const float* qk;            // [R][2 kh][Dk]: q heads then k heads (l2-normalised, q scaled)
  const __nv_bfloat16* v;     // [R][ldv]
  int ldv;
  const __nv_bfloat16* ab;    // [R][lda]: a (vh), b (vh)
  int lda, ab_lo;
  const float* neg_exp_a;     // [vh]
  const float* dt_bias;       // [vh]
  float* state;               // [vh][Dv][Dk]
  __nv_bfloat16* out;         // [R][vh][Dv]
  int R, kh, vh, nch;
  __half* Wh;                 // [vh][nch][C][Dk]  (keys permuted)
  __half* Qh;                 // [vh][nch][C][Dk]  Q' (keys permuted)
  __half* Kt;                 // [kh][nch][Dk][C]  (rows permuted)
  __nv_bfloat16* Tb;          // [vh][nch][2][C][C]   T diag(beta): bf16 value, bf16 remainder (columns permuted)
  __nv_bfloat16* MT;          // [vh][nch][2][C][C]   M T diag(beta): the same
  float* tail;                // [vh][nch][kTl]: e^{G_C - G_i} (C), e^{G_C}, padding
};

__device__ __forceinline__ int perm16(int r) { return r < 8 ? ((r >> 1) << 2) + (r & 1) : (((r - 8) >> 1) << 2) + 2 + (r & 1); }
__device__ __forceinline__ int permk(int k) { return (k & ~15) + perm16(k & 15); }

// Per value head (all of the k-head's heads at once): A, M, T, T diag(beta e^G), M T diag(beta e^G).
struct HeadMats {
  float A[kC][kC + 1], M[kC][kC + 1], T[kC][kC + 1], Tw[kC][kC + 1], MTw[kC][kC + 1];
};

__global__ void __launch_bounds__(256) gdn_chunk_prep_kernel(const __grid_constant__ Chunk p) {
  constexpr int kLk = kD + 4;   // 16-byte rows; column reads (4j + col) and row float4 reads conflict-free
  __shared__ __align__(16) float Ks[kC][kLk];
  __shared__ __align__(16) float Qs[kC][kLk];
  __shared__ float KK[kC][kC + 1], QK[kC][kC + 1];
  __shared__ float Gs[kMaxG][kC], Bs[kMaxG][kC], Es[kMaxG][kC];
  __shared__ HeadMats hm[kMaxG];
  const int khead = blockIdx.x, ch = blockIdx.y, tid = threadIdx.x;
  const int r0 = ch * kC, L = min(kC, p.R - r0);
  const int G = p.vh / p.kh;
  pdl_wait();
  for (int c = tid; c < kC * kD / 4; c += 256) {
    const int i = c / (kD / 4), k = (c % (kD / 4)) * 4;
    float4 qv = make_float4(0.f, 0.f, 0.f, 0.f), kv = qv;
    if (i < L) {
      const float* row = p.qk + (size_t)(r0 + i) * 2 * p.kh * kD;
      qv = *reinterpret_cast<const float4*>(row + (size_t)khead * kD + k);
      kv = *reinterpret_cast<const float4*>(row + (size_t)(p.kh + khead) * kD + k);
    }
    *reinterpret_cast<float4*>(&Qs[i][k]) = qv;
    *reinterpret_cast<float4*>(&Ks[i][k]) = kv;
  }
  if (tid < kMaxG * kC) {   // decays, beta, inclusive prefix of the log decays per value head (16-lane segments)
    const int gi = tid / kC, i = tid % kC;
    float g = 0.f, b = 0.f;
    if (gi < G && i < L) {
      const int h = khead * G + gi;
      const __nv_bfloat16* abr = p.ab + (size_t)(r0 + i) * p.lda;
      float a = bf2f(abr[h]), bb = bf2f(abr[p.vh + h]);
      if (p.ab_lo) {
        a += bf2f(abr[p.ab_lo + h]);
        bb += bf2f(abr[p.ab_lo + p.vh + h]);
      }
      const float xa = a + p.dt_bias[h];
      const float sp = xa > 20.f ? xa : log1pf(expf(xa));
      g = p.neg_exp_a[h] * sp;
      b = round_bf16(1.f / (1.f + expf(-bb)));
    }
#pragma unroll
    for (int o = 1; o < kC; o <<= 1) {
      const float y = __shfl_up_sync(0xffffffffu, g, o, kC);
      if (i >= o) g += y;
    }
    Gs[gi][i] = g;
    Bs[gi][i] = b;
    Es[gi][i] = expf(g);
  }
  __syncthreads();
  const int ti = tid / kC, tj = tid % kC;
  {   // K K^T and Q K^T, 4 keys per shared load
    float a0 = 0.f, a1 = 0.f, b0 = 0.f, b1 = 0.f;
#pragma unroll 4
    for (int k = 0; k < kD; k += 4) {
      const float4 ki = *reinterpret_cast<const float4*>(&Ks[ti][k]);
      const float4 kj = *reinterpret_cast<const float4*>(&Ks[tj][k]);
      const float4 qi = *reinterpret_cast<const float4*>(&Qs[ti][k]);
      a0 = fmaf(ki.x, kj.x, a0); a1 = fmaf(ki.y, kj.y, a1); a0 = fmaf(ki.z, kj.z, a0); a1 = fmaf(ki.w, kj.w, a1);
      b0 = fmaf(qi.x, kj.x, b0); b1 = fmaf(qi.y, kj.y, b1); b0 = fmaf(qi.z, kj.z, b0); b1 = fmaf(qi.w, kj.w, b1);
    }
    KK[ti][tj] = a0 + a1;
    QK[ti][tj] = b0 + b1;
  }
  const bool wcol = tid < kD;
  const int col = wcol ? tid : tid - kD;
  if (wcol) {   // K^T in FP16, rows permuted: one 32-byte row per key
    __half2 kt[kC / 2];
#pragma unroll
    for (int q = 0; q < kC / 2; ++q) {   // storage pair q: rows 2l, 2l+1 (q = 2l) or 2l+8, 2l+9 (q = 2l+1)
      const int ra = 2 * (q >> 1) + ((q & 1) ? 8 : 0);
      kt[q] = __floats2half2_rn(Ks[ra][col], Ks[ra + 1][col]);
    }
    uint4* dst = reinterpret_cast<uint4*>(p.Kt + (((size_t)khead * p.nch + ch) * kD + col) * kC);
    dst[0] = *reinterpret_cast<uint4*>(&kt[0]);
    dst[1] = *reinterpret_cast<uint4*>(&kt[4]);
  }
  __syncthreads();
  for (int gi = 0; gi < G; ++gi) {   // A, M; tails
    const float* Gg = Gs[gi];
    const float d = tj <= ti ? expf(Gg[ti] - Gg[tj]) : 0.f;
    hm[gi].A[ti][tj] = tj < ti ? Bs[gi][ti] * d * KK[ti][tj] : 0.f;
    hm[gi].M[ti][tj] = d * QK[ti][tj];
  }
  if (tid < G * (kC + 1)) {
    const int gi = tid / (kC + 1), i = tid % (kC + 1);   // (the record's padding is never read)
    const size_t hc = (size_t)(khead * G + gi) * p.nch + ch;
    p.tail[hc * kTl + i] = i < kC ? expf(Gs[gi][kC - 1] - Gs[gi][i]) : Es[gi][kC - 1];
  }
  __syncthreads();
  if (tid < G * kC) {   // column c of T = (I + A)^-1 for head gi
    const int gi = tid / kC, c = tid % kC;
    float(*A)[kC + 1] = hm[gi].A;
    float x[kC];
#pragma unroll
    for (int i = 0; i < kC; ++i) {
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int j = 0; j < i; ++j) {
        if (j & 1) s1 = fmaf(A[i][j], x[j], s1);
        else s0 = fmaf(A[i][j], x[j], s0);
      }
      x[i] = (i == c ? 1.f : 0.f) - (s0 + s1);
    }
#pragma unroll
    for (int i = 0; i < kC; ++i) hm[gi].T[i][c] = x[i];
  }
  __syncthreads();
  for (int gi = 0; gi < G; ++gi) {   // Tb, Tw = T diag(beta e^G), M T (lower triangular: m from tj to ti)
    HeadMats& H = hm[gi];
    const size_t hc = (size_t)(khead * G + gi) * p.nch + ch;
    const float t = H.T[ti][tj];
    float mt = 0.f;
    for (int m = tj; m <= ti; ++m) mt = fmaf(H.M[ti][m], H.T[m][tj], mt);
    const float bj = Bs[gi][tj], we = bj * Es[gi][tj];
    H.Tw[ti][tj] = t * we;
    H.MTw[ti][tj] = mt * we;
    const size_t o = (hc * 2 * kC + ti) * kC + perm16(tj);
    const float tb = t * bj, mb = mt * bj;
    const __nv_bfloat16 tbh = __float2bfloat16_rn(tb), mbh = __float2bfloat16_rn(mb);
    p.Tb[o] = tbh;
    p.Tb[o + kC * kC] = __float2bfloat16_rn(tb - __bfloat162float(tbh));
    p.MT[o] = mbh;
    p.MT[o + kC * kC] = __float2bfloat16_rn(mb - __bfloat162float(mbh));
  }
  __syncthreads();
  {   // W = Tw K (threads < 128), Q' = diag(e^G) Q - MTw K (threads >= 128); column col, every head
    float kc[kC], qc[kC];
#pragma unroll
    for (int j = 0; j < kC; ++j) {
      kc[j] = Ks[j][col];
      qc[j] = wcol ? 0.f : Qs[j][col];
    }
    for (int gi = 0; gi < G; ++gi) {
      const size_t hc = (size_t)(khead * G + gi) * p.nch + ch;
      const float(*C)[kC + 1] = wcol ? hm[gi].Tw : hm[gi].MTw;
      __half* dst = (wcol ? p.Wh : p.Qh) + hc * kC * kD + permk(col);
#pragma unroll
      for (int i = 0; i < kC; ++i) {
        float s0 = 0.f, s1 = 0.f;
#pragma unroll
        for (int j = 0; j <= i; ++j) {
          if (j & 1) s1 = fmaf(C[i][j], kc[j], s1);
          else s0 = fmaf(C[i][j], kc[j], s0);
        }
        dst[i * kD] = __float2half_rn(wcol ? s0 + s1 : Es[gi][i] * qc[i] - (s0 + s1));
      }
    }
  }
}

__device__ __forceinline__ uint32_t h2(float lo, float hi) {
  const __half2 v = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ void mma_f16(float c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                        uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_bf16(float c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Shared ring, kStages x one chunk (bytes): W [C][kLdW] and Q' [C][kLdW] FP16 (row stride 144: 8-byte loads
// conflict-free), K^T [Dk][C] FP16, Tb / MT (value, remainder) [C][C] bf16, V [C][kLdV] bf16 (this block's
// columns; row stride kBV + 8: ldmatrix conflict-free), tail [kTl] FP32.
constexpr int kLdW = 144, kLdV = kBV + 8;
constexpr int kStages = 3;
constexpr int kOffQ = kC * kLdW * 2, kOffK = 2 * kOffQ, kOffT = kOffK + kD * kC * 2, kOffV = kOffT + 4 * kC * kC * 2,
              kOffTl = kOffV + kC * kLdV * 2, kStageB = kOffTl + kTl * 4;
static_assert(kStageB % 16 == 0 && kOffV % 16 == 0 && kOffTl % 16 == 0, "16-byte pieces");
constexpr size_t kStateSmem = (size_t)kStages * kStageB;

__device__ __forceinline__ void ldsm_x4_trans(uint32_t r[4], const void* p) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

__global__ void __launch_bounds__(32 * kNW, 1) gdn_chunk_state_kernel(const __grid_constant__ Chunk p) {
  extern __shared__ __align__(16) unsigned char smb[];
  const int h = blockIdx.x, cb = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, l = lane & 3;
  const int khead = h / (p.vh / p.kh);
  const int c0 = cb * kBV + warp * 16 + g;   // this thread's value columns c0, c0 + 8
  auto load = [&](int ch) {
    unsigned char* st = smb + (ch % kStages) * kStageB;
    const size_t hc = (size_t)h * p.nch + ch;
    const __half* W = p.Wh + hc * kC * kD;
    const __half* Q = p.Qh + hc * kC * kD;
    const __half* K = p.Kt + ((size_t)khead * p.nch + ch) * kD * kC;
    __half* Ws = reinterpret_cast<__half*>(st);
    __half* Qs = reinterpret_cast<__half*>(st + kOffQ);
    __half* Ks = reinterpret_cast<__half*>(st + kOffK);
    for (int c = tid; c < kC * kD / 8; c += 32 * kNW) {   // 16-byte pieces
      const int i = c / (kD / 8), q8 = (c % (kD / 8)) * 8;
      cp_async16(Ws + i * kLdW + q8, W + i * kD + q8);
      cp_async16(Qs + i * kLdW + q8, Q + i * kD + q8);
      cp_async16(Ks + c * 8, K + c * 8);
    }
    __nv_bfloat16* Ts = reinterpret_cast<__nv_bfloat16*>(st + kOffT);
    for (int c = tid; c < 4 * kC * kC / 8; c += 32 * kNW)
      cp_async16(Ts + c * 8, (c < 2 * kC * kC / 8 ? p.Tb + hc * 2 * kC * kC + c * 8
                                                  : p.MT + hc * 2 * kC * kC + (c - 2 * kC * kC / 8) * 8));
    __nv_bfloat16* Vs = reinterpret_cast<__nv_bfloat16*>(st + kOffV);
    const int r0 = ch * kC;
    for (int c = tid; c < kC * kBV / 8; c += 32 * kNW) {
      const int i = c / (kBV / 8), q8 = (c % (kBV / 8)) * 8;
      if (r0 + i < p.R) cp_async16(Vs + i * kLdV + q8, p.v + (size_t)(r0 + i) * p.ldv + h * kD + cb * kBV + q8);
      else *reinterpret_cast<uint4*>(Vs + i * kLdV + q8) = make_uint4(0, 0, 0, 0);
    }
    if (tid < kTl / 4) cp_async16(st + kOffTl + tid * 16, p.tail + hc * kTl + tid * 4);
    cp_async_commit();
  };
  pdl_wait();
  load(0);
  if (p.nch > 1) load(1);
  // S tiles: acc[t] = columns c0 / c0+8 x keys 8t + 2l, +1
  float* st = p.state + ((size_t)h * kD + c0) * kD;
  float acc[16][4];
#pragma unroll
  for (int t = 0; t < 16; ++t) {
    const float2 a = *reinterpret_cast<const float2*>(st + 8 * t + 2 * l);
    const float2 b = *reinterpret_cast<const float2*>(st + 8 * kD + 8 * t + 2 * l);
    acc[t][0] = a.x; acc[t][1] = a.y; acc[t][2] = b.x; acc[t][3] = b.y;
  }
  // ldmatrix (trans) lane address: matrix j = lane / 8 (V rows (j >> 1) * 8 .., columns (j & 1) * 8 ..)
  const int lm_row = ((lane >> 4) & 1) * 8 + (lane & 7), lm_col = warp * 16 + ((lane >> 3) & 1) * 8;
  for (int ch = 0; ch < p.nch; ++ch) {
    if (ch + 1 < p.nch) cp_async_wait<1>();
    else cp_async_wait<0>();
    __syncthreads();
    if (ch + 2 < p.nch) load(ch + 2);
    const unsigned char* sb = smb + (ch % kStages) * kStageB;
    const __half* Ws = reinterpret_cast<const __half*>(sb);
    const __half* Qs = reinterpret_cast<const __half*>(sb + kOffQ);
    const __half* Ks = reinterpret_cast<const __half*>(sb + kOffK);
    const __nv_bfloat16* Ts = reinterpret_cast<const __nv_bfloat16*>(sb + kOffT);
    const float* tlp = reinterpret_cast<const float*>(sb + kOffTl);
    // U'^T = V^T Tb^T, (M U')^T = V^T MT^T on bf16 mma: M = 16 columns, N = 2 x 8 rows, K = 16 rows; V is exact
    //   in bf16, Tb and MT are value + remainder
    uint32_t va[4];
    ldsm_x4_trans(va, sb + kOffV + (lm_row * kLdV + lm_col) * 2);
    float pu[2][4] = {}, po[2][4] = {};
#pragma unroll
    for (int rt = 0; rt < 2; ++rt)
#pragma unroll
      for (int part = 0; part < 2; ++part) {
        const uint2 tb = *reinterpret_cast<const uint2*>(Ts + part * kC * kC + (rt * 8 + g) * kC + 4 * l);
        const uint2 mt = *reinterpret_cast<const uint2*>(Ts + (2 + part) * kC * kC + (rt * 8 + g) * kC + 4 * l);
        mma_bf16(pu[rt], va[0], va[1], va[2], va[3], tb.x, tb.y);
        mma_bf16(po[rt], va[0], va[1], va[2], va[3], mt.x, mt.y);
      }
    float tl[5];
    tl[0] = tlp[2 * l];
    tl[1] = tlp[2 * l + 1];
    tl[2] = tlp[2 * l + 8];
    tl[3] = tlp[2 * l + 9];
    tl[4] = tlp[kC];
    // (S W^T)^T, (S Q'^T)^T: M = 16 columns, N = 2 x 8 rows, K = 128 keys
    float pw[2][4] = {}, pq[2][4] = {};
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      const uint32_t a0 = h2(acc[2 * t][0], acc[2 * t][1]), a1 = h2(acc[2 * t][2], acc[2 * t][3]);
      const uint32_t a2 = h2(acc[2 * t + 1][0], acc[2 * t + 1][1]), a3 = h2(acc[2 * t + 1][2], acc[2 * t + 1][3]);
#pragma unroll
      for (int rt = 0; rt < 2; ++rt) {
        const uint2 w = *reinterpret_cast<const uint2*>(Ws + (rt * 8 + g) * kLdW + 16 * t + 4 * l);
        const uint2 q = *reinterpret_cast<const uint2*>(Qs + (rt * 8 + g) * kLdW + 16 * t + 4 * l);
        mma_f16(pw[rt], a0, a1, a2, a3, w.x, w.y);
        mma_f16(pq[rt], a0, a1, a2, a3, q.x, q.y);
      }
    }
    // u = U' - S W^T, o = Q' S^T + M U'   (pw[rt][e]: column c0 + (e >> 1) * 8, row rt * 8 + 2l + (e & 1))
    const int r0 = ch * kC;
    float un[8];
#pragma unroll
    for (int rt = 0; rt < 2; ++rt)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        un[rt * 4 + e] = pu[rt][e] - pw[rt][e];
        const float o = pq[rt][e] + po[rt][e];
        const int row = r0 + rt * 8 + 2 * l + (e & 1);
        if (row < p.R) p.out[((size_t)row * p.vh + h) * kD + c0 + (e >> 1) * 8] = __float2bfloat16_rn(o);
      }
    // S <- e^{G_C} S + (u . tail)^T K: A = (u . tail)^T [column][row], B = K^T [key][row]
    const float gC = tl[4];
    const uint32_t a0 = h2(un[0] * tl[0], un[1] * tl[1]), a1 = h2(un[2] * tl[0], un[3] * tl[1]);
    const uint32_t a2 = h2(un[4] * tl[2], un[5] * tl[3]), a3 = h2(un[6] * tl[2], un[7] * tl[3]);
#pragma unroll
    for (int t = 0; t < 16; ++t) {
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[t][e] *= gC;
      const uint2 k = *reinterpret_cast<const uint2*>(Ks + (8 * t + g) * kC + 4 * l);
      mma_f16(acc[t], a0, a1, a2, a3, k.x, k.y);
    }
  }
#pragma unroll
  for (int t = 0; t < 16; ++t) {
    *reinterpret_cast<float2*>(st + 8 * t + 2 * l) = make_float2(acc[t][0], acc[t][1]);
    *reinterpret_cast<float2*>(st + 8 * kD + 8 * t + 2 * l) = make_float2(acc[t][2], acc[t][3]);
  }
}

size_t chunk_scratch(int R, int kh, int vh) {   // floats
  const size_t nch = (R + kC - 1) / kC;
  const size_t per = (size_t)vh * nch;
  const size_t halves = per * (2 * kC * kD + 4 * kC * kC) + (size_t)kh * nch * kD * kC;
  return per * kTl + halves / 2 + 64;
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

extern "C" long long frt_hy_gdn_chunked_scratch(int R, int kh, int vh) { return (long long)chunk_scratch(R, kh, vh); }

extern "C" int frt_hy_gdn_chunked(const float* qk, const void* v, int ldv, const void* ab, int lda, int ab_lo,
                                  const float* neg_exp_a, const float* dt_bias, float* state, void* out, int R, int kh,
                                  int vh, float* scratch, long long scratch_floats, cudaStream_t s, int pdl) {
  if (R < 1 || vh % kh || vh / kh > kMaxG || kD % kBV || ldv % 8 || (reinterpret_cast<uintptr_t>(v) & 15) ||
      (reinterpret_cast<uintptr_t>(scratch) & 15))
    return 1;
  if ((long long)chunk_scratch(R, kh, vh) > scratch_floats) return 2;
  const int nch = (R + kC - 1) / kC;
  const size_t per = (size_t)vh * nch;
  Chunk p{qk, (const __nv_bfloat16*)v, ldv, (const __nv_bfloat16*)ab, lda, ab_lo, neg_exp_a, dt_bias, state,
          (__nv_bfloat16*)out, R, kh, vh, nch, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
  // tail (FP32) first, then the FP16 blocks (16-byte aligned throughout)
  p.tail = scratch;
  p.Wh = reinterpret_cast<__half*>(p.tail + per * kTl);
  p.Qh = p.Wh + per * kC * kD;
  p.Tb = reinterpret_cast<__nv_bfloat16*>(p.Qh + per * kC * kD);
  p.MT = p.Tb + per * 2 * kC * kC;
  p.Kt = reinterpret_cast<__half*>(p.MT + per * 2 * kC * kC);
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(gdn_chunk_state_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kStateSmem);
    attr = true;
  }
  int rc = rc_of(launch_k(gdn_chunk_prep_kernel, dim3(kh, nch), dim3(256), 0, s, pdl, p));
  if (rc) return rc;
  return rc_of(launch_k(gdn_chunk_state_kernel, dim3(vh, kD / kBV), dim3(32 * kNW), kStateSmem, s, pdl, p));
}
