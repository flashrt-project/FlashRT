// SPDX-License-Identifier: Apache-2.0
//
// Gated DeltaNet (Qwen3.5 linear attention) over R rows of one sequence.
//
// gdn_conv: causal depthwise convolution (kernel 4) + SiLU over the q / k / v channels, every (row, channel) in
//   parallel; q / k leave l2-normalised in FP32. The conv state holds the last 3 inputs (oldest first). Modes:
//   COMMIT (rows become part of the state), PEEK (state unchanged: verification rows), FOLD (state only: fold the
//   first *n rows of x).
// gdn_recur: the recurrence S <- S*exp(g); delta = (v - S^T k) * beta; S <- S + k delta^T; o = S^T q with q, k
//   l2-normalised (FP32) and q scaled by 1/sqrt(Dk). The state is FP32 [heads][Dv][Dk] (v-major: one thread
//   reads its column's k-segment contiguously). Block per (v-head, 16 columns); 128 threads: column c = tid / 8,
//   k-segment (tid % 8) * 16. Modes as above: COMMIT writes the final state, PEEK writes outputs only, FOLD the
//   state only for *n rows.
// The same arithmetic serves prefill, decode and verification, so a verification followed by a FOLD of the
// accepted rows leaves exactly the state that committing those rows would have left.
#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/hybrid_sm120.h"
#include "hybrid_sm120/launch.cuh"

namespace frt_hybrid {
namespace {

constexpr int kDk = 128, kDv = 128, kCols = 16, kChunk = 8;

// Outputs: block per (row, group of 128 channels), 64 threads x 2 channels, fully parallel; reads the state for
// rows < 3, never writes it. Groups 0 .. kh-1 are q heads, kh .. 2kh-1 k heads: their conv outputs (BF16, as the
// reference) are l2-normalised in FP32 (q also scaled by 1/sqrt(Dk)) and written as FP32 qk[r][group][128].
// The remaining groups are v: BF16 to v_out[r][..].
__global__ void __launch_bounds__(64) gdn_conv_kernel(const __nv_bfloat16* __restrict__ x, int ldx,
                                                      const __nv_bfloat16* __restrict__ w,  // [C][4]
                                                      const __nv_bfloat16* __restrict__ state,  // [3][C]
                                                      float* __restrict__ qk, __nv_bfloat16* __restrict__ vout,
                                                      int ldv, int C, int kh) {
  __shared__ float red[2];
  const int grp = blockIdx.x, r = blockIdx.y;
  const int c = grp * 128 + threadIdx.x * 2;
  float wv[2][4];
#pragma unroll
  for (int j = 0; j < 2; ++j)
#pragma unroll
    for (int i = 0; i < 4; ++i) wv[j][i] = bf2f(w[(c + j) * 4 + i]);
  pdl_wait();
  float s[4][2];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int rr = r - 3 + i;
    const __nv_bfloat162 v = rr >= 0 ? *reinterpret_cast<const __nv_bfloat162*>(x + (size_t)rr * ldx + c)
                                     : *reinterpret_cast<const __nv_bfloat162*>(state + (size_t)(3 + rr) * C + c);
    s[i][0] = __low2float(v);
    s[i][1] = __high2float(v);
  }
  float o[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    float acc = wv[j][0] * s[0][j];
    acc = fmaf(wv[j][1], s[1][j], acc);
    acc = fmaf(wv[j][2], s[2][j], acc);
    acc = fmaf(wv[j][3], s[3][j], acc);
    acc = round_bf16(acc);
    o[j] = round_bf16(acc / (1.f + expf(-acc)));
  }
  if (grp < 2 * kh) {
    float ss = warp_sum(o[0] * o[0] + o[1] * o[1]);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    const float inv = rsqrtf(red[0] + red[1] + 1e-6f) * (grp < kh ? rsqrtf(128.f) : 1.f);
    *reinterpret_cast<float2*>(qk + ((size_t)r * 2 * kh + grp) * 128 + threadIdx.x * 2) =
        make_float2(o[0] * inv, o[1] * inv);
  } else {
    *reinterpret_cast<__nv_bfloat162*>(vout + (size_t)r * ldv + (c - 2 * kh * 128)) = __floats2bfloat162_rn(o[0], o[1]);
  }
}

// Long runs (prefill): warp per (group, RW consecutive rows); the 4-row window slides in registers, so each input
// row is read once per warp (RW + 3 loads for RW rows instead of 4 RW). Lane l holds channels 2l, 2l+1 (first
// half of the group) and 64 + 2l, 64 + 2l + 1 (second half); the half sums reduce exactly as gdn_conv_kernel's two
// warps (butterfly per half, then half0 + half1), so every output is bitwise gdn_conv_kernel's. q / k are written
// as QK (FP32, or BF16 rounded from the same FP32 value for consumers that round to BF16 on load).
template <int RW, typename QK>
__global__ void __launch_bounds__(128) gdn_conv_run_kernel(const __nv_bfloat16* __restrict__ x, int ldx,
                                                           const __nv_bfloat16* __restrict__ w,
                                                           const __nv_bfloat16* __restrict__ state,
                                                           QK* __restrict__ qk, __nv_bfloat16* __restrict__ vout,
                                                           int ldv, int R, int C, int kh) {
  const int grp = blockIdx.x, lane = threadIdx.x & 31;
  const int r0 = (blockIdx.y * 4 + (threadIdx.x >> 5)) * RW;
  const int ca = grp * 128 + lane * 2, cb = ca + 64;
  float wv[4][4];  // [channel ca, ca+1, cb, cb+1][tap]
  {
    const uint4 ua = *reinterpret_cast<const uint4*>(w + (size_t)ca * 4);
    const uint4 ub = *reinterpret_cast<const uint4*>(w + (size_t)cb * 4);
    const uint32_t u[8] = {ua.x, ua.y, ua.z, ua.w, ub.x, ub.y, ub.z, ub.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      wv[j][0] = bf16lo(u[2 * j]);
      wv[j][1] = bf16hi(u[2 * j]);
      wv[j][2] = bf16lo(u[2 * j + 1]);
      wv[j][3] = bf16hi(u[2 * j + 1]);
    }
  }
  pdl_wait();
  if (r0 >= R) return;
  float s[RW + 3][4];
#pragma unroll
  for (int i = 0; i < RW + 3; ++i) {
    const int rr = r0 - 3 + i;
    uint32_t a = 0u, b = 0u;
    if (rr < 0) {
      a = *reinterpret_cast<const uint32_t*>(state + (size_t)(3 + rr) * C + ca);
      b = *reinterpret_cast<const uint32_t*>(state + (size_t)(3 + rr) * C + cb);
    } else if (rr < R) {
      a = *reinterpret_cast<const uint32_t*>(x + (size_t)rr * ldx + ca);
      b = *reinterpret_cast<const uint32_t*>(x + (size_t)rr * ldx + cb);
    }
    s[i][0] = bf16lo(a);
    s[i][1] = bf16hi(a);
    s[i][2] = bf16lo(b);
    s[i][3] = bf16hi(b);
  }
#pragma unroll
  for (int i = 0; i < RW; ++i) {
    const int r = r0 + i;
    float o[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float acc = wv[j][0] * s[i][j];
      acc = fmaf(wv[j][1], s[i + 1][j], acc);
      acc = fmaf(wv[j][2], s[i + 2][j], acc);
      acc = fmaf(wv[j][3], s[i + 3][j], acc);
      acc = round_bf16(acc);
      o[j] = round_bf16(acc / (1.f + expf(-acc)));
    }
    if (grp < 2 * kh) {
      const float h0 = warp_sum(o[0] * o[0] + o[1] * o[1]);
      const float h1 = warp_sum(o[2] * o[2] + o[3] * o[3]);
      const float inv = rsqrtf(h0 + h1 + 1e-6f) * (grp < kh ? rsqrtf(128.f) : 1.f);
      if (r < R) {
        QK* dst = qk + ((size_t)r * 2 * kh + grp) * 128 + lane * 2;
        if constexpr (sizeof(QK) == 4) {
          *reinterpret_cast<float2*>(dst) = make_float2(o[0] * inv, o[1] * inv);
          *reinterpret_cast<float2*>(dst + 64) = make_float2(o[2] * inv, o[3] * inv);
        } else {
          *reinterpret_cast<uint32_t*>(dst) = pack_bf16x2(o[0] * inv, o[1] * inv);
          *reinterpret_cast<uint32_t*>(dst + 64) = pack_bf16x2(o[2] * inv, o[3] * inv);
        }
      }
    } else if (r < R) {
      __nv_bfloat16* dst = vout + (size_t)r * ldv + (ca - 2 * kh * 128);
      *reinterpret_cast<uint32_t*>(dst) = pack_bf16x2(o[0], o[1]);
      *reinterpret_cast<uint32_t*>(dst + 64) = pack_bf16x2(o[2], o[3]);
    }
  }
}

// State: the last 3 inputs after folding the first n rows of x (n = *nrows or R).
__global__ void __launch_bounds__(256) gdn_conv_state_kernel(const __nv_bfloat16* __restrict__ x, int ldx,
                                                             __nv_bfloat16* __restrict__ state, int R,
                                                             const int* __restrict__ nrows, int C) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  pdl_wait();
  if (c < C) {
    const int n = nrows ? *nrows : R;
    __nv_bfloat16 v[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const int src = n - 3 + j;  // index into [state(3), x(n)] minus 3
      v[j] = src >= 0 ? x[(size_t)src * ldx + c] : state[(size_t)(3 + src) * C + c];
    }
#pragma unroll
    for (int j = 0; j < 3; ++j) state[(size_t)j * C + c] = v[j];
  }
}

struct Recur {
  const float* qk;           // [R][2 kh][Dk] normalised q (scaled), k (FP32)
  const __nv_bfloat16* v;    // [R][ldv]: v (vh * Dv)
  int ldv;
  const __nv_bfloat16* ab;   // [R][lda]: a (vh), b (vh)
  int lda;
  int ab_lo;                 // >0: a / b are the sums of two parts, the second at +ab_lo (two-term FP8 weights)
  const float* neg_exp_a;    // -exp(A_log) [vh]
  const float* dt_bias;      // [vh]
  float* state;              // [vh][Dv][Dk]
  __nv_bfloat16* out;        // [R][vh][Dv]
  int R;
  const int* nrows;
  int kh, vh, mode;
};

constexpr int kSegLd = 20;  // 16 floats per k-segment + 4 pad: the 8 segments' float4 reads hit distinct banks
struct RecurSmem {
  float qn[kChunk][8 * kSegLd];
  float kn[kChunk][8 * kSegLd];
  float vv[kChunk][kCols];
  float gg[kChunk], bb[kChunk];
};

__global__ void __launch_bounds__(128) gdn_recur_kernel(const __grid_constant__ Recur p) {
  __shared__ __align__(16) RecurSmem sm[2];
  const int h = blockIdx.x, cb = blockIdx.y;
  const int tid = threadIdx.x, col = tid >> 3, seg = tid & 7;
  const int khead = h / (p.vh / p.kh);
  const float nea = p.neg_exp_a[h], dtb = p.dt_bias[h];
  float* st = p.state + ((size_t)h * kDv + cb * kCols + col) * kDk + seg * 16;
  // The state is written by earlier kernels of the stream (the previous chunk's COMMIT, a FOLD): read after the wait.
  pdl_wait();
  float S[16];
  {
    const float4* s4 = reinterpret_cast<const float4*>(st);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float4 v = s4[i];
      S[4 * i] = v.x; S[4 * i + 1] = v.y; S[4 * i + 2] = v.z; S[4 * i + 3] = v.w;
    }
  }
  const int R = p.mode == FRT_HY_FOLD ? *p.nrows : p.R;
  auto stage = [&](int buf, int r0) {
    const int nr = min(kChunk, R - r0);
    RecurSmem& m = sm[buf];
    // q, k rows of this k-head: 2 x nr x 32 chunks of 16 bytes
    for (int c = tid; c < nr * 64; c += 128) {
      const int j = c >> 6, part = c & 63, which = part >> 5, cc = part & 31;
      const float* src = p.qk + ((size_t)(r0 + j) * 2 * p.kh + which * p.kh + khead) * kDk + cc * 4;
      const int off = (cc >> 2) * kSegLd + (cc & 3) * 4;
      cp_async16((which ? &m.kn[j][off] : &m.qn[j][off]), src);
    }
    if (tid < nr) {
      const int j = tid;
      const __nv_bfloat16* abr = p.ab + (size_t)(r0 + j) * p.lda;
      float a = bf2f(abr[h]), b = bf2f(abr[p.vh + h]);
      if (p.ab_lo) { a += bf2f(abr[p.ab_lo + h]); b += bf2f(abr[p.ab_lo + p.vh + h]); }
      const float xa = a + dtb;
      const float sp = xa > 20.f ? xa : log1pf(expf(xa));
      m.gg[j] = expf(nea * sp);
      m.bb[j] = round_bf16(1.f / (1.f + expf(-b)));
    }
    for (int c = tid; c < nr * kCols; c += 128) {
      const int j = c / kCols, k = c % kCols;
      m.vv[j][k] = bf2f(p.v[(size_t)(r0 + j) * p.ldv + h * kDv + cb * kCols + k]);
    }
    asm volatile("cp.async.commit_group;");
  };
  if (R > 0) stage(0, 0);
  int buf = 0;
  for (int r0 = 0; r0 < R; r0 += kChunk, buf ^= 1) {
    const int nr = min(kChunk, R - r0);
    if (r0 + kChunk < R) {
      stage(buf ^ 1, r0 + kChunk);
      asm volatile("cp.async.wait_group 1;" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;" ::: "memory");
    }
    __syncthreads();
    const RecurSmem& m = sm[buf];
    for (int j = 0; j < nr; ++j) {
      const float dec = m.gg[j];
      const float4* k4 = reinterpret_cast<const float4*>(&m.kn[j][seg * kSegLd]);
      const float4* q4 = reinterpret_cast<const float4*>(&m.qn[j][seg * kSegLd]);
      float kk[16], qq[16];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float4 a = k4[i], b = q4[i];
        kk[4 * i] = a.x; kk[4 * i + 1] = a.y; kk[4 * i + 2] = a.z; kk[4 * i + 3] = a.w;
        qq[4 * i] = b.x; qq[4 * i + 1] = b.y; qq[4 * i + 2] = b.z; qq[4 * i + 3] = b.w;
      }
      float kv0 = 0.f, kv1 = 0.f, kv2 = 0.f, kv3 = 0.f;
#pragma unroll
      for (int i = 0; i < 16; i += 4) {
        S[i] *= dec; S[i + 1] *= dec; S[i + 2] *= dec; S[i + 3] *= dec;
        kv0 = fmaf(S[i], kk[i], kv0);
        kv1 = fmaf(S[i + 1], kk[i + 1], kv1);
        kv2 = fmaf(S[i + 2], kk[i + 2], kv2);
        kv3 = fmaf(S[i + 3], kk[i + 3], kv3);
      }
      float kv = (kv0 + kv1) + (kv2 + kv3);
      kv += __shfl_xor_sync(0xffffffffu, kv, 1);
      kv += __shfl_xor_sync(0xffffffffu, kv, 2);
      kv += __shfl_xor_sync(0xffffffffu, kv, 4);
      const float delta = (m.vv[j][col] - kv) * m.bb[j];
      float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
#pragma unroll
      for (int i = 0; i < 16; i += 4) {
        S[i] = fmaf(kk[i], delta, S[i]);
        S[i + 1] = fmaf(kk[i + 1], delta, S[i + 1]);
        S[i + 2] = fmaf(kk[i + 2], delta, S[i + 2]);
        S[i + 3] = fmaf(kk[i + 3], delta, S[i + 3]);
        o0 = fmaf(S[i], qq[i], o0);
        o1 = fmaf(S[i + 1], qq[i + 1], o1);
        o2 = fmaf(S[i + 2], qq[i + 2], o2);
        o3 = fmaf(S[i + 3], qq[i + 3], o3);
      }
      if (p.mode != FRT_HY_FOLD) {
        float o = (o0 + o1) + (o2 + o3);
        o += __shfl_xor_sync(0xffffffffu, o, 1);
        o += __shfl_xor_sync(0xffffffffu, o, 2);
        o += __shfl_xor_sync(0xffffffffu, o, 4);
        if (seg == 0) p.out[((size_t)(r0 + j) * p.vh + h) * kDv + cb * kCols + col] = __float2bfloat16_rn(o);
      }
    }
    __syncthreads();
  }
  if (p.mode != FRT_HY_PEEK) {
    float4* s4 = reinterpret_cast<float4*>(st);
#pragma unroll
    for (int i = 0; i < 4; ++i) s4[i] = make_float4(S[4 * i], S[4 * i + 1], S[4 * i + 2], S[4 * i + 3]);
  }
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

extern "C" {

int frt_hy_gdn_conv(const void* x, int ldx, const void* w, void* state, float* qk, void* v_out, int ldv, int R,
                    const int* nrows, int C, int kh, int mode, cudaStream_t s, int pdl) {
  if (C % 128) return 1;
  if (mode != FRT_HY_FOLD) {
    const int rc = rc_of(launch_k(gdn_conv_kernel, dim3(C / 128, R), dim3(64), 0, s, pdl, (const __nv_bfloat16*)x, ldx,
                                  (const __nv_bfloat16*)w, (const __nv_bfloat16*)state, qk, (__nv_bfloat16*)v_out, ldv,
                                  C, kh));
    if (rc) return rc;
  }
  if (mode != FRT_HY_PEEK)
    return rc_of(launch_k(gdn_conv_state_kernel, dim3((C + 255) / 256), dim3(256), 0, s, pdl, (const __nv_bfloat16*)x,
                          ldx, (__nv_bfloat16*)state, R, mode == FRT_HY_FOLD ? nrows : (const int*)nullptr, C));
  return 0;
}

int frt_hy_gdn_conv_run(const void* x, int ldx, const void* w, void* state, void* qk, int qk_bf16, void* v_out, int ldv,
                        int R, int C, int kh, int mode, cudaStream_t s, int pdl) {
  constexpr int RW = 8;
  if (C % 128 || mode == FRT_HY_FOLD) return 1;
  const dim3 grid(C / 128, (R + 4 * RW - 1) / (4 * RW));
  const auto* xx = (const __nv_bfloat16*)x;
  const auto* ww = (const __nv_bfloat16*)w;
  const auto* ss = (const __nv_bfloat16*)state;
  const int rc = qk_bf16 ? rc_of(launch_k(gdn_conv_run_kernel<RW, __nv_bfloat16>, grid, dim3(128), 0, s, pdl, xx, ldx,
                                          ww, ss, (__nv_bfloat16*)qk, (__nv_bfloat16*)v_out, ldv, R, C, kh))
                         : rc_of(launch_k(gdn_conv_run_kernel<RW, float>, grid, dim3(128), 0, s, pdl, xx, ldx, ww, ss,
                                          (float*)qk, (__nv_bfloat16*)v_out, ldv, R, C, kh));
  if (rc || mode == FRT_HY_PEEK) return rc;
  return rc_of(launch_k(gdn_conv_state_kernel, dim3((C + 255) / 256), dim3(256), 0, s, pdl, xx, ldx,
                        (__nv_bfloat16*)state, R, (const int*)nullptr, C));
}

int frt_hy_gdn_recur(const float* qk, const void* v, int ldv, const void* ab, int lda, int ab_lo, const float* neg_exp_a,
                     const float* dt_bias, float* state, void* out, int R, const int* nrows, int kh, int vh, int mode,
                     cudaStream_t s, int pdl) {
  Recur p{qk, (const __nv_bfloat16*)v, ldv, (const __nv_bfloat16*)ab, lda, ab_lo, neg_exp_a, dt_bias, state,
          (__nv_bfloat16*)out, R, nrows, kh, vh, mode};
  return rc_of(launch_k(gdn_recur_kernel, dim3(vh, kDv / kCols), dim3(128), 0, s, pdl, p));
}

}  // extern "C"
