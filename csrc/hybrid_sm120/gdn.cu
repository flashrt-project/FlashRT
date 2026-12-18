// SPDX-License-Identifier: Apache-2.0
//
// Gated DeltaNet (Qwen3.5 linear attention) over R rows of one sequence.
//
// gdn_conv: causal depthwise convolution (kernel 4) + SiLU over the q / k / v channels, one thread per channel
//   walking the rows; the conv state holds the last 3 inputs (oldest first). Modes: COMMIT (rows become part of
//   the state), PEEK (state unchanged: verification rows), FOLD (state only: fold the first *n rows of x).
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

constexpr int kDk = 128, kDv = 128, kCols = 16, kChunk = 16;

__global__ void __launch_bounds__(256) gdn_conv_kernel(const __nv_bfloat16* __restrict__ x, int ldx,
                                                       const __nv_bfloat16* __restrict__ w,  // [C][4]
                                                       __nv_bfloat16* __restrict__ state,    // [3][C]
                                                       __nv_bfloat16* __restrict__ out, int ldo, int R,
                                                       const int* __restrict__ nrows, int C, int mode) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  if (c >= C) { pdl_wait(); pdl_launch(); return; }
  const float w0 = bf2f(w[c * 4 + 0]), w1 = bf2f(w[c * 4 + 1]), w2 = bf2f(w[c * 4 + 2]), w3 = bf2f(w[c * 4 + 3]);
  pdl_wait();
  const int rows = mode == FRT_HY_FOLD ? *nrows : R;
  float s0 = bf2f(state[c]), s1 = bf2f(state[C + c]), s2 = bf2f(state[2 * C + c]);
  for (int r = 0; r < rows; ++r) {
    const float xr = bf2f(x[(size_t)r * ldx + c]);
    if (mode != FRT_HY_FOLD) {
      float acc = w0 * s0;
      acc = fmaf(w1, s1, acc);
      acc = fmaf(w2, s2, acc);
      acc = fmaf(w3, xr, acc);
      acc = round_bf16(acc);
      out[(size_t)r * ldo + c] = __float2bfloat16_rn(acc / (1.f + expf(-acc)));
    }
    s0 = s1; s1 = s2; s2 = xr;
  }
  if (mode != FRT_HY_PEEK) {
    state[c] = __float2bfloat16_rn(s0);
    state[C + c] = __float2bfloat16_rn(s1);
    state[2 * C + c] = __float2bfloat16_rn(s2);
  }
  pdl_launch();
}

struct Recur {
  const __nv_bfloat16* qkv;  // conv output [R][ldq]: q (kh*Dk), k (kh*Dk), v (vh*Dv)
  int ldq;
  const __nv_bfloat16* ab;   // [R][lda]: a (vh), b (vh)
  int lda;
  const float* neg_exp_a;    // -exp(A_log) [vh]
  const float* dt_bias;      // [vh]
  float* state;              // [vh][Dv][Dk]
  __nv_bfloat16* out;        // [R][vh][Dv]
  int R;
  const int* nrows;
  int kh, vh, mode;
};

__global__ void __launch_bounds__(128) gdn_recur_kernel(const __grid_constant__ Recur p) {
  __shared__ float qn[kChunk][kDk];
  __shared__ float kn[kChunk][kDk];
  __shared__ float vv[kChunk][kCols];
  __shared__ float gg[kChunk], bb[kChunk];
  const int h = blockIdx.x, cb = blockIdx.y;
  const int tid = threadIdx.x, col = tid >> 3, seg = tid & 7;
  const int khead = h / (p.vh / p.kh);
  const float nea = p.neg_exp_a[h], dtb = p.dt_bias[h];
  const float qscale = rsqrtf((float)kDk);
  float* st = p.state + ((size_t)h * kDv + cb * kCols + col) * kDk + seg * 16;
  float S[16];
  {
    const float4* s4 = reinterpret_cast<const float4*>(st);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float4 v = s4[i];
      S[4 * i] = v.x; S[4 * i + 1] = v.y; S[4 * i + 2] = v.z; S[4 * i + 3] = v.w;
    }
  }
  pdl_wait();
  const int R = p.mode == FRT_HY_FOLD ? *p.nrows : p.R;
  const int warp = tid >> 5, lane = tid & 31;
  for (int r0 = 0; r0 < R; r0 += kChunk) {
    const int nr = min(kChunk, R - r0);
    __syncthreads();
    // stage normalised q, k (one warp per row, 4 elements per lane), v columns, g, beta
    for (int j = warp; j < nr; j += 4) {
      const __nv_bfloat16* row = p.qkv + (size_t)(r0 + j) * p.ldq;
      float q[4], k[4], sq = 0.f, sk = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        q[i] = bf2f(row[khead * kDk + lane * 4 + i]);
        k[i] = bf2f(row[p.kh * kDk + khead * kDk + lane * 4 + i]);
        sq += q[i] * q[i];
        sk += k[i] * k[i];
      }
      sq = warp_sum(sq);
      sk = warp_sum(sk);
      const float iq = rsqrtf(sq + 1e-6f), ik = rsqrtf(sk + 1e-6f);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        qn[j][lane * 4 + i] = q[i] * iq * qscale;
        kn[j][lane * 4 + i] = k[i] * ik;
      }
      if (lane < kCols) vv[j][lane] = bf2f(row[2 * p.kh * kDk + h * kDv + cb * kCols + lane]);
      if (lane == 0) {
        const float a = bf2f(p.ab[(size_t)(r0 + j) * p.lda + h]);
        const float b = bf2f(p.ab[(size_t)(r0 + j) * p.lda + p.vh + h]);
        const float xa = a + dtb;
        const float sp = xa > 20.f ? xa : log1pf(expf(xa));
        gg[j] = expf(nea * sp);
        bb[j] = round_bf16(1.f / (1.f + expf(-b)));
      }
    }
    __syncthreads();
    for (int j = 0; j < nr; ++j) {
      const float dec = gg[j];
      float kv = 0.f;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        S[i] *= dec;
        kv = fmaf(S[i], kn[j][seg * 16 + i], kv);
      }
      kv += __shfl_xor_sync(0xffffffffu, kv, 1);
      kv += __shfl_xor_sync(0xffffffffu, kv, 2);
      kv += __shfl_xor_sync(0xffffffffu, kv, 4);
      const float delta = (vv[j][col] - kv) * bb[j];
      float o = 0.f;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        S[i] = fmaf(kn[j][seg * 16 + i], delta, S[i]);
        o = fmaf(S[i], qn[j][seg * 16 + i], o);
      }
      if (p.mode != FRT_HY_FOLD) {
        o += __shfl_xor_sync(0xffffffffu, o, 1);
        o += __shfl_xor_sync(0xffffffffu, o, 2);
        o += __shfl_xor_sync(0xffffffffu, o, 4);
        if (seg == 0) p.out[((size_t)(r0 + j) * p.vh + h) * kDv + cb * kCols + col] = __float2bfloat16_rn(o);
      }
    }
  }
  if (p.mode != FRT_HY_PEEK) {
    float4* s4 = reinterpret_cast<float4*>(st);
#pragma unroll
    for (int i = 0; i < 4; ++i) s4[i] = make_float4(S[4 * i], S[4 * i + 1], S[4 * i + 2], S[4 * i + 3]);
  }
  pdl_launch();
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

extern "C" {

int frt_hy_gdn_conv(const void* x, int ldx, const void* w, void* state, void* out, int ldo, int R, const int* nrows,
                    int C, int mode, cudaStream_t s, int pdl) {
  return rc_of(launch_k(gdn_conv_kernel, dim3((C + 255) / 256), dim3(256), 0, s, pdl, (const __nv_bfloat16*)x, ldx,
                        (const __nv_bfloat16*)w, (__nv_bfloat16*)state, (__nv_bfloat16*)out, ldo, R, nrows, C, mode));
}

int frt_hy_gdn_recur(const void* qkv, int ldq, const void* ab, int lda, const float* neg_exp_a, const float* dt_bias,
                     float* state, void* out, int R, const int* nrows, int kh, int vh, int mode, cudaStream_t s, int pdl) {
  Recur p{(const __nv_bfloat16*)qkv, ldq, (const __nv_bfloat16*)ab, lda, neg_exp_a, dt_bias, state,
          (__nv_bfloat16*)out, R, nrows, kh, vh, mode};
  return rc_of(launch_k(gdn_recur_kernel, dim3(vh, kDv / kCols), dim3(128), 0, s, pdl, p));
}

}  // extern "C"
