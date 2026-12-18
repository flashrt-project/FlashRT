// SPDX-License-Identifier: Apache-2.0
//
// DeltaNet recurrence over long COMMIT runs (prefill): the arithmetic of gdn_recur (gdn.cu), operation for operation
// (same results bit for bit), with the row staging depth ST and the row-loop unroll UN as template parameters, so
// the scheduling of the row chain can be tuned without touching the decode / verification kernel.
#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/hybrid_sm120.h"
#include "hybrid_sm120/launch.cuh"

namespace frt_hybrid {
namespace {

constexpr int kDk = 128, kDv = 128, kCols = 16;

struct RecurL {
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

constexpr int kSegLdLL = 20;  // 16 floats per k-segment + 4 pad: the 8 segments' float4 reads hit distinct banks
template <int ST>
struct RecurSmemL {
  float qn[ST][8 * kSegLdL];
  float kn[ST][8 * kSegLdL];
  float vv[ST][kCols];
  float gg[ST], bb[ST];
};

template <int ST, int UN>
__global__ void __launch_bounds__(128) gdn_recur_long_kernel(const __grid_constant__ RecurL p) {
  __shared__ __align__(16) RecurSmemL<ST> sm[2];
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
    const int nr = min(ST, R - r0);
    RecurSmemL<ST>& m = sm[buf];
    // q, k rows of this k-head: 2 x nr x 32 chunks of 16 bytes
    for (int c = tid; c < nr * 64; c += 128) {
      const int j = c >> 6, part = c & 63, which = part >> 5, cc = part & 31;
      const float* src = p.qk + ((size_t)(r0 + j) * 2 * p.kh + which * p.kh + khead) * kDk + cc * 4;
      const int off = (cc >> 2) * kSegLdL + (cc & 3) * 4;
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
  for (int r0 = 0; r0 < R; r0 += ST, buf ^= 1) {
    const int nr = min(ST, R - r0);
    if (r0 + ST < R) {
      stage(buf ^ 1, r0 + ST);
      asm volatile("cp.async.wait_group 1;" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;" ::: "memory");
    }
    __syncthreads();
    const RecurSmemL<ST>& m = sm[buf];
#pragma unroll UN
    for (int j = 0; j < nr; ++j) {
      const float dec = m.gg[j];
      const float4* k4 = reinterpret_cast<const float4*>(&m.kn[j][seg * kSegLdL]);
      const float4* q4 = reinterpret_cast<const float4*>(&m.qn[j][seg * kSegLdL]);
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

extern "C" int frt_hy_gdn_recur_long(const float* qk, const void* v, int ldv, const void* ab, int lda, int ab_lo,
                                     const float* neg_exp_a, const float* dt_bias, float* state, void* out, int R,
                                     int kh, int vh, int variant, cudaStream_t s, int pdl) {
  RecurL p{qk, (const __nv_bfloat16*)v, ldv, (const __nv_bfloat16*)ab, lda, ab_lo, neg_exp_a, dt_bias, state,
           (__nv_bfloat16*)out, R, nullptr, kh, vh, FRT_HY_COMMIT};
  const dim3 grid(vh, kDv / kCols), block(128);
  switch (variant) {
    case 81: return rc_of(launch_k(gdn_recur_long_kernel<8, 1>, grid, block, 0, s, pdl, p));
    case 82: return rc_of(launch_k(gdn_recur_long_kernel<8, 2>, grid, block, 0, s, pdl, p));
    case 161: return rc_of(launch_k(gdn_recur_long_kernel<16, 1>, grid, block, 0, s, pdl, p));
    case 162: return rc_of(launch_k(gdn_recur_long_kernel<16, 2>, grid, block, 0, s, pdl, p));
    case 164: return rc_of(launch_k(gdn_recur_long_kernel<16, 4>, grid, block, 0, s, pdl, p));
    case 322: return rc_of(launch_k(gdn_recur_long_kernel<32, 2>, grid, block, 0, s, pdl, p));
    case 324: return rc_of(launch_k(gdn_recur_long_kernel<32, 4>, grid, block, 0, s, pdl, p));
    default: return 1;
  }
}
