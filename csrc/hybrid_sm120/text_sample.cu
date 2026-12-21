// SPDX-License-Identifier: Apache-2.0
//
// Text tokens of a verify block at a temperature: for each of R rows of full-vocabulary FP32 scores, the token the
// target takes after that row, given the row's draft token (speculative sampling against a deterministic draft).
//
//   s      = bf16(scores) with ids >= limit masked to -inf, except keep (when keep >= 0)
//   top    = the k largest s (value descending, ties by lower id), k = clamp(cfg[0], 1, 64)
//   p_j    = softmax((top_j - top_0) / T)                       (FP32, summed in list order)
//   row i with a draft d (i < n_drafts):
//       u[i] < p(d)            -> d                             (the draft is accepted with the target's probability)
//       otherwise              -> a draw from p without d       (inverse CDF on u[R + i] over the list order)
//   row without a draft        -> a draw from p                 (inverse CDF on u[R + i])
//   T == 0 (or k == 1)         -> top_0                          (the masked greedy token; u is not read)
//
// Feeding out[] to the greedy acceptance of a verify round (the longest prefix of drafts equal to out, then
// out[accepted] as the next token) is speculative sampling for a one-hot proposal: the accepted tokens and the next
// token are distributed as the target's own top-k samples at T. cfg = [top_k, keep] and T are read from device
// memory, so one captured launch serves every setting.
//
// Two kernels: each warp takes the top k of its 1024 scores (k rounds of a warp argmax, no barrier) into cand, then
// one block per row merges the warps' lists ((value, id) is a strict total order, so the merged top k is the row's)
// and one thread does the row's arithmetic.
#include <cstdint>

#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/hybrid_sm120.h"
#include "hybrid_sm120/launch.cuh"

namespace frt_hybrid {
namespace {

constexpr int kMaxK = 64, kPer = 32, kWarpN = 32 * kPer;   // scores per warp
constexpr int kTA = 256, kTB = 256;                        // threads per block of the two kernels
constexpr int kNone = 0x7fffffff;

struct TextSampleArgs {
  const float* logits;      // [R][ld]
  int ld, R, V, limit;
  const int* cfg;           // [top_k, keep]
  const float* temp;
  const long long* drafts;  // [n_drafts]
  int n_drafts;
  const float* u;           // [2 R]
  float* cand_v;            // [R][W][k]
  int* cand_i;
  long long* out;           // [R]
};

__device__ __forceinline__ float bf16_round(float v) {   // torch's float32 -> bfloat16 -> float32 (nearest even)
  uint32_t x = __float_as_uint(v);
  if ((x & 0x7f800000u) != 0x7f800000u) x += 0x7fffu + ((x >> 16) & 1u);
  return __uint_as_float(x & 0xffff0000u);
}
// (value, id) order: larger value first, then lower id; kNone = no entry
__device__ __forceinline__ bool before(float v, int i, float bv, int bi) {
  return i != kNone && (bi == kNone || v > bv || (v == bv && i < bi));
}
__device__ __forceinline__ int clamp_k(int k, float temp) { return temp > 0.f ? (k < 1 ? 1 : k > kMaxK ? kMaxK : k) : 1; }

// each warp: the top k of its kWarpN scores of one row
__global__ void __launch_bounds__(kTA) text_top_warps_kernel(const __grid_constant__ TextSampleArgs a) {
  pdl_wait();
  const int lane = threadIdx.x & 31, W = (a.V + kWarpN - 1) / kWarpN;
  const int unit = blockIdx.x * (kTA / 32) + (threadIdx.x >> 5);
  if (unit >= W * a.R) return;
  const int row = unit / W, w = unit % W;
  const int k = clamp_k(a.cfg[0], *a.temp), keep = a.cfg[1];
  const float* s = a.logits + (size_t)row * a.ld;
  float v[kPer];
  const int base = w * kWarpN + lane;
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    const int i = base + 32 * j;
    const bool in = i < a.V;
    const float x = in ? s[i] : 0.f;
    v[j] = (in && (i < a.limit || i == keep)) ? bf16_round(x) : -INFINITY;
  }
  uint32_t gone = 0;
  float* cv = a.cand_v + ((size_t)row * W + w) * k;
  int* ci = a.cand_i + ((size_t)row * W + w) * k;
  for (int r = 0; r < k; ++r) {
    float bv = -INFINITY; int bi = kNone;
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
      const int i = base + 32 * j;
      if (i < a.V && !((gone >> j) & 1u) && before(v[j], i, bv, bi)) { bv = v[j]; bi = i; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (before(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    if (bi != kNone && (bi & 31) == lane) gone |= 1u << ((bi - base) >> 5);
    if (lane == 0) { cv[r] = bv; ci[r] = bi; }
  }
}

// one block per row: the top k of the warps' lists, then the row's token
__global__ void __launch_bounds__(kTB) text_sample_rows_kernel(const __grid_constant__ TextSampleArgs a) {
  __shared__ float wv[kTB / 32];
  __shared__ int wi[kTB / 32], we[kTB / 32];
  __shared__ float lv[kMaxK];
  __shared__ int li[kMaxK];
  __shared__ int s_gone;
  pdl_wait();
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, row = blockIdx.x;
  const int W = (a.V + kWarpN - 1) / kWarpN;
  const float temp = *a.temp;
  const int k = clamp_k(a.cfg[0], temp), n = W * k;
  float* cv = a.cand_v + (size_t)row * W * k;
  int* ci = a.cand_i + (size_t)row * W * k;
  for (int r = 0; r < k; ++r) {
    float bv = -INFINITY; int bi = kNone, be = -1;
    for (int e = tid; e < n; e += kTB) {
      const int i = ci[e];
      const float x = cv[e];
      if (before(x, i, bv, bi)) { bv = x; bi = i; be = e; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      const int oe = __shfl_xor_sync(0xffffffffu, be, o);
      if (before(ov, oi, bv, bi)) { bv = ov; bi = oi; be = oe; }
    }
    if (lane == 0) { wv[warp] = bv; wi[warp] = bi; we[warp] = be; }
    __syncthreads();
    if (tid == 0) {
      float xv = wv[0]; int xi = wi[0], xe = we[0];
      for (int q = 1; q < kTB / 32; ++q)
        if (before(wv[q], wi[q], xv, xi)) { xv = wv[q]; xi = wi[q]; xe = we[q]; }
      lv[r] = xv; li[r] = xi; s_gone = xe;
    }
    __syncthreads();
    const int g = s_gone;
    if (g >= 0 && (g % kTB) == tid) ci[g] = kNone;     // taken: out of the next rounds
    __syncthreads();
  }
  if (tid != 0) return;
  long long tok = li[0];
  if (temp > 0.f && k > 1 && lv[0] > -INFINITY) {
    const long long d = row < a.n_drafts ? a.drafts[row] : -1;
    float p[kMaxK];
    float sum = 0.f;
    for (int j = 0; j < k; ++j) {
      p[j] = li[j] != kNone ? expf((lv[j] - lv[0]) / temp) : 0.f;
      sum += p[j];
    }
    float pd = 0.f, rest = 0.f;
    for (int j = 0; j < k; ++j) {
      p[j] = p[j] / sum;
      if ((long long)li[j] == d) pd = p[j];
      else rest += p[j];
    }
    if (d >= 0 && a.u[row] < pd) {
      tok = d;
    } else {
      const float target = a.u[a.R + row] * rest;
      float cum = 0.f;
      long long pick = -1, last = -1;
      for (int j = 0; j < k && pick < 0; ++j) {
        if (li[j] == kNone || (long long)li[j] == d || !(p[j] > 0.f)) continue;
        cum += p[j];
        last = li[j];
        if (target < cum) pick = li[j];
      }
      tok = pick >= 0 ? pick : last >= 0 ? last : (long long)li[0];   // the list's end by rounding; d alone: d
    }
  }
  a.out[row] = tok;
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

extern "C" int frt_hy_text_sample_max_k(void) { return kMaxK; }

// floats (and ints) of cand_v (cand_i) for R rows of V scores
extern "C" long long frt_hy_text_sample_scratch(int R, int V) {
  return (long long)R * ((V + kWarpN - 1) / kWarpN) * kMaxK;
}

extern "C" int frt_hy_text_sample(const float* logits, int ld, int R, int V, int limit, const int* cfg,
                                  const float* temp, const long long* drafts, int n_drafts, const float* u,
                                  float* cand_v, int* cand_i, long long* out, cudaStream_t s, int pdl) {
  if (R < 1 || V < 1 || ld < V || limit < 1 || n_drafts < 0 || n_drafts > R) return 1;
  TextSampleArgs a{logits, ld, R, V, limit, cfg, temp, drafts, n_drafts, u, cand_v, cand_i, out};
  const int W = (V + kWarpN - 1) / kWarpN, units = W * R;
  cudaError_t e = launch_k(text_top_warps_kernel, dim3((units + kTA / 32 - 1) / (kTA / 32)), dim3(kTA), 0, s, pdl, a);
  if (e != cudaSuccess) return rc_of(e);
  return rc_of(launch_k(text_sample_rows_kernel, dim3(R), dim3(kTB), 0, s, pdl, a));
}
