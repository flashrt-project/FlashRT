// SPDX-License-Identifier: Apache-2.0
//
// Top-k temperature sampling of one score row with a progressive repeat guard, in one block: the values of the
// torch program
//
//   g = argmax(scores); vals, idx = topk(scores, k)              (sorted: value descending, ties by index)
//   p = softmax((vals - scores[g]) / (temp > 0 ? temp : 1))      (softmax_warp_forward arithmetic, expf, IEEE div)
//   s = argmax(p / q)                                            (torch.multinomial(p, 1) with q ~ Exp(1) drawn by
//   cand = ids[temp == 0 ? g : idx[s]]                            the caller: torch's exponential_ in torch's order)
//   active = repeat_slot == slot && tokens[:slot] == prev[:slot] && cand == prev[slot]
//   rep = the same draw on scores with ids == prev[slot] masked to -inf (when active), with q2
//   tokens[slot] = active ? ids[rep] : cand;  triggered |= active
//
// The top k + 1 entries are found once (k + 1 rounds of a block argmax: largest value, then lowest index), the
// masked draw takes them without the blocked entry. The order of exact ties is torch's: topk gathers the entries
// above the k-th value in index order, then the entries equal to it in index order (gatherTopK), and sorts those
// k with the 32-wide bitonic network of bitonicSortKVInPlace (GTOp, invalid entries last; not stable).
#include <cstdint>
#include <type_traits>

#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/hybrid_sm120.h"
#include "hybrid_sm120/launch.cuh"

namespace frt_hybrid {
namespace {

constexpr int kT = 256, kMaxK = 32, kMaxPerAll = 32;   // N <= 8192

struct SampleArgs {
  const float* scores;
  int N, k;
  const float* temp;
  const float* q1;        // [k] Exp(1) draws of the first sample
  const float* q2;        // [k] of the guard's sample
  const int64_t* ids;     // [N] token id of each score
  int64_t* tokens;        // [horizon]
  const int64_t* prev;    // [horizon]
  const int64_t* repeat_slot;
  bool* triggered;
  int slot;
  int* next_id;           // optional: tokens[slot] as int32 (the next row's input id)
};

// topk's order (TopKTypeConfig<float>::convert: -0 below +0, NaN on top); argmax compares floats (ties: lowest index)
__device__ __forceinline__ uint32_t radix_key(float v) {
  const uint32_t x = __float_as_uint(v);
  return v == v ? x ^ ((x & 0x80000000u) ? 0xffffffffu : 0x80000000u) : 0xffffffffu;
}
template <bool RADIX>
__device__ __forceinline__ bool better(float v, int i, float bv, int bi) {
  if (RADIX) {
    const uint32_t a = radix_key(v), b = radix_key(bv);
    return a > b || (a == b && i < bi);
  }
  return v > bv || (v == bv && i < bi);
}

// torch.topk's order of k entries (lane j < k holds entry j of the list sorted by value, then index): gatherTopK's
// arrangement, then SortUtils.cuh bitonicSort<32> with GTOp<float, true> as 16 threads of 2 items (warp 0).
__device__ __forceinline__ void torch_topk_order(float& val, int& idx, int k, int lane, float* sk, int* sv, bool* sok) {
  const uint32_t kth = radix_key(__shfl_sync(0xffffffffu, val, k - 1));
  const bool gt = lane < k && radix_key(val) > kth;
  const unsigned gmask = __ballot_sync(0xffffffffu, gt);
  int rank = 0;   // entries above the k-th value: by index
  for (int m = 0; m < 32; ++m) {
    const int im = __shfl_sync(0xffffffffu, idx, m);
    if (((gmask >> m) & 1u) && im < idx) ++rank;
  }
  const int pos = gt ? rank : lane;
  if (lane < k) { sk[pos] = val; sv[pos] = idx; sok[pos] = true; }
  else { sk[lane] = 0.f; sv[lane] = 0; sok[lane] = false; }
  __syncwarp();
  auto swap_step = [&](int stride, bool dir) {
    if (lane < 16) {
      const int p0 = 2 * lane - (lane & (stride - 1)), p1 = p0 + stride;
      const float ka = sk[p0], kb = sk[p1];
      const bool va = sok[p0], vb = sok[p1];
      const bool sw = ((!isnan(kb) && isnan(ka)) || ka > kb) && va || !vb;   // GTOp<float, true>(ka, kb)
      if (sw == dir) {
        const int ia = sv[p0];
        sk[p0] = kb; sk[p1] = ka; sv[p0] = sv[p1]; sv[p1] = ia; sok[p0] = vb; sok[p1] = va;
      }
    }
    __syncwarp();
  };
#pragma unroll
  for (int size = 2; size < 32; size *= 2) {
    const bool flag = (lane & (size / 2)) != 0;
#pragma unroll
    for (int stride = size / 2; stride > 0; stride /= 2) swap_step(stride, flag);
  }
#pragma unroll
  for (int stride = 16; stride > 0; stride /= 2) swap_step(stride, false);
  if (lane < k) { val = sk[lane]; idx = sv[lane]; }
  __syncwarp();
}

// lane i < k of warp 0 holds (val, idx) of entry i of the sorted list; returns idx of the draw (all lanes)
__device__ __forceinline__ int draw(float val, int idx, float gs, int g, float temp, const float* q, int k, int lane) {
  const float div = temp > 0.f ? temp : 1.f;
  const float x = lane < k ? (val - gs) / div : -INFINITY;
  float mx = x;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float b = __shfl_xor_sync(0xffffffffu, mx, o);
    mx = mx < b ? b : mx;
  }
  const float e = expf(x - mx);
  float sum = e;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum = sum + __shfl_xor_sync(0xffffffffu, sum, o);
  const float pr = e / sum;
  float r = lane < k ? pr / q[lane] : -INFINITY;
  int ri = lane;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float rb = __shfl_xor_sync(0xffffffffu, r, o);
    const int ib = __shfl_xor_sync(0xffffffffu, ri, o);
    if (rb > r || (rb == r && ib < ri)) { r = rb; ri = ib; }
  }
  const int sel = __shfl_sync(0xffffffffu, idx, ri);
  return temp == 0.f ? g : sel;
}

template <int kMaxPer>   // elements per thread: 16 (N <= 4096) or 32 (N <= 8192)
__global__ void __launch_bounds__(kT) topk_sample_guard_kernel(const __grid_constant__ SampleArgs a) {
  __shared__ float wv[kT / 32];
  __shared__ int wi[kT / 32];
  __shared__ float lv[kMaxK + 1];
  __shared__ int li[kMaxK + 1];
  __shared__ float sk[32];
  __shared__ int sv[32];
  __shared__ bool sok[32];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  pdl_wait();
  // this thread's scores: elements tid + kT * j
  float v[kMaxPer];
  const int per = (a.N + kT - 1) / kT;
#pragma unroll
  for (int j = 0; j < kMaxPer; ++j) {
    const int i = tid + kT * j;
    v[j] = (j < per && i < a.N) ? a.scores[i] : -INFINITY;
  }
  // one block argmax (better<RADIX>) over the elements not in `gone`; the winner is written to *out_v / *out_i
  auto block_best = [&](auto radix, uint32_t gone, float* out_v, int* out_i) {
    constexpr bool R = decltype(radix)::value;
    float cv = -INFINITY; int ci = 0x7fffffff;
#pragma unroll
    for (int j = 0; j < kMaxPer; ++j) {
      const int i = tid + kT * j;
      if (j < per && i < a.N && !((gone >> j) & 1u) && (ci == 0x7fffffff || better<R>(v[j], i, cv, ci))) {
        cv = v[j]; ci = i;
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, cv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, ci, o);
      if (oi != 0x7fffffff && (ci == 0x7fffffff || better<R>(ov, oi, cv, ci))) { cv = ov; ci = oi; }
    }
    if (lane == 0) { wv[warp] = cv; wi[warp] = ci; }
    __syncthreads();
    if (warp == 0) {
      float xv = lane < kT / 32 ? wv[lane] : -INFINITY;
      int xi = lane < kT / 32 ? wi[lane] : 0x7fffffff;
#pragma unroll
      for (int o = 4; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, xv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, xi, o);
        if (oi != 0x7fffffff && (xi == 0x7fffffff || better<R>(ov, oi, xv, xi))) { xv = ov; xi = oi; }
      }
      if (lane == 0) { *out_v = xv; *out_i = xi; }
    }
    __syncthreads();
  };
  // argmax (float compare) and the argmax without it: the guard's masked row has one entry at -inf
  __shared__ float gv[2];
  __shared__ int gi[2];
  block_best(std::false_type{}, 0u, &gv[0], &gi[0]);
  block_best(std::false_type{}, gi[0] % kT == tid ? 1u << (gi[0] / kT) : 0u, &gv[1], &gi[1]);
  // top k + 1 in topk's order (radix key, then index): each warp takes the top k + 1 of its elements by warp argmax
  // rounds (no block barrier), then warp 0 takes the block's top k + 1 from the warps' candidates. (key, index) is a
  // strict total order, so this is the list of k + 1 block argmax rounds (8 x (k + 1) instead of k + 1 barriers:
  // 100 -> ~10 us on Thor). A candidate is (key << 32 | ~index): larger = better; 0 = no element.
  __shared__ unsigned long long wtop[kT / 32][kMaxK + 1];
  {
    unsigned long long cv[kMaxPer];
#pragma unroll
    for (int j = 0; j < kMaxPer; ++j) {
      const int i = tid + kT * j;
      cv[j] = (j < per && i < a.N) ? ((unsigned long long)radix_key(v[j]) << 32) | (0xffffffffu - (uint32_t)i) : 0ull;
    }
    for (int r = 0; r <= a.k; ++r) {
      unsigned long long b = 0;
#pragma unroll
      for (int j = 0; j < kMaxPer; ++j) b = cv[j] > b ? cv[j] : b;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const unsigned long long ob = __shfl_xor_sync(0xffffffffu, b, o);
        b = ob > b ? ob : b;
      }
#pragma unroll
      for (int j = 0; j < kMaxPer; ++j) cv[j] = cv[j] == b ? 0ull : cv[j];   // its owner drops the winner
      if (lane == 0) wtop[warp][r] = b;
    }
  }
  __syncthreads();
  if (warp != 0) return;
  {
    constexpr int kPer = (kT / 32 * (kMaxK + 1) + 31) / 32;
    const int nc = kT / 32 * (a.k + 1);
    unsigned long long cv[kPer];
#pragma unroll
    for (int m = 0; m < kPer; ++m) {
      const int c = lane + 32 * m;
      cv[m] = c < nc ? wtop[c / (a.k + 1)][c % (a.k + 1)] : 0ull;
    }
    for (int r = 0; r <= a.k; ++r) {
      unsigned long long b = 0;
#pragma unroll
      for (int m = 0; m < kPer; ++m) b = cv[m] > b ? cv[m] : b;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const unsigned long long ob = __shfl_xor_sync(0xffffffffu, b, o);
        b = ob > b ? ob : b;
      }
#pragma unroll
      for (int m = 0; m < kPer; ++m) cv[m] = cv[m] == b ? 0ull : cv[m];
      if (lane == 0) li[r] = (int)(0xffffffffu - (uint32_t)(b & 0xffffffffu));
    }
    __syncwarp();
    for (int i = lane; i <= a.k; i += 32) lv[i] = a.scores[li[i]];   // the values (k + 1 <= 33: two passes at k = 32)
    __syncwarp();
  }
  const int k = a.k;
  const float temp = *a.temp;
  // first draw over the top k
  float val = lane < k ? lv[lane] : -INFINITY;
  int idx = lane < k ? li[lane] : 0;
  const int g = gi[0];
  torch_topk_order(val, idx, k, lane, sk, sv, sok);
  const int res = draw(val, idx, gv[0], g, temp, a.q1, k, lane);
  const int64_t cand = a.ids[res];
  // guard
  const int slot = a.slot;
  bool prefix = true;
  for (int j = 0; j < slot; ++j) prefix &= a.tokens[j] == a.prev[j];
  const int64_t pv = a.prev[slot];
  const bool active = *a.repeat_slot == (int64_t)slot && prefix && cand == pv;
  // masked list: the top k + 1 without the entries whose id is prev[slot] (when active)
  int pos = lane;   // entry of the masked list held by this lane
  int g2 = g;
  float gs2 = gv[0];
  if (active) {
    int blocked = -1;
    for (int j = 0; j <= k; ++j)
      if (a.ids[li[j]] == pv) { blocked = j; break; }
    if (blocked >= 0 && lane >= blocked) pos = lane + 1;
    if (a.ids[g] == pv) { g2 = gi[1]; gs2 = gv[1]; }
  }
  float val2 = lane < k ? lv[pos] : -INFINITY;
  int idx2 = lane < k ? li[pos] : 0;
  torch_topk_order(val2, idx2, k, lane, sk, sv, sok);
  const int rep = draw(val2, idx2, gs2, g2, temp, a.q2, k, lane);
  if (lane == 0) {
    const int64_t tok = active ? a.ids[rep] : cand;
    a.tokens[slot] = tok;
    if (active) *a.triggered = true;
    if (a.next_id) *a.next_id = (int)tok;
  }
}

// Greedy route token + the guard of slot 0 (the observe's last step): r = argmax(scores[0, n_route)) (first index),
// tok = route_ids[r]; active = repeat_slot == 0 && tok == prev[0]; the guard's draw at temperature 0 is the argmax of
// the action scores (scores + 1, n_action entries) with ids == prev[0] masked to -inf (its Exp(1) draw is made by
// the caller, unused); route_tok = tokens[0] = (tok is an action id) ? (active ? ids[rep] : tok) : tok;
// triggered = active.
__global__ void __launch_bounds__(kT) route_guard_kernel(const float* scores, int n_route, const int64_t* route_ids,
                                                         int n_action, const int64_t* ids, int64_t action0,
                                                         const int64_t* prev, const int64_t* repeat_slot,
                                                         bool* triggered, int64_t* route_tok, int64_t* tokens) {
  __shared__ float wv[kT / 32];
  __shared__ int wi[kT / 32];
  __shared__ int s_r;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  pdl_wait();
  auto argmax = [&](auto val, int n) {   // first index of the maximum of val(i), i < n
    float bv = -INFINITY; int bi = 0x7fffffff;
    for (int i = tid; i < n; i += kT) {
      const float x = val(i);
      if (bi == 0x7fffffff || x > bv) { bv = x; bi = i; }   // i increases: ties keep the first
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (oi != 0x7fffffff && (bi == 0x7fffffff || ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
    }
    if (lane == 0) { wv[warp] = bv; wi[warp] = bi; }
    __syncthreads();
    if (tid == 0) {
      float xv = wv[0]; int xi = wi[0];
      for (int w = 1; w < kT / 32; ++w)
        if (wi[w] != 0x7fffffff && (xi == 0x7fffffff || wv[w] > xv || (wv[w] == xv && wi[w] < xi))) { xv = wv[w]; xi = wi[w]; }
      s_r = xi;
    }
    __syncthreads();
    const int r = s_r;
    __syncthreads();
    return r;
  };
  const int r = argmax([&](int i) { return scores[i]; }, n_route);
  const int64_t tok = route_ids[r];
  const int64_t pv = prev[0];
  const bool active = *repeat_slot == 0 && tok == pv;
  int64_t guarded = tok;
  if (active) {
    const int rep = argmax([&](int i) { return ids[i] == pv ? -INFINITY : scores[1 + i]; }, n_action);
    guarded = ids[rep];
  }
  if (tid == 0) {
    const bool is_action = tok >= action0 && tok < action0 + n_action;
    const int64_t out = is_action ? guarded : tok;
    *route_tok = out;
    tokens[0] = out;
    *triggered = active;
  }
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

extern "C" int frt_hy_topk_sample_guard(const float* scores, int N, int k, const float* temp, const float* q1,
                                        const float* q2, const int64_t* ids, int64_t* tokens, const int64_t* prev,
                                        const int64_t* repeat_slot, bool* triggered, int slot, int* next_id,
                                        cudaStream_t s, int pdl) {
  if (k < 2 || k > kMaxK || k >= N || N > kT * kMaxPerAll || slot < 0) return 1;
  SampleArgs a{scores, N, k, temp, q1, q2, ids, tokens, prev, repeat_slot, triggered, slot, next_id};
  if (N <= kT * 16) return rc_of(launch_k(topk_sample_guard_kernel<16>, dim3(1), dim3(kT), 0, s, pdl, a));
  return rc_of(launch_k(topk_sample_guard_kernel<32>, dim3(1), dim3(kT), 0, s, pdl, a));
}

extern "C" int frt_hy_route_guard(const float* scores, int n_route, const int64_t* route_ids, int n_action,
                                  const int64_t* ids, int64_t action0, const int64_t* prev, const int64_t* repeat_slot,
                                  bool* triggered, int64_t* route_tok, int64_t* tokens, cudaStream_t s, int pdl) {
  if (n_route < 1 || n_action < 1 || n_action + 1 > n_route) return 1;
  return rc_of(launch_k(route_guard_kernel, dim3(1), dim3(kT), 0, s, pdl, scores, n_route, route_ids, n_action, ids,
                        action0, prev, repeat_slot, triggered, route_tok, tokens));
}
