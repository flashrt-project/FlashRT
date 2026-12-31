// SPDX-License-Identifier: Apache-2.0
//
// DFlash 2's candidate selection (csrc/hybrid_sm120/dflash2.cu: df_topk1w + df_steps) for latency: the same selections,
// comparisons and sums, so the same drafts. What is gone is the waiting: every load of a phase is issued before the first
// one is used, a step's sixteen scores per candidate go through one butterfly together, and a step's block already takes
// the best successor of each possible predecessor, so the block that walks reads a word per state, not the score tables.
#include "hybrid_sm100/draft_select.h"
#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/launch.cuh"

namespace frt_hybrid {
namespace {
namespace dsel {

constexpr int kTopK = 16, kSlices = 128, kRank = 256;

// block (8 slices, row), a warp per slice: its 16 largest logits (value desc, then index asc) by a sorted list of M per
// lane and 16 warp argmax rounds, as df_topk1w_kernel
template <int M>
__global__ void __launch_bounds__(256) topk_slices_kernel(const float* __restrict__ logits, int V, float* __restrict__ pv,
                                                          int* __restrict__ pi) {
  pdl_wait();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int sl = blockIdx.x * 8 + warp, r = blockIdx.y;
  const int per = (V + kSlices - 1) / kSlices;
  const int lo = sl * per, hi = min(V, lo + per);
  float x0[M], v[M];
  int ix[M];
#pragma unroll
  for (int m = 0; m < M; ++m) {
    const int i = lo + lane + 32 * m;
    x0[m] = -INFINITY;
    if (i < hi) x0[m] = logits[(size_t)r * V + i];
  }
#pragma unroll
  for (int m = 0; m < M; ++m) { v[m] = -INFINITY; ix[m] = -1; }
#pragma unroll
  for (int m = 0; m < M; ++m) {
    float x = x0[m];
    int xi = lo + lane + 32 * m;
    if (!(x > -INFINITY)) continue;   // never recorded
#pragma unroll
    for (int k = 0; k < M; ++k)
      if (x > v[k] || (x == v[k] && xi < ix[k])) {
        const float tv = v[k]; const int ti = ix[k]; v[k] = x; ix[k] = xi; x = tv; xi = ti;
      }
  }
  float ov16[kTopK];
  int oi16[kTopK];
#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    float bv = v[0];
    int bi = ix[0], bl = lane;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      const int ol = __shfl_xor_sync(0xffffffffu, bl, o);
      if (ov > bv || (ov == bv && oi < bi) || (ov == bv && oi == bi && ol < bl)) { bv = ov; bi = oi; bl = ol; }
    }
    if (lane == bl) {                 // pop the head
#pragma unroll
      for (int m = 0; m + 1 < M; ++m) { v[m] = v[m + 1]; ix[m] = ix[m + 1]; }
      v[M - 1] = -INFINITY; ix[M - 1] = -1;
    }
    ov16[k] = bv;
    oi16[k] = bi;
  }
  if (lane < 4) {                     // 4 ranks a lane
    float4 f;
    int4 n;
    f.x = lane == 0 ? ov16[0] : lane == 1 ? ov16[4] : lane == 2 ? ov16[8] : ov16[12];
    f.y = lane == 0 ? ov16[1] : lane == 1 ? ov16[5] : lane == 2 ? ov16[9] : ov16[13];
    f.z = lane == 0 ? ov16[2] : lane == 1 ? ov16[6] : lane == 2 ? ov16[10] : ov16[14];
    f.w = lane == 0 ? ov16[3] : lane == 1 ? ov16[7] : lane == 2 ? ov16[11] : ov16[15];
    n.x = lane == 0 ? oi16[0] : lane == 1 ? oi16[4] : lane == 2 ? oi16[8] : oi16[12];
    n.y = lane == 0 ? oi16[1] : lane == 1 ? oi16[5] : lane == 2 ? oi16[9] : oi16[13];
    n.z = lane == 0 ? oi16[2] : lane == 1 ? oi16[6] : lane == 2 ? oi16[10] : oi16[14];
    n.w = lane == 0 ? oi16[3] : lane == 1 ? oi16[7] : lane == 2 ? oi16[11] : oi16[15];
    const size_t at = ((size_t)r * kSlices + sl) * kTopK + 4 * lane;
    *reinterpret_cast<float4*>(pv + at) = f;
    *reinterpret_cast<int4*>(pi + at) = n;
  }
}

struct Steps {
  const float* pv;
  const int* pi;
  int rows;
  const __nv_bfloat16* hid;       // [rows][256]
  const __nv_bfloat16* pred_cb;   // [V][256]
  const __nv_bfloat16* succ_cb;
  const long long* anchor;
  long long* drafts;              // [rows]
  float* top_vals;                // optional [rows][16]
  float softcap;
  const int* vmap;                // optional: logit column -> token id
  int* ids32;                     // optional [rows + 1]
  int2* next;                     // scratch [16][16]: (token, its candidate index) after predecessor candidate q
  int* counter;                   // zero; left zero
};

// one row's 16 candidates from its 128 sorted slice lists (df_merge_row_t's selections): vt / it [rank][slice]. A list's
// next entry is kept as its index, not as a rank to scale: with `h = ++head[q]; vt[h * 128 + ..]` ptxas 13.0 advanced the
// register before an address it had folded the increment into, and every second entry of a slice was skipped.
__device__ __forceinline__ void merge_row(const Steps& p, int row, const float* vt, const int* it, float* cv, int* ci,
                                          bool write_top) {
  const int lane = threadIdx.x & 31;
  int next[4];
  float hv[4];
  int hi[4];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    hv[q] = vt[lane + 32 * q];
    hi[q] = it[lane + 32 * q];
    next[q] = kSlices + lane + 32 * q;
  }
  for (int k = 0; k < kTopK; ++k) {
    float bv = -INFINITY;
    int bi = 0x7fffffff, bl = -1;
#pragma unroll
    for (int q = 0; q < 4; ++q)
      if (hv[q] > bv || (hv[q] == bv && hi[q] < bi)) { bv = hv[q]; bi = hi[q]; bl = q; }
    float wbv = bv;
    int wbi = bi, wlane = lane;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, wbv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, wbi, o);
      const int ol = __shfl_xor_sync(0xffffffffu, wlane, o);
      if (ov > wbv || (ov == wbv && oi < wbi)) { wbv = ov; wbi = oi; wlane = ol; }
    }
    if (lane == wlane && bl >= 0) {
#pragma unroll
      for (int q = 0; q < 4; ++q)
        if (q == bl) {
          const int at = next[q];
          const bool more = at < kTopK * kSlices;                 // an exhausted list is never the best again
          hv[q] = more ? vt[at] : -INFINITY;
          hi[q] = more ? it[at] : 0x7fffffff;
          next[q] = at + kSlices;
        }
    }
    if (lane == 0) {
      float val = wbv;
      if (p.softcap > 0.f) val = tanhf(val / p.softcap) * p.softcap;
      cv[k] = val;
      ci[k] = p.vmap ? p.vmap[wbi] : wbi;
      if (write_top && p.top_vals) p.top_vals[row * kTopK + k] = val;
    }
  }
}

// block s: step s of the walk
__global__ void __launch_bounds__(512, 1) steps_kernel(const __grid_constant__ Steps p) {
  __shared__ float cv[2][kTopK];
  __shared__ int ci[2][kTopK];
  __shared__ __align__(16) uint8_t pool[2 * kSlices * kTopK * 8];
  __shared__ __align__(16) float score[kTopK][kTopK];              // [predecessor][candidate]
  __shared__ int s_last;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, s = blockIdx.x;
  constexpr int N = kSlices * kTopK;
  float* lv = reinterpret_cast<float*>(pool);                       // [row s - 1, s][rank][slice]
  int* li = reinterpret_cast<int*>(pool + 2 * N * 4);
  pdl_wait();
  const long long anchor = *p.anchor;
  {
    float4 f[2];
    int4 n[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int row = s - 1 + h;
      if (row >= 0) {
        f[h] = reinterpret_cast<const float4*>(p.pv + (size_t)row * N)[tid];
        n[h] = reinterpret_cast<const int4*>(p.pi + (size_t)row * N)[tid];
      }
    }
    const int sl = tid / 4, k = (tid % 4) * 4;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float* a = lv + h * N + k * kSlices + sl;
      int* b = li + h * N + k * kSlices + sl;
      a[0] = f[h].x; a[kSlices] = f[h].y; a[2 * kSlices] = f[h].z; a[3 * kSlices] = f[h].w;
      b[0] = n[h].x; b[kSlices] = n[h].y; b[2 * kSlices] = n[h].z; b[3 * kSlices] = n[h].w;
    }
  }
  __syncthreads();
  if (warp == 0) merge_row(p, s, lv + N, li + N, cv[1], ci[1], true);
  if (warp == 1 && s > 0) merge_row(p, s - 1, lv, li, cv[0], ci[0], false);
  __syncthreads();
  // codebook rows: the predecessors' (step 0: the anchor's), the candidates' and the step's hidden projection
  __nv_bfloat16* spr = reinterpret_cast<__nv_bfloat16*>(pool);      // [16][256]
  const int np = s == 0 ? 1 : kTopK;
  uint4 cb_p = make_uint4(0, 0, 0, 0);
  const int q0 = tid / 32, u0 = tid % 32;                           // 16 rows x 32 units: a unit a thread
  if (q0 < np) cb_p = reinterpret_cast<const uint4*>(p.pred_cb + (size_t)(s == 0 ? anchor : (long long)ci[0][q0]) * kRank)[u0];
  // warp w: candidate w; a lane its columns lane + 32 i
  const __nv_bfloat16* su = p.succ_cb + (size_t)ci[1][warp] * kRank + lane;
  const __nv_bfloat16* hs = p.hid + (size_t)s * kRank + lane;
  __nv_bfloat16 rs[8], rh[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) { rs[i] = su[32 * i]; rh[i] = hs[32 * i]; }
  reinterpret_cast<uint4*>(spr + q0 * kRank)[u0] = cb_p;
  __syncthreads();
  float acc[kTopK];
#pragma unroll
  for (int q = 0; q < kTopK; ++q) {
    acc[q] = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      acc[q] = fmaf(__fmul_rn(bf2f(spr[q * kRank + lane + 32 * i]), bf2f(rh[i])), bf2f(rs[i]), acc[q]);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
#pragma unroll
    for (int q = 0; q < kTopK; ++q) acc[q] = __fadd_rn(acc[q], __shfl_xor_sync(0xffffffffu, acc[q], o));
  if (lane < kTopK) {                 // (every lane holds the sums: lane q stores predecessor q's)
    float v = acc[0];
#pragma unroll
    for (int q = 1; q < kTopK; ++q) v = lane == q ? acc[q] : v;
    score[lane][warp] = __fadd_rn(cv[1][warp], v);
  }
  __syncthreads();
  if (tid < np) {                     // the first maximum of each predecessor's row, as the walk takes it
    float r[kTopK];
#pragma unroll
    for (int c = 0; c < kTopK; ++c) r[c] = score[tid][c];
    int best = 0;
    float bv = r[0];
#pragma unroll
    for (int c = 1; c < kTopK; ++c) if (r[c] > bv) { best = c; bv = r[c]; }
    p.next[s * kTopK + tid] = make_int2(ci[1][best], best);
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) s_last = atomicAdd(p.counter, 1) == (int)gridDim.x - 1;
  __syncthreads();
  if (!s_last) return;
  __threadfence();
  int2* tab = reinterpret_cast<int2*>(pool);                        // [rows][16]
  if (tid < p.rows * kTopK) {         // (read past this SM's own copies of the lines)
    int2 e;
    asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];" : "=r"(e.x), "=r"(e.y) : "l"(p.next + tid));
    tab[tid] = e;
  }
  __syncthreads();
  if (tid == 0) {
    if (p.ids32) p.ids32[0] = (int)anchor;
    int q = 0;
    for (int st = 0; st < p.rows; ++st) {
      const int2 e = tab[st * kTopK + q];
      p.drafts[st] = e.x;
      if (p.ids32) p.ids32[1 + st] = e.x;
      q = e.y;
    }
    *p.counter = 0;
  }
}

}  // namespace dsel
}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

extern "C" int frt_hy_df_topk_v3(const float* logits, int rows, int V, int slices, float* pv, int* pi, const void* hid,
                                 const void* pred_cb, const void* succ_cb, const long long* anchor, long long* drafts,
                                 float* top_vals, int rank, float softcap, const int* vmap, int* ids32, void* scratch,
                                 cudaStream_t s, int pdl) {
  using namespace frt_hybrid::dsel;
  const int per = slices > 0 ? (V + slices - 1) / slices : 0;
  if (rows < 1 || rows > 16 || slices != kSlices || per > 256 || rank != kRank || !scratch) return 1;
  const dim3 g1(kSlices / 8, rows);
  cudaError_t e = per <= 128 ? launch_k(topk_slices_kernel<4>, g1, dim3(256), 0, s, pdl, logits, V, pv, pi)
                             : launch_k(topk_slices_kernel<8>, g1, dim3(256), 0, s, pdl, logits, V, pv, pi);
  if (e != cudaSuccess) return rc_of(e);
  int* sc = static_cast<int*>(scratch);
  Steps p{pv, pi, rows, (const __nv_bfloat16*)hid, (const __nv_bfloat16*)pred_cb, (const __nv_bfloat16*)succ_cb, anchor,
          drafts, top_vals, softcap, vmap, ids32, reinterpret_cast<int2*>(sc),
          sc + 16 * kTopK * kTopK + 16 * kTopK};   // the counter's word is frt_hy_df_topk_v2's
  return rc_of(launch_k(steps_kernel, dim3(rows), dim3(512), 0, s, pdl, p));
}
