// SPDX-License-Identifier: Apache-2.0
//
// DFlash 2 drafter operations over one block of B rows (anchor + masks) and its context ring.
//
// df_conv:      u = conv(x) (two-tap dynamic grouped convolution over the block rows):
//                 u[r][c] = (base[0][c] + coef[r][0][g(c)]) x[r][c] + (r >= 1) (base[1][c] + coef[r][1][g(c)]) x[r-1][c]
//               optional residual add (res = bf16(res + u)) and RMSNorm of the sum (plain weight) into out_norm.
// df_qk:        per (row, head): q / k RMSNorm (plain weight) + RoPE (rotate halves, token positions p + r), q to
//               q_out, k / v of the block written into the ring at slot (p + r) & (ring - 1).
// df_ctx:       the same for context rows (k from the K / V projection of fc(features)), positions first + r.
// df_topk:      per mask row the 16 largest logits (two passes: per-slice candidates, then a merge).
// df_select:    candidate selector, greedy walk from the anchor: scores[s][c] = logit[s][c] +
//               sum_r pred[prev][r] hid[s][r] succ[c][r]; prev = argmax; drafts[s] = cand[s][argmax].
// FP32 inside, BF16 between operations.
#include <cstdlib>

#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/hybrid_sm120.h"
#include "hybrid_sm120/launch.cuh"

namespace frt_hybrid {
namespace {

// ---------------------------------------------------------------------------------------------- conv (+ add + norm)
struct DfConv {
  const __nv_bfloat16* x;    // [B][H]
  int ldx;
  const __nv_bfloat16* coef; // [B][ldc]: side-major [2][taps][G]; this side's taps at coef + side_off
  int ldc, side_off;
  const __nv_bfloat16* base; // [taps][H] (this side)
  __nv_bfloat16* out;        // [B][H] conv output (or null when res is set)
  __nv_bfloat16* res;        // optional residual (in place): res = bf16(res + conv)
  const __nv_bfloat16* norm_w;  // optional: out_norm = rmsnorm(res) * w
  __nv_bfloat16* out_norm;
  int H, G, gs;
  float eps;
};

// Block per row, thread per 8 consecutive channels (16-byte loads; 8 | group size, so one group per thread).
__global__ void __launch_bounds__(1024) df_conv_kernel(const __grid_constant__ DfConv p) {
  __shared__ float red[32];
  const int r = blockIdx.x;
  const int c0 = threadIdx.x * 8;
  const bool on = c0 < p.H;
  pdl_wait();
  float v[8];
  float ss = 0.f;
  if (on) {
    const int g = c0 / p.gs;
    const float k0 = bf2f(p.coef[(size_t)r * p.ldc + p.side_off + g]);
    const uint4 xb = *reinterpret_cast<const uint4*>(p.x + (size_t)r * p.ldx + c0);
    const uint4 b0 = *reinterpret_cast<const uint4*>(p.base + c0);
    const __nv_bfloat16* xs = reinterpret_cast<const __nv_bfloat16*>(&xb);
    const __nv_bfloat16* bs0 = reinterpret_cast<const __nv_bfloat16*>(&b0);
    uint4 xp = make_uint4(0, 0, 0, 0), b1 = make_uint4(0, 0, 0, 0);
    float k1 = 0.f;
    if (r >= 1) {
      k1 = bf2f(p.coef[(size_t)r * p.ldc + p.side_off + p.G + g]);
      xp = *reinterpret_cast<const uint4*>(p.x + (size_t)(r - 1) * p.ldx + c0);
      b1 = *reinterpret_cast<const uint4*>(p.base + p.H + c0);
    }
    const __nv_bfloat16* xps = reinterpret_cast<const __nv_bfloat16*>(&xp);
    const __nv_bfloat16* bs1 = reinterpret_cast<const __nv_bfloat16*>(&b1);
    uint4 rb = make_uint4(0, 0, 0, 0);
    if (p.res) rb = *reinterpret_cast<const uint4*>(p.res + (size_t)r * p.H + c0);
    const __nv_bfloat16* rs = reinterpret_cast<const __nv_bfloat16*>(&rb);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float acc = (bf2f(bs0[i]) + k0) * bf2f(xs[i]);
      if (r >= 1) acc = fmaf(bf2f(bs1[i]) + k1, bf2f(xps[i]), acc);
      float u = round_bf16(acc);
      if (p.res) u = round_bf16(bf2f(rs[i]) + u);
      v[i] = u;
      ss += u * u;
    }
    uint4 o;
    o.x = pack_bf16x2(v[0], v[1]); o.y = pack_bf16x2(v[2], v[3]);
    o.z = pack_bf16x2(v[4], v[5]); o.w = pack_bf16x2(v[6], v[7]);
    __nv_bfloat16* dst = p.res ? p.res + (size_t)r * p.H : p.out + (size_t)r * p.H;
    *reinterpret_cast<uint4*>(dst + c0) = o;
  }
  if (p.norm_w) {
    ss = warp_sum(ss);
    const int nw = blockDim.x >> 5;
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < nw; ++i) t += red[i];
    const float inv = rsqrtf(t / p.H + p.eps);
    if (on) {
      const uint4 wb = *reinterpret_cast<const uint4*>(p.norm_w + c0);
      const __nv_bfloat16* ws = reinterpret_cast<const __nv_bfloat16*>(&wb);
      float n[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) n[i] = round_bf16(v[i] * inv) * bf2f(ws[i]);
      uint4 o;
      o.x = pack_bf16x2(n[0], n[1]); o.y = pack_bf16x2(n[2], n[3]);
      o.z = pack_bf16x2(n[4], n[5]); o.w = pack_bf16x2(n[6], n[7]);
      *reinterpret_cast<uint4*>(p.out_norm + (size_t)r * p.H + c0) = o;
    }
  }
}

// ---------------------------------------------------------------------------------------------- q / k prep
struct DfQk {
  const __nv_bfloat16* qkv;   // [R][ldq]: q (nh*D) at 0 (when q_out), k (nkv*D) at k_off, v (nkv*D) at v_off
  int ldq, k_off, v_off;
  const __nv_bfloat16* q_norm;
  const __nv_bfloat16* k_norm;
  __nv_bfloat16* q_out;       // [R][nh][D] (null: context rows, no queries)
  __nv_bfloat16* k_ring;      // [ring][nkv][D]
  __nv_bfloat16* v_ring;
  const long long* pos0;      // position of row 0
  long long* ring_pos;        // optional [ring]
  int nh, nkv, D, ring_mask, q_rows;
  const float* inv_freq;      // [D/2]
  float eps;
};

// block per (row, head): heads 0..nh-1 queries (when q_out), then nkv keys (+ values)
__global__ void __launch_bounds__(128) df_qk_kernel(const __grid_constant__ DfQk p) {
  __shared__ float red[4];
  __shared__ float xs[256];
  const int r = blockIdx.x, hh = blockIdx.y, d = threadIdx.x;
  const int nq = p.q_out ? p.nh : 0;
  const bool is_q = hh < nq;
  const int h = is_q ? hh : hh - nq;
  pdl_wait();
  const long long pos = *p.pos0 + r;
  const __nv_bfloat16* src = p.qkv + (size_t)r * p.ldq + (is_q ? (size_t)h * p.D : (size_t)p.k_off + (size_t)h * p.D);
  const float x = bf2f(src[d]);
  float ss = warp_sum(x * x);
  if ((d & 31) == 0) red[d >> 5] = ss;
  __syncthreads();
  ss = red[0] + red[1] + red[2] + red[3];
  const float y = round_bf16(x * rsqrtf(ss / p.D + p.eps)) * bf2f((is_q ? p.q_norm : p.k_norm)[d]);
  xs[d] = round_bf16(y);
  __syncthreads();
  const int half = p.D / 2;
  const int j = d < half ? d : d - half;
  const float f = (float)pos * p.inv_freq[j];
  const float c = round_bf16(cosf(f)), s = round_bf16(sinf(f));
  const float o = d < half ? xs[d] * c - xs[d + half] * s : xs[d] * c + xs[d - half] * s;
  if (is_q) {
    p.q_out[((size_t)r * p.nh + h) * p.D + d] = __float2bfloat16_rn(o);
  } else {
    const int slot = (int)(pos & p.ring_mask);
    p.k_ring[((size_t)slot * p.nkv + h) * p.D + d] = __float2bfloat16_rn(o);
    p.v_ring[((size_t)slot * p.nkv + h) * p.D + d] = p.qkv[(size_t)r * p.ldq + (size_t)p.v_off + (size_t)h * p.D + d];
    if (p.ring_pos && h == 0 && d == 0) p.ring_pos[slot] = pos;
  }
}

// ---------------------------------------------------------------------------------------------- top-k
constexpr int kTopK = 16;

// pass 1: block (row, slice) -> its 16 largest (value, index) in descending order. Each thread keeps its 4 best
// (exact unless one thread holds 5 of the slice's 16 largest), then 16 rounds of block argmax over 1024.
__global__ void __launch_bounds__(256) df_topk1_kernel(const float* __restrict__ logits, int V, int slices,
                                                       float* __restrict__ pv, int* __restrict__ pi) {
  __shared__ float sv[1024];
  __shared__ int si[1024];
  __shared__ float wv[8];
  __shared__ int wi[8], ws[8];
  pdl_wait();
  const int r = blockIdx.y, sl = blockIdx.x;
  const int per = (V + slices - 1) / slices;
  const int lo = sl * per, hi = min(V, lo + per);
  float b[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
  int bi[4] = {-1, -1, -1, -1};
  for (int i = lo + threadIdx.x; i < hi; i += 256) {
    float v = logits[(size_t)r * V + i];
    int ix = i;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      if (v > b[k]) { const float tv = b[k]; const int ti = bi[k]; b[k] = v; bi[k] = ix; v = tv; ix = ti; }
    }
  }
#pragma unroll
  for (int k = 0; k < 4; ++k) { sv[k * 256 + threadIdx.x] = b[k]; si[k * 256 + threadIdx.x] = bi[k]; }
  __syncthreads();
  for (int k = 0; k < kTopK; ++k) {
    float v = -INFINITY;
    int ix = 0x7fffffff, slot = -1;
    for (int t = threadIdx.x; t < 1024; t += 256) {
      const float c = sv[t];
      const int cidx = si[t];
      if (c > v || (c == v && cidx < ix)) { v = c; ix = cidx; slot = t; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, v, o);
      const int oi = __shfl_xor_sync(0xffffffffu, ix, o);
      const int os = __shfl_xor_sync(0xffffffffu, slot, o);
      if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; slot = os; }
    }
    if ((threadIdx.x & 31) == 0) { wv[threadIdx.x >> 5] = v; wi[threadIdx.x >> 5] = ix; ws[threadIdx.x >> 5] = slot; }
    __syncthreads();
    if (threadIdx.x == 0) {
      for (int w = 1; w < 8; ++w)
        if (wv[w] > v || (wv[w] == v && wi[w] < ix)) { v = wv[w]; ix = wi[w]; slot = ws[w]; }
      pv[((size_t)r * slices + sl) * kTopK + k] = v;
      pi[((size_t)r * slices + sl) * kTopK + k] = ix;
      if (slot >= 0) sv[slot] = -INFINITY;
    }
    __syncthreads();
  }
}

// pass 2 + selector: one block of 512 threads. Merge the slices' top-16 per row, then walk.
struct DfSelect {
  const float* pv;
  const int* pi;
  int slices, rows;
  const __nv_bfloat16* hid;     // [rows][rank] selector projection of the mask rows
  const __nv_bfloat16* pred_cb; // [V][rank]
  const __nv_bfloat16* succ_cb;
  const long long* anchor;      // [1]
  long long* drafts;            // [rows]
  float* top_vals;              // optional [rows][16]
  int rank;
  float softcap;
  const int* vmap;              // optional: logit column -> token id (draft vocabulary, ascending ids)
};

__global__ void __launch_bounds__(512) df_select_kernel(const __grid_constant__ DfSelect p) {
  __shared__ float cv[16][kTopK];
  __shared__ int ci[16][kTopK];
  __shared__ float sc[kTopK];
  __shared__ int prev_s;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  pdl_wait();
  // merge: warp w < rows takes row w; the slices' sorted lists merged 16 rounds (each lane owns slices
  // lane, lane + 32, ..; slices <= 128)
  if (warp < p.rows) {
    const float* v = p.pv + (size_t)warp * p.slices * kTopK;
    const int* ix = p.pi + (size_t)warp * p.slices * kTopK;
    int head[4] = {0, 0, 0, 0};
    for (int k = 0; k < kTopK; ++k) {
      float bv = -INFINITY;
      int bi = 0x7fffffff, bl = -1;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int sl = lane + 32 * q;
        if (sl < p.slices && head[q] < kTopK) {
          const float c = v[sl * kTopK + head[q]];
          const int cidx = ix[sl * kTopK + head[q]];
          if (c > bv || (c == bv && cidx < bi)) { bv = c; bi = cidx; bl = q; }
        }
      }
      float wbv = bv;
      int wbi = bi, wlane = lane;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, wbv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, wbi, o);
        const int ol = __shfl_xor_sync(0xffffffffu, wlane, o);
        if (ov > wbv || (ov == wbv && oi < wbi)) { wbv = ov; wbi = oi; wlane = ol; }
      }
      if (lane == wlane && bl >= 0) head[bl]++;
      if (lane == 0) {
        float val = wbv;
        if (p.softcap > 0.f) val = tanhf(val / p.softcap) * p.softcap;
        cv[warp][k] = val;
        ci[warp][k] = p.vmap ? p.vmap[wbi] : wbi;
        if (p.top_vals) p.top_vals[warp * kTopK + k] = val;
      }
    }
  }
  __syncthreads();
  // walk: step s, candidate c (16 warps): score = logit + sum_r pred[prev_tok][r] * hid[s][r] * succ[cand][r]
  long long prev_tok = *p.anchor;
  for (int s = 0; s < p.rows; ++s) {
    if (warp < kTopK) {
      const int cand = ci[s][warp];
      const __nv_bfloat16* pr = p.pred_cb + (size_t)prev_tok * p.rank;
      const __nv_bfloat16* hs = p.hid + (size_t)s * p.rank;
      const __nv_bfloat16* su = p.succ_cb + (size_t)cand * p.rank;
      float acc = 0.f;
      for (int k = lane; k < p.rank; k += 32) acc += bf2f(pr[k]) * bf2f(hs[k]) * bf2f(su[k]);
      acc = warp_sum(acc);
      if (lane == 0) sc[warp] = cv[s][warp] + acc;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      int best = 0;
      for (int c = 1; c < kTopK; ++c)
        if (sc[c] > sc[best]) best = c;
      prev_s = ci[s][best];
      p.drafts[s] = prev_s;
    }
    __syncthreads();
    prev_tok = prev_s;
  }
}

// ---------------------------------------------------------------------------------------------- top-k, fast form
// Same outputs as df_topk1_kernel + df_select_kernel (bitwise: the same selections, comparisons and sums), fewer
// serial steps. Pass 1: a warp per (row, slice); a lane keeps all its <= M elements sorted (value desc, then index
// asc, as the per-thread insertion of df_topk1: strict > in index order; non-finite-greater values are skipped),
// then 16 warp argmax rounds (exhausted lanes offer (-inf, -1), df_topk1's padding). Exact when the slice has at
// most 32 M elements; df_topk1 is exact while no thread holds more than one element (slices of <= 256): the same.
template <int M>
__global__ void __launch_bounds__(256) df_topk1w_kernel(const float* __restrict__ logits, int V, int slices,
                                                        float* __restrict__ pv, int* __restrict__ pi) {
  pdl_wait();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int sl = blockIdx.x * 8 + warp, r = blockIdx.y;
  if (sl >= slices) return;
  const int per = (V + slices - 1) / slices;
  const int lo = sl * per, hi = min(V, lo + per);
  float v[M];
  int ix[M];
#pragma unroll
  for (int m = 0; m < M; ++m) { v[m] = -INFINITY; ix[m] = -1; }
#pragma unroll
  for (int m = 0; m < M; ++m) {
    const int i = lo + lane + 32 * m;
    float x = i < hi ? logits[(size_t)r * V + i] : -INFINITY;
    if (!(x > -INFINITY)) continue;   // as df_topk1: never recorded
    int xi = i;
#pragma unroll
    for (int k = 0; k < M; ++k)
      if (x > v[k] || (x == v[k] && xi < ix[k])) {
        const float tv = v[k]; const int ti = ix[k]; v[k] = x; ix[k] = xi; x = tv; xi = ti;
      }
  }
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
    if (lane == bl) {  // pop the head
#pragma unroll
      for (int m = 0; m + 1 < M; ++m) { v[m] = v[m + 1]; ix[m] = ix[m + 1]; }
      v[M - 1] = -INFINITY; ix[M - 1] = -1;
    }
    if (lane == 0) {
      pv[((size_t)r * slices + sl) * kTopK + k] = bv;
      pi[((size_t)r * slices + sl) * kTopK + k] = bi;
    }
  }
}

// Pass 2, one block per step s: df_select_kernel's merge (verbatim) of rows s - 1 and s, then the scores of
// step s for every possible previous token (step 0: the anchor; else step s - 1's 16 candidates) with the same
// per-score dot product and sum, from shared-memory copies of the codebook rows; scratch: tab [16][16][16],
// ci [16][16]. Pass 3 (one thread): df_select_kernel's walk over the table.
// v / ix: the row's slice lists (global or a shared-memory copy)
__device__ __forceinline__ void df_merge_row(const DfSelect& p, int row, const float* v, const int* ix, float* cv,
                                             int* ci, bool write_top) {
  const int lane = threadIdx.x & 31;
  int head[4] = {0, 0, 0, 0};
  for (int k = 0; k < kTopK; ++k) {
    float bv = -INFINITY;
    int bi = 0x7fffffff, bl = -1;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int sl = lane + 32 * q;
      if (sl < p.slices && head[q] < kTopK) {
        const float c = v[sl * kTopK + head[q]];
        const int cidx = ix[sl * kTopK + head[q]];
        if (c > bv || (c == bv && cidx < bi)) { bv = c; bi = cidx; bl = q; }
      }
    }
    float wbv = bv;
    int wbi = bi, wlane = lane;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, wbv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, wbi, o);
      const int ol = __shfl_xor_sync(0xffffffffu, wlane, o);
      if (ov > wbv || (ov == wbv && oi < wbi)) { wbv = ov; wbi = oi; wlane = ol; }
    }
    if (lane == wlane && bl >= 0) head[bl]++;
    if (lane == 0) {
      float val = wbv;
      if (p.softcap > 0.f) val = tanhf(val / p.softcap) * p.softcap;
      cv[k] = val;
      ci[k] = p.vmap ? p.vmap[wbi] : wbi;
      if (write_top && p.top_vals) p.top_vals[row * kTopK + k] = val;
    }
  }
}

// df_merge_row on a shared copy transposed to [rank k][slice] (conflict-free), the 4 list heads of a lane kept in
// registers (only the popped list's next entry is read): the same selections.
__device__ __forceinline__ void df_merge_row_t(const DfSelect& p, int row, const float* vt, const int* it, float* cv,
                                               int* ci, bool write_top) {
  const int lane = threadIdx.x & 31;
  const int S = p.slices;
  int head[4] = {0, 0, 0, 0};
  float hv[4];
  int hi[4];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int sl = lane + 32 * q;
    const bool ok = sl < S;
    hv[q] = ok ? vt[sl] : -INFINITY;
    hi[q] = ok ? it[sl] : 0x7fffffff;
    if (!ok) head[q] = kTopK;
  }
  for (int k = 0; k < kTopK; ++k) {
    float bv = -INFINITY;
    int bi = 0x7fffffff, bl = -1;
#pragma unroll
    for (int q = 0; q < 4; ++q)
      if (head[q] < kTopK && (hv[q] > bv || (hv[q] == bv && hi[q] < bi))) { bv = hv[q]; bi = hi[q]; bl = q; }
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
          const int h = ++head[q];
          const int sl = lane + 32 * q;
          if (h < kTopK) { hv[q] = vt[h * S + sl]; hi[q] = it[h * S + sl]; }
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

constexpr int kRankMax = 256;

// scratch: tab float [16][16][16], ci int [16][16], counter int (zero; left zero)
__global__ void __launch_bounds__(512) df_steps_kernel(const __grid_constant__ DfSelect p, float* __restrict__ gtab,
                                                       int* __restrict__ gci, int* __restrict__ counter, int dbg) {
  __shared__ float cv[2][kTopK];
  __shared__ int ci[2][kTopK];
  __shared__ __align__(16) uint8_t pool[2 * 128 * kTopK * 8];   // slice lists of rows s - 1, s; then codebook rows
  __shared__ int s_last;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int s = blockIdx.x;
  float* lv = reinterpret_cast<float*>(pool);                    // [2][slices * 16]
  int* li = reinterpret_cast<int*>(pool + 2 * 128 * kTopK * 4);  // [2][slices * 16]
  pdl_wait();
  const int n = p.slices * kTopK;
  for (int t = threadIdx.x; t < 2 * n; t += blockDim.x) {   // transposed: [k][slice]
    const int h = t / n, e = t % n;
    const int row = s - 1 + h;
    if (row < 0) continue;
    const int sl = e / kTopK, k = e % kTopK;
    lv[h * n + k * p.slices + sl] = p.pv[(size_t)row * n + e];
    li[h * n + k * p.slices + sl] = p.pi[(size_t)row * n + e];
  }
  __syncthreads();
  if (dbg & 1) {   // timing experiments only (wrong results): no merge
    if (threadIdx.x < kTopK) { cv[1][threadIdx.x] = lv[n + threadIdx.x]; ci[1][threadIdx.x] = li[n + threadIdx.x];
                               cv[0][threadIdx.x] = lv[threadIdx.x]; ci[0][threadIdx.x] = li[threadIdx.x]; }
  } else {
    if (warp == 0) df_merge_row_t(p, s, lv + n, li + n, cv[1], ci[1], true);
    if (warp == 1 && s > 0) df_merge_row_t(p, s - 1, lv, li, cv[0], ci[0], false);
  }
  __syncthreads();
  __nv_bfloat16* spr = reinterpret_cast<__nv_bfloat16*>(pool);   // [16][rank]
  __nv_bfloat16* ssu = spr + kTopK * kRankMax;                    // [16][rank]
  __nv_bfloat16* shs = ssu + kTopK * kRankMax;                    // [rank]
  const int np = s == 0 ? 1 : kTopK;
  const long long anchor = *p.anchor;
  const int r8 = p.rank / 8;
  for (int t = threadIdx.x; t < kTopK * r8; t += blockDim.x) {
    const int c = t / r8, k = (t % r8) * 8;
    *reinterpret_cast<uint4*>(ssu + c * kRankMax + k) =
        *reinterpret_cast<const uint4*>(p.succ_cb + (size_t)ci[1][c] * p.rank + k);
    if (c < np)
      *reinterpret_cast<uint4*>(spr + c * kRankMax + k) =
          *reinterpret_cast<const uint4*>(p.pred_cb + (size_t)(s == 0 ? anchor : (long long)ci[0][c]) * p.rank + k);
    if (c == 0) *reinterpret_cast<uint4*>(shs + k) = *reinterpret_cast<const uint4*>(p.hid + (size_t)s * p.rank + k);
  }
  __syncthreads();
  for (int t = warp; t < ((dbg & 2) ? 0 : np * kTopK); t += 16) {
    const int q = t / kTopK, c = t % kTopK;
    float acc = 0.f;
    for (int k = lane; k < p.rank; k += 32)
      acc += bf2f(spr[q * kRankMax + k]) * bf2f(shs[k]) * bf2f(ssu[c * kRankMax + k]);
    acc = warp_sum(acc);
    if (lane == 0) gtab[(s * kTopK + q) * kTopK + c] = cv[1][c] + acc;
  }
  if (threadIdx.x < kTopK) gci[s * kTopK + threadIdx.x] = ci[1][threadIdx.x];
  // the last block walks: df_select_kernel's walk over the tables
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) s_last = atomicAdd(counter, 1) == (int)gridDim.x - 1;
  __syncthreads();
  if (!s_last || (dbg & 4)) { if (s_last && threadIdx.x == 0) *counter = 0; return; }
  __threadfence();
  float* tt = reinterpret_cast<float*>(pool);                     // [rows][16][16]
  int* tc = reinterpret_cast<int*>(pool + 16 * kTopK * kTopK * 4); // [rows][16]
  for (int t = threadIdx.x; t < p.rows * kTopK * kTopK; t += blockDim.x) tt[t] = __ldcg(gtab + t);
  for (int t = threadIdx.x; t < p.rows * kTopK; t += blockDim.x) tc[t] = __ldcg(gci + t);
  __syncthreads();
  if (threadIdx.x == 0) {
    int q = 0;
    for (int st = 0; st < p.rows; ++st) {
      const float* row = tt + (st * kTopK + q) * kTopK;
      float r[kTopK];
#pragma unroll
      for (int c = 0; c < kTopK; ++c) r[c] = row[c];
      int best = 0;
      float bv = r[0];
#pragma unroll
      for (int c = 1; c < kTopK; ++c)
        if (r[c] > bv) { best = c; bv = r[c]; }
      p.drafts[st] = tc[st * kTopK + best];
      q = best;
    }
    *counter = 0;
  }
}

// ---------------------------------------------------------------------------------------------- round bookkeeping
// The integer steps of a verify round (Ora stops), in place of the round program's torch ops. prep: a draft after an
// <|im_end|> draft becomes \n (decided on the drafts as drafted), ids = [anchor, drafts] (int32).
__global__ void df_round_prep_kernel(long long* drafts, const long long* anchor, int* ids, int n, long long im_end,
                                     long long nl) {
  pdl_wait();
  const int i = threadIdx.x;
  long long d = i < n ? drafts[i] : 0;
  const long long pd = (i > 0 && i < n) ? drafts[i - 1] : -1;
  __syncwarp();
  if (i < n) {
    if (pd == im_end) d = nl;
    drafts[i] = d;
    ids[1 + i] = (int)d;
  }
  if (i == 0) ids[0] = (int)*anchor;
}

// accept: a = accepted drafts (leading matches with the target tokens am), the first accepted <|im_end|> / done,
// kept rows, finish code and bonus token as the round program computes them; n_commit, stat [kept, a, finish, bonus,
// drafts], the next anchor, old_len = kv_len.
__global__ void df_round_accept_kernel(const long long* am, const long long* drafts, int B, long long im_end,
                                       long long done, int* n_commit, long long* stat, long long* anchor,
                                       const int* kv_len, long long* old_len) {
  __shared__ long long sd[32], sa[32];
  pdl_wait();
  const int n = B - 1, i = threadIdx.x;
  if (i < n) sd[i] = drafts[i];
  if (i < B) sa[i] = am[i];
  __syncthreads();
  if (i < n) stat[4 + i] = sd[i];
  if (i != 0) return;
  int a = 0;
  while (a < n && sd[a] == sa[a]) ++a;
  const long long big = 1 << 20;
  long long first_end = big, first_done = big;
  for (int k = a - 1; k >= 0; --k) {
    if (sd[k] == im_end) first_end = k;
    if (sd[k] == done) first_done = k;
  }
  const long long bonus = sa[a];
  long long kept = a + 1;
  const bool end_first = first_end < first_done;
  if (end_first && first_end < B - 2) kept = first_end + 3;
  else if (end_first && first_end == B - 2) kept = B;
  if (!end_first && first_done < big) kept = first_done + 1;
  const long long finish = (end_first && first_end < B - 2) ? 1
                         : end_first                         ? 2
                         : first_done < big                  ? 3
                         : bonus == im_end                   ? 4
                         : bonus == done                     ? 3
                                                             : 0;
  *n_commit = (int)kept;
  stat[0] = kept; stat[1] = a; stat[2] = finish; stat[3] = bonus;
  *anchor = bonus;
  *old_len = *kv_len;
}

// advance: kv_len += n_commit, pos += n_commit, anchor_pos = kv_len
__global__ void df_round_advance_kernel(int* kv_len, int* pos, const int* n_commit, long long* anchor_pos) {
  pdl_wait();
  if (threadIdx.x != 0) return;
  const int k = *kv_len + *n_commit;
  *kv_len = k;
  *pos += *n_commit;
  *anchor_pos = k;
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

extern "C" {

int frt_hy_df_conv(const void* x, int ldx, const void* coef, int ldc, int side_off, const void* base, void* out,
                   void* res, const void* norm_w, void* out_norm, int B, int H, int G, float eps, cudaStream_t s,
                   int pdl) {
  if (H % G || (H / G) % 8 || H % 8 || H > 8 * 1024 || ldx % 8) return 1;
  DfConv p{(const __nv_bfloat16*)x, ldx, (const __nv_bfloat16*)coef, ldc, side_off, (const __nv_bfloat16*)base,
           (__nv_bfloat16*)out, (__nv_bfloat16*)res, (const __nv_bfloat16*)norm_w, (__nv_bfloat16*)out_norm, H, G,
           H / G, eps};
  const int threads = ((H / 8 + 31) / 32) * 32;
  return rc_of(launch_k(df_conv_kernel, dim3(B), dim3(threads), 0, s, pdl, p));
}

int frt_hy_df_qk(const void* qkv, int ldq, int k_off, int v_off, const void* q_norm, const void* k_norm, void* q_out,
                 void* k_ring, void* v_ring, const long long* pos0, long long* ring_pos, int R, int nh, int nkv, int D,
                 int ring, const float* inv_freq, float eps, cudaStream_t s, int pdl) {
  if (D != 128 || (ring & (ring - 1))) return 1;
  DfQk p{(const __nv_bfloat16*)qkv, ldq, k_off, v_off, (const __nv_bfloat16*)q_norm, (const __nv_bfloat16*)k_norm,
         (__nv_bfloat16*)q_out, (__nv_bfloat16*)k_ring, (__nv_bfloat16*)v_ring, pos0, ring_pos, nh, nkv, D,
         ring - 1, R, inv_freq, eps};
  return rc_of(launch_k(df_qk_kernel, dim3(R, (q_out ? nh : 0) + nkv), dim3(128), 0, s, pdl, p));
}

int frt_hy_df_topk(const float* logits, int rows, int V, int slices, float* pv, int* pi, const void* hid,
                   const void* pred_cb, const void* succ_cb, const long long* anchor, long long* drafts,
                   float* top_vals, int rank, float softcap, cudaStream_t s, int pdl) {
  return frt_hy_df_topk_v(logits, rows, V, slices, pv, pi, hid, pred_cb, succ_cb, anchor, drafts, top_vals, rank,
                          softcap, nullptr, s, pdl);
}

int frt_hy_df_topk_v(const float* logits, int rows, int V, int slices, float* pv, int* pi, const void* hid,
                     const void* pred_cb, const void* succ_cb, const long long* anchor, long long* drafts,
                     float* top_vals, int rank, float softcap, const int* vmap, cudaStream_t s, int pdl) {
  if (rows > 16 || slices > 128) return 1;
  int rc = rc_of(launch_k(df_topk1_kernel, dim3(slices, rows), dim3(256), 0, s, pdl, logits, V, slices, pv, pi));
  if (rc) return rc;
  DfSelect p{pv, pi, slices, rows, (const __nv_bfloat16*)hid, (const __nv_bfloat16*)pred_cb,
             (const __nv_bfloat16*)succ_cb, anchor, drafts, top_vals, rank, softcap, vmap};
  return rc_of(launch_k(df_select_kernel, dim3(1), dim3(512), 0, s, pdl, p));
}

int frt_hy_df_topk_v2(const float* logits, int rows, int V, int slices, float* pv, int* pi, const void* hid,
                      const void* pred_cb, const void* succ_cb, const long long* anchor, long long* drafts,
                      float* top_vals, int rank, float softcap, const int* vmap, void* scratch, cudaStream_t s,
                      int pdl) {
  const int per = slices > 0 ? (V + slices - 1) / slices : 0;
  if (rows > 16 || slices > 128 || per > 256 || rank > kRankMax || rank % 8 || !scratch)
    return frt_hy_df_topk_v(logits, rows, V, slices, pv, pi, hid, pred_cb, succ_cb, anchor, drafts, top_vals, rank,
                            softcap, vmap, s, pdl);
  const dim3 g1((slices + 7) / 8, rows);
  const int M = (per + 31) / 32;
  cudaError_t e;
  if (M <= 4) e = launch_k(df_topk1w_kernel<4>, g1, dim3(256), 0, s, pdl, logits, V, slices, pv, pi);
  else e = launch_k(df_topk1w_kernel<8>, g1, dim3(256), 0, s, pdl, logits, V, slices, pv, pi);
  if (e != cudaSuccess) return rc_of(e);
  DfSelect p{pv, pi, slices, rows, (const __nv_bfloat16*)hid, (const __nv_bfloat16*)pred_cb,
             (const __nv_bfloat16*)succ_cb, anchor, drafts, top_vals, rank, softcap, vmap};
  float* gtab = static_cast<float*>(scratch);
  int* gci = reinterpret_cast<int*>(gtab + 16 * kTopK * kTopK);
  static const int dbg = getenv("FRT_DF_DBG") ? atoi(getenv("FRT_DF_DBG")) : 0;   // timing experiments only
  return rc_of(launch_k(df_steps_kernel, dim3(rows), dim3(512), 0, s, pdl, p, gtab, gci, gci + 16 * kTopK, dbg));
}

int frt_hy_df_round_prep(long long* drafts, const long long* anchor, int* ids, int n, long long im_end, long long nl,
                         cudaStream_t s, int pdl) {
  if (n < 1 || n > 31) return 1;
  return rc_of(launch_k(df_round_prep_kernel, dim3(1), dim3(32), 0, s, pdl, drafts, anchor, ids, n, im_end, nl));
}

int frt_hy_df_round_accept(const long long* am, const long long* drafts, int B, long long im_end, long long done,
                           int* n_commit, long long* stat, long long* anchor, const int* kv_len, long long* old_len,
                           cudaStream_t s, int pdl) {
  if (B < 2 || B > 32) return 1;
  return rc_of(launch_k(df_round_accept_kernel, dim3(1), dim3(32), 0, s, pdl, am, drafts, B, im_end, done, n_commit,
                        stat, anchor, kv_len, old_len));
}

int frt_hy_df_round_advance(int* kv_len, int* pos, const int* n_commit, long long* anchor_pos, cudaStream_t s,
                            int pdl) {
  return rc_of(launch_k(df_round_advance_kernel, dim3(1), dim3(32), 0, s, pdl, kv_len, pos, n_commit, anchor_pos));
}

}  // extern "C"
