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
// Lazy fold (frt_hy_gdn_conv_lazy / frt_hy_gdn_recur_lazy): a verification first folds the *pn rows the previous
// verification accepted (kept in another buffer) and then peeks its own rows, in the same kernels: the same
// per-row arithmetic as FOLD then PEEK, without the separate fold launches. The recurrence kernel also folds the
// conv state (after the conv kernel, which reads it, has finished).
#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/hybrid_sm120.h"
#include "hybrid_sm120/launch.cuh"

namespace frt_hybrid {
namespace {

constexpr int kDk = 128, kDv = 128, kCols = 16, kChunk = 8;

// Outputs: block per (row, group of 128 channels), 64 threads x 2 channels, fully parallel; reads the state for
// rows < 3, never writes it. Groups 0 .. kh-1 are q heads, kh .. 2kh-1 k heads: their conv outputs (BF16, as the
// reference) are l2-normalised in FP32 (q also scaled by 1/sqrt(Dk)) and written as FP32 qk[r][group][128].
// The remaining groups are v: BF16 to v_out[r][..]. STATE1 (one committed row, grid y = 1): each thread then advances
// the conv state of its own two channels (the inputs it read), so no separate state kernel is needed.
template <bool STATE1 = false>
__global__ void __launch_bounds__(64) gdn_conv_kernel(const __nv_bfloat16* __restrict__ x, int ldx,
                                                      const __nv_bfloat16* __restrict__ w,  // [C][4]
                                                      const __nv_bfloat16* __restrict__ state,  // [3][C]
                                                      float* __restrict__ qk, __nv_bfloat16* __restrict__ vout,
                                                      int ldv, int C, int kh,
                                                      const __nv_bfloat16* __restrict__ px, int ldpx,  // pending rows
                                                      const int* __restrict__ pn) {
  __shared__ float red[2];
  const int grp = blockIdx.x, r = blockIdx.y;
  const int c = grp * 128 + threadIdx.x * 2;
  float wv[2][4];
#pragma unroll
  for (int j = 0; j < 2; ++j)
#pragma unroll
    for (int i = 0; i < 4; ++i) wv[j][i] = bf2f(w[(c + j) * 4 + i]);
  pdl_wait();
  const int n = pn ? *pn : 0;   // inputs before row 0: [state (3), pending (n)]
  float s[4][2];
  __nv_bfloat162 raw[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int rr = r - 3 + i, pi = n + rr;
    const __nv_bfloat162 v = rr >= 0 ? *reinterpret_cast<const __nv_bfloat162*>(x + (size_t)rr * ldx + c)
                             : pi >= 0 ? *reinterpret_cast<const __nv_bfloat162*>(px + (size_t)pi * ldpx + c)
                                       : *reinterpret_cast<const __nv_bfloat162*>(state + (size_t)(3 + pi) * C + c);
    raw[i] = v;
    s[i][0] = __low2float(v);
    s[i][1] = __high2float(v);
  }
  if constexpr (STATE1) {   // [state 1, state 2, x 0]: as gdn_conv_state_kernel for one committed row
#pragma unroll
    for (int j = 0; j < 3; ++j)
      *reinterpret_cast<__nv_bfloat162*>(const_cast<__nv_bfloat16*>(state) + (size_t)j * C + c) = raw[j + 1];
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
  // lazy fold (PEEK only): *pn rows of the previous verification first (same layouts as qk / v / ab), and the conv
  // state folded by the same rows (pre-conv inputs cx [n][ldcx], state cstate [3][C])
  const float* qk_p;
  const __nv_bfloat16* v_p;
  const __nv_bfloat16* ab_p;
  const int* pn;
  const __nv_bfloat16* cx;
  int ldcx;
  __nv_bfloat16* cstate;
  int C;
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
  // The state is written by earlier kernels of the stream (the previous chunk's COMMIT, a FOLD): read after the
  // wait. Lazy fold (verification cycles, each ended by a host synchronization): the last writer of the state is a
  // previous cycle's kernel, so it is read before the wait.
  float S[16];
  auto load_state = [&] {
    const float4* s4 = reinterpret_cast<const float4*>(st);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float4 v = s4[i];
      S[4 * i] = v.x; S[4 * i + 1] = v.y; S[4 * i + 2] = v.z; S[4 * i + 3] = v.w;
    }
  };
  if (p.pn) load_state();
  pdl_wait();
  if (!p.pn) load_state();
  // rows 0 .. np-1: the pending rows (lazy fold), then the call's own rows
  const int np = p.pn ? *p.pn : 0;
  const int R = np + (p.mode == FRT_HY_FOLD ? *p.nrows : p.R);
  auto stage = [&](int buf, int r0) {
    const int nr = min(kChunk, R - r0);
    RecurSmem& m = sm[buf];
    // q, k rows of this k-head: 2 x nr x 32 chunks of 16 bytes
    for (int c = tid; c < nr * 64; c += 128) {
      const int j = c >> 6, part = c & 63, which = part >> 5, cc = part & 31;
      const int vr = r0 + j;
      const float* qkb = vr < np ? p.qk_p + (size_t)vr * 2 * p.kh * kDk : p.qk + (size_t)(vr - np) * 2 * p.kh * kDk;
      const float* src = qkb + ((size_t)which * p.kh + khead) * kDk + cc * 4;
      const int off = (cc >> 2) * kSegLd + (cc & 3) * 4;
      cp_async16((which ? &m.kn[j][off] : &m.qn[j][off]), src);
    }
    if (tid < nr) {
      const int j = tid, vr = r0 + j;
      const __nv_bfloat16* abr = vr < np ? p.ab_p + (size_t)vr * p.lda : p.ab + (size_t)(vr - np) * p.lda;
      float a = bf2f(abr[h]), b = bf2f(abr[p.vh + h]);
      if (p.ab_lo) { a += bf2f(abr[p.ab_lo + h]); b += bf2f(abr[p.ab_lo + p.vh + h]); }
      const float xa = a + dtb;
      const float sp = xa > 20.f ? xa : log1pf(expf(xa));
      m.gg[j] = expf(nea * sp);
      m.bb[j] = round_bf16(1.f / (1.f + expf(-b)));
    }
    for (int c = tid; c < nr * kCols; c += 128) {
      const int j = c / kCols, k = c % kCols, vr = r0 + j;
      const __nv_bfloat16* vb = vr < np ? p.v_p + (size_t)vr * p.ldv : p.v + (size_t)(vr - np) * p.ldv;
      m.vv[j][k] = bf2f(vb[h * kDv + cb * kCols + k]);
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
      const int vr = r0 + j;
      if (p.mode != FRT_HY_FOLD && vr >= np) {
        float o = (o0 + o1) + (o2 + o3);
        o += __shfl_xor_sync(0xffffffffu, o, 1);
        o += __shfl_xor_sync(0xffffffffu, o, 2);
        o += __shfl_xor_sync(0xffffffffu, o, 4);
        if (seg == 0) p.out[((size_t)(vr - np) * p.vh + h) * kDv + cb * kCols + col] = __float2bfloat16_rn(o);
      }
      if (vr == np - 1) {   // the pending rows are folded: their state is committed
        float4* s4 = reinterpret_cast<float4*>(st);
#pragma unroll
        for (int i = 0; i < 4; ++i) s4[i] = make_float4(S[4 * i], S[4 * i + 1], S[4 * i + 2], S[4 * i + 3]);
      }
    }
    __syncthreads();
  }
  if (p.mode != FRT_HY_PEEK) {
    float4* s4 = reinterpret_cast<float4*>(st);
#pragma unroll
    for (int i = 0; i < 4; ++i) s4[i] = make_float4(S[4 * i], S[4 * i + 1], S[4 * i + 2], S[4 * i + 3]);
  }
  if (np > 0) {   // conv state folded by the pending rows (the conv kernel before this one has read it): every
                  // channel once across the grid
    const int nthr = gridDim.x * gridDim.y * 128;
    for (int c = (blockIdx.y * gridDim.x + blockIdx.x) * 128 + tid; c < p.C; c += nthr) {
      __nv_bfloat16 v[3];
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        const int src = np - 3 + j;
        v[j] = src >= 0 ? p.cx[(size_t)src * p.ldcx + c] : p.cstate[(size_t)(3 + src) * p.C + c];
      }
#pragma unroll
      for (int j = 0; j < 3; ++j) p.cstate[(size_t)j * p.C + c] = v[j];
    }
  }
}


// Fold the first *nrows verification rows into the states of every layer in one launch (the work of FOLD:
// gdn_conv_state_kernel + gdn_recur_kernel per layer, the same per-row arithmetic, so the same bytes). Block per
// (layer, hpb consecutive v-heads); a head's k / v / gate rows are staged once and its 8 column blocks folded in
// turn, the next column block's state loaded while the current one is folded. Few blocks on purpose: it runs on a
// side branch beside other work and should take little of the SMs.
struct FoldLayers {
  const float* qk; long long qk_ls; int qk_ld;           // [layer][row][qk_ld]: k of k-head x at (kh + x) * Dk
  const __nv_bfloat16* v; long long v_ls; int ldv;        // [layer][row][ldv]
  const __nv_bfloat16* ab; long long ab_ls; int lda; int ab_lo;
  const float* nea; const float* dtb;                     // [layer][vh]
  float* state;                                           // [layer][vh][Dv][Dk]
  const __nv_bfloat16* cx; long long cx_ls; int ldcx;     // pre-conv rows [layer][row][ldcx]
  __nv_bfloat16* cstate; int C;                           // [layer][3][C]
  const int* nrows;
  int kh, vh, hpb;
};

__global__ void __launch_bounds__(128) gdn_fold_layers_kernel(const __grid_constant__ FoldLayers p) {
  constexpr int kRows = 16;   // verification rows at most
  __shared__ __align__(16) float kn[kRows][8 * kSegLd];
  __shared__ float vv[kRows][kDv];
  __shared__ float gg[kRows], bb[kRows];
  const int bpl = p.vh / p.hpb, layer = blockIdx.x / bpl, part = blockIdx.x % bpl;
  const int tid = threadIdx.x, col = tid >> 3, seg = tid & 7;
  pdl_wait();
  const int n = min(*p.nrows, kRows);
  if (n <= 0) return;
  // conv state: the last 3 inputs after the n rows (this layer's channels split over its blocks)
  {
    const __nv_bfloat16* cx = p.cx + (size_t)layer * p.cx_ls;
    __nv_bfloat16* cs = p.cstate + (size_t)layer * 3 * p.C;
    for (int c = part * 128 + tid; c < p.C; c += bpl * 128) {
      __nv_bfloat16 v[3];
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        const int src = n - 3 + j;
        v[j] = src >= 0 ? cx[(size_t)src * p.ldcx + c] : cs[(size_t)(3 + src) * p.C + c];
      }
#pragma unroll
      for (int j = 0; j < 3; ++j) cs[(size_t)j * p.C + c] = v[j];
    }
  }
  const float* qk = p.qk + (size_t)layer * p.qk_ls;
  const __nv_bfloat16* vrow = p.v + (size_t)layer * p.v_ls;
  const __nv_bfloat16* ab = p.ab + (size_t)layer * p.ab_ls;
  float* st_l = p.state + (size_t)layer * p.vh * kDv * kDk;
  constexpr int kBlocks = kDv / kCols;
  for (int hh = 0; hh < p.hpb; ++hh) {
    const int h = part * p.hpb + hh, khead = h / (p.vh / p.kh);
    const float nea = p.nea[layer * p.vh + h], dtb = p.dtb[layer * p.vh + h];
    __syncthreads();
    for (int c = tid; c < n * 32; c += 128) {   // k rows of the k-head: n x 32 chunks of 16 bytes
      const int j = c >> 5, cc = c & 31;
      const float* src = qk + (size_t)j * p.qk_ld + ((size_t)p.kh + khead) * kDk + cc * 4;
      cp_async16(&kn[j][(cc >> 2) * kSegLd + (cc & 3) * 4], src);
    }
    asm volatile("cp.async.commit_group;");
    if (tid < n) {
      const __nv_bfloat16* abr = ab + (size_t)tid * p.lda;
      float a = bf2f(abr[h]), b = bf2f(abr[p.vh + h]);
      if (p.ab_lo) { a += bf2f(abr[p.ab_lo + h]); b += bf2f(abr[p.ab_lo + p.vh + h]); }
      const float xa = a + dtb;
      const float sp = xa > 20.f ? xa : log1pf(expf(xa));
      gg[tid] = expf(nea * sp);
      bb[tid] = round_bf16(1.f / (1.f + expf(-b)));
    }
    for (int c = tid; c < n * kDv; c += 128) vv[c / kDv][c % kDv] = bf2f(vrow[(size_t)(c / kDv) * p.ldv + h * kDv + c % kDv]);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    float S[16], Sn[16];
    auto load = [&](int cb, float (&dst)[16]) {
      const float4* s4 = reinterpret_cast<const float4*>(st_l + ((size_t)h * kDv + cb * kCols + col) * kDk + seg * 16);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float4 v = s4[i];
        dst[4 * i] = v.x; dst[4 * i + 1] = v.y; dst[4 * i + 2] = v.z; dst[4 * i + 3] = v.w;
      }
    };
    load(0, S);
    for (int cb = 0; cb < kBlocks; ++cb) {
      if (cb + 1 < kBlocks) load(cb + 1, Sn);
      for (int j = 0; j < n; ++j) {
        const float dec = gg[j];
        const float4* k4 = reinterpret_cast<const float4*>(&kn[j][seg * kSegLd]);
        float kk[16];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float4 a = k4[i];
          kk[4 * i] = a.x; kk[4 * i + 1] = a.y; kk[4 * i + 2] = a.z; kk[4 * i + 3] = a.w;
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
        const float delta = (vv[j][cb * kCols + col] - kv) * bb[j];
#pragma unroll
        for (int i = 0; i < 16; ++i) S[i] = fmaf(kk[i], delta, S[i]);
      }
      float4* s4 = reinterpret_cast<float4*>(st_l + ((size_t)h * kDv + cb * kCols + col) * kDk + seg * 16);
#pragma unroll
      for (int i = 0; i < 4; ++i) s4[i] = make_float4(S[4 * i], S[4 * i + 1], S[4 * i + 2], S[4 * i + 3]);
#pragma unroll
      for (int i = 0; i < 16; ++i) S[i] = Sn[i];
    }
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
    const int rc = rc_of(launch_k(gdn_conv_kernel<false>, dim3(C / 128, R), dim3(64), 0, s, pdl,
                                  (const __nv_bfloat16*)x, ldx, (const __nv_bfloat16*)w,
                                  (const __nv_bfloat16*)state, qk, (__nv_bfloat16*)v_out, ldv, C, kh,
                                  (const __nv_bfloat16*)nullptr, 0, (const int*)nullptr));
    if (rc) return rc;
  }
  if (mode != FRT_HY_PEEK)
    return rc_of(launch_k(gdn_conv_state_kernel, dim3((C + 255) / 256), dim3(256), 0, s, pdl, (const __nv_bfloat16*)x,
                          ldx, (__nv_bfloat16*)state, R, mode == FRT_HY_FOLD ? nrows : (const int*)nullptr, C));
  return 0;
}

int frt_hy_gdn_conv1(const void* x, int ldx, const void* w, void* state, float* qk, void* v_out, int ldv, int C, int kh,
                     cudaStream_t s, int pdl) {
  if (C % 128) return 1;
  return rc_of(launch_k(gdn_conv_kernel<true>, dim3(C / 128, 1), dim3(64), 0, s, pdl, (const __nv_bfloat16*)x, ldx,
                        (const __nv_bfloat16*)w, (const __nv_bfloat16*)state, qk, (__nv_bfloat16*)v_out, ldv, C, kh,
                        (const __nv_bfloat16*)nullptr, 0, (const int*)nullptr));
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
          (__nv_bfloat16*)out, R, nrows, kh, vh, mode, nullptr, nullptr, nullptr, nullptr, nullptr, 0, nullptr, 0};
  return rc_of(launch_k(gdn_recur_kernel, dim3(vh, kDv / kCols), dim3(128), 0, s, pdl, p));
}

int frt_hy_gdn_conv_lazy(const void* x, int ldx, const void* w, const void* state, float* qk, void* v_out, int ldv,
                         int R, int C, int kh, const void* px, int ldpx, const int* pn, cudaStream_t s, int pdl) {
  if (C % 128 || !px || !pn) return 1;
  return rc_of(launch_k(gdn_conv_kernel<false>, dim3(C / 128, R), dim3(64), 0, s, pdl, (const __nv_bfloat16*)x, ldx,
                        (const __nv_bfloat16*)w, (const __nv_bfloat16*)state, qk, (__nv_bfloat16*)v_out, ldv, C, kh,
                        (const __nv_bfloat16*)px, ldpx, pn));
}

int frt_hy_gdn_recur_lazy(const float* qk, const void* v, int ldv, const void* ab, int lda, int ab_lo,
                          const float* neg_exp_a, const float* dt_bias, float* state, void* out, int R, int kh, int vh,
                          const float* qk_p, const void* v_p, const void* ab_p, const int* pn, const void* cx, int ldcx,
                          void* cstate, int C, cudaStream_t s, int pdl) {
  if (!qk_p || !v_p || !ab_p || !pn || !cx || !cstate) return 1;
  Recur p{qk, (const __nv_bfloat16*)v, ldv, (const __nv_bfloat16*)ab, lda, ab_lo, neg_exp_a, dt_bias, state,
          (__nv_bfloat16*)out, R, nullptr, kh, vh, FRT_HY_PEEK, qk_p, (const __nv_bfloat16*)v_p,
          (const __nv_bfloat16*)ab_p, pn, (const __nv_bfloat16*)cx, ldcx, (__nv_bfloat16*)cstate, C};
  return rc_of(launch_k(gdn_recur_kernel, dim3(vh, kDv / kCols), dim3(128), 0, s, pdl, p));
}


int frt_hy_gdn_fold_layers(const float* qk, long long qk_ls, int qk_ld, const void* v, long long v_ls, int ldv,
                           const void* ab, long long ab_ls, int lda, int ab_lo, const float* nea, const float* dtb,
                           float* state, const void* cx, long long cx_ls, int ldcx, void* cstate, int C,
                           const int* nrows, int layers, int kh, int vh, int hpb, cudaStream_t s, int pdl) {
  if (hpb <= 0 || vh % hpb || vh % kh || layers <= 0) return 1;
  FoldLayers p{qk, qk_ls, qk_ld, (const __nv_bfloat16*)v, v_ls, ldv, (const __nv_bfloat16*)ab, ab_ls, lda, ab_lo,
               nea, dtb, state, (const __nv_bfloat16*)cx, cx_ls, ldcx, (__nv_bfloat16*)cstate, C, nrows, kh, vh, hpb};
  return rc_of(launch_k(gdn_fold_layers_kernel, dim3(layers * (vh / hpb)), dim3(128), 0, s, pdl, p));
}

}  // extern "C"
