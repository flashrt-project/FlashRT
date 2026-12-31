// SPDX-License-Identifier: Apache-2.0
//
// Attention of R <= 16 new rows over a K / V cache or ring, for latency (SM 10.0): the values of attn_prep + attn_rows +
// attn_rows_combine (csrc/hybrid_sm120) in two launches, the second one the merge.
//
// The arithmetic is theirs, per split of the keys: scores and P.V on mma.m16n8k16 in the same order, the online softmax
// tile after tile, P rounded to BF16, FP32 partial sums merged in split order. What a split waits for is not:
//   - a 16-key tile's scores do not depend on the tile before it, only the running maximum does: eight warps score the
//     eight tiles of a 128-key batch side by side, exchange the tiles' maxima, and take the softmax steps from the
//     prefix maxima (the running maximum of the serial loop);
//   - the output columns do not depend on each other: the eight warps then each take D / 8 columns through the batch's
//     tiles in order;
//   - keys and values come by TMA (a batch of K, a batch of V: 128 rows of one kv head), as many batches in flight as
//     fit an SM.
// A block owns one kv head and QG x 16 of its query rows for good, and walks the 256-key units of its lane; the grid is
// at most one block per SM, so a call whose keys fit the lanes is one unit a block. No block waits for another.
//
// The new rows (qkv != null): every block makes its own queries (norm + rope); the blocks that own the new slots make
// the new keys, use them from shared memory and write them to the cache.
#include <cuda.h>

#include <algorithm>
#include <cmath>

#include "hybrid_sm100/attn_rows_tma.h"
#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/hybrid_sm120.h"
#include "hybrid_sm120/launch.cuh"

namespace frt_hybrid {
namespace {

constexpr int kGroup = 4;            // query heads per kv head
constexpr int kUnit = 256;           // keys a block takes at a time
constexpr int kBatch = 128;          // keys of a slot: eight tiles of 16
constexpr int kWorkers = 256;        // threads: eight warps
// shared memory (bytes)
constexpr int kSlotBytes = 196608;                // K / V slots: a batch of K or of V each, 128-byte columns, swizzled
constexpr int kAux = kSlotBytes;                  // 16 KB: the queries on their way to registers, then P and the steps' sums
constexpr int kNew = kAux + 16384;                // 16 KB: the new rows' K, then V (rows of D)
constexpr int kTmax = kNew + 16384;               // the tiles' maxima [query row][8]
constexpr int kBars = kTmax + 1024;
constexpr int kSmemTma = kBars + 64;

// Key ranges as in attn_rows.cu: MODE 0 (cache, causal), 1 (ring, window, block bidirectional), 2 (ring, block causal)
struct RowsTma {
  const __nv_bfloat16* q;
  const __nv_bfloat16* qkv;
  int ldq, k_off, v_off;
  const __nv_bfloat16* q_norm;
  const __nv_bfloat16* k_norm;
  __nv_bfloat16* k;
  __nv_bfloat16* v;
  const int* base;
  const int* pos3;
  const int* pos;
  const float* inv_freq;
  float eps;
  float* o_part;
  float* ml_part;
  int R, heads, kv_heads;
  int nqh;           // blocks a kv head's query rows are split over
  int lanes;         // units side by side per kv head
  float scale_log2;
  int window, ring_mask;
};

__device__ __forceinline__ uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mb_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count));
}
__device__ __forceinline__ void mb_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mb_expect(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mb_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
               ::"r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void tma_3d(uint32_t dst, const CUtensorMap* map, int x, int y, int z, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
               ::"r"(dst), "l"(map), "r"(x), "r"(y), "r"(z), "r"(bar) : "memory");
}
// __syncthreads() on barrier `id` taken from a register: an id computed from loaded values makes the arrival wait for
// those loads
__device__ __forceinline__ void bar_n(uint32_t id) { asm volatile("bar.sync %0;" ::"r"(id) : "memory"); }
__device__ __forceinline__ void ldm_x4(uint32_t r[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldm_x4_trans(uint32_t r[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ uint4 lds16(uint32_t a) {
  uint4 r;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a));
  return r;
}
__device__ __forceinline__ void sts16(uint32_t a, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ float4 as_f4(uint4 v) {
  return make_float4(__uint_as_float(v.x), __uint_as_float(v.y), __uint_as_float(v.z), __uint_as_float(v.w));
}
__device__ __forceinline__ uint4 as_u4(float a, float b, float c, float d) {
  return make_uint4(__float_as_uint(a), __float_as_uint(b), __float_as_uint(c), __float_as_uint(d));
}
// 16-byte unit u (8 columns) of row k of a slot: 128-byte columns of 128 rows, the 128-byte swizzle of TMA
__device__ __forceinline__ uint32_t slot_at(uint32_t slot, int k, int u) {
  return slot + (u >> 3) * 16384 + k * 128 + (((u & 7) ^ (k & 7)) << 4);
}
// ... of query row qi in the staging area (rows of D, swizzled the same way inside each 128 bytes)
__device__ __forceinline__ uint32_t query_at(uint32_t area, int qi, int u, int row_bytes) {
  return area + qi * row_bytes + (u >> 3) * 128 + (((u & 7) ^ (qi & 7)) << 4);
}

// ------------------------------------------------------------------------------------------------ norm + rope
// Rows of 256 columns, a lane holding columns 8 lane .. + 7: the RMS of attn_prep_kernel (block_sum<8> of a thread a
// column: a butterfly over each 32 columns, then the eight sums in order), bit for bit, for NR rows at once.
template <int NR>
__device__ __forceinline__ void rms_inv(const float (*x)[8], float eps, float* inv) {
  const int lane = threadIdx.x & 31;
  const bool hi = lane & 2, od = lane & 1;
  float c[NR];
#pragma unroll
  for (int n = 0; n < NR; ++n) {
    float a[4], b[2];
#pragma unroll
    for (int k = 0; k < 4; ++k) {   // columns 16 apart
      const float lo = x[n][k] * x[n][k], up = x[n][4 + k] * x[n][4 + k];
      const float r = __shfl_xor_sync(0xffffffffu, hi ? lo : up, 2);
      a[k] = __fadd_rn(hi ? up : lo, r);
    }
#pragma unroll
    for (int k = 0; k < 2; ++k) {   // 8 apart
      const float r = __shfl_xor_sync(0xffffffffu, od ? a[k] : a[2 + k], 1);
      b[k] = __fadd_rn(od ? a[2 + k] : a[k], r);
    }
    float v = __fadd_rn(hi ? b[1] : b[0], __shfl_xor_sync(0xffffffffu, hi ? b[0] : b[1], 2));   // 4 apart
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));                                          // 2 apart
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2));                                          // 1 apart
    c[n] = v;   // the sum of columns 32 (lane / 4) .. + 31
  }
  constexpr int HM = NR == 4 ? 3 : NR == 2 ? 1 : 0;
  const int h = lane & HM;
  float mine = c[0];
#pragma unroll
  for (int n = 1; n < NR; ++n) mine = h == n ? c[n] : mine;
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) s = __fadd_rn(s, __shfl_sync(0xffffffffu, mine, 4 * i + h));
  const float v = rsqrtf(__fadd_rn(s / 256.f, eps));
#pragma unroll
  for (int n = 0; n < NR; ++n) inv[n] = __shfl_sync(0xffffffffu, v, n);
}

// The rope's (cos, sin) of 32 frequencies at one row's position(s): packed BF16, the lane's eight of them
__device__ __forceinline__ void rope_cs(const RowsTma& p, int r, uint32_t cs[8]) {
  const int lane = threadIdx.x & 31;
  const int pos = p.pos3 ? p.pos3[r * 3 + lane % 3] : *p.pos + r;
  const float f = __fmul_rn((float)pos, p.inv_freq[lane]);
  const uint32_t v = pack_bf16x2(cosf(f), sinf(f));
#pragma unroll
  for (int k = 0; k < 8; ++k) cs[k] = __shfl_sync(0xffffffffu, v, 8 * (lane & 3) + k);
}

// bf16(x * inv * w), then the rotation of columns 0..63 (halves 32 apart), as attn_prep_kernel
__device__ __forceinline__ uint4 norm_rope(const float x[8], float inv, const float w[8], const uint32_t cs[8]) {
  const int lane = threadIdx.x & 31;
  float y[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) y[k] = round_bf16(__fmul_rn(__fmul_rn(x[k], inv), w[k]));
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint32_t o = __shfl_xor_sync(0xffffffffu, pack_bf16x2(y[2 * k], y[2 * k + 1]), 4);
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int i = 2 * k + e;
      const float other = e ? bf16hi(o) : bf16lo(o);
      const float m = __fmul_rn(bf16hi(cs[i]), other);
      const float rot = fmaf(y[i], bf16lo(cs[i]), lane < 4 ? -m : m);
      y[i] = lane < 8 ? rot : y[i];
    }
  }
  return make_uint4(pack_bf16x2(y[0], y[1]), pack_bf16x2(y[2], y[3]), pack_bf16x2(y[4], y[5]), pack_bf16x2(y[6], y[7]));
}
__device__ __forceinline__ void unpack8(uint4 v, float x[8]) {
  x[0] = bf16lo(v.x); x[1] = bf16hi(v.x); x[2] = bf16lo(v.y); x[3] = bf16hi(v.y);
  x[4] = bf16lo(v.z); x[5] = bf16hi(v.z); x[6] = bf16lo(v.w); x[7] = bf16hi(v.w);
}

// ------------------------------------------------------------------------------------------------ rows
// QG: groups of 16 query rows in a block (1, 2); TS: tiles per split (2, 4, 8, 16); PREP: the new rows are made here
template <int D, int MODE, int QG, int TS, bool PREP>
__global__ void __launch_bounds__(kWorkers, 1) attn_rows_tma_kernel(const __grid_constant__ CUtensorMap tk,
                                                                       const __grid_constant__ CUtensorMap tv,
                                                                       const __grid_constant__ RowsTma p) {
  constexpr int RB = D * 2;               // bytes of a row
  constexpr int NU = RB / 16;             // ... its 16-byte units
  constexpr int SLOT = kBatch * RB, NSL = kSlotBytes / SLOT;
  constexpr int KS = D / 16;              // k-steps of a score
  constexpr int NN = D / 64;              // 8-column tiles of a warp's output columns
  constexpr int NC = D / 64;              // 128-byte columns of a slot: a box each
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t sm = sa(smem_raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int gq = blockIdx.x % (p.kv_heads * p.nqh), lane0 = blockIdx.x / (p.kv_heads * p.nqh);
  const int g = gq / p.nqh, qh = gq % p.nqh;
  float wq[8], wk[8];
  if (PREP) {
    const uint4 a = *reinterpret_cast<const uint4*>(p.q_norm + 8 * lane), b = *reinterpret_cast<const uint4*>(p.k_norm + 8 * lane);
    unpack8(a, wq);
    unpack8(b, wk);
#pragma unroll
    for (int k = 0; k < 8; ++k) { wq[k] = 1.f + wq[k]; wk[k] = 1.f + wk[k]; }
  }
  if (tid == 0) {
#pragma unroll
    for (int i = 0; i < NSL; ++i) mb_init(sm + kBars + 8 * i, NC);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  pdl_wait();
  const int base = *p.base;
  const int lo = MODE == 0 ? 0 : max(0, base - p.window), T = base + p.R;
  if (lo + lane0 * kUnit >= T) return;
  auto unit_of = [&](int m) { return lane0 + (m >> 1) * p.lanes; };                          // batch m's 256-key unit
  auto key_of = [&](int m) { return lo + unit_of(m) * kUnit + (m & 1) * kBatch; };          // ... its first key
  auto wraps = [&](int kb) { return MODE != 0 && (kb & p.ring_mask) + kBatch > p.ring_mask + 1; };

  // stream n of copies is batch n / 2's K (n even) or V, into slot n % NSL: warp w < NC issues the box of column w
  auto issue = [&](int n) {
    const int kb = key_of(n >> 1);
    if (kb >= T || warp >= NC || lane != 0) return;
    const uint32_t bar = sm + kBars + 8 * (n % NSL);
    if (wraps(kb)) { mb_arrive(bar); return; }     // past the ring's end: loaded below (complete)
    mb_expect(bar, 16384);
    tma_3d(sm + (n % NSL) * SLOT + warp * 16384, (n & 1) ? &tv : &tk, 64 * warp, g, MODE == 0 ? kb : (kb & p.ring_mask), bar);
  };
#pragma unroll
  for (int n = 0; n < NSL; ++n) issue(n);

  // ---- the queries (and the new keys / values) into shared memory
  const int nq = p.R * kGroup;
  const uint32_t aux = sm + kAux, fresh = sm + kNew;
  if (PREP) {
    const int r = qh * QG * 4 + warp;
    uint4 raw[kGroup];
    const bool have = warp < QG * 4 && r < p.R;
    if (have) {
      const __nv_bfloat16* src = p.qkv + (size_t)r * p.ldq + (size_t)(g * kGroup) * 2 * D + 8 * lane;
#pragma unroll
      for (int j = 0; j < kGroup; ++j) raw[j] = *reinterpret_cast<const uint4*>(src + (size_t)j * 2 * D);
    }
    const int s_first = base / kUnit, s_last = (T - 1) / kUnit;    // the units of the new slots
    const bool own_first = s_first % p.lanes == lane0, own_last = s_last % p.lanes == lane0;
    uint4 kraw[2], vraw[2];
    if (own_first || own_last) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int rr = min(warp + 8 * i, p.R - 1);
        const __nv_bfloat16* src = p.qkv + (size_t)rr * p.ldq + (size_t)p.heads * 2 * D + (size_t)g * D + 8 * lane;
        kraw[i] = *reinterpret_cast<const uint4*>(src);
        vraw[i] = *reinterpret_cast<const uint4*>(src + (size_t)p.kv_heads * D);
      }
    }
    if (have) {
      float x[kGroup][8], inv[kGroup];
      uint32_t cs[8];
#pragma unroll
      for (int j = 0; j < kGroup; ++j) unpack8(raw[j], x[j]);
      rope_cs(p, r, cs);
      rms_inv<kGroup>(x, p.eps, inv);
#pragma unroll
      for (int j = 0; j < kGroup; ++j) sts16(query_at(aux, warp * kGroup + j, lane, RB), norm_rope(x[j], inv[j], wq, cs));
    } else if (warp < QG * 4) {
#pragma unroll
      for (int j = 0; j < kGroup; ++j) sts16(query_at(aux, warp * kGroup + j, lane, RB), make_uint4(0, 0, 0, 0));
    }
    if (own_first || own_last) {
      float x[2][8], inv[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) unpack8(kraw[i], x[i]);
      rms_inv<2>(x, p.eps, inv);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int rr = warp + 8 * i;
        if (rr >= p.R) break;
        uint32_t cs[8];
        rope_cs(p, rr, cs);
        const uint4 kn = norm_rope(x[i], inv[i], wk, cs);
        sts16(fresh + rr * RB + 16 * lane, kn);
        sts16(fresh + (16 + rr) * RB + 16 * lane, vraw[i]);
        if (qh == 0 && ((base + rr) / kUnit) % p.lanes == lane0) {
          const size_t at = ((size_t)(base + rr) * p.kv_heads + g) * D + 8 * lane;
          *reinterpret_cast<uint4*>(p.k + at) = kn;
          *reinterpret_cast<uint4*>(p.v + at) = vraw[i];
        }
      }
    }
  } else {
    for (int c = tid; c < QG * 16 * NU; c += kWorkers) {
      const int qi = c / NU, u = c % NU, q = qh * QG * 16 + qi;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (q < nq) v = *reinterpret_cast<const uint4*>(p.q + ((size_t)(q / kGroup) * p.heads + g * kGroup + q % kGroup) * D + 8 * u);
      sts16(query_at(aux, qi, u, RB), v);
    }
  }
  __syncthreads();

  // ---- the batches
  const int gid = lane >> 2, t = lane & 3;
  int qr[QG][2], low[QG][2], lim[QG][2];      // this lane's query rows and the keys they see
#pragma unroll
  for (int a = 0; a < QG; ++a)
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int q = (qh * QG + a) * 16 + gid + 8 * j;
      qr[a][j] = q;
      low[a][j] = MODE == 0 ? 0 : base + q / kGroup - p.window;
      lim[a][j] = q < nq ? (MODE == 1 ? T - 1 : base + q / kGroup) : -1;
    }
  uint32_t qf[QG][KS][4];                      // the queries' A fragments
  float o[QG][NN][4], l[QG][2], carry[QG][2];
#pragma unroll
  for (int a = 0; a < QG; ++a) {
#pragma unroll
    for (int i = 0; i < NN; ++i) o[a][i][0] = o[a][i][1] = o[a][i][2] = o[a][i][3] = 0.f;
    l[a][0] = l[a][1] = 0.f;
    carry[a][0] = carry[a][1] = -INFINITY;
  }

  // batch kb of K (or V) once it is in slot `at`: rows the copy could not bring
  auto complete = [&](uint32_t at, int kb, bool is_v) {
    if (wraps(kb)) {
      const __nv_bfloat16* src = is_v ? p.v : p.k;
#pragma unroll
      for (int i = 0; i < kBatch * NU / kWorkers; ++i) {
        const int c = i * kWorkers + tid, k = c / NU, u = c % NU;
        sts16(slot_at(at, k, u), *reinterpret_cast<const uint4*>(src + ((size_t)((kb + k) & p.ring_mask) * p.kv_heads + g) * D + 8 * u));
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncthreads();
    }
    // the new rows; a value row past the last key is the last key's (its weight is zero)
    const int from = max(kb, PREP ? base : T);
    const int to = is_v ? kb + ((min(T - kb, kBatch) + 15) & ~15) : (PREP ? min(kb + kBatch, T) : 0);
    if (from < to) {
      for (int c = tid; c < (to - from) * NU; c += kWorkers) {
        const int key = from + c / NU, u = c % NU;
        uint4 v;
        if (PREP) v = lds16(fresh + ((is_v ? 16 : 0) + min(key, T - 1) - base) * RB + 16 * u);
        else v = *reinterpret_cast<const uint4*>(p.v + ((size_t)(MODE == 0 ? T - 1 : ((T - 1) & p.ring_mask)) * p.kv_heads + g) * D + 8 * u);
        sts16(slot_at(at, key - kb, u), v);
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncthreads();
    }
  };

  for (int m = 0; key_of(m) < T; ++m) {
    const int kb = key_of(m), kt = kb + 16 * warp, nt = (min(T - kb, kBatch) + 15) / 16;
    const uint32_t at_k = sm + ((2 * m) % NSL) * SLOT, at_v = sm + ((2 * m + 1) % NSL) * SLOT;
    // -- scores: warp w the tile w of the batch, 16 keys, for QG x 16 rows
    mb_wait(sm + kBars + 8 * ((2 * m) % NSL), ((2 * m) / NSL) & 1);
    complete(at_k, kb, false);
    float s[QG][2][4];
#pragma unroll
    for (int a = 0; a < QG; ++a)
#pragma unroll
      for (int n = 0; n < 2; ++n) s[a][n][0] = s[a][n][1] = s[a][n][2] = s[a][n][3] = 0.f;
    const int krow = 16 * warp + (lane & 7) + 8 * (lane >> 4);
    const uint32_t kat = at_k + krow * 128, kx = (krow & 7) ^ ((lane >> 3) & 1);
    const uint32_t qat = aux + (lane & 15) * RB, qx = (lane & 7) ^ (lane >> 4);
    auto score = [&](bool first) {
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        if (first)
#pragma unroll
          for (int a = 0; a < QG; ++a) ldm_x4(qf[a][ks], qat + a * 16 * RB + (ks >> 2) * 128 + ((((ks & 3) * 2) ^ qx) << 4));
        uint32_t b[4];
        ldm_x4(b, kat + (ks >> 2) * 16384 + ((((ks & 3) * 2) ^ kx) << 4));
#pragma unroll
        for (int a = 0; a < QG; ++a) {
          mma_bf16_16816(s[a][0], qf[a][ks], b[0], b[1]);
          mma_bf16_16816(s[a][1], qf[a][ks], b[2], b[3]);
        }
      }
    };
    if (m == 0) score(true); else score(false);
    const bool open = MODE == 0 ? kt + 15 <= base : (kt + 15 <= base && kt >= T - 1 - p.window);   // every row sees the tile
    if (open) {
#pragma unroll
      for (int a = 0; a < QG; ++a)
#pragma unroll
        for (int n = 0; n < 2; ++n)
#pragma unroll
          for (int e = 0; e < 4; ++e) s[a][n][e] = __fmul_rn(s[a][n][e], p.scale_log2);
    } else {
#pragma unroll
      for (int a = 0; a < QG; ++a)
#pragma unroll
        for (int n = 0; n < 2; ++n)
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int key = kt + n * 8 + 2 * t + (e & 1), j = e >> 1;
            const float v = __fmul_rn(s[a][n][e], p.scale_log2);
            s[a][n][e] = (key >= low[a][j] && key <= lim[a][j] && key < T) ? v : -INFINITY;
          }
    }
    // -- the tile's maximum per row, to the other warps
#pragma unroll
    for (int a = 0; a < QG; ++a)
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        float mx = fmaxf(fmaxf(s[a][0][2 * j], s[a][0][2 * j + 1]), fmaxf(s[a][1][2 * j], s[a][1][2 * j + 1]));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        if (t == 0) *reinterpret_cast<float*>(smem_raw + kTmax + ((a * 16 + gid + 8 * j) * 8 + warp) * 4) = mx;
      }
    __syncthreads();
    issue(2 * m + NSL);                       // K's slot is free: the maxima above were computed from its last loads
    // -- the online softmax's step at this tile, from the prefix maxima
    float mend[QG][2][TS == 16 ? 1 : 8 / TS];
#pragma unroll
    for (int a = 0; a < QG; ++a) {
      float c[2], ps[2];
      uint32_t pa[4];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const uint32_t row = sm + kTmax + (a * 16 + gid + 8 * j) * 32;
        const float4 u0 = as_f4(lds16(row)), u1 = as_f4(lds16(row + 16));
        const float tm[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
        float run = TS == 16 && (m & 1) ? carry[a][j] : -INFINITY, prev = 0.f, mx = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          if (TS < 16 && i % TS == 0) run = -INFINITY;
          const float before = run;
          run = fmaxf(run, tm[i]);
          prev = i == warp ? before : prev;
          mx = i == warp ? run : mx;
          if (i % TS == TS - 1 && TS < 16) mend[a][j][i / TS % (TS == 16 ? 1 : 8 / TS)] = run;
        }
        carry[a][j] = run;
        const bool none = mx == -INFINITY;
        c[j] = none ? 1.f : exp2f(__fadd_rn(prev, -mx));
        float sum = 0.f, w[2][2];
#pragma unroll
        for (int n = 0; n < 2; ++n)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            w[n][e] = none ? 0.f : exp2f(__fadd_rn(s[a][n][2 * j + e], -mx));
            sum = __fadd_rn(sum, w[n][e]);
          }
        ps[j] = sum;
        pa[j] = pack_bf16x2(w[0][0], w[0][1]);
        pa[2 + j] = pack_bf16x2(w[1][0], w[1][1]);
      }
      sts16(aux + ((warp * QG + a) * 32 + lane) * 16, make_uint4(pa[0], pa[1], pa[2], pa[3]));
      sts16(aux + 4096 * QG + ((warp * QG + a) * 32 + lane) * 16, as_u4(c[0], c[1], ps[0], ps[1]));
    }
    __syncthreads();
    // -- P.V: warp w the columns w D / 8 .., tile after tile
    mb_wait(sm + kBars + 8 * ((2 * m + 1) % NSL), ((2 * m + 1) / NSL) & 1);
    complete(at_v, kb, true);
    const int d0 = warp * (D / 8);
    const int vrow = (lane & 7) + 8 * ((lane >> 3) & 1);
    const uint32_t vat = at_v + (d0 >> 6) * 16384 + vrow * 128;
    const int vu = ((d0 & 63) >> 3) + (lane >> 4);
    uint32_t last = 0;
    if (TS == 16 && !(m & 1)) {
#pragma unroll
      for (int a = 0; a < QG; ++a) {
#pragma unroll
        for (int i = 0; i < NN; ++i) o[a][i][0] = o[a][i][1] = o[a][i][2] = o[a][i][3] = 0.f;
        l[a][0] = l[a][1] = 0.f;
      }
    }
#pragma unroll 1
    for (int i = 0; i < nt; ++i) {
      uint32_t pa[QG][4];
#pragma unroll
      for (int a = 0; a < QG; ++a) {
        const uint4 pv = lds16(aux + ((i * QG + a) * 32 + lane) * 16);
        const float4 st = as_f4(lds16(aux + 4096 * QG + ((i * QG + a) * 32 + lane) * 16));
        pa[a][0] = pv.x; pa[a][1] = pv.y; pa[a][2] = pv.z; pa[a][3] = pv.w;
        if (TS < 16 && i % TS == 0) {
#pragma unroll
          for (int n = 0; n < NN; ++n) o[a][n][0] = o[a][n][1] = o[a][n][2] = o[a][n][3] = 0.f;
          l[a][0] = l[a][1] = 0.f;
        }
        l[a][0] = fmaf(l[a][0], st.x, st.z);
        l[a][1] = fmaf(l[a][1], st.y, st.w);
#pragma unroll
        for (int n = 0; n < NN; ++n) { o[a][n][0] *= st.x; o[a][n][1] *= st.x; o[a][n][2] *= st.y; o[a][n][3] *= st.y; }
      }
      last = 0;
#pragma unroll
      for (int n = 0; n < NN / 2; ++n) {
        uint32_t b[4];
        ldm_x4_trans(b, vat + i * 2048 + (((vu + 2 * n) ^ (vrow & 7)) << 4));
        last |= b[0] | b[1] | b[2] | b[3];
#pragma unroll
        for (int a = 0; a < QG; ++a) {
          mma_bf16_16816(o[a][2 * n], pa[a], b[0], b[1]);
          mma_bf16_16816(o[a][2 * n + 1], pa[a], b[2], b[3]);
        }
      }
      // the end of a split: its partial sums, maximum and normaliser
      const bool end = kb + 16 * i + 16 >= T || (TS == 16 ? (m & 1) && i == 7 : i % TS == TS - 1);
      if (end) {
        const size_t part = (size_t)(TS == 16 ? unit_of(m) : (unit_of(m) * 16 + (m & 1) * 8 + i) / TS) * p.R * p.heads;
#pragma unroll
        for (int a = 0; a < QG; ++a)
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const int q = qr[a][j];
            const size_t item = part + (q / kGroup) * p.heads + g * kGroup + q % kGroup;
#pragma unroll
            for (int n = 0; n < NN; n += 2) {   // two 8-column tiles of 2 values a lane -> 4 consecutive values a lane
              const bool od = lane & 1;
              const float a0 = o[a][n][2 * j], a1 = o[a][n][2 * j + 1], b0 = o[a][n + 1][2 * j], b1 = o[a][n + 1][2 * j + 1];
              const float r0 = __shfl_xor_sync(0xffffffffu, od ? a0 : b0, 1), r1 = __shfl_xor_sync(0xffffffffu, od ? a1 : b1, 1);
              const float4 v = od ? make_float4(r0, r1, b0, b1) : make_float4(a0, a1, r0, r1);
              if (q < nq) *reinterpret_cast<float4*>(p.o_part + item * D + d0 + (n + (od ? 1 : 0)) * 8 + 2 * (t & 2)) = v;
            }
            if (warp == 0) {
              float ls = l[a][j];
              ls += __shfl_xor_sync(0xffffffffu, ls, 1);
              ls += __shfl_xor_sync(0xffffffffu, ls, 2);
              float mm = carry[a][j];
              if (TS < 16) {
#pragma unroll
                for (int e = 0; e < 8 / TS; ++e) mm = i / TS == e ? mend[a][j][e] : mm;
              }
              if (t == 0 && q < nq) *reinterpret_cast<float2*>(p.ml_part + item * 2) = make_float2(mm, ls);
            }
          }
      }
    }
    bar_n(__popc(last) >> 6);   // barrier 0, once the last loads of V's slot are back: the slot is free
    issue(2 * m + 1 + NSL);
  }
}

// ------------------------------------------------------------------------------------------------ merge
// attn_rows_combine_kernel's values (WIDE: attn_rows_combine_wide_kernel's): a warp takes 128 columns of one (row, head)
// -- WIDE: and every eighth split -- and all the splits' weights; the partials are loaded before the weights are known.
struct Merge {
  const float* o_part;
  const float* ml_part;
  const int* base;
  __nv_bfloat16* out;
  const __nv_bfloat16* gate;
  int ldg;
  int R, heads, chunk, window, ring;     // window < 0: cache
};

template <int D, bool WIDE>
__global__ void __launch_bounds__(WIDE ? 256 : 128) attn_rows_merge_kernel(const __grid_constant__ Merge p) {
  constexpr int NW = WIDE ? 8 : 4, HALF = D / 128, ST = WIDE ? 8 : 1;
  __shared__ float sw[NW][512];
  __shared__ __align__(16) float4 part[WIDE ? 8 : 1][32];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int task = WIDE ? blockIdx.x : blockIdx.x * NW + warp;
  const int item = task / HALF, d = (task % HALF) * 128 + 4 * lane;
  const int s0 = WIDE ? warp : 0;
  pdl_wait();
  if (item >= p.R * p.heads) return;
  const int base = *p.base;
  const int lo = p.window < 0 ? 0 : max(0, base - p.window);
  const int ns = (base + p.R - lo + p.chunk - 1) / p.chunk;
  const size_t items = (size_t)p.R * p.heads;
  const float* op = p.o_part + (size_t)item * D + d;
  const float2* ml = reinterpret_cast<const float2*>(p.ml_part) + item;
  constexpr int U = 16;
  float4 v[U];
#pragma unroll
  for (int k = 0; k < U; ++k) if (s0 + k * ST < ns) v[k] = *reinterpret_cast<const float4*>(op + (size_t)(s0 + k * ST) * items * D);
  // weights: the maximum over the splits, exp2(m - M), and the normaliser summed as the combine kernels sum it
  float M = -INFINITY;
  for (int s = lane; s < ns; s += 32) M = fmaxf(M, ml[s * items].x);
  M = warp_max(M);
  float L = 0.f;
  for (int s = lane; s < ns; s += 32) {
    const float2 e = ml[s * items];
    const float w = e.x == -INFINITY ? 0.f : exp2f(__fadd_rn(e.x, -M));
    sw[warp][s] = w;
    L = fmaf(w, e.y, L);
  }
  L = warp_sum(L);
  __syncwarp();
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int s = s0; s < ns;) {
#pragma unroll
    for (int k = 0; k < U; ++k)
      if (s + k * ST < ns) {
        const float w = sw[warp][s + k * ST];
        acc[0] = fmaf(w, v[k].x, acc[0]); acc[1] = fmaf(w, v[k].y, acc[1]);
        acc[2] = fmaf(w, v[k].z, acc[2]); acc[3] = fmaf(w, v[k].w, acc[3]);
      }
    s += U * ST;
#pragma unroll
    for (int k = 0; k < U; ++k) if (s + k * ST < ns) v[k] = *reinterpret_cast<const float4*>(op + (size_t)(s + k * ST) * items * D);
  }
  if (WIDE) {
    part[warp % (WIDE ? 8 : 1)][lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    __syncthreads();
    if (warp != 0) return;
    acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float4 e = part[i % (WIDE ? 8 : 1)][lane];
      acc[0] += e.x; acc[1] += e.y; acc[2] += e.z; acc[3] += e.w;
    }
  }
  uint2 gv = make_uint2(0, 0);
  const int r = item / p.heads, h = item - r * p.heads;
  if (p.gate) gv = *reinterpret_cast<const uint2*>(p.gate + (size_t)r * p.ldg + (size_t)h * 2 * D + D + d);
  float y[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    y[k] = acc[k] / L;
    if (p.gate) {   // the output gate (attn_gate's arithmetic)
      const uint32_t gw = k < 2 ? gv.x : gv.y;
      const float gt = (k & 1) ? bf16hi(gw) : bf16lo(gw);
      y[k] = round_bf16(y[k]) * round_bf16(1.f / (1.f + expf(-gt)));
    }
  }
  *reinterpret_cast<uint2*>(p.out + (size_t)item * D + d) = make_uint2(pack_bf16x2(y[0], y[1]), pack_bf16x2(y[2], y[3]));
}

typedef CUresult (*EncodeTiled)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                                const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

// boxes of 64 columns x 1 head x 128 rows of [slots][kv_heads][D] BF16, 128-byte swizzle
bool kv_map(CUtensorMap* m, const void* p, int slots, int kv_heads, int D) {
  static EncodeTiled fn = [] {
    void* fp = nullptr;
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fp, cudaEnableDefault, &q);
    return reinterpret_cast<EncodeTiled>(fp);
  }();
  if (!fn) return false;
  const cuuint64_t dims[3] = {(cuuint64_t)D, (cuuint64_t)kv_heads, (cuuint64_t)slots};
  const cuuint64_t strides[2] = {(cuuint64_t)D * 2, (cuuint64_t)D * 2 * kv_heads};
  const cuuint32_t box[3] = {64, 1, (cuuint32_t)kBatch}, es[3] = {1, 1, 1};
  return fn(m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(p), dims, strides, box, es,
            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

template <int D, int MODE, int QG, int TS, bool PREP>
cudaError_t rows_go(const CUtensorMap& tk, const CUtensorMap& tv, const RowsTma& p, int blocks, cudaStream_t s, int pdl) {
  static const cudaError_t ok = cudaFuncSetAttribute(attn_rows_tma_kernel<D, MODE, QG, TS, PREP>,
                                                     cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemTma);
  if (ok != cudaSuccess) return ok;
  return launch_k(attn_rows_tma_kernel<D, MODE, QG, TS, PREP>, dim3(blocks), dim3(kWorkers), kSmemTma, s, pdl, tk, tv, p);
}

int sm_count_tma() {
  static const int n = [] { int d = 0, c = 0; cudaGetDevice(&d); cudaDeviceGetAttribute(&c, cudaDevAttrMultiProcessorCount, d);
                            return c; }();
  return n;
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

extern "C" int frt_hy_attn_rows_tma(const frt_hy_attn_rows_tma_args* a, cudaStream_t s) {
  const bool ring = a->window >= 0, prep = a->qkv != nullptr;
  const int D = a->D, R = a->R, TS = a->chunk / 16;
  if (R < 1 || R > 16 || a->heads != kGroup * a->kv_heads || D != (ring ? 128 : 256) || a->chunk % 16) return 1;
  if (TS != 2 && TS != 4 && TS != 8 && TS != 16) return 1;
  if (TS != 16 && (R > 4 || ring)) return 1;
  if (ring && (prep || (a->slots & (a->slots - 1)) || a->window + R > a->slots)) return 1;
  if (!ring && prep && a->rot != 64) return 1;
  if (!prep && !a->q) return 1;
  if (ring && (long long)a->max_splits * a->chunk < (long long)a->window + R) return 3;
  if (a->max_splits > 512) return 3;
  CUtensorMap tk, tv;
  if (!kv_map(&tk, a->k, a->slots, a->kv_heads, D) || !kv_map(&tv, a->v, a->slots, a->kv_heads, D)) return 2;
  const int QG = R <= 4 ? 1 : 2, nqh = (R * kGroup + 16 * QG - 1) / (16 * QG);
  const int units = (a->max_splits * a->chunk + kUnit - 1) / kUnit;
  const int lanes = std::max(1, std::min(units, sm_count_tma() / (a->kv_heads * nqh)));
  RowsTma p = {};
  p.q = (const __nv_bfloat16*)a->q; p.qkv = (const __nv_bfloat16*)a->qkv; p.ldq = a->ldq; p.k_off = a->k_off; p.v_off = a->v_off;
  p.q_norm = (const __nv_bfloat16*)a->q_norm; p.k_norm = (const __nv_bfloat16*)a->k_norm;
  p.k = (__nv_bfloat16*)a->k; p.v = (__nv_bfloat16*)a->v;
  p.base = a->base; p.pos3 = a->pos3; p.pos = a->pos; p.inv_freq = a->inv_freq; p.eps = a->eps;
  p.o_part = a->o_part; p.ml_part = a->ml_part;
  p.R = R; p.heads = a->heads; p.kv_heads = a->kv_heads; p.nqh = nqh; p.lanes = lanes;
  p.scale_log2 = a->scale * 1.4426950408889634f;
  p.window = ring ? a->window : 0; p.ring_mask = ring ? a->slots - 1 : 0;
  const int blocks = lanes * a->kv_heads * nqh;
  cudaError_t e;
  if (!ring) {
    if (QG == 2) e = prep ? rows_go<256, 0, 2, 16, true>(tk, tv, p, blocks, s, a->pdl) : rows_go<256, 0, 2, 16, false>(tk, tv, p, blocks, s, a->pdl);
    else if (TS == 16) e = prep ? rows_go<256, 0, 1, 16, true>(tk, tv, p, blocks, s, a->pdl) : rows_go<256, 0, 1, 16, false>(tk, tv, p, blocks, s, a->pdl);
    else if (TS == 8) e = prep ? rows_go<256, 0, 1, 8, true>(tk, tv, p, blocks, s, a->pdl) : rows_go<256, 0, 1, 8, false>(tk, tv, p, blocks, s, a->pdl);
    else if (TS == 4) e = prep ? rows_go<256, 0, 1, 4, true>(tk, tv, p, blocks, s, a->pdl) : rows_go<256, 0, 1, 4, false>(tk, tv, p, blocks, s, a->pdl);
    else e = prep ? rows_go<256, 0, 1, 2, true>(tk, tv, p, blocks, s, a->pdl) : rows_go<256, 0, 1, 2, false>(tk, tv, p, blocks, s, a->pdl);
  } else if (QG == 2) {
    e = a->causal ? rows_go<128, 2, 2, 16, false>(tk, tv, p, blocks, s, a->pdl) : rows_go<128, 1, 2, 16, false>(tk, tv, p, blocks, s, a->pdl);
  } else {
    e = a->causal ? rows_go<128, 2, 1, 16, false>(tk, tv, p, blocks, s, a->pdl) : rows_go<128, 1, 1, 16, false>(tk, tv, p, blocks, s, a->pdl);
  }
  if (e != cudaSuccess) return rc_of(e);
  Merge mp = {};
  mp.o_part = a->o_part; mp.ml_part = a->ml_part; mp.base = a->base; mp.out = (__nv_bfloat16*)a->out;
  mp.gate = prep && !ring ? p.qkv : (const __nv_bfloat16*)a->gate; mp.ldg = prep && !ring ? a->ldq : a->ldg;
  mp.R = R; mp.heads = a->heads; mp.chunk = a->chunk; mp.window = ring ? a->window : -1;
  // the summation order is the one attn_rows_launch takes (attn_rows.cu: the wide merge from 128 splits)
  const int tasks = R * a->heads * (D / 128);
  if (a->max_splits >= 128)
    return rc_of(D == 256 ? launch_k(attn_rows_merge_kernel<256, true>, dim3(tasks), dim3(256), 0, s, a->pdl, mp)
                          : launch_k(attn_rows_merge_kernel<128, true>, dim3(tasks), dim3(256), 0, s, a->pdl, mp));
  return rc_of(D == 256 ? launch_k(attn_rows_merge_kernel<256, false>, dim3((tasks + 3) / 4), dim3(128), 0, s, a->pdl, mp)
                        : launch_k(attn_rows_merge_kernel<128, false>, dim3((tasks + 3) / 4), dim3(128), 0, s, a->pdl, mp));
}
