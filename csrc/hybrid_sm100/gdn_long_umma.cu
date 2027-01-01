// SPDX-License-Identifier: Apache-2.0
//
// Gated DeltaNet over long COMMIT runs (prefill) on tcgen05 (SM 10.0): the causal conv, the chunk operands and the state
// scan with its output in two launches -- the values of frt_hy_gdn_conv_run_rs + frt_hy_gdn_recur_wyf (csrc/hybrid_sm110:
// four launches) bit for bit (tests/test_hybrid_sm100_long_rows.py).
//
// Why the bits can stay: a tcgen05.mma of BF16 operands takes 16 elements of K, as an mma.sync.m16n8k16 does, and leaves
// the same FP32 accumulator (and a product with its operands swapped is the same product). So a chain of mma.sync over
// K in 16s is the same chain of tcgen05.mma, whatever tile the instruction covers. What changes is the cost: on
// mma.sync a warp moves every fragment of a 16 x 8 tile through registers, and the shared memory's port, not the tensor
// cores, sets the time of a chunk.
//
// Operands come by TMA into slots that are laid out as tcgen05 reads them: rows of 128 bytes in the 128-byte swizzle
// (16-byte unit u of row r at u ^ (r & 7)), a matrix of 128 columns as two such halves. The workspace between the two
// kernels is stored in that order, so a plain bulk copy brings it.
#include <cuda.h>

#include <algorithm>
#include <cstdlib>

#include "hybrid_sm100/long_rows.h"
#include "hybrid_sm100/waits.h"
#include "hybrid_sm110/fast_silu.cuh"
#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/hybrid_sm120.h"
#include "hybrid_sm120/launch.cuh"

namespace frt_hybrid {
namespace {

constexpr int kC = 64, kD = 128;

// Workspace, per (value head, chunk): W = T (beta e^gamma K) BF16 [C][D] in halves | P = (Q K^T) o M BF16 [C][C] |
// U = T (beta V) FP32 [D / 32][C][32] | G: FP32 decay e^(gamma_last - gamma_t) [C], e^gamma_t [C], e^gamma_last.
// Behind them, per (key head, chunk): q rows BF16 [C][D] in halves | k rows. All rows of 128 bytes, swizzled.
constexpr int kWsW = 0, kWsP = 16384, kWsU = kWsP + 8192, kWsG = kWsU + 32768, kWsChunk = kWsG + 1024, kWsQK = 32768;
__host__ __device__ inline size_t ws_head(int nchunks, int h, int c) { return ((size_t)h * nchunks + c) * kWsChunk; }
__host__ __device__ inline size_t ws_qk(int nchunks, int vh, int khead, int c) {
  return (size_t)vh * nchunks * kWsChunk + ((size_t)khead * nchunks + c) * kWsQK;
}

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
#ifdef FRT_HY_WAIT_LIMIT   // (bring-up build) a wait of this many cycles is a fault, not a hang that holds the device
  const long long from = clock64();
  for (;;) {
    uint32_t done;
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(done) : "r"(bar), "r"(parity) : "memory");
    if (done) return;
    if (clock64() - from > (long long)(FRT_HY_WAIT_LIMIT)) __trap();
  }
#else
  asm volatile("{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
               ::"r"(bar), "r"(parity) : "memory");
#endif
}
__device__ __forceinline__ void tma_3d(uint32_t dst, const CUtensorMap* map, int x, int y, int z, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
               ::"r"(dst), "l"(map), "r"(x), "r"(y), "r"(z), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma_1d(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
// shared memory -> global; its source may be written again after tma_store_read()
__device__ __forceinline__ void tma_store(void* dst, uint32_t src, uint32_t bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst), "r"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void tma_store_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
__device__ __forceinline__ void tma_store_read() { asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory"); }
__device__ __forceinline__ uint32_t lds4(uint32_t a) {
  uint32_t r;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(r) : "r"(a));
  return r;
}
__device__ __forceinline__ void sts4(uint32_t a, uint32_t v) {
  asm volatile("st.shared.u32 [%0], %1;" ::"r"(a), "r"(v) : "memory");
}
// __syncthreads() of the first 128 threads
__device__ __forceinline__ void bar_state() { asm volatile("bar.sync 1, 128;" ::: "memory"); }
__device__ __forceinline__ uint4 lds16(uint32_t a) {
  uint4 r;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a));
  return r;
}
__device__ __forceinline__ void sts16(uint32_t a, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
// byte offset of 16-byte unit u of row r: rows of 128 bytes in the 128-byte swizzle, rows of 64 in the 64-byte one (which
// takes its two bits from the address bits 7 and 8: the row's second and third)
template <int UNITS = 8>
__device__ __forceinline__ uint32_t unit_at(int r, int u) {
  return r * (UNITS * 16) + ((u ^ (UNITS == 8 ? r & 7 : (r >> 1) & 3)) << 4);
}

// shared-memory operand of tcgen05.mma; lbo / sbo in bytes, sw: 2 the 128-byte swizzle, 4 the 64-byte one
__device__ __forceinline__ uint64_t op_desc(uint32_t addr, uint32_t lbo, uint32_t sbo, uint32_t sw) {
  return (uint64_t)((addr >> 4) & 0x3fff) | ((uint64_t)(lbo >> 4) << 16) | ((uint64_t)(sbo >> 4) << 32) | (1ull << 46) |
         ((uint64_t)sw << 61);
}
// K contiguous, 128-byte rows
__device__ __forceinline__ uint64_t op_k(uint32_t addr) { return op_desc(addr, 16, 1024, 2); }
// M / N contiguous: rows (one of K) of RB = 64 or 128 bytes; next: distance of the following 64 columns
template <int RB = 128>
__device__ __forceinline__ uint64_t op_mn(uint32_t addr, uint32_t next = 16) { return op_desc(addr, next, 8 * RB, RB == 128 ? 2 : 4); }
constexpr uint32_t kAmn = 1u << 15, kBmn = 1u << 16;   // instruction descriptor: that operand's M / N is contiguous
constexpr uint32_t umma_bf16(int M, int N) {
  return (1u << 4) | (1u << 7) | (1u << 10) | ((uint32_t)(N / 8) << 17) | ((uint32_t)(M / 16) << 24);
}
// 16 elements of K: D += A B^T (acc 0: D = A B^T)
__device__ __forceinline__ void umma(uint32_t d, uint64_t a, uint64_t b, uint32_t idesc, uint32_t acc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %4, 0;\n tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n}\n"
               ::"r"(d), "l"(a), "l"(b), "r"(idesc), "r"(acc) : "memory");
}
__device__ __forceinline__ void umma_commit(uint32_t bar) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void tm_after() { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }
// what this thread wrote to shared memory / TMEM becomes an operand of products another thread issues after a barrier
__device__ __forceinline__ void to_tensor() {
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
__device__ __forceinline__ void tm_ld16(float v[16], uint32_t a) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
               : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]), "=f"(v[7]), "=f"(v[8]),
                 "=f"(v[9]), "=f"(v[10]), "=f"(v[11]), "=f"(v[12]), "=f"(v[13]), "=f"(v[14]), "=f"(v[15]) : "r"(a));
}
__device__ __forceinline__ void tm_ld_wait() { asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void tm_st16(uint32_t a, const float v[16]) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16};"
               ::"r"(a), "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]), "f"(v[8]),
                 "f"(v[9]), "f"(v[10]), "f"(v[11]), "f"(v[12]), "f"(v[13]), "f"(v[14]), "f"(v[15]) : "memory");
}
__device__ __forceinline__ void tm_alloc(uint32_t slot, int cols) {
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(slot), "r"(cols));
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::);
}
__device__ __forceinline__ void tm_dealloc(uint32_t t0, int cols) {
  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(t0), "r"(cols));
}
__device__ __forceinline__ uint8_t* align1024(uint8_t* p) {
  return reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(p) + 1023) & ~uintptr_t(1023));
}

#ifdef FRT_HY_WY_PROBE
// clock64 at the phases of a chunk: [block][chunk (the first 24)][12]
__device__ long long g_wy_probe[512][24][12];
#define WY_PROBE(c, k) do { if ((c) < 24 && blockIdx.y * gridDim.x + blockIdx.x < 512) g_wy_probe[blockIdx.y * gridDim.x + blockIdx.x][c][k] = clock64(); } while (0)
#else
#define WY_PROBE(c, k)
#endif

// ------------------------------------------------------------------------------------------------- chunk operands
// A block per (key head, chunk): its two value heads share q, k and the products Q K^T, K K^T. First the causal conv of
// the chunk's rows (q, k normalised, v), in place over the projection's rows: nothing of it makes the trip through
// global memory but q and k, which the scan reads. Then per value head, in the order of the kernel it replaces: gates;
// P = (Q K^T) o M; A = beta e^(gamma_t - gamma_i) (K K^T) below the diagonal; T = (I + A)^-1 by blocks of 16;
// W = T (beta e^gamma K); U = T (beta V). Warps 0-3 work for the first value head, 4-7 for the second.
struct PrepArgs {
  const __nv_bfloat16* x;    // [R][ldx]: the channel groups of 128: kh q, kh k, vh v
  int ldx;
  const float* rs;           // per-column scales of x applied on load, or null
  const __nv_bfloat16* conv_w;      // [C][4]
  const __nv_bfloat16* conv_state;  // [3][C], the rows before row 0 (scaled)
  const __nv_bfloat16* ab;   // [R][lda]
  int lda, ab_lo;
  const float* neg_exp_a;
  const float* dt_bias;
  const float* ab_rs;        // per-column scales of ab applied on load, or null
  uint8_t* ws;
  int R, kh, vh, nchunks, C;
};

// A (below the diagonal) and T (on and below it) in one array of 64 rows: A[t][i] in place, T[t][i] point-reflected at
// [63 - t][63 - i]. Rows are 68 floats apart: the sixteen bytes that eight consecutive rows give lie in different banks.
constexpr int kLdT = kC + 4;
__device__ __forceinline__ uint32_t at_a(uint32_t at, int t, int i) { return at + (t * kLdT + i) * 4; }
__device__ __forceinline__ uint32_t at_t(uint32_t at, int t, int i) { return at + ((63 - t) * kLdT + 63 - i) * 4; }
__device__ __forceinline__ void ld4_a(float v[4], uint32_t at, int t, int i) {
  const uint4 w = lds16(at_a(at, t, i));
  v[0] = __uint_as_float(w.x); v[1] = __uint_as_float(w.y); v[2] = __uint_as_float(w.z); v[3] = __uint_as_float(w.w);
}
__device__ __forceinline__ void ld4_t(float v[4], uint32_t at, int t, int i) {   // T[t][i .. i + 3], i a multiple of 4
  const uint4 w = lds16(at_t(at, t, i + 3));
  v[3] = __uint_as_float(w.x); v[2] = __uint_as_float(w.y); v[1] = __uint_as_float(w.z); v[0] = __uint_as_float(w.w);
}
__device__ __forceinline__ void st4_t(uint32_t at, int t, int i, const float v[4]) {
  sts16(at_t(at, t, i + 3), make_uint4(__float_as_uint(v[3]), __float_as_uint(v[2]), __float_as_uint(v[1]), __float_as_uint(v[0])));
}

// The block of T at block row I, block column J, 64 lanes: a lane takes row r and four columns cc .. cc + 3.
// x: X_J = sum_{m = 16 J}^{16 I - 1} A_Im T_mJ, m ascending; left where T_IJ goes
template <int I, int J>
__device__ __forceinline__ void tile_x(uint32_t at, int r, int cc) {
  float x[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int m4 = 16 * J; m4 < 16 * I; m4 += 4) {
    float a[4];
    ld4_a(a, at, 16 * I + r, m4);
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      float tv[4];
      ld4_t(tv, at, m4 + m, 16 * J + cc);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        // (T is zero above its diagonal, where this array holds A)
        const float t_ = (m4 + m >= 16 * (J + 1) || 16 * J + cc + e <= m4 + m) ? tv[e] : 0.f;
        x[e] = fmaf(a[m], t_, x[e]);
      }
    }
  }
  st4_t(at, 16 * I + r, 16 * J + cc, x);
}
// y: T_IJ = -(T_II X_J), T_II's columns ascending
template <int I, int J>
__device__ __forceinline__ void tile_y(uint32_t at, int r, int cc, float y[4]) {
#pragma unroll
  for (int e = 0; e < 4; ++e) y[e] = 0.f;
#pragma unroll
  for (int m4 = 0; m4 < 16; m4 += 4) {
    float ti[4];
    ld4_t(ti, at, 16 * I + r, 16 * I + m4);
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      float x[4];
      ld4_t(x, at, 16 * I + m4 + m, 16 * J + cc);
      const float t_ = m4 + m <= r ? ti[m] : 0.f;
#pragma unroll
      for (int e = 0; e < 4; ++e) y[e] = fmaf(t_, x[e], y[e]);
    }
  }
}
template <int I, int J>
__device__ __forceinline__ void tile_put(uint32_t at, int r, int cc, const float y[4]) {
  const float v[4] = {-y[0], -y[1], -y[2], -y[3]};
  st4_t(at, 16 * I + r, 16 * J + cc, v);
}

struct Prep {
  static constexpr int oQK = 0;                 // per half of the 128 columns: q rows (8 KB), k rows (8 KB)
  static constexpr int oV = 32768;              // v rows of the two value heads, 16 KB each
  static constexpr int oT = oV + 32768;         // A and T of each, then T in BF16
  static constexpr int szT = kC * kLdT * 4;     // 17408
  static constexpr int oG = oT + 2 * szT;       // gamma, beta, beta e^gamma of each
  static constexpr int oBar = oG + 2 * 3 * kC * 4, smem = oBar + 64 + 1024;
};

__global__ void __launch_bounds__(256, 2) wy_prep_umma_kernel(const __grid_constant__ CUtensorMap tmX,
                                                              const __grid_constant__ PrepArgs p) {
  using L = Prep;
  extern __shared__ uint8_t raw[];
  uint8_t* base = align1024(raw);
  const uint32_t sm = sa(base);
  uint32_t* tptr = reinterpret_cast<uint32_t*>(base + L::oBar + 48);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int vh_ = tid >> 7;                                // the value head this warp works for: 0 or 1
  const int w4 = warp & 3;
  const int khead = blockIdx.x, c = blockIdx.y, h = 2 * khead + vh_;
  const int r0 = c * kC, n = min(kC, p.R - r0);
  const uint32_t bLoad = sm + L::oBar, bK = bLoad + 8, bW = bLoad + 16, bU = bLoad + 24;
  if (tid == 0) {
#pragma unroll
    for (int i = 0; i < 4; ++i) mb_init(bLoad + 8 * i, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (warp == 0) tm_alloc(sa(tptr), 256);
  float* sg = reinterpret_cast<float*>(base + L::oG) + vh_ * 3 * kC;      // gamma
  float *sb = sg + kC, *sc = sb + kC;                                     // beta, beta e^gamma
  const float dtb = p.dt_bias[h], nea = p.neg_exp_a[h];
  uint8_t* ws = p.ws + ws_head(p.nchunks, h, c);
  // the conv: a warp takes 32 rows of a channel group (q, k, v of the first and of the second value head); a lane the
  // columns 2 lane, 2 lane + 1 and those 64 on
  const int gi = warp >> 1, part = warp & 1;
  const int grp = gi == 0 ? khead : gi == 1 ? p.kh + khead : 2 * p.kh + 2 * khead + gi - 2;
  const int ca = grp * 128 + lane * 2, cb = ca + 64;
  float wv[4][4], rsv[4] = {1.f, 1.f, 1.f, 1.f};
  {
    const uint4 ua = *reinterpret_cast<const uint4*>(p.conv_w + (size_t)ca * 4);
    const uint4 ub = *reinterpret_cast<const uint4*>(p.conv_w + (size_t)cb * 4);
    const uint32_t u[8] = {ua.x, ua.y, ua.z, ua.w, ub.x, ub.y, ub.z, ub.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      wv[j][0] = bf16lo(u[2 * j]); wv[j][1] = bf16hi(u[2 * j]);
      wv[j][2] = bf16lo(u[2 * j + 1]); wv[j][3] = bf16hi(u[2 * j + 1]);
    }
    if (p.rs) {
      rsv[0] = p.rs[ca]; rsv[1] = p.rs[ca + 1]; rsv[2] = p.rs[cb]; rsv[3] = p.rs[cb + 1];
    }
  }
  __syncthreads();
  const uint32_t t0 = *tptr, mine = t0 + ((uint32_t)(w4 * 32) << 16);
  pdl_wait();
  if (tid == 0) {
    mb_expect(bLoad, 65536);
#pragma unroll
    for (int i = 0; i < 2; ++i) {   // (rows past R come as zeros)
      tma_3d(sm + L::oQK + i * 16384, &tmX, 64 * i, khead, r0, bLoad);
      tma_3d(sm + L::oQK + i * 16384 + 8192, &tmX, 64 * i, p.kh + khead, r0, bLoad);
      tma_3d(sm + L::oV + i * 8192, &tmX, 64 * i, 2 * p.kh + 2 * khead, r0, bLoad);
      tma_3d(sm + L::oV + 16384 + i * 8192, &tmX, 64 * i, 2 * p.kh + 2 * khead + 1, r0, bLoad);
    }
  }
  // (the scale of a column applied on load: bf16(x rs))
  auto scaled = [&](uint32_t a, uint32_t b, float v[4]) {
    v[0] = bf16lo(a); v[1] = bf16hi(a); v[2] = bf16lo(b); v[3] = bf16hi(b);
    if (p.rs) {
#pragma unroll
      for (int j = 0; j < 4; ++j) v[j] = round_bf16(v[j] * rsv[j]);
    }
  };
  float hist[3][4];   // the three rows in front of the warp's first
  if (part == 0) {
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      const int rr = r0 - 3 + i;
      const __nv_bfloat16* src = rr < 0 ? p.conv_state + (size_t)(3 + rr) * p.C : p.x + (size_t)rr * p.ldx;
      const uint32_t a = *reinterpret_cast<const uint32_t*>(src + ca), b = *reinterpret_cast<const uint32_t*>(src + cb);
      if (rr < 0) {   // (rows of the state carry their scale)
        hist[i][0] = bf16lo(a); hist[i][1] = bf16hi(a); hist[i][2] = bf16lo(b); hist[i][3] = bf16hi(b);
      } else {
        scaled(a, b, hist[i]);
      }
    }
  }
  const int tg = tid & 127;
  if (tg < kC) {   // ---- gates: gamma's increments and beta, a row a thread
    float gl = 0.f, b = 0.f;
    if (tg < n) {
      const __nv_bfloat16* abr = p.ab + (size_t)(r0 + tg) * p.lda;
      auto ld = [&](int col) {
        const float x = bf2f(abr[col]);
        return p.ab_rs ? round_bf16(x * p.ab_rs[col]) : x;
      };
      float a = ld(h), bb = ld(p.vh + h);
      if (p.ab_lo) { a += ld(p.ab_lo + h); bb += ld(p.ab_lo + p.vh + h); }
      const float xa = a + dtb;
      const float sp = xa > 20.f ? xa : log1pf(expf(xa));
      gl = nea * sp;
      b = round_bf16(1.f / (1.f + expf(-bb)));
    }
    sg[tg] = gl;
    sb[tg] = b;
  }
  __syncthreads();
  if (w4 == 0) {
    float a0 = sg[2 * lane], a1 = sg[2 * lane + 1], sum = a0 + a1;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const float y = __shfl_up_sync(0xffffffffu, sum, o);
      if (lane >= o) sum += y;
    }
    const float prev = sum - (a0 + a1);
    sg[2 * lane] = prev + a0;
    sg[2 * lane + 1] = prev + a0 + a1;
    sc[2 * lane] = sb[2 * lane] * expf(prev + a0);
    sc[2 * lane + 1] = sb[2 * lane + 1] * expf(prev + a0 + a1);
  }
  mb_wait(bLoad, 0);
  {
    const uint32_t op = sm + (gi < 2 ? L::oQK + gi * 8192 : L::oV + (gi - 2) * 16384), next = gi < 2 ? 16384 : 8192;
    auto at2 = [&](int r) { return op + unit_at(r, lane >> 2) + (lane & 3) * 4; };
    if (part == 1) {
#pragma unroll
      for (int i = 0; i < 3; ++i) scaled(lds4(at2(29 + i)), lds4(at2(29 + i) + next), hist[i]);
    }
    __syncthreads();   // (the rows above are overwritten from here on)
    float s0[4], s1[4], s2[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) { s0[j] = hist[0][j]; s1[j] = hist[1][j]; s2[j] = hist[2][j]; }
    const float qn = gi == 0 ? rsqrtf(128.f) : 1.f;
#pragma unroll 4
    for (int i = 0; i < 32; ++i) {
      const int r = 32 * part + i;
      const uint32_t a = at2(r);
      float s3[4], o[4];
      scaled(lds4(a), lds4(a + next), s3);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float acc = wv[j][0] * s0[j];
        acc = fmaf(wv[j][1], s1[j], acc);
        acc = fmaf(wv[j][2], s2[j], acc);
        acc = fmaf(wv[j][3], s3[j], acc);
        o[j] = silu_bf16(round_bf16(acc));
      }
      if (gi < 2) {
        const float h0 = warp_sum(o[0] * o[0] + o[1] * o[1]);
        const float h1 = warp_sum(o[2] * o[2] + o[3] * o[3]);
        const float inv = rsqrtf(h0 + h1 + 1e-6f) * qn;
#pragma unroll
        for (int j = 0; j < 4; ++j) o[j] = o[j] * inv;
      }
      sts4(a, r < n ? pack_bf16x2(o[0], o[1]) : 0u);      // (rows past R stay zero)
      sts4(a + next, r < n ? pack_bf16x2(o[2], o[3]) : 0u);
#pragma unroll
      for (int j = 0; j < 4; ++j) { s0[j] = s1[j]; s1[j] = s2[j]; s2[j] = s3[j]; }
    }
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  // ---- Q K^T (rows 0 .. 63) and K K^T (rows 64 .. 127): 16 key columns an instruction
  if (tid == 0) {
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const uint32_t o = sm + L::oQK + (ks >> 2) * 16384 + 32 * (ks & 3);
      umma(t0, op_k(o), op_k(o + 8192), umma_bf16(128, 64), ks > 0);
    }
    umma_commit(bK);
    uint8_t* d = p.ws + ws_qk(p.nchunks, p.vh, khead, c);      // q and k for the scan
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      tma_store(d + i * 8192, sm + L::oQK + i * 16384, 8192);
      tma_store(d + 16384 + i * 8192, sm + L::oQK + i * 16384 + 8192, 8192);
    }
    tma_store_commit();
  }
  if (tg < kC) {   // what the scan reads of the gates
    const float gC = sg[n - 1];
    float* G = reinterpret_cast<float*>(ws + kWsG);
    G[tg] = tg < n ? expf(gC - sg[tg]) : 0.f;
    G[kC + tg] = expf(sg[tg]);
    if (tg == 0) G[2 * kC] = expf(gC);
  }
  // beta v over the raw v rows
  const uint32_t sv = sm + L::oV + vh_ * 16384;
#pragma unroll
  for (int i = 0; i < kC * (kD / 8) / 128; ++i) {
    const int e = tg + 128 * i, half = e >> 9, t = (e >> 3) & 63;
    const uint32_t at = sv + half * 8192 + unit_at(t, e & 7);
    const uint4 x = lds16(at);
    const float bi = sb[t];
    sts16(at, make_uint4(pack_bf16x2(bi * bf16lo(x.x), bi * bf16hi(x.x)), pack_bf16x2(bi * bf16lo(x.y), bi * bf16hi(x.y)),
                         pack_bf16x2(bi * bf16lo(x.z), bi * bf16hi(x.z)), pack_bf16x2(bi * bf16lo(x.w), bi * bf16hi(x.w))));
  }
  mb_wait(bK, 0);
  tm_after();
  const uint32_t at = sm + L::oT + vh_ * L::szT;
  {
    const int t = tg & 63;
    const float gt = sg[t];
    // a row of the product, 16 columns at a time
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      float acc[16], g[16];
      tm_ld16(acc, mine + 16 * q);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint4 w = lds16(sa(sg) + (16 * q + 4 * i) * 4);
        g[4 * i] = __uint_as_float(w.x); g[4 * i + 1] = __uint_as_float(w.y);
        g[4 * i + 2] = __uint_as_float(w.z); g[4 * i + 3] = __uint_as_float(w.w);
      }
      tm_ld_wait();
      if (w4 < 2) {     // P
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          uint32_t w[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int e = 8 * u + 2 * i, col = 16 * q + e;
            const float m0 = (col <= t) ? expf(gt - g[e]) : 0.f, m1 = (col + 1 <= t) ? expf(gt - g[e + 1]) : 0.f;
            w[i] = pack_bf16x2(m0 * acc[e], m1 * acc[e + 1]);
          }
          *reinterpret_cast<uint4*>(ws + kWsP + unit_at(t, 2 * q + u)) = make_uint4(w[0], w[1], w[2], w[3]);
        }
      } else {          // A
        const float bt = sb[t];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float a[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int e = 4 * i + j, col = 16 * q + e;
            a[j] = (col < t && t < n) ? bt * expf(gt - g[e]) * acc[e] : 0.f;
          }
          // (zeros on and above the diagonal: T takes that half below)
          sts16(at_a(at, t, 16 * q + 4 * i), make_uint4(__float_as_uint(a[0]), __float_as_uint(a[1]), __float_as_uint(a[2]), __float_as_uint(a[3])));
        }
      }
    }
  }
  if (tid == 0) tma_store_read();   // q and k have left
  __syncthreads();
  // beta e^gamma k of both value heads: the second's where the q rows were, then the first's in place
#pragma unroll
  for (int i = 0; i < kC * (kD / 8) / 256; ++i) {
    const int e = tid + 256 * i, half = e >> 9, t = (e >> 3) & 63;
    const uint32_t a = sm + L::oQK + half * 16384 + 8192 + unit_at(t, e & 7);
    const uint4 x = lds16(a);
    const float* sc0 = reinterpret_cast<const float*>(base + L::oG) + 2 * kC;
    const float c0 = sc0[t], c1 = sc0[3 * kC + t];
    sts16(a - 8192, make_uint4(pack_bf16x2(c1 * bf16lo(x.x), c1 * bf16hi(x.x)), pack_bf16x2(c1 * bf16lo(x.y), c1 * bf16hi(x.y)),
                               pack_bf16x2(c1 * bf16lo(x.z), c1 * bf16hi(x.z)), pack_bf16x2(c1 * bf16lo(x.w), c1 * bf16hi(x.w))));
    sts16(a, make_uint4(pack_bf16x2(c0 * bf16lo(x.x), c0 * bf16hi(x.x)), pack_bf16x2(c0 * bf16lo(x.y), c0 * bf16hi(x.y)),
                        pack_bf16x2(c0 * bf16lo(x.z), c0 * bf16hi(x.z)), pack_bf16x2(c0 * bf16lo(x.w), c0 * bf16hi(x.w))));
  }
  // ---- T = (I + A)^-1. Diagonal blocks, a warp each, lane -> column: T[t][j] = -sum_{i = j}^{t - 1} A[t][i] T[i][j], i
  // ascending, row i's value in the lane when step i needs it
  {
    const int b0 = 16 * w4, jl = lane & 15;
    float s_[16];
#pragma unroll
    for (int t = 0; t < 16; ++t) s_[t] = 0.f;
#pragma unroll
    for (int il = 0; il < 15; ++il) {
      const float tij = il == jl ? 1.f : -s_[il];
      const bool on = il >= jl;
#pragma unroll
      for (int t = il + 1; t < 16; ++t) {
        const float upd = fmaf(*reinterpret_cast<const float*>(base + L::oT + vh_ * L::szT + ((b0 + t) * kLdT + b0 + il) * 4), tij, s_[t]);
        s_[t] = on ? upd : s_[t];
      }
    }
    __syncthreads();
    if (lane < 16) {
      float* T = reinterpret_cast<float*>(base + L::oT + vh_ * L::szT);
#pragma unroll
      for (int t = 0; t < 16; ++t)
        if (t >= jl) T[(63 - (b0 + t)) * kLdT + 63 - (b0 + jl)] = t == jl ? 1.f : -s_[t];
    }
    __syncthreads();
  }
  {
    const int r = (tid & 63) >> 2, cc = (tid & 3) * 4;
    const bool lo = w4 < 2;
    float y[4], z[4];
    if (lo) tile_x<1, 0>(at, r, cc);
    __syncthreads();
    if (lo) tile_y<1, 0>(at, r, cc, y);
    __syncthreads();
    if (lo) tile_put<1, 0>(at, r, cc, y);
    __syncthreads();
    if (lo) tile_x<2, 0>(at, r, cc); else tile_x<2, 1>(at, r, cc);
    __syncthreads();
    if (lo) tile_y<2, 0>(at, r, cc, y); else tile_y<2, 1>(at, r, cc, y);
    __syncthreads();
    if (lo) tile_put<2, 0>(at, r, cc, y); else tile_put<2, 1>(at, r, cc, y);
    __syncthreads();
    if (lo) tile_x<3, 0>(at, r, cc);
    else { tile_x<3, 1>(at, r, cc); tile_x<3, 2>(at, r, cc); }
    __syncthreads();
    if (lo) tile_y<3, 0>(at, r, cc, y);
    else { tile_y<3, 1>(at, r, cc, y); tile_y<3, 2>(at, r, cc, z); }
    __syncthreads();
    if (lo) tile_put<3, 0>(at, r, cc, y);
    else { tile_put<3, 1>(at, r, cc, y); tile_put<3, 2>(at, r, cc, z); }
    __syncthreads();
  }
  // ---- T in BF16 over A / T (through registers), K-contiguous rows
  {
    uint4 w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int e = tg + 128 * i, t = e >> 3, u = e & 7;
      float a[8];
#pragma unroll
      for (int q = 0; q < 2; ++q) ld4_t(a + 4 * q, at, t, 8 * u + 4 * q);
#pragma unroll
      for (int q = 0; q < 8; ++q) a[q] = 8 * u + q <= t ? a[q] : 0.f;
      w[i] = make_uint4(pack_bf16x2(a[0], a[1]), pack_bf16x2(a[2], a[3]), pack_bf16x2(a[4], a[5]), pack_bf16x2(a[6], a[7]));
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int e = tg + 128 * i;
      sts16(sm + L::oT + vh_ * 8192 + unit_at(e >> 3, e & 7), w[i]);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
  }
  // ---- W = T (beta e^gamma K), then U = T (beta V), both value heads side by side (128 columns each)
  const int t = w4 * 16 + lane;      // the chunk row of lanes 0-15
  const uint32_t acc = mine + 128 * vh_;
  constexpr uint32_t i2 = umma_bf16(64, 128) | kBmn;
  if (tid == 0) {
    tm_after();
#pragma unroll
    for (int v = 0; v < 2; ++v)
#pragma unroll
      for (int ks = 0; ks < 4; ++ks)
        umma(t0 + 128 * v, op_k(sm + L::oT + v * 8192 + 32 * ks),
             op_mn(sm + L::oQK + (v ? 0 : 8192) + ks * 2048, 16384), i2, ks > 0);
    umma_commit(bW);
  }
  mb_wait(bW, 0);
  tm_after();
  {
    uint4 w[16];
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      float x[16];
      tm_ld16(x, acc + 16 * q);
      tm_ld_wait();
#pragma unroll
      for (int u = 0; u < 2; ++u)
        w[2 * q + u] = make_uint4(pack_bf16x2(x[8 * u], x[8 * u + 1]), pack_bf16x2(x[8 * u + 2], x[8 * u + 3]),
                                  pack_bf16x2(x[8 * u + 4], x[8 * u + 5]), pack_bf16x2(x[8 * u + 6], x[8 * u + 7]));
    }
    __syncthreads();      // the accumulators are read: U takes them
    if (tid == 0) {
      tm_after();
#pragma unroll
      for (int v = 0; v < 2; ++v)
#pragma unroll
        for (int ks = 0; ks < 4; ++ks)
          umma(t0 + 128 * v, op_k(sm + L::oT + v * 8192 + 32 * ks), op_mn(sm + L::oV + v * 16384 + ks * 2048, 8192), i2, ks > 0);
      umma_commit(bU);
    }
    if (lane < 16) {
#pragma unroll
      for (int u = 0; u < 16; ++u) *reinterpret_cast<uint4*>(ws + kWsW + (u >> 3) * 8192 + unit_at(t, u & 7)) = w[u];
    }
  }
  mb_wait(bU, 0);
  tm_after();
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    float a[16];
    tm_ld16(a, acc + 16 * q);
    tm_ld_wait();
    if (lane < 16) {
#pragma unroll
      for (int u = 0; u < 4; ++u)
        *reinterpret_cast<float4*>(ws + kWsU + (q >> 1) * 8192 + unit_at(t, (4 * q + u) & 7)) =
            make_float4(a[4 * u], a[4 * u + 1], a[4 * u + 2], a[4 * u + 3]);
    }
  }
  __syncthreads();
  if (warp == 0) tm_dealloc(t0, 256);
}

// ------------------------------------------------------------------------------------------------- scan + output
// A block owns VB rows of one head's state for the whole run (rows of S do not depend on each other) and steps through
// the chunks: S0 = S in BF16 pairs hi + lo; V = U - W S0^T; O = e^gamma (Q S0^T) + P V; S = e^gamma_last S0 + (D V)^T K.
// N of every product is the block's VB state rows; M is the chunk's rows (64), for S^T the 128 key columns.
//
// Accumulators: an M = 128 product leaves its row m in TMEM row m, an M = 64 product its rows 16 w .. 16 w + 15 in the
// first 16 of warp w's 32 TMEM rows. So a lane of warps 0-3 holds a key column of S, then (lanes 0-15) a row of V.
// Warps 0-3 carry the state from chunk to chunk; warps 4-7 write the output behind them (two chunks' accumulators, so
// they do not hold the state up), and a lane of theirs brings the operands of the chunk after the next.
struct ScanArgs {
  float* state;           // [vh][D][D]
  __nv_bfloat16* out;     // [R][vh][D]
  const uint8_t* ws;
  // the conv state after the run (its last three rows), written beside the output: the prep kernel has read the old one
  const __nv_bfloat16* x;
  int ldx;
  const float* rs;
  __nv_bfloat16* conv_state;
  int C;
  int R, kh, vh, nchunks;
};

template <int VB>
struct Scan {
  static constexpr int RB = VB * 2;                                  // bytes of an operand row of VB columns
  static constexpr int oW = 0, oQ = 16384, oK = 32768, oP = oK + 16384, oU = oP + 8192, oG = oU + VB / 32 * 8192;   // a chunk's slot
  static constexpr int slot = oG + 1024;
  static constexpr int oHi = 2 * slot, oLo = oHi + kD * RB;          // S0 [D][VB]
  static constexpr int oDh = oLo + kD * RB, oDl = oDh + kC * RB, oV = oDl + kC * RB;   // D V hi, lo, V [C][VB]
  static constexpr int oBar = oV + kC * RB, smem = oBar + 128 + 1024;
  static constexpr int tS = 0, tW = VB, tQ = 2 * VB, tP = 4 * VB;    // accumulators, VB columns each: S^T, W S0^T, Q S0^T x 2, P V x 2
  static constexpr int cols = VB == 64 ? 512 : 256;
};

template <int VB>
__global__ void __launch_bounds__(256, 1) wy_scan_umma_kernel(const __grid_constant__ ScanArgs p) {
  using L = Scan<VB>;
  constexpr int RB = L::RB, UN = RB / 16, NG = VB / 16;
  extern __shared__ uint8_t raw[];
  uint8_t* base = align1024(raw);
  const uint32_t sm = sa(base);
  uint32_t* tptr = reinterpret_cast<uint32_t*>(base + L::oBar + 96);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int h = blockIdx.y, vb = blockIdx.x * VB, khead = h / (p.vh / p.kh);
  // a barrier per slot where a waiter may fall behind: a phase cannot pass before its waiters have seen the one before
  const uint32_t full = sm + L::oBar, doneQ = full + 16, doneP = doneQ + 16, outFree = doneP + 16, doneA = outFree + 16,
                 doneS = doneA + 8;
  if (tid == 0) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      mb_init(full + 8 * i, 1);
      mb_init(doneQ + 8 * i, 1);
      mb_init(doneP + 8 * i, 1);
      mb_init(outFree + 8 * i, 4);
    }
    mb_init(doneA, 1);
    mb_init(doneS, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (warp == 0) tm_alloc(sa(tptr), L::cols);
  __syncthreads();
  const uint32_t t0 = *tptr;
  const uint32_t mine = t0 + ((uint32_t)((warp & 3) * 32) << 16);     // a warp reads and writes its own 32 rows
  const int t = (warp & 3) * 16 + lane;                               // the chunk row of lanes 0-15
  pdl_wait();
  const int nc = p.nchunks;
  const uint8_t* wsh = p.ws + ws_head(nc, h, 0);
  const uint8_t* wqk = p.ws + ws_qk(nc, p.vh, khead, 0);
  if (warp < 4) {   // ------------------------------------------------------------------------------ the state
    float* st = p.state + ((size_t)h * kD + vb) * kD + tid;
    float S[NG][16];
#pragma unroll
    for (int g = 0; g < NG; ++g)
#pragma unroll
      for (int i = 0; i < 16; ++i) S[g][i] = st[(16 * g + i) * kD];
    for (int c = 0; c < nc; ++c) {
      const int s = c & 1, n = min(kC, p.R - c * kC);
      const uint32_t slot = sm + s * L::slot;
      if (tid == 0) WY_PROBE(c, 0);
      jitter();
      mb_wait(full + 8 * s, (c >> 1) & 1);
      if (tid == 0) WY_PROBE(c, 1);
      const float eC = *reinterpret_cast<const float*>(base + s * L::slot + L::oG + 512);
      // S0 in BF16 pairs, a row of shared memory per key column; e^gamma_last S0 is where the update starts
#pragma unroll
      for (int g = 0; g < NG; ++g) {
        uint32_t hi[8], lo[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float x0 = S[g][2 * i], x1 = S[g][2 * i + 1];
          const __nv_bfloat16 h0 = __float2bfloat16_rn(x0), h1 = __float2bfloat16_rn(x1);
          __nv_bfloat162 hh;
          hh.x = h0;
          hh.y = h1;
          hi[i] = *reinterpret_cast<uint32_t*>(&hh);
          lo[i] = pack_bf16x2(x0 - __bfloat162float(h0), x1 - __bfloat162float(h1));
        }
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const uint32_t at = unit_at<UN>(tid, 2 * g + u);
          sts16(sm + L::oHi + at, make_uint4(hi[4 * u], hi[4 * u + 1], hi[4 * u + 2], hi[4 * u + 3]));
          sts16(sm + L::oLo + at, make_uint4(lo[4 * u], lo[4 * u + 1], lo[4 * u + 2], lo[4 * u + 3]));
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) S[g][i] *= eC;
        tm_st16(mine + L::tS + 16 * g, S[g]);
      }
      to_tensor();
      bar_state();
      constexpr uint32_t i64 = umma_bf16(64, VB) | kBmn;
      if (tid == 0) {
        tm_after();
        WY_PROBE(c, 2);
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {   // W S0^T: hi then lo of every 16 key columns
          const uint64_t a = op_k(slot + L::oW + (ks >> 2) * 8192 + 32 * (ks & 3));
          umma(t0 + L::tW, a, op_mn<RB>(sm + L::oHi + ks * 16 * RB), i64, ks > 0);
          umma(t0 + L::tW, a, op_mn<RB>(sm + L::oLo + ks * 16 * RB), i64, 1);
        }
        umma_commit(doneA);
        if (c >= 2) mb_wait(outFree + 8 * s, ((c >> 1) - 1) & 1);
#pragma unroll
        for (int ks = 0; ks < 8; ++ks)     // Q S0^T: hi
          umma(t0 + L::tQ + s * VB, op_k(slot + L::oQ + (ks >> 2) * 8192 + 32 * (ks & 3)),
               op_mn<RB>(sm + L::oHi + ks * 16 * RB), i64, ks > 0);
        umma_commit(doneQ + 8 * s);
        WY_PROBE(c, 3);
      }
      mb_wait(doneA, c & 1);
      tm_after();
      if (tid == 0) WY_PROBE(c, 4);
      float acc[NG][16];
#pragma unroll
      for (int g = 0; g < NG; ++g) tm_ld16(acc[g], mine + L::tW + 16 * g);   // (whole warps execute TMEM loads)
      tm_ld_wait();
      if (lane < 16) {   // V = U - W S0^T (row t), D V in BF16 pairs, V in BF16
        const bool on = t < n;
        const float dec = *reinterpret_cast<const float*>(base + s * L::slot + L::oG + 4 * t);
        uint4 uu[NG][4];
#pragma unroll
        for (int g = 0; g < NG; ++g)
#pragma unroll
          for (int q = 0; q < 4; ++q) uu[g][q] = lds16(slot + L::oU + (g >> 1) * 8192 + unit_at(t, (g & 1) * 4 + q));
#pragma unroll
        for (int g = 0; g < NG; ++g) {
#pragma unroll
          for (int un = 0; un < 2; ++un) {
            uint32_t dh[4], dl[4], vn[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const uint4 w = uu[g][2 * un + (i >> 1)];
              const float u0 = __uint_as_float(i & 1 ? w.z : w.x), u1 = __uint_as_float(i & 1 ? w.w : w.y);
              const float x0 = on ? u0 - acc[g][8 * un + 2 * i] : 0.f, x1 = on ? u1 - acc[g][8 * un + 2 * i + 1] : 0.f;
              const float d0 = on ? __fmul_rn(x0, dec) : 0.f, d1 = on ? __fmul_rn(x1, dec) : 0.f;
              const __nv_bfloat16 h0 = __float2bfloat16_rn(d0), h1 = __float2bfloat16_rn(d1);
              __nv_bfloat162 hh;
              hh.x = h0;
              hh.y = h1;
              dh[i] = *reinterpret_cast<uint32_t*>(&hh);
              dl[i] = pack_bf16x2(d0 - __bfloat162float(h0), d1 - __bfloat162float(h1));
              vn[i] = pack_bf16x2(x0, x1);
            }
            const uint32_t at = unit_at<UN>(t, 2 * g + un);
            sts16(sm + L::oDh + at, make_uint4(dh[0], dh[1], dh[2], dh[3]));
            sts16(sm + L::oDl + at, make_uint4(dl[0], dl[1], dl[2], dl[3]));
            sts16(sm + L::oV + at, make_uint4(vn[0], vn[1], vn[2], vn[3]));
          }
        }
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      bar_state();
      if (tid == 0) {
        WY_PROBE(c, 5);
        tm_after();
        constexpr uint32_t iS = umma_bf16(128, VB) | kAmn | kBmn;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {   // S^T += K^T (D V)
          const uint64_t a = op_mn(slot + L::oK + ks * 2048, 8192);
          umma(t0 + L::tS, a, op_mn<RB>(sm + L::oDh + ks * 16 * RB), iS, 1);
          umma(t0 + L::tS, a, op_mn<RB>(sm + L::oDl + ks * 16 * RB), iS, 1);
        }
        umma_commit(doneS);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks)     // P V
          umma(t0 + L::tP + s * VB, op_k(slot + L::oP + 32 * ks), op_mn<RB>(sm + L::oV + ks * 16 * RB), i64, ks > 0);
        umma_commit(doneP + 8 * s);
        WY_PROBE(c, 6);
      }
      jitter();
      mb_wait(doneS, c & 1);
      tm_after();
      if (tid == 0) WY_PROBE(c, 7);
#pragma unroll
      for (int g = 0; g < NG; ++g) tm_ld16(S[g], mine + L::tS + 16 * g);
      tm_ld_wait();
    }
#pragma unroll
    for (int g = 0; g < NG; ++g)
#pragma unroll
      for (int i = 0; i < 16; ++i) st[(16 * g + i) * kD] = S[g][i];
  } else {   // ------------------------------------------------------------------------- the output and the operands
    auto fetch = [&](int c) {
      const uint32_t slot = sm + (c & 1) * L::slot, bar = full + 8 * (c & 1);
      const uint8_t* w = wsh + (size_t)c * kWsChunk;
      mb_expect(bar, L::slot);
      tma_1d(slot + L::oG, w + kWsG, 1024, bar);
      tma_1d(slot + L::oW, w + kWsW, 16384, bar);
      tma_1d(slot + L::oQ, wqk + (size_t)c * kWsQK, 32768, bar);      // q, then k
      tma_1d(slot + L::oU, w + kWsU + vb / 32 * 8192, VB / 32 * 8192, bar);
      tma_1d(slot + L::oP, w + kWsP, 8192, bar);
    };
    if (tid == 128) {
      fetch(0);
      if (nc > 1) fetch(1);
    }
    if (p.conv_state) {
      const int per = p.C / (gridDim.x * gridDim.y), i = tid - 128, col = (blockIdx.y * gridDim.x + blockIdx.x) * per + i;
      if (i < per) {
        __nv_bfloat16 v[3];
#pragma unroll
        for (int j = 0; j < 3; ++j) {
          const int src = p.R - 3 + j;
          if (src < 0) {
            v[j] = p.conv_state[(size_t)(3 + src) * p.C + col];
          } else {
            const __nv_bfloat16 y = p.x[(size_t)src * p.ldx + col];
            v[j] = p.rs ? __float2bfloat16_rn(__bfloat162float(y) * p.rs[col]) : y;
          }
        }
#pragma unroll
        for (int j = 0; j < 3; ++j) p.conv_state[(size_t)j * p.C + col] = v[j];
      }
    }
    for (int c = 0; c < nc; ++c) {
      const int s = c & 1, n = min(kC, p.R - c * kC);
      float aq[NG][16], ap[NG][16], e_ = 0.f;
      if (lane < 16) e_ = *reinterpret_cast<const float*>(wsh + (size_t)c * kWsChunk + kWsG + 256 + 4 * t);
      mb_wait(doneQ + 8 * s, (c >> 1) & 1);
      tm_after();
#pragma unroll
      for (int g = 0; g < NG; ++g) tm_ld16(aq[g], mine + L::tQ + s * VB + 16 * g);
      mb_wait(doneP + 8 * s, (c >> 1) & 1);
      jitter();
      if (tid == 128 && c + 2 < nc) fetch(c + 2);   // every product of this chunk is done: its slot is free
      tm_after();
#pragma unroll
      for (int g = 0; g < NG; ++g) tm_ld16(ap[g], mine + L::tP + s * VB + 16 * g);
      tm_ld_wait();
      jitter();
      if (lane == 0) mb_arrive(outFree + 8 * s);
      if (lane < 16 && t < n) {
        __nv_bfloat16* o = p.out + ((size_t)(c * kC + t) * p.vh + h) * kD + vb;
#pragma unroll
        for (int g = 0; g < NG; ++g)
#pragma unroll
          for (int un = 0; un < 2; ++un) {
            uint32_t w[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const int e = 8 * un + 2 * i;
              w[i] = pack_bf16x2(e_ * aq[g][e] + ap[g][e], e_ * aq[g][e + 1] + ap[g][e + 1]);
            }
            *reinterpret_cast<uint4*>(o + 16 * g + 8 * un) = make_uint4(w[0], w[1], w[2], w[3]);
          }
      }
    }
  }
  __syncthreads();
  if (warp == 0) tm_dealloc(t0, L::cols);
}

typedef CUresult (*EncodeTiled)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                                const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

// boxes of 64 columns x 1 head x 64 rows of [R][heads][128] BF16 (a row every `row` elements), 128-byte swizzle; rows
// past R come as zeros
bool rows_map(CUtensorMap* m, const void* p, int R, int heads, int row) {
  static EncodeTiled fn = [] {
    void* fp = nullptr;
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fp, cudaEnableDefault, &q);
    return reinterpret_cast<EncodeTiled>(fp);
  }();
  if (!fn) return false;
  const cuuint64_t dims[3] = {(cuuint64_t)kD, (cuuint64_t)heads, (cuuint64_t)R};
  const cuuint64_t strides[2] = {(cuuint64_t)kD * 2, (cuuint64_t)row * 2};
  const cuuint32_t box[3] = {64, 1, (cuuint32_t)kC}, es[3] = {1, 1, 1};
  return fn(m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(p), dims, strides, box, es,
            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

template <int VB>
int launch_scan(const ScanArgs& p, cudaStream_t s, int pdl) {
  static const bool attr = cudaFuncSetAttribute(wy_scan_umma_kernel<VB>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                Scan<VB>::smem) == cudaSuccess;
  if (!attr) return 3;
  return rc_of(launch_k(wy_scan_umma_kernel<VB>, dim3(kD / VB, p.vh), dim3(256), Scan<VB>::smem, s, pdl, p));
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

extern "C" size_t frt_hy_gdn_long_umma_ws_bytes(int R, int kh, int vh) { return ws_qk((R + kC - 1) / kC, vh, kh, 0); }

extern "C" int frt_hy_gdn_long_umma(const frt_hy_gdn_long_umma_args* a, cudaStream_t s) {
  const int R = a->R, kh = a->kh, vh = a->vh, C = (2 * kh + vh) * kD;
  if (R < 1 || kh < 1 || vh != 2 * kh) return 1;      // two value heads per key head
  if (((uintptr_t)a->x | (uintptr_t)a->ws | (uintptr_t)a->out | (uintptr_t)a->conv_w) & 15 || a->ldx % 8) return 2;
  static const bool attr = cudaFuncSetAttribute(wy_prep_umma_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                Prep::smem) == cudaSuccess;
  if (!attr) return 3;
  static const int env = [] { const char* e = std::getenv("FRT_HY_GDN_LONG_VB"); return e ? std::atoi(e) : 0; }();
  const int vb = a->vb ? a->vb : env ? env : 32, nc = (R + kC - 1) / kC;
  const __nv_bfloat16* x = (const __nv_bfloat16*)a->x;
  if (a->stage != 2) {
    CUtensorMap mx;
    if (!rows_map(&mx, x, R, C / kD, a->ldx)) return 4;
    const PrepArgs p{x, a->ldx, a->rs, (const __nv_bfloat16*)a->conv_w, (const __nv_bfloat16*)a->conv_state,
                     (const __nv_bfloat16*)a->ab, a->ldab, a->ab_lo, a->neg_exp_a, a->dt_bias, a->ab_rs, (uint8_t*)a->ws,
                     R, kh, vh, nc, C};
    const int rc = rc_of(launch_k(wy_prep_umma_kernel, dim3(kh, nc), dim3(256), Prep::smem, s, a->pdl, mx, p));
    if (rc || a->stage == 1) return rc;
  }
  const ScanArgs p{a->rec_state, (__nv_bfloat16*)a->out, (const uint8_t*)a->ws, x, a->ldx, a->rs,
                   (__nv_bfloat16*)a->conv_state, C, R, kh, vh, nc};
  if (vb == 64) return launch_scan<64>(p, s, a->pdl);
  if (vb == 32) return launch_scan<32>(p, s, a->pdl);
  return 1;
}

#ifdef FRT_HY_WY_PROBE
extern "C" int frt_hy_wy_probe(void* host, int bytes) { return (int)cudaMemcpyFromSymbol(host, g_wy_probe, bytes); }
#endif
