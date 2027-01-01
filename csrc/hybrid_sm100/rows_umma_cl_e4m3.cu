// SPDX-License-Identifier: Apache-2.0
//
// y[R, N] = x[R, K] . W[N, K]^T for R <= 16 BF16 rows and an FP8 (E4M3) weight on tcgen05 (SM 10.0): the product of the
// shared rows GEMM (csrc/hybrid_sm120/rows_gemm.cu, mma.sync), which no tcgen05 instruction takes as it is (FP8-like on
// both sides, or 16 bits on both).
//
// A BF16 value has eight significant bits, an E4M3 value four: x is the sum of two E4M3 values, its upper and its lower
// half, each on a power-of-two scale per 32 columns (UE8M0, as MXFP8 has them). The weight is multiplied as it is
// stored, by the two halves as two sets of rows of one kind::mxf8f6f4 MMA (N = 2 x rows; an MMA takes as long for 32
// rows as for 8), and the two FP32 sums are added. Nothing expands the weight: that would be 16 KB in and 32 KB out of
// shared memory per stage, and twice the MMAs; the halves of a stage are 4 KB at 16 rows.
// What the two halves hold: with 2^E <= max |x| < 2^(E + 1) over a block's 32 columns of a row, every x of at least
// 2^(E - 13) exactly and a smaller one to 2^(E - 21). A row with an Inf or a NaN gives NaN.
//
// The cluster per 128-row output tile, the split of K over its blocks, the hand-over of the sums through distributed
// shared memory and the epilogue are rows_umma_cl.cu's (its FP8 form); the operand is made here, stage by stage beside
// the weight stream: TMA brings a stage's BF16 rows into the stage's buffer, a warp per eight rows splits them, and the
// stage is full when the weight box and the halves are in.
#include <cuda.h>
#include <cuda_fp16.h>

#include <cstdlib>

#include "hybrid_sm100/rows_umma_cl.h"        // the names of the knobs
#include "hybrid_sm100/rows_umma_cl_e4m3.h"
#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/hybrid_sm120.h"
#include "hybrid_sm120/launch.cuh"

namespace frt_hybrid {
namespace {

constexpr int kSmemSm = 232448;   // shared memory of an SM
// The blocks a product is cut into at most, and two issuing threads a block below that many: rows_umma_cl.cu's numbers
// (measured on a B200). Constants, so that the split of K, and with it a row's bits, is the shape's alone.
constexpr int kBlocks = 200;
constexpr int kTwoIssuers = 222;
constexpr int kMakers = 4;        // warps that split the rows, after the four that stream, issue and finish

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
               ::"r"(bar), "r"(parity) : "memory");
}
// the arrivals of other blocks of the cluster, and what they stored before them
__device__ __forceinline__ void mbar_wait_cluster(uint32_t bar) {
  asm volatile("{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n @!p bra WAIT_%=;\n}\n"
               ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_arrive_cluster(uint32_t bar) {
  asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ uint32_t in_block(uint32_t addr, uint32_t rank) {   // the address in block `rank` of the cluster
  uint32_t a;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(a) : "r"(addr), "r"(rank));
  return a;
}
__device__ __forceinline__ void store4_cluster(uint32_t addr, const float* v) {
  asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};" ::"r"(addr), "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]) : "memory");
}
__device__ __forceinline__ void tma_2d(uint32_t dst, const CUtensorMap* map, int x, int y, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               ::"r"(dst), "l"(map), "r"(x), "r"(y), "r"(bar) : "memory");
}
// A thread's plain stores to shared memory so far, for the copies and MMAs that read it (they do not see it in the order
// of the thread's other accesses, whatever barrier is arrived on after them: without this a product in a few differed in
// its last bits from run to run). FRT_HY_UMMA_E4M3_NO_FENCE: a mutant for the tests.
__device__ __forceinline__ void stores_for_tcgen05() {
#ifndef FRT_HY_UMMA_E4M3_NO_FENCE
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
}
// K-major operand, rows of 128 B in the 128-byte swizzle: 16-byte piece u of row r at (u ^ (r & 7))
__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {
  return (uint64_t)((addr >> 4) & 0x3fff) | (1ull << 16) | (64ull << 32) | (1ull << 46) | (2ull << 61);
}
// 32 rows of 16 B, no swizzle (the source of tcgen05.cp 32x128b)
__device__ __forceinline__ void sf_to_tmem(uint32_t tmem, uint32_t smem) {
  const uint64_t d = (uint64_t)((smem >> 4) & 0x3fff) | (8ull << 32) | (1ull << 46);
  asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(tmem), "l"(d));
}
// the first four warps of a block: the others split rows and are gone when these finish
__device__ __forceinline__ void sync_first() { asm volatile("barrier.cta.sync.aligned 1, 128;" ::: "memory"); }

// A stage's buffer, NB rows of x: the weight box, the codes of the 2 NB rows of the MMA (NB upper halves, NB lower), the
// BF16 rows. Multiples of 1024 (the swizzle follows the address).
template <int NB>
struct Slot {
  static constexpr int weight = 16384, codes = 2 * NB * 128, rows = NB * 256, bytes = weight + codes + rows;
};

// shared memory of a block (bytes from its 1024-aligned base) and its TMEM columns: the same in every block of a call
struct Layout {
  int S;                        // stages in flight
  int o_sf;                     // the halves' scales, 512 B a stage in flight: 32 rows of 16 B
  int o_unit;                   // the weight's unit scales
  int o_recv;                   // the cluster's accumulators of this block's outputs [P][NB / 4][own][4 rows]
  int o_stat;                   // scales of this block's outputs [128]
  int o_norm;                   // the norm's warp sums [4][8], the rows' factors [4], its weight's columns of this block
  int o_bars;                   // barriers full[S], empty[S], rows[S], done[2], received
  int o_misc;                   // TMEM base
  int tmem;                     // accumulators of the two issuers (2 NB columns each), unit scales (4), 4 per stage in flight
};

struct Params {
  int R, N, K;
  int stages;                   // stages of a tile (K / 128)
  int C;                        // blocks per tile, the cluster
  int Q;                        // issuing threads per block
  int early, commit;
  Layout L;
  const __nv_bfloat16* x;       // (read here for the norm's sums; the stages' rows come by TMA)
  int ldx;
  const __nv_bfloat16* nw;
  float eps, offset;
  void* y;
  int ldy, epilogue;
  int seg_end[4];
  float seg_scale[4];
  const float* row_scale;
#ifdef FRT_HY_UMMA_PROBE
  unsigned long long* probe;    // [blocks][16]: globaltimer at entry / after the wait / at exit, clock64 at the phase boundaries
#endif
};
#ifdef FRT_HY_UMMA_PROBE
__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
#define PROBE(i) if (threadIdx.x == 0 && p.probe) p.probe[(size_t)blockIdx.x * 16 + (i)] = (i) == 0 || (i) >= 9 ? gtimer() : (unsigned long long)clock64()
#else
#define PROBE(i)
#endif
// A build for finding races: every thread stops for a random time (0 .. 4 us) around the hand-overs between threads,
// blocks and copies.
#ifdef FRT_HY_UMMA_JITTER
__device__ __noinline__ void jitter(uint32_t salt) {
  uint32_t h = (uint32_t)clock64() ^ (threadIdx.x * 2654435761u) ^ (blockIdx.x * 40503u) ^ (salt * 0x9e3779b9u);
  h ^= h >> 15; h *= 0x2c1b3c6du; h ^= h >> 12; h *= 0x297a2d39u; h ^= h >> 15;
  if (h & 0x30000) return;                              // one in four
  const long long until = clock64() + (h & 0x1fff);
  while (clock64() < until) {}
}
#define JITTER(i) jitter(i)
#else
#define JITTER(i)
#endif

__device__ __forceinline__ float wscale(const Params& p, int row) {
  if (p.row_scale) return row < p.N ? p.row_scale[row] : 0.f;
  float s = p.seg_scale[3];
#pragma unroll
  for (int i = 2; i >= 0; --i)
    if (row < p.seg_end[i]) s = p.seg_scale[i];
  return s;
}

__device__ __forceinline__ uint32_t two_e4m3(half2 v) {        // {lo, hi} FP16 -> two E4M3 bytes, to nearest
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r) : "r"(*reinterpret_cast<uint32_t*>(&v)));
  return r;
}
__device__ __forceinline__ half2 e4m3_half2(uint32_t two) {    // ... and back, exact
  uint32_t r;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"((uint16_t)two));
  return *reinterpret_cast<half2*>(&r);
}

// the larger one, NaN if one is (fmaxf returns the other)
__device__ __forceinline__ float max_nan(float a, float b) {
  float r;
  asm("max.NaN.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

// 32 BF16 values (w: two a word) = hi * 2^(sh - 127) + lo * 2^(sl - 127): four codes a word, returns sh | sl << 8.
// t = x scaled to |t| < 2^8: its upper half is t to the nearest E4M3 (four bits), the rest has four bits again and is an
// E4M3 value 2^4 further down. Every step is exact in FP16 for t of 2^-16 and more.
__device__ __forceinline__ uint32_t split32(const uint32_t* w, uint32_t* hi, uint32_t* lo) {
  // The largest value's exponent. The low half of a word under its high one does not change that one's, but makes an Inf
  // there a NaN.
  float m = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) m = max_nan(m, max_nan(fabsf(__uint_as_float(w[i])), fabsf(__uint_as_float(w[i] << 16))));
  const int e = (int)(__float_as_uint(m) >> 23), be = max(e, 11);      // (11: the lower scale's byte is not negative)
  const float inv = __uint_as_float((uint32_t)(261 - be) << 23);       // 2^(7 - (be - 127))
  const uint32_t inv2 = pack_bf16x2(inv, inv);
  const half2 k16 = __float2half2_rn(16.f);
  const uint32_t bad = e == 255 ? 0x7f7f7f7fu : 0u;   // an Inf or a NaN in the block: NaN codes (a NaN scale does not give NaN)
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    uint32_t h[2], l[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const uint32_t s = bf16x2_mul(w[2 * i + j], inv2);
      const half2 t = __floats2half2_rn(bf16lo(s), bf16hi(s));
      h[j] = two_e4m3(t);
      l[j] = two_e4m3(__hmul2(__hsub2(t, e4m3_half2(h[j])), k16));
    }
    hi[i] = h[0] | (h[1] << 16) | bad;
    lo[i] = l[0] | (l[1] << 16);
  }
  return (uint32_t)(be - 7) | ((uint32_t)(be - 11) << 8);
}

// block `rank` of P owns the outputs [own_first(rank), own_first(rank + 1)) of a tile
__device__ __forceinline__ int own_first(int rank, int P) { return 128 * rank / P; }
__device__ __forceinline__ int owner_of(int out, int P) { return ((out + 1) * P - 1) / 128; }

// NB: rows of a call (8 or 16)
template <int NB>
__device__ __forceinline__ void load_acc(uint32_t addr, uint32_t* d) {   // 2 NB columns of this thread's output
  if constexpr (NB == 8) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]),
                   "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15])
                 : "r"(addr));
  } else {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
                 "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]),
                   "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15]),
                   "=r"(d[16]), "=r"(d[17]), "=r"(d[18]), "=r"(d[19]), "=r"(d[20]), "=r"(d[21]), "=r"(d[22]), "=r"(d[23]),
                   "=r"(d[24]), "=r"(d[25]), "=r"(d[26]), "=r"(d[27]), "=r"(d[28]), "=r"(d[29]), "=r"(d[30]), "=r"(d[31])
                 : "r"(addr));
  }
}

// NORM: the rows are normed here (p.nw); the values of rmsnorm_kernel<20>
template <int NB, bool NORM>
__global__ void __launch_bounds__(128 + 32 * kMakers, 2) rows_umma_cl_e4m3_kernel(const __grid_constant__ CUtensorMap tmW,
                                                                                  const __grid_constant__ CUtensorMap tmX,
                                                                                  const __grid_constant__ Params p) {
  using Sl = Slot<NB>;
  // E4M3 x E4M3 with UE8M0 scales; K-major operands, FP32 sums, N = 2 NB, M = 128
  constexpr uint32_t kIdesc = (1u << 23) | ((uint32_t)(2 * NB / 8) << 17) | (8u << 24);
  constexpr int kUnits = NB / 8;                       // units of eight rows a stage
  extern __shared__ uint8_t raw[];
  uint8_t* base = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(raw) + 1023) & ~uintptr_t(1023));
  const int S = p.L.S, P = p.C, Q = p.Q;
  const uint32_t sbase = smem_u32(base), bars = sbase + p.L.o_bars;
#define BAR_FULL(i) (bars + 8 * (i))
#define BAR_EMPTY(i) (bars + 8 * (S + (i)))
#define BAR_ROWS(i) (bars + 8 * (2 * S + (i)))
#define BAR_DONE(q) (bars + 8 * (3 * S + (q)))
#define BAR_RECV (bars + 8 * (3 * S + 2))
  uint32_t* tptr = reinterpret_cast<uint32_t*>(base + p.L.o_misc);
  float* wsc = reinterpret_cast<float*>(base + p.L.o_stat);
  float* red = reinterpret_cast<float*>(base + p.L.o_norm);          // [4][8], factors [4]
  const __nv_bfloat16* nws = reinterpret_cast<const __nv_bfloat16*>(red + 64);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  // the cluster's tile, this block's stages of it, the outputs it owns
  const int rank = blockIdx.x % P, tile = blockIdx.x / P;
  const int s0 = rank * p.stages / P, n = (rank + 1) * p.stages / P - s0;
  const int o0 = own_first(rank, P), own = own_first(rank + 1, P) - o0;
  PROBE(0); PROBE(1);

  if (tid == 0) {
#pragma unroll 1
    for (int i = 0; i < 3 * S + 2; ++i) mbar_init(bars + 8 * i, i < S ? 1 + kUnits : 1);
    mbar_init(BAR_RECV, P * own);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  JITTER(1);
  if (P > 1) asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");   // this block's barriers are ready
  // stage `it` of this block into its buffer: the weight, which can start before the wait, and the BF16 rows
  auto weight = [&](int it) {
    const int slot = it % S;
    mbar_expect_tx(BAR_FULL(slot), Sl::weight);
    tma_2d(sbase + slot * Sl::bytes, &tmW, (s0 + it) * 128, tile * 128, BAR_FULL(slot));
  };
  auto rows = [&](int it) {
    const int slot = it % S;
    mbar_expect_tx(BAR_ROWS(slot), Sl::rows);
    tma_2d(sbase + slot * Sl::bytes + Sl::weight + Sl::codes, &tmX, (s0 + it) * 128, 0, BAR_ROWS(slot));
  };
  if ((p.early & 1) && tid == 0)
    for (int it = 0; it < min(n, S); ++it) weight(it);
  auto tmem_alloc = [&] {
    if (warp == 0) {
      asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(smem_u32(tptr)), "r"(p.L.tmem));
      asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::);
    }
  };
  if (p.early & 2) tmem_alloc();
  // static data: the scales of the outputs this block owns, the weight's unit scales, the norm weight's columns
  if (tid < own) wsc[tid] = wscale(p, tile * 128 + o0 + tid);
  if (tid < 32)    // UE8M0 127 = 2^0
    *reinterpret_cast<uint4*>(base + p.L.o_unit + tid * 16) = make_uint4(0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu);
  if constexpr (NORM) {
    for (int i = tid; i < n * 16; i += blockDim.x)
      *reinterpret_cast<uint4*>(const_cast<__nv_bfloat16*>(nws) + i * 8) = *reinterpret_cast<const uint4*>(p.nw + s0 * 128 + i * 8);
  }
  PROBE(2);
  pdl_wait();   // the rows are the previous kernel's
  PROBE(3); PROBE(10);
  if (!(p.early & 2)) tmem_alloc();

  JITTER(2);
  if (tid == 0) {
    if (!(p.early & 1))
      for (int it = 0; it < min(n, S); ++it) weight(it);
    for (int it = 0; it < min(n, S); ++it) rows(it);
  }
  // The rows a residual epilogue adds to are read here (nothing writes them any more) and used at the end; an item of
  // this block's epilogue is four rows of one output, a block alone on its tile has all rows of an output per thread.
  constexpr int kItems = 2;                       // items of a thread at most: 64 outputs x 4 / 128
  const int items = own * (NB / 4);
  __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(p.y);
  __nv_bfloat16 old[NB];
  if (p.epilogue == FRT_HY_EPI_ADD && tid < 128) {
    if (P == 1) {
      const int row = tile * 128 + tid;
#pragma unroll
      for (int r = 0; r < NB; ++r)
        if (r < p.R && row < p.N) old[r] = yb[(size_t)r * p.ldy + row];
    } else {
#pragma unroll
      for (int j = 0; j < kItems; ++j) {
        const int i = tid + 128 * j, row = tile * 128 + o0 + i % own;
        if (i < items && row < p.N) {
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const int r = i / own * 4 + k;
            if (r < p.R) old[4 * j + k] = yb[(size_t)r * p.ldy + row];
          }
        }
      }
    }
  }
  if constexpr (NORM) {   // sums of squares in rmsnorm_kernel<20>'s order: thread t the columns t + 256 i, a warp sum, the warps in order
    static_assert(128 + 32 * kMakers == 256);
#pragma unroll 1
    for (int r = 0; r < p.R; ++r) {
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 20; ++i) {
        const int c = tid + i * 256;
        const float v = c < p.K ? bf2f(p.x[(size_t)r * p.ldx + c]) : 0.f;
        ss += v * v;
      }
      ss = warp_sum(ss);
      if (lane == 0) red[r * 8 + warp] = ss;
    }
    __syncthreads();
    if (tid < p.R) {
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) ss += red[tid * 8 + i];
      red[32 + tid] = rsqrtf(ss / p.K + p.eps);
    }
  }
  stores_for_tcgen05();    // (the unit scales)
  __syncthreads();
  PROBE(4);

  if (warp >= 4) {
    // ---------------------------------------------------------------- the two halves of the rows, eight rows a unit
    // A buffer belongs to the same warps every time (a wait for a barrier's phase says nothing to a thread that did not
    // wait for the phase before). A lane has one row's block of 32 columns.
    const int j = lane >> 2, b = lane & 3;
    for (int it = 0; it < n; ++it) {
      const int slot = it % S;
#pragma unroll
      for (int h = 0; h < kUnits; ++h) {
        if ((slot * kUnits + h) % kMakers != warp - 4) continue;
        JITTER(8);
        mbar_wait(BAR_ROWS(slot), (it / S) & 1);
        uint8_t* st = base + slot * Sl::bytes + Sl::weight;
        const int r = 8 * h + j;
        const uint4* src = reinterpret_cast<const uint4*>(st + Sl::codes + r * 256 + b * 64);
        uint4 v[4] = {src[0], src[1], src[2], src[3]};
        uint32_t* w = reinterpret_cast<uint32_t*>(v);
        if constexpr (NORM) {
          if (r < p.R) {
            const uint4* nsrc = reinterpret_cast<const uint4*>(nws + it * 128 + b * 32);
            const uint4 nv[4] = {nsrc[0], nsrc[1], nsrc[2], nsrc[3]};
            const uint32_t* nw = reinterpret_cast<const uint32_t*>(nv);
            const float f = red[32 + r];
#pragma unroll
            for (int i = 0; i < 16; ++i)
              w[i] = pack_bf16x2(bf16lo(w[i]) * f * (p.offset + bf16lo(nw[i])), bf16hi(w[i]) * f * (p.offset + bf16hi(nw[i])));
          }
        }
        uint32_t hi[8], lo[8];
        const uint32_t sc = split32(w, hi, lo);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int at = ((2 * b + i) ^ j) << 4;       // (rows r and NB + r have r's last three bits)
          *reinterpret_cast<uint4*>(st + r * 128 + at) = make_uint4(hi[4 * i], hi[4 * i + 1], hi[4 * i + 2], hi[4 * i + 3]);
          *reinterpret_cast<uint4*>(st + (NB + r) * 128 + at) = make_uint4(lo[4 * i], lo[4 * i + 1], lo[4 * i + 2], lo[4 * i + 3]);
        }
        uint8_t* sf = base + p.L.o_sf + slot * 512;    // byte b: the block of 32 columns the MMA b of the stage takes
        sf[16 * r + b] = (uint8_t)sc;
        sf[16 * (NB + r) + b] = (uint8_t)(sc >> 8);
        stores_for_tcgen05();
        JITTER(9);
        __syncwarp();                                  // the warp's stores (made of what it read), then its arrival
        if (lane == 0) mbar_arrive(BAR_FULL(slot));
      }
    }
    if (P > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }
  const uint32_t t0 = *tptr;

  // ------------------------------------------------------------------ the weight stream and the MMAs
  if (tid == 0) {                                        // producer: the stages past the first S
    for (int it = S; it < n; ++it) {
      mbar_wait(BAR_EMPTY(it % S), (it / S - 1) & 1);
      JITTER(3);
      weight(it);
      rows(it);
    }
  } else if (lane == 0 && warp <= Q) {
    // Issuer q: the stages q, q + Q, ... into its own accumulators. S is a multiple of Q, so a buffer is one issuer's.
    const int q = warp - 1;
    const uint32_t tD = t0 + 2 * NB * q, tUnit = t0 + 4 * NB;
    sf_to_tmem(tUnit, sbase + p.L.o_unit);               // (two issuers: the same bytes twice)
    for (int it = q; it < n; it += Q) {
      const int slot = it % S;
      const uint32_t st = sbase + slot * Sl::bytes;
      JITTER(4);
      mbar_wait(BAR_FULL(slot), (it / S) & 1);
      const uint32_t tSF = tUnit + 4 + 4 * slot;
      sf_to_tmem(tSF, sbase + p.L.o_sf + slot * 512);
#pragma unroll
      for (int b = 0; b < 4; ++b) {                      // 32 columns each; byte b of a scale word (the scale factor id)
        const uint64_t da = desc_sw128(st + 32 * b), db = desc_sw128(st + Sl::weight + 32 * b);
        const uint32_t acc = it == q && b == 0 ? 0u : 1u;   // the first MMA starts the accumulators
        asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %4, 0;\n"
                     " tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%5], [%6], p;\n}\n"
                     ::"r"(tD), "l"(da), "l"(db), "r"(kIdesc | ((uint32_t)b << 4)), "r"(acc), "r"(tUnit), "r"(tSF));
      }
      if (p.commit == 0 || it + S < n)
        asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(BAR_EMPTY(slot)) : "memory");
    }
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(BAR_DONE(q)) : "memory");
  }
  PROBE(5);
  mbar_wait(BAR_DONE(0), 0);    // every MMA of this block is done
  if (Q == 2) mbar_wait(BAR_DONE(1), 0);
  PROBE(6);
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

  // ------------------------------------------------------------------ this block's sums: an issuer's two halves, the issuers in order
  float acc[NB];
  {
    uint32_t d[2][2 * NB];
    const uint32_t ta = t0 + ((uint32_t)(warp * 32) << 16);
    load_acc<NB>(ta, d[0]);
    if (Q == 2) load_acc<NB>(ta + 2 * NB, d[1]);
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
    for (int r = 0; r < NB; ++r) {
      acc[r] = __uint_as_float(d[0][r]) + __uint_as_float(d[0][NB + r]);
      if (Q == 2) acc[r] += __uint_as_float(d[1][r]) + __uint_as_float(d[1][NB + r]);
    }
  }
  auto tmem_free = [&] {          // once every warp has read its rows
    sync_first();
    if (warp == 0) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(t0), "r"(p.L.tmem));
  };
  // the FP32 value and its epilogue, for row r of output `row` (frt_hy_rows_gemm's)
  auto store = [&](int r, int row, float a, float ws, __nv_bfloat16 was) {
    const float v = a * ws;
    const size_t at = (size_t)r * p.ldy + row;
    if (p.epilogue == FRT_HY_EPI_F32) reinterpret_cast<float*>(p.y)[at] = v;
    else if (p.epilogue == FRT_HY_EPI_ADD) yb[at] = __float2bfloat16_rn(bf2f(was) + round_bf16(v));
    else yb[at] = __float2bfloat16_rn(v);
  };
  if (P == 1) {                 // the tile's sums are this block's
    PROBE(7);
    const int row = tile * 128 + tid;
    if (row < p.N) {
      const float ws = wsc[tid];
#pragma unroll
      for (int r = 0; r < NB; ++r)
        if (r < p.R) store(r, row, acc[r], ws, old[r]);
    }
    PROBE(8);
    tmem_free();
    PROBE(9);
    return;
  }

  // ------------------------------------------------------------------ the cluster's sums, each at its output's owner
  const int own_max = (127 + P) / P;
  auto slot_of = [&](int from, int r4, int out) { return p.L.o_recv + ((from * (NB / 4) + r4) * own_max + out) * 16; };
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // every block's barriers are ready (long since)
  {
    const int to = owner_of(tid, P), out = tid - own_first(to, P);
    JITTER(5);
#pragma unroll
    for (int r4 = 0; r4 < NB / 4; ++r4)
      if (4 * r4 < p.R) store4_cluster(in_block(sbase + slot_of(rank, r4, out), to), acc + 4 * r4);
    JITTER(6);
    mbar_arrive_cluster(in_block(BAR_RECV, to));                        // releases this thread's stores
  }
  tmem_free();
  JITTER(7);
  mbar_wait_cluster(BAR_RECV);
  PROBE(7);
  // the sum of the P blocks in block order, four blocks' loads at a time (-0 + v is v, v + -0 is v)
  auto sum = [&](int r4, int out) {
    float4 a = make_float4(-0.f, -0.f, -0.f, -0.f);
#pragma unroll 1
    for (int c0 = 0; c0 < P; c0 += 4) {
      float4 b[4];
#pragma unroll
      for (int c = 0; c < 4; ++c)
        b[c] = c0 + c < P ? *reinterpret_cast<const float4*>(base + slot_of(c0 + c, r4, out)) : make_float4(-0.f, -0.f, -0.f, -0.f);
#pragma unroll
      for (int c = 0; c < 4; ++c) { a.x += b[c].x; a.y += b[c].y; a.z += b[c].z; a.w += b[c].w; }
    }
    return a;
  };
#pragma unroll
  for (int j = 0; j < kItems; ++j) {
    const int i = tid + 128 * j, r4 = i / own, out = i % own, row = tile * 128 + o0 + out;
    if (i >= items || 4 * r4 >= p.R) break;
    if (row >= p.N) continue;                 // past the last tile's outputs; the thread's next item may not be
    const float4 a = sum(r4, out);
    const float ws = wsc[out], v[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
    for (int k = 0; k < 4; ++k)
      if (4 * r4 + k < p.R) store(4 * r4 + k, row, v[k], ws, old[4 * j + k]);
  }
  PROBE(8); PROBE(9);
#undef BAR_FULL
#undef BAR_EMPTY
#undef BAR_ROWS
#undef BAR_DONE
#undef BAR_RECV
}

typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                                  const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                  CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

// boxes of box_rows x box_elems of a matrix of `rows` rows of `elems` elements, `stride` bytes apart; zeros past the last
bool tensor_map(CUtensorMap* m, CUtensorMapDataType dt, const void* p, int elems, int rows, long long stride, int box_elems,
                int box_rows, CUtensorMapSwizzle sw) {
  static EncodeTiledFn fn = [] {
    void* fp = nullptr;
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fp, cudaEnableDefault, &q);
    return reinterpret_cast<EncodeTiledFn>(fp);
  }();
  if (!fn) return false;
  cuuint64_t dims[2] = {(cuuint64_t)elems, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)stride};
  cuuint32_t box[2] = {(cuuint32_t)box_elems, (cuuint32_t)box_rows};
  cuuint32_t es[2] = {1, 1};
  return fn(m, dt, 2, const_cast<void*>(p), dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, sw,
            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

int env_int(const char* name, int def) { const char* v = getenv(name); return v ? atoi(v) : def; }
int* knobs() {
  static int k[6] = {env_int("FRT_HY_UMMA_E4M3_STAGES", 4), env_int("FRT_HY_UMMA_E4M3_PER_SM", 2),
                     env_int("FRT_HY_UMMA_E4M3_SMEM", 100), env_int("FRT_HY_UMMA_E4M3_EARLY", 3),
                     env_int("FRT_HY_UMMA_E4M3_COMMIT", 0), env_int("FRT_HY_UMMA_E4M3_ISSUERS", 0)};
  return k;
}

#ifdef FRT_HY_UMMA_PROBE
unsigned long long* g_probe = nullptr;
long long g_probe_left = 0;
#endif

// a block's shared memory: as many stages in flight as fit `budget` bytes, at most smax, a multiple of the issuers Q;
// 0: none fits
template <int NB>
int layout(int nmax, int P, int Q, bool norm, int smax, int budget, Layout* L) {
  int S = nmax < smax ? nmax : smax;
  if (S < Q) S = Q;
  for (S = S < 6 ? S : 6; S >= 1; --S) {
    if (S % Q) continue;
    L->S = S;
    L->o_sf = S * Slot<NB>::bytes;
    L->o_unit = L->o_sf + S * 512;
    L->o_recv = L->o_unit + 512;
    L->o_stat = L->o_recv + (P > 1 ? P * NB * ((127 + P) / P) * 4 : 0);
    L->o_norm = L->o_stat + 128 * 4;
    L->o_bars = L->o_norm + (norm ? 64 * 4 + nmax * 256 : 0);
    L->o_misc = L->o_bars + 8 * (3 * S + 3);
    L->tmem = 128;                             // 4 NB + 4 + 4 S
    const int bytes = L->o_misc + 16 + 1024;   // + alignment to 1024
    if (bytes <= budget) return bytes;
  }
  return 0;
}

template <int NB, bool NORM>
cudaError_t go(const CUtensorMap& tw, const CUtensorMap& tx, const Params& p, int blocks, int bytes, cudaStream_t s, int pdl) {
  auto kern = rows_umma_cl_e4m3_kernel<NB, NORM>;
  static const bool ok = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemSm) == cudaSuccess;
  if (!ok) return cudaErrorInvalidValue;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(blocks);
  cfg.blockDim = dim3(128 + 32 * kMakers);
  cfg.dynamicSmemBytes = bytes;
  cfg.stream = s;
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  attr[1].id = cudaLaunchAttributeClusterDimension;
  attr[1].val.clusterDim.x = p.C;
  attr[1].val.clusterDim.y = 1;
  attr[1].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = p.C > 1 ? 2 : 1;
  return frt_hybrid::launch_ex(cfg, kern, tw, tx, p);   // (the arguments' padding cleared: launch.cuh)
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

#ifdef FRT_HY_UMMA_PROBE
// the following launches write their blocks' timestamps to buf (words: 16 per block, launch after launch)
extern "C" void frt_hy_umma_cl_e4m3_probe(unsigned long long* buf, long long words) { g_probe = buf; g_probe_left = words; }
#endif

extern "C" int frt_hy_rows_umma_cl_e4m3_knob(int knob, int value) {
  if (knob < 0 || knob > FRT_HY_UMMA_CL_ISSUERS) return -1;
  const int old = knobs()[knob];
  knobs()[knob] = value;
  return old;
}

extern "C" int frt_hy_rows_umma_cl_e4m3(const frt_hy_rows_umma_cl_e4m3_args* a, cudaStream_t s) {
  const int tiles = (a->N + 127) / 128, stages = a->K / 128;
  if (a->R < 1 || a->R > 16 || a->N < 1 || a->K % 128 || stages < 1 || !a->w || !a->x || !a->y) return 1;
  if (((uintptr_t)a->x & 15) || a->ldx % 8 || a->ldx < a->K) return 1;
  if (a->norm_w && (a->R > FRT_HY_UMMA_E4M3_NORM_ROWS || a->K > 5120 || ((uintptr_t)a->norm_w & 15))) return 1;
  if (a->epilogue != FRT_HY_EPI_BF16 && a->epilogue != FRT_HY_EPI_F32 && a->epilogue != FRT_HY_EPI_ADD) return 1;
  const int* k = knobs();
  Params p = {};
  // the blocks of a tile: as many as kBlocks allows that share its stages evenly
  int C = a->ctas ? a->ctas : kBlocks / tiles;
  C = C < 1 ? 1 : C > 8 ? 8 : C;
  if (C > stages) C = stages;
  while (!a->ctas && stages % C) --C;
  p.C = C;
  const int blocks = tiles * C;
  p.Q = k[FRT_HY_UMMA_CL_ISSUERS] ? k[FRT_HY_UMMA_CL_ISSUERS] : blocks < kTwoIssuers ? 2 : 1;
  if (p.Q > 2 || p.Q > stages / C) p.Q = stages / C < 2 ? 1 : 2;
  p.early = k[FRT_HY_UMMA_CL_EARLY]; p.commit = k[FRT_HY_UMMA_CL_COMMIT];
  p.R = a->R; p.N = a->N; p.K = a->K;
  p.stages = stages;
  p.x = static_cast<const __nv_bfloat16*>(a->x); p.ldx = a->ldx;
  p.nw = static_cast<const __nv_bfloat16*>(a->norm_w); p.eps = a->eps; p.offset = a->offset;
  p.y = a->y; p.ldy = a->ldy; p.epilogue = a->epilogue;
  for (int i = 0; i < 4; ++i) { p.seg_end[i] = a->seg_end[i]; p.seg_scale[i] = a->seg_scale[i]; }
  p.row_scale = static_cast<const float*>(a->row_scale);
#ifdef FRT_HY_UMMA_PROBE
  if (g_probe && g_probe_left >= (long long)blocks * 16) {
    p.probe = g_probe; g_probe += (long long)blocks * 16; g_probe_left -= (long long)blocks * 16;
  }
#endif
  const int NB = a->R > 8 ? 16 : 8, nmax = (stages + C - 1) / C;
  const int per_sm = k[FRT_HY_UMMA_CL_PER_SM] < 1 ? 1 : k[FRT_HY_UMMA_CL_PER_SM];
  const int budget = (int)((long long)kSmemSm * k[FRT_HY_UMMA_CL_SMEM] / 100 / per_sm);
  const bool norm = a->norm_w != nullptr;
  const int bytes = NB == 8 ? layout<8>(nmax, C, p.Q, norm, k[FRT_HY_UMMA_CL_STAGES], budget, &p.L)
                            : layout<16>(nmax, C, p.Q, norm, k[FRT_HY_UMMA_CL_STAGES], budget, &p.L);
  if (!bytes) return 1;
  CUtensorMap tw, tx;
  if (!tensor_map(&tw, CU_TENSOR_MAP_DATA_TYPE_UINT8, a->w, a->K, a->N, a->K, 128, 128, CU_TENSOR_MAP_SWIZZLE_128B)) return 4;
  if (!tensor_map(&tx, CU_TENSOR_MAP_DATA_TYPE_UINT16, a->x, a->K, a->R, 2ll * a->ldx, 128, NB, CU_TENSOR_MAP_SWIZZLE_NONE)) return 4;
  if (norm) return rc_of(go<8, true>(tw, tx, p, blocks, bytes, s, a->pdl));
  return rc_of(NB == 8 ? go<8, false>(tw, tx, p, blocks, bytes, s, a->pdl) : go<16, false>(tw, tx, p, blocks, bytes, s, a->pdl));
}
