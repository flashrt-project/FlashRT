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
// the weight stream: TMA brings a stage's BF16 rows, a warp per stage splits them in place (the two halves take the bytes
// the rows did). The operand has buffers of its own, more than the weight has, and so runs ahead of it: the time
// a split takes is paid once a call, not in every weight box's round trip.
#include <cuda.h>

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
// One lane of a warp that walks as a whole. The copies and the MMAs take uniform registers: under `if (lane == 0)` the
// compiler wraps each of them in a loop over the lanes (25 instructions between two MMAs of a stage), behind this it does not.
__device__ __forceinline__ bool elect() {
  uint32_t r;
  asm volatile("{\n .reg .pred p;\n .reg .b32 l;\n elect.sync l|p, 0xffffffff;\n selp.u32 %0, 1, 0, p;\n}\n" : "=r"(r));
  return r != 0;
}
// the first four warps of a block: the others split rows and are gone when these finish
__device__ __forceinline__ void sync_first() { asm volatile("barrier.cta.sync.aligned 1, 128;" ::: "memory"); }

// The buffers of a stage: the weight box, and the operand of NB rows -- the BF16 rows as they arrive, then the codes of
// the MMA's 2 NB rows in the same bytes: eight rows' upper halves, their lower halves, the next eight's. Multiples of
// 1024 (the swizzle follows the address).
constexpr int kWeight = 16384;
template <int NB>
constexpr int kOperand = NB * 256;
constexpr int kMaxOperands = 8;
constexpr int kKnobOperands = 6;       // the knob after FRT_HY_UMMA_CL_ISSUERS: operands in flight at most
__device__ __forceinline__ constexpr int upper_of(int r) { return r + (r & ~7); }   // the MMA's row with row r's upper half; + 8: the lower

// shared memory of a block (bytes from its 1024-aligned base) and its TMEM columns: the same in every block of a call
struct Layout {
  int S, X;                     // weight boxes and operands in flight, S <= X
  int o_op;                     // the operands
  int o_sf;                     // the halves' scales, 512 B an operand: 32 rows of 16 B
  int o_unit;                   // the weight's unit scales
  int o_recv;                   // the cluster's accumulators of this block's outputs [P][NB / 4][own][4 rows]
  int o_stat;                   // scales of this block's outputs [128]
  int o_norm;                   // the norm's warp sums [4][8], the rows' factors [4], its weight's columns of this block
  int o_bars;                   // barriers full[S] (the weight), empty[S], rows[X], ready[X] (the halves), done[2], received
  int o_misc;                   // TMEM base
  int tmem;                     // accumulators of the two issuers (2 NB columns each), unit scales (4), 4 per operand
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
// the clocks a warp spends in `what`, added up over the stages: words 11 (issuer 0: for the halves), 12 (for the weight),
// 13 (the first splitting warp: for the rows), 14 (its work), 15 (the fence in it)
#define WAITED(what) { const long long c_ = clock64(); what; waited += clock64() - c_; }
#define WAITED_2(what) { const long long c_ = clock64(); what; waited2 += clock64() - c_; }
#define STORE_WAITED(i, v) if (lane == 0 && p.probe) p.probe[(size_t)blockIdx.x * 16 + (i)] = (unsigned long long)(v)
#else
#define PROBE(i)
#define WAITED(what) what
#define WAITED_2(what) what
#define STORE_WAITED(i, v)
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

// max(|a|, |b|) of each half, NaN if one is
__device__ __forceinline__ uint32_t bf16x2_max_abs(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("max.NaN.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a & 0x7fff7fffu), "r"(b & 0x7fff7fffu));
  return r;
}
__device__ __forceinline__ uint32_t bf16x2_sub(uint32_t a, uint32_t b) {
  const __nv_bfloat162 r = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&a), *reinterpret_cast<const __nv_bfloat162*>(&b));
  return *reinterpret_cast<const uint32_t*>(&r);
}
// E4M3 values times 2^-120 as BF16 (then a code's seven bits are bits 4 .. 10, subnormal values included), two a word ->
// four codes
__device__ __forceinline__ uint32_t codes_of(uint32_t a, uint32_t b) {
  constexpr uint32_t C = 0x7f007f00u;      // the code over its sign, in the upper byte of each half
  return prmt(((a << 4) & C) | (a & ~C), ((b << 4) & C) | (b & ~C), 0x7531u);
}

// 32 BF16 values (w: two a word) = hi * 2^(sh - 127) + lo * 2^(sl - 127): four codes a word, returns sh | sl << 8.
// u = x scaled to |x| < 2^8, times 2^-120: where E4M3 has three bits behind the first (its subnormals too), a BF16 has
// seven. The upper half is u without its last four bits, the rest has four bits again and is an E4M3 value 2^4 further
// down. Exact but for the scaling of an x below 2^-13 of the largest, which rounds it to the last bit of a BF16: half of
// the lower half's.
__device__ __forceinline__ uint32_t split32(const uint32_t* w, uint32_t* hi, uint32_t* lo) {
  uint32_t m = w[0];
#pragma unroll
  for (int i = 1; i < 16; ++i) m = bf16x2_max_abs(m, w[i]);
  m = bf16x2_max_abs(m, m >> 16);
  const int e = (int)((m >> 7) & 0xff), be = max(e, 11);               // (11: the lower scale's byte is not negative)
  // 2^(7 - E) 2^-120 in two factors that a BF16 holds for every E
  const float f1 = __uint_as_float((uint32_t)(260 - be) << 23);
  const uint32_t by = pack_bf16x2(f1, f1), down = pack_bf16x2(0x1p-119f, 0x1p-119f), up4 = pack_bf16x2(16.f, 16.f);
  const uint32_t bad = e == 255 ? 0x7f7f7f7fu : 0u;   // an Inf or a NaN in the block: NaN codes (a NaN scale does not give NaN)
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    uint32_t h[2], l[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const uint32_t u = bf16x2_mul(bf16x2_mul(w[2 * i + j], by), down);
      h[j] = u & 0xfff0fff0u;
      l[j] = bf16x2_mul(bf16x2_sub(u, h[j]), up4);
    }
    hi[i] = codes_of(h[0], h[1]) | bad;
    lo[i] = codes_of(l[0], l[1]);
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
  // E4M3 x E4M3 with UE8M0 scales; K-major operands, FP32 sums, N = 2 NB, M = 128
  constexpr uint32_t kIdesc = (1u << 23) | ((uint32_t)(2 * NB / 8) << 17) | (8u << 24);
  constexpr int kUnits = NB / 8;                       // eights of rows
  extern __shared__ uint8_t raw[];
  uint8_t* base = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(raw) + 1023) & ~uintptr_t(1023));
  const int S = p.L.S, X = p.L.X, P = p.C, Q = p.Q;
  const uint32_t sbase = smem_u32(base), bars = sbase + p.L.o_bars;
#define BAR_FULL(i) (bars + 8 * (i))
#define BAR_EMPTY(i) (bars + 8 * (S + (i)))
#define BAR_ROWS(i) (bars + 8 * (2 * S + (i)))
#define BAR_READY(i) (bars + 8 * (2 * S + X + (i)))
#define BAR_DONE(q) (bars + 8 * (2 * S + 2 * X + (q)))
#define BAR_RECV (bars + 8 * (2 * S + 2 * X + 2))
  uint32_t* tptr = reinterpret_cast<uint32_t*>(base + p.L.o_misc);
  float* wsc = reinterpret_cast<float*>(base + p.L.o_stat);
  float* red = reinterpret_cast<float*>(base + p.L.o_norm);          // [4][8], factors [4]
  const __nv_bfloat16* nws = reinterpret_cast<const __nv_bfloat16*>(red + 64);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
#ifdef FRT_HY_UMMA_PROBE
  long long waited = 0, waited2 = 0;
#endif
  // the cluster's tile, this block's stages of it, the outputs it owns
  const int rank = blockIdx.x % P, tile = blockIdx.x / P;
  const int s0 = rank * p.stages / P, n = (rank + 1) * p.stages / P - s0;
  const int o0 = own_first(rank, P), own = own_first(rank + 1, P) - o0;
  PROBE(0); PROBE(1);

  if (tid == 0) {
#pragma unroll 1
    for (int i = 0; i < 2 * S + 2 * X + 2; ++i) mbar_init(bars + 8 * i, 1);
    mbar_init(BAR_RECV, P * own);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  JITTER(1);
  if (P > 1) asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");   // this block's barriers are ready
  // stage `it` of this block into its buffers: the weight, which can start before the wait, and the BF16 rows. The buffer
  // of a stage is it % S or it % X; every loop below counts it along (a division by S costs as much as an MMA).
  auto weight = [&](int it, int slot) {
    mbar_expect_tx(BAR_FULL(slot), kWeight);
    tma_2d(sbase + slot * kWeight, &tmW, (s0 + it) * 128, tile * 128, BAR_FULL(slot));
  };
  auto rows = [&](int it, int slot) {
    mbar_expect_tx(BAR_ROWS(slot), kOperand<NB>);
    tma_2d(sbase + p.L.o_op + slot * kOperand<NB>, &tmX, (s0 + it) * 128, 0, BAR_ROWS(slot));
  };
  if ((p.early & 1) && warp == 0) {   // (the barriers are this warp's lane 0's: behind them for every lane)
    __syncwarp();
    if (elect())
      for (int it = 0; it < min(n, S); ++it) weight(it, it);
  }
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
  if (warp == 0 && elect()) {
    if (!(p.early & 1))
      for (int it = 0; it < min(n, S); ++it) weight(it, it);
    for (int it = 0; it < min(n, X); ++it) rows(it, it);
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
    // ---------------------------------------------------------------- the two halves of the rows, a stage a warp
    // A buffer belongs to the same warp every time (a wait for a barrier's phase says nothing to a thread that did not
    // wait for the phase before): X is a multiple of kMakers, or holds every stage (layout()). A lane has one block of 32
    // columns of row j, and of row 8 + j.
    const int j = lane >> 2, b = lane & 3;
#ifdef FRT_HY_UMMA_PROBE
    const long long begun = clock64();
#endif
    for (int it = warp - 4, slot = it, phase = 0; it < n; it += kMakers) {
      JITTER(8);
      WAITED(mbar_wait(BAR_ROWS(slot), phase));
      uint8_t* op = base + p.L.o_op + slot * kOperand<NB>;
      uint32_t w[kUnits][16], hi[kUnits][8], lo[kUnits][8], sc[kUnits];
#pragma unroll
      for (int h = 0; h < kUnits; ++h)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const uint4 v = reinterpret_cast<const uint4*>(op + (8 * h + j) * 256 + b * 64)[i];
          w[h][4 * i] = v.x; w[h][4 * i + 1] = v.y; w[h][4 * i + 2] = v.z; w[h][4 * i + 3] = v.w;
        }
      if constexpr (NORM) {                            // (at most four rows: NB is 8)
        if (j < p.R) {
          const uint4* nsrc = reinterpret_cast<const uint4*>(nws + it * 128 + b * 32);
          const uint4 nv[4] = {nsrc[0], nsrc[1], nsrc[2], nsrc[3]};
          const uint32_t* nw = reinterpret_cast<const uint32_t*>(nv);
          const float f = red[32 + j];
#pragma unroll
          for (int i = 0; i < 16; ++i)
            w[0][i] = pack_bf16x2(bf16lo(w[0][i]) * f * (p.offset + bf16lo(nw[i])), bf16hi(w[0][i]) * f * (p.offset + bf16hi(nw[i])));
        }
      }
#pragma unroll
      for (int h = 0; h < kUnits; ++h) sc[h] = split32(w[h], hi[h], lo[h]);
      __syncwarp();                                    // every lane has read its piece of the stage's rows: the codes go there
      uint8_t* sf = base + p.L.o_sf + slot * 512;      // byte b: the block of 32 columns the MMA b of the stage takes
#pragma unroll
      for (int h = 0; h < kUnits; ++h) {
        const int up = upper_of(8 * h + j);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int at = ((2 * b + i) ^ j) << 4;       // (rows up and up + 8 have j as their last three bits)
          *reinterpret_cast<uint4*>(op + up * 128 + at) = make_uint4(hi[h][4 * i], hi[h][4 * i + 1], hi[h][4 * i + 2], hi[h][4 * i + 3]);
          *reinterpret_cast<uint4*>(op + (up + 8) * 128 + at) = make_uint4(lo[h][4 * i], lo[h][4 * i + 1], lo[h][4 * i + 2], lo[h][4 * i + 3]);
        }
        sf[16 * up + b] = (uint8_t)sc[h];
        sf[16 * (up + 8) + b] = (uint8_t)(sc[h] >> 8);
      }
      WAITED_2(stores_for_tcgen05());
      JITTER(9);
      __syncwarp();                                    // the warp's stores (made of what it read), then its arrival
      if (lane == 0) mbar_arrive(BAR_READY(slot));
      if ((slot += kMakers) >= X) { slot -= X; phase ^= 1; }
    }
#ifdef FRT_HY_UMMA_PROBE
    if (warp == 4) { STORE_WAITED(13, waited); STORE_WAITED(14, clock64() - begun - waited); STORE_WAITED(15, waited2); }
#endif
    if (P > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }
  const uint32_t t0 = *tptr;

  // ------------------------------------------------------------------ the weight stream and the MMAs
  if (warp == 0) {                                       // producer: a stage that is done leaves its two buffers to the
    for (int it = 0, slot = 0, phase = 0, xs = 0; it + S < n; ++it) {   // stages S and X further on
      mbar_wait(BAR_EMPTY(slot), phase);
      JITTER(3);
      if (elect()) {
        weight(it + S, slot);
        if (it + X < n) rows(it + X, xs);
      }
      if (++slot == S) { slot = 0; phase ^= 1; }
      if (++xs == X) xs = 0;
    }
  } else if (warp <= Q) {
    // Issuer q: the stages q, q + Q, ... into its own accumulators. S and X are multiples of Q: a buffer is one issuer's.
    const int q = warp - 1;
    const uint32_t tD = t0 + 2 * NB * q, tUnit = t0 + 4 * NB;
    if (elect()) sf_to_tmem(tUnit, sbase + p.L.o_unit);  // (two issuers: the same bytes twice)
    for (int it = q, slot = q, phase = 0, xs = q, xphase = 0; it < n; it += Q) {
      const uint32_t st = sbase + slot * kWeight, op = sbase + p.L.o_op + xs * kOperand<NB>, tSF = tUnit + 4 + 4 * xs;
      JITTER(4);
      WAITED(mbar_wait(BAR_READY(xs), xphase));
      WAITED_2(mbar_wait(BAR_FULL(slot), phase));
      if (elect()) {
        sf_to_tmem(tSF, sbase + p.L.o_sf + xs * 512);
#pragma unroll
        for (int b = 0; b < 4; ++b) {                    // 32 columns each; byte b of a scale word (the scale factor id)
          const uint64_t da = desc_sw128(st + 32 * b), db = desc_sw128(op + 32 * b);
          const uint32_t acc = it == q && b == 0 ? 0u : 1u;   // the first MMA starts the accumulators
          asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %4, 0;\n"
                       " tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%5], [%6], p;\n}\n"
                       ::"r"(tD), "l"(da), "l"(db), "r"(kIdesc | ((uint32_t)b << 4)), "r"(acc), "r"(tUnit), "r"(tSF));
        }
        if (p.commit == 0 || it + S < n)
          asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(BAR_EMPTY(slot)) : "memory");
      }
      if ((slot += Q) >= S) { slot -= S; phase ^= 1; }
      if ((xs += Q) >= X) { xs -= X; xphase ^= 1; }
    }
    if (elect())
      asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(BAR_DONE(q)) : "memory");
#ifdef FRT_HY_UMMA_PROBE
    if (q == 0) { STORE_WAITED(11, waited); STORE_WAITED(12, waited2); }
#endif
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
      const int up = upper_of(r);
      acc[r] = __uint_as_float(d[0][up]) + __uint_as_float(d[0][up + 8]);
      if (Q == 2) acc[r] += __uint_as_float(d[1][up]) + __uint_as_float(d[1][up + 8]);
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
#undef BAR_READY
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
  static int k[7] = {env_int("FRT_HY_UMMA_E4M3_STAGES", 4), env_int("FRT_HY_UMMA_E4M3_PER_SM", 2),
                     env_int("FRT_HY_UMMA_E4M3_SMEM", 100), env_int("FRT_HY_UMMA_E4M3_EARLY", 3),
                     env_int("FRT_HY_UMMA_E4M3_COMMIT", 0), env_int("FRT_HY_UMMA_E4M3_ISSUERS", 0),
                     env_int("FRT_HY_UMMA_E4M3_OPERANDS", kMaxOperands)};
  return k;
}

#ifdef FRT_HY_UMMA_PROBE
unsigned long long* g_probe = nullptr;
long long g_probe_left = 0;
#endif

// a block's shared memory: as many weight boxes in flight as fit `budget` bytes, at most smax, then as many operands;
// multiples of the issuers Q; X is a multiple of the splitting warps or takes every stage. 0: none fits
template <int NB>
int layout(int nmax, int P, int Q, bool norm, int smax, int budget, Layout* L) {
  const int all = (nmax + Q - 1) / Q * Q;
  const int xmax = min(all, max(min(knobs()[kKnobOperands], kMaxOperands), 1));
  int S = smax < 1 ? 1 : smax > 6 ? 6 : smax;
  for (S = S < Q ? Q : S < all ? S : all; S >= 1; --S) {
    if (S % Q) continue;
    for (int X = min(all, max(max(xmax, S), kMakers)); X >= S; --X) {
      if (X % Q || (X < all && X % kMakers)) continue;
      L->S = S; L->X = X;
      L->o_op = S * kWeight;
      L->o_sf = L->o_op + X * kOperand<NB>;
      L->o_unit = L->o_sf + X * 512;
      L->o_recv = L->o_unit + 512;
      L->o_stat = L->o_recv + (P > 1 ? P * NB * ((127 + P) / P) * 4 : 0);
      L->o_norm = L->o_stat + 128 * 4;
      L->o_bars = L->o_norm + (norm ? 64 * 4 + nmax * 256 : 0);
      L->o_misc = L->o_bars + 8 * (2 * S + 2 * X + 3);
      L->tmem = 128;                             // 4 NB + 4 + 4 X
      const int bytes = L->o_misc + 16 + 1024;   // + alignment to 1024
      if (bytes <= budget) return bytes;
    }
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
  if (knob < 0 || knob > kKnobOperands) return -1;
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
