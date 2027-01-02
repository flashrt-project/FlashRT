// SPDX-License-Identifier: Apache-2.0
//
// The rows GEMM of rows_umma.cu (y[R, N] = act[R, K] . W[N, K]^T, R <= 16, tcgen05, weights as stored, operand given)
// with one CTA cluster per 128-row tile of W. rows_umma.cu cuts all (tile, stage) pairs into equal runs, so a tile's
// sum is put together from several blocks through a global workspace, a counter per tile and the block that arrives
// last; here a tile's blocks are one cluster, split its K evenly and hand their accumulators to each other through
// distributed shared memory: no workspace, no atomics, nothing global but the operands and the result.
//
// The epilogue is split over the cluster as well: block j owns the outputs [128 j / P, 128 (j + 1) / P) of the tile, for
// every row, and each block stores the owner's part of its accumulators into the owner's shared memory and arrives on
// the owner's barrier. The owner adds the parts in block order (deterministic, whatever the order of arrival).
//
// FRT_HY_UMMA_CL_SWIGLU_FP4 pairs the tiles t of gate and of up in one cluster: an owner then has gate and up of the same
// columns and writes the next product's NVFP4 operand (frt_hy_silu_quant_rows_fp4_static's values);
// FRT_HY_UMMA_CL_SWIGLU_BF16 its BF16 rows (frt_hy_silu_mul's, or with pqs frt_hy_silu_mul_scaled's).
//
// BF16 weights take the BF16 rows as they are (kind::f16, no scale factors: 64 elements of K per stage).
#include <cuda.h>

#include <cstdlib>

#include "hybrid_sm100/rows_umma.h"
#include "hybrid_sm100/rows_umma_cl.h"
#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/hybrid_sm120.h"
#include "hybrid_sm120/launch.cuh"

namespace frt_hybrid {
namespace {

constexpr int kSmemSm = 232448;   // shared memory of an SM
// Copies that take an NVFP4 activation's scales of a stage into TMEM: an MMA's scale address may be any even column, so
// a copy (4 columns) serves two MMAs. 4: a copy per MMA, addresses 4 columns apart.
#ifndef FRT_HY_UMMA_CL_SF_COPIES
#define FRT_HY_UMMA_CL_SF_COPIES 2
#endif
constexpr int kSfCopies = FRT_HY_UMMA_CL_SF_COPIES;
// The blocks a product is cut into at most. Measured on a B200 (148 SMs), calls back to back: about 192 blocks of two
// issuing threads each are faster than 256 or 384 of one or two (the SMs with one block take a block of the next kernel
// while it still waits). A constant, so that the split of K, and with it a row's bits, is the shape's alone.
constexpr int kBlocks = 200;
constexpr int kTwoIssuers = 222;  // ... and with fewer blocks than this a block has two issuing threads

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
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
// K-major operand, rows of 128 B in the 128-byte swizzle (a TMA box with SWIZZLE_128B)
__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {
  return (uint64_t)((addr >> 4) & 0x3fff) | (1ull << 16) | (64ull << 32) | (1ull << 46) | (2ull << 61);
}
// 32 rows of 16 B, no swizzle (the source of tcgen05.cp 32x128b)
__device__ __forceinline__ uint64_t desc_rows16(uint32_t addr) {
  return (uint64_t)((addr >> 4) & 0x3fff) | (8ull << 32) | (1ull << 46);
}
__device__ __forceinline__ void sf_to_tmem(uint32_t tmem, uint32_t smem) {
  asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(tmem), "l"(desc_rows16(smem)));
}

// How a block's copies, MMAs and commits are issued. By one lane (the default): they take uniform registers, and the
// compiler wraps each of them in a loop over the lanes. FRT_HY_UMMA_CL_ELECT (rows_umma_cl_elect.cu, the same kernels under
// other names): the issuing warp walks the code as a whole and elects a lane around them, which needs no such loop. The
// instructions and their order, and so the values, are the same.
#ifdef FRT_HY_UMMA_CL_ELECT
__device__ __forceinline__ bool elect() {
  uint32_t r;
  asm volatile("{\n .reg .pred p;\n .reg .b32 l;\n elect.sync l|p, 0xffffffff;\n selp.u32 %0, 1, 0, p;\n}\n" : "=r"(r));
  return r != 0;
}
#define ISSUING_LANE(w) (warp == (w))     // the lanes that walk: the warp's
#define ISSUERS_LANE true
#define ONE_LANE if (elect())
#define DIV_S(it) (((it) * by_s) >> 16)   // the stage's round of the S buffers and its buffer, without a division (some 300
#define MOD_S(it) ((it) - DIV_S(it) * S)  // clocks of an issuing warp a stage): exact for it * S < 65536
#else
#define ISSUING_LANE(w) (tid == 32 * (w))
#define ISSUERS_LANE lane == 0
#define ONE_LANE
#define DIV_S(it) ((it) / S)
#define MOD_S(it) ((it) % S)
#endif

// shared memory of a block (bytes from its 1024-aligned base) and its TMEM columns: the same in every block of a call
struct Layout {
  int S;                        // stages in flight: a weight box (with an NVFP4 weight's scales) and the activation's codes
  int o_sfb;                    // activation scales (+ 256: a copy takes 512 B)
  int o_unit;                   // FP8: the weight's unit scales
  int o_recv;                   // the cluster's accumulators of this block's outputs [P][NB / 4][own][4 rows]
  int o_stat;                   // scales of this block's outputs [2][128], the rows' globals [16], pqs of its columns [128]
  int o_bars;                   // barriers full[S], empty[S], done[2], received
  int o_misc;                   // TMEM base
  int tmem;                     // accumulators of the two issuers [0, 16) [16, 32), unit scales [32, 36), kSfCols per stage
};

struct Params {
  const uint8_t* xsf;           // NVFP4 linear [R][K/16]; MXFP8 128 x 4 tiled (512 B per 128 elements)
  const float* xgs;             // NVFP4: [R]
  int R, N, K;
  int stages;                   // stages of a tile (K / 256 NVFP4, K / 128 FP8)
  int C;                        // blocks per tile
  int P;                        // blocks per cluster: C, or 2 C with a gate and an up tile
  int half;                     // tiles from a gate tile to its up tile
  int Q;                        // issuing threads per block
  int early, commit;            // FRT_HY_UMMA_CL_EARLY, _COMMIT
  Layout L;
  void* y;
  int ldy, epilogue;
  int seg_end[4];
  float seg_scale[4];
  const float* row_scale;
  const __nv_bfloat16* pqs;     // the SwiGLU operand (FRT_HY_UMMA_CL_SWIGLU_FP4)
  const float* gs;
  uint8_t* oq;                  // ([R][ldo] BF16 with FRT_HY_UMMA_CL_SWIGLU_BF16)
  int ldo;
  uint8_t* osf;
  float* ogs;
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

// 16 BF16-valued floats -> one NVFP4 block on the static global gs: quant_rows_fp4_static's arithmetic
__device__ __forceinline__ uint8_t quant_fp4(float* v, float gs, uint2* codes) {
  float bm = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) bm = fmaxf(bm, fmaxf(fabsf(v[2 * k]), fabsf(v[2 * k + 1])));
  const uint8_t sq = cvt_e4m3(bm / 6.f / gs);
  const float sd = e4m3_to_f32(sq) * gs;
  const float inv = sd > 0.f ? 1.f / sd : 0.f;
#pragma unroll
  for (int k = 0; k < 16; ++k) v[k] *= inv;
  *codes = make_uint2(cvt_e2m1x8(v), cvt_e2m1x8(v + 8));
  return sq;
}

// FMT: FRT_HY_NVFP4 / FRT_HY_FP8 / FRT_HY_BF16; NB: activation rows of the MMA (8 or 16)
constexpr int kSfCols = 16 + 4 * kSfCopies;   // the weight's (16), the activation's
template <int FMT, int NB>
struct Shape {
  static constexpr bool fp4 = FMT == FRT_HY_NVFP4, fp8 = FMT == FRT_HY_FP8;   // else BF16 on both sides, no scales
  static constexpr int weight = fp4 ? 16384 + 2048 : 16384;  // a weight box (and an NVFP4 weight's scale factors)
  static constexpr int act = NB * 128;                        // the activation's codes of a stage
  static constexpr int stage = weight + act;
  static constexpr int sfb_stage = fp4 ? kSfCopies * 256 : fp8 ? 256 : 0;   // the activation's scale factors of a stage
  static constexpr int sf_cols = fp4 || fp8 ? kSfCols : 0;                   // TMEM columns of a stage's scale factors
};

// block `rank` of P owns the outputs [own_first(rank), own_first(rank + 1)) of a tile
__device__ __forceinline__ int own_first(int rank, int P) { return 128 * rank / P; }
__device__ __forceinline__ int owner_of(int out, int P) { return ((out + 1) * P - 1) / 128; }

// SWIGLU: the epilogue is the next product's operand (else p.epilogue)
template <int FMT, int NB, bool SWIGLU>
__global__ void __launch_bounds__(128, 1) rows_umma_cl_kernel(const __grid_constant__ CUtensorMap tmW,
                                                              const __grid_constant__ CUtensorMap tmSW,
                                                              const __grid_constant__ CUtensorMap tmX, Params p) {
  using Sh = Shape<FMT, NB>;
  // E2M1 x E2M1 with UE4M3 scales, E4M3 x E4M3 with UE8M0 scales, or BF16 x BF16; K-major operands, FP32 sums, N = NB,
  // M = 128
  constexpr uint32_t kIdesc = (Sh::fp4 ? (1u << 7) | (1u << 10) : Sh::fp8 ? (1u << 23) : (1u << 4) | (1u << 7) | (1u << 10)) | ((uint32_t)(NB / 8) << 17) | (8u << 24);
  extern __shared__ uint8_t raw[];
  uint8_t* base = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(raw) + 1023) & ~uintptr_t(1023));
  const int S = p.L.S, P = p.P, C = p.C, Q = p.Q;
  uint8_t* sfb_p = base + p.L.o_sfb;
  const uint32_t sbase = smem_u32(base), sSFB = sbase + p.L.o_sfb, sUnit = sbase + p.L.o_unit;
  const uint32_t bars = sbase + p.L.o_bars;
#define BAR_FULL(i) (bars + 8 * (i))
#define BAR_EMPTY(i) (bars + 8 * (S + (i)))
#define BAR_DONE(q) (bars + 8 * (2 * S + (q)))
#define BAR_RECV (bars + 8 * (2 * S + 2))
  uint32_t* tptr = reinterpret_cast<uint32_t*>(base + p.L.o_misc);
  float* wsc = reinterpret_cast<float*>(base + p.L.o_stat);          // [2][128]
  float* xgs = wsc + 256;                                            // [16]
  float* pqs = xgs + 16;                                             // [128]
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  // the cluster's tile (gate's, with SWIGLU), this block's tile and its stages of it, the outputs it owns
  const int rank = blockIdx.x % P, tile0 = blockIdx.x / P;
  const int tile = tile0 + (rank / C) * p.half, part = rank % C;
  const int s0 = part * p.stages / C, n = (part + 1) * p.stages / C - s0;
  const int o0 = own_first(rank, P), own = own_first(rank + 1, P) - o0;
  PROBE(0); PROBE(1);

  if (tid == 0) {
#pragma unroll 1
    for (int i = 0; i < 2 * S + 2; ++i) mbar_init(bars + 8 * i, 1);
    mbar_init(BAR_RECV, P * own);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  JITTER(1);
  if (P > 1) asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");   // this block's barriers are ready
#ifdef FRT_HY_UMMA_CL_ELECT
  const int by_s = 65536 / S + 1;
#endif
  // stage `it` of this block into its buffer: the weight, which can start before the wait, and the activation's codes
  auto weight = [&](int it) {
    const int slot = MOD_S(it);
    const uint32_t st = sbase + slot * Sh::stage;
    mbar_expect_tx(BAR_FULL(slot), Sh::stage);
    tma_2d(st, &tmW, (s0 + it) * 128, tile * 128, BAR_FULL(slot));
    if constexpr (Sh::fp4) tma_2d(st + 16384, &tmSW, (s0 + it) * 256, tile, BAR_FULL(slot));
  };
  auto codes = [&](int it) {
    const int slot = MOD_S(it);
    tma_2d(sbase + slot * Sh::stage + Sh::weight, &tmX, (s0 + it) * 128, 0, BAR_FULL(slot));
  };
#ifdef FRT_HY_UMMA_CL_ELECT
  if (warp == 0) __syncwarp();     // the barriers are lane 0's: behind them for every lane
#endif
  if ((p.early & 1) && ISSUING_LANE(0)) ONE_LANE
    for (int it = 0; it < min(n, S); ++it) weight(it);
  auto tmem_alloc = [&] {
    if (warp == 0) {
      asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(smem_u32(tptr)), "r"(p.L.tmem));
      asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::);
    }
  };
  if (p.early & 2) tmem_alloc();
  // static data: the scales of the outputs this block owns, pqs of its columns, the weight's unit scales
  if (P == 1) {
    wsc[tid] = wscale(p, tile * 128 + tid);
  } else {
    if (tid < own) wsc[tid] = wscale(p, tile0 * 128 + o0 + tid);
    if (SWIGLU) {
      if (tid < own) {
        wsc[128 + tid] = wscale(p, (tile0 + p.half) * 128 + o0 + tid);
        pqs[tid] = p.pqs ? bf2f(p.pqs[tile0 * 128 + o0 + tid]) : 1.f;
      }
    }
  }
  if constexpr (Sh::fp8) {
    if (tid < 32)    // UE8M0 127 = 2^0
      *reinterpret_cast<uint4*>(base + p.L.o_unit + tid * 16) = make_uint4(0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu);
  }
  const float gs = SWIGLU && p.gs ? *p.gs : 1.f;
  PROBE(2);
  pdl_wait();   // the activation is the previous kernel's
  PROBE(3); PROBE(10);
  if (!(p.early & 2)) tmem_alloc();

  // ------------------------------------------------------------------ the activation operand of this block's stages
  JITTER(2);
  if (ISSUING_LANE(0)) ONE_LANE {
    if (!(p.early & 1))
      for (int it = 0; it < min(n, S); ++it) weight(it);
    for (int it = 0; it < min(n, S); ++it) codes(it);
  }
  // Every global load below is issued before the first one is waited for: the wait for the previous kernel is followed
  // by one round trip, not by one per kind of data.
  // The rows a residual epilogue adds to are read here (nothing writes them any more) and used at the end; an item of
  // this block's epilogue is four rows of one output, a block alone on its tile has all rows of an output per thread.
  constexpr int kItems = 2;                       // items of a thread at most: 64 outputs x 4 / 128
  constexpr bool plain = !SWIGLU;
  const int items = own * (NB / 4);
  __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(p.y);
  __nv_bfloat16 old[NB];
  if (plain && p.epilogue == FRT_HY_EPI_ADD) {
    if (P == 1) {
      const int row = tile * 128 + tid;
#pragma unroll
      for (int r = 0; r < NB; ++r)
        if (r < p.R && row < p.N) old[r] = yb[(size_t)r * p.ldy + row];
    } else {
#pragma unroll
      for (int j = 0; j < kItems; ++j) {
        const int i = tid + 128 * j, row = tile0 * 128 + o0 + i % own;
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
  const float xg = tid < p.R && p.xgs ? p.xgs[tid] : 1.f;
  // Scale factors in the layout tcgen05.cp reads: 32 rows of 16 B, row r's four bytes at 16 r (a copy takes 512 B: its
  // rows past 16 are the next block's and are not used). A stage's scales of a row are 16 bytes side by side in either
  // source layout: one load each, four at a time together.
  constexpr int kLoads = 4;
#pragma unroll 1
  for (int i0 = tid; Sh::sfb_stage > 0 && i0 < n * NB; i0 += 128 * kLoads) {
    uint4 sw[kLoads];
#pragma unroll
    for (int j = 0; j < kLoads; ++j) {
      const int i = i0 + 128 * j, it = i / NB, r = i % NB;
      sw[j] = make_uint4(0, 0, 0, 0);
      if (i < n * NB && r < p.R)
        sw[j] = *reinterpret_cast<const uint4*>(Sh::fp4 ? p.xsf + (size_t)r * (p.K / 16) + 16 * (s0 + it)      // [R][K/16]
                                                        : p.xsf + (size_t)(s0 + it) * 512 + r * 16);           // tiled
    }
#pragma unroll
    for (int j = 0; j < kLoads; ++j) {
      const int i = i0 + 128 * j, it = i / NB, r = i % NB;
      if (i >= n * NB) break;
      uint8_t* o = sfb_p + it * Sh::sfb_stage + r * 16;
      if constexpr (Sh::fp4 && kSfCopies == 2) {   // an MMA's word (a block of 64 elements) at column 0 or 2 of its copy
        *reinterpret_cast<uint4*>(o) = make_uint4(sw[j].x, 0, sw[j].y, 0);
        *reinterpret_cast<uint4*>(o + 256) = make_uint4(sw[j].z, 0, sw[j].w, 0);
      } else if constexpr (Sh::fp4) {
        *reinterpret_cast<uint32_t*>(o) = sw[j].x;
        *reinterpret_cast<uint32_t*>(o + 256) = sw[j].y;
        *reinterpret_cast<uint32_t*>(o + 512) = sw[j].z;
        *reinterpret_cast<uint32_t*>(o + 768) = sw[j].w;
      } else {
        *reinterpret_cast<uint4*>(o) = sw[j];
      }
    }
  }
  if (tid < 16) xgs[tid] = xg;
  // this thread's plain stores to shared memory so far (the scale factors, the unit scales) are read by tcgen05.cp,
  // which does not see them in the order of the thread's own accesses without this
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  PROBE(4);
  const uint32_t t0 = *tptr;

  // ------------------------------------------------------------------ the weight stream and the MMAs
  if (ISSUING_LANE(0)) {                                 // producer: the weight stages past the first S
    for (int it = S; it < n; ++it) {
      mbar_wait(BAR_EMPTY(MOD_S(it)), (DIV_S(it) - 1) & 1);
      JITTER(3);
      ONE_LANE {
        weight(it);
        codes(it);
      }
    }
  } else if (ISSUERS_LANE && warp <= Q) {
    // Issuer q: the stages q, q + Q, ... into its own accumulator. S is a multiple of Q, so a buffer is one issuer's: a
    // wait for a barrier's phase says nothing to a thread that did not wait for the phase before (the parity it waits
    // for is also that of the phase two back).
    const int q = warp - 1;
    const uint32_t tD = t0 + 16 * q;
    const uint32_t tUnit = t0 + 32;
    if constexpr (Sh::fp8) { ONE_LANE sf_to_tmem(tUnit, sUnit); }   // (two issuers: the same bytes twice)
    for (int it = q; it < n; it += Q) {
      const int slot = MOD_S(it);
      const uint32_t st = sbase + slot * Sh::stage;
      JITTER(4);
      mbar_wait(BAR_FULL(slot), DIV_S(it) & 1);
      const uint32_t tSFA = t0 + 36 + Sh::sf_cols * slot, tSFB = tSFA + 16;
      ONE_LANE {
      if constexpr (Sh::fp4) {
#pragma unroll
        for (int b = 0; b < 4; ++b) sf_to_tmem(tSFA + 4 * b, st + 16384 + 512 * b);
#pragma unroll
        for (int b = 0; b < kSfCopies; ++b) sf_to_tmem(tSFB + 4 * b, sSFB + it * Sh::sfb_stage + 256 * b);
      } else if constexpr (Sh::fp8) {
        sf_to_tmem(tSFB, sSFB + it * 256);
      }
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const uint64_t da = desc_sw128(st + 32 * b), db = desc_sw128(st + Sh::weight + 32 * b);
        const uint32_t acc = it == q && b == 0 ? 0u : 1u;   // the first MMA starts the accumulator
        if constexpr (Sh::fp4) {
          asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %4, 0;\n"
                       " tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], %1, %2, %3, [%5], [%6], p;\n}\n"
                       ::"r"(tD), "l"(da), "l"(db), "r"(kIdesc), "r"(acc), "r"(tSFA + 4 * b), "r"(tSFB + kSfCopies * b));
        } else if constexpr (!Sh::fp8) {
          asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %4, 0;\n"
                       " tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n}\n"
                       ::"r"(tD), "l"(da), "l"(db), "r"(kIdesc), "r"(acc));
        } else {   // one scale per 32 elements: byte b of the stage's word (the activation's scale factor id)
          asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %4, 0;\n"
                       " tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%5], [%6], p;\n}\n"
                       ::"r"(tD), "l"(da), "l"(db), "r"(kIdesc | ((uint32_t)b << 4)), "r"(acc), "r"(tUnit), "r"(tSFB));
        }
      }
      if (p.commit == 0 || it + S < n)
        asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(BAR_EMPTY(slot)) : "memory");
      }
    }
    ONE_LANE asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(BAR_DONE(q)) : "memory");
  }
  PROBE(5);
  mbar_wait(BAR_DONE(0), 0);    // every MMA of this block is done
  if (Q == 2) mbar_wait(BAR_DONE(1), 0);
  PROBE(6);
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

  // ------------------------------------------------------------------ this block's sums: its issuers' in order
  uint32_t d[2][NB];
  const uint32_t ta = t0 + ((uint32_t)(warp * 32) << 16);
#pragma unroll
  for (int q = 0; q < 2; ++q) {
    if (q == 1 && Q == 1) break;
    if constexpr (NB == 8) {
      asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                   : "=r"(d[q][0]), "=r"(d[q][1]), "=r"(d[q][2]), "=r"(d[q][3]), "=r"(d[q][4]), "=r"(d[q][5]),
                     "=r"(d[q][6]), "=r"(d[q][7])
                   : "r"(ta + 16 * q));
    } else {
      asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
                   : "=r"(d[q][0]), "=r"(d[q][1]), "=r"(d[q][2]), "=r"(d[q][3]), "=r"(d[q][4]), "=r"(d[q][5]),
                     "=r"(d[q][6]), "=r"(d[q][7]), "=r"(d[q][8]), "=r"(d[q][9]), "=r"(d[q][10]), "=r"(d[q][11]),
                     "=r"(d[q][12]), "=r"(d[q][13]), "=r"(d[q][14]), "=r"(d[q][15])
                   : "r"(ta + 16 * q));
    }
  }
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
  float acc[NB];
#pragma unroll
  for (int r = 0; r < NB; ++r) {
    acc[r] = __uint_as_float(d[0][r]);
    if (Q == 2) acc[r] += __uint_as_float(d[1][r]);
  }
  auto tmem_free = [&] {          // once every warp has read its rows
    __syncthreads();
    if (warp == 0) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(t0), "r"(p.L.tmem));
  };
  // the FP32 value and its epilogue, for row r of output `row` (the arithmetic of frt_hy_rows_umma's)
  auto store = [&](int r, int row, float a, float ws, __nv_bfloat16 was) {
    const float v = p.xgs ? a * ws * xgs[r] : a * ws;
    const size_t at = (size_t)r * p.ldy + row;
    if (p.epilogue == FRT_HY_EPI_F32) reinterpret_cast<float*>(p.y)[at] = v;
    else if (p.epilogue == FRT_HY_EPI_ADD) yb[at] = __float2bfloat16_rn(bf2f(was) + round_bf16(v));
    else yb[at] = __float2bfloat16_rn(v);
  };
  if (P == 1) {                 // the tile's sums are this block's
    PROBE(7);
    if constexpr (plain) {
      const int row = tile * 128 + tid;
      if (row < p.N) {
        const float ws = wsc[tid];
#pragma unroll
        for (int r = 0; r < NB; ++r)
          if (r < p.R) store(r, row, acc[r], ws, old[r]);
      }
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
  // the sum of the C blocks from `from` on, in block order, four blocks' loads at a time (-0 + v is v, v + -0 is v)
  auto sum = [&](int from, int r4, int out) {
    float4 a = make_float4(-0.f, -0.f, -0.f, -0.f);
#pragma unroll 1
    for (int c0 = 0; c0 < C; c0 += 4) {
      float4 b[4];
#pragma unroll
      for (int c = 0; c < 4; ++c)
        b[c] = c0 + c < C ? *reinterpret_cast<const float4*>(base + slot_of(from + c0 + c, r4, out)) : make_float4(-0.f, -0.f, -0.f, -0.f);
#pragma unroll
      for (int c = 0; c < 4; ++c) { a.x += b[c].x; a.y += b[c].y; a.z += b[c].z; a.w += b[c].w; }
    }
    return a;
  };
  if constexpr (plain) {
#pragma unroll
    for (int j = 0; j < kItems; ++j) {
      const int i = tid + 128 * j, r4 = i / own, out = i % own, row = tile0 * 128 + o0 + out;
      if (i >= items || 4 * r4 >= p.R) break;
      if (row >= p.N) continue;                 // past the last tile's outputs; the thread's next item may not be
      const float4 a = sum(0, r4, out);
      const float ws = wsc[out], v[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
      for (int k = 0; k < 4; ++k)
        if (4 * r4 + k < p.R) store(4 * r4 + k, row, v[k], ws, old[4 * j + k]);
    }
  } else {
    // gate and up as this product's BF16 rows would hold them, then the activation, frt_hy_silu_mul(_scaled)'s
    // arithmetic: four rows of one column per item, kept in a weight buffer (every stage of this block is consumed)
    const bool to_bf16 = p.epilogue == FRT_HY_UMMA_CL_SWIGLU_BF16;
    const int col0 = tile0 * 128 + o0;
    float* act = reinterpret_cast<float*>(base);    // [16 rows][64]
#pragma unroll
    for (int j = 0; j < kItems; ++j) {
      const int i = tid + 128 * j, r4 = i / own, out = i % own;
      if (i >= items || 4 * r4 >= p.R) break;
      const float4 ga = sum(0, r4, out), ua = sum(C, r4, out);
      const float gv[4] = {ga.x, ga.y, ga.z, ga.w}, uv[4] = {ua.x, ua.y, ua.z, ua.w};
      const float wg = wsc[out], wu = wsc[128 + out], sc = pqs[out];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int r = 4 * r4 + k;
        if (r >= p.R) break;
        const float x = xgs[r];
        const float g = round_bf16(p.xgs ? gv[k] * wg * x : gv[k] * wg), u = round_bf16(p.xgs ? uv[k] * wu * x : uv[k] * wu);
        const float sv = round_bf16(g / (1.f + expf(-g)));
        const float v = round_bf16(round_bf16(sv * u) * sc);
        if (to_bf16) reinterpret_cast<__nv_bfloat16*>(p.oq)[(size_t)r * p.ldo + col0 + out] = __float2bfloat16_rn(v);
        else act[r * 64 + out] = v;
      }
    }
    if (!to_bf16) {   // ... and its NVFP4 blocks of 16 columns, one per item: quant_rows_fp4_static's arithmetic
      __syncthreads();
      const int I = p.N / 2, blks = own / 16;
      if (tid < blks * p.R) {                       // (at most 64)
        const int r = tid / blks, b = tid % blks, blk = col0 / 16 + b;
        const float4* q = reinterpret_cast<const float4*>(act + r * 64 + b * 16);
        const float4 q0 = q[0], q1 = q[1], q2 = q[2], q3 = q[3];
        float v[16] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w, q2.x, q2.y, q2.z, q2.w, q3.x, q3.y, q3.z, q3.w};
        uint2 codes;
        const uint8_t sq = quant_fp4(v, gs, &codes);
        *reinterpret_cast<uint2*>(p.oq + (size_t)r * (I / 2) + blk * 8) = codes;
        p.osf[(size_t)r * (I / 16) + blk] = sq;
        if (blk == 0) p.ogs[r] = gs;
      }
    }
  }
  PROBE(8); PROBE(9);
#undef ISSUING_LANE
#undef ISSUERS_LANE
#undef ONE_LANE
#undef DIV_S
#undef MOD_S
#undef BAR_FULL
#undef BAR_EMPTY
#undef BAR_DONE
#undef BAR_RECV
}

typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                                  const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                  CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

bool tensor_map(CUtensorMap* m, CUtensorMapDataType dt, int elem, const void* p, long long row_bytes, long long rows,
                int box_elems, int box_rows, CUtensorMapSwizzle sw, long long stride = 0) {
  static EncodeTiledFn fn = [] {
    void* fp = nullptr;
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fp, cudaEnableDefault, &q);
    return reinterpret_cast<EncodeTiledFn>(fp);
  }();
  if (!fn) return false;
  cuuint64_t dims[2] = {(cuuint64_t)(row_bytes / elem), (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)(stride ? stride : row_bytes)};
  cuuint32_t box[2] = {(cuuint32_t)box_elems, (cuuint32_t)box_rows};
  cuuint32_t es[2] = {1, 1};
  return fn(m, dt, 2, const_cast<void*>(p), dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, sw,
            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

int env_int(const char* name, int def) { const char* v = getenv(name); return v ? atoi(v) : def; }
int* knobs() {
  static int k[7] = {env_int("FRT_HY_UMMA_CL_STAGES", 4),  env_int("FRT_HY_UMMA_CL_PER_SM", 2),
                     env_int("FRT_HY_UMMA_CL_SMEM", 100),  env_int("FRT_HY_UMMA_CL_EARLY", 3),
                     env_int("FRT_HY_UMMA_CL_COMMIT", 0),  env_int("FRT_HY_UMMA_CL_ISSUERS", 0),
                     env_int("FRT_HY_UMMA_CL_MIN_ROWS", 1)};
  return k;
}

#ifdef FRT_HY_UMMA_PROBE
unsigned long long* g_probe = nullptr;
long long g_probe_left = 0;
#endif

// a block's shared memory for nmax stages: as many in flight as fit `budget` bytes, at most smax (6: TMEM columns), a
// multiple of the issuers Q; 0: none fits
template <int FMT, int NB>
int layout(int nmax, int P, int Q, int smax, int budget, Layout* L) {
  using Sh = Shape<FMT, NB>;
  int S = nmax < smax ? nmax : smax;
  if (S < Q) S = Q;
  for (S = S < 6 ? S : 6; S >= 1; --S) {
    if (S % Q) continue;
    L->S = S;
    L->o_sfb = S * Sh::stage;
    L->o_unit = L->o_sfb + nmax * Sh::sfb_stage + 256;
    L->o_recv = L->o_unit + (Sh::fp8 ? 512 : 0);
    L->o_stat = L->o_recv + (P > 1 ? P * NB * ((127 + P) / P) * 4 : 0);
    L->o_bars = L->o_stat + (256 + 16 + 128) * 4;
    L->o_misc = L->o_bars + 8 * (2 * S + 3);
    L->tmem = !Sh::sf_cols ? 32 : 36 + kSfCols * S <= 128 ? 128 : 256;
    const int bytes = L->o_misc + 16 + 1024;   // + alignment to 1024
    if (bytes <= budget) return bytes;
  }
  return 0;
}

template <int FMT, int NB, bool SWIGLU>
cudaError_t go(const CUtensorMap& tw, const CUtensorMap& tsw, const CUtensorMap& tx, const Params& p, int clusters, int bytes,
               cudaStream_t s, int pdl) {
  auto kern = rows_umma_cl_kernel<FMT, NB, SWIGLU>;
  static const bool ok = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemSm) == cudaSuccess;
  if (!ok) return cudaErrorInvalidValue;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(clusters * p.P);
  cfg.blockDim = dim3(128);
  cfg.dynamicSmemBytes = bytes;
  cfg.stream = s;
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  attr[1].id = cudaLaunchAttributeClusterDimension;
  attr[1].val.clusterDim.x = p.P;
  attr[1].val.clusterDim.y = 1;
  attr[1].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = p.P > 1 ? 2 : 1;
  return frt_hybrid::launch_ex(cfg, kern, tw, tsw, tx, p);   // (the arguments' padding cleared: launch.cuh)
}

template <int FMT>
int launch(const frt_hy_rows_umma_cl_args* a, cudaStream_t s) {
  constexpr bool fp4 = FMT == FRT_HY_NVFP4, bf16 = FMT == FRT_HY_BF16;
  const bool swiglu_fp4 = a->epilogue == FRT_HY_UMMA_CL_SWIGLU_FP4;
  const bool swiglu = swiglu_fp4 || a->epilogue == FRT_HY_UMMA_CL_SWIGLU_BF16;
  const int row_bytes = fp4 ? a->K / 2 : bf16 ? 2 * a->K : a->K, tiles = (a->N + 127) / 128, stages = row_bytes / 128;
  if (a->R < 1 || a->R > 16 || row_bytes % 128 || (fp4 && a->N % 128) || stages < 1) return 1;
  if (!bf16 && (((uintptr_t)a->xsf & 15) || (fp4 && !a->xgs))) return 1;
  if (bf16 && (((uintptr_t)a->xq & 15) || a->ldx % 8 || a->ldx < a->K)) return 1;
  if (swiglu && (a->N % 256 || !a->oq)) return 1;
  if (swiglu_fp4 && (!a->pqs || !a->gs || !a->osf || !a->ogs)) return 1;
  if (swiglu && !swiglu_fp4 && (((uintptr_t)a->oq & 15) || a->ldo % 8 || a->ldo < a->N / 2)) return 1;
  if (!swiglu && !a->y) return 1;
  const int* k = knobs();
  Params p = {};
  // the blocks of a tile: as many as kBlocks allows that share its stages evenly, more when a block's stages would not
  // fit its shared memory (at 16 rows, whatever R is: the split is the shape's)
  const int cmax = swiglu ? 4 : 8;
  int C = a->ctas ? a->ctas : kBlocks / tiles;
  C = C < 1 ? 1 : C > cmax ? cmax : C;
  if (C > stages) C = stages;
  while (!a->ctas && stages % C) --C;
  if (swiglu && C == 3) C = 2;                       // an owner's outputs are whole blocks of 16
  Layout L;
  if (!a->ctas)
    while (C < cmax && C < stages && !layout<FMT, 16>((stages + C - 1) / C, swiglu ? 2 * C : C, 2, 2, kSmemSm / 2, &L)) C += swiglu ? C : 1;
  p.C = C;
  p.P = swiglu ? 2 * C : C;
  p.half = swiglu ? tiles / 2 : 0;
  const int blocks = tiles * C;
  p.Q = k[FRT_HY_UMMA_CL_ISSUERS] ? k[FRT_HY_UMMA_CL_ISSUERS] : blocks < kTwoIssuers ? 2 : 1;
  if (p.Q > 2 || p.Q > stages / C) p.Q = stages / C < 2 ? 1 : 2;
  p.early = k[FRT_HY_UMMA_CL_EARLY]; p.commit = k[FRT_HY_UMMA_CL_COMMIT];
  p.xsf = (const uint8_t*)a->xsf; p.xgs = fp4 ? a->xgs : nullptr;
  p.R = a->R; p.N = a->N; p.K = a->K;
  p.stages = stages;
  p.y = a->y; p.ldy = a->ldy; p.epilogue = a->epilogue;
  for (int i = 0; i < 4; ++i) { p.seg_end[i] = a->seg_end[i]; p.seg_scale[i] = a->seg_scale[i]; }
  p.row_scale = (const float*)a->row_scale;
  p.pqs = (const __nv_bfloat16*)a->pqs; p.gs = a->gs;
  p.oq = (uint8_t*)a->oq; p.ldo = a->ldo; p.osf = (uint8_t*)a->osf; p.ogs = a->ogs;
#ifdef FRT_HY_UMMA_PROBE
  if (g_probe && g_probe_left >= (long long)blocks * 16) {
    p.probe = g_probe; g_probe += (long long)blocks * 16; g_probe_left -= (long long)blocks * 16;
  }
#endif
  const int NB = a->R > 8 ? 16 : 8, nmax = (stages + C - 1) / C;
  const int per_sm = k[FRT_HY_UMMA_CL_PER_SM] < 1 ? 1 : k[FRT_HY_UMMA_CL_PER_SM];
  const int budget = (int)((long long)kSmemSm * k[FRT_HY_UMMA_CL_SMEM] / 100 / per_sm);
  const int bytes = NB == 8 ? layout<FMT, 8>(nmax, p.P, p.Q, k[FRT_HY_UMMA_CL_STAGES], budget, &p.L)
                            : layout<FMT, 16>(nmax, p.P, p.Q, k[FRT_HY_UMMA_CL_STAGES], budget, &p.L);
  if (!bytes) return 1;
  CUtensorMap tw, tsw = {}, tx;
  if (!tensor_map(&tw, CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, a->w, row_bytes, a->N, 128, 128, CU_TENSOR_MAP_SWIZZLE_128B)) return 4;
  if (!tensor_map(&tx, CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, a->xq, row_bytes, bf16 ? a->R : 16, 128, NB,
                  CU_TENSOR_MAP_SWIZZLE_128B, bf16 ? 2ll * a->ldx : 0))   // (rows past R: zeros)
    return 4;
  if (fp4 && !tensor_map(&tsw, CU_TENSOR_MAP_DATA_TYPE_UINT64, 8, a->w_sf, (long long)(a->K / 64) * 512, tiles, 256, 1,
                         CU_TENSOR_MAP_SWIZZLE_NONE))
    return 4;
  const int clusters = swiglu ? tiles / 2 : tiles;
  if (swiglu) return rc_of(NB == 8 ? go<FMT, 8, true>(tw, tsw, tx, p, clusters, bytes, s, a->pdl)
                                   : go<FMT, 16, true>(tw, tsw, tx, p, clusters, bytes, s, a->pdl));
  return rc_of(NB == 8 ? go<FMT, 8, false>(tw, tsw, tx, p, clusters, bytes, s, a->pdl)
                       : go<FMT, 16, false>(tw, tsw, tx, p, clusters, bytes, s, a->pdl));
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

extern "C" int frt_hy_rows_fp4_umma(const frt_hy_rows_fp4_args* a, cudaStream_t s);   // csrc/hybrid_sm100/rows_umma.cu

#ifdef FRT_HY_UMMA_PROBE
// the following launches write their blocks' timestamps to buf (words: 16 per block, launch after launch)
extern "C" void frt_hy_umma_cl_probe(unsigned long long* buf, long long words) { g_probe = buf; g_probe_left = words; }
#endif

extern "C" int frt_hy_rows_umma_cl_knob(int knob, int value) {
  if (knob < 0 || knob > 6) return -1;
  const int old = knobs()[knob];
  knobs()[knob] = value;
  return old;
}

extern "C" int frt_hy_rows_umma_cl(const frt_hy_rows_umma_cl_args* a, cudaStream_t s) {
  if (a->format == FRT_HY_NVFP4) return launch<FRT_HY_NVFP4>(a, s);
  if (a->format == FRT_HY_FP8) return launch<FRT_HY_FP8>(a, s);
  if (a->format == FRT_HY_BF16) return launch<FRT_HY_BF16>(a, s);
  return 1;
}

extern "C" int frt_hy_rows_fp4_umma_cl(const frt_hy_rows_fp4_args* a, cudaStream_t s) {
  if (a->R < knobs()[FRT_HY_UMMA_CL_MIN_ROWS]) return frt_hy_rows_fp4_umma(a, s);
  frt_hy_rows_umma_cl_args u = {};
  u.format = FRT_HY_NVFP4; u.w = a->units; u.w_sf = a->units_sf;
  u.R = a->R; u.N = a->N; u.K = a->K;
  u.xq = a->xq; u.xsf = a->xsf; u.xgs = a->xgs;
  u.y = a->y; u.ldy = a->ldy; u.epilogue = a->epilogue;
  for (int i = 0; i < 4; ++i) { u.seg_end[i] = a->seg_end[i]; u.seg_scale[i] = a->seg_scale[i]; }
  u.row_scale = a->row_scale;
  u.pdl = 1;   // the shared layer asks for none (its own rows kernel lost by it); this one's prologue is made for it
  return u.epilogue >= FRT_HY_UMMA_CL_SWIGLU_FP4 ? 1 : launch<FRT_HY_NVFP4>(&u, s);
}

extern "C" int frt_hy_rows_mx8_umma_cl(const void* w, const void* xq, const void* xsf, int R, int N, int K, void* y, int ldy,
                                       int epilogue, const int* seg_end, const float* seg_scale, const void* row_scale,
                                       cudaStream_t s, int pdl) {
  if (R < knobs()[FRT_HY_UMMA_CL_MIN_ROWS])
    return frt_hy_rows_mx8_umma(w, xq, xsf, R, N, K, y, ldy, epilogue, seg_end, seg_scale, row_scale, s, pdl);
  frt_hy_rows_umma_cl_args u = {};
  u.format = FRT_HY_FP8; u.w = w;
  u.R = R; u.N = N; u.K = K;
  u.xq = xq; u.xsf = xsf;
  u.y = y; u.ldy = ldy; u.epilogue = epilogue;
  for (int i = 0; i < 4; ++i) { u.seg_end[i] = seg_end[i]; u.seg_scale[i] = seg_scale[i]; }
  u.row_scale = row_scale; u.pdl = pdl;
  return u.epilogue >= FRT_HY_UMMA_CL_SWIGLU_FP4 ? 1 : launch<FRT_HY_FP8>(&u, s);
}
