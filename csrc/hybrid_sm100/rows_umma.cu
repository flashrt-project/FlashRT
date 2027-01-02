// SPDX-License-Identifier: Apache-2.0
//
// Rows GEMMs on tcgen05 (SM 10.0): y[R, N] = x[R, K] . W[N, K]^T for R <= 16 rows (decode / verification) with the
// weight read as the checkpoint stores it -- no instruction touches a weight byte:
//   NVFP4  W4A4: NVFP4 weights and activations (E4M3 per 16), kind::mxf4nvf4 block16; the output arithmetic of
//          frt_hy_rows_fp4 (csrc/hybrid_sm120/rows_fp4.cu), whose warp-level block-scaled MMA SM 10.0 does not have;
//   FP8    W8A8: FP8 (E4M3) weights with unit block scales, MXFP8 activations (UE8M0 per 32, the operand of
//          frt_hy_quant_mx8, as the long-row path multiplies it), kind::mxf8f6f4.
//
// TMA boxes of 128 rows x 128 B (256 NVFP4 / 128 FP8 elements: a stage) land in shared memory in the 128-byte swizzle
// and tcgen05.mma consumes them, four instructions per box. Scale factors go through TMEM: an NVFP4 weight's (128 x 4
// tiled, 2 KB per box) by TMA and tcgen05.cp, an FP8 weight's are the constant one, the activation's are copied per
// stage from shared memory.
//
// Work: the (128-row tile, stage) pairs in tile order, cut into equal runs, one per block; the grid is two blocks per
// SM (more when a run would exceed a tile), so every SM streams the same number of bytes whatever the shape. A run
// lies in one tile or ends one tile and begins the next: a block has two accumulators. A tile whose stages all fall
// in one run is written by that block; else every block leaves its partial sums in a workspace and the one that
// arrives last on the tile's counter adds them in block order (deterministic) and writes y.
//
// The activation operand is made inside the block, for its own stages only, straight into shared memory in the
// operand's layout (no kernel before the GEMM, no activation traffic): from quantized rows (mode 0, by TMA), from BF16
// rows (1), from the RMSNorm of BF16 rows (2: frt_hy_rmsnorm_strided's values) or from SiLU(gate) * up * pqs (3:
// frt_hy_silu_mul_scaled's values); NVFP4 with the weight's static global scale (frt_hy_quant_rows_fp4_static's
// values), MXFP8 as frt_hy_quant_mx8.
#include <cuda.h>

#include <cstdlib>
#include <mutex>
#include <unordered_map>

#include "hybrid_sm100/rows_umma.h"
#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/hybrid_sm120.h"
#include "hybrid_sm120/launch.cuh"

namespace frt_hybrid {
namespace {

constexpr int kSmemSm = 232448;   // shared memory of an SM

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

// shared memory of a block (bytes from its 1024-aligned base) and its TMEM columns, by the call's shape
struct Layout {
  int S;                        // weight stages in flight
  int o_act;                    // activation codes: a stage's NB rows of 128 B, the block's stages one after another
  int o_sfb;                    // activation scales (+ 256: a copy takes 512 B)
  int o_unit;                   // FP8: the weight's unit scales
  int o_stat;                   // the block's columns of the norm weight / pqs (BF16), read before the wait
  int o_red;                    // sums of squares [16][8]
  int o_bars;                   // barriers full[S], empty[S], done, activation
  int o_misc;                   // TMEM base, arrival counts
  int tmem;                     // accumulators of the two runs [0, 16) [16, 32), unit scales [32, 36), 32 per stage
};

struct Params {
  // the activation operand
  int mode;                     // FRT_HY_UMMA_Q / _BF16 / _NORM / _SILU
  const uint8_t* xsf;           // mode Q: NVFP4 linear [R][K/16]; MXFP8 128 x 4 tiled (512 B per 128 elements)
  const float* xgs;             // mode Q, NVFP4: [R]
  const __nv_bfloat16* x;       // BF16 [R][ldx] (mode SILU: [gate | up], K each)
  int ldx;
  const __nv_bfloat16* nw;      // mode NORM: the norm weight [K]
  float eps, offset;
  __nv_bfloat16* xn;            // mode NORM: the normed rows BF16 [R][ldn] are also written here (null: not)
  int ldn;
  const __nv_bfloat16* pqs;     // mode SILU: [K]
  const float* gs;              // NVFP4, modes other than Q: the static global scale (device scalar)
  int R, N, K;
  int stages;                   // stages of a tile (K / 256 NVFP4, K / 128 FP8)
  int G;                        // blocks
  int total;                    // stages in all (tiles * stages); total * G < 2^31
  Layout L;
  // the output
  void* y;
  int ldy, epilogue;
  int seg_end[4];
  float seg_scale[4];
  const float* row_scale;
  float* ws;                    // partial sums [G][2][16 rows][128 outputs]
  int* cnt;                     // per tile: the blocks that left partial sums (zero between calls)
#ifdef FRT_HY_UMMA_PROBE
  unsigned long long* probe;    // [G][16]: globaltimer at entry / after the wait / at exit, clock64 at the phase boundaries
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

__device__ __forceinline__ float wscale(const Params& p, int row) {
  if (p.row_scale) return p.row_scale[row];
  float s = p.seg_scale[3];
#pragma unroll
  for (int i = 2; i >= 0; --i)
    if (row < p.seg_end[i]) s = p.seg_scale[i];
  return s;
}

// y[r][row] of every row r from the FP32 accumulators: the values of the rows kernels' epilogues (frt_hy_rows_fp4,
// frt_hy_rows_gemm). A residual epilogue reads the row it adds to: the rows' loads are issued together and the stores
// follow (a load after each store would wait for the one before it, once per row).
template <int NB>
__device__ __forceinline__ void store_rows(const Params& p, int row, const float* acc, float ws, float gsv) {
  float v[NB];
#pragma unroll
  for (int r = 0; r < NB; ++r)
    if (r < p.R) v[r] = (p.xgs || p.gs) ? acc[r] * ws * (p.xgs ? p.xgs[r] : gsv) : acc[r] * ws;
  if (p.epilogue == FRT_HY_EPI_F32) {
    float* y = reinterpret_cast<float*>(p.y) + row;
#pragma unroll
    for (int r = 0; r < NB; ++r)
      if (r < p.R) y[(size_t)r * p.ldy] = v[r];
    return;
  }
  __nv_bfloat16* y = reinterpret_cast<__nv_bfloat16*>(p.y) + row;
  if (p.epilogue == FRT_HY_EPI_ADD) {
    float old[NB];
#pragma unroll
    for (int r = 0; r < NB; ++r)
      if (r < p.R) old[r] = __bfloat162float(y[(size_t)r * p.ldy]);
#pragma unroll
    for (int r = 0; r < NB; ++r)
      if (r < p.R) y[(size_t)r * p.ldy] = __float2bfloat16_rn(old[r] + round_bf16(v[r]));
  } else {
#pragma unroll
    for (int r = 0; r < NB; ++r)
      if (r < p.R) y[(size_t)r * p.ldy] = __float2bfloat16_rn(v[r]);
  }
}

// block c takes the stages [first(c), first(c + 1)) of the tile-ordered sequence
__device__ __forceinline__ uint32_t first(const Params& p, uint32_t c) { return c * (uint32_t)p.total / (uint32_t)p.G; }
__device__ __forceinline__ int owner(const Params& p, uint32_t l) {
  uint32_t c = l * (uint32_t)p.G / (uint32_t)p.total;
  while (first(p, c + 1) <= l) ++c;
  while (first(p, c) > l) --c;
  return (int)c;
}

// NV BF16 values at a 16-byte-aligned address
template <int NV>
__device__ __forceinline__ void load_bf16(const void* src, float* v) {
#pragma unroll
  for (int q = 0; q < NV / 8; ++q) {
    const uint4 w = reinterpret_cast<const uint4*>(src)[q];
    v[8 * q] = bf16lo(w.x); v[8 * q + 1] = bf16hi(w.x);
    v[8 * q + 2] = bf16lo(w.y); v[8 * q + 3] = bf16hi(w.y);
    v[8 * q + 4] = bf16lo(w.z); v[8 * q + 5] = bf16hi(w.z);
    v[8 * q + 6] = bf16lo(w.w); v[8 * q + 7] = bf16hi(w.w);
  }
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

// 32 BF16-valued floats -> one MXFP8 block: quant_mx8_kernel's arithmetic
__device__ __forceinline__ uint8_t quant_mx8(const float* v, uint4* lo, uint4* hi) {
  float bm = 0.f;
#pragma unroll
  for (int k = 0; k < 16; ++k) bm = fmaxf(bm, fmaxf(fabsf(v[2 * k]), fabsf(v[2 * k + 1])));
  int e = bm > 0.f ? (int)ceilf(log2f(bm / 448.f)) : -127;
  if (bm > 0.f && ldexpf(448.f, e - 1) >= bm) e -= 1;
  if (bm > 0.f && ldexpf(448.f, e) < bm) e += 1;
  e = max(-127, min(127, e));
  const float inv = ldexpf(1.f, -e);
  uint32_t o[8];
#pragma unroll
  for (int k = 0; k < 8; ++k)
    o[k] = (uint32_t)cvt_e4m3(v[4 * k] * inv) | ((uint32_t)cvt_e4m3(v[4 * k + 1] * inv) << 8) |
           ((uint32_t)cvt_e4m3(v[4 * k + 2] * inv) << 16) | ((uint32_t)cvt_e4m3(v[4 * k + 3] * inv) << 24);
  *lo = make_uint4(o[0], o[1], o[2], o[3]);
  *hi = make_uint4(o[4], o[5], o[6], o[7]);
  return (uint8_t)(e + 127);
}

// FMT: FRT_HY_NVFP4 / FRT_HY_FP8; NB: activation rows of the MMA (8 or 16)
template <int FMT, int NB>
struct Shape {
  static constexpr bool fp4 = FMT == FRT_HY_NVFP4;
  static constexpr int stage = fp4 ? 16384 + 2048 : 16384;   // a weight box (and an NVFP4 weight's scale factors)
  static constexpr int max_run = fp4 ? 16 : 32;               // stages of a block at most
  static constexpr int sfb_stage = fp4 ? 1024 : 256;          // the activation's scale factors of a stage
  static constexpr int act_stage = NB * 128;                  // the activation's codes of a stage
  static constexpr int elems = fp4 ? 256 : 128;               // elements of a stage
  static constexpr int blk = fp4 ? 16 : 32;                   // elements of a quantization block
  static constexpr int blks = elems / blk;                    // blocks of a stage
};

template <int FMT, int NB>
__global__ void __launch_bounds__(128, 1) rows_umma_kernel(const __grid_constant__ CUtensorMap tmW,
                                                           const __grid_constant__ CUtensorMap tmSW,
                                                           const __grid_constant__ CUtensorMap tmX, Params p) {
  using Sh = Shape<FMT, NB>;
  // E2M1 x E2M1 with UE4M3 scales, or E4M3 x E4M3 with UE8M0 scales; K-major operands, N = NB, M = 128
  constexpr uint32_t kIdesc = (Sh::fp4 ? (1u << 7) | (1u << 10) : (1u << 23)) | ((uint32_t)(NB / 8) << 17) | (8u << 24);
  extern __shared__ uint8_t raw[];
  uint8_t* base = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(raw) + 1023) & ~uintptr_t(1023));
  const int S = p.L.S;
  uint8_t* act_p = base + p.L.o_act;
  uint8_t* sfb_p = base + p.L.o_sfb;
  uint8_t* stat = base + p.L.o_stat;
  float* red = reinterpret_cast<float*>(base + p.L.o_red);
  const uint32_t sbase = smem_u32(base), sB = sbase + p.L.o_act, sSFB = sbase + p.L.o_sfb, sUnit = sbase + p.L.o_unit;
  const uint32_t bars = sbase + p.L.o_bars;
  uint32_t* tptr = reinterpret_cast<uint32_t*>(base + p.L.o_misc);
  int* arrived = reinterpret_cast<int*>(tptr + 1);     // [2]
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int c = blockIdx.x;
  PROBE(0); PROBE(1);
  const int lo = (int)first(p, c), n = (int)first(p, c + 1) - lo;
  if (n == 0) {   // more blocks than stages
    pdl_wait();
    return;
  }
  // the run: nA stages of tile tA from stage sA, then nB stages of the next tile from its first
  const int tA = lo / p.stages, sA = lo - tA * p.stages;
  const int nA = min(n, p.stages - sA), nB = n - nA;
#define STAGE_OF(it) ((it) < nA ? sA + (it) : (it) - nA)
#define TILE_OF(it) ((it) < nA ? tA : tA + 1)
  if (threadIdx.x == 0) {
    for (int i = 0; i < 2 * S + 2; ++i) mbar_init(bars + 8 * i, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int it = 0; it < min(n, S); ++it) {              // the first weight stages are on their way before anything else
      const uint32_t st = sbase + it * Sh::stage;
      mbar_expect_tx(bars + 8 * it, Sh::stage);
      tma_2d(st, &tmW, STAGE_OF(it) * 128, TILE_OF(it) * 128, bars + 8 * it);
      if constexpr (Sh::fp4) tma_2d(st + 16384, &tmSW, STAGE_OF(it) * 256, TILE_OF(it), bars + 8 * it);
    }
  }
  if (warp == 0) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(smem_u32(tptr)), "r"(p.L.tmem));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::);
  }
  // what does not depend on the activation, before the wait: the columns of the norm weight / pqs this block
  // quantizes with, zero codes in the rows past the live ones, the weight's unit scales
  if (p.mode == FRT_HY_UMMA_NORM || p.mode == FRT_HY_UMMA_SILU) {
    const __nv_bfloat16* src = p.mode == FRT_HY_UMMA_NORM ? p.nw : p.pqs;
    for (int i = threadIdx.x; i < n * (Sh::elems / 8); i += 128) {
      const int it = i / (Sh::elems / 8), j = i % (Sh::elems / 8);
      reinterpret_cast<uint4*>(stat)[i] = reinterpret_cast<const uint4*>(src + STAGE_OF(it) * Sh::elems)[j];
    }
  }
  if (p.mode != FRT_HY_UMMA_Q) {
    for (int i = threadIdx.x; i < n * NB * 8; i += 128) {
      const int r = (i >> 3) % NB;
      if (r >= p.R) reinterpret_cast<uint4*>(act_p)[i] = make_uint4(0, 0, 0, 0);
    }
  }
  if constexpr (!Sh::fp4) {
    if (threadIdx.x < 32)    // UE8M0 127 = 2^0
      *reinterpret_cast<uint4*>(base + p.L.o_unit + threadIdx.x * 16) =
          make_uint4(0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu);
  }
  __syncthreads();   // the copies above are read by other threads
  PROBE(2);
  pdl_wait();   // the activation is the previous kernel's
  PROBE(3); PROBE(10);

  // ------------------------------------------------------------------ the activation operand of this block's stages
  if (p.mode == FRT_HY_UMMA_Q) {
    if (threadIdx.x == 0) {
      mbar_expect_tx(bars + 8 * (2 * S + 1), n * Sh::act_stage);
      for (int it = 0; it < n; ++it) tma_2d(sB + it * Sh::act_stage, &tmX, STAGE_OF(it) * 128, 0, bars + 8 * (2 * S + 1));
    }
    // scale factors in the layout tcgen05.cp reads: 32 rows of 16 B, row r's four bytes at 16 r (a copy takes 512 B:
    // its rows past 16 are the next block's and are not used)
    // A stage's scales of a row are 16 bytes side by side in either layout: one load each, a thread's loads together
    // before its stores, so 16 rows wait for the memory as often as one.
    constexpr int kLoads = Sh::max_run * NB / 128 > 0 ? Sh::max_run * NB / 128 : 1;
    uint4 sw[kLoads];
#pragma unroll
    for (int j = 0; j < kLoads; ++j) {
      const int i = threadIdx.x + 128 * j, it = i / NB, r = i % NB;
      if (i < n * NB && r < p.R)
        sw[j] = *reinterpret_cast<const uint4*>(Sh::fp4 ? p.xsf + (size_t)r * (p.K / 16) + 16 * STAGE_OF(it)      // [R][K/16]
                                                        : p.xsf + (size_t)STAGE_OF(it) * 512 + r * 16);           // tiled
      else
        sw[j] = make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int j = 0; j < kLoads; ++j) {
      const int i = threadIdx.x + 128 * j, it = i / NB, r = i % NB;
      if (i >= n * NB) break;
      if constexpr (Sh::fp4) {   // the block of 64 elements b of a stage at 256 B * b
        uint8_t* o = sfb_p + it * 1024 + r * 16;
        *reinterpret_cast<uint32_t*>(o) = sw[j].x;
        *reinterpret_cast<uint32_t*>(o + 256) = sw[j].y;
        *reinterpret_cast<uint32_t*>(o + 512) = sw[j].z;
        *reinterpret_cast<uint32_t*>(o + 768) = sw[j].w;
      } else {
        *reinterpret_cast<uint4*>(sfb_p + it * 256 + r * 16) = sw[j];
      }
    }
  } else {
    if (p.mode == FRT_HY_UMMA_NORM) {
      // sums of squares in rmsnorm_kernel<20>'s order: 256 threads, thread t the columns t + 256 i, a warp sum, then
      // the 8 warps in order. A thread here is two of those (t and t + 128).
      for (int r = 0; r < p.R; ++r) {
        const __nv_bfloat16* row = p.x + (size_t)r * p.ldx;
        float ss[2] = {0.f, 0.f};
#pragma unroll
        for (int i = 0; i < 20; ++i) {
#pragma unroll
          for (int half = 0; half < 2; ++half) {
            const int col = threadIdx.x + 128 * half + i * 256;
            const float v = col < p.K ? bf2f(row[col]) : 0.f;
            ss[half] += v * v;
          }
        }
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const float w = warp_sum(ss[half]);
          if (lane == 0) red[r * 8 + warp + 4 * half] = w;
        }
      }
      __syncthreads();
      if (c == 0 && p.xn) {   // the normed rows, for a reader other than this GEMM
        for (int r = 0; r < p.R; ++r) {
          float b = 0.f;
#pragma unroll
          for (int i = 0; i < 8; ++i) b += red[r * 8 + i];
          const float inv = rsqrtf(b / p.K + p.eps);
          for (int col = threadIdx.x; col < p.K; col += 128)
            p.xn[(size_t)r * p.ldn + col] =
                __float2bfloat16_rn(bf2f(p.x[(size_t)r * p.ldx + col]) * inv * (p.offset + bf2f(p.nw[col])));
        }
      }
    }
    const float gs = Sh::fp4 ? *p.gs : 1.f;
    // one quantization block per item: (stage of the run, row, block)
    for (int i = threadIdx.x; i < n * p.R * Sh::blks; i += 128) {
      const int ir = i / Sh::blks, b = i % Sh::blks, it = ir / p.R, r = ir - it * p.R;
      const int c0 = STAGE_OF(it) * Sh::elems + b * Sh::blk;
      const __nv_bfloat16* row = p.x + (size_t)r * p.ldx;
      float v[Sh::blk];
      load_bf16<Sh::blk>(row + c0, v);
      if (p.mode == FRT_HY_UMMA_NORM) {
        float w[Sh::blk], sq = 0.f;
        load_bf16<Sh::blk>(stat + (it * Sh::elems + b * Sh::blk) * 2, w);
#pragma unroll
        for (int k = 0; k < 8; ++k) sq += red[r * 8 + k];
        const float inv = rsqrtf(sq / p.K + p.eps);
#pragma unroll
        for (int k = 0; k < Sh::blk; ++k) v[k] = round_bf16(v[k] * inv * (p.offset + w[k]));
      } else if (p.mode == FRT_HY_UMMA_SILU) {   // SiLU(gate) * up * pqs, each product rounded to BF16
        float u[Sh::blk], w[Sh::blk];
        load_bf16<Sh::blk>(row + p.K + c0, u);
        load_bf16<Sh::blk>(stat + (it * Sh::elems + b * Sh::blk) * 2, w);
#pragma unroll
        for (int k = 0; k < Sh::blk; ++k) {
          const float sv = round_bf16(v[k] / (1.f + expf(-v[k])));
          const float mv = round_bf16(sv * u[k]);
          v[k] = round_bf16(mv * w[k]);
        }
      }
      uint8_t* arow = act_p + it * Sh::act_stage + r * 128;
      if constexpr (Sh::fp4) {
        uint2 codes;
        const uint8_t sq = quant_fp4(v, gs, &codes);
        *reinterpret_cast<uint2*>(arow + (((b >> 1) ^ (r & 7)) << 4) + (b & 1) * 8) = codes;
        sfb_p[(it * 4 + (b >> 2)) * 256 + r * 16 + (b & 3)] = sq;
      } else {
        uint4 q0, q1;
        const uint8_t sq = quant_mx8(v, &q0, &q1);
        *reinterpret_cast<uint4*>(arow + (((2 * b) ^ (r & 7)) << 4)) = q0;
        *reinterpret_cast<uint4*>(arow + (((2 * b + 1) ^ (r & 7)) << 4)) = q1;
        sfb_p[it * 256 + r * 16 + b] = sq;
      }
    }
  }
  // this thread's plain stores to shared memory so far (the operand, the scale factors, the unit scales) are read by
  // tcgen05.cp and tcgen05.mma, which do not see them in the order of the thread's own accesses without this
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  PROBE(4);
  const uint32_t t0 = *tptr;

  // ------------------------------------------------------------------ the weight stream and the MMAs
  if (threadIdx.x == 0) {            // producer: the weight stages past the first S
    for (int it = S; it < n; ++it) {
      const int slot = it % S;
      const uint32_t st = sbase + slot * Sh::stage;
      mbar_wait(bars + 8 * (S + slot), (it / S - 1) & 1);
      mbar_expect_tx(bars + 8 * slot, Sh::stage);
      tma_2d(st, &tmW, STAGE_OF(it) * 128, TILE_OF(it) * 128, bars + 8 * slot);
      if constexpr (Sh::fp4) tma_2d(st + 16384, &tmSW, STAGE_OF(it) * 256, TILE_OF(it), bars + 8 * slot);
    }
  } else if (threadIdx.x == 32) {    // scale copies and MMAs
    if (p.mode == FRT_HY_UMMA_Q) mbar_wait(bars + 8 * (2 * S + 1), 0);
    if constexpr (!Sh::fp4) sf_to_tmem(t0 + 32, sUnit);
    for (int it = 0; it < n; ++it) {
      const int slot = it % S;
      const uint32_t st = sbase + slot * Sh::stage;
      mbar_wait(bars + 8 * slot, (it / S) & 1);
      const uint32_t tSFA = t0 + 36 + 32 * slot, tSFB = tSFA + 16;
      const uint32_t tD = t0 + (it < nA ? 0 : 16);
      if constexpr (Sh::fp4) {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          sf_to_tmem(tSFA + 4 * b, st + 16384 + 512 * b);
          sf_to_tmem(tSFB + 4 * b, sSFB + (it * 4 + b) * 256);
        }
      } else {
        sf_to_tmem(tSFB, sSFB + it * 256);
      }
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const uint64_t da = desc_sw128(st + 32 * b), db = desc_sw128(sB + it * Sh::act_stage + 32 * b);
        const uint32_t acc = (it == 0 || it == nA) && b == 0 ? 0u : 1u;   // a run's first MMA starts its accumulator
        if constexpr (Sh::fp4) {
          asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %4, 0;\n"
                       " tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], %1, %2, %3, [%5], [%6], p;\n}\n"
                       ::"r"(tD), "l"(da), "l"(db), "r"(kIdesc), "r"(acc), "r"(tSFA + 4 * b), "r"(tSFB + 4 * b));
        } else {   // one scale per 32 elements: byte b of the stage's word (the activation's scale factor id)
          asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %4, 0;\n"
                       " tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%5], [%6], p;\n}\n"
                       ::"r"(tD), "l"(da), "l"(db), "r"(kIdesc | ((uint32_t)b << 4)), "r"(acc), "r"(t0 + 32), "r"(tSFB));
        }
      }
      asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(bars + 8 * (S + slot)) : "memory");
    }
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(bars + 8 * 2 * S) : "memory");
  }
  PROBE(5);
  mbar_wait(bars + 8 * 2 * S, 0);    // every MMA of this block is done
  PROBE(6);
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

  // ------------------------------------------------------------------ the accumulators of the two runs
  uint32_t d[2][NB];
  const uint32_t ta = t0 + ((uint32_t)(warp * 32) << 16);
#pragma unroll
  for (int q = 0; q < 2; ++q) {
    if (q == 1 && nB == 0) break;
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
  const int lrow = warp * 32 + lane;
  const float gsv = p.gs ? *p.gs : 1.f;
  const bool whole = nB == 0 && n == p.stages;   // the run is one whole tile: its sums are the tile's
  if (whole) {
    const int row = tA * 128 + lrow;
    if (row < p.N) {
      float acc[NB];
#pragma unroll
      for (int r = 0; r < NB; ++r) acc[r] = __uint_as_float(d[0][r]);
      store_rows<NB>(p, row, acc, wscale(p, row), gsv);
    }
    __syncthreads();
  } else {
    // this block's partial sums (a warp's of one row are a 128-byte line: a store and a load per row and warp), then
    // the tiles' counters: the block that finds every other one of a tile arrived adds the tile's partial sums in
    // block order and writes y
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      if (q == 1 && nB == 0) break;
      float* o = p.ws + ((size_t)c * 2 + q) * (16 * 128) + lrow;
#pragma unroll
      for (int r = 0; r < NB; ++r)
        if (r < p.R) o[r * 128] = __uint_as_float(d[q][r]);
    }
    __threadfence();
    __syncthreads();
    PROBE(7);
    if (threadIdx.x == 0) arrived[0] = atomicAdd(p.cnt + tA, 1) + 1;                    // the two counters by two
    if (threadIdx.x == 32) arrived[1] = nB ? atomicAdd(p.cnt + tA + 1, 1) + 1 : 0;      // threads: at the same time
    __syncthreads();
    for (int q = 0; q < 2; ++q) {
      if (q == 1 && nB == 0) break;
      const int t = tA + q;
      // the tile's blocks cf .. cl; a block's partial of the tile is its first run's when it starts in the tile
      // (every block but cf does), else its second's
      const int cf = owner(p, (uint32_t)(t * p.stages)), cl = owner(p, (uint32_t)((t + 1) * p.stages - 1));
      if (arrived[q] != cl - cf + 1) continue;
      const int qf = (int)first(p, cf) / p.stages == t ? 0 : 1;
      const int row = t * 128 + lrow;
      if (row < p.N) {
        const float ws = wscale(p, row);
        // Every row's sum is taken from the same loads, kAt blocks' at a time -- one after another the loads wait for
        // each other. Each row's sum is the blocks' in block order (-0 + v is v, and v + -0 is v).
        constexpr int kAt = 4;
        float acc[NB];
#pragma unroll
        for (int r = 0; r < NB; ++r) acc[r] = -0.f;
#pragma unroll 1
        for (int c0 = cf; c0 <= cl; c0 += kAt) {
          const float* src = p.ws + (size_t)c0 * 2 * (16 * 128) + lrow;
          const int first_run = c0 == cf ? qf * (16 * 128) : 0;
          float part[kAt][NB];
#pragma unroll
          for (int i = 0; i < kAt; ++i) {
#pragma unroll
            for (int r = 0; r < NB; ++r)
              part[i][r] = c0 + i <= cl && r < p.R ? src[(i == 0 ? first_run : i * 2 * (16 * 128)) + r * 128] : -0.f;
          }
#pragma unroll
          for (int i = 0; i < kAt; ++i) {
#pragma unroll
            for (int r = 0; r < NB; ++r) acc[r] += part[i][r];
          }
        }
        store_rows<NB>(p, row, acc, ws, gsv);
      }
      __syncthreads();
      if (threadIdx.x == 0) p.cnt[t] = 0;
    }
  }
#undef STAGE_OF
#undef TILE_OF
  PROBE(8); PROBE(9);
  if (warp == 0) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(t0), "r"(p.L.tmem));
}

__global__ void zero_kernel(int* p, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) p[i] = 0;
}

// units = the weight [N][K/2] as stored; units_sf = its block scales in 128 x 4 tiles (512 B per 128 rows x 64 columns:
// row m, block of 16 q at (m % 32) * 16 + (m / 32) * 4 + q)
__global__ void repack_umma_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ sf, uint8_t* __restrict__ units,
                                   uint8_t* __restrict__ units_sf, int N, int K) {
  const long long nw = (long long)N * K / 2, ns = (long long)N * K / 16;
  const long long step = (long long)gridDim.x * blockDim.x, first = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  for (long long i = first; i < nw; i += step) units[i] = w[i];
  const int nb = K / 16, kblk = K / 64;
  for (long long i = first; i < ns; i += step) {
    const int row = (int)(i / nb), b = (int)(i % nb);
    const int m = row % 128;
    units_sf[((long long)(row / 128) * kblk + b / 4) * 512 + (m % 32) * 16 + (m / 32) * 4 + (b & 3)] = sf[i];
  }
}

typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                                  const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                  CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

bool tensor_map(CUtensorMap* m, CUtensorMapDataType dt, int elem, const void* p, long long row_bytes, long long rows,
                int box_elems, int box_rows, CUtensorMapSwizzle sw) {
  static EncodeTiledFn fn = [] {
    void* fp = nullptr;
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fp, cudaEnableDefault, &q);
    return reinterpret_cast<EncodeTiledFn>(fp);
  }();
  if (!fn) return false;
  cuuint64_t dims[2] = {(cuuint64_t)(row_bytes / elem), (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)row_bytes};
  cuuint32_t box[2] = {(cuuint32_t)box_elems, (cuuint32_t)box_rows};
  cuuint32_t es[2] = {1, 1};
  return fn(m, dt, 2, const_cast<void*>(p), dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, sw,
            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

// Partial sums and tile counters: one buffer per stream (calls of a stream are serialized; two streams never share).
// A new buffer's counters are zeroed by a kernel on that stream before its first use.
struct Partials {
  float* ws = nullptr;
  int* cnt = nullptr;
  size_t floats = 0, tiles = 0;
};
bool partials(cudaStream_t s, size_t floats, size_t tiles, Partials* out) {
  static std::mutex mu;
  static std::unordered_map<cudaStream_t, Partials> pool;
  std::lock_guard<std::mutex> g(mu);
  Partials& e = pool[s];
  if (e.floats < floats || e.tiles < tiles) {   // an older buffer stays allocated: a captured graph may hold its address
    Partials n;
    n.floats = floats > e.floats ? floats : e.floats;
    n.tiles = tiles > e.tiles ? tiles : e.tiles;
    if (cudaMalloc(&n.ws, n.floats * sizeof(float)) != cudaSuccess || cudaMalloc(&n.cnt, n.tiles * sizeof(int)) != cudaSuccess)
      return false;
    if (launch_k(zero_kernel, dim3(1), dim3(256), 0, s, 0, n.cnt, (int)n.tiles) != cudaSuccess) return false;
    e = n;
  }
  *out = e;
  return true;
}

template <int FMT, int NB>
cudaError_t go(const CUtensorMap& tw, const CUtensorMap& tsw, const CUtensorMap& tx, const Params& p, int bytes,
               cudaStream_t s, int pdl) {
  static const bool ok = cudaFuncSetAttribute(rows_umma_kernel<FMT, NB>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                              kSmemSm) == cudaSuccess;
  if (!ok) return cudaErrorInvalidValue;
  return launch_k(rows_umma_kernel<FMT, NB>, dim3(p.G), dim3(128), bytes, s, pdl, tw, tsw, tx, p);
}

int sm_count() {
  static const int sms = [] { int d = 0, n = 0; cudaGetDevice(&d); cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d);
                              return n; }();
  return sms;
}

#ifdef FRT_HY_UMMA_PROBE
unsigned long long* g_umma_probe = nullptr;
long long g_umma_probe_left = 0;
#endif

// a block's shared memory for runs of at most nmax stages: as many weight stages in flight as fit `budget` bytes
// (at most 6: 32 TMEM columns each); 0: none fits
template <int FMT, int NB>
int layout(int nmax, bool stat, int budget, Layout* L) {
  using Sh = Shape<FMT, NB>;
  for (int S = nmax < 6 ? nmax : 6; S >= 1; --S) {
    L->S = S;
    L->o_act = S * Sh::stage;
    L->o_sfb = L->o_act + nmax * Sh::act_stage;
    L->o_unit = L->o_sfb + nmax * Sh::sfb_stage + 256;
    L->o_stat = L->o_unit + 512;
    L->o_red = L->o_stat + (stat ? nmax * Sh::elems * 2 : 0);
    L->o_bars = L->o_red + 16 * 8 * 4;
    L->o_misc = L->o_bars + 8 * (2 * S + 2);
    L->tmem = 36 + 32 * S <= 128 ? 128 : 256;
    const int bytes = L->o_misc + 16 + 1024;   // + alignment to 1024
    if (bytes <= budget) return bytes;
  }
  return 0;
}

template <int FMT>
int launch(const frt_hy_rows_umma_args* a, cudaStream_t s) {
  constexpr bool fp4 = FMT == FRT_HY_NVFP4;
  constexpr int max_run = fp4 ? 16 : 32;
  const int row_bytes = fp4 ? a->K / 2 : a->K, tiles = (a->N + 127) / 128, stages = row_bytes / 128;
  if (a->R < 1 || a->R > 16 || row_bytes % 128 || (fp4 && a->N % 128)) return 1;
  if (a->mode == FRT_HY_UMMA_NORM && a->K > 5120) return 1;
  if (fp4 && a->mode != FRT_HY_UMMA_Q && !a->gs) return 1;
  if (a->mode == FRT_HY_UMMA_Q && ((uintptr_t)a->xsf & 15)) return 1;   // 16-byte loads of the scale factors
  if (a->mode != FRT_HY_UMMA_Q && (((uintptr_t)a->x & 15) || a->ldx % 8)) return 1;   // 16-byte loads of the rows
  Params p = {};
  p.mode = a->mode;
  p.xsf = (const uint8_t*)a->xsf; p.xgs = a->mode == FRT_HY_UMMA_Q && fp4 ? a->xgs : nullptr;
  p.x = (const __nv_bfloat16*)a->x; p.ldx = a->ldx;
  p.nw = (const __nv_bfloat16*)a->norm_w; p.eps = a->eps; p.offset = a->offset;
  p.xn = (__nv_bfloat16*)a->xn; p.ldn = a->ldn;
  p.pqs = (const __nv_bfloat16*)a->pqs;
  p.gs = a->mode != FRT_HY_UMMA_Q && fp4 ? a->gs : nullptr;
  p.R = a->R; p.N = a->N; p.K = a->K;
  p.stages = stages;
  const long long total = (long long)tiles * stages;
  // two blocks per SM; more when a run would otherwise pass a tile or the block's buffers (FRT_HY_UMMA_PER_SM: blocks
  // per SM, for experiments)
  static const int per_sm = getenv("FRT_HY_UMMA_PER_SM") ? atoi(getenv("FRT_HY_UMMA_PER_SM")) : 2;
  long long G = (long long)per_sm * sm_count();
  if (G < tiles) G = tiles;
  const int run = stages < max_run ? stages : max_run;
  if (G * run < total) G = (total + run - 1) / run;
  if (G > total) G = total;
  if (total * G >= (1ll << 31)) return 1;
  p.G = (int)G; p.total = (int)total;
  p.y = a->y; p.ldy = a->ldy; p.epilogue = a->epilogue;
  for (int i = 0; i < 4; ++i) { p.seg_end[i] = a->seg_end[i]; p.seg_scale[i] = a->seg_scale[i]; }
  p.row_scale = (const float*)a->row_scale;
  Partials ws;
  if (!partials(s, (size_t)G * 2 * 128 * 16, tiles + 1, &ws)) return 5;
  p.ws = ws.ws; p.cnt = ws.cnt;
#ifdef FRT_HY_UMMA_PROBE
  if (g_umma_probe && g_umma_probe_left >= G * 16) {
    p.probe = g_umma_probe; g_umma_probe += G * 16; g_umma_probe_left -= G * 16;
  }
#endif
  const int NB = a->R > 8 ? 16 : 8;
  // the blocks of an SM share its shared memory
  const int nmax = (int)((total + G - 1) / G), budget = kSmemSm / (per_sm < 1 ? 1 : per_sm);
  const bool stat = a->mode == FRT_HY_UMMA_NORM || a->mode == FRT_HY_UMMA_SILU;
  if (stat && ((uintptr_t)(a->mode == FRT_HY_UMMA_NORM ? a->norm_w : a->pqs) & 15)) return 1;
  const int bytes = NB == 8 ? layout<FMT, 8>(nmax, stat, budget, &p.L) : layout<FMT, 16>(nmax, stat, budget, &p.L);
  if (!bytes) return 1;
  CUtensorMap tw, tsw = {}, tx = {};
  if (!tensor_map(&tw, CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, a->w, row_bytes, a->N, 128, 128, CU_TENSOR_MAP_SWIZZLE_128B)) return 4;
  if (a->mode == FRT_HY_UMMA_Q &&
      !tensor_map(&tx, CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, a->xq, row_bytes, 16, 128, NB, CU_TENSOR_MAP_SWIZZLE_128B))
    return 4;
  if (fp4 && !tensor_map(&tsw, CU_TENSOR_MAP_DATA_TYPE_UINT64, 8, a->w_sf, (long long)(a->K / 64) * 512, tiles, 256, 1,
                         CU_TENSOR_MAP_SWIZZLE_NONE))
    return 4;
  return rc_of(NB == 8 ? go<FMT, 8>(tw, tsw, tx, p, bytes, s, a->pdl) : go<FMT, 16>(tw, tsw, tx, p, bytes, s, a->pdl));
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

#ifdef FRT_HY_UMMA_PROBE
// the following launches write their blocks' timestamps to buf (words: 16 per block, launch after launch)
extern "C" void frt_hy_umma_probe(unsigned long long* buf, long long words) { g_umma_probe = buf; g_umma_probe_left = words; }
#endif

extern "C" int frt_hy_repack_fp4_umma(const void* w, const void* sf, void* units, void* units_sf, int N, int K,
                                      cudaStream_t s) {
  if (N % 128 || K % 256) return 3;   // the tiled scales cover whole 128-row tiles
  return rc_of(launch_k(repack_umma_kernel, dim3(1024), dim3(256), 0, s, 0, (const uint8_t*)w, (const uint8_t*)sf,
                        (uint8_t*)units, (uint8_t*)units_sf, N, K));
}

extern "C" int frt_hy_rows_umma(const frt_hy_rows_umma_args* a, cudaStream_t s) {
  if (a->format == FRT_HY_NVFP4) return launch<FRT_HY_NVFP4>(a, s);
  if (a->format == FRT_HY_FP8) return launch<FRT_HY_FP8>(a, s);
  return 1;
}

// the interface of frt_hy_rows_fp4 (quantized rows from frt_hy_quant_rows_fp4)
extern "C" int frt_hy_rows_fp4_umma(const frt_hy_rows_fp4_args* a, cudaStream_t s) {
  frt_hy_rows_umma_args u = {};
  u.format = FRT_HY_NVFP4; u.w = a->units; u.w_sf = a->units_sf;
  u.R = a->R; u.N = a->N; u.K = a->K;
  u.mode = FRT_HY_UMMA_Q; u.xq = a->xq; u.xsf = a->xsf; u.xgs = a->xgs;
  u.y = a->y; u.ldy = a->ldy; u.epilogue = a->epilogue;
  for (int i = 0; i < 4; ++i) { u.seg_end[i] = a->seg_end[i]; u.seg_scale[i] = a->seg_scale[i]; }
  u.row_scale = a->row_scale; u.pdl = a->pdl;
  return launch<FRT_HY_NVFP4>(&u, s);
}

// W8A8 with the operand of frt_hy_quant_mx8
extern "C" int frt_hy_rows_mx8_umma(const void* w, const void* xq, const void* xsf, int R, int N, int K, void* y, int ldy,
                                    int epilogue, const int* seg_end, const float* seg_scale, const void* row_scale,
                                    cudaStream_t s, int pdl) {
  frt_hy_rows_umma_args u = {};
  u.format = FRT_HY_FP8; u.w = w;
  u.R = R; u.N = N; u.K = K;
  u.mode = FRT_HY_UMMA_Q; u.xq = xq; u.xsf = xsf;
  u.y = y; u.ldy = ldy; u.epilogue = epilogue;
  for (int i = 0; i < 4; ++i) { u.seg_end[i] = seg_end[i]; u.seg_scale[i] = seg_scale[i]; }
  u.row_scale = row_scale; u.pdl = pdl;
  return launch<FRT_HY_FP8>(&u, s);
}
