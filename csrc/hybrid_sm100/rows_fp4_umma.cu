// SPDX-License-Identifier: Apache-2.0
//
// Rows FP4 GEMM on tcgen05 (SM 10.0): y[R, N] = x[R, K] . W[N, K]^T for R <= 16 rows (decode / verification), W4A4
// (NVFP4 weights and activations, E4M3 per 16, FP32 accumulate) -- the interface and the output arithmetic of
// frt_hy_rows_fp4 (csrc/hybrid_sm120/rows_fp4.cu), whose warp-level block-scaled MMA SM 10.0 does not have.
//
// The weight is read as the checkpoint stores it: TMA boxes of 128 rows x 128 B (256 elements) land in shared memory
// in the 128-byte swizzle and tcgen05.mma (kind::mxf4nvf4, block16) consumes them, four instructions of K = 64 per
// box; no instruction touches a weight byte. Scale factors go through TMEM: the weight's (128 x 4 tiled, 2 KB per box)
// by TMA and tcgen05.cp, the activation's (linear [R][K/16] from frt_hy_quant_rows_fp4) are laid out in shared memory
// by the block's threads once and copied per stage.
//
// A block is one 128-row tile of W over a K range (gridDim.y = kb ranges: a narrow W over a long K is split so that
// every SM streams). Thread 0 issues the weight boxes of S stages in flight, thread 32 the scale copies and the MMAs;
// the four warps read the accumulators. With kb == 1 they write y; else each block leaves its partial sums in a
// workspace and a second kernel adds them in block order (deterministic) and writes y.
#include <cuda.h>

#include <mutex>
#include <unordered_map>

#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/hybrid_sm120.h"
#include "hybrid_sm120/launch.cuh"

namespace frt_hybrid {
namespace {

constexpr int kMaxStages = 16;        // stages of 256 elements per block
constexpr int kStage = 16384 + 2048;  // a weight box and its scale factors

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

struct Params {
  const uint8_t* xsf;     // [R][K/16]
  const float* xgs;       // [R]
  int R, N, K, kb;
  void* y;
  int ldy, epilogue;
  int seg_end[4];
  float seg_scale[4];
  const float* row_scale;
  float* ws;              // kb > 1: partial sums [kb][N][16]
};

__device__ __forceinline__ float wscale(const Params& p, int row) {
  if (p.row_scale) return p.row_scale[row];
  float s = p.seg_scale[3];
#pragma unroll
  for (int i = 2; i >= 0; --i)
    if (row < p.seg_end[i]) s = p.seg_scale[i];
  return s;
}

// y[r][row] from the FP32 accumulator: the values of frt_hy_rows_fp4's epilogue
__device__ __forceinline__ void store(const Params& p, int r, int row, float acc, float ws) {
  const float v = acc * ws * p.xgs[r];
  if (p.epilogue == FRT_HY_EPI_F32) {
    reinterpret_cast<float*>(p.y)[(size_t)r * p.ldy + row] = v;
  } else {
    __nv_bfloat16* y = reinterpret_cast<__nv_bfloat16*>(p.y) + (size_t)r * p.ldy + row;
    if (p.epilogue == FRT_HY_EPI_ADD) *y = __float2bfloat16_rn(__bfloat162float(*y) + round_bf16(v));
    else *y = __float2bfloat16_rn(v);
  }
}

// NB: activation rows of the MMA (8 or 16); S: weight stages in flight
template <int NB, int S>
__global__ void __launch_bounds__(128, 1) rows_fp4_umma_kernel(const __grid_constant__ CUtensorMap tmW,
                                                               const __grid_constant__ CUtensorMap tmSW,
                                                               const __grid_constant__ CUtensorMap tmX, Params p) {
  constexpr int kTm = 16 + 32 * S <= 128 ? 128 : 256;   // accumulators [0, 16), slot s: weight scales, activation scales
  constexpr uint32_t kIdesc = (1u << 7) | (1u << 10) | ((uint32_t)(NB / 8) << 17) | (8u << 24);
  constexpr int kActSt = NB * 128;                       // activation codes of a stage
  extern __shared__ uint8_t raw[];
  uint8_t* base = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(raw) + 1023) & ~uintptr_t(1023));
  uint8_t* sfb_p = base + S * kStage + kMaxStages * kActSt;
  const uint32_t sbase = smem_u32(base), sB = sbase + S * kStage, sSFB = smem_u32(sfb_p);
  const uint32_t bars = sSFB + kMaxStages * 1024 + 256;  // full[S], empty[S], done, activation
  uint32_t* tptr = reinterpret_cast<uint32_t*>(sfb_p + kMaxStages * 1024 + 256 + 8 * (2 * S + 2));
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int tile = blockIdx.x, row0 = tile * 128;
  const int stages_all = p.K / 256, per = stages_all / p.kb;
  const int s_begin = blockIdx.y * per, n = (blockIdx.y == p.kb - 1 ? stages_all : s_begin + per) - s_begin;
  if (threadIdx.x == 0) {
    for (int i = 0; i < 2 * S + 2; ++i) mbar_init(bars + 8 * i, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int it = 0; it < min(n, S); ++it) {              // the first weight stages are on their way before anything else
      const uint32_t st = sbase + it * kStage;
      mbar_expect_tx(bars + 8 * it, kStage);
      tma_2d(st, &tmW, (s_begin + it) * 128, row0, bars + 8 * it);
      tma_2d(st + 16384, &tmSW, (s_begin + it) * 256, tile, bars + 8 * it);
    }
  }
  if (warp == 0) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(smem_u32(tptr)), "r"(kTm));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::);
  }
  pdl_wait();   // the activation is the previous kernel's
  if (threadIdx.x == 0) {
    mbar_expect_tx(bars + 8 * (2 * S + 1), n * kActSt);
    for (int it = 0; it < n; ++it) tma_2d(sB + it * kActSt, &tmX, (s_begin + it) * 128, 0, bars + 8 * (2 * S + 1));
  }
  // the activation's scale factors of this K range, in the layout tcgen05.cp reads: block (64 elements) b of a stage
  // at 256 B * b, row r's four bytes at 16 r (a copy takes 512 B: its rows past 16 are the next block's, not used)
  {
    const int nb16 = p.K / 16;
    for (int i = threadIdx.x; i < n * 4 * NB; i += 128) {
      const int blk = i / NB, r = i % NB;
      const uint32_t w = r < p.R ? *reinterpret_cast<const uint32_t*>(p.xsf + (size_t)r * nb16 + 4 * (4 * s_begin + blk)) : 0u;
      *reinterpret_cast<uint32_t*>(sfb_p + blk * 256 + r * 16) = w;
    }
  }
  __syncthreads();
  const uint32_t t0 = *tptr;
  if (threadIdx.x == 0) {            // producer: the weight stages past the first S
    for (int it = S; it < n; ++it) {
      const int slot = it % S;
      const uint32_t st = sbase + slot * kStage;
      mbar_wait(bars + 8 * (S + slot), (it / S - 1) & 1);
      mbar_expect_tx(bars + 8 * slot, kStage);
      tma_2d(st, &tmW, (s_begin + it) * 128, row0, bars + 8 * slot);
      tma_2d(st + 16384, &tmSW, (s_begin + it) * 256, tile, bars + 8 * slot);
    }
  } else if (threadIdx.x == 32) {    // scale copies and MMAs
    mbar_wait(bars + 8 * (2 * S + 1), 0);
    for (int it = 0; it < n; ++it) {
      const int slot = it % S;
      const uint32_t st = sbase + slot * kStage;
      mbar_wait(bars + 8 * slot, (it / S) & 1);
      const uint32_t tSFA = t0 + 16 + 32 * slot, tSFB = tSFA + 16;
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(tSFA + 4 * b), "l"(desc_rows16(st + 16384 + 512 * b)));
        asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(tSFB + 4 * b), "l"(desc_rows16(sSFB + (it * 4 + b) * 256)));
      }
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const uint64_t da = desc_sw128(st + 32 * b), db = desc_sw128(sB + it * kActSt + 32 * b);
        const uint32_t acc = (it > 0 || b > 0) ? 1u : 0u;
        asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %4, 0;\n"
                     " tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], %1, %2, %3, [%5], [%6], p;\n}\n"
                     ::"r"(t0), "l"(da), "l"(db), "r"(kIdesc), "r"(acc), "r"(tSFA + 4 * b), "r"(tSFB + 4 * b));
      }
      asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(bars + 8 * (S + slot)) : "memory");
    }
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(bars + 8 * 2 * S) : "memory");
  }
  mbar_wait(bars + 8 * 2 * S, 0);    // every MMA of this block is done
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  uint32_t d[NB];
  const uint32_t ta = t0 + ((uint32_t)(warp * 32) << 16);
  if constexpr (NB == 8) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]) : "r"(ta));
  } else {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]), "=r"(d[8]),
                   "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15])
                 : "r"(ta));
  }
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
  const int row = row0 + warp * 32 + lane;
  if (row < p.N) {
    if (p.kb == 1) {
      const float ws = wscale(p, row);
#pragma unroll
      for (int r = 0; r < NB; ++r)
        if (r < p.R) store(p, r, row, __uint_as_float(d[r]), ws);
    } else {
      float* o = p.ws + ((size_t)blockIdx.y * p.N + row) * 16;
#pragma unroll
      for (int r = 0; r < NB; ++r)
        if (r < p.R) o[r] = __uint_as_float(d[r]);
    }
  }
  __syncthreads();
  if (warp == 0) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(t0), "r"(kTm));
}

// kb > 1: the blocks' partial sums added in block order, then the epilogue
__global__ void __launch_bounds__(128) rows_fp4_umma_sum_kernel(Params p) {
  pdl_wait_only();
  const int row = blockIdx.x * 128 + threadIdx.x;
  if (row >= p.N) return;
  const float ws = wscale(p, row);
  for (int r = 0; r < p.R; ++r) {
    float acc = p.ws[(size_t)row * 16 + r];
    for (int k = 1; k < p.kb; ++k) acc += p.ws[((size_t)k * p.N + row) * 16 + r];
    store(p, r, row, acc, ws);
  }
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

// partial sums of a K-split call: one buffer per stream (calls of a stream are serialized; two streams never share)
float* partials(cudaStream_t s, size_t floats) {
  static std::mutex mu;
  static std::unordered_map<cudaStream_t, std::pair<float*, size_t>> pool;
  std::lock_guard<std::mutex> g(mu);
  auto& e = pool[s];
  if (e.second < floats) {   // an older buffer stays allocated: a captured graph may hold its address
    float* p = nullptr;
    if (cudaMalloc(&p, floats * sizeof(float)) != cudaSuccess) return nullptr;
    e = {p, floats};
  }
  return e.first;
}

template <int NB, int S>
cudaError_t go(const CUtensorMap& tw, const CUtensorMap& tsw, const CUtensorMap& tx, const Params& p, cudaStream_t s, int pdl) {
  static const bool ok = cudaFuncSetAttribute(rows_fp4_umma_kernel<NB, S>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                              232448) == cudaSuccess;
  if (!ok) return cudaErrorInvalidValue;
  const size_t smem = S * kStage + kMaxStages * NB * 128 + kMaxStages * 1024 + 256 + 8 * (2 * S + 2) + 16 + 1024;
  return launch_k(rows_fp4_umma_kernel<NB, S>, dim3(p.N / 128, p.kb), dim3(128), smem, s, pdl, tw, tsw, tx, p);
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

extern "C" int frt_hy_repack_fp4_umma(const void* w, const void* sf, void* units, void* units_sf, int N, int K,
                                      cudaStream_t s) {
  if (N % 128 || K % 256) return 3;   // the tiled scales cover whole 128-row tiles
  return rc_of(launch_k(repack_umma_kernel, dim3(1024), dim3(256), 0, s, 0, (const uint8_t*)w, (const uint8_t*)sf,
                        (uint8_t*)units, (uint8_t*)units_sf, N, K));
}

extern "C" int frt_hy_rows_fp4_umma(const frt_hy_rows_fp4_args* a, cudaStream_t s) {
  if (a->R < 1 || a->R > 16 || a->N % 128 || a->K % 256) return 1;
  const int tiles = a->N / 128, stages = a->K / 256;
  // K ranges per tile: at most 16 stages per block, and a narrow weight over a long K is split until ~1.3 blocks per SM
  static const int sms = [] { int d = 0, n = 0; cudaGetDevice(&d); cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d);
                              return n; }();
  int kb = (stages + kMaxStages - 1) / kMaxStages;
  while (tiles * kb < sms * 5 / 4 && stages / (kb + 1) >= 4) ++kb;
  if (stages / kb + stages % kb > kMaxStages) return 1;
  Params p = {(const uint8_t*)a->xsf, a->xgs, a->R, a->N, a->K, kb, a->y, a->ldy, a->epilogue, {}, {},
              (const float*)a->row_scale, nullptr};
  for (int i = 0; i < 4; ++i) { p.seg_end[i] = a->seg_end[i]; p.seg_scale[i] = a->seg_scale[i]; }
  if (kb > 1 && !(p.ws = partials(s, (size_t)kb * a->N * 16))) return 5;
  const int NB = a->R > 8 ? 16 : 8;
  CUtensorMap tw, tsw, tx;
  if (!tensor_map(&tw, CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, a->units, a->K / 2, a->N, 128, 128, CU_TENSOR_MAP_SWIZZLE_128B) ||
      !tensor_map(&tsw, CU_TENSOR_MAP_DATA_TYPE_UINT64, 8, a->units_sf, (long long)(a->K / 64) * 512, tiles, 256, 1,
                  CU_TENSOR_MAP_SWIZZLE_NONE) ||
      !tensor_map(&tx, CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, a->xq, a->K / 2, 16, 128, NB, CU_TENSOR_MAP_SWIZZLE_128B))
    return 4;
  cudaError_t e = NB == 8 ? go<8, 4>(tw, tsw, tx, p, s, a->pdl) : go<16, 3>(tw, tsw, tx, p, s, a->pdl);
  if (e == cudaSuccess && kb > 1)
    e = launch_k(rows_fp4_umma_sum_kernel, dim3(tiles), dim3(128), 0, s, 1, p);
  return rc_of(e);
}
