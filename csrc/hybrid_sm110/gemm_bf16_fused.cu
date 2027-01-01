// SPDX-License-Identifier: Apache-2.0
//
// BF16 GEMM with a per-column BF16 bias whose epilogue takes the vision tower's next elementwise step (tcgen05 cards):
// v[M, N] = bf16(x[M, K] . w[N, K]^T + bias), torch.addmm's values (as frt_hy_gemm_bf16_bias), then
//
//   frt_hy_gemm_bf16_bias_gelu   y = bf16(gelu_tanh(v))              torch's gelu(approximate="tanh") of the BF16 v
//   frt_hy_gemm_bf16_bias_res    y = bf16(c + v)                     the residual add, in place (c = y) or not
//   frt_hy_gemm_bf16_bias_rope   q / k columns: frt_hy_rope2d_qk_rows of v
//   frt_hy_gemm_bf16_bias_tile   v itself (frt_hy_gemm_bf16_bias with a choice of tiles)
//
// every rounding of the separate kernels kept (v is rounded to BF16 before the step), so the outputs are theirs bit for
// bit, without v's round trip through DRAM and without the step's launch.
//
// The epilogue is gemm_bias_rope.cu's: a CTA's FP32 accumulators are read 32 columns at a time (one TMEM lane = one
// output row per thread) and each warp stages its 32 rows in shared memory, so that memory is read and written along
// rows. For the RoPE form the q / k weight rows (and bias) are permuted as there (hybrid_sm110.bias_rope_perm), and
// every value is written at its unpermuted column.
#ifndef CUTLASS_ENABLE_GDC_FOR_SM100
#define CUTLASS_ENABLE_GDC_FOR_SM100 1
#endif
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "cutlass/cutlass.h"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/detail.hpp"
#include "cutlass/epilogue/dispatch_policy.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"
#include "cute/tensor.hpp"

#include "hybrid_sm120/common.cuh"

#include "hybrid_sm120/launch.cuh"

namespace frt_hybrid {
namespace bf16_fused {

using namespace cute;
using BF = cutlass::bfloat16_t;

enum Mode { GELU = 0, RES = 1, ROPE = 2, BIAS = 3 };

struct EpiParams {
  const __nv_bfloat16* bias = nullptr;   // [N] (ROPE: permuted as the weight rows)
  __nv_bfloat16* y = nullptr;            // [M, ldy]
  int ldy = 0;
  const __nv_bfloat16* c = nullptr;      // RES: [M, ldc]
  int ldc = 0;
  const float* cs = nullptr;             // ROPE: [M, D/2]
  const float* sn = nullptr;
  int n_rope = 0;                        // ROPE: permuted q / k columns [0, n_rope); the rest as they are
  int D = 0;
};

// two FP32 values rounded to nearest BF16, packed (lo in the low half)
__device__ __forceinline__ uint32_t cvt2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
// BF16 x 2 add / subtract, rounded once: the FP32 operation rounded to BF16 (frt_hy_bf16_addsub_mismatches)
__device__ __forceinline__ uint32_t hadd2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("add.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ uint32_t hsub2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("sub.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}

// PyTorch's gelu(approximate="tanh") of a BF16 value in FP32 (frt_hy_gelu_bf16_values: every BF16 input)
__device__ __forceinline__ float gelu_tanh(float x) {
  constexpr float kBeta = float(1.41421356237309504880 * 1.12837916709551257390 * 0.5);   // sqrt(2) (2 / sqrt(pi)) / 2
  constexpr float kKappa = 0.044715f;
  const float x_cube = x * x * x;
  const float inner = kBeta * (x + kKappa * x_cube);
  return 0.5f * x * (1.f + tanhf(inner));
}

template <int NT, int MODE>
class Epilogue {
 public:
  using EpilogueTile = Shape<_128, _32>;
  using ElementC = BF;
  using ElementD = BF;
  using StrideC = cute::Stride<int64_t, _1, int64_t>;
  using StrideD = StrideC;
  using CopyOpT2R = SM100_TMEM_LOAD_32dp32b32x;
  using ThreadEpilogueOp = void;
  static constexpr int ThreadCount = 128;
  static constexpr uint32_t TmaTransactionBytes = 0;
  static constexpr int kChunks = NT / 32;           // 32-column accumulator chunks per tile
  static constexpr int kRoundChunks = kChunks / 2;  // chunks staged per store round (half a tile)
  static constexpr int kPitch = kRoundChunks * 64 + 16;   // bytes per staged row (conflict-free 16-byte writes)
  static constexpr int kMaxHalf = MODE == ROPE ? 40 : 4;  // D / 2
  static_assert(kRoundChunks * 2 == kChunks && kRoundChunks <= 4, "a store round: at most one 8-byte group per lane");
  struct SharedStorage {   // per epilogue warp: its 32 rows' staged values, cos / sin rows, the tile's bias
    alignas(16) uint8_t stage[4][32 * kPitch];
    alignas(16) float cs[4][32 * kMaxHalf];
    alignas(16) float sn[4][32 * kMaxHalf];
    alignas(16) float bias[4][NT];
  };
  using Arguments = EpiParams;
  using Params = EpiParams;

  template <class ProblemShape>
  static constexpr Params to_underlying_arguments(ProblemShape const&, Arguments const& args, void*) {
    return args;
  }
  template <class ProblemShape>
  static size_t get_workspace_size(ProblemShape const&, Arguments const&) {
    return 0;
  }
  template <class ProblemShape>
  static cutlass::Status initialize_workspace(ProblemShape const&, Arguments const&, void*, cudaStream_t,
                                              cutlass::CudaHostAdapter* = nullptr) {
    return cutlass::Status::kSuccess;
  }
  template <class ProblemShape>
  static bool can_implement(ProblemShape const&, Arguments const& a) {
    return a.bias && a.y && (MODE != RES || a.c) && (MODE != ROPE || (a.cs && a.sn && a.D / 2 <= kMaxHalf));
  }

  CUTLASS_DEVICE Epilogue(Params const& params, SharedStorage&) : params(params) {}

  template <bool ReuseTmem = false, class LoadPipeline, class LoadPipelineState, class AccumulatorPipeline,
            class AccumulatorPipelineState, class ProblemShapeMNKL, class TileShapeMNK, class TileCoordMNKL,
            class AccEngine, class AccLayout>
  CUTLASS_DEVICE auto operator()(LoadPipeline, LoadPipelineState load_pipe_consumer_state,
                                 AccumulatorPipeline acc_pipeline, AccumulatorPipelineState acc_pipe_consumer_state,
                                 ProblemShapeMNKL problem_shape_mnkl, TileShapeMNK, TileCoordMNKL cta_coord_mnkl,
                                 cute::Tensor<AccEngine, AccLayout> const& accumulators, SharedStorage& smem) {
    static_assert(is_tmem<AccEngine>::value, "accumulators in TMEM");
    static_assert(!ReuseTmem, "double-buffered accumulators");
    const int M = get<0>(problem_shape_mnkl), N = get<1>(problem_shape_mnkl);
    Tensor tAcc = accumulators(make_coord(_, _), _0{}, _0{});            // (CTA_M, CTA_N) = (128, NT)
    Tensor tAcc_g = flat_divide(tAcc, Shape<_128, _32>{});              // (128, 32, 1, NT / 32)
    Tensor cAcc_g = flat_divide(make_identity_tensor(shape(tAcc)), Shape<_128, _32>{});
    auto tiled_t2r = make_tmem_copy(SM100_TMEM_LOAD_32dp32b32x{}, tAcc_g(_, _, _0{}, _0{}));
    auto thr_t2r = tiled_t2r.get_slice(threadIdx.x % 128);
    Tensor tTR_tAcc = thr_t2r.partition_S(tAcc_g);
    Tensor tTR_cAcc = thr_t2r.partition_D(cAcc_g);
    Tensor rA0 = make_tensor<float>(shape(tTR_cAcc(_, _, _, _0{}, 0)));   // chunk c in rA{c % 2}: the next
    Tensor rA1 = make_tensor<float>(shape(tTR_cAcc(_, _, _, _0{}, 0)));   // chunk loads while c is computed
    const int rl = get<0>(tTR_cAcc(0));                 // TMEM lane = tile row: warp rl / 32, lane rl % 32
    const int w = rl >> 5, lane = rl & 31;
    const int row0 = get<0>(cta_coord_mnkl) * 128 + w * 32;
    const int ct0 = get<1>(cta_coord_mnkl) * NT;
    const int rows = min(32, M - row0);
    const int hh = MODE == ROPE ? params.D / 2 : 4;
    const int n_rope = MODE == ROPE ? params.n_rope : 0;
    uint8_t* stg = smem.stage[w];
    float* bs = smem.bias[w];
    const float* csw = smem.cs[w] + lane * hh;
    const float* snw = smem.sn[w] + lane * hh;
    for (int i = lane; i < NT / 8; i += 32) {   // the tile's bias as FP32
      const int col = ct0 + 8 * i;
      const uint4 b = col < N ? __ldg(reinterpret_cast<const uint4*>(params.bias + col)) : make_uint4(0, 0, 0, 0);
      float4* d = reinterpret_cast<float4*>(bs + 8 * i);
      d[0] = make_float4(bf16lo(b.x), bf16hi(b.x), bf16lo(b.y), bf16hi(b.y));
      d[1] = make_float4(bf16lo(b.z), bf16hi(b.z), bf16lo(b.w), bf16hi(b.w));
    }
    if constexpr (MODE == ROPE) {
      if (ct0 < n_rope && row0 < M) {   // the warp's rows of cos / sin (contiguous in memory)
        const int n4 = rows * hh / 4;
        const float4* c4 = reinterpret_cast<const float4*>(params.cs + (size_t)row0 * hh);
        const float4* s4 = reinterpret_cast<const float4*>(params.sn + (size_t)row0 * hh);
        for (int i = lane; i < n4; i += 32) {
          reinterpret_cast<float4*>(smem.cs[w])[i] = __ldg(c4 + i);
          reinterpret_cast<float4*>(smem.sn[w])[i] = __ldg(s4 + i);
        }
      }
    }
    __syncwarp();
    copy(tiled_t2r, tTR_tAcc(_, _, _, _0{}, 0), rA0);
    CUTLASS_PRAGMA_UNROLL
    for (int c = 0; c < kChunks; ++c) {
      cutlass::arch::fence_view_async_tmem_load();   // chunk c is in registers
      auto& cur = (c & 1) ? rA1 : rA0;
      auto& nxt = (c & 1) ? rA0 : rA1;
      if (c + 1 < kChunks) copy(tiled_t2r, tTR_tAcc(_, _, _, _0{}, c + 1), nxt);
      if (c == kChunks - 1) {   // the accumulator buffer goes back to the MMA
        acc_pipeline.consumer_release(acc_pipe_consumer_state);
        ++acc_pipe_consumer_state;
      }
      if constexpr (MODE == RES) {
        if (c % kRoundChunks == 0) {   // this round's columns of c, along rows into the staging rows
          const int c0 = ct0 + 32 * c;
          const int groups = max(0, min(32 * kRoundChunks, N - c0)) / 4;
          if (lane < groups) {
            const __nv_bfloat16* cl = params.c + (size_t)row0 * params.ldc + c0 + 4 * lane;
            uint8_t* sl = stg + lane * 8;
            int rr = 0;
            for (; rr + 4 <= rows; rr += 4) {
              uint2 v[4];
              CUTLASS_PRAGMA_UNROLL
              for (int k = 0; k < 4; ++k) v[k] = *reinterpret_cast<const uint2*>(cl + (size_t)(rr + k) * params.ldc);
              CUTLASS_PRAGMA_UNROLL
              for (int k = 0; k < 4; ++k) *reinterpret_cast<uint2*>(sl + (rr + k) * kPitch) = v[k];
            }
            for (; rr < rows; ++rr)
              *reinterpret_cast<uint2*>(sl + rr * kPitch) =
                  *reinterpret_cast<const uint2*>(cl + (size_t)rr * params.ldc);
          }
          __syncwarp();
        }
      }
      const int col0 = ct0 + 32 * c;
      const float* bc = bs + 32 * c;
      uint4* sp = reinterpret_cast<uint4*>(stg + lane * kPitch + (c % kRoundChunks) * 64);
      uint32_t o[16];   // v = bf16(acc + bias)
      CUTLASS_PRAGMA_UNROLL
      for (int q = 0; q < 8; ++q) {
        const float4 b = *reinterpret_cast<const float4*>(bc + 4 * q);
        o[2 * q] = cvt2(cur(4 * q) + b.x, cur(4 * q + 1) + b.y);
        o[2 * q + 1] = cvt2(cur(4 * q + 2) + b.z, cur(4 * q + 3) + b.w);
      }
      if constexpr (MODE == GELU) {
        CUTLASS_PRAGMA_UNROLL
        for (int k = 0; k < 16; ++k) o[k] = cvt2(gelu_tanh(bf16lo(o[k])), gelu_tanh(bf16hi(o[k])));
      } else if constexpr (MODE == RES) {
        CUTLASS_PRAGMA_UNROLL
        for (int q = 0; q < 4; ++q) {
          const uint4 cv = sp[q];
          o[4 * q] = hadd2(cv.x, o[4 * q]); o[4 * q + 1] = hadd2(cv.y, o[4 * q + 1]);
          o[4 * q + 2] = hadd2(cv.z, o[4 * q + 2]); o[4 * q + 3] = hadd2(cv.w, o[4 * q + 3]);
        }
      } else if (MODE == ROPE && col0 < n_rope) {
        // v(0..15): first halves of pairs g0..g0+15, v(16..31): their second halves; 4 pairs at a time (D/2 % 4 == 0:
        // a group of 4 never straddles two heads)
        int j = (col0 / 2) % hh;
        CUTLASS_PRAGMA_UNROLL
        for (int q = 0; q < 4; ++q) {
          const float4 c4 = *reinterpret_cast<const float4*>(csw + j);
          const float4 s4 = *reinterpret_cast<const float4*>(snw + j);
          const float cv[4] = {c4.x, c4.y, c4.z, c4.w}, sv[4] = {s4.x, s4.y, s4.z, s4.w};
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < 4; i += 2) {
            const int e = (4 * q + i) / 2;
            const float x1a = bf16lo(o[e]), x1b = bf16hi(o[e]), x2a = bf16lo(o[8 + e]), x2b = bf16hi(o[8 + e]);
            const uint32_t P1 = cvt2(__fmul_rn(x1a, cv[i]), __fmul_rn(x1b, cv[i + 1]));
            const uint32_t P2 = cvt2(__fmul_rn(x2a, sv[i]), __fmul_rn(x2b, sv[i + 1]));
            const uint32_t P3 = cvt2(__fmul_rn(x2a, cv[i]), __fmul_rn(x2b, cv[i + 1]));
            const uint32_t P4 = cvt2(__fmul_rn(x1a, sv[i]), __fmul_rn(x1b, sv[i + 1]));
            o[e] = hsub2(P1, P2);
            o[8 + e] = hadd2(P3, P4);
          }
          j += 4;
          if (j >= hh) j -= hh;
        }
      }
      CUTLASS_PRAGMA_UNROLL
      for (int q = 0; q < 4; ++q) sp[q] = make_uint4(o[4 * q], o[4 * q + 1], o[4 * q + 2], o[4 * q + 3]);
      if (c % kRoundChunks != kRoundChunks - 1) continue;
      __syncwarp();
      // store round: 8-byte groups (4 output columns) of this round's columns, one per lane; a group's destination
      // column is the same in every row
      const int c0 = ct0 + 32 * (c + 1 - kRoundChunks);
      const int groups = max(0, min(32 * kRoundChunks, N - c0)) / 4;
      int dst = -1;
      if (lane < groups) {
        const int p = 4 * lane;
        if (c0 + 32 * (p / 32) >= n_rope) {
          dst = c0 + p;
        } else {
          const int g = (c0 + 32 * (p / 32)) / 2 + p % 16, t = (p % 32) / 16;
          const int head = g / hh;
          dst = head * params.D + t * hh + (g - head * hh);
        }
      }
      if (dst >= 0) {
        const uint8_t* sl = stg + lane * 8;
        __nv_bfloat16* yl = params.y + (size_t)row0 * params.ldy + dst;
        int rr = 0;
        for (; rr + 4 <= rows; rr += 4) {
          uint2 v[4];
          CUTLASS_PRAGMA_UNROLL
          for (int k = 0; k < 4; ++k) v[k] = *reinterpret_cast<const uint2*>(sl + (rr + k) * kPitch);
          CUTLASS_PRAGMA_UNROLL
          for (int k = 0; k < 4; ++k) *reinterpret_cast<uint2*>(yl + (size_t)(rr + k) * params.ldy) = v[k];
        }
        for (; rr < rows; ++rr)
          *reinterpret_cast<uint2*>(yl + (size_t)rr * params.ldy) = *reinterpret_cast<const uint2*>(sl + rr * kPitch);
      }
      __syncwarp();
    }
    return cute::make_tuple(acc_pipe_consumer_state, load_pipe_consumer_state);
  }

 private:
  Params const& params;
};

template <int NT, int MODE>
struct Cfg {
  using MmaTile = Shape<_256, Int<NT>, _64>;
  using ClusterShape = Shape<_2, _1, _1>;
  using Epi = cutlass::epilogue::collective::detail::Sm100TmaWarpSpecializedAdapter<Epilogue<NT, MODE>>;
  using Main = typename cutlass::gemm::collective::CollectiveBuilder<
      cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, BF, cutlass::layout::RowMajor, 8, BF,
      cutlass::layout::ColumnMajor, 8, float, MmaTile, ClusterShape,
      cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
          sizeof(typename Epilogue<NT, MODE>::SharedStorage))>,
      cutlass::gemm::KernelTmaWarpSpecialized2SmSm100>::CollectiveOp;
  using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, Main, Epi, void>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
};

int sm_count() {
  static int n = 0;
  if (!n) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
  }
  return n;
}

template <int NT, int MODE>
int run(const void* x, const void* w, const EpiParams& ep, int M, int N, int K, cudaStream_t s, int pdl) {
  using Gemm = typename Cfg<NT, MODE>::Gemm;
  using K_ = typename Gemm::GemmKernel;
  auto sA = cutlass::make_cute_packed_stride(typename K_::StrideA{}, {M, K, 1});
  auto sB = cutlass::make_cute_packed_stride(typename K_::StrideB{}, {N, K, 1});
  typename Gemm::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm, {M, N, K, 1}, {(BF const*)x, sA, (BF const*)w, sB}, ep};
  args.hw_info.sm_count = sm_count();
  Gemm g;
  cutlass::Status st = g.can_implement(args);
  if (st != cutlass::Status::kSuccess) return 0x100 | (int)st;
  if (Gemm::get_workspace_size(args) != 0) return 2;
  st = g.initialize(args, nullptr, s);
  frt_hybrid::clear_params_padding(g);   // (a captured launch's parameters are compared byte for byte: launch.cuh)
  if (st != cutlass::Status::kSuccess) return 0x200 | (int)st;
  st = g.run(s, nullptr, pdl != 0);
  return st == cutlass::Status::kSuccess ? 0 : (0x300 | (int)st);
}

template <int MODE>
int pick(int tile_n, const void* x, const void* w, const EpiParams& ep, int M, int N, int K, cudaStream_t s, int pdl) {
  switch (tile_n) {
    case 128: return run<128, MODE>(x, w, ep, M, N, K, s, pdl);
    case 0:
    case 192: return run<192, MODE>(x, w, ep, M, N, K, s, pdl);
    case 256: return run<256, MODE>(x, w, ep, M, N, K, s, pdl);
  }
  return 3;
}

bool bad(const void* x, const void* w, const void* bias, const void* y, int ldy, int M, int N, int K) {
  return M <= 0 || N < 8 || N % 8 || K < 8 || K % 8 || ldy % 8 || ldy < N ||
         (((uintptr_t)x | (uintptr_t)w | (uintptr_t)bias | (uintptr_t)y) & 15);
}

__global__ void gelu_values_kernel(__nv_bfloat16* out) {
  const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
  out[b] = __float2bfloat16_rn(gelu_tanh(__uint_as_float(b << 16)));
}

}  // namespace bf16_fused
}  // namespace frt_hybrid

// x [M, K], w [N, K] (contiguous rows), bias [N], y [M, ldy]: BF16, 16-byte aligned; N, K, ldy multiples of 8. tile_n:
// columns of a tile, 128, 192 (0) or 256: the same values. Return 0 or a nonzero status.
extern "C" int frt_hy_gemm_bf16_bias_gelu(const void* x, const void* w, const void* bias, void* y, int ldy, int M, int N,
                                          int K, int tile_n, cudaStream_t s, int pdl) {
  using namespace frt_hybrid::bf16_fused;
  if (bad(x, w, bias, y, ldy, M, N, K)) return 1;
  EpiParams ep;
  ep.bias = (const __nv_bfloat16*)bias; ep.y = (__nv_bfloat16*)y; ep.ldy = ldy;
  return pick<GELU>(tile_n, x, w, ep, M, N, K, s, pdl);
}

extern "C" int frt_hy_gemm_bf16_bias_tile(const void* x, const void* w, const void* bias, void* y, int ldy, int M, int N,
                                          int K, int tile_n, cudaStream_t s, int pdl) {
  using namespace frt_hybrid::bf16_fused;
  if (bad(x, w, bias, y, ldy, M, N, K)) return 1;
  EpiParams ep;
  ep.bias = (const __nv_bfloat16*)bias; ep.y = (__nv_bfloat16*)y; ep.ldy = ldy;
  return pick<BIAS>(tile_n, x, w, ep, M, N, K, s, pdl);
}

// c [M, ldc]: the residual rows (y itself: in place)
extern "C" int frt_hy_gemm_bf16_bias_res(const void* x, const void* w, const void* bias, const void* c, int ldc, void* y,
                                         int ldy, int M, int N, int K, int tile_n, cudaStream_t s, int pdl) {
  using namespace frt_hybrid::bf16_fused;
  if (bad(x, w, bias, y, ldy, M, N, K) || !c || ldc % 8 || ldc < N || ((uintptr_t)c & 15)) return 1;
  EpiParams ep;
  ep.bias = (const __nv_bfloat16*)bias; ep.y = (__nv_bfloat16*)y; ep.ldy = ldy;
  ep.c = (const __nv_bfloat16*)c; ep.ldc = ldc;
  return pick<RES>(tile_n, x, w, ep, M, N, K, s, pdl);
}

// w / bias: the first n_rope rows permuted (hybrid_sm110.bias_rope_perm); cs / sn [M, D / 2] FP32. N, n_rope multiples
// of 32, D of 8 (at most 80)
extern "C" int frt_hy_gemm_bf16_bias_rope(const void* x, const void* w, const void* bias, const float* cs, const float* sn,
                                          void* y, int ldy, int M, int N, int K, int n_rope, int D, int tile_n,
                                          cudaStream_t s, int pdl) {
  using namespace frt_hybrid::bf16_fused;
  if (bad(x, w, bias, y, ldy, M, N, K) || N % 32 || n_rope < 0 || n_rope % 32 || n_rope > N || D < 8 || D % 8 ||
      (((uintptr_t)cs | (uintptr_t)sn) & 15))
    return 1;
  EpiParams ep;
  ep.bias = (const __nv_bfloat16*)bias; ep.y = (__nv_bfloat16*)y; ep.ldy = ldy;
  ep.cs = cs; ep.sn = sn; ep.n_rope = n_rope; ep.D = D;
  return pick<ROPE>(tile_n, x, w, ep, M, N, K, s, pdl);
}

// out: BF16 [65536], the GELU of frt_hy_gemm_bf16_bias_gelu for every BF16 bit pattern
extern "C" int frt_hy_gelu_bf16_values(void* out, cudaStream_t s) {
  frt_hybrid::bf16_fused::gelu_values_kernel<<<256, 256, 0, s>>>((__nv_bfloat16*)out);
  return (int)cudaGetLastError();
}
