// SPDX-License-Identifier: Apache-2.0
//
// The vision tower's qkv projection with its 2D RoPE in the epilogue (Thor): MXFP8 x MXFP8 GEMM (frt_hy_lt_gemm's
// operands) with, per row r and output column n,
//   v = bf16(acc + bias[n])                                          (cuBLASLt's bias epilogue at alpha = 1)
// and on the q / k columns, for each head's pair (j, j + D/2) with c = cs[r, j], s = sn[r, j]:
//   y[j]       = bf16(bf16(v[j] * c) - bf16(v[j + D/2] * s))
//   y[j + D/2] = bf16(bf16(v[j + D/2] * c) + bf16(v[j] * s))         (frt_hy_rope2d_qk_rows' values)
// bit for bit, without the BF16 q / k (2/3 of the 22 MB output at 3192 rows) being read back and rewritten.
//
// The q / k weight rows (and bias) come permuted so that every 32 accumulator columns hold 16 whole pairs: permuted
// column p = 32 * (g / 16) + 16 * t + g % 16 for pair g = head * D/2 + j (q heads, then k heads) and half t (0: j,
// 1: j + D/2); the v columns follow unpermuted. Each output keeps its dot product and k order, so the permutation
// moves columns only; the epilogue writes every value at its unpermuted column.
//
// CUTLASS 4.4.2's SM100 block-scaled GEMM (2-SM 256 x NT tiles, double-buffered TMEM accumulators, persistent) with
// an epilogue that reads a CTA's accumulators 32 columns at a time (one TMEM lane = one output row per thread) and
// stages each warp's 32 rows in shared memory, so that cos / sin come in and the outputs go out along rows (a store
// from 32 rows at once costs as many L1 wavefronts as rows: 311 vs 160 us for GEMM + RoPE kernel at 3192 rows).
#ifndef CUTLASS_ENABLE_GDC_FOR_SM100
#define CUTLASS_ENABLE_GDC_FOR_SM100 1   // programmatic dependent launch (griddepcontrol) in the CUTLASS kernel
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
namespace bias_rope {

using namespace cute;

struct EpiParams {
  const __nv_bfloat16* bias = nullptr;   // [N], permuted as the weight rows
  const float* cs = nullptr;             // [M, D/2]
  const float* sn = nullptr;             // [M, D/2]
  __nv_bfloat16* y = nullptr;            // [M, ldy], unpermuted columns
  int ldy = 0;
  int n_rope = 0;                        // permuted q / k columns [0, n_rope); [n_rope, N): v, as they are
  int D = 0;                             // head dim
};

// two FP32 values rounded to nearest BF16, packed (lo in the low half)
__device__ __forceinline__ uint32_t cvt2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
// BF16 x 2 add / subtract, rounded once: for BF16 operands the same as the FP32 operation followed by rounding to
// BF16 (the FP32 result is exact unless the exponents are more than 16 apart, and then both give the larger
// operand); frt_hy_bf16_addsub_mismatches checks all 2^32 operand pairs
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

template <int NT, bool ACC = false>   // ACC: y = bf16((acc + y) + bias) in place (no RoPE)
class BiasRopeEpilogue {
 public:
  using EpilogueTile = Shape<_128, _32>;
  using ElementC = cutlass::bfloat16_t;
  using ElementD = cutlass::bfloat16_t;
  using StrideC = cute::Stride<int64_t, _1, int64_t>;
  using StrideD = StrideC;
  using CopyOpT2R = SM100_TMEM_LOAD_32dp32b32x;
  using ThreadEpilogueOp = void;
  static constexpr int ThreadCount = 128;
  static constexpr uint32_t TmaTransactionBytes = 0;
  static constexpr int kChunks = NT / 32;          // 32-column accumulator chunks per tile
  static constexpr int kRoundChunks = kChunks / 2;  // chunks staged per store round (half a tile)
  static constexpr int kPitch = kRoundChunks * 64 + 16;   // bytes per staged row (conflict-free 16-byte writes)
  static constexpr int kMaxHalf = ACC ? 4 : 40;     // D / 2
  struct SharedStorage {   // per epilogue warp: its 32 rows' staged outputs, cos / sin rows, the tile's bias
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
  static bool can_implement(ProblemShape const&, Arguments const& args) {
    return args.bias && args.y && (args.n_rope == 0 || (args.cs && args.sn)) && args.D / 2 <= kMaxHalf;
  }

  CUTLASS_DEVICE BiasRopeEpilogue(Params const& params, SharedStorage&) : params(params) {}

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
    const int hh = params.D / 2;
    uint8_t* stg = smem.stage[w];
    float* bs = smem.bias[w];
    const float* csw = smem.cs[w] + lane * hh;
    const float* snw = smem.sn[w] + lane * hh;
    // the tile's bias (as FP32) and, on a tile with q / k columns, the warp's 32 rows of cos / sin (contiguous in
    // memory), coalesced into shared memory
    for (int i = lane; i < NT / 8; i += 32) {
      const int col = ct0 + 8 * i;
      const uint4 b = col < N ? __ldg(reinterpret_cast<const uint4*>(params.bias + col)) : make_uint4(0, 0, 0, 0);
      float4* d = reinterpret_cast<float4*>(bs + 8 * i);
      d[0] = make_float4(bf16lo(b.x), bf16hi(b.x), bf16lo(b.y), bf16hi(b.y));
      d[1] = make_float4(bf16lo(b.z), bf16hi(b.z), bf16lo(b.w), bf16hi(b.w));
    }
    if (ct0 < params.n_rope && row0 < M) {
      const int n4 = min(32, M - row0) * hh / 4;
      const float4* c4 = reinterpret_cast<const float4*>(params.cs + (size_t)row0 * hh);
      const float4* s4 = reinterpret_cast<const float4*>(params.sn + (size_t)row0 * hh);
      for (int i = lane; i < n4; i += 32) {
        reinterpret_cast<float4*>(smem.cs[w])[i] = __ldg(c4 + i);
        reinterpret_cast<float4*>(smem.sn[w])[i] = __ldg(s4 + i);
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
      if constexpr (ACC) {
        if (c % kRoundChunks == 0) {   // this round's columns of y, along rows into the staging rows
          const int c0 = ct0 + 32 * c;
          const int groups = max(0, min(32 * kRoundChunks, N - c0)) / 4;
          const int rows = min(32, M - row0);
          if (lane < groups) {
            const __nv_bfloat16* yl = params.y + (size_t)row0 * params.ldy + c0 + 4 * lane;
            uint8_t* sl = stg + lane * 8;
            int rr = 0;
            for (; rr + 4 <= rows; rr += 4) {
              uint2 v[4];
              CUTLASS_PRAGMA_UNROLL
              for (int k = 0; k < 4; ++k) v[k] = *reinterpret_cast<const uint2*>(yl + (size_t)(rr + k) * params.ldy);
              CUTLASS_PRAGMA_UNROLL
              for (int k = 0; k < 4; ++k) *reinterpret_cast<uint2*>(sl + (rr + k) * kPitch) = v[k];
            }
            for (; rr < rows; ++rr)
              *reinterpret_cast<uint2*>(sl + rr * kPitch) =
                  *reinterpret_cast<const uint2*>(yl + (size_t)rr * params.ldy);
          }
          __syncwarp();
        }
      }
      const int col0 = ct0 + 32 * c;
      const float* bc = bs + 32 * c;
      uint32_t o[16];   // staged in the permuted order: (first halves of 16 pairs, their second halves)
      if (col0 < params.n_rope) {
        // cur(0..15): first halves of pairs g0..g0+15, cur(16..31): their second halves; 4 pairs at a time (D/2 % 4
        // == 0: a group of 4 never straddles two heads)
        int j = (col0 / 2) % hh;
        CUTLASS_PRAGMA_UNROLL
        for (int q = 0; q < 4; ++q) {
          const float4 c4 = *reinterpret_cast<const float4*>(csw + j);
          const float4 s4 = *reinterpret_cast<const float4*>(snw + j);
          const float4 b1 = *reinterpret_cast<const float4*>(bc + 4 * q);
          const float4 b2 = *reinterpret_cast<const float4*>(bc + 16 + 4 * q);
          const float cv[4] = {c4.x, c4.y, c4.z, c4.w}, sv[4] = {s4.x, s4.y, s4.z, s4.w};
          const float bv1[4] = {b1.x, b1.y, b1.z, b1.w}, bv2[4] = {b2.x, b2.y, b2.z, b2.w};
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < 4; i += 2) {
            const int e = 4 * q + i;
            const uint32_t X1 = cvt2(cur(e) + bv1[i], cur(e + 1) + bv1[i + 1]);
            const uint32_t X2 = cvt2(cur(16 + e) + bv2[i], cur(16 + e + 1) + bv2[i + 1]);
            const float x1a = bf16lo(X1), x1b = bf16hi(X1), x2a = bf16lo(X2), x2b = bf16hi(X2);
            const uint32_t P1 = cvt2(__fmul_rn(x1a, cv[i]), __fmul_rn(x1b, cv[i + 1]));
            const uint32_t P2 = cvt2(__fmul_rn(x2a, sv[i]), __fmul_rn(x2b, sv[i + 1]));
            const uint32_t P3 = cvt2(__fmul_rn(x2a, cv[i]), __fmul_rn(x2b, cv[i + 1]));
            const uint32_t P4 = cvt2(__fmul_rn(x1a, sv[i]), __fmul_rn(x1b, sv[i + 1]));
            o[e / 2] = hsub2(P1, P2);
            o[8 + e / 2] = hadd2(P3, P4);
          }
          j += 4;
          if (j >= hh) j -= hh;
        }
      } else if constexpr (ACC) {   // cuBLASLt's bias + beta = 1 order: (acc + y) + bias, rounded once
        const uint4* yp = reinterpret_cast<const uint4*>(stg + lane * kPitch + (c % kRoundChunks) * 64);
        CUTLASS_PRAGMA_UNROLL
        for (int q = 0; q < 4; ++q) {
          const uint4 yv = yp[q];
          const uint32_t yw[4] = {yv.x, yv.y, yv.z, yv.w};
          CUTLASS_PRAGMA_UNROLL
          for (int k = 0; k < 4; ++k) {
            const int e = 8 * q + 2 * k;
            o[4 * q + k] = cvt2((cur(e) + bf16lo(yw[k])) + bc[e], (cur(e + 1) + bf16hi(yw[k])) + bc[e + 1]);
          }
        }
      } else {
        CUTLASS_PRAGMA_UNROLL
        for (int q = 0; q < 8; ++q) {
          const float4 b = *reinterpret_cast<const float4*>(bc + 4 * q);
          o[2 * q] = cvt2(cur(4 * q) + b.x, cur(4 * q + 1) + b.y);
          o[2 * q + 1] = cvt2(cur(4 * q + 2) + b.z, cur(4 * q + 3) + b.w);
        }
      }
      uint4* sp = reinterpret_cast<uint4*>(stg + lane * kPitch + (c % kRoundChunks) * 64);
      CUTLASS_PRAGMA_UNROLL
      for (int q = 0; q < 4; ++q) sp[q] = make_uint4(o[4 * q], o[4 * q + 1], o[4 * q + 2], o[4 * q + 3]);
      if (c % kRoundChunks != kRoundChunks - 1) continue;
      __syncwarp();
      // store round: 8-byte groups (4 output columns) of this round's columns, one per lane; a group's destination
      // column is the same in every row
      static_assert(32 * kRoundChunks / 4 <= 32, "one group per lane");
      const int c0 = ct0 + 32 * (c + 1 - kRoundChunks);
      const int groups = max(0, min(32 * kRoundChunks, N - c0)) / 4;
      int dst = -1;
      if (lane < groups) {
        const int p = 4 * lane;
        if (c0 + 32 * (p / 32) >= params.n_rope) {
          dst = c0 + p;
        } else {
          const int g = (c0 + 32 * (p / 32)) / 2 + p % 16, t = (p % 32) / 16;
          const int head = g / hh;
          dst = head * params.D + t * hh + (g - head * hh);
        }
      }
      const int rows = min(32, M - row0);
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

template <int NT, bool ACC = false>
struct Cfg {
  using ElementA = cutlass::mx_float8_t<cutlass::float_e4m3_t>;
  using ElementB = cutlass::mx_float8_t<cutlass::float_e4m3_t>;
  using MmaTileShape = Shape<_256, Int<NT>, _128>;
  using ClusterShape = Shape<_2, _1, _1>;
  using Epilogue = cutlass::epilogue::collective::detail::Sm100TmaWarpSpecializedAdapter<BiasRopeEpilogue<NT, ACC>>;
  using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
      cutlass::arch::Sm100, cutlass::arch::OpClassBlockScaledTensorOp, ElementA, cutlass::layout::RowMajor, 16,
      ElementB, cutlass::layout::ColumnMajor, 16, float, MmaTileShape, ClusterShape,
      cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
          sizeof(typename BiasRopeEpilogue<NT, ACC>::SharedStorage))>,
      cutlass::gemm::KernelTmaWarpSpecialized2SmMxf8f6f4Sm100>::CollectiveOp;
  using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, Mainloop, Epilogue, void>;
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

template <int NT, bool ACC = false>
int run(const void* x, const void* x_sf, const void* w, const void* w_sf, const EpiParams& ep, int M, int N, int K,
        cudaStream_t s, int pdl) {
  using Gemm = typename Cfg<NT, ACC>::Gemm;
  using K_ = typename Gemm::GemmKernel;
  using C = typename Cfg<NT, ACC>::Mainloop::Sm1xxBlkScaledConfig;
  auto sA = cutlass::make_cute_packed_stride(typename K_::StrideA{}, {M, K, 1});
  auto sB = cutlass::make_cute_packed_stride(typename K_::StrideB{}, {N, K, 1});
  auto lA = C::tile_atom_to_shape_SFA(make_shape(M, N, K, 1));
  auto lB = C::tile_atom_to_shape_SFB(make_shape(M, N, K, 1));
  using E8 = cutlass::float_e4m3_t;
  using SF = cutlass::float_ue8m0_t;
  typename Gemm::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm,
                                {M, N, K, 1},
                                {(E8 const*)x, sA, (E8 const*)w, sB, (SF const*)x_sf, lA, (SF const*)w_sf, lB},
                                ep};
  args.hw_info.sm_count = sm_count();
  using Raster = decltype(args.scheduler.raster_order);
  args.scheduler.raster_order = Raster::AlongM;   // (along N, mixing q / k and v tiles: no faster)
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

}  // namespace bias_rope
}  // namespace frt_hybrid

// x / x_sf: MXFP8 activations [M, K] and their tiled UE8M0 scales; w / w_sf: MXFP8 weight [N, K] (q / k rows
// permuted, see above) and its tiled scales; bias [N] BF16 (permuted alike); cs / sn: [M, D/2] FP32; y: BF16
// [M, ldy]. n_rope: the permuted q / k columns (2 x heads x D; 0: none). tile_n: 128 or 192 (0: 192; 256 leaves no
// room for a second TMEM accumulator buffer next to the block scales). Requires N % 32 == 0, n_rope % 32 == 0,
// K % 128 == 0, D % 8 == 0, ldy % 8 == 0. Returns 0 or a nonzero status.
extern "C" int frt_hy_gemm_mx8_bias_rope(const void* x, const void* x_sf, const void* w, const void* w_sf,
                                         const void* bias, const float* cs, const float* sn, void* y, int ldy,
                                         int M, int N, int K, int n_rope, int D, int tile_n, cudaStream_t s,
                                         int pdl) {
  using namespace frt_hybrid::bias_rope;
  if (M <= 0 || N % 32 || n_rope % 32 || n_rope > N || K % 128 || D % 8 || ldy % 8 || ((uintptr_t)y & 15) ||
      ((uintptr_t)bias & 15) || (n_rope && (((uintptr_t)cs & 15) || ((uintptr_t)sn & 15))))
    return 1;
  EpiParams ep;
  ep.bias = reinterpret_cast<const __nv_bfloat16*>(bias);
  ep.cs = cs;
  ep.sn = sn;
  ep.y = reinterpret_cast<__nv_bfloat16*>(y);
  ep.ldy = ldy;
  ep.n_rope = n_rope;
  ep.D = D;
  switch (tile_n) {
    case 128: return run<128>(x, x_sf, w, w_sf, ep, M, N, K, s, pdl);
    case 0:
    case 192: return run<192>(x, x_sf, w, w_sf, ep, M, N, K, s, pdl);
  }
  return 3;
}

// The vision MLP's fc2 into the residual: y = bf16((acc + y) + bias) in place, the same kernel without the RoPE --
// cuBLASLt's bias epilogue with beta = 1 bit for bit, on a fixed kernel (cuBLASLt resolves its algorithm's cluster
// shape at launch: in one process fc2 ran a 2-CTA kernel at 122 us per layer, in another a 1 x 2 one at 139).
// Requires N % 32 == 0, K % 128 == 0, ldy % 8 == 0. tile_n: 128 or 192 (0: 192).
extern "C" int frt_hy_gemm_mx8_bias_res(const void* x, const void* x_sf, const void* w, const void* w_sf,
                                        const void* bias, void* y, int ldy, int M, int N, int K, int tile_n,
                                        cudaStream_t s, int pdl) {
  using namespace frt_hybrid::bias_rope;
  if (M <= 0 || N % 32 || K % 128 || ldy % 8 || ((uintptr_t)y & 15) || ((uintptr_t)bias & 15)) return 1;
  EpiParams ep;
  ep.bias = reinterpret_cast<const __nv_bfloat16*>(bias);
  ep.y = reinterpret_cast<__nv_bfloat16*>(y);
  ep.ldy = ldy;
  ep.D = 8;
  switch (tile_n) {
    case 128: return run<128, true>(x, x_sf, w, w_sf, ep, M, N, K, s, pdl);
    case 0:
    case 192: return run<192, true>(x, x_sf, w, w_sf, ep, M, N, K, s, pdl);
  }
  return 3;
}

namespace frt_hybrid {
namespace bias_rope {

// every (a, b) of BF16 bit patterns: add.rn.bf16x2 / sub.rn.bf16x2 vs the FP32 operation rounded to BF16;
// out[0] / out[1]: add / subtract mismatches with a finite FP32-path result, out[2] / out[3]: the others
__global__ void __launch_bounds__(256) bf16_addsub_check_kernel(unsigned long long* out) {
  const uint32_t a = blockIdx.x;
  unsigned long long n[4] = {0, 0, 0, 0};
  for (uint32_t b = threadIdx.x; b < 65536; b += 256) {
    const float fa = __uint_as_float(a << 16), fb = __uint_as_float(b << 16);
    const float sa = fa + fb, ss = fa - fb;
    const uint32_t ra = cvt2(sa, 0.f) & 0xffffu, rs = cvt2(ss, 0.f) & 0xffffu;
    const uint32_t ha = hadd2(a, b) & 0xffffu, hs = hsub2(a, b) & 0xffffu;
    const bool fin_a = isfinite(__uint_as_float(ra << 16)), fin_s = isfinite(__uint_as_float(rs << 16));
    n[fin_a ? 0 : 2] += ra != ha;
    n[fin_s ? 1 : 3] += rs != hs;
  }
  for (int k = 0; k < 4; ++k)
    if (n[k]) atomicAdd(out + k, n[k]);
}

}  // namespace bias_rope
}  // namespace frt_hybrid

// out: device [4] uint64, zeroed here: see bf16_addsub_check_kernel. Returns 0 or a CUDA error code.
extern "C" int frt_hy_bf16_addsub_mismatches(void* out, cudaStream_t s) {
  cudaMemsetAsync(out, 0, 4 * sizeof(unsigned long long), s);
  frt_hybrid::bias_rope::bf16_addsub_check_kernel<<<65536, 256, 0, s>>>(static_cast<unsigned long long*>(out));
  return (int)cudaGetLastError();
}
