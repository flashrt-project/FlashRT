// SPDX-License-Identifier: Apache-2.0
//
// Output projection of R > 16 rows whose epilogue updates the residual (Thor): MXFP8 x FP8 GEMM (the per-row-scaled
// FP8 weight with unit block scales, as frt_hy_lt_gemm runs it) with
//   h[r, n] = bf16(fmaf(alpha * acc[r, n], rs[n], h[r, n]))
// in place -- the FP32 product frt_hy_lt_gemm writes to the scratch followed by frt_hy_norm_quant's add_mode 2 update
// (that kernel's norm reads the updated BF16 row; frt_hy_norm_quant without the product then gives the same operand),
// bit for bit, without the FP32 product (15 MB at 920 x 4096) going to memory and back.
//
// CUTLASS 4.4.2's SM100 block-scaled GEMM (2-SM 256 x 128 tiles, double-buffered TMEM accumulators, persistent) with
// an epilogue that reads a CTA's accumulators 32 columns at a time (one TMEM lane = one output row per thread).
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
namespace res_rowscale {

using namespace cute;

struct EpiParams {
  const float* alpha = nullptr;   // device: the accumulators' multiplier (cuBLASLt's alpha)
  const float* rs = nullptr;      // [N] per-output-column scales of the weight
  __nv_bfloat16* h = nullptr;     // [M, ldh] residual, updated in place
  int ldh = 0;
};

class ResidualRowscaleEpilogue {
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
  struct SharedStorage {};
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
    return args.alpha && args.rs && args.h;
  }

  CUTLASS_DEVICE ResidualRowscaleEpilogue(Params const& params, SharedStorage&) : params(params) {}

  template <bool ReuseTmem = false, class LoadPipeline, class LoadPipelineState, class AccumulatorPipeline,
            class AccumulatorPipelineState, class ProblemShapeMNKL, class TileShapeMNK, class TileCoordMNKL,
            class AccEngine, class AccLayout>
  CUTLASS_DEVICE auto operator()(LoadPipeline, LoadPipelineState load_pipe_consumer_state,
                                 AccumulatorPipeline acc_pipeline, AccumulatorPipelineState acc_pipe_consumer_state,
                                 ProblemShapeMNKL problem_shape_mnkl, TileShapeMNK, TileCoordMNKL cta_coord_mnkl,
                                 cute::Tensor<AccEngine, AccLayout> const& accumulators, SharedStorage&) {
    static_assert(is_tmem<AccEngine>::value, "accumulators in TMEM");
    static_assert(!ReuseTmem, "double-buffered accumulators (128-column tiles)");
    const int M = get<0>(problem_shape_mnkl);
    Tensor tAcc = accumulators(make_coord(_, _), _0{}, _0{});            // (CTA_M, CTA_N) = (128, 128)
    Tensor tAcc_g = flat_divide(tAcc, Shape<_128, _32>{});              // (128, 32, 1, 4)
    Tensor cAcc_g = flat_divide(make_identity_tensor(shape(tAcc)), Shape<_128, _32>{});
    auto tiled_t2r = make_tmem_copy(SM100_TMEM_LOAD_32dp32b32x{}, tAcc_g(_, _, _0{}, _0{}));
    auto thr_t2r = tiled_t2r.get_slice(threadIdx.x % 128);
    Tensor tTR_tAcc = thr_t2r.partition_S(tAcc_g);
    Tensor tTR_cAcc = thr_t2r.partition_D(cAcc_g);
    const int r = get<0>(cta_coord_mnkl) * 128 + get<0>(tTR_cAcc(0));
    Tensor rA = make_tensor<float>(shape(tTR_cAcc(_, _, _, _0{}, 0)));
    const float a = *params.alpha;
    CUTLASS_PRAGMA_UNROLL
    for (int c = 0; c < 4; ++c) {
      copy(tiled_t2r, tTR_tAcc(_, _, _, _0{}, c), rA);
      cutlass::arch::fence_view_async_tmem_load();
      if (c == 3) {   // the accumulator buffer goes back to the MMA
        acc_pipeline.consumer_release(acc_pipe_consumer_state);
        ++acc_pipe_consumer_state;
      }
      if (r >= M) continue;
      const int col0 = get<1>(cta_coord_mnkl) * 128 + 32 * c;
      uint4* hp = reinterpret_cast<uint4*>(params.h + (size_t)r * params.ldh + col0);
      const float4* rp = reinterpret_cast<const float4*>(params.rs + col0);
      uint4 hv[4];
      CUTLASS_PRAGMA_UNROLL
      for (int q = 0; q < 4; ++q) hv[q] = hp[q];
      CUTLASS_PRAGMA_UNROLL
      for (int q = 0; q < 4; ++q) {
        const float4 s0 = __ldg(rp + 2 * q), s1 = __ldg(rp + 2 * q + 1);
        const float sc[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
        const uint32_t hw[4] = {hv[q].x, hv[q].y, hv[q].z, hv[q].w};
        uint32_t o[4];
        CUTLASS_PRAGMA_UNROLL
        for (int k = 0; k < 4; ++k) {
          const float d0 = a * rA(8 * q + 2 * k), d1 = a * rA(8 * q + 2 * k + 1);
          o[k] = pack_bf16x2(fmaf(d0, sc[2 * k], bf16lo(hw[k])), fmaf(d1, sc[2 * k + 1], bf16hi(hw[k])));
        }
        hp[q] = make_uint4(o[0], o[1], o[2], o[3]);
      }
    }
    return cute::make_tuple(acc_pipe_consumer_state, load_pipe_consumer_state);
  }

 private:
  Params const& params;
};

using ElementA = cutlass::mx_float8_t<cutlass::float_e4m3_t>;
using ElementB = cutlass::mx_float8_t<cutlass::float_e4m3_t>;
using MmaTileShape = Shape<_256, _128, _128>;
using ClusterShape = Shape<_2, _1, _1>;
using Epilogue = cutlass::epilogue::collective::detail::Sm100TmaWarpSpecializedAdapter<ResidualRowscaleEpilogue>;
using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm100, cutlass::arch::OpClassBlockScaledTensorOp, ElementA, cutlass::layout::RowMajor, 16,
    ElementB, cutlass::layout::ColumnMajor, 16, float, MmaTileShape, ClusterShape,
    cutlass::gemm::collective::StageCountAutoCarveout<0>,
    cutlass::gemm::KernelTmaWarpSpecialized2SmMxf8f6f4Sm100>::CollectiveOp;
using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, Mainloop, Epilogue, void>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;

int sm_count() {
  static int n = 0;
  if (!n) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
  }
  return n;
}

}  // namespace res_rowscale
}  // namespace frt_hybrid

// x / x_sf: MXFP8 activations [M, K] and their tiled UE8M0 scales; w / w_sf: FP8 weight [N, K] and its tiled block
// scales (unit for a per-row-scaled weight); alpha: device multiplier; rs: [N] FP32; h: BF16 [M, ldh], updated in
// place. Requires N % 128 == 0, K % 128 == 0, ldh % 8 == 0. Returns 0 or a nonzero status.
extern "C" int frt_hy_gemm_res_rowscale(const void* x, const void* x_sf, const void* w, const void* w_sf,
                                        const float* alpha, const float* rs, void* h, int ldh, int M, int N, int K,
                                        cudaStream_t s, int pdl) {
  using namespace frt_hybrid::res_rowscale;
  if (M <= 0 || N % 128 || K % 128 || ldh % 8 || ((uintptr_t)h & 15)) return 1;
  using K_ = Gemm::GemmKernel;
  using Cfg = typename Mainloop::Sm1xxBlkScaledConfig;
  auto sA = cutlass::make_cute_packed_stride(typename K_::StrideA{}, {M, K, 1});
  auto sB = cutlass::make_cute_packed_stride(typename K_::StrideB{}, {N, K, 1});
  auto lA = Cfg::tile_atom_to_shape_SFA(make_shape(M, N, K, 1));
  auto lB = Cfg::tile_atom_to_shape_SFB(make_shape(M, N, K, 1));
  using E8 = cutlass::float_e4m3_t;
  using SF = cutlass::float_ue8m0_t;
  EpiParams ep;
  ep.alpha = alpha;
  ep.rs = rs;
  ep.h = reinterpret_cast<__nv_bfloat16*>(h);
  ep.ldh = ldh;
  typename Gemm::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm,
                                {M, N, K, 1},
                                {(E8 const*)x, sA, (E8 const*)w, sB, (SF const*)x_sf, lA, (SF const*)w_sf, lB},
                                ep};
  args.hw_info.sm_count = sm_count();
  using Raster = decltype(args.scheduler.raster_order);
  args.scheduler.raster_order = Raster::AlongM;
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
