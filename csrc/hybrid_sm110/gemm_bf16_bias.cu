// SPDX-License-Identifier: Apache-2.0
//
// BF16 GEMM with a per-column BF16 bias (Thor): y[M, N] = bf16(x[M, K] . w[N, K]^T + bias), torch.addmm's values.
//
// torch.addmm's cuBLAS picks 384 x 160 tiles for the vision merger at 798 rows (a third of the rows padding); CUTLASS
// 4.4.2's SM100 GEMM with 2-SM 256 x 256 tiles: 402 -> 244 us (4608 x 4608), 280 -> 219 us (4096 x 4608), the same
// bits (one FP32 accumulation per output in k order, then acc + bias rounded once). (A GELU in the epilogue does not
// give F.gelu's bits: torch's erff (CUDA 13.0) and this build's (13.2) differ on 7 of the 65536 BF16 inputs.)
#ifndef CUTLASS_ENABLE_GDC_FOR_SM100
#define CUTLASS_ENABLE_GDC_FOR_SM100 1
#endif
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "cutlass/cutlass.h"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/dispatch_policy.hpp"
#include "cutlass/epilogue/fusion/operations.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"
#include "cute/tensor.hpp"

#include "hybrid_sm120/launch.cuh"

namespace frt_hybrid {
namespace bf16_bias {

using namespace cute;
using namespace cutlass::epilogue::fusion;
using BF = cutlass::bfloat16_t;

using MmaTile = Shape<_256, _256, _64>;
using ClusterShape = Shape<_2, _1, _1>;

struct Cfg {
  using Fusion = LinCombPerColBias<BF, float, BF, BF, float>;   // fma(alpha = 1, acc, bias), rounded once
  using Epi = typename cutlass::epilogue::collective::CollectiveBuilder<
      cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, MmaTile, ClusterShape,
      cutlass::epilogue::collective::EpilogueTileAuto, float, float, BF, cutlass::layout::RowMajor, 8, BF,
      cutlass::layout::RowMajor, 8, cutlass::epilogue::TmaWarpSpecialized2Sm, Fusion>::CollectiveOp;
  using Main = typename cutlass::gemm::collective::CollectiveBuilder<
      cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, BF, cutlass::layout::RowMajor, 8, BF,
      cutlass::layout::ColumnMajor, 8, float, MmaTile, ClusterShape,
      cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename Epi::SharedStorage))>,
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

int run(const void* x, const void* w, const void* bias, void* y, int M, int N, int K, cudaStream_t s, int pdl) {
  using Gemm = typename Cfg::Gemm;
  using K_ = typename Gemm::GemmKernel;
  auto sA = cutlass::make_cute_packed_stride(typename K_::StrideA{}, {M, K, 1});
  auto sB = cutlass::make_cute_packed_stride(typename K_::StrideB{}, {N, K, 1});
  auto sC = cutlass::make_cute_packed_stride(typename K_::StrideC{}, {M, N, 1});
  auto sD = cutlass::make_cute_packed_stride(typename K_::StrideD{}, {M, N, 1});
  typename Gemm::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm,
                                {M, N, K, 1},
                                {(BF const*)x, sA, (BF const*)w, sB},
                                {{}, nullptr, sC, (BF*)y, sD}};
  args.epilogue.thread.alpha = 1.f;
  args.epilogue.thread.beta = 0.f;
  args.epilogue.thread.bias_ptr = (BF const*)bias;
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

}  // namespace bf16_bias
}  // namespace frt_hybrid

// x [M, K], w [N, K] (K contiguous), bias [N], y [M, N]: BF16, contiguous rows. Requires K % 8 == 0, N % 8 == 0,
// 16-byte aligned pointers. Returns 0 or a nonzero status.
extern "C" int frt_hy_gemm_bf16_bias(const void* x, const void* w, const void* bias, void* y, int M, int N, int K,
                                     cudaStream_t s, int pdl) {
  using namespace frt_hybrid::bf16_bias;
  if (M <= 0 || N % 8 || K % 8 || (((uintptr_t)x | (uintptr_t)w | (uintptr_t)bias | (uintptr_t)y) & 15)) return 1;
  return run(x, w, bias, y, M, N, K, s, pdl);
}
