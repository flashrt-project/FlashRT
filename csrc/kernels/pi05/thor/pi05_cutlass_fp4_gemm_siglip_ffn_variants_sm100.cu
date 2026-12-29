// See header. Same fusions as cutlass_fp4_gemm_siglip_ffn_sm100.cu, templated
// on the MMA tile so the M=768, N=4304/1152, K=1152/4304 SigLIP shapes can be
// tuned for a 20-SM part (the 128x256 Up tile gives 102 CTAs = 5.1 waves).
#include "kernels/pi05/thor/pi05_cutlass_fp4_gemm_siglip_ffn_variants_sm100.cuh"
#include "kernels/pi05/thor/pi05_pdl.cuh"
#include "cutlass/cutlass.h"
#include "cutlass/epilogue/thread/activation.h"
#include "cutlass/epilogue/dispatch_policy.hpp"
#include "cutlass/epilogue/fusion/operations.hpp"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/gemm/kernel/tile_scheduler.hpp"
#include "cutlass/util/packed_stride.hpp"
#include "cutlass/detail/sm100_blockscaled_layout.hpp"
#include "cute/tensor.hpp"
#include <type_traits>

namespace flash_rt {
namespace fp4 {
namespace siglip_ffn_v {
using namespace cute;
using ElementA = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using LayoutATag = cutlass::layout::RowMajor;
constexpr int AlignmentA = 32;
using ElementB = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using LayoutBTag = cutlass::layout::ColumnMajor;
constexpr int AlignmentB = 32;
using ElementAccumulator = float;
using ElementCompute = float;
using ArchTag = cutlass::arch::Sm100;
using OperatorClass = cutlass::arch::OpClassBlockScaledTensorOp;
constexpr int SFVecSize = 16;
using DefaultClusterShape = Shape<_1, _1, _1>;

template <class MmaTileShape, class ClusterShape = Shape<_1, _1, _1>>
struct Up {
  using ElementD = cutlass::float_e2m1_t;
  using ElementC = ElementD;
  using ElementSFD = cutlass::float_ue4m3_t;
  static constexpr int AlignmentD = 32;
  using FusionOperation = cutlass::epilogue::fusion::LinCombPerColBiasEltActBlockScaleFactor<
      cutlass::epilogue::thread::GELU_taylor, SFVecSize, ElementD, ElementCompute, ElementSFD,
      cutlass::layout::RowMajor, cutlass::half_t, ElementC, ElementCompute>;
  using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      ArchTag, OperatorClass, MmaTileShape, ClusterShape,
      cutlass::epilogue::collective::EpilogueTileAuto, ElementAccumulator, ElementAccumulator,
      ElementC, cutlass::layout::RowMajor, AlignmentD, ElementD, cutlass::layout::RowMajor, AlignmentD,
      cutlass::epilogue::collective::EpilogueScheduleAuto, FusionOperation>::CollectiveOp;
  using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
      ArchTag, OperatorClass, ElementA, LayoutATag, AlignmentA, ElementB, LayoutBTag, AlignmentB,
      ElementAccumulator, MmaTileShape, ClusterShape,
      cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
      cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;
  using GemmKernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, CollectiveMainloop, CollectiveEpilogue, void>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

  static int run(void const* A_packed, void const* SFA, void const* B_packed, void const* SFB,
                 void const* bias_fp16, void* D_packed, void* D_SFD, int M, int N, int K, cudaStream_t stream) {
    auto stride_A = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideA{}, {M, K, 1});
    auto stride_B = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideB{}, {N, K, 1});
    auto stride_C = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideC{}, {M, N, 1});
    auto stride_D = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideD{}, {M, N, 1});
    using Cfg = typename Gemm::GemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig;
    auto layout_SFA = Cfg::tile_atom_to_shape_SFA(make_shape(M, N, K, 1));
    auto layout_SFB = Cfg::tile_atom_to_shape_SFB(make_shape(M, N, K, 1));
    using EA = typename ElementA::DataType; using SA = typename ElementA::ScaleFactorType;
    typename Gemm::Arguments args{
        cutlass::gemm::GemmUniversalMode::kGemm, {M, N, K, 1},
        {reinterpret_cast<EA const*>(A_packed), stride_A, reinterpret_cast<EA const*>(B_packed), stride_B,
         reinterpret_cast<SA const*>(SFA), layout_SFA, reinterpret_cast<SA const*>(SFB), layout_SFB},
        {{}, reinterpret_cast<ElementC const*>(D_packed), stride_C, reinterpret_cast<ElementD*>(D_packed), stride_D}};
    args.epilogue.thread.alpha = 1.0f;
    args.epilogue.thread.beta = 0.0f;
    args.epilogue.thread.bias_ptr = reinterpret_cast<cutlass::half_t const*>(bias_fp16);
    static float* d_norm = nullptr;
    if (!d_norm) {
      if (cudaMalloc(&d_norm, sizeof(float)) != cudaSuccess) return -1;
      float h = 1.0f;
      cudaMemcpyAsync(d_norm, &h, sizeof(float), cudaMemcpyHostToDevice, stream);
    }
    args.epilogue.thread.block_scale_factor_ptr = reinterpret_cast<ElementSFD*>(D_SFD);
    args.epilogue.thread.norm_constant_ptr = d_norm;
    Gemm gemm;
    auto st = gemm.can_implement(args);
    if (st != cutlass::Status::kSuccess) return static_cast<int>(st) | 0x10000;
    size_t ws_sz = Gemm::get_workspace_size(args);
    void* ws = nullptr;
    if (ws_sz > 0 && cudaMalloc(&ws, ws_sz) != cudaSuccess) return -1;
    st = gemm.initialize(args, ws, stream);
    if (st != cutlass::Status::kSuccess) { if (ws) cudaFree(ws); return static_cast<int>(st) | 0x20000; }
    st = gemm.run(stream, nullptr, flash_rt::fp4::pdl_launch());
    if (ws) cudaFree(ws);
    return (st == cutlass::Status::kSuccess) ? 0 : (static_cast<int>(st) | 0x30000);
  }
};

template <class MmaTileShape, class ClusterShape = Shape<_1, _1, _1>, class Scheduler = void, int SkMode = 0>
struct Down {
  using ElementD = cutlass::half_t;
  using ElementC = cutlass::half_t;
  static constexpr int AlignmentCD = 8;
  using FusionOperation = cutlass::epilogue::fusion::LinCombPerColBias<ElementD, ElementCompute, cutlass::half_t, ElementC, ElementCompute>;
  using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      ArchTag, OperatorClass, MmaTileShape, ClusterShape,
      cutlass::epilogue::collective::EpilogueTileAuto, ElementAccumulator, ElementAccumulator,
      ElementC, cutlass::layout::RowMajor, AlignmentCD, ElementD, cutlass::layout::RowMajor, AlignmentCD,
      cutlass::epilogue::collective::EpilogueScheduleAuto, FusionOperation>::CollectiveOp;
  using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
      ArchTag, OperatorClass, ElementA, LayoutATag, AlignmentA, ElementB, LayoutBTag, AlignmentB,
      ElementAccumulator, MmaTileShape, ClusterShape,
      cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
      cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;
  using GemmKernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, CollectiveMainloop, CollectiveEpilogue, Scheduler>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

  static int run(void const* A_packed, void const* SFA, void const* B_packed, void const* SFB,
                 void const* bias_fp16, void const* C_fp16, void* D_fp16, int M, int N, int K, cudaStream_t stream) {
    auto stride_A = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideA{}, {M, K, 1});
    auto stride_B = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideB{}, {N, K, 1});
    auto stride_C = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideC{}, {M, N, 1});
    auto stride_D = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideD{}, {M, N, 1});
    using Cfg = typename Gemm::GemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig;
    auto layout_SFA = Cfg::tile_atom_to_shape_SFA(make_shape(M, N, K, 1));
    auto layout_SFB = Cfg::tile_atom_to_shape_SFB(make_shape(M, N, K, 1));
    using EA = typename ElementA::DataType; using SA = typename ElementA::ScaleFactorType;
    typename Gemm::Arguments args{
        cutlass::gemm::GemmUniversalMode::kGemm, {M, N, K, 1},
        {reinterpret_cast<EA const*>(A_packed), stride_A, reinterpret_cast<EA const*>(B_packed), stride_B,
         reinterpret_cast<SA const*>(SFA), layout_SFA, reinterpret_cast<SA const*>(SFB), layout_SFB},
        {{}, reinterpret_cast<ElementC const*>(C_fp16), stride_C, reinterpret_cast<ElementD*>(D_fp16), stride_D}};
    args.epilogue.thread.alpha = 1.0f;
    args.epilogue.thread.beta = 1.0f;
    args.epilogue.thread.bias_ptr = reinterpret_cast<cutlass::half_t const*>(bias_fp16);
    if constexpr (!std::is_void_v<Scheduler>) {
      using Dec = std::remove_cv_t<std::remove_reference_t<decltype(args.scheduler.decomposition_mode)>>;
      if constexpr (SkMode == 1) { args.scheduler.decomposition_mode = Dec::StreamK; }
      else if constexpr (SkMode == 2) { args.scheduler.decomposition_mode = Dec::SplitK; args.scheduler.splits = 2; }
      else if constexpr (SkMode == 3) { args.scheduler.decomposition_mode = Dec::SplitK; args.scheduler.splits = 3; }
    }
    Gemm gemm;
    auto st = gemm.can_implement(args);
    if (st != cutlass::Status::kSuccess) return static_cast<int>(st) | 0x10000;
    size_t ws_sz = Gemm::get_workspace_size(args);
    static void* ws = nullptr;      // stream-K partials/barriers: grown once outside capture, reused
    static size_t ws_cap = 0;
    if (ws_sz > ws_cap) {
      if (ws) cudaFree(ws);
      if (cudaMalloc(&ws, ws_sz) != cudaSuccess) { ws = nullptr; ws_cap = 0; return -1; }
      ws_cap = ws_sz;
    }
    st = gemm.initialize(args, ws_sz ? ws : nullptr, stream);
    if (st != cutlass::Status::kSuccess) return static_cast<int>(st) | 0x20000;
    st = gemm.run(stream, nullptr, flash_rt::fp4::pdl_launch());
    return (st == cutlass::Status::kSuccess) ? 0 : (static_cast<int>(st) | 0x30000);
  }
};

using U0 = Up<Shape<_128, _256, _256>>;   // base
using U1 = Up<Shape<_128, _128, _256>>;
using U2 = Up<Shape<_128, _128, _128>>;
using U3 = Up<Shape<_128, _64, _256>>;
using U4 = Up<Shape<_256, _128, _128>, Shape<_2, _1, _1>>;   // 2-SM UMMA
using U5 = Up<Shape<_256, _256, _128>, Shape<_2, _1, _1>>;
using U6 = Up<Shape<_256, _128, _256>, Shape<_2, _1, _1>>;
using D0 = Down<Shape<_128, _128, _256>>;  // base
using D1 = Down<Shape<_128, _64, _256>>;
using D2 = Down<Shape<_128, _128, _128>>;
using D3 = Down<Shape<_128, _256, _256>>;
using D4 = Down<Shape<_256, _128, _256>, Shape<_2, _1, _1>>;   // 2-SM UMMA
using D5 = Down<Shape<_256, _256, _256>, Shape<_2, _1, _1>>;
using D6 = Down<Shape<_256, _64, _256>, Shape<_2, _1, _1>>;
using D7 = Down<Shape<_128, _128, _256>, Shape<_1, _1, _1>, cutlass::gemm::StreamKScheduler, 1>;   // stream-K decomposition
using D8 = Down<Shape<_256, _128, _256>, Shape<_2, _1, _1>, cutlass::gemm::StreamKScheduler, 1>;   // 2-SM + stream-K
using D9 = Down<Shape<_128, _128, _256>, Shape<_1, _1, _1>, cutlass::gemm::StreamKScheduler, 2>;   // split-K 2
using D10 = Down<Shape<_256, _128, _256>, Shape<_2, _1, _1>, cutlass::gemm::StreamKScheduler, 2>;  // 2-SM + split-K 2
using D11 = Down<Shape<_256, _128, _256>, Shape<_2, _1, _1>, cutlass::gemm::StreamKScheduler, 3>;  // 2-SM + split-K 3
using D12 = Down<Shape<_256, _192, _256>, Shape<_2, _1, _1>>;
}  // namespace siglip_ffn_v

int pi05_siglip_resident_up(void const*, void const*, void const*, void const*, void const*,
                            void*, void*, int, int, int, int, cudaStream_t);

int pi05_siglip_gemm_bias_gelu_fp4out(int idx, void const* A, void const* SFA, void const* B, void const* SFB,
    void const* bias, void* D, void* SFD, int M, int N, int K, cudaStream_t s) {
  using namespace siglip_ffn_v;
  switch (idx) {
    case 9:
      if (M != 512 && M != 768) return -1;
      return pi05_siglip_resident_up(A, SFA, B, SFB, bias, D, SFD, M, N, K, 9, s);
    case 0: return U0::run(A, SFA, B, SFB, bias, D, SFD, M, N, K, s);
    case 1: return U1::run(A, SFA, B, SFB, bias, D, SFD, M, N, K, s);
    case 2: return U2::run(A, SFA, B, SFB, bias, D, SFD, M, N, K, s);
    case 3: return U3::run(A, SFA, B, SFB, bias, D, SFD, M, N, K, s);
    case 4: return U4::run(A, SFA, B, SFB, bias, D, SFD, M, N, K, s);
    case 5: return U5::run(A, SFA, B, SFB, bias, D, SFD, M, N, K, s);
    case 6: return U6::run(A, SFA, B, SFB, bias, D, SFD, M, N, K, s);
    default: return -99;
  }
}
int pi05_siglip_gemm_bias_res_fp16(int idx, void const* A, void const* SFA, void const* B, void const* SFB,
    void const* bias, void const* C, void* D, int M, int N, int K, cudaStream_t s) {
  using namespace siglip_ffn_v;
  switch (idx) {
    case 12: return D12::run(A, SFA, B, SFB, bias, C, D, M, N, K, s);
    case 0: return D0::run(A, SFA, B, SFB, bias, C, D, M, N, K, s);
    case 1: return D1::run(A, SFA, B, SFB, bias, C, D, M, N, K, s);
    case 2: return D2::run(A, SFA, B, SFB, bias, C, D, M, N, K, s);
    case 3: return D3::run(A, SFA, B, SFB, bias, C, D, M, N, K, s);
    case 4: return D4::run(A, SFA, B, SFB, bias, C, D, M, N, K, s);
    case 5: return D5::run(A, SFA, B, SFB, bias, C, D, M, N, K, s);
    case 6: return D6::run(A, SFA, B, SFB, bias, C, D, M, N, K, s);
    case 7: return D7::run(A, SFA, B, SFB, bias, C, D, M, N, K, s);
    case 8: return D8::run(A, SFA, B, SFB, bias, C, D, M, N, K, s);
    case 9: return D9::run(A, SFA, B, SFB, bias, C, D, M, N, K, s);
    case 10: return D10::run(A, SFA, B, SFB, bias, C, D, M, N, K, s);
    case 11: return D11::run(A, SFA, B, SFB, bias, C, D, M, N, K, s);
    default: return -99;
  }
}
const char* pi05_siglip_ffn_variant_name(int which, int idx) {
  static const char* up[] = {"up 128x256x256 (base)", "up 128x128x256", "up 128x128x128", "up 128x64x256"};
  static const char* dn[] = {"down 128x128x256 (base)", "down 128x64x256", "down 128x128x128", "down 128x256x256"};
  if (idx < 0 || idx > 3) return "<invalid>";
  return which == 0 ? up[idx] : dn[idx];
}
}  // namespace fp4
}  // namespace flash_rt
