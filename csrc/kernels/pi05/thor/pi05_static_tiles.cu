// The activation producer triggers its dependent before finishing the store.
// Compile both shapes with CUTLASS's built-in wait and release instructions.
#ifndef CUTLASS_ENABLE_GDC_FOR_SM100
#error "Pi0.5 encoder Gate/Up requires CUTLASS GDC"
#endif
#include "pi05_pdl.cuh"
#include "cutlass/cutlass.h"
#include "cutlass/tensor_ref.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/epilogue/dispatch_policy.hpp"
#include "cutlass/epilogue/fusion/operations.hpp"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"
#include "cutlass/detail/sm100_blockscaled_layout.hpp"
#include "cute/tensor.hpp"
#include "pi05_static_scheduler.cuh"
#include "pi05_sm100_gelu_mul_blockscale_visitor.hpp"
#include "pi05_sm100_epilogue_nod.hpp"
namespace flash_rt::pi05 {
namespace wide {
using namespace cute;

using ElementA   = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using LayoutATag = cutlass::layout::RowMajor;
constexpr int AlignmentA = 32;

using ElementB   = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using LayoutBTag = cutlass::layout::ColumnMajor;
constexpr int AlignmentB = 32;

// FP4 output (e2m1 packed)
using ElementD     = cutlass::float_e2m1_t;
using ElementC     = ElementD;
using LayoutDTag   = cutlass::layout::RowMajor;
using LayoutCTag   = LayoutDTag;
constexpr int AlignmentD = 32;
constexpr int AlignmentC = AlignmentD;

using ElementSFD     = cutlass::float_ue4m3_t;
using LayoutSFDTag   = LayoutDTag;

using ElementAccumulator = float;
using ElementCompute     = float;
using ArchTag            = cutlass::arch::Sm100;
using OperatorClass      = cutlass::arch::OpClassBlockScaledTensorOp;

constexpr int InputSFVectorSize  = 16;
constexpr int OutputSFVectorSize = InputSFVectorSize;
template <class BuiltEpilogue>
struct MakeNoD;

template <int StagesC, int StagesD, int FragmentSize,
          bool ReuseSmemC, bool DelayTmaStore, class... Rest>
struct MakeNoD<cutlass::epilogue::collective::CollectiveEpilogue<
    cutlass::epilogue::Sm100TmaWarpSpecialized<
        StagesC, StagesD, FragmentSize, ReuseSmemC, DelayTmaStore>,
    Rest...>> {
  using type = cutlass::epilogue::collective::CollectiveEpilogueNoD<
      StagesC, StagesD, FragmentSize, ReuseSmemC, DelayTmaStore, Rest..., 1>;
};
using MmaTileShape2Sm = Shape<_256, _256, _256>;
using ClusterShape2Sm = Shape<_2, _1, _1>;
// ── The same with the grouped-store node (GeluMulCompactAccGroupedBlockScaleFactor): two 16-byte and one 4-byte
// store per fragment instead of four 8-byte and four 1-byte ones. Needs aligned output buffers.
using FusionOperationHwAccG = cutlass::epilogue::fusion::GeluMulCompactAccGroupedBlockScaleFactor<
    OutputSFVectorSize,
    ElementD,
    ElementCompute,
    ElementSFD, LayoutSFDTag,
    ElementC>;
using CollectiveEpilogueHwAccG2Sm = typename cutlass::epilogue::collective::CollectiveBuilder<
    ArchTag, OperatorClass,
    MmaTileShape2Sm, ClusterShape2Sm,
    cutlass::epilogue::collective::EpilogueTileAuto,
    ElementAccumulator, ElementAccumulator,
    ElementC, LayoutCTag, AlignmentC,
    ElementD, LayoutDTag, AlignmentD,
    cutlass::epilogue::collective::EpilogueScheduleAuto,
    FusionOperationHwAccG
>::CollectiveOp;
using CollectiveMainloopHwAccG2Sm = typename cutlass::gemm::collective::CollectiveBuilder<
    ArchTag, OperatorClass,
    ElementA, LayoutATag, AlignmentA,
    ElementB, LayoutBTag, AlignmentB,
    ElementAccumulator,
    MmaTileShape2Sm, ClusterShape2Sm,
    cutlass::gemm::collective::StageCountAutoCarveout<
        static_cast<int>(sizeof(typename CollectiveEpilogueHwAccG2Sm::SharedStorage))>,
    cutlass::gemm::collective::KernelScheduleAuto
>::CollectiveOp;
using CollectiveEpilogueHwAccGNoD2Sm = typename MakeNoD<CollectiveEpilogueHwAccG2Sm>::type;
static_assert(sizeof(typename CollectiveEpilogueHwAccGNoD2Sm::SharedStorage) ==
              sizeof(typename CollectiveEpilogueHwAccG2Sm::SharedStorage),
              "NoD epilogue must keep the builder's smem footprint");
using GemmKernelHwAccGNoD2Sm = cutlass::gemm::kernel::GemmUniversal<
    Shape<int, int, int, int>,
    CollectiveMainloopHwAccG2Sm, CollectiveEpilogueHwAccGNoD2Sm, StaticTiles<Job::Full>>;
using GemmHwAccGNoD2Sm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernelHwAccGNoD2Sm>;
// The dynamic 2-SM scheduler accepts all aligned two-view prefixes.
using Dual = cutlass::gemm::device::GemmUniversalAdapter<
    cutlass::gemm::kernel::GemmUniversal<Shape<int,int,int,int>,
        CollectiveMainloopHwAccG2Sm, CollectiveEpilogueHwAccGNoD2Sm, void>>;
template <class GemmT>
static int full_args(typename GemmT::GemmKernel::Params &p,
    void const* A_packed, void const* SFA,
    void const* B_packed, void const* SFB,
    void*       D_dummy,
    void*       compact_packed,
    void*       compact_sfa,
    int M, int N_il, int K,
    cudaStream_t stream) {
  using StrideAT = typename GemmT::GemmKernel::StrideA;
  using StrideBT = typename GemmT::GemmKernel::StrideB;
  using StrideCT = typename GemmT::GemmKernel::StrideC;
  using StrideDT = typename GemmT::GemmKernel::StrideD;
  using CfgT = typename GemmT::GemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig;

  auto stride_A = cutlass::make_cute_packed_stride(StrideAT{}, {M, K, 1});
  auto stride_B = cutlass::make_cute_packed_stride(StrideBT{}, {N_il, K, 1});
  auto stride_C = cutlass::make_cute_packed_stride(StrideCT{}, {M, N_il, 1});
  // The compact store node writes the real output itself; the collective's
  // own D store lands in a buffer nothing reads. Aliasing every row onto
  // row 0 shrinks that write from M*N_il to a single row, which at encoder
  // shape is 12.8 MB of pure waste per call.
  auto stride_D = cutlass::make_cute_packed_stride(StrideDT{}, {M, N_il, 1});
  cute::get<0>(stride_D) = 0;
  auto layout_SFA = CfgT::tile_atom_to_shape_SFA(make_shape(M, N_il, K, 1));
  auto layout_SFB = CfgT::tile_atom_to_shape_SFB(make_shape(M, N_il, K, 1));

  using EA = typename ElementA::DataType;
  using SA = typename ElementA::ScaleFactorType;
  using EB = typename ElementB::DataType;
  using SB = typename ElementB::ScaleFactorType;

  typename GemmT::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm, {M, N_il, K, 1},
      { reinterpret_cast<EA const*>(A_packed), stride_A,
        reinterpret_cast<EB const*>(B_packed), stride_B,
        reinterpret_cast<SA const*>(SFA), layout_SFA,
        reinterpret_cast<SB const*>(SFB), layout_SFB },
      { /* thread args (FusionCallbacks::Arguments) */ { 1.0f, 0.0f },
        reinterpret_cast<ElementC*>(D_dummy), stride_C,
        reinterpret_cast<ElementD*>(D_dummy), stride_D }
  };
  args.epilogue.thread.compact_ptr    = reinterpret_cast<uint8_t*>(compact_packed);
  args.epilogue.thread.compact_sf_ptr = reinterpret_cast<uint8_t*>(compact_sfa);


  args.hw_info.device_id=0;
  args.hw_info.sm_count=20;
  if(GemmT::can_implement(args)!=cutlass::Status::kSuccess) return -11;
  if(GemmT::get_workspace_size(args)) return -12;
  if constexpr (std::is_same_v<GemmT, Dual>) {
    GemmT op;
    if (op.initialize(args, nullptr, stream) != cutlass::Status::kSuccess) return -13;
    return op.run(stream, nullptr, flash_rt::fp4::pdl_launch()) == cutlass::Status::kSuccess ? 0 : -14;
  }
  p=GemmT::GemmKernel::to_underlying_arguments(args,nullptr);
  return 0;
}
}
namespace narrow {
using namespace cute;

using ElementA   = cutlass::nv_float4_t<cutlass::float_e2m1_t>;   // W_il (N_il x K)
using LayoutATag = cutlass::layout::RowMajor;
constexpr int AlignmentA = 32;
using ElementB   = cutlass::nv_float4_t<cutlass::float_e2m1_t>;   // X (M_act x K)
using LayoutBTag = cutlass::layout::ColumnMajor;
constexpr int AlignmentB = 32;
// The D path is elided by the NoD epilogue; its layout only shapes an unused
// descriptor, which still has to be encodable: column-major over the swapped
// (N_il, M_act) problem gives a 16-byte-aligned pitch for M_act = 10.
using ElementD     = cutlass::half_t;
using ElementC     = void;   // no source operand: keeps the builder from reusing C smem for D (NoD requirement)
using LayoutDTag   = cutlass::layout::ColumnMajor;
using LayoutCTag   = LayoutDTag;
constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementD>::value;
constexpr int AlignmentC = AlignmentD;
using ElementSFD     = cutlass::float_ue4m3_t;
using ElementAccumulator = float;
using ElementCompute     = float;
using ArchTag            = cutlass::arch::Sm100;
using OperatorClass      = cutlass::arch::OpClassBlockScaledTensorOp;
constexpr int SFVectorSize = 16;

using MmaTileShape = Shape<_256, _64, _256>;
using ClusterShape = Shape<_2, _1, _1>;

// The scale-factor layout tag only keys the FusionCallbacks specialization (RowMajor).
using FusionOperation = cutlass::epilogue::fusion::GeluMulCompactColBlockScaleFactor<
    SFVectorSize, ElementD, ElementCompute, ElementSFD, cutlass::layout::RowMajor, ElementD>;

using CollectiveEpilogueBase = typename cutlass::epilogue::collective::CollectiveBuilder<
    ArchTag, OperatorClass, MmaTileShape, ClusterShape,
    cutlass::epilogue::collective::EpilogueTileAuto,
    ElementAccumulator, ElementAccumulator,
    ElementC, LayoutCTag, AlignmentC, ElementD, LayoutDTag, AlignmentD,
    cutlass::epilogue::collective::EpilogueScheduleAuto,
    FusionOperation>::CollectiveOp;

template <class T> struct MakeNoD;
template <int StagesC, int StagesD, int FragmentSize, bool ReuseSmemC, bool DelayTmaStore, class... Rest>
struct MakeNoD<cutlass::epilogue::collective::CollectiveEpilogue<
    cutlass::epilogue::Sm100TmaWarpSpecialized<StagesC, StagesD, FragmentSize, ReuseSmemC, DelayTmaStore>, Rest...>> {
  using type = cutlass::epilogue::collective::CollectiveEpilogueNoD<
      StagesC, StagesD, FragmentSize, ReuseSmemC, DelayTmaStore, Rest..., 2>;
};
using CollectiveEpilogue = typename MakeNoD<CollectiveEpilogueBase>::type;
static_assert(sizeof(typename CollectiveEpilogue::SharedStorage) == sizeof(typename CollectiveEpilogueBase::SharedStorage),
              "NoD epilogue must keep the builder's smem footprint");

using BaseMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    ArchTag, OperatorClass, ElementA, LayoutATag, AlignmentA,
    ElementB, LayoutBTag, AlignmentB, ElementAccumulator, MmaTileShape, ClusterShape,
    cutlass::gemm::collective::StageCountAutoCarveout<
        static_cast<int>(sizeof(typename CollectiveEpilogueBase::SharedStorage))>,
    cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;


using CompactK=cutlass::gemm::kernel::GemmUniversal<Shape<int,int,int,int>, BaseMainloop, CollectiveEpilogue, StaticTiles<Job::Tail>>;
using CompactG=cutlass::gemm::device::GemmUniversalAdapter<CompactK>;
template <class GemmT>
static int compact_args(typename GemmT::GemmKernel::Params &p, void const* A_packed, void const* SFA, void const* B_packed, void const* SFB,
                         void* D_dummy, void* compact_packed, void* compact_sfa, int M, int N_il, int K, cudaStream_t stream) {
  using namespace narrow;
  using KernelT = typename GemmT::GemmKernel;
  using CfgT = typename KernelT::CollectiveMainloop::Sm1xxBlkScaledConfig;
  const int Mw = N_il, Nx = M;
  auto stride_A = cutlass::make_cute_packed_stride(typename KernelT::StrideA{}, {Mw, K, 1});
  auto stride_B = cutlass::make_cute_packed_stride(typename KernelT::StrideB{}, {Nx, K, 1});
  auto stride_C = cutlass::make_cute_packed_stride(typename KernelT::StrideC{}, {Mw, Nx, 1});
  auto stride_D = cutlass::make_cute_packed_stride(typename KernelT::StrideD{}, {Mw, Nx, 1});
  auto layout_SFA = CfgT::tile_atom_to_shape_SFA(make_shape(Mw, Nx, K, 1));
  auto layout_SFB = CfgT::tile_atom_to_shape_SFB(make_shape(Mw, Nx, K, 1));
  using EA = typename ElementA::DataType; using SA = typename ElementA::ScaleFactorType;
  using EB = typename ElementB::DataType; using SB = typename ElementB::ScaleFactorType;
  typename GemmT::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm, {Mw, Nx, K, 1},
      { reinterpret_cast<EA const*>(B_packed), stride_A, reinterpret_cast<EB const*>(A_packed), stride_B,
        reinterpret_cast<SA const*>(SFB), layout_SFA, reinterpret_cast<SB const*>(SFA), layout_SFB },
      { { 1.0f, 0.0f }, nullptr, stride_C, reinterpret_cast<ElementD*>(D_dummy), stride_D }
  };
  args.epilogue.thread.compact_ptr    = reinterpret_cast<uint8_t*>(compact_packed);
  args.epilogue.thread.compact_sf_ptr = reinterpret_cast<uint8_t*>(compact_sfa);

  args.hw_info.device_id=0;
  args.hw_info.sm_count=20;
  if(GemmT::can_implement(args)!=cutlass::Status::kSuccess) return -11;
  if(GemmT::get_workspace_size(args)) return -12;
  p=GemmT::GemmKernel::to_underlying_arguments(args,nullptr);
  return 0;
}

}

using Wide = wide::GemmKernelHwAccGNoD2Sm;
using Tail = narrow::CompactK;
static_assert(Wide::MaxThreadsPerBlock == 256 && Tail::MaxThreadsPerBlock == 256);
static_assert(Wide::SharedStorageSize <= 228352 && Tail::SharedStorageSize <= 228352);

__global__ __launch_bounds__(256,1)
void pi05_mixed_gu(const __grid_constant__ Wide::Params full, const __grid_constant__ Tail::Params tail) {
  extern __shared__ __align__(128) char storage[];
  if (blockIdx.y < 8) Wide{}(full, storage);
  else Tail{}(tail, storage);
}

int mixed_gu(int rows, const char* x, const char* sx, const char* w, const char* sw, void* dummy,
             char* y, char* sy, cudaStream_t stream) {
  if (rows >= 514 && rows <= 768 && rows % 2 == 0) {
    wide::Dual::GemmKernel::Params params{};
    return wide::full_args<wide::Dual>(params, x, sx, w, sw, dummy, y, sy,
                                        rows, 32768, 2048, stream);
  }
  if (rows != 782) return -1;
  Wide::Params full{};
  Tail::Params tail{};
  int rc = wide::full_args<wide::GemmHwAccGNoD2Sm>(
      full, x, sx, w, sw, dummy, y, sy, 782, 32768, 2048, stream);
  if (rc) return rc;
  // The last 14 rows start on a scale-layout block boundary.
  constexpr int r = 768;
  rc = narrow::compact_args<narrow::CompactG>(tail, x + r * 1024, sx + r * 128,
      w, sw, dummy, y + r * 8192, sy + r * 1024, 14, 32768, 2048, stream);
  if (rc) return rc;
  return launch(pi05_mixed_gu, 10, 228352, stream, full, tail);
}
}  // namespace flash_rt::pi05
