// Early-B owns its grid dependency wait. Never include its policy in the
// ordinary encoder GEMM translation unit.
#include "pi05_cutlass_fp4_gemm_variants_earlyb.cuh"
#include "pi05_static_scheduler.cuh"
namespace flash_rt::pi05 {
using Qkv = fp4::variants_earlyb::Variant<cute::Shape<cute::_256,cute::_64,cute::_256>,
    cute::Shape<cute::_2,cute::_1,cute::_1>,false,0,true,3,true,false,StaticTiles<Job::Qkv>>;
using Projection = Qkv::GemmKernel;
static_assert(Projection::SharedStorageSize <= 223232 && Projection::MaxThreadsPerBlock == 256);

__global__ __launch_bounds__(256,1)
void pi05_qkv_nine(const __grid_constant__ Projection::Params params) {
  extern __shared__ __align__(128) char storage[];
  Projection{}(params, storage);
}


int qkv_nine(const void* x, const void* sx, const void* w, const void* sw,
             void* out, cudaStream_t stream) {
  using namespace cute;
  using namespace fp4;
  constexpr int M = 2560, N = 10, K = 1024;
  const void *A = w, *B = x, *SFA = sw, *SFB = sx;
  void* D = out;
  constexpr float alpha = 1.0f, beta = 0.0f;
    auto stride_A = cutlass::make_cute_packed_stride(Qkv::StrideA{}, {M, K, 1});
    auto stride_B = cutlass::make_cute_packed_stride(Qkv::StrideB{}, {N, K, 1});
    auto stride_C = cutlass::make_cute_packed_stride(Qkv::StrideC{}, {M, N, 1});
    auto stride_D = cutlass::make_cute_packed_stride(Qkv::StrideD{}, {M, N, 1});
    auto layout_SFA = Qkv::Sm1xxBlkScaledConfig::tile_atom_to_shape_SFA(make_shape(M, N, K, 1));
    auto layout_SFB = Qkv::Sm1xxBlkScaledConfig::tile_atom_to_shape_SFB(make_shape(M, N, K, 1));
    using EA = typename Qkv::ElementA::DataType; using SA = typename Qkv::ElementA::ScaleFactorType;
    using EB = typename Qkv::ElementB::DataType; using SB = typename Qkv::ElementB::ScaleFactorType;
    typename Qkv::Gemm::Arguments args{
        cutlass::gemm::GemmUniversalMode::kGemm, {M, N, K, 1},
        { reinterpret_cast<EA const*>(A), stride_A, reinterpret_cast<EB const*>(B), stride_B,
          reinterpret_cast<SA const*>(SFA), layout_SFA, reinterpret_cast<SB const*>(SFB), layout_SFB },
        { {alpha, beta}, reinterpret_cast<Qkv::ElementC*>(D), stride_C, reinterpret_cast<Qkv::ElementD*>(D), stride_D }
    };
    args.mainloop.weight_evict_first = pi05_get_weight_evict_first();
  args.hw_info.sm_count = 20;
  if (Qkv::Gemm::can_implement(args) != cutlass::Status::kSuccess) return -11;
  if (Qkv::Gemm::get_workspace_size(args)) return -12;
  return launch(pi05_qkv_nine, 9, 223232, stream, Projection::to_underlying_arguments(args, nullptr));
}
}  // namespace flash_rt::pi05
