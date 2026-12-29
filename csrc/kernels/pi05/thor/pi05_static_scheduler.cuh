#pragma once
// Include after the TU has selected its CUTLASS dependency protocol.
namespace flash_rt::pi05 {
enum class Job { Qkv, Full, Tail };
template<Job J> struct StaticTiles {};
}  // namespace flash_rt::pi05

namespace cutlass::gemm::kernel::detail {
using flash_rt::pi05::Job;

// Every warp role enumerates the same sequence. There is no cancellation
// query or scheduler pipeline advancement. Preserve CUTLASS coordinate mapping
// for QKV, where cluster zero alone has a second tile.
template<Job J, class Cluster, uint32_t Stages>
struct Pi05Scheduler : PersistentTileSchedulerSm100<Cluster, Stages> {
  using Base = PersistentTileSchedulerSm100<Cluster, Stages>;
  using Base::Base;
  using Work = typename Base::WorkTileInfo;
  static constexpr bool IsDynamicPersistent = false;
  int cursor = 0;

  CUTLASS_DEVICE Work locate(int index) {
    if constexpr (J == Job::Qkv) {
      return this->swizzle_and_rasterize(blockIdx.x, index, 0, index < 10, 0, 0);
    } else {
      constexpr bool tail = J == Job::Tail;
      Work work{};
      work.is_valid_tile = index < (tail ? 128 : 384);
      work.M_idx = 2 * (tail ? index : index % 3) + int(blockIdx.x);
      work.N_idx = tail ? 0 : index / 3;
      work.L_idx = 0;
      return work;
    }
  }

  template<class Shape>
  CUTLASS_DEVICE Work initial_work_tile_info(Shape) {
    cursor = int(blockIdx.y) - (J == Job::Tail ? 8 : 0);
    return locate(cursor);
  }

  template<class Pipeline, class State>
  CUTLASS_DEVICE auto fetch_next_work(Work, Pipeline&, State) {
    cursor += (J == Job::Qkv ? 9 : J == Job::Full ? 8 : 2);
    return cute::make_tuple(locate(cursor), false);
  }
};

template<Job J, class Tile, class Cluster, uint32_t Stages>
struct TileSchedulerSelector<flash_rt::pi05::StaticTiles<J>, arch::Sm100, Tile, Cluster, Stages> {
  using Scheduler = Pi05Scheduler<J, Cluster, Stages>;
};
}  // namespace cutlass::gemm::kernel::detail

namespace flash_rt::pi05 {
template<class Kernel, class... Args>
int launch(Kernel fn, int pairs, int bytes, cudaStream_t stream, Args... args) {
  auto err = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
  if (err != cudaSuccess) return int(err);
  cudaLaunchAttribute attrs[2] = {};
  attrs[0].id = cudaLaunchAttributeClusterDimension;
  attrs[0].val.clusterDim = {2, 1, 1};
  attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[1].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{};
  cfg.attrs = attrs;
  cfg.numAttrs = 2;
  cfg.gridDim = dim3(2, pairs);
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = bytes;
  cfg.stream = stream;
  return int(cudaLaunchKernelEx(&cfg, fn, args...));
}
}  // namespace flash_rt::pi05
