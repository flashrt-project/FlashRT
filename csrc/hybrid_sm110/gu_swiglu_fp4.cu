// SPDX-License-Identifier: Apache-2.0
//
// MLP gate|up GEMM of R > 16 rows whose epilogue writes the down projection's operand (Thor): one kernel for
// frt_hy_lt_gemm (NVFP4 gate|up -> BF16 [R, 2 I]) followed by frt_hy_silu_mul_quant_static, with the same values bit
// for bit. Per output column c of row r:
//   g = bf16(alpha_g * acc_gate[r, c]),  u = bf16(alpha_u * acc_up[r, c])        (cuBLASLt's BF16 D)
//   v = bf16(bf16(bf16(g / (1 + exp(-g))) * u) * pqs[c])
// then per 16 columns the static-scale NVFP4 quantization of lt_quant_kernel<NVFP4, true>. The BF16 product (two
// I-column halves, 45 MB at 920 x 24576) is neither written nor read back; what the GEMM writes is the FP4 operand
// (an eighth of it) and its block scales.
//
// The GEMM is CUTLASS 4.4.2's SM100 block-scaled kernel (2-SM 256 x 256 tiles, persistent), which on Thor gives the
// accumulators of cuBLASLt's NVFP4 GEMM, with two changes:
//  * the weight [gate (I rows) | up (I rows)] is read through a paired view: virtual row 256 j + 128 h + r is
//    physical row h I + 128 j + r, so tile j's 256 columns are gate block j then up block j (in each 2-SM pair CTA 0
//    loads the gate half, CTA 1 the up half). The weight's block scales are paired the same way. Nothing is copied:
//    the TMA descriptors carry the pairing as extra dimensions.
//  * the epilogue reads gate column c and up column 128 + c of a CTA's accumulators together (32 columns at a time,
//    one TMEM lane = one output row per thread) and stores 16 packed bytes and two block scales per 32 columns.
#ifndef CUTLASS_ENABLE_GDC_FOR_SM100
#define CUTLASS_ENABLE_GDC_FOR_SM100 1   // programmatic dependent launch (griddepcontrol) in the CUTLASS kernel
#endif
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "cutlass/cutlass.h"
#include "cutlass/arch/barrier.h"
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
#include "hybrid_sm110/fast_silu.cuh"

namespace frt_hybrid {
namespace gu_swiglu {

using namespace cute;

// ---------------------------------------------------------------------------------------------------------------
// Mainloop: CUTLASS's block-scaled collective with B and SFB read through the paired view
// ---------------------------------------------------------------------------------------------------------------

// B [2 I, K] (K contiguous, ldb elements per row) seen as (((128, 2), I / 128), K, L)
template <class LdB, class LdL>
CUTE_HOST_DEVICE auto paired_b_layout(int half_blocks, int K, int L, LdB ldb, LdL ldl) {
  return make_layout(
      make_shape(make_shape(make_shape(_128{}, _2{}), half_blocks), K, L),
      make_stride(make_stride(make_stride(ldb, ldb * half_blocks * 128), ldb * 128), _1{}, ldl));
}

// The block scales of B ((32, 4) rows of a 128-row block, then the 2 I / 128 blocks) with the block mode split into
// (2 halves, I / 128 blocks of a half)
template <class LayoutSF>
CUTE_HOST_DEVICE auto paired_sfb_layout(LayoutSF const& lb, int half_blocks) {
  auto blk = stride<0, 1>(lb);
  return make_layout(
      make_shape(make_shape(shape<0, 0>(lb), make_shape(_2{}, half_blocks)), shape<1>(lb), shape<2>(lb)),
      make_stride(make_stride(stride<0, 0>(lb), make_stride(blk * half_blocks, blk)), stride<1>(lb), stride<2>(lb)));
}

template <class Base>
struct PairedBMainloop : Base {
  using typename Base::TiledMma;
  using typename Base::TiledMMA_SF;
  using typename Base::TileShape;
  using typename Base::TileShape_SF;
  using typename Base::SmemLayoutB;
  using typename Base::SmemLayoutSFB;
  using typename Base::SmemLayoutA;
  using typename Base::SmemLayoutSFA;
  using typename Base::GmemTiledCopyB;
  using typename Base::GmemTiledCopySFB;
  using typename Base::TmaInternalElementB;
  using typename Base::ElementSF;
  using typename Base::LayoutSFB;
  using typename Base::StrideB;
  using typename Base::Arguments;
  using typename Base::TensorStorage;
  using typename Base::MainloopPipeline;
  using typename Base::MainloopPipelineState;
  using ClusterShape = typename Base::DispatchPolicy::ClusterShape;
  using BaseParams = typename Base::Params;

  static_assert(cute::is_static_v<ClusterShape>, "static cluster shape only");
  static_assert(size<1>(TileShape{}) == 256 && size<1>(typename Base::CtaShape_MNK{}) == 256,
                "the paired view needs 256-column tiles (128 gate + 128 up)");

  using LayoutB_P = decltype(paired_b_layout(0, 0, 0, int64_t(0), int64_t(0)));
  using LayoutSFB_P = decltype(paired_sfb_layout(LayoutSFB{}, 0));
  using TMA_B_P = decltype(make_tma_atom_B_sm100<TmaInternalElementB>(
      GmemTiledCopyB{}, make_tensor(recast_ptr<TmaInternalElementB>(nullptr), LayoutB_P{}),
      SmemLayoutB{}(_, _, _, cute::Int<0>{}), TileShape{}, TiledMma{}, typename BaseParams::ClusterLayout_VMNK{}));
  using TMA_SFB_P = decltype(make_tma_atom_B_sm100<uint16_t>(
      GmemTiledCopySFB{}, make_tensor(static_cast<ElementSF const*>(nullptr), LayoutSFB_P{}),
      SmemLayoutSFB{}(_, _, _, cute::Int<0>{}), TileShape_SF{}, TiledMMA_SF{},
      typename BaseParams::ClusterLayoutSfb_VMNK{}));

  struct Params {
    BaseParams base;   // A / SFA (and B / SFB through the plain view, unused)
    TMA_B_P tma_load_b;
    TMA_SFB_P tma_load_sfb;
    LayoutSFB_P layout_SFB;
    int half_blocks;
  };

  template <class ProblemShape>
  static Params to_underlying_arguments(ProblemShape const& problem_shape, Arguments const& args, void* workspace,
                                        cutlass::KernelHardwareInfo const& hw_info = cutlass::KernelHardwareInfo{}) {
    Params p;
    p.base = Base::to_underlying_arguments(problem_shape, args, workspace, hw_info);
    auto [M, N, K, L] = append<4>(problem_shape, 1);
    const int hb = N / 256;
    auto cluster_layout_vmnk = tiled_divide(make_layout(ClusterShape{}), make_tile(typename TiledMma::AtomThrID{}));
    auto cluster_layout_sfb_vmnk =
        tiled_divide(make_layout(ClusterShape{}), make_tile(typename TiledMMA_SF::AtomThrID{}));
    Tensor tb = make_tensor(recast_ptr<TmaInternalElementB>(args.ptr_B),
                            paired_b_layout(hb, K, L, get<0>(args.dB), get<2>(args.dB)));
    p.tma_load_b = make_tma_atom_B_sm100<TmaInternalElementB>(GmemTiledCopyB{}, tb, SmemLayoutB{}(_, _, _, Int<0>{}),
                                                              TileShape{}, TiledMma{}, cluster_layout_vmnk);
    p.layout_SFB = paired_sfb_layout(args.layout_SFB, hb);
    Tensor tsfb = make_tensor(args.ptr_SFB, p.layout_SFB);
    p.tma_load_sfb = make_tma_atom_B_sm100<uint16_t>(GmemTiledCopySFB{}, tsfb, SmemLayoutSFB{}(_, _, _, Int<0>{}),
                                                     TileShape_SF{}, TiledMMA_SF{}, cluster_layout_sfb_vmnk);
    p.half_blocks = hb;
    return p;
  }

  template <class ProblemShape>
  static bool can_implement(ProblemShape const& problem_shape, Arguments const& args) {
    auto [M, N, K, L] = append<4>(problem_shape, 1);
    return N % 256 == 0 && Base::can_implement(problem_shape, args);
  }

  CUTLASS_DEVICE
  PairedBMainloop(Params const& params, ClusterShape cluster_shape, uint32_t block_rank_in_cluster)
      : Base(params.base, cluster_shape, block_rank_in_cluster),
        tma_b_(&params.tma_load_b),
        tma_sfb_(&params.tma_load_sfb),
        layout_sfb_p_(params.layout_SFB),
        half_blocks_(params.half_blocks) {}

  CUTLASS_DEVICE void prefetch_tma_descriptors() {
    cute::prefetch_tma_descriptor(this->observed_tma_load_a_->get_tma_descriptor());
    cute::prefetch_tma_descriptor(tma_b_->get_tma_descriptor());
    cute::prefetch_tma_descriptor(this->observed_tma_load_sfa_->get_tma_descriptor());
    cute::prefetch_tma_descriptor(tma_sfb_->get_tma_descriptor());
  }

  // Base::load_init with B and SFB taken through the paired view
  template <class ProblemShape_MNKL>
  CUTLASS_DEVICE auto load_init(ProblemShape_MNKL const& problem_shape_MNKL, TensorStorage& shared_tensors) const {
    using X = Underscore;
    auto [M, N, K, L] = problem_shape_MNKL;

    Tensor mA_mkl = this->observed_tma_load_a_->get_tma_tensor(make_shape(M, K, L));
    Tensor mB_nkl = tma_b_->get_tma_tensor(make_shape(make_shape(make_shape(_128{}, _2{}), half_blocks_), K, L));
    Tensor gA_mkl = local_tile(mA_mkl, TileShape{}, make_coord(_, _, _), Step<_1, X, _1>{});
    Tensor gB_nkl = local_tile(mB_nkl, TileShape{}, make_coord(_, _, _), Step<X, _1, _1>{});

    Tensor mSFA_mkl = this->observed_tma_load_sfa_->get_tma_tensor(shape(this->layout_SFA_));
    Tensor mSFB_nkl = tma_sfb_->get_tma_tensor(shape(layout_sfb_p_));
    Tensor gSFA_mkl = local_tile(mSFA_mkl, TileShape{}, make_coord(_, _, _), Step<_1, X, _1>{});
    Tensor gSFB_nkl = local_tile(mSFB_nkl, TileShape_SF{}, make_coord(_, _, _), Step<X, _1, _1>{});

    ThrMMA cta_mma = TiledMma{}.get_slice(blockIdx.x % size(typename TiledMma::AtomThrID{}));
    Tensor tCgA_mkl = cta_mma.partition_A(gA_mkl);
    Tensor tCgB_nkl = cta_mma.partition_B(gB_nkl);

    Tensor sA = make_tensor(make_smem_ptr(shared_tensors.smem_A.begin()), SmemLayoutA{});
    Tensor sB = make_tensor(make_smem_ptr(shared_tensors.smem_B.begin()), SmemLayoutB{});

    ThrMMA cta_mma_sfb = TiledMMA_SF{}.get_slice(blockIdx.x % size(typename TiledMMA_SF::AtomThrID{}));
    Tensor tCgSFA_mkl = cta_mma.partition_A(gSFA_mkl);
    Tensor tCgSFB_nkl = cta_mma_sfb.partition_B(gSFB_nkl);

    Tensor sSFA = make_tensor(make_smem_ptr(shared_tensors.smem_SFA.begin()), SmemLayoutSFA{});
    Tensor sSFB = make_tensor(make_smem_ptr(shared_tensors.smem_SFB.begin()), SmemLayoutSFB{});

    Layout cta_layout_mnk = make_layout(this->cluster_shape_);
    Layout cta_layout_vmnk = tiled_divide(cta_layout_mnk, make_tile(typename TiledMma::AtomThrID{}));
    auto cta_coord_vmnk = cta_layout_vmnk.get_flat_coord(this->block_rank_in_cluster_);
    Layout cta_layout_sfb_vmnk = tiled_divide(cta_layout_mnk, make_tile(typename TiledMMA_SF::AtomThrID{}));
    auto cta_coord_sfb_vmnk = cta_layout_sfb_vmnk.get_flat_coord(this->block_rank_in_cluster_);

    auto [tAgA_mkl, tAsA] = tma_partition(*this->observed_tma_load_a_, get<2>(cta_coord_vmnk),
                                          make_layout(size<2>(cta_layout_vmnk)), group_modes<0, 3>(sA),
                                          group_modes<0, 3>(tCgA_mkl));
    auto [tBgB_nkl, tBsB] = tma_partition(*tma_b_, get<1>(cta_coord_vmnk), make_layout(size<1>(cta_layout_vmnk)),
                                          group_modes<0, 3>(sB), group_modes<0, 3>(tCgB_nkl));
    auto [tAgSFA_mkl, tAsSFA] = tma_partition(*this->observed_tma_load_sfa_, get<2>(cta_coord_vmnk),
                                              make_layout(size<2>(cta_layout_vmnk)), group_modes<0, 3>(sSFA),
                                              group_modes<0, 3>(tCgSFA_mkl));
    auto [tBgSFB_nkl, tBsSFB] = tma_partition(*tma_sfb_, get<1>(cta_coord_sfb_vmnk),
                                              make_layout(size<1>(cta_layout_sfb_vmnk)), group_modes<0, 3>(sSFB),
                                              group_modes<0, 3>(tCgSFB_nkl));

    uint16_t mcast_mask_a = create_tma_multicast_mask<2>(cta_layout_vmnk, cta_coord_vmnk);
    uint16_t mcast_mask_b = create_tma_multicast_mask<1>(cta_layout_vmnk, cta_coord_vmnk);
    uint16_t mcast_mask_sfa = create_tma_multicast_mask<2>(cta_layout_vmnk, cta_coord_vmnk);
    uint16_t mcast_mask_sfb = create_tma_multicast_mask<1>(cta_layout_sfb_vmnk, cta_coord_sfb_vmnk);

    return typename Base::template LoadParams<decltype(size<3>(gA_mkl)), decltype(tAgA_mkl), decltype(tBgB_nkl),
                                              decltype(tAsA), decltype(tBsB), decltype(tAgSFA_mkl),
                                              decltype(tBgSFB_nkl), decltype(tAsSFA), decltype(tBsSFB)>{
        size<3>(gA_mkl), tAgA_mkl, tBgB_nkl, tAsA, tBsB, tAgSFA_mkl, tBgSFB_nkl, tAsSFA, tBsSFB,
        mcast_mask_a, mcast_mask_b, mcast_mask_sfa, mcast_mask_sfb};
  }

  // Base::load with B and SFB through the paired view
  template <class LoadParams, class TileCoordMNKL, class KTileIterator>
  CUTLASS_DEVICE auto load(MainloopPipeline mainloop_pipeline, MainloopPipelineState mainloop_pipe_producer_state,
                           LoadParams const& load_inputs, TileCoordMNKL const& cta_coord_mnkl,
                           KTileIterator k_tile_iter, int k_tile_count) {
    auto [unused_k_tiles, tAgA_mkl, tBgB_nkl, tAsA, tBsB, tAgSFA_mkl, tBgSFB_nkl, tAsSFA, tBsSFB, mcast_mask_a,
          mcast_mask_b, mcast_mask_sfa, mcast_mask_sfb] = load_inputs;

    Tensor tAgA = tAgA_mkl(_, get<0>(cta_coord_mnkl) / size(typename TiledMma::AtomThrID{}), _, get<3>(cta_coord_mnkl));
    Tensor tBgB = tBgB_nkl(_, get<1>(cta_coord_mnkl), _, get<3>(cta_coord_mnkl));
    Tensor tAgSFA =
        tAgSFA_mkl(_, get<0>(cta_coord_mnkl) / size(typename TiledMma::AtomThrID{}), _, get<3>(cta_coord_mnkl));
    Tensor tBgSFB = tBgSFB_nkl(_, get<1>(cta_coord_mnkl), _, get<3>(cta_coord_mnkl));

    auto barrier_token = mainloop_pipeline.producer_try_acquire(mainloop_pipe_producer_state);
    CUTLASS_PRAGMA_NO_UNROLL
    while (k_tile_count > 0) {
      mainloop_pipeline.producer_acquire(mainloop_pipe_producer_state, barrier_token);
      using BarrierType = typename MainloopPipeline::ProducerBarrierType;
      BarrierType* tma_barrier = mainloop_pipeline.producer_get_barrier(mainloop_pipe_producer_state);
      int write_stage = mainloop_pipe_producer_state.index();
      ++mainloop_pipe_producer_state;
      barrier_token = mainloop_pipeline.producer_try_acquire(mainloop_pipe_producer_state);
      if (cute::elect_one_sync()) {
        copy(this->observed_tma_load_a_->with(*tma_barrier, mcast_mask_a), tAgA(_, *k_tile_iter), tAsA(_, write_stage));
        copy(tma_b_->with(*tma_barrier, mcast_mask_b), tBgB(_, *k_tile_iter), tBsB(_, write_stage));
        copy(this->observed_tma_load_sfa_->with(*tma_barrier, mcast_mask_sfa), tAgSFA(_, *k_tile_iter),
             tAsSFA(_, write_stage));
        copy(tma_sfb_->with(*tma_barrier, mcast_mask_sfb), tBgSFB(_, *k_tile_iter), tBsSFB(_, write_stage));
      }
      --k_tile_count;
      ++k_tile_iter;
    }
    return cute::make_tuple(mainloop_pipe_producer_state, k_tile_iter);
  }

 protected:
  TMA_B_P const* tma_b_{nullptr};
  TMA_SFB_P const* tma_sfb_{nullptr};
  LayoutSFB_P layout_sfb_p_;
  int half_blocks_;
};

// ---------------------------------------------------------------------------------------------------------------
// SiLU of a BF16 value, rounded to BF16
// ---------------------------------------------------------------------------------------------------------------

// silu_bf16 (hybrid_sm110/fast_silu.cuh) against the exact form, every BF16 input
__global__ void silu_bf16_check_kernel(int* mismatches) {
  const uint32_t bits = blockIdx.x * blockDim.x + threadIdx.x;
  const float g = __uint_as_float(bits << 16);
  const float exact = round_bf16(g / (1.f + expf(-g))), fast = silu_bf16(g);
  const bool same = (exact != exact && fast != fast) || __float_as_uint(exact) == __float_as_uint(fast);
  if (!same) atomicAdd(mismatches, 1);
}

// ---------------------------------------------------------------------------------------------------------------
// Epilogue: SwiGLU + static-scale NVFP4 quantization straight from TMEM
// ---------------------------------------------------------------------------------------------------------------

struct EpiParams {
  const float* alpha_g = nullptr;   // device: gate accumulators' multiplier (cuBLASLt's alpha of the gate segment)
  const float* alpha_u = nullptr;   // device: up accumulators' multiplier
  const __nv_bfloat16* pqs = nullptr;   // [I] AWQ input scale of the down projection
  const float* gscale = nullptr;        // static global scale of the down projection's NVFP4 operand
  uint8_t* xq = nullptr;                // [rows, I / 2] packed E2M1
  uint8_t* xsf = nullptr;               // block scales, 128 x 4 tiled (kb_tiles groups of 4 per 128 rows)
  float* xscale = nullptr;
  float* alpha_out = nullptr;           // [4] the down GEMM's segment multipliers (gscale * seg)
  float seg[4] = {1.f, 1.f, 1.f, 1.f};
  int kb_tiles = 0;                     // (I / 16 + 3) / 4
};

class SwiGluQuantEpilogue {
 public:
  // N 64: the two 256-column TMEM accumulator buffers overlap in 64 columns (the rest of the 512 hold the block
  // scales), which the epilogue consumes first
  using EpilogueTile = Shape<_128, _64>;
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
    return args.alpha_g && args.alpha_u && args.pqs && args.gscale && args.xq && args.xsf && args.xscale &&
           args.alpha_out;
  }

  CUTLASS_DEVICE SwiGluQuantEpilogue(Params const& params, SharedStorage&) : params(params) {}

  template <bool ReuseTmem = false, class LoadPipeline, class LoadPipelineState, class AccumulatorPipeline,
            class AccumulatorPipelineState, class ProblemShapeMNKL, class TileShapeMNK, class TileCoordMNKL,
            class AccEngine, class AccLayout>
  CUTLASS_DEVICE auto operator()(LoadPipeline, LoadPipelineState load_pipe_consumer_state,
                                 AccumulatorPipeline acc_pipeline, AccumulatorPipelineState acc_pipe_consumer_state,
                                 ProblemShapeMNKL problem_shape_mnkl, TileShapeMNK, TileCoordMNKL cta_coord_mnkl,
                                 cute::Tensor<AccEngine, AccLayout> const& accumulators, SharedStorage&) {
    static_assert(is_tmem<AccEngine>::value, "accumulators in TMEM");
    const int M = get<0>(problem_shape_mnkl);
    const int Mp = (M + 127) / 128 * 128;               // rows with block scales (the operand's padding)
    const int I = get<1>(problem_shape_mnkl) / 2;
    const int j = get<1>(cta_coord_mnkl);               // output columns 128 j ..
    // (CTA_M, CTA_N) accumulators in column groups of 32: gate groups 0..3, up groups 4..7
    Tensor tAcc = accumulators(make_coord(_, _), _0{}, _0{});
    Tensor tAcc_g = flat_divide(tAcc, Shape<_128, _32>{});              // (128, 32, 1, 8)
    Tensor cAcc_g = flat_divide(make_identity_tensor(shape(tAcc)), Shape<_128, _32>{});
    auto tiled_t2r = make_tmem_copy(SM100_TMEM_LOAD_32dp32b32x{}, tAcc_g(_, _, _0{}, _0{}));
    auto thr_t2r = tiled_t2r.get_slice(threadIdx.x % 128);
    Tensor tTR_tAcc = thr_t2r.partition_S(tAcc_g);                      // (T2R, 1, 1, 1, 8)
    Tensor tTR_cAcc = thr_t2r.partition_D(cAcc_g);
    const int row_in_cta = get<0>(tTR_cAcc(0));
    const int r = get<0>(cta_coord_mnkl) * 128 + row_in_cta;
    Tensor rG = make_tensor<float>(shape(tTR_cAcc(_, _, _, _0{}, 0)));   // 32 columns of this thread's row
    Tensor rU = make_tensor<float>(shape(tTR_cAcc(_, _, _, _0{}, 0)));

    const float ag = *params.alpha_g, au = *params.alpha_u, s = *params.gscale;
    if (j == 0 && r == 0) {
      params.xscale[0] = s;
#pragma unroll
      for (int i = 0; i < 4; ++i) params.alpha_out[i] = s * params.seg[i];
    }
    // TMEM buffer 0 is overlapped by buffer 1 in its last 64 columns (up groups 6, 7), buffer 1 by buffer 0 in its
    // first 64 (gate groups 0, 1). Those two groups are loaded first and the buffer released to the MMA right away
    // (the next tile's MMA then runs under this epilogue's arithmetic); the rest of the buffer is never overwritten
    // before this epilogue ends (the next MMA into it waits for the next epilogue's release).
    static_assert(ReuseTmem, "256-column accumulators: one overlapped TMEM buffer pair");
    // A group as the BF16 products the GEMM would store: bf16(alpha * acc), two per register
    auto ldpk = [&](int grp, float a, uint32_t (&dst)[16]) {
      copy(tiled_t2r, tTR_tAcc(_, _, _, _0{}, grp), rG);
      cutlass::arch::fence_view_async_tmem_load();
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < 16; ++i) dst[i] = pack_bf16x2(a * rG(2 * i), a * rG(2 * i + 1));
    };
    const GroupCtx ctx{r, M, Mp, I, j, s};
    uint32_t h0[16], h1[16], gb[16], ub[16];
    const bool reverse = acc_pipe_consumer_state.phase() == 0;
    if (reverse) { ldpk(6, au, h0); ldpk(7, au, h1); } else { ldpk(0, ag, h0); ldpk(1, ag, h1); }
    acc_pipeline.consumer_release(acc_pipe_consumer_state);   // the next tile's MMA runs under the arithmetic
    ++acc_pipe_consumer_state;
    // one copy of the arithmetic (unrolled per group it would not fit the instruction cache)
    CUTLASS_PRAGMA_NO_UNROLL
    for (int it = 0; it < 4; ++it) {
      const int c = reverse ? 3 - it : it;
      if (reverse) {   // held: up groups 7 then 6
        ldpk(c, ag, gb);
        if (it >= 2) {
          ldpk(c + 4, au, ub);
        } else {
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < 16; ++i) ub[i] = it == 0 ? h1[i] : h0[i];
        }
      } else {         // held: gate groups 0 then 1
        ldpk(c + 4, au, ub);
        if (it >= 2) {
          ldpk(c, ag, gb);
        } else {
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < 16; ++i) gb[i] = it == 0 ? h0[i] : h1[i];
        }
      }
      group(ctx, gb, ub, c);
    }
    return cute::make_tuple(acc_pipe_consumer_state, load_pipe_consumer_state);
  }

 private:
  struct GroupCtx {
    int r, M, Mp, I, j;
    float s;
  };

  // Output columns 128 j + 32 c .. + 32 of row r from the 32 BF16 gate / up products (two per register)
  CUTLASS_DEVICE void group(GroupCtx const& x, uint32_t const (&gb)[16], uint32_t const (&ub)[16], int c) const {
    const int col0 = 128 * x.j + 32 * c;
    if (x.r >= x.Mp) return;
    uint16_t sf2 = 0;
    if (x.r < x.M) {
      uint32_t pq[16];
      const uint4* pv = reinterpret_cast<const uint4*>(params.pqs + col0);
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint4 t = __ldg(pv + q);
        pq[4 * q] = t.x; pq[4 * q + 1] = t.y; pq[4 * q + 2] = t.z; pq[4 * q + 3] = t.w;
      }
      uint32_t packed[4];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float v[16];
        float bm = 0.f;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
          const int e = (16 * h + k) >> 1;
          const float g = (k & 1) ? bf16hi(gb[e]) : bf16lo(gb[e]);
          const float u = (k & 1) ? bf16hi(ub[e]) : bf16lo(ub[e]);
          const float m = round_bf16(silu_bf16(g) * u);
          v[k] = round_bf16(m * ((k & 1) ? bf16hi(pq[e]) : bf16lo(pq[e])));
          bm = fmaxf(bm, fabsf(v[k]));
        }
        const uint8_t sq = cvt_e4m3(bm / 6.f / x.s);
        const float sd = e4m3_to_f32(sq) * x.s;
        const float inv = sd > 0.f ? 1.f / sd : 0.f;
#pragma unroll
        for (int k = 0; k < 16; ++k) v[k] *= inv;
        packed[2 * h] = cvt_e2m1x8(v);
        packed[2 * h + 1] = cvt_e2m1x8(v + 8);
        sf2 |= (uint16_t)sq << (8 * h);
      }
      *reinterpret_cast<uint4*>(params.xq + (size_t)x.r * (x.I / 2) + col0 / 2) =
          make_uint4(packed[0], packed[1], packed[2], packed[3]);
    }
    *reinterpret_cast<uint16_t*>(params.xsf + sf_offset(x.r, col0 / 16, params.kb_tiles)) = sf2;
  }

  Params const& params;
};

// ---------------------------------------------------------------------------------------------------------------
// Kernel
// ---------------------------------------------------------------------------------------------------------------

using ElementA = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using ElementB = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using MmaTileShape = Shape<_256, _256, _256>;
using ClusterShape = Shape<_2, _1, _1>;   // (4, 1, 1) multicasts the weight to two pairs: 396 vs 337 us at 920 rows
using Epilogue = cutlass::epilogue::collective::detail::Sm100TmaWarpSpecializedAdapter<SwiGluQuantEpilogue>;
using StockMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm100, cutlass::arch::OpClassBlockScaledTensorOp, ElementA, cutlass::layout::RowMajor, 32,
    ElementB, cutlass::layout::ColumnMajor, 32, float, MmaTileShape, ClusterShape,
    cutlass::gemm::collective::StageCountAutoCarveout<0>,
    cutlass::gemm::KernelTmaWarpSpecialized2SmNvf4Sm100>::CollectiveOp;
using Mainloop = PairedBMainloop<StockMainloop>;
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

}  // namespace gu_swiglu
}  // namespace frt_hybrid

using namespace frt_hybrid;

// Number of BF16 inputs (of all 65536) on which the epilogue's SiLU differs from the accurate form (expected 0).
extern "C" int frt_hy_silu_bf16_mismatches(int* mismatches_dev, cudaStream_t s) {
  cudaMemsetAsync(mismatches_dev, 0, sizeof(int), s);
  gu_swiglu::silu_bf16_check_kernel<<<256, 256, 0, s>>>(mismatches_dev);
  return (int)cudaGetLastError();
}

// x / x_sf: the gate|up NVFP4 operand [M, K] (static scale) and its tiled block scales; w / w_sf: the weight
// [gate (I rows) | up (I rows)] with its tiled block scales; alpha_g / alpha_u: device multipliers of the two halves
// (cuBLASLt's alpha of each segment). Writes the down projection's operand: xq [M, I / 2], xsf (rows padded to 128,
// padding rows zero scales), xscale = *gscale, alpha_out[i] = *gscale * seg_scale[i]. Requires I % 128 == 0,
// K % 256 == 0. Returns 0, or a nonzero status (CUTLASS's in the low bits).
extern "C" int frt_hy_gu_swiglu_fp4(const void* x, const void* x_sf, const void* w, const void* w_sf,
                                    const float* alpha_g, const float* alpha_u, const void* pqs, const float* gscale,
                                    void* xq, void* xsf, float* xscale, float* alpha_out, const float* seg_scale,
                                    int M, int I, int K, cudaStream_t s, int pdl) {
  using namespace frt_hybrid::gu_swiglu;
  if (M <= 0 || I % 128 || K % 256) return 1;
  const int N = 2 * I;
  using K_ = Gemm::GemmKernel;
  using Cfg = typename StockMainloop::Sm1xxBlkScaledConfig;
  auto sA = cutlass::make_cute_packed_stride(typename K_::StrideA{}, {M, K, 1});
  auto sB = cutlass::make_cute_packed_stride(typename K_::StrideB{}, {N, K, 1});
  auto lA = Cfg::tile_atom_to_shape_SFA(make_shape(M, N, K, 1));
  auto lB = Cfg::tile_atom_to_shape_SFB(make_shape(M, N, K, 1));
  using EA = cutlass::float_e2m1_t;
  using SF = cutlass::float_ue4m3_t;
  EpiParams ep;
  ep.alpha_g = alpha_g;
  ep.alpha_u = alpha_u;
  ep.pqs = reinterpret_cast<const __nv_bfloat16*>(pqs);
  ep.gscale = gscale;
  ep.xq = reinterpret_cast<uint8_t*>(xq);
  ep.xsf = reinterpret_cast<uint8_t*>(xsf);
  ep.xscale = xscale;
  ep.alpha_out = alpha_out;
  for (int i = 0; i < 4; ++i) ep.seg[i] = seg_scale ? seg_scale[i] : 1.f;
  ep.kb_tiles = (I / 16 + 3) / 4;
  typename Gemm::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm,
                                {M, N, K, 1},
                                {(EA const*)x, sA, (EA const*)w, sB, (SF const*)x_sf, lA, (SF const*)w_sf, lB},
                                ep};
  args.hw_info.sm_count = sm_count();
  // tiles of one weight block (all row tiles) run together: the block is read from DRAM once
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
