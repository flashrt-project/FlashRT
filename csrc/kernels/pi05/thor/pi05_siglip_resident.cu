// ============================================================================
//  FlashRT — activation-resident NVFP4 GEMM with fused bias + GELU + NVFP4
//  output (sm_100 / sm_110, 2-SM UMMA).
//
//  Why: with M = 768 and K = 1152 the tiled kernel is bound by operand ingest,
//  every 128x128 tile loads its activation rows and its weight columns again
//  (about 34 MB through the SMs for 3 MB of operands). Here a pair of CTAs owns
//  256 activation rows for the whole kernel: the rows and their block scales
//  are loaded once (148 KB per pair) and stay in smem / TMEM, only the weights
//  stream through a 3-stage ring. Jobs are (row group, 128-column tile) in
//  group-major order, each pair takes a contiguous range, so with 3 groups and
//  9 pairs every pair streams one third of the weights.
//
//  Layouts, TMA descriptors, the UMMA atom and the scale-factor smem -> TMEM
//  copies come from the CUTLASS sm100 block-scaled collective; the schedule and
//  the epilogue are ours. The epilogue computes exactly what the stock fused
//  epilogue does, with the CUTLASS functors (per-column bias, GELU_taylor,
//  amax / 6 -> ue4m3 block scale, e2m1), so the output is bit-identical to
//  cutlass_fp4_gemm_bias_gelu_fp4out. Five things in it are deliberate:
//    * the GELU runs on 16 values at a time (structure of arrays). One value
//      at a time, every tanh.approx result is needed by the very next
//      instruction and the warp stalls for the MUFU latency on each element;
//    * one 16-block at a time, never the whole row part: the 128 accumulators
//      of a thread plus a second array of that size do not fit the register
//      file. For the same reason the block loop has no early exit: the
//      accumulator registers must keep static indices;
//    * the packed output goes to smem and leaves with one TMA store per tile.
//      A thread owns a row, so a direct global store from a warp touches 32
//      different cache lines per instruction;
//    * the bias is copied to smem once per CTA. A global read per tile is a
//      round trip to L2 for every warp, and to DRAM once the weights of other
//      layers have pushed the bias out of L2;
//    * the staged bytes of a tile are written after its block loop. A store to
//      smem inside the loop orders the later bias reads (smem too) behind it.
// ============================================================================
#include "pi05_pdl.cuh"

#include <cuda_fp16.h>
#include <cstdint>
#include <cute/tensor.hpp>
#include <cute/arch/tmem_allocator_sm100.hpp>
#include <cute/arch/cluster_sm90.hpp>
#include <cutlass/cutlass.h>
#include <cutlass/arch/barrier.h>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/detail/sm100_blockscaled_layout.hpp>
#include <cutlass/detail/sm100_tmem_helper.hpp>
#include <cutlass/util/packed_stride.hpp>
#include <cutlass/epilogue/thread/activation.h>
#include <cutlass/epilogue/fusion/sm100_visitor_store_tma_warpspecialized.hpp>

namespace flash_rt {
namespace fp4 {
namespace ares_bias_gelu {
using namespace cute;

constexpr int BM = 256, BMC = 128, BN = 128;                  // pair tile: 256 rows (128 per CTA) x 128 columns
constexpr int BK = 384, KTILES = 3, KRES = BK * KTILES;       // K = 1152 resident as three 384-wide stages
constexpr int BSTAGES = KTILES;                               // weight ring: stage == k-tile
constexpr int NT = 6 * 32;                                    // warp 0 TMA producer, warp 1 MMA, warps 2..5 epilogue
constexpr int NT_EPI = 4 * 32;
constexpr uint32_t ACC_COLS = 128;                            // one 128x128 fp32 accumulator, two of them alternate
constexpr uint32_t TMEM_COLS = 512;
constexpr int MAXN = 8192;                                    // widest layer (the bias is staged in smem)

using ElementA = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using ElementB = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using TileShapeT = Shape<Int<BM>, Int<BN>, Int<BK>>;
using ClusterT = Shape<_2, _1, _1>;
template <int S> using MainS = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm100, cutlass::arch::OpClassBlockScaledTensorOp,
    ElementA, cutlass::layout::RowMajor, 32, ElementB, cutlass::layout::ColumnMajor, 32,
    float, TileShapeT, ClusterT, cutlass::gemm::collective::StageCount<S>,
    cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;
using MainK = MainS<KTILES>;    // its per-stage layouts stacked KTILES deep = the resident A / SFA, and the B / SFB ring
using TiledMma = typename MainK::TiledMma;
using SmemLayoutA = typename MainK::SmemLayoutA;
using SmemLayoutSFA = typename MainK::SmemLayoutSFA;
using SmemLayoutB = typename MainK::SmemLayoutB;
using SmemLayoutSFB = typename MainK::SmemLayoutSFB;
using SmemLayoutAtomSFA = typename MainK::SmemLayoutAtomSFA;
using SmemLayoutAtomSFB = typename MainK::SmemLayoutAtomSFB;
using ElementSF = typename MainK::ElementSF;
using ElemA = cutlass::float_e2m1_t;
using Params = typename MainK::Params;
static_assert(cosize_v<SmemLayoutA> == BMC * KRES, "A layout (per CTA)");
static_assert(size(typename TiledMma::AtomThrID{}) == 2, "2-SM atom");
static_assert(size<3>(SmemLayoutB{}) == BSTAGES, "B stages");

// packed NVFP4 output staged in smem (row-major, 128 rows x BN/2 bytes) and written with one TMA store per tile
using SmemLayoutOut = Layout<Shape<Int<BMC>, Int<BN / 2>>, Stride<Int<BN / 2>, _1>>;
using StrideOut = Stride<int64_t, _1>;
using TmaStoreOut = decltype(make_tma_copy(SM90_TMA_STORE{}, make_tensor(make_gmem_ptr(static_cast<uint8_t*>(nullptr)), make_shape(int32_t(0), int32_t(0)), StrideOut{}), SmemLayoutOut{}));
struct OutParams { TmaStoreOut tma_store; };

struct alignas(1024) Smem {
  alignas(1024) uint8_t a[cosize_v<SmemLayoutA> / 2];       // this CTA's 128 rows, all of K
  alignas(1024) uint8_t b[cosize_v<SmemLayoutB> / 2];       // per-CTA half tiles of the weight ring
  alignas(128) uint8_t sfa[cosize_v<SmemLayoutSFA>];
  alignas(128) uint8_t sfb[cosize_v<SmemLayoutSFB>];
  alignas(128) uint8_t outp[2][BMC * (BN / 2)];             // staged packed rows, one buffer per accumulator
  alignas(16) __half bias[MAXN];                            // the whole bias, read from global memory once
  alignas(8) uint64_t bar_a, bar_a_empty;
  uint64_t bar_full[BSTAGES], bar_empty[BSTAGES];
  uint64_t bar_acc_full[2], bar_acc_free[2];
  uint32_t tmem_base;
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void tc_fence_after()  { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void tc_fence_before() { asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void bar_epi() { asm volatile("bar.sync 1, %0;" :: "n"(NT_EPI) : "memory"); }
__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_arrive_remote(uint64_t* bar, uint32_t cta_rank) {   // same offset in another CTA of the cluster
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(cute::set_block_rank(smem_u32(bar), cta_rank)) : "memory");
}
__device__ __forceinline__ uint32_t mbar_test(uint64_t* bar, uint32_t parity) {   // never suspends
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(smem_u32(bar)), "r"(parity) : "memory");
  return ok;
}
__device__ __forceinline__ uint32_t mbar_try(uint64_t* bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(smem_u32(bar)), "r"(parity) : "memory");
  return ok;
}
// Parking wait. The handoff waits stay on try_wait on purpose: polling them with test_wait burns issue slots the
// epilogue needs.
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) { while (!mbar_try(bar, parity)) {} }
// CUTLASS SFA tile-atom layout (K-major, atom (32,4)x(16,4)) closed form: row r, block blk, nb4 = groups of four
// blocks per row (rounded up)
__device__ __forceinline__ size_t sf_idx_out(int r, int blk, int nb4) {
  return (size_t(r >> 7) * nb4 + (blk >> 2)) * 512 + (r & 31) * 16 + ((r >> 5) & 3) * 4 + (blk & 3);
}

__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(NT, 1)
ares_bias_gelu_fp4out_kernel(const __grid_constant__ Params params, const __grid_constant__ OutParams oparams,
                             uint8_t* __restrict__ o_sf, const half* __restrict__ bias, float alpha, float norm_constant,
                             int M, int N, int K, int npairs) {
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t base_u32 = smem_u32(smem_raw);
  Smem& sm = *reinterpret_cast<Smem*>(smem_raw + ((1024u - (base_u32 & 1023u)) & 1023u));
  const int tid = threadIdx.x, warp = tid >> 5;
  const uint32_t rank = cute::block_rank_in_cluster();  // 0 = leader (issues the MMAs), 1 = peer
  const bool leader = (rank == 0);
  // jobs = (256-row group, 128-column tile) in group-major order; pair p owns a contiguous range; A is reloaded per group
  const int ngroups = M / BM, ntiles = (N + BN - 1) / BN, njobs = ngroups * ntiles;   // the last column tile may be partial
  const int pair = blockIdx.x / 2;
  const int j0 = pair * njobs / npairs, j1 = (pair + 1) * njobs / npairs;

  if (tid == 0) {
    mbar_init(&sm.bar_a, 1); mbar_init(&sm.bar_a_empty, 1);
    for (int s = 0; s < BSTAGES; ++s) { mbar_init(&sm.bar_full[s], 1); mbar_init(&sm.bar_empty[s], 1); }
    for (int b = 0; b < 2; ++b) { mbar_init(&sm.bar_acc_full[b], 1); mbar_init(&sm.bar_acc_free[b], 2); }   // acc_free: both CTAs' epilogues
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  cute::cluster_sync();   // barriers visible cluster-wide before any remote arrive / 2-SM TMA
  if (warp == 1) { cute::TMEM::Allocator2Sm alloc; alloc.allocate(TMEM_COLS, &sm.tmem_base); __syncwarp(); alloc.release_allocation_lock(); }   // MMA warp of both CTAs
  __syncthreads();
  const uint32_t tmem_base = sm.tmem_base;
  // everything above overlaps the tail of the previous kernel; the operands are read from here on
  flashrt_pdl_wait_and_trigger();

  // 4-bit elements: the smem tensors iterate in bits (subbyte iterators)
  Tensor sA = make_tensor(recast_ptr<ElemA>(make_smem_ptr(sm.a)), SmemLayoutA{});
  Tensor sB = make_tensor(recast_ptr<ElemA>(make_smem_ptr(sm.b)), SmemLayoutB{});
  Tensor sSFA = make_tensor(make_smem_ptr(reinterpret_cast<ElementSF*>(sm.sfa)), SmemLayoutSFA{});
  Tensor sSFB = make_tensor(make_smem_ptr(reinterpret_cast<ElementSF*>(sm.sfb)), SmemLayoutSFB{});

  if (warp == 0) {
    // ── TMA producer ──
    auto& tma_a = params.tma_load_a; auto& tma_b = params.tma_load_b;
    auto& tma_sfa = params.tma_load_sfa; auto& tma_sfb = params.tma_load_sfb;
    Tensor mA = tma_a.get_tma_tensor(make_shape(M, K, 1));
    Tensor gA = local_tile(mA, TileShapeT{}, make_coord(_, _, _), Step<_1, X, _1>{});          // (BM,BK,m,k,l)
    Tensor mB = tma_b.get_tma_tensor(make_shape(N, K, 1));
    Tensor gB = local_tile(mB, TileShapeT{}, make_coord(_, _, _), Step<X, _1, _1>{});          // (BN,BK,n,k,l)
    Tensor mSFA = tma_sfa.get_tma_tensor(shape(params.layout_SFA));
    Tensor gSFA = local_tile(mSFA, TileShapeT{}, make_coord(_, _, _), Step<_1, X, _1>{});
    Tensor mSFB = tma_sfb.get_tma_tensor(shape(params.layout_SFB));
    Tensor gSFB = local_tile(mSFB, typename MainK::TileShape_SF{}, make_coord(_, _, _), Step<X, _1, _1>{});
    auto cta_mma = TiledMma{}.get_slice(rank);
    auto cta_mma_sf = typename MainK::TiledMMA_SF{}.get_slice(rank);
    Layout cta_layout_mnk = make_layout(ClusterT{});
    Layout cta_layout_vmnk = tiled_divide(cta_layout_mnk, make_tile(typename TiledMma::AtomThrID{}));
    auto cta_coord_vmnk = cta_layout_vmnk.get_flat_coord(rank);
    Layout cta_layout_sfb_vmnk = tiled_divide(cta_layout_mnk, make_tile(typename MainK::TiledMMA_SF::AtomThrID{}));
    auto cta_coord_sfb_vmnk = cta_layout_sfb_vmnk.get_flat_coord(rank);
    Tensor tCgA = cta_mma.partition_A(gA);
    Tensor tCgB = cta_mma.partition_B(gB);
    Tensor tCgSFA = cta_mma.partition_A(gSFA);
    Tensor tCgSFB = cta_mma_sf.partition_B(gSFB);
    auto [tAgA, tAsA] = tma_partition(tma_a, get<2>(cta_coord_vmnk), make_layout(size<2>(cta_layout_vmnk)), group_modes<0, 3>(sA), group_modes<0, 3>(tCgA));
    auto [tBgB, tBsB] = tma_partition(tma_b, get<1>(cta_coord_vmnk), make_layout(size<1>(cta_layout_vmnk)), group_modes<0, 3>(sB), group_modes<0, 3>(tCgB));
    auto [tAgSFA, tAsSFA] = tma_partition(tma_sfa, get<2>(cta_coord_vmnk), make_layout(size<2>(cta_layout_vmnk)), group_modes<0, 3>(sSFA), group_modes<0, 3>(tCgSFA));
    auto [tBgSFB, tBsSFB] = tma_partition(tma_sfb, get<1>(cta_coord_sfb_vmnk), make_layout(size<1>(cta_layout_sfb_vmnk)), group_modes<0, 3>(sSFB), group_modes<0, 3>(tCgSFB));
    const uint16_t mask_a = create_tma_multicast_mask<2>(cta_layout_vmnk, cta_coord_vmnk), mask_b = create_tma_multicast_mask<1>(cta_layout_vmnk, cta_coord_vmnk);
    const uint16_t mask_sfa = mask_a, mask_sfb = create_tma_multicast_mask<1>(cta_layout_sfb_vmnk, cta_coord_sfb_vmnk);
    if (cute::elect_one_sync()) {
      // 2-SM TMA loads land in this CTA's smem but complete their transaction on the leader's barrier: the leader
      // expects both halves. Transaction bytes = what the TMA boxes write = the per-stage smem footprints.
      constexpr uint32_t a_bytes_cta = cosize_v<SmemLayoutA> / 2 + cosize_v<SmemLayoutSFA>;
      constexpr uint32_t b_bytes_cta = cosize_v<SmemLayoutB> / 2 / BSTAGES + cosize_v<SmemLayoutSFB> / BSTAGES;
      int it = 0, cur_g = -1, g_load = 0;
      for (int j = j0; j < j1; ++j) {
        const int g = j / ntiles, n = j % ntiles;
        if (g != cur_g) {
          // (re)load this CTA's 128-row half of group g once the MMAs of the previous group have drained the old A
          if (cur_g >= 0) mbar_wait(&sm.bar_a_empty, (g_load - 1) & 1);
          if (leader) mbar_expect_tx(&sm.bar_a, 2 * a_bytes_cta);
          for (int kt = 0; kt < KTILES; ++kt) {
            copy(tma_a.with(sm.bar_a, mask_a), tAgA(_, g, kt, 0), tAsA(_, kt));
            copy(tma_sfa.with(sm.bar_a, mask_sfa), tAgSFA(_, g, kt, 0), tAsSFA(_, kt));
          }
          cur_g = g; ++g_load;
        }
        for (int kt = 0; kt < KTILES; ++kt, ++it) {
          const int s = it % BSTAGES;
          mbar_wait(&sm.bar_empty[s], ((it / BSTAGES) & 1) ^ 1);
          if (leader) mbar_expect_tx(&sm.bar_full[s], 2 * b_bytes_cta);
          copy(tma_b.with(sm.bar_full[s], mask_b), tBgB(_, n, kt, 0), tBsB(_, s));
          copy(tma_sfb.with(sm.bar_full[s], mask_sfb), tBgSFB(_, n, kt, 0), tBsSFB(_, s));
        }
      }
    }
  } else if (warp == 1) { if (leader) {
    // ── MMA issuer (leader CTA of the pair); the peer's warp 1 only owns the TMEM alloc / free ──
    TiledMma tiled_mma;
    Tensor tCrA = TiledMma::make_fragment_A(sA);   // (MMA,MMA_M,MMA_K,KTILES)
    Tensor tCrB = TiledMma::make_fragment_B(sB);   // (MMA,MMA_N,MMA_K,BSTAGES)
    Tensor tCtSFA = make_tensor<typename TiledMma::FrgTypeSFA>(shape(SmemLayoutAtomSFA{}));
    Tensor tCtSFB = make_tensor<typename TiledMma::FrgTypeSFB>(shape(SmemLayoutAtomSFB{}));
    const uint32_t sf_cols = cutlass::detail::find_tmem_tensor_col_offset(tCtSFA);   // TMEM columns per SF stage
    if (2 * ACC_COLS + (KTILES + BSTAGES) * sf_cols > TMEM_COLS) __trap();
    tCtSFA.data() = tmem_base + 2 * ACC_COLS;                       // SFA slots for all k-tiles (resident) ...
    tCtSFB.data() = tCtSFA.data().get() + KTILES * sf_cols;         // ... then one SFB slot per ring stage
    auto tCsSFA_compact = make_tensor(sSFA.data(), filter_zeros(sSFA.layout()));
    auto tCtSFA_compact = make_tensor(tCtSFA.data(), filter_zeros(tCtSFA.layout()));
    auto tCsSFB_compact = make_tensor(sSFB.data(), filter_zeros(sSFB.layout()));
    auto tCtSFB_compact = make_tensor(tCtSFB.data(), filter_zeros(tCtSFB.layout()));
    using UtccpOp = SM100_UTCCP_4x32dp128bit_2cta;
    auto tiled_copy_s2t_SFA = make_utccp_copy(UtccpOp{}, tCtSFA_compact);
    auto tiled_copy_s2t_SFB = make_utccp_copy(UtccpOp{}, tCtSFB_compact);
    auto thr_copy_s2t_SFA = tiled_copy_s2t_SFA.get_slice(0);
    auto thr_tCsSFA_s2t_ = thr_copy_s2t_SFA.partition_S(tCsSFA_compact);
    auto thr_tCsSFA_s2t = get_utccp_smem_desc_tensor<UtccpOp>(thr_tCsSFA_s2t_);
    auto thr_tCtSFA_s2t = thr_copy_s2t_SFA.partition_D(tCtSFA_compact);
    auto thr_copy_s2t_SFB = tiled_copy_s2t_SFB.get_slice(0);
    auto thr_tCsSFB_s2t_ = thr_copy_s2t_SFB.partition_S(tCsSFB_compact);
    auto thr_tCsSFB_s2t = get_utccp_smem_desc_tensor<UtccpOp>(thr_tCsSFB_s2t_);
    auto thr_tCtSFB_s2t = thr_copy_s2t_SFB.partition_D(tCtSFB_compact);
    Tensor acc = partition_fragment_C(tiled_mma, Shape<Int<BM>, Int<BN>>{});

    int ti = 0, cur_g = -1, g_load = 0;
    uint32_t ready = 0;
    for (int j = j0; j < j1; ++j, ++ti) {
      const int g = j / ntiles;
      if (g != cur_g) {
        if (cur_g >= 0) cutlass::arch::umma_arrive_multicast_2x1SM(&sm.bar_a_empty, 0x3);   // old A free once the issued MMAs complete
        mbar_wait(&sm.bar_a, g_load & 1); ++g_load; cur_g = g;
        tc_fence_after();
        if (cute::elect_one_sync()) {   // resident SFA of this group -> TMEM
          CUTE_UNROLL
          for (int kt = 0; kt < KTILES; ++kt) { auto d = thr_tCtSFA_s2t; d.data() = d.data().get() + kt * sf_cols; copy(tiled_copy_s2t_SFA, thr_tCsSFA_s2t(_, _, _, _, kt), d); }
        }
      }
      const int b = ti & 1;
      mbar_wait(&sm.bar_acc_free[b], ((ti / 2) & 1) ^ 1);
      tc_fence_after();
      acc.data() = tmem_base + b * ACC_COLS;
      tiled_mma.accumulate_ = UMMA::ScaleOut::Zero;
      const uint32_t ph = ti & 1;   // phase of bar_full[kt] for this tile (the ring turns once per tile)
      CUTE_UNROLL
      for (int kt = 0; kt < KTILES; ++kt) {
        while (!ready) ready = __all_sync(0xffffffffu, mbar_try(&sm.bar_full[kt], ph));   // warp-uniform
        tc_fence_after();
        if (cute::elect_one_sync()) { auto d = thr_tCtSFB_s2t; d.data() = d.data().get() + kt * sf_cols; copy(tiled_copy_s2t_SFB, thr_tCsSFB_s2t(_, _, _, _, kt), d); }
        // peek the next stage with test_wait (it never suspends): the next iteration usually skips its wait
        ready = __all_sync(0xffffffffu, (kt + 1 < KTILES) ? mbar_test(&sm.bar_full[kt + 1], ph) : mbar_test(&sm.bar_full[0], ph ^ 1));
        auto sfa_kt = tCtSFA; sfa_kt.data() = sfa_kt.data().get() + kt * sf_cols;
        auto sfb_kt = tCtSFB; sfb_kt.data() = sfb_kt.data().get() + kt * sf_cols;
        CUTE_UNROLL
        for (int kb = 0; kb < size<2>(tCrA); ++kb) {
          cute::gemm(tiled_mma.with(tiled_mma.accumulate_, sfa_kt(_, _, kb), sfb_kt(_, _, kb)), tCrA(_, _, kb, kt), tCrB(_, _, kb, kt), acc);
          tiled_mma.accumulate_ = UMMA::ScaleOut::One;
        }
        cutlass::arch::umma_arrive_multicast_2x1SM(&sm.bar_empty[kt], 0x3);
      }
      cutlass::arch::umma_arrive_multicast_2x1SM(&sm.bar_acc_full[b], 0x3);
    }
  } } else {
    // ── epilogue: TMEM -> registers -> bias + GELU + block scale + e2m1 -> smem -> TMA store ──
    // a warp may only touch the TMEM lane quarter (warp % 4): warps 2..5 take lane groups 2,3,0,1
    const int ctid = ((warp & 3) << 5) | (tid & 31);
    TiledMma tiled_mma;
    auto thr_mma = tiled_mma.get_slice(rank);   // this CTA's 128 rows of the 256-row pair tile
    Tensor tAcc = partition_fragment_C(tiled_mma, Shape<Int<BM>, Int<BN>>{});
    Tensor cC = make_identity_tensor(Shape<Int<BM>, Int<BN>>{});
    Tensor tCcC = thr_mma.partition_C(cC);
    Tensor tAcc_c = tAcc.compose(make_layout(make_shape(Int<BMC>{}, Int<BN>{})));
    Tensor tCcC_c = tCcC.compose(make_layout(make_shape(Int<BMC>{}, Int<BN>{})));
    auto tiled_ld = make_tmem_copy(SM100_TMEM_LOAD_32dp32b128x{}, tAcc_c);
    auto thr_ld = tiled_ld.get_slice(ctid);
    Tensor tTMt = thr_ld.partition_S(tAcc_c);
    Tensor tTMc = thr_ld.partition_D(tCcC_c);
    static_assert(size(decltype(tTMc){}) == BN, "one full tile row per thread");
    cutlass::epilogue::thread::GELU_taylor<cutlass::Array<float, 16>> gelu16;
    cutlass::maximum_absolute_value_reduction<cutlass::Array<float, 16>, true> amax;
    const float fp_max = float(cutlass::platform::numeric_limits<cutlass::float_e2m1_t>::max());
    const float nsd = cutlass::multiplies<float>{}(norm_constant, cutlass::reciprocal_approximate_ftz<float>{}(fp_max));
    constexpr int NV = BN / 16;
    const int nb4 = (N / 16 + 3) / 4;
    // The bias goes to smem once, while the first tile is still in the MMAs. Read from global memory per tile it
    // costs every warp a round trip to L2 per tile (two new lines each time), and to DRAM when the bias has left L2:
    // with per-layer weights streaming through L2 that doubled the time of the whole epilogue.
    {
      const uint4* bsrc = reinterpret_cast<const uint4*>(bias);
      uint4* bdst = reinterpret_cast<uint4*>(sm.bias);
      for (int c = tid - 2 * 32; c < N / 8; c += NT_EPI) bdst[c] = bsrc[c];
      bar_epi();
    }
    int ti = 0;
    for (int j = j0; j < j1; ++j, ++ti) {
      const int g = j / ntiles, n = j % ntiles;
      const int b = ti & 1;
      mbar_wait(&sm.bar_acc_full[b], (ti / 2) & 1);
      tc_fence_after();
      Tensor tr = make_tensor<float>(shape(tTMc));
      {
        Tensor tS = tTMt; tS.data() = tS.data().get() + (tmem_base + b * ACC_COLS);
        copy(tiled_ld, tS, tr);                       // the whole 128-column row of this lane in one instruction
        cutlass::arch::fence_view_async_tmem_load();
      }
      const int row = g * BM + get<0>(tTMc(0));       // rows are whole groups (M % 256 == 0)
      const int col0 = n * BN + get<1>(tTMc(0));      // first column of the tile: a thread holds a whole tile row
      const uint4* bp = reinterpret_cast<const uint4*>(sm.bias + col0);
      uint8_t* sptr = sm.outp[b] + (row & (BMC - 1)) * (BN / 2) + (col0 - n * BN) / 2;
      // Blocks of this tile inside N: all NV except in the last column tile when N is not a multiple of BN. The loop
      // below stays the same for every tile (the accumulator registers must keep static indices): for the blocks past
      // N it reads the last bias vector inside N again, their packed bytes go to staging only (the TMA store clips the
      // box at N / 2 bytes) and their block scales are written as zero, as the tiled kernel leaves the padding of the
      // scale layout.
      const int nvalid = (N - col0 >= BN) ? NV : (N - col0) / 16;
      const int bq_last = 2 * nvalid - 1;
      uint32_t sfw = 0;
      uint2 qv[NV];   // the packed blocks go to staging after the loop: a store to smem inside it would order every
                      // later bias read (smem as well) behind it and the blocks could no longer overlap
      CUTE_UNROLL
      for (int jb = 0; jb < NV; ++jb) {
        cutlass::Array<float, 16> zin;
        CUTE_UNROLL
        for (int h8 = 0; h8 < 2; ++h8) {
          const uint4 bq = bp[min(2 * jb + h8, bq_last)]; const __half* bh = reinterpret_cast<const __half*>(&bq);
          CUTE_UNROLL
          for (int i = 0; i < 8; ++i) zin[8 * h8 + i] = alpha * tr(16 * jb + 8 * h8 + i) + __half2float(bh[i]);
        }
        cutlass::Array<float, 16> blk = gelu16(zin);
        cutlass::Array<float, 1> pv; pv[0] = cutlass::multiplies<float>{}(amax(0.f, blk), nsd);
        cutlass::Array<cutlass::float_ue4m3_t, 1> sf1 = cutlass::NumericArrayConverter<cutlass::float_ue4m3_t, float, 1>{}(pv);
        auto q = cutlass::epilogue::fusion::detail::compute_quantized_with_row_scalefactor<16, cutlass::float_e2m1_t>(blk, sf1, norm_constant);
        static_assert(sizeof(q) == 8, "16 packed e2m1");
        qv[jb] = *reinterpret_cast<const uint2*>(&q);
        const uint32_t sfb = (jb < nvalid) ? static_cast<uint32_t>(*reinterpret_cast<const uint8_t*>(&sf1)) : 0u;
        sfw |= sfb << (8 * (jb & 3));
        if ((jb & 3) == 3) {   // a group of four block scales exists in the layout as soon as its first block is inside N
          if (jb - 3 < nvalid) *reinterpret_cast<uint32_t*>(o_sf + sf_idx_out(row, col0 / 16 + (jb & ~3), nb4)) = sfw;
          sfw = 0;
        }
      }
      CUTE_UNROLL
      for (int jb = 0; jb < NV; ++jb) *reinterpret_cast<uint2*>(sptr + jb * 8) = qv[jb];
      bar_epi();
      if (tid == 64) {
        // every row of this CTA's 128-row x 64-byte box is in smem: one TMA store, then make sure the store of the
        // previous tile (the other staging buffer) has left before anyone writes that buffer again
        Tensor mOut = oparams.tma_store.get_tma_tensor(make_shape(M, N / 2));
        Tensor gOut = local_tile(mOut, make_shape(Int<BMC>{}, Int<BN / 2>{}), make_coord(_, _));     // (BMC, BN/2, m, n)
        Tensor sOut = make_tensor(make_smem_ptr(sm.outp[b]), SmemLayoutOut{});
        auto thr_st = oparams.tma_store.get_slice(Int<0>{});
        Tensor bGS_gD = thr_st.partition_D(gOut);     // (TMA, TMA_M, TMA_N, m, n)
        Tensor bGS_sD = thr_st.partition_S(sOut);     // (TMA, TMA_M, TMA_N)
        tma_store_fence();
        copy(oparams.tma_store, bGS_sD, bGS_gD(_, _, _, 2 * g + static_cast<int>(rank), n));
        tma_store_arrive();
        tma_store_wait<1>();
      }
      bar_epi();
      if (tid == 64) { tc_fence_before(); if (leader) mbar_arrive(&sm.bar_acc_free[b]); else mbar_arrive_remote(&sm.bar_acc_free[b], 0); }
    }
    if (tid == 64) tma_store_wait<0>();
  }
  __syncthreads();
  cute::cluster_sync();   // neither CTA may leave while the other can still touch its smem / barriers / TMEM
  if (warp == 1) { cute::TMEM::Allocator2Sm alloc; alloc.free(tmem_base, TMEM_COLS); }
}

}  // namespace ares_bias_gelu

int pi05_siglip_resident_up(void const* A_packed, void const* SFA, void const* B_packed, void const* SFB,
                                     void const* bias_fp16, void* D_packed, void* D_SFD, int M, int N, int K, int npairs,
                                     cudaStream_t stream) {
  using namespace ares_bias_gelu;
  // one compiled shape family: K = 1152; rows in whole 256-row groups, columns in whole blocks of 16
  if (K != KRES || M < BM || (M % BM) != 0 || N < 16 || (N % 16) != 0 || N > MAXN || npairs < 1 || npairs > 32) return -1;
  if ((reinterpret_cast<uintptr_t>(bias_fp16) & 15) != 0) return -1;   // the bias is read in 16-byte vectors
  if (A_packed == nullptr || SFA == nullptr || B_packed == nullptr || SFB == nullptr || bias_fp16 == nullptr ||
      D_packed == nullptr || D_SFD == nullptr) return -1;
  using Cfg = cutlass::detail::Sm1xxBlockScaledConfig<16>;
  auto layout_SFA = Cfg::tile_atom_to_shape_SFA(make_shape(M, N, K, 1));
  auto layout_SFB = Cfg::tile_atom_to_shape_SFB(make_shape(M, N, K, 1));
  auto stride_A = cutlass::make_cute_packed_stride(typename MainK::StrideA{}, cute::make_shape(M, K, 1));
  auto stride_B = cutlass::make_cute_packed_stride(typename MainK::StrideB{}, cute::make_shape(N, K, 1));
  typename MainK::Arguments args{reinterpret_cast<ElemA const*>(A_packed), stride_A, reinterpret_cast<ElemA const*>(B_packed), stride_B,
                                 reinterpret_cast<ElementSF const*>(SFA), layout_SFA, reinterpret_cast<ElementSF const*>(SFB), layout_SFB};
  const Params params = MainK::to_underlying_arguments(make_shape(M, N, K, 1), args, nullptr);
  const OutParams oparams{make_tma_copy(SM90_TMA_STORE{}, make_tensor(make_gmem_ptr(static_cast<uint8_t*>(D_packed)), make_shape(int32_t(M), int32_t(N / 2)), StrideOut{int64_t(N / 2), _1{}}), SmemLayoutOut{})};
  const size_t smem_bytes = sizeof(Smem) + 1024;
  static bool attr_set = false;
  if (!attr_set) {
    if (cudaFuncSetAttribute(ares_bias_gelu_fp4out_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)) != cudaSuccess) return -2;
    attr_set = true;
  }
  const cudaError_t e = launch_maybe_pdl(ares_bias_gelu_fp4out_kernel, dim3(2 * npairs, 1), dim3(NT), smem_bytes, stream,
                                         params, oparams, static_cast<uint8_t*>(D_SFD), static_cast<const half*>(bias_fp16),
                                         1.0f, 1.0f, M, N, K, npairs);
  return (e == cudaSuccess) ? 0 : -static_cast<int>(e);
}

}  // namespace fp4
}  // namespace flash_rt
