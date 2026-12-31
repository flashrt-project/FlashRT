// Decoder activation-resident persistent NVFP4 GEMM + fused GeGLU -> NVFP4 compact epilogue (Thor sm_110a).
//  * one CTA per SM, persistent over N tiles (128 columns); the activation slice (M <= 128 rows x K = 1024) and its scale
//    factors stay resident in smem (loaded once, after the PDL wait); the weight streams through a 2-stage ring of
//    whole-K tiles (BK = 1024: one wait / one commit / one SF copy per tile);
//  * warp 2 = TMA producer, warp 3 = MMA issuer (precomputed UMMA descriptors, single elected lane, resident-SF TMEM
//    slots), warps 4..19 = epilogue (4 per TMEM lane quarter, 32 columns each), double-buffered accumulators;
//  * peeks use mbarrier.test_wait (try_wait parks the thread for a hardware time limit when the phase is incomplete).
#include <cuda_runtime.h>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cute/tensor.hpp>
#include <cute/arch/tmem_allocator_sm100.hpp>
#include <cutlass/cutlass.h>
#include <cutlass/arch/barrier.h>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/detail/sm100_blockscaled_layout.hpp>
#include <cutlass/detail/sm100_tmem_helper.hpp>
#include <cutlass/util/packed_stride.hpp>

namespace flash_rt {
namespace fused_fp4 {
namespace {
constexpr int kResidentCTAs = 18;
#define ARES_FAST_GELU 1
using namespace cute;

#define ARES_K 1024
#define ARES_BN 128
#define ARES_BSTAGES 2
#define ARES_BK 1024
#define ARES_ACC 2
#define ARES_CTAS 1
constexpr int BM = 128, BN = ARES_BN, BK = ARES_BK, KRES = ARES_K, KTILES = KRES / BK, KB = BK / 64;   // KB = MMAs (K=64) per stage
constexpr int BSTAGES = ARES_BSTAGES;
constexpr int NACC = ARES_ACC;
#define ARES_EPW 4   // epilogue warps per TMEM lane quarter
constexpr int NT = (4 + 4 * ARES_EPW) * 32, NT_EPI = 4 * ARES_EPW * 32;   // warps 0,1 idle, warp 2 TMA producer, warp 3 MMA, warps 4.. epilogue
constexpr int W_PROD = 2, W_MMA = 3, W_EPI0 = 4;
constexpr int EPI_COLS = BN / ARES_EPW;
constexpr uint32_t ACC_COLS = BN;
constexpr uint32_t SF_COLS = 4;               // TMEM columns per SF stage of K=256 (checked at runtime)
constexpr uint32_t tmem_need = NACC * ACC_COLS + (KTILES + BSTAGES) * SF_COLS;
constexpr uint32_t TMEM_COLS = tmem_need <= 128 ? 128 : tmem_need <= 256 ? 256 : 512;
static_assert(TMEM_COLS * ARES_CTAS <= 512, "TMEM budget per SM");

using ElementA = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using ElementB = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using TileShapeT = Shape<Int<BM>, Int<BN>, Int<BK>>;
using ClusterT = Shape<_1, _1, _1>;
template <int S> using MainS = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm100, cutlass::arch::OpClassBlockScaledTensorOp,
    ElementA, cutlass::layout::RowMajor, 32, ElementB, cutlass::layout::ColumnMajor, 32,
    float, TileShapeT, ClusterT, cutlass::gemm::collective::StageCount<S>,
    cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;
using MainA = MainS<KTILES>;    // per-stage layouts stacked KTILES deep = the resident A / SFA
using MainB = MainS<BSTAGES>;   // the B / SFB ring
using TiledMma = typename MainA::TiledMma;
using SmemLayoutA = typename MainA::SmemLayoutA;
using SmemLayoutSFA = typename MainA::SmemLayoutSFA;
using SmemLayoutB = typename MainB::SmemLayoutB;
using SmemLayoutSFB = typename MainB::SmemLayoutSFB;
using SmemLayoutAtomSFA = typename MainA::SmemLayoutAtomSFA;
using SmemLayoutAtomSFB = typename MainA::SmemLayoutAtomSFB;
using ElementSF = typename MainA::ElementSF;
using ElemA = cutlass::float_e2m1_t;
using Params = typename MainA::Params;
static_assert(cosize_v<SmemLayoutA> == BM * KRES, "A layout");
static_assert(size<3>(SmemLayoutB{}) == BSTAGES, "B stages");

struct alignas(1024) Smem {
  alignas(1024) uint8_t a[cosize_v<SmemLayoutA> / 2];
  alignas(1024) uint8_t b[cosize_v<SmemLayoutB> / 2];
  alignas(128) uint8_t sfa[cosize_v<SmemLayoutSFA>];
  alignas(128) uint8_t sfb[cosize_v<SmemLayoutSFB>];
  alignas(8) uint64_t bar_a;
  uint64_t bar_full[BSTAGES], bar_empty[BSTAGES];
  uint64_t bar_acc_full[NACC], bar_acc_free[NACC];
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
__device__ __forceinline__ uint32_t mbar_try(uint64_t* bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(smem_u32(bar)), "r"(parity) : "memory");
  return ok;
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) { while (!mbar_try(bar, parity)) {} }
// non-suspending phase test (try_wait may park the thread for a hardware time limit when the phase is incomplete)
__device__ __forceinline__ uint32_t mbar_test(uint64_t* bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(smem_u32(bar)), "r"(parity) : "memory");
  return ok;
}
__device__ __forceinline__ uint32_t mbar_test_u(uint64_t* bar, uint32_t parity) { return __all_sync(0xffffffffu, mbar_test(bar, parity)); }
__device__ __forceinline__ uint32_t mbar_try_u(uint64_t* bar, uint32_t parity) { return __all_sync(0xffffffffu, mbar_try(bar, parity)); }   // warp-uniform
// One elected lane issues the complete K tile. The first MMA clears C.
__device__ __forceinline__ void issue_mma(
    uint32_t c, uint64_t a, uint64_t b, uint32_t desc, uint32_t accumulate,
    uint32_t sfa, uint32_t sfb) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %4, 0;\n"
      " tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 "
      "[%0], %1, %2, %3, [%5], [%6], p;\n}"
      :: "r"(c), "l"(a), "l"(b), "r"(desc), "r"(accumulate), "r"(sfa), "r"(sfb));
}

// CUTLASS SFA tile-atom layout (K-major, atom (32,4)x(16,4)) closed form: rows r, K-block blk, nb = K/16 blocks per row
__device__ __host__ __forceinline__ size_t sf_idx(int r, int blk, int nb) {
  return (size_t(r >> 7) * (nb >> 2) + (blk >> 2)) * 512 + (r & 31) * 16 + ((r >> 5) & 3) * 4 + (blk & 3);
}
__device__ __forceinline__ float gelu_tanh_dev(float g) {
#ifdef ARES_FAST_GELU
  return __fdividef(g, 1.0f + __expf(-1.5957691216057308f * g * (1.0f + 0.044715f * g * g)));
#else
  return g / (1.0f + expf(-1.5957691216057308f * g * (1.0f + 0.044715f * g * g)));
#endif
}

template<int M>
__global__ void __launch_bounds__(NT, ARES_CTAS)
pi05_dec_ares_geglu_kernel(const __grid_constant__ Params params, uint8_t* __restrict__ packed, uint8_t* __restrict__ sf) {
  constexpr int N = 8192, K = 1024;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t base_u32 = smem_u32(smem_raw);
  Smem& sm = *reinterpret_cast<Smem*>(smem_raw + ((1024u - (base_u32 & 1023u)) & 1023u));
  const int tid = threadIdx.x, warp = tid >> 5;
  const int ntiles = N / BN;
  const int t0 = blockIdx.x;
  constexpr int tstep = kResidentCTAs;   // persistent: tiles t0, t0+tstep, ...

  if (tid == 0) {
    mbar_init(&sm.bar_a, 1);
    for (int s = 0; s < BSTAGES; ++s) { mbar_init(&sm.bar_full[s], 1); mbar_init(&sm.bar_empty[s], 1); }
    for (int b = 0; b < NACC; ++b) { mbar_init(&sm.bar_acc_full[b], 1); mbar_init(&sm.bar_acc_free[b], 1); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (warp == W_MMA) { cute::TMEM::Allocator1Sm alloc; alloc.allocate(TMEM_COLS, &sm.tmem_base); __syncwarp(); alloc.release_allocation_lock(); }
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const uint32_t tmem_base = sm.tmem_base;

  Tensor sA = make_tensor(recast_ptr<ElemA>(make_smem_ptr(sm.a)), SmemLayoutA{});
  Tensor sB = make_tensor(recast_ptr<ElemA>(make_smem_ptr(sm.b)), SmemLayoutB{});
  Tensor sSFA = make_tensor(make_smem_ptr(reinterpret_cast<ElementSF*>(sm.sfa)), SmemLayoutSFA{});
  Tensor sSFB = make_tensor(make_smem_ptr(reinterpret_cast<ElementSF*>(sm.sfb)), SmemLayoutSFB{});

  if (warp == W_PROD) {
    // ── TMA producer ──
    auto& tma_a = params.tma_load_a; auto& tma_b = params.tma_load_b;
    auto& tma_sfa = params.tma_load_sfa; auto& tma_sfb = params.tma_load_sfb;
    Tensor mA = tma_a.get_tma_tensor(make_shape(M, K, 1));
    Tensor gA = local_tile(mA, TileShapeT{}, make_coord(_, _, _), Step<_1, X, _1>{});
    Tensor mB = tma_b.get_tma_tensor(make_shape(N, K, 1));
    Tensor gB = local_tile(mB, TileShapeT{}, make_coord(_, _, _), Step<X, _1, _1>{});
    Tensor mSFA = tma_sfa.get_tma_tensor(shape(params.layout_SFA));
    Tensor gSFA = local_tile(mSFA, TileShapeT{}, make_coord(_, _, _), Step<_1, X, _1>{});
    Tensor mSFB = tma_sfb.get_tma_tensor(shape(params.layout_SFB));
    Tensor gSFB = local_tile(mSFB, typename MainA::TileShape_SF{}, make_coord(_, _, _), Step<X, _1, _1>{});
    auto cta_mma = TiledMma{}.get_slice(0);
    auto cta_mma_sf = typename MainA::TiledMMA_SF{}.get_slice(0);
    Tensor tCgA = cta_mma.partition_A(gA);
    Tensor tCgB = cta_mma.partition_B(gB);
    Tensor tCgSFA = cta_mma.partition_A(gSFA);
    Tensor tCgSFB = cta_mma_sf.partition_B(gSFB);
    auto [tAgA, tAsA] = tma_partition(tma_a, Int<0>{}, Layout<_1>{}, group_modes<0, 3>(sA), group_modes<0, 3>(tCgA));
    auto [tBgB, tBsB] = tma_partition(tma_b, Int<0>{}, Layout<_1>{}, group_modes<0, 3>(sB), group_modes<0, 3>(tCgB));
    auto [tAgSFA, tAsSFA] = tma_partition(tma_sfa, Int<0>{}, Layout<_1>{}, group_modes<0, 3>(sSFA), group_modes<0, 3>(tCgSFA));
    auto [tBgSFB, tBsSFB] = tma_partition(tma_sfb, Int<0>{}, Layout<_1>{}, group_modes<0, 3>(sSFB), group_modes<0, 3>(tCgSFB));
    if (cute::elect_one_sync()) {
      constexpr uint32_t a_bytes = cosize_v<SmemLayoutA> / 2 + cosize_v<SmemLayoutSFA>;
      constexpr uint32_t b_bytes = (cosize_v<SmemLayoutB> / 2 + cosize_v<SmemLayoutSFB>) / BSTAGES;
      int it = 0;
      const int npre = BSTAGES < KTILES ? BSTAGES : KTILES;
      // weight prologue first: it does not depend on the previous kernel, so it overlaps that kernel's tail under PDL
      if (t0 < ntiles) {
        for (int kt = 0; kt < npre; ++kt, ++it) {
          mbar_expect_tx(&sm.bar_full[kt], b_bytes);
          copy(tma_b.with(sm.bar_full[kt], 0), tBgB(_, t0, kt, 0), tBsB(_, kt));
          copy(tma_sfb.with(sm.bar_full[kt], 0), tBgSFB(_, t0, kt, 0), tBsSFB(_, kt));
        }
      }
      asm volatile("griddepcontrol.wait;" ::: "memory");   // PDL: the activation slice comes from the previous kernel
      mbar_expect_tx(&sm.bar_a, a_bytes);
      for (int kt = 0; kt < KTILES; ++kt) {
        copy(tma_a.with(sm.bar_a, 0), tAgA(_, 0, kt, 0), tAsA(_, kt));
        copy(tma_sfa.with(sm.bar_a, 0), tAgSFA(_, 0, kt, 0), tAsSFA(_, kt));
      }
      for (int n = t0; n < ntiles; n += tstep) {
        for (int kt = (n == t0 ? npre : 0); kt < KTILES; ++kt, ++it) {
          const int s = it % BSTAGES;
          mbar_wait(&sm.bar_empty[s], ((it / BSTAGES) & 1) ^ 1);
          mbar_expect_tx(&sm.bar_full[s], b_bytes);
          copy(tma_b.with(sm.bar_full[s], 0), tBgB(_, n, kt, 0), tBsB(_, s));
          copy(tma_sfb.with(sm.bar_full[s], 0), tBgSFB(_, n, kt, 0), tBsSFB(_, s));
        }
      }
    }
  } else if (warp == W_MMA) {
    // ── MMA issuer ──
    TiledMma tiled_mma;
    Tensor tCrA = TiledMma::make_fragment_A(sA);
    Tensor tCrB = TiledMma::make_fragment_B(sB);
    Tensor tCtSFA = make_tensor<typename TiledMma::FrgTypeSFA>(shape(SmemLayoutAtomSFA{}));
    Tensor tCtSFB = make_tensor<typename TiledMma::FrgTypeSFB>(shape(SmemLayoutAtomSFB{}));
    const uint32_t sf_cols = cutlass::detail::find_tmem_tensor_col_offset(tCtSFA);   // TMEM columns per SF stage
    if (NACC * ACC_COLS + (KTILES + BSTAGES) * sf_cols > TMEM_COLS) __trap();
    tCtSFA.data() = tmem_base + NACC * ACC_COLS;                       // KTILES resident SFA slots
    tCtSFB.data() = tCtSFA.data().get() + KTILES * sf_cols;             // BSTAGES SFB slots
    auto tCsSFA_compact = make_tensor(sSFA.data(), filter_zeros(sSFA.layout()));
    auto tCtSFA_compact = make_tensor(tCtSFA.data(), filter_zeros(tCtSFA.layout()));
    auto tCsSFB_compact = make_tensor(sSFB.data(), filter_zeros(sSFB.layout()));
    auto tCtSFB_compact = make_tensor(tCtSFB.data(), filter_zeros(tCtSFB.layout()));
    using UtccpOp = SM100_UTCCP_4x32dp128bit_1cta;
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

    mbar_wait(&sm.bar_a, 0);
    tc_fence_after();
    if (cute::elect_one_sync()) {   // resident SFA -> TMEM once
      CUTE_UNROLL
      for (int kt = 0; kt < KTILES; ++kt) { auto d = thr_tCtSFA_s2t; d.data() = d.data().get() + kt * sf_cols; copy(tiled_copy_s2t_SFA, thr_tCsSFA_s2t(_, _, _, _, kt), d); }
    }

    // CuTe defines the descriptors and scale layout. Make the K offsets
    // constant so the issuer need not rebuild each descriptor per tile.
    static_assert(KTILES == 1 && KB == 16 && BSTAGES == 2 && NACC == 2);
    static_assert(BN == 128 && kResidentCTAs == 18);
    uint64_t desc_a[KB], desc_b[BSTAGES];
    uint32_t scale_a[KB], scale_b[BSTAGES];
    CUTE_UNROLL
    for (int k = 0; k < KB; ++k) {
      desc_a[k] = uint64_t(tCrA(_, _, k, 0)(0));
      scale_a[k] = raw_pointer_cast(tCtSFA(_, _, k).data());
    }
    CUTE_UNROLL
    for (int s = 0; s < BSTAGES; ++s) {
      auto sf = tCtSFB;
      sf.data() = sf.data().get() + s * sf_cols;
      desc_b[s] = uint64_t(tCrB(_, _, 0, s)(0));
      scale_b[s] = raw_pointer_cast(sf(_, _, 0).data());
    }
    const uint64_t step = uint64_t(tCrB(_, _, 1, 0)(0)) - desc_b[0];
    const uint64_t atom = uint64_t(tCrB(_, _, 4, 0)(0)) - desc_b[0];
    const uint32_t sf_step = raw_pointer_cast(tCtSFB(_, _, 1).data()) - scale_b[0];
    const uint32_t desc = uint32_t(UMMA::make_runtime_instr_desc_block_scaled<>(
        tiled_mma.idesc_, scale_a[0], scale_b[0]) >> 32);

    // 64 output tiles across 18 CTAs. The first ten CTAs own four tiles
    // and the other eight own three. B and accumulator rings advance together.
    uint32_t ready = 0;
    CUTE_UNROLL
    for (int ti = 0; ti < 4; ++ti) {
      if (t0 + ti * tstep >= ntiles) break;
      const int s = ti % BSTAGES;
      const uint32_t phase = (ti / BSTAGES) & 1;
      mbar_wait(&sm.bar_acc_free[s], phase ^ 1);
      tc_fence_after();
      while (!ready) ready = mbar_try_u(&sm.bar_full[s], phase);
      tc_fence_after();
      if (cute::elect_one_sync()) {
        auto dst = thr_tCtSFB_s2t;
        dst.data() = dst.data().get() + s * sf_cols;
        copy(tiled_copy_s2t_SFB, thr_tCsSFB_s2t(_, _, _, _, s), dst);
      }
      ready = mbar_test_u(&sm.bar_full[(ti + 1) % BSTAGES], ((ti + 1) / BSTAGES) & 1);
      if (cute::elect_one_sync()) {
        CUTE_UNROLL
        for (int k = 0; k < KB; ++k) {
          const uint64_t b = desc_b[s] + (k & 3) * step + (k >> 2) * atom;
          issue_mma(tmem_base + s * ACC_COLS, desc_a[k], b, desc, k != 0,
                    scale_a[k], scale_b[s] + k * sf_step);
        }
      }
      cutlass::arch::umma_arrive(&sm.bar_empty[s]);
      cutlass::arch::umma_arrive(&sm.bar_acc_full[s]);
    }
  } else if (warp >= W_EPI0) {
    // ── epilogue: TMEM -> registers -> GeGLU + NVFP4 compact ──
    const int ctid = ((warp & 3) << 5) | (tid & 31);   // warp may only touch TMEM lane quarter warp%4
    const int chalf = (warp - W_EPI0) >> 2;             // column part: warps 4..7 -> part 0, 8..11 -> 1, ...
    TiledMma tiled_mma;
    auto thr_mma = tiled_mma.get_slice(0);
    Tensor tAcc = partition_fragment_C(tiled_mma, Shape<Int<BM>, Int<BN>>{});
    Tensor cC = make_identity_tensor(Shape<Int<BM>, Int<BN>>{});
    Tensor tCcC = thr_mma.partition_C(cC);
    Tensor tAcc_c = tAcc.compose(make_layout(make_shape(Int<BM>{}, Int<EPI_COLS>{})));
    Tensor tCcC_c = tCcC.compose(make_layout(make_shape(Int<BM>{}, Int<EPI_COLS>{})));
#if (ARES_BN / ARES_EPW) == 128
    auto tiled_ld = make_tmem_copy(SM100_TMEM_LOAD_32dp32b128x{}, tAcc_c);
#elif (ARES_BN / ARES_EPW) == 64
    auto tiled_ld = make_tmem_copy(SM100_TMEM_LOAD_32dp32b64x{}, tAcc_c);
#else
    auto tiled_ld = make_tmem_copy(SM100_TMEM_LOAD_32dp32b32x{}, tAcc_c);
#endif
    auto thr_ld = tiled_ld.get_slice(ctid);
    Tensor tTMt = thr_ld.partition_S(tAcc_c);
    Tensor tTMc = thr_ld.partition_D(tCcC_c);
    static_assert(size(decltype(tTMc){}) == EPI_COLS, "one column part of a tile row per thread");
    const int nb_hidden = N / 32;                 // hidden K-blocks per row (N_il/2/16)
    const int row = get<0>(tTMc(0));
    int ti = 0;
    CUTE_UNROLL
    for (int n = t0; n < ntiles; n += tstep, ++ti) {
      const int b = ti % NACC;
      mbar_wait(&sm.bar_acc_full[b], (ti / NACC) & 1);
      tc_fence_after();
      Tensor tr = make_tensor<float>(shape(tTMc));
      { Tensor tS = tTMt; tS.data() = tS.data().get() + (tmem_base + b * ACC_COLS + uint32_t(chalf * EPI_COLS)); copy(tiled_ld, tS, tr); cutlass::arch::fence_view_async_tmem_load(); }
      if (row < M) {
        {
          // GeGLU on adjacent (gate, up) columns -> BN/2 hidden values -> BN/32 compact NVFP4 blocks of 16
          uint8_t* cptr = packed + static_cast<size_t>(row) * (N / 4) + (n * BN + chalf * EPI_COLS) / 4;
          const int blk0 = (n * BN + chalf * EPI_COLS) / 32;
          CUTE_UNROLL
          for (int j = 0; j < EPI_COLS / 32; ++j) {
            float vals[16]; float amax = 0.f;
            CUTE_UNROLL
            for (int t = 0; t < 16; ++t) {
              const float g = tr(32 * j + 2 * t), u = tr(32 * j + 2 * t + 1);
              vals[t] = gelu_tanh_dev(g) * u;
              const float a = fabsf(vals[t]); if (a > amax) amax = a;
            }
            float desired = amax / 6.f; if (desired < 1e-12f) desired = 1e-12f;
            __nv_fp8_e4m3 bs_q = __nv_fp8_e4m3(desired);
            const float inv_bs = 1.f / static_cast<float>(bs_q);
            sf[sf_idx(row, blk0 + j, nb_hidden)] = *reinterpret_cast<uint8_t*>(&bs_q);
            uint8_t bytes[8];
            CUTE_UNROLL
            for (int p = 0; p < 8; ++p) {
              const __nv_fp4x2_storage_t pr = __nv_cvt_float2_to_fp4x2(make_float2(vals[2 * p] * inv_bs, vals[2 * p + 1] * inv_bs), __NV_E2M1, cudaRoundNearest);
              bytes[p] = static_cast<uint8_t>(pr);
            }
            *reinterpret_cast<uint2*>(cptr + j * 8) = *reinterpret_cast<uint2*>(bytes);
          }
        }
      }
      bar_epi();
      if (tid == W_EPI0 * 32) { tc_fence_before(); mbar_arrive(&sm.bar_acc_free[b]); }
    }
  }
  __syncthreads();
  if (warp == W_MMA) { cute::TMEM::Allocator1Sm alloc; alloc.free(tmem_base, TMEM_COLS); }
}


}  // namespace

int pi05_dec_ares_geglu(const void* A_packed, const void* SFA, const void* B_packed, const void* SFB,
                        void* compact_packed, void* compact_sfa, int M, int N_il, int K, cudaStream_t stream) {
  if ((M != 10 && M != 50) || K != KRES || N_il != 8192) return -1;
  auto kernel = M == 50 ? pi05_dec_ares_geglu_kernel<50> : pi05_dec_ares_geglu_kernel<10>;
  constexpr size_t smem_bytes = sizeof(Smem) + 1024;
  auto status = cudaFuncSetAttribute(kernel,
      cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem_bytes));
  if (status != cudaSuccess) return int(status);
  using Cfg = cutlass::detail::Sm1xxBlockScaledConfig<16>;
  auto layout_SFA = Cfg::tile_atom_to_shape_SFA(make_shape(M, N_il, K, 1));
  auto layout_SFB = Cfg::tile_atom_to_shape_SFB(make_shape(M, N_il, K, 1));
  auto dA_stride = cutlass::make_cute_packed_stride(typename MainA::StrideA{}, cute::make_shape(M, K, 1));
  auto dB_stride = cutlass::make_cute_packed_stride(typename MainA::StrideB{}, cute::make_shape(N_il, K, 1));
  typename MainA::Arguments args{reinterpret_cast<ElemA const*>(A_packed), dA_stride, reinterpret_cast<ElemA const*>(B_packed), dB_stride,
                                 reinterpret_cast<ElementSF const*>(SFA), layout_SFA, reinterpret_cast<ElementSF const*>(SFB), layout_SFB};
  Params params = MainA::to_underlying_arguments(make_shape(M, N_il, K, 1), args, nullptr);
  // One cluster (two SMs) remains available to prefetch weights.
  constexpr int grid_n = kResidentCTAs;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid_n); cfg.blockDim = dim3(NT); cfg.dynamicSmemBytes = smem_bytes; cfg.stream = stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kernel, params,
                                     static_cast<uint8_t*>(compact_packed), static_cast<uint8_t*>(compact_sfa));
  return e == cudaSuccess ? 0 : int(e);
}


}  // namespace fused_fp4
}  // namespace flash_rt
