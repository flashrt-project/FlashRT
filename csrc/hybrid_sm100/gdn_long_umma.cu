// SPDX-License-Identifier: Apache-2.0
//
// Gated DeltaNet over long COMMIT runs (prefill) on tcgen05 (SM 10.0): the causal conv, the chunk operands and the state
// scan with its output in two launches -- the values of frt_hy_gdn_conv_run_rs + frt_hy_gdn_recur_wyf (csrc/hybrid_sm110:
// four launches) bit for bit (tests/test_hybrid_sm100_long_rows.py).
//
// Why the bits can stay: a tcgen05.mma of BF16 operands takes 16 elements of K, as an mma.sync.m16n8k16 does, and leaves
// the same FP32 accumulator (and a product with its operands swapped is the same product). So a chain of mma.sync over
// K in 16s is the same chain of tcgen05.mma, whatever tile the instruction covers. What changes is the cost: on
// mma.sync a warp moves every fragment of a 16 x 8 tile through registers, and the shared memory's port, not the tensor
// cores, sets the time of a chunk.
//
// Operands come by TMA into slots that are laid out as tcgen05 reads them: rows of 128 bytes in the 128-byte swizzle
// (16-byte unit u of row r at u ^ (r & 7)), a matrix of 128 columns as two such halves. The workspace between the two
// kernels is stored in that order, so a plain bulk copy brings it. What a block writes leaves by TMA too.
//
// Neither kernel waits for another block. Inside a block warps do different things at the same time and hand over through
// mbarriers (the scan) or barriers of some of its warps (the chunk operands); -DFRT_HY_JITTER=<cycles> puts random pauses
// at those places, -DFRT_HY_WY_PROBE records the clocks of the phases, -DFRT_HY_WAIT_LIMIT=<cycles> makes a wait that does
// not end a fault.
#include <cuda.h>

#include <algorithm>

#include "hybrid_sm100/long_rows.h"
#include "hybrid_sm100/waits.h"
#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/hybrid_sm120.h"
#include "hybrid_sm120/launch.cuh"

namespace frt_hybrid {
namespace {

constexpr int kC = 64, kD = 128;

// Workspace, per (value head, chunk): W = T (beta e^gamma K) BF16 [C][D] in halves | P = (Q K^T) o M BF16 [C][C] |
// U = T (beta V) FP32 [D / 32][C][32] | G: FP32 decay e^(gamma_last - gamma_t) [C], e^gamma_t [C], e^gamma_last.
// Behind them, per (key head, chunk): q rows BF16 [C][D] in halves | k rows. All rows of 128 bytes, swizzled.
constexpr int kWsW = 0, kWsP = 16384, kWsU = kWsP + 8192, kWsG = kWsU + 32768, kWsChunk = kWsG + 1024, kWsQK = 32768;
__host__ __device__ inline size_t ws_head(int nchunks, int h, int c) { return ((size_t)h * nchunks + c) * kWsChunk; }
__host__ __device__ inline size_t ws_qk(int nchunks, int vh, int khead, int c) {
  return (size_t)vh * nchunks * kWsChunk + ((size_t)khead * nchunks + c) * kWsQK;
}

__device__ __forceinline__ uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mb_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count));
}
__device__ __forceinline__ void mb_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mb_expect(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mb_wait(uint32_t bar, uint32_t parity) {
#ifdef FRT_HY_WAIT_LIMIT   // (bring-up build) a wait of this many cycles is a fault, not a hang that holds the device
  const long long from = clock64();
  for (;;) {
    uint32_t done;
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(done) : "r"(bar), "r"(parity) : "memory");
    if (done) return;
    if (clock64() - from > (long long)(FRT_HY_WAIT_LIMIT)) __trap();
  }
#else
  asm volatile("{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
               ::"r"(bar), "r"(parity) : "memory");
#endif
}
__device__ __forceinline__ void tma_3d(uint32_t dst, const CUtensorMap* map, int x, int y, int z, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
               ::"r"(dst), "l"(map), "r"(x), "r"(y), "r"(z), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma_1d(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
// shared memory -> global; its source may be written again after tma_store_read(). Everything the two kernels write goes this
// way: a lane owns a row of these matrices, so a warp's store would touch as many lines as it has lanes, and while the
// memory unit works those off every other warp waits for its shared-memory accesses.
__device__ __forceinline__ void tma_store(void* dst, uint32_t src, uint32_t bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst), "r"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void tma_store_3d(const CUtensorMap* map, int x, int y, int z, uint32_t src) {
  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%1, %2, %3}], [%4];" ::"l"(map), "r"(x), "r"(y), "r"(z), "r"(src) : "memory");
}
__device__ __forceinline__ void tma_store_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
__device__ __forceinline__ void tma_store_read() { asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory"); }
__device__ __forceinline__ uint32_t lds4(uint32_t a) {
  uint32_t r;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(r) : "r"(a));
  return r;
}
__device__ __forceinline__ void sts4(uint32_t a, uint32_t v) {
  asm volatile("st.shared.u32 [%0], %1;" ::"r"(a), "r"(v) : "memory");
}
// Rounding to BF16 goes two values at a time: the packed conversion is an ordinary instruction (about one clock a value), the
// conversion of a single value (round_bf16) runs on the conversion unit, eight clocks. The same bits.
__device__ __forceinline__ void round2(float& a, float& b) {
  const uint32_t p = pack_bf16x2(a, b);
  a = bf16lo(p);
  b = bf16hi(p);
}
// BF16 pair hi = bf16(x), lo = bf16(x - hi)
__device__ __forceinline__ void split2(float x0, float x1, uint32_t& hi, uint32_t& lo) {
  hi = pack_bf16x2(x0, x1);
  lo = pack_bf16x2(x0 - bf16lo(hi), x1 - bf16hi(hi));
}
// __syncthreads() of the 128 threads of one of two halves
// (two fixed barriers: with the number in a register the compiler sets all sixteen aside, and an SM then holds one block)
__device__ __forceinline__ void bar_half(int which) {
  jitter();
  if (which) asm volatile("bar.sync 2, 128;" ::: "memory");
  else asm volatile("bar.sync 1, 128;" ::: "memory");
  jitter();
}
__device__ __forceinline__ void bar_p() { jitter(); asm volatile("bar.sync 4, 64;" ::: "memory"); jitter(); }      // warps 4, 5
__device__ __forceinline__ void bar_a() { jitter(); asm volatile("bar.sync 3, 192;" ::: "memory"); jitter(); }     // all but those
__device__ __forceinline__ uint4 lds16(uint32_t a) {
  uint4 r;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a));
  return r;
}
__device__ __forceinline__ void sts16(uint32_t a, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
// byte offset of 16-byte unit u of row r: rows of 128 bytes in the 128-byte swizzle, rows of 64 in the 64-byte one (which
// takes its two bits from the address bits 7 and 8: the row's second and third)
template <int UNITS = 8>
__device__ __forceinline__ uint32_t unit_at(int r, int u) {
  return r * (UNITS * 16) + ((u ^ (UNITS == 8 ? r & 7 : (r >> 1) & 3)) << 4);
}

// shared-memory operand of tcgen05.mma; lbo / sbo in bytes, sw: 2 the 128-byte swizzle, 4 the 64-byte one
__device__ __forceinline__ uint64_t op_desc(uint32_t addr, uint32_t lbo, uint32_t sbo, uint32_t sw) {
  return (uint64_t)((addr >> 4) & 0x3fff) | ((uint64_t)(lbo >> 4) << 16) | ((uint64_t)(sbo >> 4) << 32) | (1ull << 46) |
         ((uint64_t)sw << 61);
}
// K contiguous, 128-byte rows
__device__ __forceinline__ uint64_t op_k(uint32_t addr) { return op_desc(addr, 16, 1024, 2); }
// M / N contiguous: rows (one of K) of RB = 64 or 128 bytes; next: distance of the following 64 columns
template <int RB = 128>
__device__ __forceinline__ uint64_t op_mn(uint32_t addr, uint32_t next = 16) { return op_desc(addr, next, 8 * RB, RB == 128 ? 2 : 4); }
constexpr uint32_t kAmn = 1u << 15, kBmn = 1u << 16;   // instruction descriptor: that operand's M / N is contiguous
constexpr uint32_t umma_bf16(int M, int N) {
  return (1u << 4) | (1u << 7) | (1u << 10) | ((uint32_t)(N / 8) << 17) | ((uint32_t)(M / 16) << 24);
}
// One lane of a warp that reached this line together. Chains of tcgen05 instructions go inside `if (elect_one())`, with the
// whole warp walking the code around them: the compiler then knows that one lane issues and that the operands are the
// warp's, and keeps them in uniform registers. Under `if (threadIdx.x == 0)` it wraps every instruction in a loop over the
// lanes instead (54 clocks an instruction of 64 x 32 x 16 against 31, measured on SM 11.0; the 31 are its operands' 3 KB).
__device__ __forceinline__ bool elect_one() {
  uint32_t r;
  asm volatile("{\n .reg .pred p;\n .reg .b32 l;\n elect.sync l|p, 0xffffffff;\n selp.u32 %0, 1, 0, p;\n}\n" : "=r"(r));
  return r != 0;
}
// 16 elements of K: D += A B^T (acc 0: D = A B^T)
__device__ __forceinline__ void umma(uint32_t d, uint64_t a, uint64_t b, uint32_t idesc, uint32_t acc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %4, 0;\n tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n}\n"
               ::"r"(d), "l"(a), "l"(b), "r"(idesc), "r"(acc) : "memory");
}
__device__ __forceinline__ void umma_commit(uint32_t bar) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void tm_after() { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }
// g / (1 + e^-g) before its rounding to BF16, as silu_bf16 (csrc/hybrid_sm110/fast_silu.cuh: after the rounding, the value
// of the accurate expression on every BF16 g). Both approximations in their flushing forms, without the scaling the
// others add to every call for subnormal values: a subnormal e^-g adds nothing to 1, and the reciprocal of 1 + e^-g (up
// to 2^127) is taken at a quarter of it, where it is normal.
__device__ __forceinline__ float silu_raw(float g) {
  float e, r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(-g * 1.4426950408889634f));
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(fmaf(e, 0.25f, 0.25f)));
  return g * (r * 0.25f);
}
// what this thread wrote to shared memory / TMEM becomes an operand of products another thread issues after a barrier
__device__ __forceinline__ void to_tensor() {
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
__device__ __forceinline__ void tm_ld16(float v[16], uint32_t a) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
               : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]), "=f"(v[7]), "=f"(v[8]),
                 "=f"(v[9]), "=f"(v[10]), "=f"(v[11]), "=f"(v[12]), "=f"(v[13]), "=f"(v[14]), "=f"(v[15]) : "r"(a));
}
__device__ __forceinline__ void tm_ld_wait() { asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void tm_st16(uint32_t a, const float v[16]) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16};"
               ::"r"(a), "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]), "f"(v[8]),
                 "f"(v[9]), "f"(v[10]), "f"(v[11]), "f"(v[12]), "f"(v[13]), "f"(v[14]), "f"(v[15]) : "memory");
}
__device__ __forceinline__ void tm_alloc(uint32_t slot, int cols) {
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(slot), "r"(cols));
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::);
}
__device__ __forceinline__ void tm_dealloc(uint32_t t0, int cols) {
  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(t0), "r"(cols));
}
__device__ __forceinline__ uint8_t* align1024(uint8_t* p) {
  return reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(p) + 1023) & ~uintptr_t(1023));
}

#ifdef FRT_HY_WY_PROBE
// clock64 at the phases of a chunk: [block][chunk (the first 24)][12]
__device__ long long g_wy_probe[512][24][12];
__device__ long long g_wy_prep_probe[1024][24];
#define PREP_PROBE(k) do { if (threadIdx.x == 0 && blockIdx.y * gridDim.x + blockIdx.x < 1024) g_wy_prep_probe[blockIdx.y * gridDim.x + blockIdx.x][k] = clock64(); } while (0)
#define WY_PROBE(c, k) do { if ((c) < 24 && blockIdx.y * gridDim.x + blockIdx.x < 512) g_wy_probe[blockIdx.y * gridDim.x + blockIdx.x][c][k] = clock64(); } while (0)
#else
#define PREP_PROBE(k)
#define WY_PROBE(c, k)
#endif

// ------------------------------------------------------------------------------------------------- chunk operands
// A block per (key head, chunk): its two value heads share q, k and the products Q K^T, K K^T. First the causal conv of
// the chunk's rows (q, k normalised, v), in place over the projection's rows: nothing of it makes the trip through
// global memory but q and k, which the scan reads. Then per value head, in the order of the kernel it replaces: gates;
// P = (Q K^T) o M; A = beta e^(gamma_t - gamma_i) (K K^T) below the diagonal; T = (I + A)^-1 by blocks of 16;
// W = T (beta e^gamma K); U = T (beta V). Warps 0-3 work for the first value head, 4-7 for the second.
struct PrepArgs {
  const __nv_bfloat16* x;    // [R][ldx]: the channel groups of 128: kh q, kh k, vh v
  int ldx;
  const float* rs;           // per-column scales of x applied on load, or null
  const __nv_bfloat16* conv_w;      // [C][4]
  const __nv_bfloat16* conv_state;  // [3][C], the rows before row 0 (scaled)
  const __nv_bfloat16* ab;   // [R][lda]
  int lda, ab_lo;
  const float* neg_exp_a;
  const float* dt_bias;
  const float* ab_rs;        // per-column scales of ab applied on load, or null
  uint8_t* ws;
  int R, kh, vh, nchunks, C;
};

// A (below the diagonal) and T (on and below it) in one array of 64 rows: A[t][i] in place, T[t][i] point-reflected at
// [63 - t][63 - i]. Rows are 68 floats apart: the sixteen bytes that eight consecutive rows give lie in different banks.
constexpr int kLdT = kC + 4;
__device__ __forceinline__ uint32_t at_a(uint32_t at, int t, int i) { return at + (t * kLdT + i) * 4; }
__device__ __forceinline__ uint32_t at_t(uint32_t at, int t, int i) { return at + ((63 - t) * kLdT + 63 - i) * 4; }
__device__ __forceinline__ void ld4_a(float v[4], uint32_t at, int t, int i) {
  const uint4 w = lds16(at_a(at, t, i));
  v[0] = __uint_as_float(w.x); v[1] = __uint_as_float(w.y); v[2] = __uint_as_float(w.z); v[3] = __uint_as_float(w.w);
}
// T[t][i + 3], .. T[t][i] (i a multiple of 4): fours of T's columns go right to left, in registers too
__device__ __forceinline__ void ld4_t(float v[4], uint32_t at, int t, int i) {
  const uint4 w = lds16(at_t(at, t, i + 3));
  v[0] = __uint_as_float(w.x); v[1] = __uint_as_float(w.y); v[2] = __uint_as_float(w.z); v[3] = __uint_as_float(w.w);
}
__device__ __forceinline__ void st4_t(uint32_t at, int t, int i, const float v[4]) {
  sts16(at_t(at, t, i + 3), make_uint4(__float_as_uint(v[0]), __float_as_uint(v[1]), __float_as_uint(v[2]), __float_as_uint(v[3])));
}

// The diagonal blocks of T once more, whole 16 x 16 blocks with their zeros: the sums below then need no masks. Fours of
// columns right to left as above; rows `kLdD` floats apart (eight rows' sixteen bytes in different banks).
constexpr int kLdD = 20;
__device__ __forceinline__ uint32_t at_d(uint32_t dt, int I, int t, int i4) { return dt + ((I * 16 + t) * kLdD + i4) * 4; }

// The block of T at block row I, block column J: a lane takes NR rows r .. and the four columns cc .. cc + 3. (What a lane
// loads is what these sums cost, 128 bytes a clock for the whole SM: with four rows every value loaded serves four sums.)
// x: X_J = sum_{m = 16 J}^{16 I - 1} A_Im T_mJ, m ascending; left where T_IJ goes. (Loops, not unrolled: the kernel's code
// has to stay small, every layer fetches it again.)
template <int NR>
__device__ __forceinline__ void tile_x(uint32_t at, uint32_t dt, int I, int J, int r, int cc) {
  float x[NR][4] = {};
  auto load = [&](int m4, float (&a)[NR][4], float (&tv)[4][4]) {
    const bool whole = m4 < 16 * (J + 1);          // T_JJ, from the whole blocks
    const uint32_t from = whole ? at_d(dt, J, m4 - 16 * J, cc) : at_t(at, m4, 16 * J + cc + 3);
    const int step = whole ? kLdD * 4 : -kLdT * 4;
#pragma unroll
    for (int i = 0; i < NR; ++i) ld4_a(a[i], at, 16 * I + r + i, m4);
#pragma unroll
    for (int m = 0; m < 4; ++m) *reinterpret_cast<uint4*>(tv[m]) = lds16(from + m * step);
  };
  auto add = [&](const float (&a)[NR][4], const float (&tv)[4][4]) {
#pragma unroll
    for (int m = 0; m < 4; ++m)
#pragma unroll
      for (int i = 0; i < NR; ++i)
#pragma unroll
        for (int e = 0; e < 4; ++e) x[i][e] = fmaf(a[i][m], tv[m][e], x[i][e]);
  };
  float a0[NR][4], t0[4][4], a1[NR][4], t1[4][4];
  load(16 * J, a0, t0);
#pragma unroll 1
  for (int m4 = 16 * J; m4 < 16 * I; m4 += 8) {       // (the next operands are on their way while these are summed)
    load(m4 + 4, a1, t1);
    add(a0, t0);
    if (m4 + 8 < 16 * I) load(m4 + 8, a0, t0);
    add(a1, t1);
  }
#pragma unroll
  for (int i = 0; i < NR; ++i) st4_t(at, 16 * I + r + i, 16 * J + cc, x[i]);
}
// y: T_IJ = -(T_II X_J), T_II's columns ascending (it is zero right of its diagonal)
template <int NR>
__device__ __forceinline__ void tile_y(uint32_t at, uint32_t dt, int I, int J, int r, int cc, float (&y)[4][4]) {
#pragma unroll
  for (int i = 0; i < NR; ++i)
#pragma unroll
    for (int e = 0; e < 4; ++e) y[i][e] = 0.f;
#pragma unroll 1
  for (int m8 = 0; m8 <= r; m8 += 8) {
    float ti[2][NR][4], x[2][4][4];
#pragma unroll
    for (int q = 0; q < 2; ++q) {
#pragma unroll
      for (int i = 0; i < NR; ++i) *reinterpret_cast<uint4*>(ti[q][i]) = lds16(at_d(dt, I, r + i, m8 + 4 * q));
#pragma unroll
      for (int m = 0; m < 4; ++m) ld4_t(x[q][m], at, 16 * I + m8 + 4 * q + m, 16 * J + cc);
    }
#pragma unroll
    for (int m = 0; m < 8; ++m)
#pragma unroll
      for (int i = 0; i < NR; ++i)
#pragma unroll
        for (int e = 0; e < 4; ++e) y[i][e] = fmaf(ti[m >> 2][i][3 - (m & 3)], x[m >> 2][m & 3][e], y[i][e]);
  }
}
template <int NR>
__device__ __forceinline__ void tile_put(uint32_t at, int I, int J, int r, int cc, const float (&y)[4][4]) {
#pragma unroll
  for (int i = 0; i < NR; ++i) {
    const float v[4] = {-y[i][0], -y[i][1], -y[i][2], -y[i][3]};
    st4_t(at, 16 * I + r + i, 16 * J + cc, v);
  }
}

struct Gates {
  uint32_t a;
  __device__ __forceinline__ float gamma(int t) const { return __uint_as_float(lds4(a + 4 * t)); }
  __device__ __forceinline__ float beta(int t) const { return __uint_as_float(lds4(a + 4 * (kC + t))); }
  __device__ __forceinline__ float beta_eg(int t) const { return __uint_as_float(lds4(a + 4 * (2 * kC + t))); }
  __device__ __forceinline__ void set(int which, int t, float v) const { sts4(a + 4 * (which * kC + t), __float_as_uint(v)); }
};

struct Prep {
  static constexpr int oQK = 0;                 // per half of the 128 columns: q rows (8 KB), k rows (8 KB)
  static constexpr int oV = 32768;              // v rows of the two value heads, 16 KB each
  static constexpr int oT = oV + 32768;         // A and T of each, then T in BF16
  static constexpr int szT = kC * kLdT * 4;     // 17408
  static constexpr int oD = oT + 2 * szT;       // the diagonal blocks of T of each
  static constexpr int szD = kC * kLdD * 4;     // 5120
  static constexpr int oG = oD + 2 * szD;       // gamma, beta, beta e^gamma of each
  static constexpr int oBar = oG + 2 * 3 * kC * 4, smem = oBar + 64 + 1024;
};

__global__ void __launch_bounds__(256, 2) wy_prep_umma_kernel(const __grid_constant__ CUtensorMap tmX,
                                                              const __grid_constant__ PrepArgs p) {
  using L = Prep;
  extern __shared__ uint8_t raw[];
  uint8_t* base = align1024(raw);
  const uint32_t sm = sa(base);
  uint32_t* tptr = reinterpret_cast<uint32_t*>(base + L::oBar + 56);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int vh_ = tid >> 7;                                // the value head this warp works for: 0 or 1
  const int w4 = warp & 3;
  const int khead = blockIdx.x, c = blockIdx.y, h = 2 * khead + vh_;
  const int r0 = c * kC, n = min(kC, p.R - r0);
  const uint32_t bLoad = sm + L::oBar, bK = bLoad + 8, bW = bLoad + 16, bU = bLoad + 24;   // W, U: one a value head, 16 on
  if (tid == 0) {
#pragma unroll
    for (int i = 0; i < 6; ++i) mb_init(bLoad + 8 * i, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (warp == 0) tm_alloc(sa(tptr), 256);
  // gamma, beta, beta e^gamma of a value head, by their shared-memory addresses (through pointers the compiler takes
  // generic loads, several times as slow as loads of shared memory)
  const Gates g0{sm + L::oG}, g1{sm + L::oG + 3 * kC * 4}, gm{sm + L::oG + vh_ * 3 * kC * 4};
  const float dtb = p.dt_bias[h], nea = p.neg_exp_a[h];
  auto gate_col = [&](int i) { return (i < 2 ? 0 : p.ab_lo) + (i & 1 ? p.vh : 0) + h; };     // a, b, their low parts
  float ab_scale[4] = {1.f, 1.f, 1.f, 1.f};
  if (p.ab_rs) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
      if (i < 2 || p.ab_lo) ab_scale[i] = p.ab_rs[gate_col(i)];
  }
  uint8_t* ws = p.ws + ws_head(p.nchunks, h, c);
  // the conv: a warp takes 32 rows of a channel group (q, k, v of the first and of the second value head); sixteen lanes
  // take sixteen rows, eight of them one half of the group's 128 columns: lane m of the eight holds the columns 2 w, 2 w + 1
  // of the words w = m, m + 8, m + 16, m + 24. The norm's sum over 32 words in the order of a butterfly (words 16 apart,
  // 8, 4, 2, 1) then takes its first two steps inside a lane.
  const int gi = warp >> 1, seg = (warp & 1) * 2 + (lane >> 4), cm = lane & 7, chalf = (lane >> 3) & 1;
  const int grp = gi == 0 ? khead : gi == 1 ? p.kh + khead : 2 * p.kh + 2 * khead + gi - 2;
  const int c0 = grp * 128 + chalf * 64 + 2 * cm;        // columns c0 + 16 q, + 1
  float wv[8][4], rsv[8];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const uint4 u = *reinterpret_cast<const uint4*>(p.conv_w + (size_t)(c0 + 16 * q) * 4);
    wv[2 * q][0] = bf16lo(u.x); wv[2 * q][1] = bf16hi(u.x); wv[2 * q][2] = bf16lo(u.y); wv[2 * q][3] = bf16hi(u.y);
    wv[2 * q + 1][0] = bf16lo(u.z); wv[2 * q + 1][1] = bf16hi(u.z); wv[2 * q + 1][2] = bf16lo(u.w); wv[2 * q + 1][3] = bf16hi(u.w);
    if (p.rs) {
      rsv[2 * q] = p.rs[c0 + 16 * q];
      rsv[2 * q + 1] = p.rs[c0 + 16 * q + 1];
    }
  }
  __syncthreads();
  const uint32_t t0 = *tptr, mine = t0 + ((uint32_t)(w4 * 32) << 16);
  pdl_wait();
  PREP_PROBE(0);
  if (warp == 0 && elect_one()) {
    mb_expect(bLoad, 65536);
#pragma unroll
    for (int i = 0; i < 2; ++i) {   // (rows past R come as zeros)
      tma_3d(sm + L::oQK + i * 16384, &tmX, 64 * i, khead, r0, bLoad);
      tma_3d(sm + L::oQK + i * 16384 + 8192, &tmX, 64 * i, p.kh + khead, r0, bLoad);
      tma_3d(sm + L::oV + i * 8192, &tmX, 64 * i, 2 * p.kh + 2 * khead, r0, bLoad);
      tma_3d(sm + L::oV + 16384 + i * 8192, &tmX, 64 * i, 2 * p.kh + 2 * khead + 1, r0, bLoad);
    }
  }
  auto unpack = [&](const uint32_t w[4], float v[8], bool scale) {   // (the scale of a column applied on load: bf16(x rs))
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      v[2 * q] = bf16lo(w[q]);
      v[2 * q + 1] = bf16hi(w[q]);
      if (scale) {
        v[2 * q] *= rsv[2 * q];
        v[2 * q + 1] *= rsv[2 * q + 1];
        round2(v[2 * q], v[2 * q + 1]);
      }
    }
  };
  float hist[3][8];   // the three rows in front of the lane's first
  if (seg == 0) {
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      const int rr = r0 - 3 + i;       // (rows of the state carry their scale)
      const __nv_bfloat16* src = (rr < 0 ? p.conv_state + (size_t)(3 + rr) * p.C : p.x + (size_t)rr * p.ldx) + c0;
      uint32_t w[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) w[q] = *reinterpret_cast<const uint32_t*>(src + 16 * q);
      unpack(w, hist[i], p.rs && rr >= 0);
    }
  }
  const int tg = tid & 127;
  if (tg < kC) {   // the gates' inputs a and b, a row a thread (their arithmetic waits until the conv is done)
    float a = 0.f, bb = 0.f;
    if (tg < n) {
      const __nv_bfloat16* abr = p.ab + (size_t)(r0 + tg) * p.lda;
      float v[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int i = 0; i < 4; ++i)
        if (i < 2 || p.ab_lo) v[i] = bf2f(abr[gate_col(i)]) * ab_scale[i];
      if (p.ab_rs) {
        round2(v[0], v[1]);
        round2(v[2], v[3]);
      }
      a = v[0];
      bb = v[1];
      if (p.ab_lo) { a += v[2]; bb += v[3]; }
    }
    gm.set(0, tg, a);
    gm.set(1, tg, bb);
  }
  PREP_PROBE(1);
  mb_wait(bLoad, 0);
  PREP_PROBE(2);
  {
    const uint32_t op = sm + (gi < 2 ? L::oQK + gi * 8192 + chalf * 16384 : L::oV + (gi - 2) * 16384 + chalf * 8192);
    auto word = [&](int r, int q) { return op + unit_at(r, 2 * q + (cm >> 2)) + (cm & 3) * 4; };
    if (seg > 0) {
#pragma unroll
      for (int i = 0; i < 3; ++i) {
        uint32_t w[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) w[q] = lds4(word(16 * seg - 3 + i, q));
        unpack(w, hist[i], p.rs != nullptr);
      }
    }
    __syncthreads();   // (the rows above are overwritten from here on)
    const float qn = gi == 0 ? rsqrtf(128.f) : 1.f;
    float s0[8], s1[8], s2[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) { s0[j] = hist[0][j]; s1[j] = hist[1][j]; s2[j] = hist[2][j]; }
#pragma unroll 1
    for (int i4 = 0; i4 < 16; i4 += 4) {
      // word q of row r lies in unit (2 q + b) ^ (r & 7): over four rows r & 4 stays, and swaps the row's two 64-byte halves
      const uint32_t b = cm >> 2, rb = op + (16 * seg + i4) * 128 + (cm & 3) * 4, half0 = rb + (i4 & 4) * 16, half1 = rb + ((i4 & 4) ^ 4) * 16;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r = 16 * seg + i4 + i;
        uint32_t at_[4], w[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) at_[q] = (q < 2 ? half0 : half1) + i * 128 + (((2 * (q & 1)) ^ (i & 2)) + (b ^ (i & 1))) * 16;
#pragma unroll
        for (int q = 0; q < 4; ++q) w[q] = lds4(at_[q]);
        float s3[8], o[8];
        unpack(w, s3, p.rs != nullptr);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          float acc = wv[j][0] * s0[j];
          acc = fmaf(wv[j][1], s1[j], acc);
          acc = fmaf(wv[j][2], s2[j], acc);
          o[j] = fmaf(wv[j][3], s3[j], acc);
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) round2(o[2 * q], o[2 * q + 1]);
#pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = silu_raw(o[j]);
#pragma unroll
        for (int q = 0; q < 4; ++q) w[q] = pack_bf16x2(o[2 * q], o[2 * q + 1]);
        if (gi < 2) {
          float v[4];
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            o[2 * q] = bf16lo(w[q]);
            o[2 * q + 1] = bf16hi(w[q]);
            v[q] = o[2 * q] * o[2 * q] + o[2 * q + 1] * o[2 * q + 1];
          }
          float h_ = (v[0] + v[2]) + (v[1] + v[3]);
#pragma unroll
          for (int d = 4; d > 0; d >>= 1) h_ += __shfl_xor_sync(0xffffffffu, h_, d);
          h_ += __shfl_xor_sync(0xffffffffu, h_, 8);                     // the two halves
          const float inv = rsqrtf(h_ + 1e-6f) * qn;
#pragma unroll
          for (int q = 0; q < 4; ++q) w[q] = pack_bf16x2(o[2 * q] * inv, o[2 * q + 1] * inv);
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) sts4(at_[q], r < n ? w[q] : 0u);      // (rows past R stay zero)
#pragma unroll
        for (int j = 0; j < 8; ++j) { s0[j] = s1[j]; s1[j] = s2[j]; s2[j] = s3[j]; }
      }
    }
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  PREP_PROBE(3);
  // ---- Q K^T (rows 0 .. 63) and K K^T (rows 64 .. 127): 16 key columns an instruction
  if (warp == 2 && elect_one()) {
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const uint32_t o = sm + L::oQK + (ks >> 2) * 16384 + 32 * (ks & 3);
      umma(t0, op_k(o), op_k(o + 8192), umma_bf16(128, 64), ks > 0);
    }
    umma_commit(bK);
  }
  if (warp == 4 && elect_one()) {
    uint8_t* d = p.ws + ws_qk(p.nchunks, p.vh, khead, c);      // q and k for the scan
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      tma_store(d + i * 8192, sm + L::oQK + i * 16384, 8192);
      tma_store(d + 16384 + i * 8192, sm + L::oQK + i * 16384 + 8192, 8192);
    }
    tma_store_commit();
  }
  if (tg < kC) {   // ---- gates: gamma's increments and beta, then gamma's sums over the rows
    const float a = gm.gamma(tg), bb = gm.beta(tg);
    const float xa = a + dtb;
    const float sp = xa > 20.f ? xa : log1pf(expf(xa));
    float gl = nea * sp, b = 1.f / (1.f + expf(-bb));
    { float none = 0.f; round2(b, none); }
    if (tg >= n) gl = b = 0.f;
    gm.set(0, tg, gl);
    gm.set(1, tg, b);
  }
  __syncthreads();
  if (w4 == 0) {
    float a0 = gm.gamma(2 * lane), a1 = gm.gamma(2 * lane + 1), sum = a0 + a1;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const float y = __shfl_up_sync(0xffffffffu, sum, o);
      if (lane >= o) sum += y;
    }
    const float prev = sum - (a0 + a1);
    gm.set(0, 2 * lane, prev + a0);
    gm.set(0, 2 * lane + 1, prev + a0 + a1);
    gm.set(2, 2 * lane, gm.beta(2 * lane) * expf(prev + a0));
    gm.set(2, 2 * lane + 1, gm.beta(2 * lane + 1) * expf(prev + a0 + a1));
  }
  __syncthreads();
  if (tg < kC) {   // what the scan reads of them
    const float gC = gm.gamma(n - 1), gr = gm.gamma(tg);
    float* G = reinterpret_cast<float*>(ws + kWsG);
    G[tg] = tg < n ? expf(gC - gr) : 0.f;
    G[kC + tg] = expf(gr);
    if (tg == 0) G[2 * kC] = expf(gC);
  }
  PREP_PROBE(4);
  mb_wait(bK, 0);
  tm_after();
  PREP_PROBE(5);
  const uint32_t at = sm + L::oT + vh_ * L::szT, sv = sm + L::oV + vh_ * 16384;
  // sixteen columns from 16 q of a row of the product and e^(gamma_t - gamma_i) of them. (The exponentials are kept away from
  // the conditions on their use: a branch around each would take them one after another.)
  auto load_acc = [&](int q, float acc[16]) { tm_ld16(acc, mine + 16 * q); tm_ld_wait(); };
  auto decays = [&](const Gates& g, int t, int q, float ex[16]) {
    const float gt = g.gamma(t);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint4 w = lds16(g.a + (16 * q + 4 * i) * 4);
      ex[4 * i] = __uint_as_float(w.x); ex[4 * i + 1] = __uint_as_float(w.y);
      ex[4 * i + 2] = __uint_as_float(w.z); ex[4 * i + 3] = __uint_as_float(w.w);
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      ex[i] = expf(gt - ex[i]);
      asm volatile("" : "+f"(ex[i]));
    }
  };
  auto scale = [&](uint4 x, float c) {
    return make_uint4(pack_bf16x2(c * bf16lo(x.x), c * bf16hi(x.x)), pack_bf16x2(c * bf16lo(x.y), c * bf16hi(x.y)),
                      pack_bf16x2(c * bf16lo(x.z), c * bf16hi(x.z)), pack_bf16x2(c * bf16lo(x.w), c * bf16hi(x.w)));
  };
  // units first + lanes * i of the two v operands, eight loads in flight (one at a time, a load's way through the shared
  // memory is all a warp waits for)
  auto scale_v = [&](int first, int lanes, int from, int count) {
#pragma unroll 1
    for (int i8 = from; i8 < from + count; i8 += 8) {
      uint32_t a[8];
      uint4 x[8];
      float b[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int e = first + lanes * (i8 + i), v = e >> 10, half = (e >> 9) & 1, t = (e >> 3) & 63;
        a[i] = sm + L::oV + v * 16384 + half * 8192 + unit_at(t, e & 7);
        x[i] = lds16(a[i]);
        b[i] = (v ? g1 : g0).beta(t);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) sts16(a[i], scale(x[i], b[i]));
    }
  };
  if (warp == 4 || warp == 5) {
    // ---- P of both value heads (their products are the same): rows 0 .. 31 and 32 .. 63, staged where the q rows were
    const int t = tid & 63;
    if (warp == 4) tma_store_read();   // q and k have left
    bar_p();
#pragma unroll 1
    for (int q = 0; q < 4; ++q) {
      float acc[16];
      load_acc(q, acc);
#pragma unroll 1
      for (int v = 0; v < 2; ++v) {
        uint32_t w[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (q < 2 || warp == 5) {     // (rows 0 .. 31 have nothing in columns 32 .. 63)
          float ex[16];
          decays(v ? g1 : g0, t, q, ex);
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int col = 16 * q + 2 * i;
            w[i] = pack_bf16x2((col <= t ? ex[2 * i] : 0.f) * acc[2 * i], (col + 1 <= t ? ex[2 * i + 1] : 0.f) * acc[2 * i + 1]);
          }
        }
        const uint32_t o = sm + L::oQK + v * 16384;
        sts16(o + unit_at(t, 2 * q), make_uint4(w[0], w[1], w[2], w[3]));
        sts16(o + unit_at(t, 2 * q + 1), make_uint4(w[4], w[5], w[6], w[7]));
      }
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    bar_p();
    if (warp == 4) {
      if (elect_one()) {
#pragma unroll
        for (int v = 0; v < 2; ++v) tma_store(p.ws + ws_head(p.nchunks, 2 * khead + v, c) + kWsP, sm + L::oQK + v * 16384, 8192);
        tma_store_commit();
      }
      tma_store_read();
    }
  } else if (w4 >= 2) {
    // ---- A: a row a lane (below the diagonal: what lands on and above it is T's, written later; rows past R have beta 0)
    const int t = tid & 63;
    const float bt = gm.beta(t);
#pragma unroll 1
    for (int q = 0; q < (w4 == 2 ? 2 : 4); ++q) {
      float acc[16], ex[16];
      load_acc(q, acc);
      decays(gm, t, q, ex);
#pragma unroll
      for (int i = 0; i < 16; ++i) ex[i] = bt * ex[i] * acc[i];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        sts16(at_a(at, t, 16 * q + 4 * i), make_uint4(__float_as_uint(ex[4 * i]), __float_as_uint(ex[4 * i + 1]), __float_as_uint(ex[4 * i + 2]), __float_as_uint(ex[4 * i + 3])));
    }
  } else {
    // ---- warps 0, 1: beta v of the first value head over the raw v rows (the second's: warps 6, 7, beside the inverse)
    scale_v(tid, 64, 0, kC * (kD / 8) / 64);
  }
  PREP_PROBE(6);
  if (warp != 4 && warp != 5) bar_a();      // A is whole
  if (warp >= 4) {
    if (warp >= 6) scale_v(1024 + (tid & 63), 64, 0, kC * (kD / 8) / 64);
    bar_half(1);                       // P has left
    // ---- beta e^gamma k of both value heads, the second's where the q rows were, then the first's in place
    uint32_t a[8];
    uint4 x[8];
    float c0[8], c1[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int e = (tid & 127) + 128 * i, half = e >> 9, t = (e >> 3) & 63;
      a[i] = sm + L::oQK + half * 16384 + 8192 + unit_at(t, e & 7);
      x[i] = lds16(a[i]);
      c0[i] = g0.beta_eg(t);
      c1[i] = g1.beta_eg(t);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      sts16(a[i] - 8192, scale(x[i], c1[i]));
      sts16(a[i], scale(x[i], c0[i]));
    }
  } else if (warp < 4) {
    // ---- warps 0-3: T = (I + A)^-1, lanes 0-15 for the first value head, 16-31 for the second
    PREP_PROBE(7);
    const int hh = lane >> 4, cl = lane & 15;
    const uint32_t ah = sm + L::oT + hh * L::szT, dh = sm + L::oD + hh * L::szD;
    {
      // diagonal blocks, a warp each, lane -> column: T[t][j] = -sum_{i = j}^{t - 1} A[t][i] T[i][j], i ascending, row i's value
      // in the lane when step i needs it
      const int b0 = 16 * w4;
      float s_[16];
#pragma unroll
      for (int t = 0; t < 16; ++t) s_[t] = 0.f;
#pragma unroll
      for (int i4 = 0; i4 < 16; i4 += 4) {
        float a[16][4];
#pragma unroll
        for (int t = i4 + 1; t < 16; ++t) ld4_a(a[t], ah, b0 + t, b0 + i4);
#pragma unroll
        for (int i = i4; i < (i4 == 12 ? 15 : i4 + 4); ++i) {
          const float tij = i == cl ? 1.f : -s_[i];           // (columns right of the diagonal: s_ is still 0)
#pragma unroll
          for (int t = i + 1; t < 16; ++t) s_[t] = fmaf(a[t][i - i4], tij, s_[t]);
        }
      }
      bar_half(0);
#pragma unroll
      for (int t = 0; t < 16; ++t) {
        const uint32_t v = __float_as_uint(t < cl ? 0.f : t == cl ? 1.f : -s_[t]);
        if (t >= cl) sts4(at_t(ah, b0 + t, b0 + cl), v);
        sts4(at_d(dh, w4, t, cl ^ 3), v);
      }
      bar_half(0);
    }
    // block rows 1, 2, 3: block column 0 by warps 0 and 1 (two rows a lane), 1 by warp 2, 2 by warp 3 (four)
    const int cc = (cl & 3) * 4, r = w4 < 2 ? 8 * w4 + 2 * (cl >> 2) : cl & 12, J = w4 < 2 ? 0 : w4 - 1;
    float y[4][4];
    PREP_PROBE(16);
#pragma unroll 1
    for (int I = 1; I < 4; ++I) {
      if (w4 < 2) tile_x<2>(ah, dh, I, 0, r, cc); else if (J < I) tile_x<4>(ah, dh, I, J, r, cc);
      if (I == 3) PREP_PROBE(17);
      bar_half(0);
      if (I == 3) PREP_PROBE(18);
      if (w4 < 2) tile_y<2>(ah, dh, I, 0, r, cc, y); else if (J < I) tile_y<4>(ah, dh, I, J, r, cc, y);
      bar_half(0);
      if (w4 < 2) tile_put<2>(ah, I, 0, r, cc, y); else if (J < I) tile_put<4>(ah, I, J, r, cc, y);
      bar_half(0);
      if (I < 3) PREP_PROBE(18 + I);
    }
  }
  __syncthreads();
  PREP_PROBE(8);
  // ---- T in BF16 over A / T (through registers), K-contiguous rows
  const uint32_t sT = at;
  {
    uint4 w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int e = tg + 128 * i, t = e >> 3, u = e & 7;
      float a[8];
#pragma unroll
      for (int q = 0; q < 2; ++q) ld4_t(a + 4 * q, at, t, 8 * u + 4 * q);
#pragma unroll
      for (int q = 0; q < 8; ++q) a[q] = 8 * u + (q ^ 3) <= t ? a[q] : 0.f;       // (a[q]: column 8 u + (q ^ 3))
      w[i] = make_uint4(pack_bf16x2(a[3], a[2]), pack_bf16x2(a[1], a[0]), pack_bf16x2(a[7], a[6]), pack_bf16x2(a[5], a[4]));
    }
    bar_half(vh_);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int e = tg + 128 * i;
      sts16(sT + unit_at(e >> 3, e & 7), w[i]);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    bar_half(vh_);
  }
  PREP_PROBE(9);
  // ---- W = T (beta e^gamma K), then U = T (beta V): each value head its products, in 128 columns of its own
  const int t = w4 * 16 + lane;      // the chunk row of lanes 0-15
  const uint32_t acc = mine + 128 * vh_;
  constexpr uint32_t i2 = umma_bf16(64, 128) | kBmn;
  tm_after();
  if (w4 == 0 && elect_one()) {
#pragma unroll
    for (int ks = 0; ks < 4; ++ks)
      umma(t0 + 128 * vh_, op_k(sT + 32 * ks), op_mn(sm + L::oQK + (vh_ ? 0 : 8192) + ks * 2048, 16384), i2, ks > 0);
    umma_commit(bW + 16 * vh_);
  }
  jitter();
  mb_wait(bW + 16 * vh_, 0);
  tm_after();
  PREP_PROBE(10);
  // W to where its operand beta e^gamma k was; once the accumulators are read, U takes them
  const uint32_t sk = sm + L::oQK + (vh_ ? 0 : 8192);
#pragma unroll 1
  for (int q2 = 0; q2 < 8; q2 += 2) {
    float x[2][16];
#pragma unroll
    for (int i = 0; i < 2; ++i) tm_ld16(x[i], acc + 16 * (q2 + i));
    tm_ld_wait();
    if (lane < 16) {
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const float* v = x[u >> 1] + 8 * (u & 1);
        sts16(sk + (q2 >> 2) * 16384 + unit_at(t, (2 * q2 + u) & 7),
              make_uint4(pack_bf16x2(v[0], v[1]), pack_bf16x2(v[2], v[3]), pack_bf16x2(v[4], v[5]), pack_bf16x2(v[6], v[7])));
      }
    }
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  bar_half(vh_);
  if (w4 == 0) {
    tm_after();
    if (elect_one()) {
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) umma(t0 + 128 * vh_, op_k(sT + 32 * ks), op_mn(sv + ks * 2048, 8192), i2, ks > 0);
      umma_commit(bU + 16 * vh_);
      tma_store(ws + kWsW, sk, 8192);
      tma_store(ws + kWsW + 8192, sk + 16384, 8192);
      tma_store_commit();
    }
    tma_store_read();
  }
  PREP_PROBE(11);
  jitter();
  mb_wait(bU + 16 * vh_, 0);
  tm_after();
  bar_half(vh_);                        // W has left, and U's operand beta v is done with
  PREP_PROBE(12);
#pragma unroll 1
  for (int q2 = 0; q2 < 8; q2 += 2) {
    float a[2][16];
#pragma unroll
    for (int i = 0; i < 2; ++i) tm_ld16(a[i], acc + 16 * (q2 + i));
    tm_ld_wait();
    if (lane < 16) {
      const uint32_t o = q2 < 4 ? sv + (q2 >> 1) * 8192 : sk + ((q2 >> 1) & 1) * 16384;
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const float* v = a[u >> 2] + 4 * (u & 3);
        sts16(o + unit_at(t, u), make_uint4(__float_as_uint(v[0]), __float_as_uint(v[1]), __float_as_uint(v[2]), __float_as_uint(v[3])));
      }
    }
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  bar_half(vh_);
  if (w4 == 0) {
    if (elect_one()) {
      tma_store(ws + kWsU, sv, 16384);
      tma_store(ws + kWsU + 16384, sk, 8192);
      tma_store(ws + kWsU + 24576, sk + 16384, 8192);
      tma_store_commit();
    }
    tma_store_read();
  }
  PREP_PROBE(13);
  __syncthreads();
  if (warp == 0) tm_dealloc(t0, 256);
}

// ------------------------------------------------------------------------------------------------- scan + output
// A block owns VB rows of one head's state for the whole run (rows of S do not depend on each other) and steps through
// the chunks: S0 = S in BF16 pairs hi + lo; V = U - W S0^T; O = e^gamma (Q S0^T) + P V; S = e^gamma_last S0 + (D V)^T K.
// Only S0 -> V -> S is a chain; the output hangs beside it. Warps 0-3 carry the state; warps 4-7 write the output behind
// them (two chunks' accumulators, so they do not hold the state up). Warp 8 issues every product, in the order the chain
// wants them: W S0^T; Q S0^T while V is made; the update of S; P V while the next S0 is made -- a product's operands cross
// the shared memory's port at some 110 bytes a clock, so two products at a time would only slow each other down. It also
// brings the operands of the chunk after the next. No block waits for another.
//
// N of every product is the block's VB state rows; M is the chunk's rows (64), for S^T the 128 key columns. An M = 128
// product leaves its row m in TMEM row m, an M = 64 product its rows 16 w .. 16 w + 15 in the first 16 of warp w's 32 TMEM
// rows. So a lane of warps 0-3 holds a key column of S, then (lanes 0-15) a row of V.
struct ScanArgs {
  float* state;           // [vh][D][D]
  __nv_bfloat16* out;     // [R][vh][D]
  const uint8_t* ws;
  // the conv state after the run (its last three rows), written beside the output: the prep kernel has read the old one
  const __nv_bfloat16* x;
  int ldx;
  const float* rs;
  __nv_bfloat16* conv_state;
  int C;
  int R, kh, vh, nchunks;
};

template <int VB>
struct Scan {
  static constexpr int RB = VB * 2;                                  // bytes of an operand row of VB columns
  static constexpr int oW = 0, oQ = 16384, oK = 32768, oP = oK + 16384, oU = oP + 8192, oG = oU + VB / 32 * 8192;   // a chunk's slot
  static constexpr int slot = oG + 1024;
  static constexpr int oHi = 2 * slot, oLo = oHi + kD * RB;          // S0 [D][VB]
  static constexpr int oDh = oLo + kD * RB, oDl = oDh + kC * RB, oV = oDl + kC * RB;   // D V hi, lo, V [C][VB]
  static constexpr int oO = oV + kC * RB;                            // a chunk's output on its way out [C][VB]
  static constexpr int oBar = oO + kC * RB, smem = oBar + 128 + 1024;
  static constexpr int tS = 0, tQ = VB, tP = 3 * VB, tW = 5 * VB;    // accumulators, VB columns each: S^T, Q S0^T x 2, P V x 2, W S0^T
  static constexpr int cols = VB == 64 ? 512 : 256;
  static constexpr int threads = 9 * 32;
};

template <int VB>
__global__ void __launch_bounds__(Scan<VB>::threads, 1) wy_scan_umma_kernel(const __grid_constant__ CUtensorMap tmO,
                                                                            const __grid_constant__ ScanArgs p) {
  using L = Scan<VB>;
  constexpr int RB = L::RB, UN = RB / 16, NG = VB / 16;
  extern __shared__ uint8_t raw[];
  uint8_t* base = align1024(raw);
  const uint32_t sm = sa(base);
  uint32_t* tptr = reinterpret_cast<uint32_t*>(base + L::oBar + 120);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int h = blockIdx.y, vb = blockIdx.x * VB, khead = h / (p.vh / p.kh);
  // a barrier per slot where a waiter may fall behind: a phase cannot pass before its waiters have seen the one before
  const uint32_t full = sm + L::oBar, doneQ = full + 16, doneP = doneQ + 16, outFree = doneP + 16, readyS0 = outFree + 16,
                 readyV = readyS0 + 8, doneW = readyV + 8, doneS = doneW + 8;
  if (tid == 0) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      mb_init(full + 8 * i, 1);
      mb_init(doneQ + 8 * i, 1);
      mb_init(doneP + 8 * i, 1);
      mb_init(outFree + 8 * i, 4);
    }
    mb_init(readyS0, 128);
    mb_init(readyV, 128);
    mb_init(doneW, 1);
    mb_init(doneS, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (warp == 0) tm_alloc(sa(tptr), L::cols);
  __syncthreads();
  const uint32_t t0 = *tptr;
  const uint32_t mine = t0 + ((uint32_t)((warp & 3) * 32) << 16);     // a warp reads and writes its own 32 rows
  const int w4 = warp & 3, t = w4 * 16 + lane;                        // the chunk row of lanes 0-15
  pdl_wait();
  const int nc = p.nchunks;
  const uint8_t* wsh = p.ws + ws_head(nc, h, 0);
  if (warp < 4) {   // ------------------------------------------------------------------------------ the state
    float* st = p.state + ((size_t)h * kD + vb) * kD + tid;
    float S[NG][16];
#pragma unroll
    for (int g = 0; g < NG; ++g)
#pragma unroll
      for (int i = 0; i < 16; ++i) S[g][i] = st[(16 * g + i) * kD];
    mb_wait(full, 0);
    float eC = __uint_as_float(lds4(sm + L::oG + 512));                 // e^gamma_last of the chunk
#pragma unroll 1
    for (int c = 0; c < nc; ++c) {
      const int s = c & 1;
      const uint32_t slot = sm + s * L::slot;
      if (tid == 0) WY_PROBE(c, 0);
      jitter();
      if (tid == 0) WY_PROBE(c, 1);
      // S0 in BF16 pairs, a row of shared memory per key column; e^gamma_last S0 is where the update starts
#pragma unroll
      for (int g = 0; g < NG; ++g) {
        uint32_t hi[8], lo[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) split2(S[g][2 * i], S[g][2 * i + 1], hi[i], lo[i]);
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const uint32_t at = unit_at<UN>(tid, 2 * g + u);
          sts16(sm + L::oHi + at, make_uint4(hi[4 * u], hi[4 * u + 1], hi[4 * u + 2], hi[4 * u + 3]));
          sts16(sm + L::oLo + at, make_uint4(lo[4 * u], lo[4 * u + 1], lo[4 * u + 2], lo[4 * u + 3]));
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) S[g][i] *= eC;
        tm_st16(mine + L::tS + 16 * g, S[g]);
      }
      to_tensor();
      jitter();
      mb_arrive(readyS0);
      if (tid == 0) WY_PROBE(c, 2);
      // while the product runs: this chunk's U (row t) and decay, the next chunk's arrival
      auto load_u = [&](int g, float (&d)[16]) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const uint4 w = lds16(slot + L::oU + (g >> 1) * 8192 + unit_at(t, (g & 1) * 4 + q));
          d[4 * q] = __uint_as_float(w.x); d[4 * q + 1] = __uint_as_float(w.y);
          d[4 * q + 2] = __uint_as_float(w.z); d[4 * q + 3] = __uint_as_float(w.w);
        }
      };
      float u[NG][16], dec = 0.f;
      if (lane < 16) {
        dec = __uint_as_float(lds4(slot + L::oG + 4 * t));
#pragma unroll
        for (int g = 0; g < (VB == 32 ? NG : 0); ++g) load_u(g, u[g]);      // (64 columns do not fit beside the rest)
      }
      if (c + 1 < nc) {
        mb_wait(full + 8 * (s ^ 1), ((c + 1) >> 1) & 1);
        eC = __uint_as_float(lds4(sm + (s ^ 1) * L::slot + L::oG + 512));
      }
      jitter();
      mb_wait(doneW, c & 1);
      tm_after();
      if (tid == 0) WY_PROBE(c, 3);
      // V = U - W S0^T (row t), D V in BF16 pairs, V in BF16. (Rows past R: the decay is 0, and no row of P reads them.)
      float acc[NG][16];
#pragma unroll
      for (int g = 0; g < NG; ++g) tm_ld16(acc[g], mine + L::tW + 16 * g);   // (whole warps execute TMEM loads)
      tm_ld_wait();
      if (lane < 16) {
#pragma unroll
        for (int g = 0; g < NG; ++g) {
          if (VB != 32) load_u(g, u[g]);
#pragma unroll
          for (int un = 0; un < 2; ++un) {
            uint32_t dh[4], dl[4], vn[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const int e = 8 * un + 2 * i;
              const float x0 = u[g][e] - acc[g][e], x1 = u[g][e + 1] - acc[g][e + 1];
              split2(__fmul_rn(x0, dec), __fmul_rn(x1, dec), dh[i], dl[i]);
              vn[i] = pack_bf16x2(x0, x1);
            }
            const uint32_t at = unit_at<UN>(t, 2 * g + un);
            sts16(sm + L::oDh + at, make_uint4(dh[0], dh[1], dh[2], dh[3]));
            sts16(sm + L::oDl + at, make_uint4(dl[0], dl[1], dl[2], dl[3]));
            sts16(sm + L::oV + at, make_uint4(vn[0], vn[1], vn[2], vn[3]));
          }
        }
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      jitter();
      mb_arrive(readyV);
      if (tid == 0) WY_PROBE(c, 4);
      jitter();
      mb_wait(doneS, c & 1);
      tm_after();
      if (tid == 0) WY_PROBE(c, 5);
#pragma unroll
      for (int g = 0; g < NG; ++g) tm_ld16(S[g], mine + L::tS + 16 * g);
      tm_ld_wait();
    }
#pragma unroll
    for (int g = 0; g < NG; ++g)
#pragma unroll
      for (int i = 0; i < 16; ++i) st[(16 * g + i) * kD] = S[g][i];
  } else if (warp == 8) {   // ------------------------------------------------------- the operands and the products
    const uint8_t* wqk = p.ws + ws_qk(nc, p.vh, khead, 0);
    constexpr uint32_t i64 = umma_bf16(64, VB) | kBmn, iS = umma_bf16(128, VB) | kAmn | kBmn;
    auto fetch = [&](int c) {
      const uint32_t slot = sm + (c & 1) * L::slot, bar = full + 8 * (c & 1);
      const uint8_t* w = wsh + (size_t)c * kWsChunk;
      mb_expect(bar, L::slot);
      tma_1d(slot + L::oG, w + kWsG, 1024, bar);
      tma_1d(slot + L::oW, w + kWsW, 16384, bar);
      tma_1d(slot + L::oQ, wqk + (size_t)c * kWsQK, 32768, bar);      // q, then k
      tma_1d(slot + L::oU, w + kWsU + vb / 32 * 8192, VB / 32 * 8192, bar);
      tma_1d(slot + L::oP, w + kWsP, 8192, bar);
    };
    if (elect_one()) {
      fetch(0);
      if (nc > 1) fetch(1);
    }
#pragma unroll 1
    for (int c = 0; c < nc; ++c) {
      const int s = c & 1;
      const uint32_t slot = sm + s * L::slot;
      mb_wait(full + 8 * s, (c >> 1) & 1);
      mb_wait(readyS0, c & 1);
      jitter();
      tm_after();
      if (elect_one()) {
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {   // W S0^T: hi then lo of every 16 key columns
          const uint64_t a = op_k(slot + L::oW + (ks >> 2) * 8192 + 32 * (ks & 3));
          umma(t0 + L::tW, a, op_mn<RB>(sm + L::oHi + ks * 16 * RB), i64, ks > 0);
          umma(t0 + L::tW, a, op_mn<RB>(sm + L::oLo + ks * 16 * RB), i64, 1);
        }
        umma_commit(doneW);
      }
      if (c >= 2) mb_wait(outFree + 8 * s, ((c >> 1) - 1) & 1);
      if (elect_one()) {
#pragma unroll
        for (int ks = 0; ks < 8; ++ks)     // Q S0^T: hi
          umma(t0 + L::tQ + s * VB, op_k(slot + L::oQ + (ks >> 2) * 8192 + 32 * (ks & 3)), op_mn<RB>(sm + L::oHi + ks * 16 * RB), i64, ks > 0);
        umma_commit(doneQ + 8 * s);
      }
      jitter();
      mb_wait(readyV, c & 1);
      tm_after();
      if (elect_one()) {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {   // S^T += K^T (D V)
          const uint64_t a = op_mn(slot + L::oK + ks * 2048, 8192);
          umma(t0 + L::tS, a, op_mn<RB>(sm + L::oDh + ks * 16 * RB), iS, 1);
          umma(t0 + L::tS, a, op_mn<RB>(sm + L::oDl + ks * 16 * RB), iS, 1);
        }
        umma_commit(doneS);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks)     // P V
          umma(t0 + L::tP + s * VB, op_k(slot + L::oP + 32 * ks), op_mn<RB>(sm + L::oV + ks * 16 * RB), i64, ks > 0);
        umma_commit(doneP + 8 * s);
      }
      jitter();
      mb_wait(doneP + 8 * s, (c >> 1) & 1);      // every product of this chunk is done: its slot is free
      if (c + 2 < nc && elect_one()) fetch(c + 2);
    }
  } else if (warp < 8) {   // ------------------------------------------------------------------------- the output
    if (p.conv_state) {
      const int per = p.C / (gridDim.x * gridDim.y), i = tid - 128, col = (blockIdx.y * gridDim.x + blockIdx.x) * per + i;
      if (i < per) {
        __nv_bfloat16 v[3];
#pragma unroll
        for (int j = 0; j < 3; ++j) {
          const int src = p.R - 3 + j;
          if (src < 0) {
            v[j] = p.conv_state[(size_t)(3 + src) * p.C + col];
          } else {
            const __nv_bfloat16 y = p.x[(size_t)src * p.ldx + col];
            v[j] = p.rs ? __float2bfloat16_rn(__bfloat162float(y) * p.rs[col]) : y;
          }
        }
#pragma unroll
        for (int j = 0; j < 3; ++j) p.conv_state[(size_t)j * p.C + col] = v[j];
      }
    }
#pragma unroll 1
    for (int c = 0; c < nc; ++c) {
      const int s = c & 1;
      float aq[NG][16], ap[NG][16], e_ = 0.f;
      if (lane < 16) e_ = *reinterpret_cast<const float*>(wsh + (size_t)c * kWsChunk + kWsG + 256 + 4 * t);
      mb_wait(doneQ + 8 * s, (c >> 1) & 1);
      tm_after();
#pragma unroll
      for (int g = 0; g < NG; ++g) tm_ld16(aq[g], mine + L::tQ + s * VB + 16 * g);
      mb_wait(doneP + 8 * s, (c >> 1) & 1);
      tm_after();
#pragma unroll
      for (int g = 0; g < NG; ++g) tm_ld16(ap[g], mine + L::tP + s * VB + 16 * g);
      tm_ld_wait();
      jitter();
      if (lane == 0) mb_arrive(outFree + 8 * s);
      // a warp's sixteen rows (those past R are cut off by the tensor's bounds), when the last chunk's have left
      jitter();
      tma_store_read();
      const uint32_t so = sm + L::oO + w4 * 16 * RB;
      if (lane < 16) {
#pragma unroll
        for (int g = 0; g < NG; ++g)
#pragma unroll
          for (int un = 0; un < 2; ++un) {
            uint32_t w[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const int e = 8 * un + 2 * i;
              w[i] = pack_bf16x2(e_ * aq[g][e] + ap[g][e], e_ * aq[g][e + 1] + ap[g][e + 1]);
            }
            sts16(so + unit_at<UN>(lane, 2 * g + un), make_uint4(w[0], w[1], w[2], w[3]));
          }
      }
      __syncwarp();
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      if (c * kC + w4 * 16 < p.R && elect_one()) tma_store_3d(&tmO, vb, h, c * kC + w4 * 16, so);
      tma_store_commit();
    }
    tma_store_read();
  }
  __syncthreads();
  if (warp == 0) tm_dealloc(t0, L::cols);
}

typedef CUresult (*EncodeTiled)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                                const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

// boxes of `cols` columns x 1 head x `rows` rows of [R][heads][128] BF16 (a row every `row` elements), swizzled over their 64 or
// 128 bytes; rows past R are read as zeros and not written
bool rows_map(CUtensorMap* m, const void* p, int R, int heads, int row, int cols, int rows) {
  static EncodeTiled fn = [] {
    void* fp = nullptr;
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fp, cudaEnableDefault, &q);
    return reinterpret_cast<EncodeTiled>(fp);
  }();
  if (!fn) return false;
  const cuuint64_t dims[3] = {(cuuint64_t)kD, (cuuint64_t)heads, (cuuint64_t)R};
  const cuuint64_t strides[2] = {(cuuint64_t)kD * 2, (cuuint64_t)row * 2};
  const cuuint32_t box[3] = {(cuuint32_t)cols, 1, (cuuint32_t)rows}, es[3] = {1, 1, 1};
  return fn(m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(p), dims, strides, box, es,
            CU_TENSOR_MAP_INTERLEAVE_NONE, cols == 64 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B,
            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

template <int VB>
int launch_scan(const ScanArgs& p, cudaStream_t s, int pdl) {
  static const bool attr = cudaFuncSetAttribute(wy_scan_umma_kernel<VB>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                Scan<VB>::smem) == cudaSuccess;
  CUtensorMap mo;
  if (!attr) return 3;
  if (!rows_map(&mo, p.out, p.R, p.vh, p.vh * kD, VB, 16)) return 4;
  return rc_of(launch_k(wy_scan_umma_kernel<VB>, dim3(kD / VB, p.vh), dim3(Scan<VB>::threads), Scan<VB>::smem, s, pdl, mo, p));
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

extern "C" size_t frt_hy_gdn_long_umma_ws_bytes(int R, int kh, int vh) { return ws_qk((R + kC - 1) / kC, vh, kh, 0); }

extern "C" int frt_hy_gdn_long_umma(const frt_hy_gdn_long_umma_args* a, cudaStream_t s) {
  const int R = a->R, kh = a->kh, vh = a->vh, C = (2 * kh + vh) * kD;
  if (R < 1 || kh < 1 || vh != 2 * kh) return 1;      // two value heads per key head
  if (((uintptr_t)a->x | (uintptr_t)a->ws | (uintptr_t)a->out | (uintptr_t)a->conv_w) & 15 || a->ldx % 8) return 2;
  static const bool attr = cudaFuncSetAttribute(wy_prep_umma_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                Prep::smem) == cudaSuccess;
  if (!attr) return 3;
  const int vb = a->vb ? a->vb : 32, nc = (R + kC - 1) / kC;
  const __nv_bfloat16* x = (const __nv_bfloat16*)a->x;
  if (a->stage != 2) {
    CUtensorMap mx;
    if (!rows_map(&mx, x, R, C / kD, a->ldx, 64, kC)) return 4;
    const PrepArgs p{x, a->ldx, a->rs, (const __nv_bfloat16*)a->conv_w, (const __nv_bfloat16*)a->conv_state,
                     (const __nv_bfloat16*)a->ab, a->ldab, a->ab_lo, a->neg_exp_a, a->dt_bias, a->ab_rs, (uint8_t*)a->ws,
                     R, kh, vh, nc, C};
    const int rc = rc_of(launch_k(wy_prep_umma_kernel, dim3(kh, nc), dim3(256), Prep::smem, s, a->pdl, mx, p));
    if (rc || a->stage == 1) return rc;
  }
  const ScanArgs p{a->rec_state, (__nv_bfloat16*)a->out, (const uint8_t*)a->ws, x, a->ldx, a->rs,
                   (__nv_bfloat16*)a->conv_state, C, R, kh, vh, nc};
  if (vb == 64) return launch_scan<64>(p, s, a->pdl);
  if (vb == 32) return launch_scan<32>(p, s, a->pdl);
  return 1;
}

#ifdef FRT_HY_WY_PROBE
extern "C" int frt_hy_wy_blocks_per_sm(int which) {
  int n = -1;
  if (which == 0) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, wy_prep_umma_kernel, 256, Prep::smem);
  if (which == 1) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, wy_scan_umma_kernel<32>, 288, Scan<32>::smem);
  if (which == 2) cudaDeviceGetAttribute(&n, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0);
  if (which == 3) n = Prep::smem;
  return n;
}
extern "C" int frt_hy_wy_probe(void* host, int bytes) { return (int)cudaMemcpyFromSymbol(host, g_wy_probe, bytes); }
extern "C" int frt_hy_wy_prep_probe(void* host, int bytes) { return (int)cudaMemcpyFromSymbol(host, g_wy_prep_probe, bytes); }
#endif
