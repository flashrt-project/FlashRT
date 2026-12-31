// The instructions the fused kernels for sm_89 are written with, one name for each that C++ has no spelling for. Units are
// compiled with --ftz=true --fmad=false: a fused multiply-add is where the source says fmaf.
#pragma once
#include <cstdint>
#include <utility>

#include "../../fused_sm89_registry.h"

// A kernel, on the list of fused_sm89_registry.h
#define FUSED_KERNEL(NAME, THREADS, ...)                                                                      \
    __global__ void __launch_bounds__(THREADS) NAME(__VA_ARGS__);                                             \
    static const KernelEntry NAME##_entry(#NAME, #__VA_ARGS__, THREADS, reinterpret_cast<const void*>(NAME)); \
    __global__ void __launch_bounds__(THREADS) NAME(__VA_ARGS__)
#define FUSED_FN __device__ __forceinline__
#define FUSED_ROLLED _Pragma("unroll 1")

namespace flash_rt {
namespace groot_n17_fused {
namespace sm89 {
using fused_sm89::KernelEntry;

extern __shared__ __align__(128) char block_memory[];         // the shared memory a launch provides

// f(0) .. f(N - 1), each with a number the compiler has from the start: arrays indexed by it are registers wherever the loop
// stands. With an unrolled loop inside another loop they end up in memory.
template <int I> struct Index { __host__ __device__ constexpr operator int() const { return I; } };
template <class F, int... I> FUSED_FN void each_of(std::integer_sequence<int, I...>, const F& f) {
    (f(Index<I>{}), ...);
}
template <int N, class F> FUSED_FN void each(const F& f) { each_of(std::make_integer_sequence<int, N>{}, f); }

// ── Arithmetic ──────────────────────────────────────────────────────────
FUSED_FN uint32_t bits(float x) { return __float_as_uint(x); }
FUSED_FN float as_float(uint32_t x) { return __uint_as_float(x); }
FUSED_FN float rcp_approx(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
FUSED_FN float rsqrt_approx(float x) { float y; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
FUSED_FN float exp2_approx(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
FUSED_FN float tanh_approx(float x) { float y; asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
FUSED_FN float lane_xor(float x, int mask) { return __shfl_xor_sync(0xffffffffu, x, mask); }
// To the nearest whole number, ties to even, for |x| < 2^62: multiples of 2^31 and what is left of them
FUSED_FN int64_t round_to_int64(float x) {
    int high, low;
    asm("cvt.rni.s32.f32 %0, %1;" : "=r"(high) : "f"(x * (1.f / 2147483648.f)));
    asm("cvt.rni.s32.f32 %0, %1;" : "=r"(low) : "f"(fmaf(static_cast<float>(high), -2147483648.f, x)));
    return (static_cast<int64_t>(high) << 31) + low;
}
// x (1 + tanh(x (a + b x^2))) / 2, and x / (1 + exp(-x)) in the same form
FUSED_FN float gelu(float x) {
    const float h = x * 0.5f;
    return fmaf(h, tanh_approx(x * fmaf(x * x, 0.044715f * 0.7978845608028654f, 0.7978845608028654f)), h);
}
FUSED_FN float silu(float x) { const float h = x * 0.5f; return fmaf(h, tanh_approx(h), h); }

// Pairs of 16-bit numbers in a word, the first in its low half
FUSED_FN uint32_t to_bf16(float lo, float hi) {
    uint32_t y; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(y) : "f"(hi), "f"(lo)); return y;
}
FUSED_FN uint32_t to_fp16(float lo, float hi) {
    uint32_t y; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(y) : "f"(hi), "f"(lo)); return y;
}
FUSED_FN float from_fp16(uint16_t x) { float y; asm("cvt.f32.f16 %0, %1;" : "=f"(y) : "h"(x)); return y; }
FUSED_FN float2 from_fp16(uint32_t w) {
    return {from_fp16(static_cast<uint16_t>(w)), from_fp16(static_cast<uint16_t>(w >> 16))};
}

// ── Memory ──────────────────────────────────────────────────────────────
template <class T> FUSED_FN T load(const void* at, uint64_t bytes = 0) {
    return *reinterpret_cast<const T*>(static_cast<const char*>(at) + bytes);
}
template <class T> FUSED_FN void store(void* at, uint64_t bytes, T value) {
    *reinterpret_cast<T*>(static_cast<char*>(at) + bytes) = value;
}
// Constants read once: past the L1 cache
FUSED_FN uint32_t load_uncached(const void* at) {
    uint32_t x; asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(x) : "l"(at)); return x;
}
FUSED_FN void load_uncached(uint32_t (&x)[2], const void* at) {
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];" : "=r"(x[0]), "=r"(x[1]) : "l"(at));
}
FUSED_FN void load_uncached(uint32_t (&x)[4], const void* at) {
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3]) : "l"(at));
}
FUSED_FN float2 load_uncached2(const void* at) {
    float2 x; asm volatile("ld.global.nc.L1::no_allocate.v2.f32 {%0, %1}, [%2];" : "=f"(x.x), "=f"(x.y) : "l"(at)); return x;
}
FUSED_FN float4 load_uncached4(const void* at) {
    float4 x;
    asm volatile("ld.global.nc.L1::no_allocate.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(x.x), "=f"(x.y), "=f"(x.z), "=f"(x.w) : "l"(at));
    return x;
}
// Stores where `ok`, by predicate: a branch would hold up what the compiler has to leave behind it
FUSED_FN void store_if(bool ok, char* at, uint32_t x) {
    asm volatile("{ .reg .pred p;\n setp.ne.u32 p, %2, 0;\n @p st.global.u32 [%0], %1; }"
                 :: "l"(at), "r"(x), "r"(uint32_t(ok)) : "memory");
}
FUSED_FN void store_if(bool ok, char* at, const uint2& x) {
    asm volatile("{ .reg .pred p;\n setp.ne.u32 p, %3, 0;\n @p st.global.v2.u32 [%0], {%1, %2}; }"
                 :: "l"(at), "r"(x.x), "r"(x.y), "r"(uint32_t(ok)) : "memory");
}
FUSED_FN void store_if(bool ok, char* at, const float4& x) {
    asm volatile("{ .reg .pred p;\n setp.ne.u32 p, %5, 0;\n @p st.global.v4.f32 [%0], {%1, %2, %3, %4}; }"
                 :: "l"(at), "f"(x.x), "f"(x.y), "f"(x.z), "f"(x.w), "r"(uint32_t(ok)) : "memory");
}
// 32-bit addresses of shared memory
FUSED_FN uint32_t shared_address(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
FUSED_FN float load_shared(uint32_t at) {
    float x; asm volatile("ld.shared.f32 %0, [%1];" : "=f"(x) : "r"(at) : "memory"); return x;
}
FUSED_FN float2 load_shared2(uint32_t at) {
    float2 x; asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(x.x), "=f"(x.y) : "r"(at) : "memory"); return x;
}
FUSED_FN float4 load_shared4(uint32_t at) {
    float4 x;
    asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(x.x), "=f"(x.y), "=f"(x.z), "=f"(x.w) : "r"(at) : "memory");
    return x;
}
FUSED_FN longlong2 load_shared_pair(uint32_t at) {
    longlong2 x; asm volatile("ld.shared.v2.s64 {%0, %1}, [%2];" : "=l"(x.x), "=l"(x.y) : "r"(at) : "memory"); return x;
}
FUSED_FN void store_shared_pair(uint32_t at, longlong2 x) {
    asm volatile("st.shared.v2.s64 [%0], {%1, %2};" :: "r"(at), "l"(x.x), "l"(x.y) : "memory");
}
FUSED_FN uint2 load_shared_words(uint32_t at) {
    uint2 x; asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(x.x), "=r"(x.y) : "r"(at) : "memory"); return x;
}
FUSED_FN uint32_t load_shared_word(uint32_t at) {
    uint32_t x; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(x) : "r"(at) : "memory"); return x;
}
FUSED_FN void store_shared(uint32_t at, float x) { asm volatile("st.shared.f32 [%0], %1;" :: "r"(at), "f"(x) : "memory"); }
FUSED_FN void store_shared(uint32_t at, uint32_t x) { asm volatile("st.shared.u32 [%0], %1;" :: "r"(at), "r"(x) : "memory"); }
FUSED_FN void store_shared(uint32_t at, uint16_t x) { asm volatile("st.shared.u16 [%0], %1;" :: "r"(at), "h"(x) : "memory"); }
FUSED_FN uint4 load_shared_words4(uint32_t at) {
    uint4 x;
    asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w) : "r"(at) : "memory");
    return x;
}
FUSED_FN void store_shared2(uint32_t at, float2 x) {
    asm volatile("st.shared.v2.f32 [%0], {%1, %2};" :: "r"(at), "f"(x.x), "f"(x.y) : "memory");
}
FUSED_FN void store_shared4(uint32_t at, float4 x) {
    asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(at), "f"(x.x), "f"(x.y), "f"(x.z), "f"(x.w) : "memory");
}

// ── Order ───────────────────────────────────────────────────────────────
// Barriers 1 .. 15 of a block, for `threads` of its threads (whole warps): who only arrives goes on at once.
FUSED_FN void barrier_arrive(int which, int threads) { asm volatile("bar.arrive %0, %1;" :: "r"(which), "r"(threads) : "memory"); }
FUSED_FN void barrier_meet(int which, int threads) { asm volatile("bar.sync %0, %1;" :: "r"(which), "r"(threads) : "memory"); }
FUSED_FN void warp_barrier() { asm volatile("bar.warp.sync 0xffffffff;" ::: "memory"); }
FUSED_FN void block_barrier() { asm volatile("bar.sync 0;" ::: "memory"); }
// Counts in shared memory, for warps that go on as soon as what they need is there and do not wait for each other: say() behind
// what the count stands for, wait_for() in front of its use
FUSED_FN void say(uint32_t at, uint32_t n, bool mine) {
    asm volatile("{ .reg .pred p;\n setp.ne.u32 p, %2, 0;\n fence.acq_rel.cta;\n @p st.relaxed.cta.shared.u32 [%0], %1; }"
                 :: "r"(at), "r"(n), "r"(uint32_t(mine)) : "memory");
}
FUSED_FN uint32_t look_at_count(uint32_t at) {
    uint32_t n; asm volatile("ld.relaxed.cta.shared.u32 %0, [%1];" : "=r"(n) : "r"(at) : "memory"); return n;
}
// An acquiring load is an ordinary one to the machine, while a fence holds up all a warp has behind it.
FUSED_FN uint32_t acquire_count(uint32_t at) {
    uint32_t n; asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(n) : "r"(at) : "memory"); return n;
}
FUSED_FN void wait_for(uint32_t at, uint32_t n) { while (static_cast<int32_t>(acquire_count(at) - n) < 0) {} }
// x, computed here: without this the compiler works addresses out again in every round of a loop.
FUSED_FN uint32_t computed_here(uint32_t x) { asm volatile("" : "+r"(x)); return x; }
// Words in device memory that other blocks write while this one looks: past the L1 cache
FUSED_FN uint32_t look_at_word(const uint32_t* at) {
    uint32_t n; asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(n) : "l"(at) : "memory"); return n;
}
// Two pairs of words, each pair there or not there as a whole
FUSED_FN uint4 look_at_pairs(const void* at) {
    unsigned long long x, y; asm volatile("ld.relaxed.gpu.global.v2.u64 {%0, %1}, [%2];" : "=l"(x), "=l"(y) : "l"(at) : "memory");
    return {uint32_t(x), uint32_t(x >> 32), uint32_t(y), uint32_t(y >> 32)};
}
FUSED_FN void store_pairs_if(bool ok, char* at, const float4& v) {
    const unsigned long long x = bits(v.x) | static_cast<unsigned long long>(bits(v.y)) << 32;
    const unsigned long long y = bits(v.z) | static_cast<unsigned long long>(bits(v.w)) << 32;
    asm volatile("{ .reg .pred p;\n setp.ne.u32 p, %3, 0;\n @p st.relaxed.gpu.global.v2.u64 [%0], {%1, %2}; }"
                 :: "l"(at), "l"(x), "l"(y), "r"(uint32_t(ok)) : "memory");
}
// Two words that are there or not there as a whole; one
FUSED_FN void store_word_pair_if(bool ok, char* at, uint32_t x, uint32_t y) {
    asm volatile("{ .reg .pred p;\n setp.ne.u32 p, %2, 0;\n @p st.relaxed.gpu.global.u64 [%0], %1; }"
                 :: "l"(at), "l"(x | static_cast<unsigned long long>(y) << 32), "r"(uint32_t(ok)) : "memory");
}
FUSED_FN void store_word_if(bool ok, char* at, uint32_t x) {
    asm volatile("{ .reg .pred p;\n setp.ne.u32 p, %2, 0;\n @p st.relaxed.gpu.global.u32 [%0], %1; }"
                 :: "l"(at), "r"(x), "r"(uint32_t(ok)) : "memory");
}
FUSED_FN longlong2 look_at_counters(const void* at) {
    longlong2 x; asm volatile("ld.relaxed.gpu.global.v2.u64 {%0, %1}, [%2];" : "=l"(x.x), "=l"(x.y) : "l"(at) : "memory"); return x;
}
FUSED_FN void set_word(uint32_t* at, uint32_t n) {            // it orders nothing: only pump() looks at such a word
    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(at), "r"(n) : "memory");
}

// ── Copies of 16 bytes ──────────────────────────────────────────────────
// By predicate, as store_if; bytes: 16, or 0 for zeros. Past the L1 cache: what others have written since is seen.
FUSED_FN void copy16_in(uint32_t to, const void* from, uint32_t bytes = 16, bool mine = true) {
    asm volatile("{ .reg .pred p;\n setp.ne.u32 p, %3, 0;\n @p cp.async.cg.shared.global [%0], [%1], 16, %2; }"
                 :: "r"(to), "l"(from), "r"(bytes), "r"(uint32_t(mine)) : "memory");
}
// The same with the constant parts of both addresses in the instruction
template <int TO, int FROM> FUSED_FN void copy16_at(uint32_t to, const char* from) {
    asm volatile("cp.async.cg.shared.global [%0 + %2], [%1 + %3], 16;" :: "r"(to), "l"(from), "n"(TO), "n"(FROM) : "memory");
}
FUSED_FN void copies_end() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int BEHIND> FUSED_FN void copies_wait() {           // for all groups but the last BEHIND
    asm volatile("cp.async.wait_group %0;" :: "n"(BEHIND) : "memory");
}
// Into the L2 cache only: a line of 128 bytes. Nothing waits for it.
FUSED_FN void fetch_line(const char* at) { asm volatile("prefetch.global.L2 [%0];" :: "l"(at) : "memory"); }
// `lines` lines from `from` on, dealt over the threads of the launch's blocks
FUSED_FN void fetch_ahead(const char* from, uint32_t lines) {
    const uint32_t threads = gridDim.x * gridDim.y * blockDim.x;
    for (uint32_t i = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x; i < lines; i += threads)
        fetch_line(from + static_cast<uint64_t>(i) * 128);
}

// ── Weights on their way ────────────────────────────────────────────────
// Blocks with nothing else to do send for the weights, a line at a time, as fast as the memory gives them: what is asked for
// faster is not kept waiting but dropped. All weights lie in the order of their use, `lines` lines, and are used again and again.
// Lines from .. to are sent for, counted through all rounds. used: lines the products are through with; the blocks stay `window`
// lines ahead of that. period: cycles between two requests for 32 lines of a block.
FUSED_FN void pump(const char* weights, uint32_t lines, const uint32_t* used, uint32_t from, uint32_t to, uint32_t window, uint32_t first_block,
                   uint32_t period) {
    const uint32_t lane = threadIdx.x, blocks = gridDim.x - first_block; if (lane >= 32) return;
    uint32_t seen = look_at_word(used); uint64_t due = clock64() + (blockIdx.x - first_block) * period / blocks;
    for (uint32_t i = from + (blockIdx.x - first_block) * 32; i < to; i += blocks * 32) {
        while (static_cast<int32_t>(i - seen - window) > 0) seen = look_at_word(used);
        uint64_t now; do now = clock64(); while (static_cast<int64_t>(now - due) < 0);
        due = (now - due > period ? now : due) + period;
        fetch_line(weights + static_cast<uint64_t>((i + lane) % lines) * 128);
    }
}

// ── Tensor cores ────────────────────────────────────────────────────────
// Four (two) 8 x 8 matrices of 16-bit numbers, eight lanes a row of each
FUSED_FN void load_matrices(uint32_t (&r)[4], uint32_t at) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(at) : "memory");
}
FUSED_FN void load_two_matrices(uint32_t (&r)[4], uint32_t at) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "r"(at) : "memory");
}
FUSED_FN void load_matrices_transposed(uint32_t (&r)[4], uint32_t at) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(at) : "memory");
}
// 16 rows x 8 columns over 32 of K in INT8, 16 of K in BF16. A lane holds the sums of rows q, q + 8 (q: its number / 4) and
// columns 2 j, 2 j + 1 (j: its number % 4): (q, 2 j), (q, 2 j + 1), (q + 8, 2 j), (q + 8, 2 j + 1).
FUSED_FN void mma_int8(uint32_t (&sum)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], const uint32_t (&start)[4]) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
                 "{%10, %11, %12, %13};" : "=r"(sum[0]), "=r"(sum[1]), "=r"(sum[2]), "=r"(sum[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
                   "r"(start[0]), "r"(start[1]), "r"(start[2]), "r"(start[3]));
}
FUSED_FN void mma_int8(uint32_t (&sum)[4], const uint32_t (&a)[4], const uint32_t* b) {                     // sum += a . b
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
                 "{%0, %1, %2, %3};" : "+r"(sum[0]), "+r"(sum[1]), "+r"(sum[2]), "+r"(sum[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
FUSED_FN void mma_uint8_int8(uint32_t (&sum)[4], const uint32_t (&a)[4], const uint32_t* b) {               // a: unsigned
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
                 "{%0, %1, %2, %3};" : "+r"(sum[0]), "+r"(sum[1]), "+r"(sum[2]), "+r"(sum[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
FUSED_FN void mma_bf16(float (&sum)[4], const uint32_t (&a)[4], const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
                 "{%0, %1, %2, %3};" : "+f"(sum[0]), "+f"(sum[1]), "+f"(sum[2]), "+f"(sum[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// ── Norms ───────────────────────────────────────────────────────────────
// A norm is applied behind the product that reads its output:
//     W ((r - mean) / dev * w + t) + b = (W (r w)) / dev - mean / dev * (W w) + (W t + b)
// Who writes the residual r quantizes r w and adds each row's sum of r and of r^2 to two 64-bit integers (20 fraction bits;
// whole numbers, so the order of the blocks does not matter); the product reads them.
constexpr int kStatsStride = 128;
constexpr float kFixed = 1048576.f;

struct RowNorm { float mean, scale; };                        // mean / deviation, 1 / deviation
FUSED_FN longlong2 row_sums(const char* stats, uint32_t row) { return load<longlong2>(stats, row * kStatsStride); }
FUSED_FN RowNorm row_norm(const longlong2& s, int width, float eps) {
    const float unit = 1.f / (static_cast<float>(width) * kFixed);
    const float mean = static_cast<float>(s.x) * unit, squares = static_cast<float>(s.y) * unit;
    const float scale = rsqrt_approx(fmaf(-mean, mean, squares) + eps);
    return {mean * scale, scale};
}
FUSED_FN float row_rms_scale(const char* stats, uint32_t row, int width, float eps) {      // 1 / sqrt(mean of squares)
    const int64_t s = load<long long>(stats, row * kStatsStride + 8);
    return rsqrt_approx(fmaf(static_cast<float>(s), 1.f / (static_cast<float>(width) * kFixed), eps));
}
FUSED_FN void add_to_counter_if(bool ok, char* at, int64_t x) {
    asm volatile("{ .reg .pred p;\n setp.ne.u32 p, %2, 0;\n @p red.relaxed.gpu.global.add.u64 [%0], %1; }"
                 :: "l"(at), "l"(x), "r"(uint32_t(ok)) : "memory");
}
FUSED_FN void add_row_sums_if(bool ok, char* stats, uint32_t row, float sum, float squares) {
    char* at = stats + static_cast<uint64_t>(row * kStatsStride);
    add_to_counter_if(ok, at, round_to_int64(sum * kFixed));
    add_to_counter_if(ok, at + 8, round_to_int64(squares * kFixed));
}
FUSED_FN void clear_row_sums(char* stats, uint32_t row) { store<longlong2>(stats, row * kStatsStride, longlong2{0, 0}); }

// ── INT8 operands ───────────────────────────────────────────────────────
constexpr float kRound = 12582912.f;                          // 1.5 * 2^23: a sum with it ends in the bits of an integer
constexpr uint32_t kRoundBits = 0x4B400000u;

template <int N> FUSED_FN float own_largest(const float (&x)[N]) {
    float m = fabsf(x[0]); each<N - 1>([&](auto i) { m = fmaxf(m, fabsf(x[i + 1])); }); return m;
}
struct Quantizer {                                            // values up to `largest` -> -127 .. 127
    float scale, inverse;
    FUSED_FN explicit Quantizer(float largest) {
        largest = fmaxf(largest, 1e-30f);
        inverse = rcp_approx(largest) * 127.f; scale = largest * (1.f / 127.f);
    }
    FUSED_FN uint32_t code(float x) const { return bits(fmaf(x, inverse, kRound)) & 255u; }
    FUSED_FN uint32_t codes(float x, float y) const { return code(x) | code(y) << 8; }
    FUSED_FN uint32_t codes(const float4& x) const { return code(x.x) | code(x.y) << 8 | code(x.z) << 16 | code(x.w) << 24; }
};

}  // namespace sm89
}  // namespace groot_n17_fused
}  // namespace flash_rt
