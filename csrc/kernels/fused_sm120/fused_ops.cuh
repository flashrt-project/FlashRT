// The instructions the fused kernels are written with (sm_120a), one name for each that C++ has no spelling for, and the
// way launches follow each other. Units are compiled with --ftz=true --fmad=false: a fused multiply-add is where the
// source says fmaf.
#pragma once
#include <cstdint>

#include "fused_registry.h"

// A kernel, on its model's list (fused_registry.h). _ALONE: for one that never has two blocks on a processor. ptxas by itself
// holds a kernel's registers down so that several fit, and has values wait for each other, or on the stack, for that.
// (TEXT: the parameters as the source has them. An inner macro would get them with TENSOR written out.)
#define FUSED_KERNEL(NAME, THREADS, ...)                                                                             \
    FUSED_KERNEL_WITH(__launch_bounds__(THREADS), #__VA_ARGS__, NAME, THREADS, __VA_ARGS__)
#define FUSED_KERNEL_ALONE(NAME, THREADS, ...)                                                                       \
    FUSED_KERNEL_WITH(__launch_bounds__(THREADS, 1), #__VA_ARGS__, NAME, THREADS, __VA_ARGS__)
#define FUSED_KERNEL_WITH(BOUNDS, TEXT, NAME, THREADS, ...)                                                          \
    __global__ void BOUNDS NAME(__VA_ARGS__);                                                                        \
    static const KernelEntry<Model> NAME##_entry(#NAME, TEXT, THREADS, reinterpret_cast<const void*>(NAME));         \
    __global__ void BOUNDS NAME(__VA_ARGS__)
#define FUSED_FN __device__ __forceinline__
#define FUSED_FOR_HALVES(h) _Pragma("unroll") for (int h = 0; h < 2; ++h)      // the lane's two rows, eight apart

namespace flash_rt {
namespace fused {

struct alignas(64) TensorMap { char opaque[128]; };          // CUtensorMap
#define TENSOR const __grid_constant__ TensorMap

extern __shared__ __align__(1024) char stages[];              // the shared memory a launch provides

// ── Arithmetic ──────────────────────────────────────────────────────────
FUSED_FN uint32_t bits(float x) { return __float_as_uint(x); }
FUSED_FN uint64_t as_word(const void* p) { return reinterpret_cast<uint64_t>(p); }
FUSED_FN float as_float(uint32_t x) { return __uint_as_float(x); }
FUSED_FN float rcp_approx(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
FUSED_FN float rsqrt_approx(float x) { float y; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
FUSED_FN float exp2_approx(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
FUSED_FN float tanh_approx(float x) { float y; asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
FUSED_FN float lane_xor(float x, int mask) { return __shfl_xor_sync(0xffffffffu, x, mask); }
// To the nearest whole number, ties to even, for |x| < 2^62: multiples of 2^31 and what is left of them. The instruction that does
// it at once holds a quarter of the multiprocessor for 64 cycles.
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
FUSED_FN float2 from_bf16(uint32_t w) { return {as_float(w << 16), as_float(w & 0xffff0000u)}; }
FUSED_FN float from_fp16(uint16_t x) { float y; asm("cvt.f32.f16 %0, %1;" : "=f"(y) : "h"(x)); return y; }
FUSED_FN float2 from_fp16(uint32_t w) {
    return {from_fp16(static_cast<uint16_t>(w)), from_fp16(static_cast<uint16_t>(w >> 16))};
}

FUSED_FN uint32_t clock_now() { uint32_t t; asm volatile("mov.u32 %0, %%clock;" : "=r"(t) :: "memory"); return t; }
// x, computed here: without this the compiler works addresses out again in every round of a loop.
FUSED_FN uint32_t computed_here(uint32_t x) { asm volatile("" : "+r"(x)); return x; }
// A kernel's parameter, in a register from here on: ptxas otherwise reads it again where it is used, and behind the wait that is
// often a trip to the L2 cache. (No block's z has the sign bit; ptxas does not know that, so it cannot take the parameter itself.)
FUSED_FN uint32_t held(uint32_t x) {
    asm volatile("{ .reg .b32 zero; mov.u32 zero, %%ctaid.z; shr.u32 zero, zero, 31; xor.b32 %0, %0, zero; }" : "+r"(x));
    return x;
}
FUSED_FN float held(float x) { return as_float(held(bits(x))); }
template <class T> FUSED_FN T* held(T* x) {
    const uint64_t at = reinterpret_cast<uint64_t>(x);
    return reinterpret_cast<T*>(uint64_t(held(uint32_t(at >> 32))) << 32 | held(uint32_t(at)));
}

// ── Memory ──────────────────────────────────────────────────────────────
template <class T> FUSED_FN T load(const void* at, uint64_t bytes = 0) {
    return *reinterpret_cast<const T*>(static_cast<const char*>(at) + bytes);
}
template <class T> FUSED_FN void store(void* at, uint64_t bytes, T value) {
    *reinterpret_cast<T*>(static_cast<char*>(at) + bytes) = value;
}
// Constants read once: past the L1 cache
FUSED_FN uint32_t load_uncached(const void* at, int bytes) {
    uint32_t x;
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(x) : "l"(static_cast<const char*>(at) + bytes));
    return x;
}
FUSED_FN void load_uncached(uint32_t (&x)[2], const void* at, int bytes) {
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];"
                 : "=r"(x[0]), "=r"(x[1]) : "l"(static_cast<const char*>(at) + bytes));
}
FUSED_FN void load_uncached(uint32_t (&x)[4], const void* at, int bytes) {
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3]) : "l"(static_cast<const char*>(at) + bytes));
}
// What the L2 cache is told about lines read past the L1 cache: that they are read again and again and should stay, or that they
// may be the first to go, so that what is read once in bulk does not push out operands and instructions
enum class Cached { kAsUsual, kStays, kFirstToGo };
template <Cached HOW>
struct CacheHint {
    uint64_t policy;
    FUSED_FN CacheHint() {
        if constexpr (HOW == Cached::kStays) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
        if constexpr (HOW == Cached::kFirstToGo)
            asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    }
    // (copy_in of what is read this way)
    FUSED_FN void copy_in(uint32_t to, const void* from, uint32_t bytes, uint32_t barrier) const {
        static_assert(HOW != Cached::kAsUsual, "copy_in without a hint");
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                     :: "r"(to), "l"(from), "r"(bytes), "r"(barrier), "l"(policy) : "memory");
    }
    FUSED_FN void load(uint32_t (&x)[2], const void* at, int bytes) const {
        if constexpr (HOW == Cached::kAsUsual) load_uncached(x, at, bytes);
        else asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;"
                          : "=r"(x[0]), "=r"(x[1]) : "l"(static_cast<const char*>(at) + bytes), "l"(policy));
    }
    FUSED_FN void load(uint32_t (&x)[4], const void* at, int bytes) const {
        if constexpr (HOW == Cached::kAsUsual) load_uncached(x, at, bytes);
        else asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                          : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3])
                          : "l"(static_cast<const char*>(at) + bytes), "l"(policy));
    }
};
// What another launch has written a moment ago, once more past the L1 cache
FUSED_FN void load_written(uint32_t (&x)[2], const char* at) {
    asm volatile("ld.global.L1::no_allocate.v2.u32 {%0, %1}, [%2];" : "=r"(x[0]), "=r"(x[1]) : "l"(at) : "memory");
}
FUSED_FN void load_written(uint32_t (&x)[4], const char* at) {
    asm volatile("ld.global.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3]) : "l"(at) : "memory");
}
// Stores where `ok`, by predicate: a branch would hold up what the compiler has to leave behind it
FUSED_FN void store_if(bool ok, char* at, const uint2& x) {
    asm volatile("{ .reg .pred p;\n setp.ne.u32 p, %3, 0;\n @p st.global.v2.u32 [%0], {%1, %2}; }"
                 :: "l"(at), "r"(x.x), "r"(x.y), "r"(uint32_t(ok)) : "memory");
}
FUSED_FN void store_if(bool ok, char* at, uint16_t x) {
    asm volatile("{ .reg .pred p;\n setp.ne.u32 p, %2, 0;\n @p st.global.u16 [%0], %1; }"
                 :: "l"(at), "h"(x), "r"(uint32_t(ok)) : "memory");
}
FUSED_FN void store_if(bool ok, char* at, uint32_t x) {
    asm volatile("{ .reg .pred p;\n setp.ne.u32 p, %2, 0;\n @p st.global.u32 [%0], %1; }"
                 :: "l"(at), "r"(x), "r"(uint32_t(ok)) : "memory");
}
FUSED_FN void store_if(bool ok, char* at, const uint32_t (&x)[4]) {
    asm volatile("{ .reg .pred p;\n setp.ne.u32 p, %5, 0;\n @p st.global.v4.u32 [%0], {%1, %2, %3, %4}; }"
                 :: "l"(at), "r"(x[0]), "r"(x[1]), "r"(x[2]), "r"(x[3]), "r"(uint32_t(ok)) : "memory");
}
FUSED_FN void store_if(bool ok, char* at, const float4& x) {
    asm volatile("{ .reg .pred p;\n setp.ne.u32 p, %5, 0;\n @p st.global.v4.f32 [%0], {%1, %2, %3, %4}; }"
                 :: "l"(at), "f"(x.x), "f"(x.y), "f"(x.z), "f"(x.w), "r"(uint32_t(ok)) : "memory");
}
FUSED_FN void store_byte_if(bool ok, char* at, uint32_t x) {
    asm volatile("{ .reg .pred p;\n setp.ne.u32 p, %2, 0;\n @p st.global.u8 [%0], %1; }"
                 :: "l"(at), "r"(x), "r"(uint32_t(ok)) : "memory");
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
FUSED_FN uint32_t load_shared_word(uint32_t at) {
    uint32_t x; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(x) : "r"(at) : "memory"); return x;
}
FUSED_FN void load_shared_words(uint32_t (&x)[2], uint32_t at) {
    asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(x[0]), "=r"(x[1]) : "r"(at) : "memory");
}
FUSED_FN void load_shared_words(uint32_t (&x)[4], uint32_t at) {
    asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3]) : "r"(at) : "memory");
}
FUSED_FN void store_shared(uint32_t at, float x) { asm volatile("st.shared.f32 [%0], %1;" :: "r"(at), "f"(x) : "memory"); }
FUSED_FN void store_shared2(uint32_t at, float2 x) {
    asm volatile("st.shared.v2.f32 [%0], {%1, %2};" :: "r"(at), "f"(x.x), "f"(x.y) : "memory");
}
FUSED_FN void store_shared4(uint32_t at, const float (&x)[4]) {
    asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "r"(at), "f"(x[0]), "f"(x[1]), "f"(x[2]), "f"(x[3]) : "memory");
}
FUSED_FN void store_shared4(uint32_t at, const uint32_t (&x)[4]) {
    asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" :: "r"(at), "r"(x[0]), "r"(x[1]), "r"(x[2]), "r"(x[3]) : "memory");
}
FUSED_FN void store_shared(uint32_t at, uint32_t x) { asm volatile("st.shared.u32 [%0], %1;" :: "r"(at), "r"(x) : "memory"); }
FUSED_FN void store_shared(uint32_t at, uint16_t x) { asm volatile("st.shared.u16 [%0], %1;" :: "r"(at), "h"(x) : "memory"); }
// Only the lanes with ok store, without a branch for each store.
#define FUSED_STORE_SHARED_IF(TYPE, PTX, LETTER)                                                   \
    FUSED_FN void store_shared_if(bool ok, uint32_t at, TYPE x) {                                  \
        asm volatile("{ .reg .pred p;\n setp.ne.u32 p, %2, 0;\n @p st.shared." PTX " [%0], %1; }"  \
                     :: "r"(at), LETTER(x), "r"(uint32_t(ok)) : "memory");                         \
    }
FUSED_STORE_SHARED_IF(float, "f32", "f")
FUSED_STORE_SHARED_IF(uint32_t, "u32", "r")
FUSED_STORE_SHARED_IF(uint16_t, "u16", "h")
#undef FUSED_STORE_SHARED_IF

// How a block's box of an output lies in shared memory. A warp's lanes store to eight rows at once. Rows of 64 or 128 bytes have
// their 16-byte pieces exchanged by the row's number, which puts the eight into different banks: the store takes one cycle, not
// eight. The copies out undo it. Wider rows lie as such columns of 128 bytes, one behind the other.
FUSED_FN constexpr bool exchanged(int row_bytes) { return row_bytes == 64 || row_bytes % 128 == 0; }
// The place of a row's 16-byte piece in a box of ROWS rows; row8: the row's number modulo 8
template <int ROW_BYTES, int ROWS> FUSED_FN uint32_t in_box(uint32_t row, uint32_t row8, uint32_t piece) {
    if constexpr (!exchanged(ROW_BYTES)) return row * ROW_BYTES + (piece << 4);
    else if constexpr (ROW_BYTES == 64) return row * 64 + ((piece ^ (row8 >> 1)) << 4);
    else return (piece >> 3) * (ROWS * 128) + row * 128 + (((piece & 7) ^ row8) << 4);
}

// ── Order ───────────────────────────────────────────────────────────────
FUSED_FN void block_barrier() { asm volatile("bar.sync 0;" ::: "memory"); }
FUSED_FN void warp_barrier() { asm volatile("bar.warp.sync 0xffffffff;" ::: "memory"); }
// Launches overlap: the next one's blocks come onto the device once every block of this one is there, and wait themselves
// before they read what this one writes.
FUSED_FN void let_successor_start() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
FUSED_FN void wait_for_predecessor() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
// When a kernel does the former: at its top; behind the wait; or in front of it, when the loads of its weights are on their way.
// Blocks that come early take room, and memory traffic from those that work; and one that waits for room lets nobody else in,
// also none of a chain beside its own.
enum class Successor { kFromTheTop, kBehindTheWait, kBehindTheLoads };
// A branch no thread takes. The assembler moves loads and address arithmetic down to their first use, but not past the end of
// a basic block, nor away from a path that uses them: what has been prepared so far stays in front of the wait behind this,
// and what is due behind the wait starts at once. SEEN: a word made of all that stays in registers. It is worked out on that
// path only; on the main one it would wait for every load.
#define FUSED_KEEP_ABOVE(SEEN)                                \
    do {                                                      \
        uint32_t tid_;                                        \
        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid_));    \
        if (tid_ == 0x7fffffffu) { const uint64_t x_ = (SEEN); store_shared(0u, uint32_t(x_ ^ x_ >> 32)); return; } \
    } while (0)
#define FUSED_KEEP_LOADS_ABOVE() FUSED_KEEP_ABOVE(0)

// Launches of the vision tower do not wait for the whole launch in front: every tile of an output has a word in device memory,
// which the block that has written the tile sets, and a block waits for the words of the tiles it reads.
FUSED_FN uint32_t tile_word(const char* words, uint32_t which) {
    uint32_t n;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(n) : "l"(words + static_cast<uint64_t>(which * 4)) : "memory");
    return n;
}
// The word of a tile, by its first row and its place among the tiles beside it: 64 rows have a cache line of their own.
FUSED_FN uint32_t tile_at(uint32_t row, uint32_t beside) { return row / 2 + beside; }
FUSED_FN void tile_done(char* words, uint32_t which) {        // behind stores_seen()
    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(words + static_cast<uint64_t>(which * 4)), "r"(1u) : "memory");
}
// What this block has written, copies included, is there for whoever sees a word it sets from here on.
FUSED_FN void stores_seen() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }
// Copies sent for from here on read what the words seen so far stand for.
FUSED_FN void copies_see_loads() { asm volatile("fence.proxy.async.global;" ::: "memory"); }
// Between two looks at words that are not there yet: a thread that sleeps leaves the others' cycles and the power alone.
FUSED_FN void look_again_later() { asm volatile("nanosleep.u32 50;" ::: "memory"); }
FUSED_FN uint32_t lanes_that(bool x) { return __ballot_sync(0xffffffffu, x); }

// ── Bulk copies ─────────────────────────────────────────────────────────
// A copy barrier: 8 bytes of shared memory that turn over when what they expect has arrived.
FUSED_FN void barrier_init(uint32_t at, uint32_t arrivals) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(at), "r"(arrivals) : "memory");
}
FUSED_FN void barrier_init_fence() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
FUSED_FN void barrier_expect(uint32_t at, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;" :: "r"(at), "r"(bytes) : "memory");
}
FUSED_FN void barrier_arrive(uint32_t at) {
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(at) : "memory");
}
FUSED_FN void barrier_wait(uint32_t at, uint32_t parity) {
    uint32_t done;
    do {
        asm volatile("{ .reg .pred p;\n mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%1], %2, %3;\n"
                     " selp.u32 %0, 1, 0, p; }" : "=r"(done) : "r"(at), "r"(parity), "r"(1000000u) : "memory");
    } while (!done);
}
// (Into the block's own memory, ::cta: with ::cluster every copy first asks for the block's number in its cluster.)
FUSED_FN void copy_in(uint32_t to, const void* from, uint32_t bytes, uint32_t barrier) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(to), "l"(from), "r"(bytes), "r"(barrier) : "memory");
}
// Into the L2 cache only. A block does not end before what it has asked for is there.
FUSED_FN void fetch_into_cache(const char* from, uint32_t bytes) {
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(from), "r"(bytes) : "memory");
}
// The tensor's box whose first element is (x, y), to and from shared memory
FUSED_FN void copy_box_in(uint32_t to, const TensorMap& tensor, uint32_t x, uint32_t y, uint32_t barrier) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(to), "l"(&tensor), "r"(x), "r"(y), "r"(barrier) : "memory");
}
FUSED_FN void copy_box_out(const TensorMap& tensor, uint32_t x, uint32_t y, uint32_t from) {
    asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                 :: "l"(&tensor), "r"(x), "r"(y), "r"(from) : "memory");
}
FUSED_FN void copies_out_wait() {
    asm volatile("cp.async.bulk.commit_group;\n cp.async.bulk.wait_group 0;" ::: "memory");
}
FUSED_FN void shared_to_copy_fence() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }

// 16 bytes, by every thread that wants some
FUSED_FN void copy16_in(uint32_t to, const void* from) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(to), "l"(from) : "memory");
}
struct Copy16 {                                               // one prepared in front of the wait
    uint32_t to; const char* from; uint32_t bytes, mine;      // bytes: 16, or 0 for zeros; mine: whether this thread makes it
    FUSED_FN void prepare(uint32_t to_, const char* from_, bool real, bool mine_) {
        to = to_; from = from_; bytes = real ? 16 : 0; mine = mine_;
    }
    FUSED_FN uint64_t seen() const { return as_word(from) ^ to ^ bytes ^ mine; }
    FUSED_FN void start(int further = 0, bool now = true) const { start(further, further, now); }
    FUSED_FN void start(int further, int from_further, bool now) const {          // by predicate, as store_if
        asm volatile("{ .reg .pred p;\n setp.ne.u32 p, %3, 0;\n @p cp.async.ca.shared.global [%0], [%1], 16, %2; }"
                     :: "r"(to + further), "l"(from + from_further), "r"(bytes), "r"(now ? mine : 0u) : "memory");
    }
};
FUSED_FN void copies16_in_end() { asm volatile("cp.async.commit_group;" ::: "memory"); }
FUSED_FN void copies16_in_wait(int behind) {                  // for all groups but the last `behind` (a constant)
    switch (behind) {
        case 0: asm volatile("cp.async.wait_group 0;" ::: "memory"); break;
        case 1: asm volatile("cp.async.wait_group 1;" ::: "memory"); break;
        case 2: asm volatile("cp.async.wait_group 2;" ::: "memory"); break;
        case 3: asm volatile("cp.async.wait_group 3;" ::: "memory"); break;
    }
}

// ROWS rows of ACROSS x 16 bytes, from row `first` of a matrix with `pitch` bytes a row on, to shared memory, `spacing` bytes
// apart; rows at or past `limit` become zeros. The copies are dealt over the THREADS of a block.
template <int THREADS, int ROWS, int ACROSS>
struct RowsIn {
    static constexpr int COPIES = (ROWS * ACROSS + THREADS - 1) / THREADS;
    Copy16 copy[COPIES];
    FUSED_FN void prepare(uint32_t to, int spacing, const char* from, uint64_t pitch, uint32_t first, uint32_t limit) {
#pragma unroll
        for (int n = 0; n < COPIES; ++n) {
            const uint32_t i = threadIdx.x + n * THREADS, row = i / ACROSS, at = i % ACROSS * 16;
            const bool inside = first + row < limit;
            copy[n].prepare(to + row * spacing + at, from + (inside ? first + row : 0) * pitch + at, inside,
                            (n + 1) * THREADS <= ROWS * ACROSS || static_cast<int>(i) < ROWS * ACROSS);
        }
    }
    FUSED_FN uint64_t seen() const {
        uint64_t x = 0;
#pragma unroll
        for (int n = 0; n < COPIES; ++n) x ^= copy[n].seen();
        return x;
    }
    FUSED_FN void start() const {
#pragma unroll
        for (int n = 0; n < COPIES; ++n) copy[n].start();
    }
};
// Four consecutive columns of a row: what a thread works on behind a product
struct Quad { uint32_t row, col; bool ok; };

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
FUSED_FN void load_two_matrices_transposed(uint32_t (&r)[2], uint32_t at) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "r"(at) : "memory");
}
// sum (16 rows x 8 columns) += a . b over 32 of K in INT8, 16 of K in BF16. A lane holds the sums of rows q, q + 8 (q: its
// number / 4) and columns 2 j, 2 j + 1 (j: its number % 4): (q, 2 j), (q, 2 j + 1), (q + 8, 2 j), (q + 8, 2 j + 1).
FUSED_FN void mma_int8(uint32_t (&sum)[4], const uint32_t (&a)[4], const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
                 "{%0, %1, %2, %3};" : "+r"(sum[0]), "+r"(sum[1]), "+r"(sum[2]), "+r"(sum[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
FUSED_FN void mma_uint8_int8(uint32_t (&sum)[4], const uint32_t (&a)[4], const uint32_t* b) {               // a: unsigned
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
                 "{%0, %1, %2, %3};" : "+r"(sum[0]), "+r"(sum[1]), "+r"(sum[2]), "+r"(sum[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// The first of a sum: every number starts from the same word
FUSED_FN void mma_int8_from(uint32_t start, uint32_t (&sum)[4], const uint32_t (&a)[4], const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
                 "{%10, %10, %10, %10};" : "=r"(sum[0]), "=r"(sum[1]), "=r"(sum[2]), "=r"(sum[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(start));
}
FUSED_FN void mma_uint8_int8_from(uint32_t start, uint32_t (&sum)[4], const uint32_t (&a)[4], const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
                 "{%10, %10, %10, %10};" : "=r"(sum[0]), "=r"(sum[1]), "=r"(sum[2]), "=r"(sum[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(start));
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
FUSED_FN float2 row_moments(const longlong2& s, int width) {
    const float unit = 1.f / (static_cast<float>(width) * kFixed);
    return {static_cast<float>(s.x) * unit, static_cast<float>(s.y) * unit};
}
FUSED_FN float2 row_moments(const char* stats, uint32_t row, int width) {
    return row_moments(load<longlong2>(stats, row * kStatsStride), width);
}
FUSED_FN RowNorm row_norm(float2 moments, float eps) {
    const float scale = rsqrt_approx(fmaf(-moments.x, moments.x, moments.y) + eps);
    return {moments.x * scale, scale};
}
FUSED_FN float row_rms_scale(const char* stats, uint32_t row, int width, float eps) {      // 1 / sqrt(mean of squares)
    const int64_t s = load<long long>(stats, row * kStatsStride + 8);
    return rsqrt_approx(fmaf(static_cast<float>(s), 1.f / (static_cast<float>(width) * kFixed), eps));
}
FUSED_FN void add_to_counter(char* at, int64_t x) {
    asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"(at), "l"(x) : "memory");
}
FUSED_FN void add_to_counter_if(bool ok, char* at, int64_t x) {
    asm volatile("{ .reg .pred p;\n setp.ne.u32 p, %2, 0;\n @p red.relaxed.gpu.global.add.u64 [%0], %1; }"
                 :: "l"(at), "l"(x), "r"(uint32_t(ok)) : "memory");
}
FUSED_FN void add_row_sums(char* stats, uint32_t row, float sum, float squares) {
    char* at = stats + static_cast<uint64_t>(row * kStatsStride);
    add_to_counter(at, round_to_int64(sum * kFixed));
    add_to_counter(at + 8, round_to_int64(squares * kFixed));
}
// Norms take turns with a few slots of statistics; the slot after the next one is cleared for its writer.
FUSED_FN void clear_row_sums(char* stats, uint32_t row) {
    store<longlong2>(stats, row * kStatsStride, longlong2{0, 0});
}

// ── INT8 operands ───────────────────────────────────────────────────────
constexpr float kRound = 12582912.f;                          // 1.5 * 2^23: a sum with it ends in the bits of an integer
constexpr uint32_t kRoundBits = 0x4B400000u;

// The largest magnitude of a lane's numbers, and their sum and that of their squares: its own, and over its group of four lanes
template <int N> FUSED_FN float own_largest(const float (&x)[N]) {
    float m = fabsf(x[0]);
#pragma unroll
    for (int i = 1; i < N; ++i) m = fmaxf(m, fabsf(x[i]));
    return m;
}
template <int N> FUSED_FN float2 own_sums(const float (&x)[N]) {
    float s = x[0], q = x[0] * x[0];
#pragma unroll
    for (int i = 1; i < N; ++i) { s = s + x[i]; q = fmaf(x[i], x[i], q); }
    return {s, q};
}
template <int N> FUSED_FN float largest_magnitude(const float (&x)[N]) {
    float m = own_largest(x);
    m = fmaxf(m, lane_xor(m, 1));
    return fmaxf(m, lane_xor(m, 2));
}
template <int N> FUSED_FN float2 sum_and_squares(const float (&x)[N]) {
    float2 s = own_sums(x);
#pragma unroll
    for (int o = 1; o < 4; o *= 2) s = {s.x + lane_xor(s.x, o), s.y + lane_xor(s.y, o)};
    return s;
}
struct Quantizer {                                            // values up to `largest` -> -127 .. 127
    float scale, inverse;
    FUSED_FN explicit Quantizer(float largest) {
        largest = fmaxf(largest, 1e-30f);
        inverse = rcp_approx(largest) * 127.f; scale = largest * (1.f / 127.f);
    }
    FUSED_FN uint32_t code(float x) const { return bits(fmaf(x, inverse, kRound)) & 255u; }
    FUSED_FN uint32_t codes(float x, float y) const { return code(x) | code(y) << 8; }
};

}  // namespace fused
}  // namespace flash_rt
