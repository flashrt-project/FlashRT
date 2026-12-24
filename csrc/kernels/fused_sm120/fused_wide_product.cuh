// NVFP4 products of hundreds of rows, where the tensor cores set the pace.
//
// Units of the work: a tile is 16 rows, a group 32 columns, a stage 128 of K. A block takes TILES tiles and GROUPS groups, large
// in both directions, so that every byte it fetches serves many products (the way from the L2 cache into the multiprocessors is
// the next narrowest). K passes through a ring of stages in shared memory. The warps, up to two for each quarter of a
// multiprocessor, all multiply; each has its own tiles and groups from the first product to the last store and goes at its own
// pace: there is no barrier for the block. The warp that is the last to be through with a stage sends for the one that takes its
// place.
//
// Nothing in the loop waits for an answer. Whether the next stage is there and how many warps were through with the last one is
// asked a few products before it matters, and the operands of a step are loaded while the one in front of it is multiplied.
//
// Operands, each in two halves of 64 of K:
//   input  [stage][tile]   2 x (2 x [16 rows][16 B] of E2M1 codes, [16 rows][4 B] of UE4M3 scales)               1152 B
//   weight [stage][group]  2 x ([2 x 16 columns][lane][16 B] of codes, [8 columns][4 x 8 columns][4 B] of scales)  2304 B
#pragma once
#include "fused_nvfp4.cuh"

namespace flash_rt {
namespace fused {

constexpr int kStageK = 128, kInputUnit = 1152, kWeightUnit = 2304;

// What a product's shape says besides TILES, GROUPS, K, STAGES
struct WideDefaults {
    static constexpr int WARPS = 8;
    static constexpr int RING = 3;                            // stages in shared memory
    static constexpr int EXTRA = 0;                           // bytes behind them
    static constexpr int AHEAD = 1;                           // stages whose weights are sent for in front of the wait
    static constexpr int LOOK = 1;                    // tiles whose operands are loaded ahead of the products (Worker::tall)
    // How many stages a block has been through when it lets the launch behind this one come in; 0: the kernel does so at its top
    static constexpr uint32_t LEAVE = 0;
};

template <class Shape>
struct WideLayout {
    using S = Shape;
    static constexpr int WARPS = S::WARPS, THREADS = WARPS * 32;
    static constexpr int INPUT_BYTES = S::TILES * kInputUnit, WEIGHT_BYTES = S::GROUPS * kWeightUnit;
    static constexpr int STAGE_BYTES = INPUT_BYTES + WEIGHT_BYTES;
    // In front of the stages: a copy barrier for each, one for EXTRA, and a count for each
    static constexpr int STAGES_AT = (12 * S::RING + 8 + 63) / 64 * 64;
    static constexpr int EXTRA_AT = STAGES_AT + S::RING * STAGE_BYTES, SHARED_BYTES = EXTRA_AT + S::EXTRA;
    static_assert(SHARED_BYTES <= 101376, "more than a block may have");
};

// The stages of a block, counted through all of its passes. Source says what stage `at` is made of:
//   uint32_t stages() const, tiles(at) const;   const char *input(at) const, *weight(at) const;
//   void behind_the_last(n, to, barrier) const: what to do with the n-th slot that no stage needs any more
template <class Shape, class Source>
struct Ring : WideLayout<Shape> {
    using L = WideLayout<Shape>; using S = Shape;
    uint32_t shared; Source source;
    FUSED_FN explicit Ring(const Source& source_) : shared(computed_here(shared_address(stages))), source(source_) {}

    FUSED_FN uint32_t full(uint32_t slot) const { return shared + 8 * slot; }
    FUSED_FN uint32_t readers(uint32_t slot) const { return shared + 8 * S::RING + 8 + 4 * slot; }
    FUSED_FN uint32_t stage_at(uint32_t slot) const { return shared + L::STAGES_AT + slot * L::STAGE_BYTES; }
    FUSED_FN uint32_t extra_there() const { return shared + 8 * S::RING; }        // a barrier at which every thread arrives once
    FUSED_FN uint32_t extra() const { return shared + L::EXTRA_AT; }

    // In front of the wait: the weights of the first stages. (Those of all stages and blocks are 17 MB, three microseconds of what
    // the L2 cache can deliver.) A barrier for the block.
    FUSED_FN void prepare() const {
        if (threadIdx.x == 0) {
#pragma unroll
            for (int i = 0; i < S::RING; ++i) { barrier_init(full(i), 1); store_shared(readers(i), 0u); }
            barrier_init(extra_there(), L::THREADS);
            barrier_init_fence();
#pragma unroll
            for (int i = 0; i < S::RING; ++i) { expect(i, i); if (i < S::AHEAD) send_weight(i, i); }
        }
        block_barrier();
    }
    // Behind it: the inputs, and the other weights
    FUSED_FN void start() const {
        if (threadIdx.x == 0)
#pragma unroll
            for (int i = 0; i < S::RING; ++i) { send_input(i, i); if (i >= S::AHEAD) send_weight(i, i); }
    }
    FUSED_FN void refill(uint32_t at, uint32_t slot) const {
        if (at < source.stages()) {
            expect(at, slot); send_input(at, slot); send_weight(at, slot);
        } else {
            source.behind_the_last(at - source.stages(), stage_at(slot), full(slot));
        }
    }

private:
    FUSED_FN void expect(uint32_t at, uint32_t slot) const {
        barrier_expect(full(slot), source.tiles(at) * kInputUnit + L::WEIGHT_BYTES);
    }
    FUSED_FN void send_input(uint32_t at, uint32_t slot) const {
        copy_in(stage_at(slot), source.input(at), source.tiles(at) * kInputUnit, full(slot));
    }
    FUSED_FN void send_weight(uint32_t at, uint32_t slot) const {
        const CacheHint<Cached::kFirstToGo> hint;
        hint.copy_in(stage_at(slot) + L::INPUT_BYTES, source.weight(at), L::WEIGHT_BYTES, full(slot));
    }
};

// One warp's way through the ring
template <class Ring>
struct Worker {
    using L = typename Ring::L; using S = typename Ring::S;
    struct Input { uint32_t x[4], scale; };                   // a tile's, 64 of K
    struct Weight { uint32_t x[4], scale[2]; };               // 16 columns', 64 of K
    const Ring& ring;
    uint32_t lane, slot, parity, at;                          // at: the stage
    uint32_t input_at, input_scale_at, weight_at, weight_scale_at;        // the lane's, in slot 0
    uint32_t before, emptied, there;                          // answers not looked at yet

    // From tile and group on; pair: which 16 of the group's columns, for multiply_half
    FUSED_FN Worker(const Ring& ring_, uint32_t tile, uint32_t group, uint32_t pair = 0)
        : ring(ring_), lane(threadIdx.x & 31), slot(0), parity(0), at(0), before(0), emptied(0), there(0) {
        const uint32_t q = lane >> 2;
        const uint32_t a = ring.stage_at(0) + tile * kInputUnit, b = ring.stage_at(0) + L::INPUT_BYTES + group * kWeightUnit;
        input_at = computed_here(a + lane * 16);
        input_scale_at = computed_here(a + 512 + (((lane & 1) << 3) + q) * 4);
        weight_at = computed_here(b + pair * 512 + lane * 16);
        weight_scale_at = computed_here(b + 1024 + pair * 8 + q * 16);
    }
    FUSED_FN void wait() const { barrier_wait(ring.full(slot), parity); }
    // Behind the last product of a pass: the stage it has emptied. (The others', a few products into the next one.)
    FUSED_FN void look() const {
        if (before % L::WARPS != L::WARPS - 1) return;
        if (S::LEAVE > 0 && at == S::LEAVE) let_successor_start();
        ring.refill(at - 1 + S::RING, emptied);
    }

    // sum [unit][pair of pieces][piece] += the products of the next `count` stages, for M tiles x N groups, tiles first
    template <int M, int N, int UNITS> FUSED_FN void multiply(float (&sum)[UNITS][2][2][4], uint32_t count) {
        static_assert(UNITS >= M * N, "a warp's units");
        if constexpr (N == 1) {
            narrow<M>(sum, count);
        } else {
            Input a[M]; Weight b;
            wait();
            take(b, 0, 0);
#pragma unroll
            for (int m = 0; m < M; ++m) take(a[m], m, 0, slot);
#pragma unroll 1
            for (uint32_t i = 0; i < count; ++i) {
                const bool more = i + 1 < count;
                broad<M, N, 0>(sum, a, b, more, i > 0);
                broad<M, N, 1>(sum, a, b, more, false);
                if (!more) turn();
            }
        }
    }
    // The same for M tiles x 16 columns
    template <int M> FUSED_FN void multiply_half(float (&sum)[M][1][2][4], uint32_t count) { narrow<M>(sum, count); }

private:
    FUSED_FN static uint32_t behind(uint32_t slot) { return slot == S::RING - 1 ? 0 : slot + 1; }
    FUSED_FN void take(Input& a, int m, int half, uint32_t from_slot) const {
        const uint32_t from = from_slot * L::STAGE_BYTES + (m * 2 + half) * (kInputUnit / 2);
        load_matrices(a.x, from + input_at);
        a.scale = load_shared_word(from + input_scale_at);
    }
    FUSED_FN void take(Weight& b, int pair, int half) const {
        const uint32_t from = slot * L::STAGE_BYTES + (pair / 2 * 2 + half) * (kWeightUnit / 2);
        load_shared_words(b.x, from + weight_at + pair % 2 * 512);
        load_shared_words(b.scale, from + weight_scale_at + pair % 2 * 8);
    }
    FUSED_FN static void add_product(float (&sum)[2][4], const Input& a, const Weight& b) {
        mma_nvfp4(sum[0], a.x, b.x, a.scale, b.scale[0], uint16_t(0));
        mma_nvfp4(sum[1], a.x, b.x + 2, a.scale, b.scale[1], uint16_t(0));
    }
    // Good only for a warp that has waited for every stage: two turns of the ring look the same
    FUSED_FN uint32_t next_there() const {
        const uint32_t next = behind(slot);
        uint32_t yes;
        asm volatile("{ .reg .pred p;\n mbarrier.test_wait.parity.acquire.cta.shared::cta.b64 p, [%1], %2;\n"
                     " selp.u32 %0, 1, 0, p; }" : "=r"(yes) : "r"(ring.full(next)), "r"(parity ^ (next == 0)) : "memory");
        return yes;
    }
    FUSED_FN void turn() { slot = behind(slot); parity ^= slot == 0; ++at; }
    // This warp has read all of the stage in `of`
    FUSED_FN void through(uint32_t of) {
        const uint32_t one = computed_here(1u);
        asm volatile("{ .reg .pred p;\n setp.eq.u32 p, %2, 0;\n mov.u32 %0, 0;\n"
                     " @p atom.relaxed.cta.shared.add.u32 %0, [%1], %3; }"
                     : "=r"(before) : "r"(ring.readers(of)), "r"(lane), "r"(one) : "memory");
        emptied = of;
    }

    template <int M, int UNITS, int PAIRS> FUSED_FN void narrow(float (&sum)[UNITS][PAIRS][2][4], uint32_t count) {
        static_assert(M > S::LOOK, "a step is too short to look ahead in");
        Input a[S::LOOK]; Weight b[PAIRS];
        wait();
#pragma unroll
        for (int m = 0; m < S::LOOK; ++m) take(a[m], m, 0, slot);
#pragma unroll
        for (int p = 0; p < PAIRS; ++p) take(b[p], p, 0);
#pragma unroll 1
        for (uint32_t i = 0; i < count; ++i) {
            const bool more = i + 1 < count;
            tall<M, 0>(sum, a, b, more, i > 0);
            tall<M, 1>(sum, a, b, more, false);
            if (!more) turn();
        }
    }
    // Half a stage of one group of columns, or of half a group: its weight stays in registers and the tiles' operands come by, sent
    // for LOOK tiles ahead (a load may take as long as four products). more: a stage of this pass follows; looks: whether to
    // look().
    template <int M, int HALF, int UNITS, int PAIRS>
    FUSED_FN void tall(float (&sum)[UNITS][PAIRS][2][4], Input (&a)[S::LOOK], Weight (&b)[PAIRS], bool more, bool looks) {
        constexpr bool END = HALF == 1;
        constexpr int TURN = M - S::LOOK;                     // the tile at which the loads go on to the next stage
        const uint32_t was = slot;
        const bool goes_on = !END || more;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const int next = m + S::LOOK;
            Input then;
            if (END && m == (TURN > 3 ? TURN - 3 : 0)) there = next_there();
            if (END && m == TURN && goes_on) { turn(); if (!there) wait(); }
            if (next < M) take(then, next, HALF, was);
            else if (goes_on) take(then, next - M, END ? 0 : 1, slot);
#pragma unroll
            for (int p = 0; p < PAIRS; ++p) {
                add_product(sum[m][p], a[0], b[p]);
                if (m == M - 1 && goes_on) take(b[p], p, END ? 0 : 1);
            }
            if (HALF == 0 && m == (M > 3 ? 3 : M - 1) && looks) look();
#pragma unroll
            for (int i = 0; i + 1 < S::LOOK; ++i) a[i] = a[i + 1];
            if (next < M || goes_on) a[S::LOOK - 1] = then;
        }
        if (END) through(was);
    }
    // Few tiles and N groups: the other way round
    template <int M, int N, int HALF, int UNITS>
    FUSED_FN void broad(float (&sum)[UNITS][2][2][4], Input (&a)[M], Weight& b, bool more, bool looks) {
        constexpr bool END = HALF == 1;
        const uint32_t was = slot;
        const bool goes_on = !END || more;
#pragma unroll
        for (int p = 0; p < 2 * N; ++p) {
            const bool last = p == 2 * N - 1;
            Weight then;
            if (END && p == 2 * N - 2) there = next_there();
            if (!last) {
                take(then, p + 1, HALF);
            } else if (goes_on) {
                if (END) { turn(); if (!there) wait(); }
                take(then, 0, END ? 0 : 1);
            }
#pragma unroll
            for (int m = 0; m < M; ++m) {
                add_product(sum[p / 2 * M + m][p % 2], a[m], b);
                if (last && goes_on) take(a[m], m, END ? 0 : 1, slot);
            }
            if (HALF == 0 && p == 1 && looks) look();
            if (!last || goes_on) b = then;
        }
        if (END) through(was);
    }
};
template <int N, int PAIRS> FUSED_FN void clear_sums(float (&sum)[N][PAIRS][2][4]) {
#pragma unroll
    for (int i = 0; i < N * PAIRS * 8; ++i) sum[i / (PAIRS * 8)][i / 8 % PAIRS][i / 4 % 2][i % 4] = 0.f;
}

// ── An operand of the next product, written by the warp that has made it ────────────
// A block of numbers: 16 rows x 16 columns. A lane has rows q, q + 8 (h: 0, 1) and columns 2 j, 2 j + 1, 2 j + 8, 2 j + 9 of it.
// Where the codes and scales of one begin:
struct BlockPlace {
    char *codes, *scales;
    FUSED_FN BlockPlace() {}
    FUSED_FN BlockPlace(char* codes_, char* scales_) : codes(codes_), scales(scales_) {}
    FUSED_FN BlockPlace operator+(uint32_t bytes) const { return {codes + bytes, scales + bytes}; }
};
FUSED_FN char* input_unit(char* operand, uint32_t all_tiles, uint32_t stage, uint32_t tile) {
    return operand + static_cast<uint64_t>(stage * all_tiles + tile) * kInputUnit;
}
FUSED_FN BlockPlace place_in_input(char* unit, uint32_t block) {                 // block: which 16 of the unit's 128 columns
    char* half = unit + (block >> 2) * (kInputUnit / 2);
    return {half + ((block >> 1) & 1) * 256 + (block & 1) * 8, half + 512 + (block & 3)};
}
// Transposed: rows as the columns of a weight. pair: which 16 of its 32 columns; block: which 16 of its 128 of K
FUSED_FN BlockPlace place_in_weight(char* unit, uint32_t pair, uint32_t block) {
    char* half = unit + (block >> 2) * (kWeightUnit / 2);
    return {half + pair * 512 + (block & 1) * 32 + ((block >> 1) & 1) * 4, half + 1024 + pair * 8 + (block & 3)};
}
// Where a lane's word of codes and its scale go from there
struct LanePlace {
    uint32_t codes, scale;
    FUSED_FN static LanePlace input() {
        const uint32_t q = (threadIdx.x & 31) >> 2, j = threadIdx.x & 3;
        return {q * 16 + (j >> 1) * 128 + (j & 1) * 4, q * 4 + (j >> 1) * 32};
    }
    FUSED_FN static LanePlace weight() {
        const uint32_t q = (threadIdx.x & 31) >> 2, j = threadIdx.x & 3;
        return {q * 64 + (j >> 1) * 8 + (j & 1) * 16, q * 16 + (j >> 1) * 4};
    }
};
FUSED_FN uint32_t larger_pairs(uint32_t a, uint32_t b) {
    uint32_t y; asm("max.bf16x2 %0, %1, %2;" : "=r"(y) : "r"(a), "r"(b)); return y;
}
// T blocks, x[t][h][..] times factor[t][h]; those that are real(t) to where(t). All of them step by step together: a tensor
// core's, a shuffle's and a conversion's results take ten times as long as the next one can be sent for. (Cycles for which a warp's
// instruction holds its unit: tanh, 1 / x, shuffles 8; to E2M1, E4M3 4; 16-bit and integers 2; FP32 1.)
template <int T, class Where, class Real>
FUSED_FN void store_blocks(const float (&x)[T][2][4], const float (&factor)[T][2], const Where& where, const Real& real,
                           const LanePlace place = LanePlace::input()) {
    const uint32_t j = threadIdx.x & 3;
    uint32_t most[T], codes[T], scale[T];                     // most: a pair of BF16, the rows'
#pragma unroll
    for (int t = 0; t < T; ++t) most[t] = to_bf16(own_largest(x[t][0]) * factor[t][0], own_largest(x[t][1]) * factor[t][1]);
#pragma unroll
    for (int o = 1; o < 4; o *= 2)
#pragma unroll
        for (int t = 0; t < T; ++t) most[t] = larger_pairs(most[t], __shfl_xor_sync(0xffffffffu, most[t], o));
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float2 m = from_bf16(most[t]);
        codes[t] = 0; scale[t] = 0;
        FUSED_FOR_HALVES(h) {
            const BlockScale s(h ? m.y : m.x);
            const float f = s.inverse * factor[t][h];
            scale[t] = h == int(j >> 1) ? s.code : scale[t];  // (not by an index only the lane knows: that goes through memory)
            codes[t] |= (e2m1_pair(x[t][h][0] * f, x[t][h][1] * f) | e2m1_pair(x[t][h][2] * f, x[t][h][3] * f) << 8) << (16 * h);
        }
    }
    // The bytes of four lanes turned: lane j gets the j-th of each
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const uint32_t o = __shfl_xor_sync(0xffffffffu, codes[t], 2);
        codes[t] = j < 2 ? __byte_perm(codes[t], o, 0x5410) : __byte_perm(o, codes[t], 0x7632);
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const uint32_t o = __shfl_xor_sync(0xffffffffu, codes[t], 1);
        codes[t] = j & 1 ? __byte_perm(o, codes[t], 0x7351) : __byte_perm(codes[t], o, 0x6240);
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const BlockPlace p = where(t);
        store_if(real(t), p.codes + place.codes, codes[t]);
        store_byte_if(real(t) && (j & 1) == 0, p.scales + place.scale, scale[t]);
    }
}

// ── The rows' norms, once a block ───────────────────────────────────────────────────
// 1 / rms of every row as FP16, times kNormUnit, in EXTRA: read by a thread each while the first stage is on its way, for the ends
// of all passes. (With all warps of all blocks reading them from the L2 cache at the end of a pass that takes 4 us.) squares: the
// rows' sums of squares, 64 bits with 20 of fraction, side by side (with a cache line each the blocks' requests hold up the first
// stage by 3 us). Made first and kept later, so that all loads are on their way before anybody waits for one.
constexpr float kNormUnit = 1024.f;
template <class Ring, int ROWS = Ring::S::EXTRA / 2>
struct RowNorms {
    static constexpr int THREADS = Ring::L::THREADS, LOADS = (ROWS / 2 + THREADS - 1) / THREADS;        // of two rows each
    uint32_t s[LOADS][4];
    FUSED_FN explicit RowNorms(const char* squares) {
#pragma unroll
        for (int i = 0; i < LOADS; ++i) {
            const uint32_t pair = threadIdx.x + i * THREADS;
            load_uncached(s[i], squares, (pair < ROWS / 2 ? pair : 0) * 16);
        }
    }
    // (By halves of 32 bits: a conversion of 64 bits at once holds a quarter of the multiprocessor for 64 cycles.)
    FUSED_FN static float norm(uint32_t low, uint32_t high, int width, float eps) {
        const float unit = 1.f / (static_cast<float>(width) * kFixed);
        const float mean = fmaf(static_cast<float>(high), 4294967296.f * unit, fmaf(static_cast<float>(low), unit, eps));
        return rsqrt_approx(mean) * kNormUnit;
    }
    FUSED_FN void keep(const Ring& ring, int width, float eps) const {
#pragma unroll
        for (int i = 0; i < LOADS; ++i) {
            const uint32_t pair = threadIdx.x + i * THREADS;
            const uint32_t two = to_fp16(norm(s[i][0], s[i][1], width, eps), norm(s[i][2], s[i][3], width, eps));
            store_shared_if(pair < uint32_t(ROWS / 2), ring.extra() + pair * 4, two);
        }
        barrier_arrive(ring.extra_there());
    }
};
FUSED_FN float row_norm_in(uint32_t at) {
    uint16_t x; asm volatile("ld.shared.u16 %0, [%1];" : "=h"(x) : "r"(at) : "memory"); return from_fp16(x);
}

}  // namespace fused
}  // namespace flash_rt
