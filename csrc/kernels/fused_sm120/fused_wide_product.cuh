// NVFP4 products of hundreds of rows, where the tensor cores set the pace.
//
// Units of the work: a tile is 16 rows, a group 32 columns, a stage 128 of K. A block takes TILES tiles and GROUPS groups, large
// in both directions, so that every byte it fetches serves many products (the way from the L2 cache into the multiprocessors is
// the next narrowest). K passes through a ring of stages in shared memory. The warps, up to two for each quarter of a
// multiprocessor, all multiply; each has its own tiles and groups from the first product to the last store and goes at its own
// pace: there is no barrier for the block. The warp that is the last to have read a stage sends for the one that takes its place.
//
// Two thirds of the ring are all the time there is for a stage to come in, and in front of a branch a warp waits for everything it
// has loaded. So a warp says that it has read a stage as soon as it has sent its last load for it, and asks at the same time what
// the next copies would be; and it looks at all answers (was it the last? is the next stage there?) in one branch, seldom taken,
// where it needs the loads anyway. The operands of a step are loaded while the one in front of it is multiplied.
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
    static constexpr int LOOK = 1;                            // tiles whose operands are loaded ahead of the products
    // A warp has 48 columns, half of three groups (pair 0: from the first on, 1: from the middle of the second): eight warps for
    // three groups, two for each tensor core, where six would leave two of the four cores with one
    static constexpr bool THREES = false;
    // Two warps with half of the tiles and all of their groups each share this one, half of the groups each: it is the last of either's,
    // and the second warp (its first tile is not 0) has the halves of its groups the other way round. -1: none
    static constexpr int SHARED = -1;
    // How many stages a block has been through when it lets the launch behind this one come in; 0: the kernel does so at its top.
    // (That launch brings the first 64 KB of its kernel's code along, over what this one has yet to run: a kernel is best through
    // with all of its code once before.)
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

// Where a stage's operands are, how long the input is, and which work of other blocks is in it (0: none)
struct Stage { const char *input, *weight; uint32_t input_bytes, needs; };
// The stages of a block, counted through all of its passes. Source:
//   uint32_t stages() const;                   how many there are
//   Stage stage(uint32_t at) const;            asked for a few that do not exist, too: anything
//   void wait_for(uint32_t needs) const;       until the input is written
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
            for (int i = 0; i < S::RING; ++i) {
                const Stage stage = source.stage(i);
                expect(stage, i);
                if (i < S::AHEAD) send_weight(stage, i);
            }
        }
        block_barrier();
    }
    // Behind it: the inputs, and the other weights
    FUSED_FN void start() const {
        if (threadIdx.x == 0)
#pragma unroll
            for (int i = 0; i < S::RING; ++i) {
                const Stage stage = source.stage(i);
                send_input(stage, i);
                if (i >= S::AHEAD) send_weight(stage, i);
            }
    }
    FUSED_FN void refill(const Stage& stage, uint32_t slot) const {
        expect(stage, slot);
        send_weight(stage, slot);
        send_input(stage, slot);
    }

private:
    FUSED_FN void expect(const Stage& stage, uint32_t slot) const {
        barrier_expect(full(slot), stage.input_bytes + L::WEIGHT_BYTES);
    }
    FUSED_FN void send_input(const Stage& stage, uint32_t slot) const {
        if (stage.needs != 0) source.wait_for(stage.needs);
        copy_in(stage_at(slot), stage.input, stage.input_bytes, full(slot));
    }
    FUSED_FN void send_weight(const Stage& stage, uint32_t slot) const {
        const CacheHint<Cached::kFirstToGo> hint;
        hint.copy_in(stage_at(slot) + L::INPUT_BYTES, stage.weight, L::WEIGHT_BYTES, full(slot));
    }
};

// What a finish gets (Worker::multiply_last): COUNT tiles whose sums are done, each with PAIRS x 16 columns
template <int COUNT_, int PAIRS_> struct Tiles { static constexpr int COUNT = COUNT_, PAIRS = PAIRS_; };
struct NoFinish { template <class Some> FUSED_FN void operator()(int, Some) const {} };
// Tile m's products are on their way: finish those in front of it, N at a time. LAST: pairs of the last tile
template <int N, int M, int PAIRS, int LAST, class Finish> FUSED_FN void finish_behind(int m, const Finish& finish) {
    static_assert(LAST == PAIRS || N == 1, "tiles finished together have the same columns");
    if (m % N == N - 1 && m >= 2 * N - 1) finish(m - 2 * N + 1, Tiles<N, PAIRS>());
    if (m == M - 1) {
        constexpr int DONE = M / N * N - N;                   // M >= N
        finish(DONE, Tiles<N, M % N ? PAIRS : LAST>());
        if constexpr (M % N > 0) finish(DONE + N, Tiles<M % N, LAST>());
    }
}

// One warp's way through the ring
template <class Ring>
struct Worker {
    using L = typename Ring::L; using S = typename Ring::S;
    struct Input { uint32_t x[4], scale; };                   // a tile's, 64 of K
    struct Weight { uint32_t x[4], scale[2]; };               // 16 columns', 64 of K
    template <int PAIRS> struct Held { Input a[S::LOOK]; Weight b[PAIRS]; };                // sent for ahead of their products
    const Ring& ring;
    uint32_t lane, slot, parity, at;                          // at: the stage
    uint32_t input_at, input_scale_at, weight_at, weight_scale_at;        // the lane's, in slot 0
    uint32_t second_at, second_scale_at;                      // THREES: of the second 16 columns; SHARED: of the second group
    uint32_t shared_at, shared_scale_at;
    uint32_t before, there; Stage next;                       // answers not looked at yet

    // From tile and group on; pair: which 16 of the group's columns, for a warp that has half a group
    FUSED_FN Worker(const Ring& ring_, uint32_t tile, uint32_t group, uint32_t pair = 0)
        : ring(ring_), lane(threadIdx.x & 31), slot(0), parity(0), at(0), before(0), there(0) {
        const uint32_t q = lane >> 2;
        const uint32_t a = ring.stage_at(0) + tile * kInputUnit, b = ring.stage_at(0) + L::INPUT_BYTES + group * kWeightUnit;
        input_at = computed_here(a + lane * 16);
        input_scale_at = computed_here(a + 512 + (((lane & 1) << 3) + q) * 4);
        weight_at = computed_here(b + pair * 512 + lane * 16);
        weight_scale_at = computed_here(b + 1024 + pair * 8 + q * 16);
        if (S::SHARED >= 0) {
            const uint32_t off = computed_here(tile ? kWeightUnit : 0u), back = computed_here(tile * kInputUnit);
            second_at = computed_here(weight_at - off); second_scale_at = computed_here(weight_scale_at - off);
            weight_at = computed_here(weight_at + off); weight_scale_at = computed_here(weight_scale_at + off);
            shared_at = computed_here(input_at - back); shared_scale_at = computed_here(input_scale_at - back);
        }
        if (S::THREES) {                                      // in the same group, or the first of the one behind it
            second_at = computed_here(weight_at + (pair ? kWeightUnit - 512 : 512));
            second_scale_at = computed_here(weight_scale_at + (pair ? kWeightUnit - 8 : 8));
        }
    }
    FUSED_FN void wait() const { barrier_wait(ring.full(slot), parity); }

    // sum [tile][16 columns][piece] += the products of the next `count` stages, for M tiles x 16 PAIRS columns: a group or half of one
    template <int M, int PAIRS> FUSED_FN void multiply(float (&sum)[M][PAIRS][2][4], uint32_t count) {
        Held<PAIRS> held;
        begin(held);
#pragma unroll 1
        for (uint32_t i = 0; i < count; ++i) {
            const bool more = i + 1 < count;
            half_a_stage<0>(sum, held, more);
            half_a_stage<1>(sum, held, more);
            if (!more) turn();
        }
    }

    // The same in two. All stages but the last:
    template <int M, int PAIRS>
    FUSED_FN void multiply_but_last(float (&sum)[M][PAIRS][2][4], Held<PAIRS>& held, uint32_t count) {
        begin(held);
#pragma unroll 1
        for (uint32_t i = 0; i + 1 < count; ++i) {
            half_a_stage<0>(sum, held, true);
            half_a_stage<1>(sum, held, true);
        }
    }
    // And the last one. finish(first, Tiles<N, pairs>()) takes N tiles whose sums are done, while the tensor cores go on with those
    // behind them: a product keeps its core for 16 cycles, and leaves half of them to other instructions.
    template <int N, int M, int PAIRS, class Finish>
    FUSED_FN void multiply_last(float (&sum)[M][PAIRS][2][4], Held<PAIRS>& held, const Finish& finish) {
        half_a_stage<0>(sum, held, true);
        half_a_stage<1, N>(sum, held, false, finish);
        turn();
    }

private:
    template <int PAIRS> FUSED_FN void begin(Held<PAIRS>& held) const {
        wait();
#pragma unroll
        for (int m = 0; m < S::LOOK; ++m) take(held.a[m], m, 0, slot);
#pragma unroll
        for (int p = 0; p < PAIRS; ++p) take(held.b[p], p, 0);
    }
    FUSED_FN static uint32_t behind(uint32_t slot) { return slot == S::RING - 1 ? 0 : slot + 1; }
    FUSED_FN void take(Input& a, int m, int half, uint32_t from_slot) const {
        const uint32_t from = from_slot * L::STAGE_BYTES + (m * 2 + half) * (kInputUnit / 2);
        const bool shared = m == S::SHARED;
        load_matrices(a.x, from + (shared ? shared_at : input_at));
        a.scale = load_shared_word(from + (shared ? shared_scale_at : input_scale_at));
    }
    FUSED_FN void take(Weight& b, int pair, int half) const {
        const uint32_t from = slot * L::STAGE_BYTES + (pair / 2 * 2 + half) * (kWeightUnit / 2);
        const bool second = S::THREES ? pair == 1 : S::SHARED >= 0 && pair / 2 == 1;
        const int behind = S::THREES && pair == 1 ? 0 : pair % 2;
        load_shared_words(b.x, from + (second ? second_at : weight_at) + behind * 512);
        load_shared_words(b.scale, from + (second ? second_scale_at : weight_scale_at) + behind * 8);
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
    // This warp has sent its last load for this stage. The last one to say so sends for another, whose input may be one that only a
    // warp in front of it has waited for: it has to see what that one saw.
    FUSED_FN void through() {
        const uint32_t one = computed_here(1u);
        asm volatile("{ .reg .pred p;\n setp.eq.u32 p, %2, 0;\n mov.u32 %0, 0;\n"
                     " @p atom.acq_rel.cta.shared.add.u32 %0, [%1], %3; }"
                     : "=r"(before) : "r"(ring.readers(slot)), "r"(lane), "r"(one) : "memory");
        next = ring.source.stage(at + S::RING);
    }
    // On to the next stage, if there is one in this pass
    FUSED_FN void leave_stage(bool more) {
        const uint32_t read = slot, follows = at + S::RING, left = at + 1;
        if (more) turn();
        const bool last = before % L::WARPS == L::WARPS - 1, late = more && !there;
        if (lanes_that(last || late) == 0) return;
        if (last) {
            if (S::LEAVE > 0 && left == S::LEAVE) let_successor_start();
            if (follows < ring.source.stages()) ring.refill(next, read);
        }
        if (late) wait();
    }

    // The weight stays in registers and the tiles' operands come by, sent for LOOK tiles ahead (a load may take as long as four
    // products); those of a stage's last two tiles together, so that it is read a tile earlier. more: a stage of this pass follows.
    template <int HALF, int N = 0, int M, int PAIRS, class Finish = NoFinish>
    FUSED_FN void half_a_stage(float (&sum)[M][PAIRS][2][4], Held<PAIRS>& held, bool more, const Finish& finish = Finish()) {
        static_assert(M > S::LOOK, "a step is too short to look ahead in");
        constexpr bool END = HALF == 1;
        Input (&a)[S::LOOK] = held.a;
        Weight (&b)[PAIRS] = held.b;
        // Behind the tile TURN - 1 the loads go on to the next stage
        constexpr int TURN = M - S::LOOK, EARLY = END && TURN > 1 ? 1 : 0;
        const uint32_t was = slot;
        const bool goes_on = !END || more;
        Input last;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const int next = m + S::LOOK;
            Input then;
            if (END && m == TURN - 1 - EARLY) there = next_there();
            if (END && m == TURN - EARLY) leave_stage(more);
            if (EARLY && m == TURN - 1) then = last;
            else if (next < M) take(then, next, HALF, was);
            else if (goes_on) take(then, next - M, END ? 0 : 1, slot);
            if (EARLY && m == TURN - 2) take(last, M - 1, HALF, was);
            if (END && m == TURN - 1 - EARLY) through();
#pragma unroll
            for (int p = 0; p < PAIRS; ++p) {
                if (m != S::SHARED || p < PAIRS / 2) add_product(sum[m][p], a[0], b[p]);
                if (m == M - 1 && goes_on) take(b[p], p, END ? 0 : 1);
            }
#pragma unroll
            for (int i = 0; i + 1 < S::LOOK; ++i) a[i] = a[i + 1];
            if (next < M || goes_on) a[S::LOOK - 1] = then;
            if constexpr (N > 0) finish_behind<N, M, PAIRS, S::SHARED >= 0 ? PAIRS / 2 : PAIRS>(m, finish);
        }
    }
};
template <int N, int PAIRS> FUSED_FN void clear_sums(float (&sum)[N][PAIRS][2][4]) {
#pragma unroll
    for (int i = 0; i < N * PAIRS * 8; ++i) sum[i / (PAIRS * 8)][i / 8 % PAIRS][i / 4 % 2][i % 4] = 0.f;
}
// The sums of N tiles from the given one on, the first PAIRS of their pairs
template <int N, int PAIRS, int M, int ALL>
FUSED_FN void copy_tiles(float (&to)[N][PAIRS][2][4], const float (&sum)[M][ALL][2][4], int from) {
#pragma unroll
    for (int i = 0; i < N * PAIRS * 8; ++i)
        to[i / 8 / PAIRS][i / 8 % PAIRS][i / 4 % 2][i % 4] = sum[from + i / 8 / PAIRS][i / 8 % PAIRS][i / 4 % 2][i % 4];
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
    warp_barrier();                                           // or the compiler makes the shuffles a second time, for lanes apart
    const uint32_t j = threadIdx.x & 3;
    uint32_t most[T], codes[T], scale[T];                     // most: a pair of BF16, the rows'
#pragma unroll
    for (int t = 0; t < T; ++t) {
        most[t] = to_bf16(own_largest(x[t][0]) * factor[t][0], own_largest(x[t][1]) * factor[t][1]);
        most[t] = larger_pairs(most[t], 0x3c403c40u);         // six times the smallest scale there is, 2^-9
    }
#pragma unroll
    for (int o = 1; o < 4; o *= 2)
#pragma unroll
        for (int t = 0; t < T; ++t) most[t] = larger_pairs(most[t], __shfl_xor_sync(0xffffffffu, most[t], o));
#pragma unroll
    for (int t = 0; t < T; ++t) {
        // Both rows' scales: see BlockScale
        const float2 m = from_bf16(most[t]);
        uint16_t pair; uint32_t values;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(pair) : "f"(m.y * (1.f / 6.f)), "f"(m.x * (1.f / 6.f)));
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(values) : "h"(pair));
        const float2 value = from_fp16(values);
        codes[t] = 0; scale[t] = uint32_t(pair) >> (j >> 1 << 3);                // its low byte
        FUSED_FOR_HALVES(h) {
            const float f = rcp_approx(h ? value.y : value.x) * factor[t][h];
            codes[t] |= (e2m1_pair(x[t][h][0] * f, x[t][h][1] * f) | e2m1_pair(x[t][h][2] * f, x[t][h][3] * f) << 8) << (16 * h);
        }
    }
    // The bytes of four lanes turned: lane j gets the j-th of each
    const uint32_t by_two = computed_here(j < 2 ? 0x5410 : 0x3276), by_one = computed_here(j & 1 ? 0x3715 : 0x6240);
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const uint32_t o = __shfl_xor_sync(0xffffffffu, codes[t], 2);
        codes[t] = __byte_perm(codes[t], o, by_two);
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const uint32_t o = __shfl_xor_sync(0xffffffffu, codes[t], 1);
        codes[t] = __byte_perm(codes[t], o, by_one);
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const BlockPlace p = where(t);
        store_if(real(t), p.codes + place.codes, codes[t]);
    }
#pragma unroll
    for (int t = 0; t < T; ++t) store_byte_if(real(t) && (j & 1) == 0, where(t).scales + place.scale, scale[t]);
}

// ── The rows' norms, once a block ───────────────────────────────────────────────────
// 1 / rms of every row as FP16, times kNormUnit, in EXTRA: read by a thread each while the first stage is on its way, for the ends
// of all passes. (With all warps of all blocks reading them from the L2 cache at the end of a pass that takes 4 us.) squares: the
// rows' sums of squares, 64 bits with 20 of fraction, side by side (with a cache line each the blocks' requests hold up the first
// stage by 3 us). start_with_norms() has them.
constexpr float kNormUnit = 1024.f;
template <class Ring, int ROWS = Ring::S::EXTRA / 2>
struct RowNorms {
    static constexpr int THREADS = Ring::L::THREADS, LOADS = (ROWS / 2 + THREADS - 1) / THREADS;        // of two rows each
    uint32_t s[LOADS][4];
    FUSED_FN explicit RowNorms(const char* squares) {
#pragma unroll
        for (int i = 0; i < LOADS; ++i) {
            const uint32_t pair = threadIdx.x + i * THREADS;
            load_written(s[i], squares + (pair < ROWS / 2 ? pair : 0) * 16);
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
// What comes behind the wait in a kernel with norms. The sums are asked for in front of the copies: a warp's loads queue up behind
// what it has sent for itself, and the whole block would wait for that warp.
template <class Ring, int ROWS = Ring::S::EXTRA / 2>
FUSED_FN void start_with_norms(const Ring& ring, const char* squares, int width, float eps) {
    const RowNorms<Ring, ROWS> norms(squares);
    ring.start();
    norms.keep(ring, width, eps);
}
FUSED_FN float row_norm_in(uint32_t at) {
    uint16_t x; asm volatile("ld.shared.u16 %0, [%1];" : "=h"(x) : "r"(at) : "memory"); return from_fp16(x);
}

}  // namespace fused
}  // namespace flash_rt
