// The language model of pi0.5 (Gemma, 2048 wide, 8 query heads of 256, one key / value head, gated FFN of 16384) on NVFP4 products
// (../../fused_sm120/fused_wide_product.cuh), for prompts of 33 to 45 tiles of 16 rows or 17 to 29 tiles with Plan A. A product takes the norm in front of it and
// what follows it along.
//
// The first denoising step of the action expert runs beside this. A launch that waits for room lets no other one in, so the kernels
// around the attention let their successor come only when they are nearly through (LEAVE).
#include "../../fused_sm120/fused_wide_layers.cuh"

namespace flash_rt {
namespace fused {
namespace pi05 {
namespace language {

constexpr int WIDTH = 2048, FFN = 16384, HEAD = 256, HEADS = 8;

// ── FFN, up: gate and up side by side, eight columns of each in turn ────────────────
// A block takes strips of six groups, in as many passes over the rows as it takes for all of them. The caller plans which: plan
// [block][pass]: strip | first tile << 12 | tiles << 20, and behind the passes a unit (tile | group << 12, or -1) of the columns
// the strips leave over. MOST: tiles there may be. Six warps have a group and all but the last REST tiles; two have those and
// three groups.
template <int TILES_, int REST_, int MOST>
struct GateUp : WideDefaults {
    static constexpr int TILES = TILES_, GROUPS = 6, K = WIDTH, STAGES = K / kStageK, ALL_GROUPS = 2 * FFN / 32;
    static constexpr int REST = REST_, UNITS = TILES - REST, EXTRA = MOST * 32;
    static constexpr bool LONE = true;                        // whether a block may have a unit of the columns left over
};

// A unit by itself: its stages, each the unit's input and weight, lie one behind the other. A warp takes two of the 16; the first
// warp adds up.
constexpr int kLoneStage = kInputUnit + kWeightUnit, kLoneSums = 8 * 32 * 64;
FUSED_FN void send_unit(uint32_t to, const char* input, const char* weight, uint32_t all_tiles, uint32_t all_groups, uint32_t tile,
                        uint32_t group, uint32_t first, int count, uint32_t barrier) {
    barrier_expect(barrier, count * kLoneStage);
#pragma unroll 1
    for (int i = 0; i < count; ++i) {
        const uint64_t stage = first + i;
        copy_in(to + i * kLoneStage, input + (stage * all_tiles + tile) * kInputUnit, kInputUnit, barrier);
        copy_in(to + i * kLoneStage + kInputUnit, weight + (stage * all_groups + group) * kWeightUnit, kWeightUnit, barrier);
    }
}
FUSED_FN void multiply_unit(float (&sum)[1][2][2][4], uint32_t at) {              // at: this warp's two stages
    const uint32_t lane = threadIdx.x & 31, q = lane >> 2;
    clear_sums(sum);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t from = at + i / 2 * kLoneStage, a_at = from + i % 2 * (kInputUnit / 2);
        const uint32_t b_at = from + kInputUnit + i % 2 * (kWeightUnit / 2);
        uint32_t a[4];
        load_matrices(a, a_at + lane * 16);
        const uint32_t a_scale = load_shared_word(a_at + 512 + (((lane & 1) << 3) + q) * 4);
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            uint32_t b[4], b_scale[2];
            load_shared_words(b, b_at + p * 512 + lane * 16);
            load_shared_words(b_scale, b_at + 1024 + q * 16 + p * 8);
            mma_nvfp4(sum[0][p][0], a, b, a_scale, b_scale[0], uint16_t(0));
            mma_nvfp4(sum[0][p][1], a, b + 2, a_scale, b_scale[1], uint16_t(0));
        }
    }
}
FUSED_FN bool add_up_unit(float (&sum)[1][2][2][4], uint32_t sums) {              // whether this warp has the sum
    const uint32_t warp = threadIdx.x >> 5, mine = sums + (threadIdx.x & 31) * 64;
#pragma unroll
    for (int i = 0; i < 4; ++i) store_shared4(mine + warp * 2048 + i * 16, sum[0][i / 2][i % 2]);
    block_barrier();
    if (warp) return false;
#pragma unroll
    for (int w = 1; w < 8; ++w)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 x = load_shared4(mine + w * 2048 + i * 16);
            float (&s)[4] = sum[0][i / 2][i % 2];
            s[0] += x.x; s[1] += x.y; s[2] += x.z; s[3] += x.w;
        }
    return true;
}

template <class S>
struct GateUpSource {
    const char *input_, *weight_; uint32_t all_tiles, passes, pass[4], unit, all_groups;
    FUSED_FN GateUpSource(const char* input__, const char* weight__, uint32_t all_tiles_, uint32_t passes_, const uint32_t* plan,
                          uint32_t all_groups_ = S::ALL_GROUPS)
        : input_(input__), weight_(weight__), all_tiles(all_tiles_), passes(passes_), all_groups(all_groups_) {
        const uint32_t* mine = plan + blockIdx.x * 5;
#pragma unroll
        for (int p = 0; p < 4; ++p) pass[p] = mine[p];
        unit = S::LONE ? mine[4] : 0xffffffffu;
    }
    FUSED_FN uint32_t strip(uint32_t p) const { return pass[p] & 4095; }
    FUSED_FN uint32_t first_tile(uint32_t p) const { return (pass[p] >> 12) & 255; }
    FUSED_FN uint32_t tiles_of(uint32_t p) const { return pass[p] >> 20; }
    FUSED_FN uint32_t word_of(uint32_t at) const {            // the pass of stage `at` (not by index: that goes through memory)
        const uint32_t p = at / S::STAGES;
        uint32_t w = pass[0];
        w = p == 1 ? pass[1] : w; w = p == 2 ? pass[2] : w;
        return p == 3 ? pass[3] : w;
    }
    FUSED_FN uint32_t stages() const { return passes * S::STAGES; }
    FUSED_FN uint32_t tiles(uint32_t at) const { return word_of(at) >> 20; }
    FUSED_FN const char* input(uint32_t at) const {
        return input_ + static_cast<uint64_t>(at % S::STAGES * all_tiles + ((word_of(at) >> 12) & 255)) * kInputUnit;
    }
    FUSED_FN const char* weight(uint32_t at) const {
        return weight_ + static_cast<uint64_t>(at % S::STAGES * all_groups + (word_of(at) & 4095) * S::GROUPS) * kWeightUnit;
    }
    // The unit goes where the last stages were: half of its stages in each of the first two slots to be free, its sums in the third
    FUSED_FN void behind_the_last(uint32_t n, uint32_t to, uint32_t barrier) const {
        if (!S::LONE || unit == 0xffffffffu || n > 2) return;
        if (n == 2) barrier_arrive(barrier);
        else send_unit(to, input_, weight_, all_tiles, S::ALL_GROUPS, unit & 4095, unit >> 12, n * 8, 8, barrier);
    }
};

// GELU(gate) x up of units, each eight columns of the gate, the eight of the other factor, and both once more
struct GateTimesUp {
    float alpha, alpha_up; uint32_t norms; char* output; uint32_t all_tiles;     // norms: of tile 0's rows on, in shared memory
    FUSED_FN GateTimesUp(float alpha_, float alpha_up_, uint32_t norms_, char* output_, uint32_t all_tiles_)
        : alpha(alpha_ * 0.5f / kNormUnit), alpha_up(alpha_up_ / kNormUnit), norms(norms_), output(output_),
          all_tiles(all_tiles_) {}
    FUSED_FN BlockPlace place(uint32_t tile, uint32_t group) const {
        return place_in_input(input_unit(output, all_tiles, group >> 3, tile), group & 7);
    }
    // tile(t): the t-th unit's; the other factor's scale is left to the quantization.
    template <int T, class Tile, class Where, class Real>
    FUSED_FN void operator()(const float (&sum)[T][2][2][4], const Tile& tile, const Where& where, const Real& real) const {
        const uint32_t at = norms + ((threadIdx.x & 31) >> 2) * 2;
        float x[T][2][4], factor[T][2];
#pragma unroll
        for (int t = 0; t < T; ++t)
            FUSED_FOR_HALVES(h) {
                const float norm = row_norm_in(at + 32 * tile(t) + 16 * h), gain = norm * alpha;
                factor[t][h] = norm * alpha_up;
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    x[t][h][i] = gelu_of_twice(sum[t][i / 2][0][2 * h + i % 2] * gain) * sum[t][i / 2][1][2 * h + i % 2];
            }
        store_blocks(x, factor, where, real);
    }
};

// next_weight: of the next layer's product, or nullptr. clear_counts: those of the product behind this one. all_groups: of columns, of
// a weight that has not all of the FFN's.
template <class S>
FUSED_FN void ffn_up(const char* input, const char* weight, float alpha, float alpha_up, const char* input_squares, float eps,
                     char* output, const uint32_t* plan, uint32_t all_tiles, uint32_t passes, const char* next_weight,
                     char* clear_counts, uint32_t all_groups = S::ALL_GROUPS) {
    using R = Ring<S, GateUpSource<S>>;
    let_successor_start();
    const R ring(GateUpSource<S>(input, weight, all_tiles, passes, plan, all_groups));
    const GateUpSource<S>& source = ring.source;
    const uint32_t warp = threadIdx.x >> 5;
    const GateTimesUp finish(alpha, alpha_up, computed_here(ring.extra()), output, all_tiles);
    ring.prepare();
    FUSED_KEEP_LOADS_ABOVE();
    wait_for_predecessor();
    ring.start();
    { const RowNorms<R> norms(input_squares); norms.keep(ring, WIDTH, eps); }
    if (blockIdx.x == 0) store<uint32_t>(clear_counts, threadIdx.x * 4, 0u);
    // Behind the product all warps do the same: one piece of code for both kinds
    constexpr int U = S::UNITS, REST = S::REST, ACROSS = S::GROUPS / 2;
    const bool tall = warp < S::GROUPS;
    const uint32_t first_tile = tall ? 0 : U, first_group = tall ? warp : (warp - S::GROUPS) * ACROSS;
    Worker<R> w(ring, first_tile, first_group);
    const uint32_t n = computed_here(passes);
#pragma unroll 1
    for (uint32_t p = 0; p < n; ++p) {
        // The first stages of the next layer's weights, into the L2 cache: all blocks will want them at once
        if (p == 1 && threadIdx.x == 0 && next_weight && (blockIdx.x & 1) == 0)
#pragma unroll 1
            for (int i = 0; i < S::RING; ++i)
                fetch_into_cache(next_weight + static_cast<uint64_t>(i * S::ALL_GROUPS + source.strip(0) * S::GROUPS) * kWeightUnit,
                                 R::L::WEIGHT_BYTES);
        float sum[U][2][2][4];
        clear_sums(sum);
        if (tall) w.template multiply<U, 1>(sum, S::STAGES); else w.template multiply<REST, ACROSS>(sum, S::STAGES);
        w.look();
        barrier_wait(ring.extra_there(), 0);
        const uint32_t tile = source.first_tile(p) + first_tile, group = source.strip(p) * S::GROUPS + first_group;
        const int tiles = static_cast<int>(source.tiles_of(p) - first_tile);       // of the pass, from this warp's first on
        BlockPlace at[ACROSS];
#pragma unroll
        for (int g = 0; g < ACROSS; ++g) at[g] = finish.place(tile, group + (tall ? 0 : g));
        const auto down = [&](int t) { return uint32_t(tall ? t : t % REST); };    // the t-th unit's tile, from the first on
        finish(sum, [&](int t) { return tile + down(t); },
               [&](int t) { const BlockPlace a = at[t / REST < ACROSS ? t / REST : 0]; return a + down(t) * kInputUnit; },
               [&](int t) { return int(down(t)) < tiles && (tall || t < REST * ACROSS); });
    }
    if (source.unit == 0xffffffffu) return;
    // The unit behind the passes: in the slots that came free, in turn
    const uint32_t slot = w.slot, next = slot == S::RING - 1 ? 0 : slot + 1, last = next == S::RING - 1 ? 0 : next + 1;
    const uint32_t mine = warp < 4 ? slot : next;
    static_assert(!S::LONE || (R::L::STAGE_BYTES >= 8 * kLoneStage && R::L::STAGE_BYTES >= kLoneSums), "room for a unit");
    float sum[1][2][2][4];
    barrier_wait(ring.full(mine), w.parity ^ (warp >= 4 && next == 0));
    multiply_unit(sum, ring.stage_at(mine) + warp % 4 * 2 * kLoneStage);
    barrier_wait(ring.full(last), w.parity ^ (last < slot));
    if (!add_up_unit(sum, ring.stage_at(last))) return;
    const uint32_t tile = source.unit & 4095, group = source.unit >> 12;
    finish(sum, [&](int) { return tile; }, [&](int) { return finish.place(tile, group); }, [&](int) { return true; });
}
#define PREFIX_FFN_UP(TILES, REST, MOST)                                                                                      \
    FUSED_KERNEL(prefix_ffn_up_##TILES, 256,                                                                                  \
                 const char* input, const char* weight, float alpha, float alpha_up, const char* input_squares, float eps,    \
                 char* output, const uint32_t* plan, uint32_t all_tiles, uint32_t passes, const char* next_weight,            \
                 char* clear_counts) {                                                                                        \
        ffn_up<GateUp<TILES, REST, MOST>>(input, weight, alpha, alpha_up, input_squares, eps, output, plan, all_tiles, passes, \
                                          next_weight, clear_counts);                                                         \
    }
PREFIX_FFN_UP(17, 4, 34)
PREFIX_FFN_UP(14, 3, 42)
PREFIX_FFN_UP(16, 4, 48)

// The units there is no block left for (with more than 42 tiles), beside the kernel above: from the first_unit-th on
FUSED_KERNEL(prefix_ffn_up_units, 256,
             const char* input, const char* weight, float alpha, float alpha_up, const char* input_squares, float eps,
             char* output, uint32_t all_tiles, uint32_t first_unit) {
    constexpr int STAGES = WIDTH / kStageK, ALL_GROUPS = 2 * FFN / 32, STRIPS = ALL_GROUPS / 6 * 6;
    constexpr int NORMS_AT = 64, STAGES_AT = 128, SUMS_AT = STAGES_AT + STAGES * kLoneStage;
    let_successor_start();
    const uint32_t shared = shared_address(stages), tid = threadIdx.x, unit = first_unit + blockIdx.x;
    const uint32_t tile = unit % all_tiles, group = STRIPS + unit / all_tiles;
    if (tid == 0) { barrier_init(shared, 1); barrier_init_fence(); }
    block_barrier();
    wait_for_predecessor();
    if (tid == 0) send_unit(shared + STAGES_AT, input, weight, all_tiles, ALL_GROUPS, tile, group, 0, STAGES, shared);
    if (tid < 8) {
        using Norms = RowNorms<Ring<GateUp<17, 4, 34>, StripSource<1>>>;
        uint32_t s[4];
        load_uncached(s, input_squares + tile * 128, tid * 16);
        store_shared(shared + NORMS_AT + tid * 4,
                     to_fp16(Norms::norm(s[0], s[1], WIDTH, eps), Norms::norm(s[2], s[3], WIDTH, eps)));
    }
    float sum[1][2][2][4];
    barrier_wait(shared, 0);
    multiply_unit(sum, shared + STAGES_AT + (tid >> 5) * 2 * kLoneStage);
    if (!add_up_unit(sum, shared + SUMS_AT)) return;
    const GateTimesUp finish(alpha, alpha_up, shared + NORMS_AT, output, all_tiles);
    finish(sum, [&](int) { return 0; }, [&](int) { return finish.place(tile, group); }, [&](int) { return true; });
}

// ── FFN, down ───────────────────────────────────────────────────────────────────────
// Rows in BANDS of TILES tiles, K in PARTS, columns in strips of eight groups: BANDS x PARTS x 8 blocks. A warp has a group. It
// writes its part of the sums but for the units dealt to its part, which it finishes itself when the others have written theirs:
// its own sums, which never leave it, then those of the parts behind it in turn, so that the bits are the same every time.
template <int TILES_, int BANDS_, int PARTS_>
struct Down : WideDefaults {
    static constexpr int TILES = TILES_, GROUPS = 8, K = FFN, STAGES = K / kStageK, ALL_GROUPS = WIDTH / 32;
    static constexpr int BANDS = BANDS_, PARTS = PARTS_, MINE = (TILES + PARTS - 1) / PARTS, EXTRA = RowSquares<16 * MINE>::BYTES;
};
// parts [part][group][tile][512 B]; counts [band][group]. stages: of K, where it is not all of the FFN; first_tile: of the rows
template <class S>
FUSED_FN void ffn_down(const char* input, const char* weight, float gain, char* parts, char* counts, char* residual,
                       const char* scale, char* output, char* squares, uint32_t all_tiles, uint32_t stages = S::STAGES,
                       uint32_t first_tile = 0) {
    constexpr int M = S::TILES, P = S::PARTS, MINE = S::MINE, UNIT = 512;
    using Source = StripSource<S::ALL_GROUPS>; using R = Ring<S, Source>;
    let_successor_start();
    const uint32_t part = blockIdx.x % P, cell = blockIdx.x / P, band = cell % S::BANDS, tile0 = first_tile + band * M;
    const uint32_t first = part * stages / P, tiles = tile0 < all_tiles ? min(uint32_t(M), all_tiles - tile0) : 0u;
    const R ring(Source{input, weight, all_tiles, tile0, tiles, cell / S::BANDS * S::GROUPS, first,
                        (part + 1) * stages / P - first});
    const uint32_t warp = threadIdx.x >> 5, group = ring.source.group0 + warp;
    const RowSquares<16 * MINE> rows{computed_here(ring.extra())};
    rows.prepare();
    ring.prepare();
    FUSED_KEEP_LOADS_ABOVE();
    Worker<R> w(ring, 0, warp);
    float sum[M][2][2][4];
    clear_sums(sum);
    wait_for_predecessor();
    ring.start();
    w.template multiply<M, 1>(sum, ring.source.count);
    w.look();
    // In a unit's 512 bytes a lane has 16: both rows, the columns of the one pair of panels behind those of the other
    const uint64_t a_part = static_cast<uint64_t>(all_tiles * S::ALL_GROUPS) * UNIT;
    char* const mine = parts + static_cast<uint64_t>(group * all_tiles + tile0) * UNIT + (threadIdx.x & 31) * 16;
#pragma unroll
    for (int m = 0; m < M; ++m) {
        uint32_t v[4];
        FUSED_FOR_HALVES(h) {
            float x[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) x[i] = sum[m][i / 4][i % 4 / 2][h * 2 + i % 2];
            pack_sevens(v + 2 * h, x);
        }
        store_if(uint32_t(m) < tiles && uint32_t(m % P) != part, mine + part * a_part + m * UNIT, v);
    }
    float y[MINE][2][8];                                      // what this part finishes: its tiles, P apart
#pragma unroll
    for (int u = 0; u < MINE; ++u)
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            float v = sum[u * P][i % 8 / 4][i % 4 / 2][i / 8 * 2 + i % 2];
#pragma unroll
            for (int k = 1; k < P; ++k)
                if (u * P + k < M) v = part == uint32_t(k) ? sum[u * P + k][i % 8 / 4][i % 4 / 2][i / 8 * 2 + i % 2] : v;
            y[u][i / 8][i % 8] = v;
        }
    bool has[MINE], real[2 * MINE];
    uint32_t tile[MINE], finished = 0;
#pragma unroll
    for (int u = 0; u < MINE; ++u) {
        has[u] = real[2 * u] = real[2 * u + 1] = part + u * P < tiles;
        tile[u] = has[u] ? part + u * P : 0;
        finished += has[u];
    }
    const ResidualPanels<2 * MINE, 2> panels([&](int t) { return uint2{group * 2 + t % 2, tile0 + tile[t / 2]}; }, real, residual,
                                             scale, all_tiles);
    meet_the_others(counts + (band * S::ALL_GROUPS + group) * 4, P);
    uint32_t v[MINE][P - 1][4];
#pragma unroll
    for (int p = 0; p < P - 1; ++p) {
        const char* from = mine + (part + 1 + p) % P * a_part;
#pragma unroll
        for (int u = 0; u < MINE; ++u) load_written_if(has[u], v[u][p], from + tile[u] * UNIT);
    }
#pragma unroll
    for (int p = 0; p < P - 1; ++p)
#pragma unroll
        for (int u = 0; u < MINE; ++u) FUSED_FOR_HALVES(h) add_sevens(y[u][h], v[u][p] + 2 * h);
    float z[2 * MINE][2][4];
#pragma unroll
    for (int i = 0; i < 16 * MINE; ++i) z[i / 16 * 2 + i % 8 / 4][i / 8 % 2][i % 4] = y[i / 16][i / 8 % 2][i % 8];
    panels.add(z, gain, output, all_tiles, [&](int t, uint32_t row, float s) { rows.add(t / 2 * 16 + row, s); });
    if (finished) rows.through(squares, [&](uint32_t r) { return (tile0 + part + r / 16 * P) * 16 + r % 16; }, 16 * finished);
}
#define PREFIX_FFN_DOWN(TILES, BANDS, PARTS)                                                                                  \
    FUSED_KERNEL(prefix_ffn_down_##TILES##x##BANDS, 256,                                                                      \
                 const char* input, const char* weight, float gain, char* parts, char* counts, char* residual,                \
                 const char* scale, char* output, char* squares, uint32_t all_tiles) {                                        \
        ffn_down<Down<TILES, BANDS, PARTS>>(input, weight, gain, parts, counts, residual, scale, output, squares, all_tiles); \
    }
PREFIX_FFN_DOWN(11, 3, 7)
PREFIX_FFN_DOWN(12, 3, 7)
PREFIX_FFN_DOWN(11, 4, 5)
PREFIX_FFN_DOWN(12, 4, 5)

// ── The products around the attention ───────────────────────────────────────────────
// Small blocks: what they write at the end leaves a multiprocessor at 9 bytes a cycle, so many of them should. A warp has a group
// for half of the tiles, or half of a group for all.
template <int TILES_, int GROUPS_>
struct Strip : WideDefaults {
    static constexpr int TILES = TILES_, GROUPS = GROUPS_, WARPS = 2 * GROUPS, RING = 5, K = WIDTH, STAGES = K / kStageK;
};
template <int TILES, int GROUPS>
struct Output : Strip<TILES, GROUPS> {
    static constexpr int EXTRA = RowSquares<TILES * 16>::BYTES;
    static constexpr uint32_t LEAVE = 15;
};
// first_tile, behind: tiles in front of those it takes, and after them
template <class S>
FUSED_FN void attention_output(const char* input, const char* weight, float gain, char* residual, const char* scale, char* output,
                               char* squares, uint32_t all_tiles, uint32_t first_tile = 0, uint32_t behind = 0) {
    constexpr bool WHOLE = S::TILES % 2 == 0;                 // a warp has whole groups
    constexpr int ACROSS = WHOLE ? 2 : 1, M = S::TILES / ACROSS, T = M * ACROSS;          // panels
    using R = Ring<S, StripSource<WIDTH / 32>>;
    const R ring(strip_of<S, WIDTH / 32>(input, weight, all_tiles, 0, first_tile, all_tiles - first_tile - behind));
    const uint32_t warp = threadIdx.x >> 5, group = warp >> 1, side = warp & 1;
    const uint32_t tile0 = ring.source.tile0, tiles = ring.source.tiles_;
    const uint32_t first = WHOLE ? side * M : 0, panel = (ring.source.group0 + group) * 2 + (WHOLE ? 0 : side);
    const RowSquares<S::TILES * 16> rows{computed_here(ring.extra())};
    rows.prepare();
    ring.prepare();
    FUSED_KEEP_LOADS_ABOVE();
    wait_for_predecessor();
    ring.start();
    bool real[T];
#pragma unroll
    for (int t = 0; t < T; ++t) real[t] = first + t / ACROSS < tiles;
    const ResidualPanels<T, ACROSS> panels(
        [&](int t) { return uint2{panel + t % ACROSS, tile0 + (real[t] ? first + t / ACROSS : 0)}; }, real, residual, scale,
        all_tiles);
    float sum[M][ACROSS][2][4], y[T][2][4];
    clear_sums(sum);
    Worker<R> w(ring, first, group, WHOLE ? 0 : side);
    if constexpr (WHOLE) w.template multiply<M, 1>(sum, S::STAGES); else w.multiply_half(sum, S::STAGES);
    w.look();
    in_panels(y, sum);
    panels.add(y, gain, output, all_tiles, [&](int t, uint32_t row, float s) { rows.add((first + t / ACROSS) * 16 + row, s); });
    rows.through(squares, [&](uint32_t r) { return tile0 * 16 + r; }, tiles * 16);
}
#define PREFIX_ATTENTION_OUTPUT(TILES, GROUPS)                                                                                \
    FUSED_KERNEL(prefix_attention_output_##TILES##x##GROUPS, 64 * GROUPS,                                                     \
                 const char* input, const char* weight, float gain, char* residual, const char* scale, char* output,          \
                 char* squares, uint32_t all_tiles) {                                                                         \
        attention_output<Output<TILES, GROUPS>>(input, weight, gain, residual, scale, output, squares, all_tiles);            \
    }
PREFIX_ATTENTION_OUTPUT(4, 4)
PREFIX_ATTENTION_OUTPUT(5, 4)

// Queries, keys and values: one product of 2048 + 256 + 256 columns. Queries (NVFP4, [stage][tile] of an input, a head's 256
// columns behind the other's) and keys (NVFP4, the columns of a weight) come out turned by their position. 32 keys, and their
// values in INT8 with a scale for each 16 columns (store_values), lie together: a record.
constexpr int kRecordValues = 2 * kWeightUnit, kRecordScales = kRecordValues + 32 * HEAD, kKeyRecord = kRecordScales + 64;
template <int TILES, int GROUPS>
struct Heads : Strip<TILES, GROUPS> {
    static constexpr int EXTRA = TILES * 32;
    static constexpr uint32_t LEAVE = 13;
};
// turns: cosine and sine (FP16) of every row and pair of columns, as a panel lies. first_strip: skips the queries.
template <class S, bool ZERO_PAD = false>
FUSED_FN void queries_keys_values(const char* input, const char* weight, float alpha, const char* input_squares, float eps,
                                  const char* turns, float query_gain, float key_gain, char* queries, char* records,
                                  char* clear_sums_of, uint32_t first_strip, uint32_t all_tiles, uint32_t first_tile = 0) {
    constexpr int ALL_GROUPS = (HEADS + 2) * HEAD / 32, M = S::TILES;
    constexpr int KEYS = HEADS * HEAD / 16, VALUES = KEYS + HEAD / 16;       // the first panels of either
    using R = Ring<S, StripSource<ALL_GROUPS>>;
    const R ring(strip_of<S, ALL_GROUPS>(input, weight, all_tiles, first_strip, first_tile, all_tiles - first_tile));
    const uint32_t warp = threadIdx.x >> 5, q = (threadIdx.x & 31) >> 2, panel = ring.source.group0 * 2 + warp;
    const uint32_t tile0 = ring.source.tile0, tiles = ring.source.tiles_;
    const bool is_value = panel >= VALUES, is_key = panel >= KEYS;
    ring.prepare();
    uint32_t turn[M][4];
#pragma unroll
    for (int m = 0; m < M; ++m)
        load_written(turn[m], panel_at(turns, all_tiles, panel & 15, tile0 + min(uint32_t(m), tiles - 1)));
    FUSED_KEEP_LOADS_ABOVE();
    wait_for_predecessor();
    ring.start();
    clear_squares(clear_sums_of, 0, all_tiles);
    { const RowNorms<R> norms(input_squares + tile0 * 128); norms.keep(ring, WIDTH, eps); }
    float sum[M][1][2][4], y[M][2][4], gain[M][2];
    clear_sums(sum);
    Worker<R> w(ring, 0, warp >> 1, warp & 1);
    w.multiply_half(sum, S::STAGES);
    w.look();
    barrier_wait(ring.extra_there(), 0);
    const float by = alpha * (1.f / kNormUnit) * (is_value ? 1.f : is_key ? key_gain : query_gain);
#pragma unroll
    for (int m = 0; m < M; ++m)
        FUSED_FOR_HALVES(h) {                                 // zeros for a tile that is not there
            gain[m][h] = m < tiles ? row_norm_in(ring.extra() + (m * 16 + q + 8 * h) * 2) * by : 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) y[m][h][i] = sum[m][0][i / 2][2 * h + i % 2];
        }
    if (is_value) {
#pragma unroll
        for (int p = 0; p < M / 2; ++p) {
            float v[2][2][4];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                // With an odd number of tiles, no operand arrives for the second tile of the last V record.
                // A stale NaN times a zero gain is still NaN. Zero it before the shared 32-row scale is computed.
                const int m = 2 * p + i / 8;
                v[i / 8][i / 4 % 2][i % 4] = ZERO_PAD && uint32_t(m) >= tiles
                    ? 0.f : y[m][i / 4 % 2][i % 4] * gain[m][i / 4 % 2];
            }
            if (2 * p >= tiles) return;
            store_values(v, records + (tile0 / 2 + p) * kKeyRecord + kRecordValues, kRecordScales - kRecordValues, panel - VALUES);
        }
        return;
    }
    float x[M][2][4];
#pragma unroll
    for (int m = 0; m < M; ++m)
        FUSED_FOR_HALVES(h)
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const float2 t = from_fp16(turn[m][2 * h + c]);
                const float a = y[m][h][2 * c], b = y[m][h][2 * c + 1];
                x[m][h][2 * c] = fmaf(a, t.x, -(b * t.y)); x[m][h][2 * c + 1] = fmaf(a, t.y, b * t.x);
            }
    const LanePlace a_row = LanePlace::input(), a_column = LanePlace::weight();
    store_blocks(x, gain, [&](int m) {
        const uint32_t tile = tile0 + m, stage = panel >> 3;
        const BlockPlace a = place_in_input(input_unit(queries, all_tiles, stage, tile), panel & 7);
        const BlockPlace b = place_in_weight(records + (tile >> 1) * kKeyRecord + (stage & 1) * kWeightUnit, tile & 1, panel & 7);
        return BlockPlace(is_key ? b.codes : a.codes, is_key ? b.scales : a.scales);
    }, [&](int m) { return m < tiles; },
       LanePlace{is_key ? a_column.codes : a_row.codes, is_key ? a_column.scale : a_row.scale});
}
#define PREFIX_QKV(TILES, GROUPS)                                                                                             \
    FUSED_KERNEL(prefix_qkv_##TILES##x##GROUPS, 64 * GROUPS,                                                                  \
                 const char* input, const char* weight, float alpha, const char* input_squares, float eps, const char* turns, \
                 float query_gain, float key_gain, char* queries, char* records, char* clear_sums_of, uint32_t first_strip,   \
                 uint32_t all_tiles) {                                                                                        \
        queries_keys_values<Heads<TILES, GROUPS>>(input, weight, alpha, input_squares, eps, turns, query_gain, key_gain,      \
                                                  queries, records, clear_sums_of, first_strip, all_tiles);                   \
    }
PREFIX_QKV(6, 4)
PREFIX_QKV(4, 2)                                              // keys and values alone, of the last layer

// ── Attention ───────────────────────────────────────────────────────────────────────
// Two tiles of query rows of a head over all keys, which come 64 at a time; two warps for a tile, each with half of every 64 keys.
// Scores on NVFP4; their powers of two become codes of 0 .. 255 with a scale for a row's 32 keys and go on as an operand without
// leaving the lane: the values' keys lie in the order the lanes have them. The scores are not known before the last key has come,
// so nothing is divided on the way; a row's largest lies between 2^0 and 2^82, and all powers are taken relative to 2^kMiddle.
// (Twice the rows a block would be half the bytes from the L2 cache, but then the tensor cores set the pace: 7.7 us for 5.5.)
struct Attention {
    static constexpr int WARPS = 4, THREADS = WARPS * 32, KEYS = 64, RING = 3, STAGE = 2 * kKeyRecord;
    static constexpr int QUERY_BARRIER_AT = 8 * RING, READERS_AT = 40, STAGES_AT = 128, QUERY_AT = STAGES_AT + RING * STAGE;
    static constexpr int SWAP_AT = STAGES_AT, SWAP = 16 * 16 + 8, SHARED_BYTES = QUERY_AT + 4 * kInputUnit;
    static constexpr uint32_t LEAVE = 7;                      // stages, as in WideDefaults
    static constexpr float kMiddle = 48.f;
    static_assert(THREADS * SWAP <= RING * STAGE, "the exchange goes where the stages were");
};
// first_tile: of the rows that ask, first_key: of those that are looked at, a multiple of four. leave: the stage behind which the next
// launch may come
FUSED_FN void attention(const char* queries, const char* records, float scale, float gain, char* output, char* clear_sums_of,
                        uint32_t rows, uint32_t first_tile = 0, uint32_t first_key = 0, uint32_t leave = Attention::LEAVE) {
    using A = Attention;
    const uint32_t shared = shared_address(stages), warp = threadIdx.x >> 5, lane = threadIdx.x & 31, q = lane >> 2, j = lane & 3;
    const uint32_t half = warp & 1, second = warp >> 1;       // of the keys; of the two tiles
    const uint32_t all_tiles = (rows + 15) / 16, head = blockIdx.x % HEADS, tile0 = first_tile + blockIdx.x / HEADS * 2;
    const uint32_t tile = tile0 + second;
    // Blocks begin at different keys, so that they do not all ask for the same lines
    const uint32_t n = (all_tiles + 3) / 4 - first_key / 4, turn = blockIdx.x * 5 % n;
    const auto stage_of = [&](uint32_t at) { const uint32_t s = at + turn; return first_key / 4 + (s < n ? s : s - n); };
    const auto full = [&](uint32_t slot) { return shared + 8 * slot; };
    const auto readers = [&](uint32_t slot) { return shared + A::READERS_AT + 4 * slot; };
    const auto send = [&](uint32_t at, uint32_t slot) {
        barrier_expect(full(slot), A::STAGE);
        copy_in(shared + A::STAGES_AT + slot * A::STAGE, records + stage_of(at) * A::STAGE, A::STAGE, full(slot));
    };
    const uint32_t query_there = shared + A::QUERY_BARRIER_AT;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int i = 0; i < A::RING; ++i) { barrier_init(full(i), 1); store_shared(readers(i), 0u); }
        barrier_init(query_there, 1);
        barrier_init_fence();
    }
    block_barrier();
    FUSED_KEEP_LOADS_ABOVE();
    wait_for_predecessor();
    if (threadIdx.x == 0) {
        const uint32_t two = tile0 + 1 < all_tiles ? 2 : 1;
        barrier_expect(query_there, 2 * two * kInputUnit);
#pragma unroll
        for (int i = 0; i < 2; ++i)
            copy_in(shared + A::QUERY_AT + i * 2 * kInputUnit,
                    queries + static_cast<uint64_t>((head * 2 + i) * all_tiles + tile0) * kInputUnit, two * kInputUnit,
                    query_there);
#pragma unroll
        for (int i = 0; i < A::RING; ++i) if (i < n) send(i, i);
    }
    clear_squares(clear_sums_of, 0, all_tiles);
    uint32_t a[4][4], a_scale[4];                             // the queries, 64 columns each
    barrier_wait(query_there, 0);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t from = shared + A::QUERY_AT + (k / 2 * 2 + second) * kInputUnit + k % 2 * (kInputUnit / 2);
        load_matrices(a[k], from + lane * 16);
        a_scale[k] = load_shared_word(from + 512 + (((lane & 1) << 3) + q) * 4);
    }
    float out[32][4], total[2] = {0.f, 0.f}, units[16][2];    // units: what the codes' scales add up to, for the bias of the sums
#pragma unroll
    for (int i = 0; i < 128; ++i) out[i / 4][i % 4] = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) units[i / 2][i % 2] = 0.f;
    uint32_t slot = 0, parity = 0;
#pragma unroll 1
    for (uint32_t at = 0; at < n; ++at) {
        if (at == leave) let_successor_start();
        barrier_wait(full(slot), parity);
        const uint32_t record = shared + A::STAGES_AT + slot * A::STAGE + half * kKeyRecord;
        const uint32_t first_key = stage_of(at) * A::KEYS + half * 32;
        float s[4][4], x[2][8];                               // x: a row's scores, keys 8 c + 2 j + i as [4 (c % 2) + ..]
#pragma unroll
        for (int i = 0; i < 16; ++i) s[i / 4][i % 4] = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k)
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const uint32_t from = record + k * (kWeightUnit / 2);
                uint32_t b[4], b_scale[2];
                load_shared_words(b, from + p * 512 + lane * 16);
                load_shared_words(b_scale, from + 1024 + q * 16 + p * 8);
                mma_nvfp4(s[2 * p], a[k], b, a_scale[k], b_scale[0], uint16_t(0));
                mma_nvfp4(s[2 * p + 1], a[k], b + 2, a_scale[k], b_scale[1], uint16_t(0));
            }
#pragma unroll
        for (int i = 0; i < 16; ++i) x[i / 8][i % 8] = s[i % 8 / 2][i / 8 * 2 + i % 2] * scale;
        if (first_key + 32 > rows)
#pragma unroll
            for (int i = 0; i < 16; ++i)
                x[i / 8][i % 8] = first_key + i % 8 / 2 * 8 + 2 * j + i % 2 < rows ? x[i / 8][i % 8] : -300.f;
        float best[2], unit[2];
        FUSED_FOR_HALVES(h) {
            best[h] = x[h][0];
#pragma unroll
            for (int i = 1; i < 8; ++i) best[h] = fmaxf(best[h], x[h][i]);
        }
#pragma unroll
        for (int o = 1; o < 4; o *= 2) FUSED_FOR_HALVES(h) best[h] = fmaxf(best[h], lane_xor(best[h], o));
        uint32_t code[4];
        FUSED_FOR_HALVES(h) {
            const float share = exp2_approx(fminf(best[h] - A::kMiddle, 100.f));
            float sum = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) { x[h][i] = exp2_approx(x[h][i] - best[h]); sum += x[h][i]; }
            total[h] = fmaf(sum, share, total[h]);
            unit[h] = share * (1.f / 255.f);
#pragma unroll
            for (int c = 0; c < 2; ++c)
                code[2 * c + h] = to_uint8({x[h][4 * c], x[h][4 * c + 1], x[h][4 * c + 2], x[h][4 * c + 3]});
        }
#pragma unroll
        for (int g = 0; g < 16; ++g) {
            const float by = load_shared(record + kRecordScales + g * 4);
            const float u[2] = {unit[0] * by, unit[1] * by};
            units[g][0] += u[0]; units[g][1] += u[1];
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                uint32_t b[2], t[4];
                load_shared_words(b, record + kRecordValues + (g * 2 + p) * 256 + lane * 8);
                mma_uint8_int8_from(kRoundBits, t, code, b);  // the sum of whole numbers is then a float, but for kRound
#pragma unroll
                for (int i = 0; i < 4; ++i) out[g * 2 + p][i] = fmaf(as_float(t[i]), u[i / 2], out[g * 2 + p][i]);
            }
        }
        // The warp that is the last to be through with a stage sends for another
        uint32_t before = 0;
        const uint32_t one = computed_here(1u);
        asm volatile("{ .reg .pred p;\n setp.eq.u32 p, %2, 0;\n @p atom.relaxed.cta.shared.add.u32 %0, [%1], %3; }"
                     : "+r"(before) : "r"(readers(slot)), "r"(lane), "r"(one) : "memory");
        if (before % A::WARPS == A::WARPS - 1 && at + A::RING < n) send(at + A::RING, slot);
        slot = slot == A::RING - 1 ? 0 : slot + 1; parity ^= slot == 0;
    }
    block_barrier();                                          // the stages are free now
#pragma unroll
    for (int i = 0; i < 128; ++i) out[i / 4][i % 4] = fmaf(units[i / 8][i / 2 % 2], -kRound, out[i / 4][i % 4]);
#pragma unroll
    for (int o = 1; o < 4; o *= 2) FUSED_FOR_HALVES(h) total[h] += lane_xor(total[h], o);
    // The two warps of a tile give each other half of the columns
    const uint32_t mine = shared + A::SWAP_AT + (warp * 32 + lane) * A::SWAP;
    const uint32_t others = shared + A::SWAP_AT + ((warp ^ 1) * 32 + lane) * A::SWAP;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float *v = out[i], *u = out[i + 16];
        store_shared2(mine + 16 * i, {half ? v[0] : u[0], half ? v[1] : u[1]});
        store_shared2(mine + 16 * i + 8, {half ? v[2] : u[2], half ? v[3] : u[3]});
    }
    store_shared2(mine + 256, {total[0], total[1]});
    block_barrier();
    const float2 more = load_shared2(others + 256);
    float y[8][2][4], factor[8][2];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float2 v = load_shared2(others + 16 * i), u = load_shared2(others + 16 * i + 8);
        const float *a = out[i], *b = out[i + 16];
        float (&row)[4] = y[i / 2][0], (&row8)[4] = y[i / 2][1];
        const int c = i % 2 * 2;
        row[c] = (half ? b[0] : a[0]) + v.x; row[c + 1] = (half ? b[1] : a[1]) + v.y;
        row8[c] = (half ? b[2] : a[2]) + u.x; row8[c + 1] = (half ? b[3] : a[3]) + u.y;
    }
    const float f0 = rcp_approx(total[0] + more.x) * gain, f1 = rcp_approx(total[1] + more.y) * gain;
#pragma unroll
    for (int b = 0; b < 8; ++b) { factor[b][0] = f0; factor[b][1] = f1; }
    char* const unit = input_unit(output, all_tiles, head * 2 + half, tile);
    store_blocks(y, factor, [&](int b) { return place_in_input(unit, b); }, [&](int) { return tile < all_tiles; });
}
FUSED_KERNEL(prefix_attention, Attention::THREADS,
             const char* queries, const char* records, float scale, float gain, char* output, char* clear_sums_of, uint32_t rows) {
    attention(queries, records, scale, gain, output, clear_sums_of, rows);
}

// ── Rows of words ───────────────────────────────────────────────────────────────────
// table: a row of BF16 for every token. The words' rows begin at tile first_tile; the last tile is filled up with zeros. A warp
// has a panel, a block 128 columns of a tile.
FUSED_KERNEL(prefix_words, 256,
             const char* table, const uint32_t* tokens, float factor, char* residual, const char* scale, char* output,
             char* squares, uint32_t first_tile, uint32_t all_tiles, uint32_t rows) {
    let_successor_start();
    const uint32_t q = (threadIdx.x & 31) >> 2, j = threadIdx.x & 3;
    const uint32_t panel = blockIdx.x % (WIDTH / 128) * 8 + (threadIdx.x >> 5), tile = first_tile + blockIdx.x / (WIDTH / 128);
    const RowSquares<16> sums{computed_here(shared_address(stages))};
    sums.prepare();
    block_barrier();
    wait_for_predecessor();
    float y[1][2][4];
    FUSED_FOR_HALVES(h) {
        const uint32_t row = tile * 16 + q + 8 * h;
        const bool there = row < rows;
        const uint64_t token = there ? tokens[row - first_tile * 16] : 0u;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const uint32_t w = there ? load_uncached(table + token * (WIDTH * 2), (panel * 16 + 8 * c + 2 * j) * 2) : 0u;
            const float2 x = from_bf16(w);
            y[0][h][2 * c] = x.x; y[0][h][2 * c + 1] = x.y;
        }
    }
    const bool real[1] = {true};
    const ResidualPanels<1, 1, false, Start::kNothing> panels([&](int) { return uint2{panel, tile}; }, real, residual, scale,
                                                              all_tiles);
    panels.add(y, factor, output, all_tiles, [&](int, uint32_t row, float s) { sums.add(row, s); });
    sums.through(squares, [&](uint32_t r) { return tile * 16 + r; }, 16);
}

// ── Keys and values for the action expert ───────────────────────────────────────────
// The value of an E2M1 number, and of a UE4M3 one
FUSED_FN float value_e2m1(uint32_t c) {
    const float m = static_cast<float>(c & 7), a = m < 4.f ? m * 0.5f : m < 6.f ? m - 2.f : m * 2.f - 8.f;
    return c & 8 ? -a : a;
}
FUSED_FN float value_ue4m3(uint32_t c) {
    const uint32_t e = c >> 3, m = c & 7;
    return e ? as_float((e + 120) << 23 | m << 20) : static_cast<float>(m) * (1.f / 512.f);
}
// From the records (gridDim.x of each of gridDim.y layers; a block takes one) INT8 with a scale for each key: keys [layer][8 keys]
// [32 columns][lane][8 B] of the expert's tensor-core steps, values [layer][8 columns][32 keys][lane][8 B]. gains: what the keys
// of a layer are multiplied with.
FUSED_KERNEL(prefix_keys_values, 256,
             const char* records, uint32_t layer_bytes, const float* gains, char* keys, float* key_scale, char* values,
             float* value_scale) {
    let_successor_start();
    const uint32_t shared = shared_address(stages), tid = threadIdx.x, step = blockIdx.x, layer = blockIdx.y;
    const char* record = records + static_cast<uint64_t>(layer) * layer_bytes + static_cast<uint64_t>(step) * kKeyRecord;
    const uint64_t keys_before = static_cast<uint64_t>(layer) * gridDim.x * 32;
    keys += keys_before * HEAD; values += keys_before * HEAD; key_scale += keys_before; value_scale += keys_before;
    const float gain = gains[layer];
    wait_for_predecessor();
    {                                                         // a thread: a key and 32 columns
        const uint32_t key = tid & 31, part = tid >> 5, q = key & 7, piece = key >> 3 & 1, pair = key >> 4;
        const char* unit = record + (part >> 1) * (kWeightUnit / 2);
        float x[32];
#pragma unroll
        for (int b = 0; b < 2; ++b) {                         // 16 columns with a scale
            const uint32_t block = (part & 1) * 2 + b;
            const float scale = value_ue4m3(load<uint8_t>(unit, 1024 + q * 16 + (pair * 2 + piece) * 4 + block)) * gain;
#pragma unroll
            for (int w = 0; w < 2; ++w) {
                const uint32_t at = pair * 512 + (q * 4 + 2 * (block & 1) + w) * 16 + piece * 8 + (block >> 1) * 4;
                const uint32_t v = load<uint32_t>(unit, at);
#pragma unroll
                for (int i = 0; i < 8; ++i) x[16 * b + 8 * w + i] = value_e2m1(v >> (4 * i) & 15) * scale;
            }
        }
        float most = own_largest(x);
        store_shared(shared + tid * 4, most);
        block_barrier();
#pragma unroll
        for (int i = 0; i < 8; ++i) most = fmaxf(most, load_shared(shared + (i * 32 + key) * 4));
        const Quantizer c(most);
        if (part == 0) key_scale[step * 32 + key] = c.scale;
        uint32_t w[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int k = i % 2 * 16 + i / 2 * 4;
            w[i] = c.codes(x[k], x[k + 1]) | c.codes(x[k + 2], x[k + 3]) << 16;
        }
        const uint64_t to = static_cast<uint64_t>((step * 4 + (key >> 3)) * 8 + part) * 256 + q * 32;
        store<uint4>(keys, to, uint4{w[0], w[1], w[2], w[3]});
        store<uint4>(keys, to + 16, uint4{w[4], w[5], w[6], w[7]});
    }
    {                                                         // a thread: a column. One scale for the record, its panels' largest
        const uint32_t column = tid;
        float scales[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) scales[i] = load<float>(record, kRecordScales + i * 4);
        const float most = fmaxf(own_largest(scales), 1e-30f);
        const float by = load<float>(record, kRecordScales + (column >> 4) * 4) * rcp_approx(most);
        if (column < 32) value_scale[step * 32 + column] = most;
        const uint64_t from = kRecordValues + (column >> 3) * 256 + (column & 7) * 32;
        const uint4 a = load<uint4>(record, from), b = load<uint4>(record, from + 16);
        const uint32_t v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};  // v[2 j + c], byte i: key 16 c + 8 (i / 2) + 2 j + i % 2
        uint32_t w[8];
#pragma unroll
        for (int o = 0; o < 8; ++o) {
            w[o] = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int in16 = o / 2 * 4 + i, byte = 2 * (in16 / 8) + in16 % 2, jj = in16 % 8 / 2;
                const float x = static_cast<float>(static_cast<int32_t>(v[2 * jj + o % 2] << (24 - 8 * byte)) >> 24);
                w[o] |= (bits(fmaf(x, by, kRound)) & 255u) << (8 * i);
            }
        }
        const uint64_t to = (static_cast<uint64_t>(column >> 3) * gridDim.x + step) * 256 + (column & 7) * 32;
        store<uint4>(values, to, uint4{w[0], w[1], w[2], w[3]});
        store<uint4>(values, to + 16, uint4{w[4], w[5], w[6], w[7]});
    }
}

// Plan A. Preserve the full-prefix ABI above and use its math with smaller row tiles and actual weight strides.
// 16128 and 3072 columns divide evenly into 96-column Gate/Up strips and 128-column Down stages. Even the narrowest
// Down has 24 K stages, enough to prime a three-stage ring in each of seven splits. No CTA gets an empty band of rows.
#define LITE_QKV(TILES, GROUPS)                                                                                               \
    FUSED_KERNEL(lite_qkv_##TILES##x##GROUPS, 64 * GROUPS,                                                                    \
                 const char* input, const char* weight, float alpha, const char* input_squares, float eps, const char* turns, \
                 float query_gain, float key_gain, char* queries, char* records, char* clear_sums_of, uint32_t first_strip,   \
                 uint32_t all_tiles, uint32_t first_tile) {                                                                   \
        queries_keys_values<Heads<TILES, GROUPS>, true>(input, weight, alpha, input_squares, eps, turns, query_gain,          \
                                                        key_gain, queries, records, clear_sums_of, first_strip, all_tiles,    \
                                                        first_tile);                                                          \
    }
LITE_QKV(2, 4)
LITE_QKV(4, 4)
LITE_QKV(2, 2)                                                // keys and values alone, of the last layer
LITE_QKV(4, 2)

// first_tile: of the rows that ask, first_key: of those that are looked at, a multiple of four
FUSED_KERNEL(lite_attention, Attention::THREADS,
             const char* queries, const char* records, float scale, float gain, char* output, char* clear_sums_of, uint32_t rows,
             uint32_t first_tile, uint32_t first_key, uint32_t leave) {
    attention(queries, records, scale, gain, output, clear_sums_of, rows, first_tile, first_key, leave);
}

// Smaller grids for the compact prefix. Plan A uses the same rows throughout (first_tile = first_key = behind = 0).
#define LITE_ATTENTION_OUTPUT(TILES, GROUPS)                                                                                  \
    FUSED_KERNEL(lite_attention_output_##TILES##x##GROUPS, 64 * GROUPS,                                                       \
                 const char* input, const char* weight, float gain, char* residual, const char* scale, char* output,          \
                 char* squares, uint32_t all_tiles, uint32_t first_tile, uint32_t behind) {                                   \
        attention_output<Output<TILES, GROUPS>>(input, weight, gain, residual, scale, output, squares, all_tiles, first_tile, \
                                                behind);                                                                      \
    }
LITE_ATTENTION_OUTPUT(3, 4)
LITE_ATTENTION_OUTPUT(4, 4)

// all_groups: columns, by 32, of the FFN's gate and other factor together. None are left over here. (Nor is a weight fetched ahead: a
// pass is too short.) Six warps have TILES - REST units, two 3 x REST.
template <int TILES, int REST>
struct NarrowUp : GateUp<TILES, REST, 48> { static constexpr bool LONE = false; };
#define LITE_FFN_UP(TILES, REST)                                                                                              \
    FUSED_KERNEL(lite_ffn_up_##TILES, 256,                                                                                    \
                 const char* input, const char* weight, float alpha, float alpha_up, const char* input_squares, float eps,    \
                 char* output, const uint32_t* plan, uint32_t all_tiles, uint32_t passes, char* clear_counts,                 \
                 uint32_t all_groups) {                                                                                       \
        ffn_up<NarrowUp<TILES, REST>>(input, weight, alpha, alpha_up, input_squares, eps, output, plan, all_tiles, passes,    \
                                      nullptr, clear_counts, all_groups);                                                     \
    }
LITE_FFN_UP(4, 1)
LITE_FFN_UP(5, 1)
LITE_FFN_UP(6, 1)
LITE_FFN_UP(7, 1)
LITE_FFN_UP(8, 2)
LITE_FFN_UP(9, 2)
LITE_FFN_UP(10, 2)
LITE_FFN_UP(11, 2)
LITE_FFN_UP(12, 3)

// stages: of K, by 128 channels
#define LITE_FFN_DOWN(TILES, BANDS, PARTS)                                                                                    \
    FUSED_KERNEL(lite_ffn_down_##TILES##x##BANDS, 256,                                                                        \
                 const char* input, const char* weight, float gain, char* parts, char* counts, char* residual,                \
                 const char* scale, char* output, char* squares, uint32_t all_tiles, uint32_t stages, uint32_t first_tile) {  \
        ffn_down<Down<TILES, BANDS, PARTS>>(input, weight, gain, parts, counts, residual, scale, output, squares, all_tiles,  \
                                            stages, first_tile);                                                              \
    }
LITE_FFN_DOWN(6, 3, 7)
LITE_FFN_DOWN(7, 3, 7)
LITE_FFN_DOWN(8, 3, 7)
LITE_FFN_DOWN(9, 3, 7)
LITE_FFN_DOWN(10, 3, 7)

}  // namespace language
}  // namespace pi05
}  // namespace fused
}  // namespace flash_rt
