// The language model of pi0.5 (Gemma, 2048 wide, 8 query heads of 256, one key / value head, gated FFN of 16384) on NVFP4 products
// (../../fused_sm120/fused_wide_product.cuh), for prompts of 33 to 45 tiles of 16 rows. A product takes the norm in front of it and
// what follows it along.
//
// The first denoising step of the action expert runs beside this. A launch that waits for room lets no other one in, so the kernels
// around the attention let their successor come only when they are nearly through (LEAVE).
#include "../../fused_sm120/fused_wide_layers.cuh"

namespace flash_rt {
namespace fused {
namespace pi05 {
namespace language {

constexpr int WIDTH = 2048, HEAD = 256, HEADS = 8;

// ── FFN: both products in one launch ────────────────────────────────────────────────
// The first (up) has gate and up side by side, eight columns of each in turn; the second (down) goes back to the residual. A cell
// is TILES tiles x eight groups, a group to a warp. 16 stages of the first product make a cell of it: 128 neurons, and so one stage
// of the second product's K. The caller plans which cells a block makes, and which stages of the second product it takes after
// them, in an order in which they are there when their turn comes (flash_rt/models/pi05/fused_ffn_plan.py). So nobody waits for a launch
// to end, all 170 blocks are at work to the last, and the code of the products is there when the second one begins.
//
// Of the second product a block has rows in BANDS, columns in strips of eight groups, and with PARTS - 1 others a share of K's
// stages. It writes its part of the sums but for the tiles dealt to its part, which it finishes itself: its own sums, which never
// leave it, then those of the parts behind it in turn, so that the bits are the same every time.
//
// plan [block][96], words: 0: cells | stages of `down` << 8 | part << 16 | band << 20 | strip << 24. 1-5, a cell: strip | band << 8
// | round << 12. 6-10: how many cells of the block's band there are in each round. From 16 on, a stage: input unit | weight / eight
// groups << 13 | (round to wait for + 1) << 24 | is of `down` << 27 | band << 28.
constexpr int kPlanRow = 96, kPlanCells = 1, kPlanNeeded = 6, kPlanStages = 16, kRounds = 5, kMostStages = kPlanRow - kPlanStages;
template <int TILES_, int BANDS_, int PARTS_>
struct Ffn : WideDefaults {
    static constexpr int TILES = TILES_, GROUPS = 8, BANDS = BANDS_, PARTS = PARTS_, MINE = (TILES + PARTS - 1) / PARTS;
    static constexpr int SHARED = TILES % 2 ? TILES / 2 : -1;                               // see WideDefaults
    // Behind the ring: the norms, the stages, the sums of squares, the plan in front of its stages, a count for each cell
    static constexpr int NORMS = BANDS * TILES * 32, TABLE_AT = NORMS, SQUARES_AT = TABLE_AT + kMostStages * 16;
    static constexpr int PLAN_AT = SQUARES_AT + RowSquares<16 * MINE>::BYTES, STORED_AT = PLAN_AT + kPlanStages * 4;
    static constexpr int EXTRA = STORED_AT + kRounds * 4;
    static constexpr uint32_t LEAVE = 40;
};
// The stages are worked out once, by a thread each while the first ones are on their way, and lie in shared memory: a stage of the
// ring that is sent for a hundred cycles sooner is 9 us of the whole model. made [band][8 rounds]: cells there are
struct FfnSource {
    const char* made; uint32_t count, stages_at, needed_at;
    FUSED_FN static void put(uint32_t to, const Stage& s) {
        const uint64_t input = reinterpret_cast<uint64_t>(s.input), weight = reinterpret_cast<uint64_t>(s.weight);
        store_shared4(to, {uint32_t(input), uint32_t(input >> 32) | s.input_bytes << 16, uint32_t(weight),
                           uint32_t(weight >> 32) | s.needs << 16});     // an address has 48 bits
    }
    FUSED_FN uint32_t stages() const { return count; }
    FUSED_FN Stage stage(uint32_t at) const {
        uint32_t w[4];
        load_shared_words(w, stages_at + at * 16);
        return {reinterpret_cast<const char*>(uint64_t(w[1] & 0xffffu) << 32 | w[0]),
                reinterpret_cast<const char*>(uint64_t(w[3] & 0xffffu) << 32 | w[2]), w[1] >> 16, w[3] >> 16};
    }
    // needs: 1 + 8 band + round
    FUSED_FN void wait_for(uint32_t needs) const {
        const uint32_t cells = load_shared_word(needed_at + ((needs - 1) & 7) * 4);
        while (tile_word(made, needs - 1) < cells) {}
        copies_see_loads();
    }
};

// Cells of the first product: GELU(gate) x up, eight columns of the gate, the eight of the other factor, and both once more.
// norms: of tile 0's rows on, in shared memory. The other factor's scale is left to the quantization.
template <int N, int GROUPS>
FUSED_FN void store_gated(const float (&sum)[N][2 * GROUPS][2][4], float alpha, float alpha_up, uint32_t norms, char* output,
                          uint32_t tile0, uint32_t tiles, uint32_t group, uint32_t turned, uint32_t all_tiles) {
    const uint32_t row = norms + ((threadIdx.x & 31) >> 2) * 2;
    float x[N * GROUPS][2][4], factor[N * GROUPS][2];
#pragma unroll
    for (int n = 0; n < N; ++n)
        FUSED_FOR_HALVES(h) {
            const float norm = row_norm_in(row + 32 * (tile0 + n) + 16 * h), gain = norm * (alpha * 0.5f / kNormUnit);
#pragma unroll
            for (int g = 0; g < GROUPS; ++g) {
                const int b = n * GROUPS + g;
                factor[b][h] = norm * (alpha_up / kNormUnit);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float (&pair)[2][4] = sum[n][2 * g + i / 2];
                    x[b][h][i] = gelu_of_twice(pair[0][2 * h + i % 2] * gain) * pair[1][2 * h + i % 2];
                }
            }
        }
    store_blocks(x, factor, [&](int b) {
        return place_in_input(input_unit(output, all_tiles, group >> 3, tile0 + b / GROUPS), (group & 7) + (b % GROUPS ^ turned));
    }, [&](int b) { return tile0 + b / GROUPS < tiles; });
}

// (With ?: the compiler makes a chain of them an index into the array, and puts that into local memory)
FUSED_FN float chosen(bool yes, float a, float b) {
    float y;
    asm("{ .reg .pred p;\n setp.ne.u32 p, %1, 0;\n selp.f32 %0, %2, %3, p; }" : "=f"(y) : "r"(uint32_t(yes)), "f"(a), "f"(b));
    return y;
}

// parts [part][group][tile][512 B]. output may be the input: a band's rows are written once all its cells are there, and so read.
template <class S>
FUSED_FN void ffn(const char* input, const char* up_weight, float alpha, float alpha_up, const char* input_squares, float eps,
                  char* hidden, const char* weight, float gain, char* parts, char* made, char* residual, const char* scale,
                  char* output, char* squares, const uint32_t* plan, uint32_t all_tiles) {
    // A warp has two groups, and half of the tiles; of an odd number of tiles two warps share the one in the middle, a group each:
    // it is the last of either's, and the second warp takes its groups the other way round
    constexpr int T = S::TILES, M = (T + 1) / 2, G = 2, P = S::PARTS, UNIT = 512;
    constexpr bool SHARE = S::SHARED >= 0;
    constexpr uint32_t CELL = WIDTH / kStageK;                // stages
    using R = Ring<S, FfnSource>;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, half = warp >> 2, turned = SHARE ? half : 0;
    const auto tile_of = [&](int m) { return m == S::SHARED ? uint32_t(m) : half * M + m; };        // of the band's
    const uint32_t extra = shared_address(stages) + R::L::EXTRA_AT, row = extra + S::PLAN_AT, stored = extra + S::STORED_AT;
    const uint32_t* const planned = plan + blockIdx.x * kPlanRow;
    const uint32_t head = planned[0], own = planned[tid < kPlanRow ? tid : 0], cells = head & 255, stages_down = (head >> 8) & 255;
    const uint32_t part = (head >> 16) & 15, tile0 = ((head >> 20) & 15) * T, group = (head >> 24) * S::GROUPS + (warp & 3) * G;
    const RowSquares<16 * S::MINE> rows{computed_here(extra + S::SQUARES_AT)};
    rows.prepare();
    store_shared_if(tid < kPlanStages, row + tid * 4, own);
    store_shared_if(tid < kRounds, stored + tid * 4, 0u);
    if (tid >= kPlanStages && tid < kPlanRow) {
        const bool down = (own >> 27) & 1;
        const uint32_t own_band = own >> 28, round = (own >> 24) & 7;
        FfnSource::put(extra + S::TABLE_AT + (tid - kPlanStages) * 16,
                       {(down ? hidden : input) + static_cast<uint64_t>(own & 8191) * kInputUnit,
                        (down ? weight : up_weight) + static_cast<uint64_t>((own >> 13) & 2047) * (8 * kWeightUnit),
                        min(uint32_t(T), all_tiles - own_band * T) * kInputUnit, round ? own_band * 8 + round : 0});
    }
    block_barrier();
    const R ring(FfnSource{made, cells * CELL + stages_down, extra + S::TABLE_AT, row + kPlanNeeded * 4});
    ring.prepare();
    FUSED_KEEP_LOADS_ABOVE();
    wait_for_predecessor();
    start_with_norms<R, S::NORMS / 2>(ring, input_squares, WIDTH, eps);
    Worker<R> w(ring, half * M, (warp & 3) * G);
    typename Worker<R>::template Held<2 * G> held;
    float sum[M][2 * G][2][4];
#pragma unroll 1
    for (uint32_t pass = 0;; ++pass) {
        if (pass == cells && stages_down == 0) return;
        clear_sums(sum);
        w.multiply_but_last(sum, held, pass < cells ? CELL : stages_down);
        if (pass == cells) break;
        barrier_wait(ring.extra_there(), 0);
        const uint32_t cell = load_shared_word(row + (kPlanCells + pass) * 4), cell_band = (cell >> 8) & 15;
        const uint32_t norms = computed_here(ring.extra()), from = cell_band * T, tiles = min(from + T, all_tiles);
        const uint32_t cell_group = (cell & 255) * 8 + (warp & 3) * G;
        w.template multiply_last<1>(sum, held, [&](int m, auto some) {
            constexpr int PAIRS = decltype(some)::PAIRS;
            float x[1][PAIRS][2][4];
            copy_tiles(x, sum, m);
            store_gated<1, PAIRS / 2>(x, alpha, alpha_up, norms, hidden, from + tile_of(m), tiles, cell_group, turned, all_tiles);
        });
        // The last warp says that the cell is there
        uint32_t before;
        asm volatile("fence.acq_rel.cta;" ::: "memory");
        asm volatile("{ .reg .pred p;\n setp.eq.u32 p, %2, 0;\n mov.u32 %0, 0;\n"
                     " @p atom.acq_rel.cta.shared.add.u32 %0, [%1], 1; }"
                     : "=&r"(before) : "r"(stored + pass * 4), "r"(tid & 31) : "memory");
        if (lanes_that(before == S::WARPS - 1) != 0) {
            stores_seen();
            if ((tid & 31) == 0)
                asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" ::
                             "l"(made + (cell_band * 8 + (cell >> 12)) * 4) : "memory");
        }
    }
    // In a unit's 512 bytes a lane has 16: both rows, the columns of the one pair of panels behind those of the other
    const uint64_t a_part = static_cast<uint64_t>(all_tiles * (WIDTH / 32)) * UNIT;
    const uint32_t tiles = min(uint32_t(T), all_tiles - tile0);
    const auto part_at = [&](uint32_t whose, int g, uint32_t t) {
        const uint32_t unit = (group + (g ^ turned)) * all_tiles + tile0 + t;
        return parts + whose * a_part + static_cast<uint64_t>(unit) * UNIT + (tid & 31) * 16;
    };
    uint32_t dealt = 0;                                       // a bit for each tile this part finishes
#pragma unroll
    for (int u = 0; u < S::MINE; ++u) dealt |= 1u << (part + u * P);
    w.template multiply_last<1>(sum, held, [&](int m, auto some) {
        const uint32_t t = tile_of(m);
#pragma unroll
        for (int g = 0; g < decltype(some)::PAIRS / 2; ++g) {
            uint32_t v[4];
            FUSED_FOR_HALVES(h) {
                float x[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) x[k] = sum[m][2 * g + k / 4][k % 4 / 2][h * 2 + k % 2];
                pack_sevens(v + 2 * h, x);
            }
            store_part_if(t < tiles && !(dealt >> t & 1), part_at(part, g, t), v);
        }
    });
    warp_barrier();
    // Those of the tiles it finishes that this warp has
    constexpr int MINE = (M + P - 1) / P;
    bool has[MINE], real[2 * G * MINE];
    uint32_t place[MINE], tile[MINE], left = 0;               // place: which of the warp's tiles
#pragma unroll
    for (int m = 0; m < M; ++m) left |= (tile_of(m) < tiles ? dealt >> tile_of(m) & 1 : 0) << m;
#pragma unroll
    for (int u = 0; u < MINE; ++u) {
        has[u] = left != 0;
        place[u] = has[u] ? __ffs(left) - 1 : 0;
        left &= left - 1;
        const bool shared = SHARE && place[u] == uint32_t(S::SHARED);
        tile[u] = shared ? place[u] : half * M + place[u];
#pragma unroll
        for (int p = 0; p < 2 * G; ++p) real[2 * G * u + p] = has[u] && (!shared || p < G);
    }
    float y[MINE * G][2][8];
#pragma unroll
    for (int u = 0; u < MINE; ++u)
#pragma unroll
        for (int i = 0; i < 16 * G; ++i) {
            const int pair = i / 16 * 2 + i % 8 / 4, piece = i % 4 / 2, at = i / 8 % 2 * 2 + i % 2;
            float v = sum[u][pair][piece][at];
#pragma unroll
            for (int k = u + 1; k < M; ++k) v = chosen(place[u] == uint32_t(k), sum[k][pair][piece][at], v);
            y[u * G + i / 16][i / 8 % 2][i % 8] = v;
        }
    const ResidualPanels<2 * G * MINE, 2 * G> panels(
        [&](int t) { return uint2{group * 2 + (t % (2 * G) ^ turned * 2), tile0 + tile[t / (2 * G)]}; }, real, residual, scale,
        all_tiles);
    uint32_t v[MINE * G][P - 1][4];
    take_parts(v, [&](int i, int p) { return part_at((part + 1 + p) % P, i % G, tile[i / G]); },
               [&](int i) { return real[2 * i]; });
#pragma unroll
    for (int i = 0; i < MINE * G; ++i)
        FUSED_FOR_HALVES(h) {
            float off = 0.f;
#pragma unroll
            for (int p = 0; p < P - 1; ++p) add_sevens(y[i][h], off, v[i][p] + 2 * h);
            take_off(y[i][h], off);
        }
    float z[2 * G * MINE][2][4];
#pragma unroll
    for (int i = 0; i < 16 * G * MINE; ++i) z[i / 16 * 2 + i % 8 / 4][i / 8 % 2][i % 4] = y[i / 16][i / 8 % 2][i % 8];
    panels.add(z, gain, output, all_tiles, [&](int t, uint32_t r, float s) {
        if (has[t / (2 * G)]) rows.add((tile[t / (2 * G)] - part) / P * 16 + r, s);
    });
    const uint32_t finished = tiles > part ? (tiles - part + P - 1) / P : 0;
    if (finished) rows.through(squares, [&](uint32_t r) { return (tile0 + part + r / 16 * P) * 16 + r % 16; }, 16 * finished);
}
#define PREFIX_FFN(TILES, BANDS, PARTS)                                                                                       \
    FUSED_KERNEL(prefix_ffn_##TILES##x##BANDS, 256,                                                                           \
                 const char* input, const char* up_weight, float alpha, float alpha_up, const char* input_squares, float eps, \
                 char* hidden, const char* weight, float gain, char* parts, char* counts, char* residual, const char* scale,  \
                 char* output, char* squares, const uint32_t* plan, uint32_t all_tiles) {                                     \
        ffn<Ffn<TILES, BANDS, PARTS>>(input, up_weight, alpha, alpha_up, input_squares, eps, hidden, weight, gain, parts,     \
                                      counts, residual, scale, output, squares, plan, all_tiles);                             \
    }
PREFIX_FFN(11, 3, 7)
PREFIX_FFN(12, 3, 7)
PREFIX_FFN(10, 4, 5)
PREFIX_FFN(11, 4, 5)
PREFIX_FFN(12, 4, 5)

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
// clear_counts: those of the kernel behind this one
template <class S>
FUSED_FN void attention_output(const char* input, const char* weight, float gain, char* residual, const char* scale, char* output,
                               char* squares, char* clear_counts, uint32_t all_tiles) {
    constexpr bool WHOLE = S::TILES % 2 == 0;                 // a warp has whole groups
    constexpr int ACROSS = WHOLE ? 2 : 1, M = S::TILES / ACROSS, T = M * ACROSS;          // panels
    using R = Ring<S, StripSource<WIDTH / 32>>;
    const R ring(strip_of<S, WIDTH / 32>(input, weight, all_tiles, 0, 0, all_tiles));
    const uint32_t warp = threadIdx.x >> 5, group = warp >> 1, side = warp & 1;
    const uint32_t tile0 = ring.source.tile0, tiles = ring.source.tiles_;
    const uint32_t first = WHOLE ? side * M : 0, panel = (ring.source.group0 + group) * 2 + (WHOLE ? 0 : side);
    const RowSquares<S::TILES * 16> rows{computed_here(ring.extra())};
    rows.prepare();
    ring.prepare();
    FUSED_KEEP_LOADS_ABOVE();
    wait_for_predecessor();
    ring.start();
    if (blockIdx.x == 0 && threadIdx.x < 32) store<uint32_t>(clear_counts, threadIdx.x * 4, 0u);
    bool real[T];
#pragma unroll
    for (int t = 0; t < T; ++t) real[t] = first + t / ACROSS < tiles;
    const ResidualPanels<T, ACROSS> panels(
        [&](int t) { return uint2{panel + t % ACROSS, tile0 + (real[t] ? first + t / ACROSS : 0)}; }, real, residual, scale,
        all_tiles);
    float sum[M][ACROSS][2][4];
    typename Worker<R>::template Held<ACROSS> held;
    clear_sums(sum);
    Worker<R> w(ring, first, group, WHOLE ? 0 : side);
    w.multiply_but_last(sum, held, S::STAGES);
    w.template multiply_last<1>(sum, held, [&](int m, auto) {
        float one[1][ACROSS][2][4], y[ACROSS][2][4];
        copy_tiles(one, sum, m);
        in_panels(y, one);
        panels.add_some(m * ACROSS, y, gain, output, all_tiles,
                        [&](int t, uint32_t row, float s) { rows.add((first + t / ACROSS) * 16 + row, s); });
    });
    rows.through(squares, [&](uint32_t r) { return tile0 * 16 + r; }, tiles * 16);
}
#define PREFIX_ATTENTION_OUTPUT(TILES, GROUPS)                                                                                \
    FUSED_KERNEL(prefix_attention_output_##TILES##x##GROUPS, 64 * GROUPS,                                                     \
                 const char* input, const char* weight, float gain, char* residual, const char* scale, char* output,          \
                 char* squares, char* clear_counts, uint32_t all_tiles) {                                                     \
        attention_output<Output<TILES, GROUPS>>(input, weight, gain, residual, scale, output, squares, clear_counts,          \
                                                all_tiles);                                                                   \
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
template <class S>
FUSED_FN void queries_keys_values(const char* input, const char* weight, float alpha, const char* input_squares, float eps,
                                  const char* turns, float query_gain, float key_gain, char* queries, char* records,
                                  char* clear_sums_of, uint32_t first_strip, uint32_t all_tiles) {
    constexpr int ALL_GROUPS = (HEADS + 2) * HEAD / 32, M = S::TILES;
    constexpr int KEYS = HEADS * HEAD / 16, VALUES = KEYS + HEAD / 16;       // the first panels of either
    using R = Ring<S, StripSource<ALL_GROUPS>>;
    const R ring(strip_of<S, ALL_GROUPS>(input, weight, all_tiles, first_strip, 0, all_tiles));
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
    start_with_norms(ring, input_squares + tile0 * 128, WIDTH, eps);
    clear_squares(clear_sums_of, 0, all_tiles);
    float sum[M][1][2][4], y[M][2][4], gain[M][2];
    clear_sums(sum);
    Worker<R> w(ring, 0, warp >> 1, warp & 1);
    w.multiply(sum, S::STAGES);
    barrier_wait(ring.extra_there(), 0);
    const float by = alpha * (1.f / kNormUnit) * (is_value ? 1.f : is_key ? key_gain : query_gain);
#pragma unroll
    for (int m = 0; m < M; ++m)
        FUSED_FOR_HALVES(h) {                                 // zeros for a tile that is not there
            gain[m][h] = m < tiles ? row_norm_in(ring.extra() + (m * 16 + q + 8 * h) * 2) * by : 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) y[m][h][i] = sum[m][0][i / 2][2 * h + i % 2];
        }
    if (lanes_that(is_value) != 0) {                          // of the warp: a branch the compiler knows all lanes to take
#pragma unroll
        for (int p = 0; p < M / 2; ++p) {
            float v[2][2][4];
#pragma unroll
            for (int i = 0; i < 16; ++i)
                v[i / 8][i / 4 % 2][i % 4] = y[2 * p + i / 8][i / 4 % 2][i % 4] * gain[2 * p + i / 8][i / 4 % 2];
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
FUSED_KERNEL(prefix_attention, Attention::THREADS,
             const char* queries, const char* records, float scale, float gain, char* output, char* clear_sums_of, uint32_t rows) {
    using A = Attention;
    const uint32_t shared = shared_address(stages), warp = threadIdx.x >> 5, lane = threadIdx.x & 31, q = lane >> 2, j = lane & 3;
    const uint32_t half = warp & 1, second = warp >> 1;       // of the keys; of the two tiles
    const uint32_t all_tiles = (rows + 15) / 16, head = blockIdx.x % HEADS, tile0 = blockIdx.x / HEADS * 2, tile = tile0 + second;
    // Blocks begin at different keys, so that they do not all ask for the same lines
    const uint32_t n = (all_tiles + 3) / 4, turn = blockIdx.x * 5 % n;
    const auto stage_of = [&](uint32_t at) { const uint32_t s = at + turn; return s < n ? s : s - n; };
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
        if (at == A::LEAVE) let_successor_start();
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

}  // namespace language
}  // namespace pi05
}  // namespace fused
}  // namespace flash_rt
