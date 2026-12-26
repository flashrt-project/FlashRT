// The vision tower of pi0.5 (SigLIP: pictures of 256 patches, 1152 wide, 16 heads of 72, FFN 4304) on NVFP4 products
// (../../fused_sm120/fused_wide_product.cuh).
//
// Every reader of the residual is a LayerNorm, so a number added to all columns of a row changes nothing: the weights that write to
// it come without their mean over the columns, and no row ever has one to take off. A product's operand is residual x the norm's
// weight, rounded as it is; 1 / rms of the row and W n + b (n: the norm's own bias) follow behind the product.
//
// Two heads lie together, 144 columns as nine panels of 16: the first 64 of either, then the last eight of both. The keys and
// values of 32 patches are a record; all of a picture's records of a pair of heads lie one behind the other.
//
// The two pictures are two chains of launches. One that waits for room lets no other in, so a kernel's successor comes only when it
// is half through (LEAVE).
#include "../../fused_sm120/fused_wide_layers.cuh"

namespace flash_rt {
namespace fused {
namespace pi05 {
namespace vision {

constexpr int WIDTH = 1152, FFN = 4352, PAIRS = 8, PAIR_PANELS = 9, PICTURE_TILES = 16;       // FFN: 4304, and 48 columns of zeros
// Queries [pair][tile]: codes 2 x 512 + 128, scales 3 x 64
constexpr int kQueryScales = 1152, kQueries = kQueryScales + 192;
// A record: two heads' keys and their last eight columns, values, the values' scales
constexpr int kHeadKeys = 1152, kLastKeys = 2 * kHeadKeys, kValues = kLastKeys + 384, kValueScales = kValues + 18 * 256;
constexpr int kRecord = kValueScales + 64, kRecords = PICTURE_TILES / 2 * kRecord;

template <int TILES_, int GROUPS_, int RING_, int EXTRA_, uint32_t LEAVE_>
struct Shape : WideDefaults {
    static constexpr int TILES = TILES_, GROUPS = GROUPS_, WARPS = 2 * GROUPS, K = WIDTH, STAGES = K / kStageK;
    static constexpr int RING = RING_, AHEAD = RING, EXTRA = EXTRA_, LOOK = TILES > 2 ? 2 : 1;
    static constexpr uint32_t LEAVE = LEAVE_;
};
// y = sum / rms x gain + more, for tiles from `first` on: a warp's panels
template <class Ring, int M, int PAIRS>
FUSED_FN void normed(float (&y)[M * PAIRS][2][4], const float (&sum)[M][PAIRS][2][4], const Ring& ring, uint32_t first, float gain,
                     const uint32_t (&more)[PAIRS][4]) {
    const uint32_t q = (threadIdx.x & 31) >> 2;
    in_panels(y, sum);
#pragma unroll
    for (int m = 0; m < M; ++m)
        FUSED_FOR_HALVES(h) {
            const float norm = row_norm_in(ring.extra() + ((first + m) * 16 + q + 8 * h) * 2) * gain;
#pragma unroll
            for (int i = 0; i < PAIRS * 4; ++i) {
                float& x = y[PAIRS * m + i / 4][h][i % 4];
                x = fmaf(x, norm, as_float(more[i / 4][i % 4]));
            }
        }
}
template <int N> FUSED_FN void all_true(bool (&x)[N]) {
#pragma unroll
    for (int i = 0; i < N; ++i) x[i] = true;
}
template <int T> FUSED_FN void fill(float (&x)[T][2], float by) {
#pragma unroll
    for (int i = 0; i < 2 * T; ++i) x[i / 2][i % 2] = by;
}

// ── Queries, keys and values: one product of 3 x 1152 columns ───────────────────────
using Qkv = Shape<8, 3, 4, 256, 7>;
FUSED_KERNEL(vision_qkv, 192,
             const char* input, const char* weight, float query_gain, float key_gain, float value_gain, const char* input_squares,
             float eps, const char* constants, char* queries, char* records, char* clear_sums_of, uint32_t first_tile,
             uint32_t tiles, uint32_t all_tiles) {
    constexpr int ALL_GROUPS = 3 * WIDTH / 32, M = Qkv::TILES, PANELS = WIDTH / 16;
    using R = Ring<Qkv, StripSource<ALL_GROUPS>>;
    const R ring(strip_of<Qkv, ALL_GROUPS>(input, weight, all_tiles, 0, first_tile, tiles));
    const uint32_t warp = threadIdx.x >> 5, q = (threadIdx.x & 31) >> 2, j = threadIdx.x & 3;
    const uint32_t panel = ring.source.group0 * 2 + warp, tile0 = ring.source.tile0;
    ring.prepare();
    uint32_t more[1][4];
    load_uncached(more[0], constants + panel * 64, j * 16);
    FUSED_KEEP_LOADS_ABOVE();
    wait_for_predecessor();
    ring.start();
    clear_squares(clear_sums_of, first_tile, tiles);
    { const RowNorms<R> norms(input_squares + tile0 * 128); norms.keep(ring, WIDTH, eps); }
    float sum[M][1][2][4], y[M][2][4], one[M][2];
    clear_sums(sum);
    Worker<R> w(ring, 0, warp >> 1, warp & 1);
    w.multiply_half(sum, Qkv::STAGES);
    w.look();
    barrier_wait(ring.extra_there(), 0);
    const uint32_t kind = panel / PANELS, within = panel % PANELS, pair = within / PAIR_PANELS, part = within % PAIR_PANELS;
    const uint32_t head = part >> 2, block = part & 3;
    const bool key = kind == 1, last = part == 8;             // last: the last eight columns of both heads
    normed(y, sum, ring, 0, (kind == 0 ? query_gain : key ? key_gain : value_gain) * (1.f / kNormUnit), more);
    const auto record_of = [&](uint32_t tile) {
        return records + static_cast<uint64_t>(((tile / PICTURE_TILES) * PAIRS + pair) * 8 + tile % PICTURE_TILES / 2) * kRecord;
    };
    if (kind == 2) {
#pragma unroll
        for (int p = 0; p < M / 2; ++p) {
            float v[2][2][4];
#pragma unroll
            for (int i = 0; i < 16; ++i) v[i / 8][i / 4 % 2][i % 4] = y[2 * p + i / 8][i / 4 % 2][i % 4];
            store_values(v, record_of(tile0 + 2 * p) + kValues, kValueScales - kValues, part);
        }
        return;
    }
    fill(one, 1.f);
    const LanePlace rows = LanePlace::input(), columns = LanePlace::weight();
    const uint32_t last_code = key ? q * 16 + (j & 1) * 8 + (j >> 1) * 4 : q * 8 + (j >> 1) * 64 + (j & 1) * 4;
    store_blocks(y, one, [&](int m) {
        const uint32_t tile = tile0 + m, second = tile & 1;
        char* a = queries + static_cast<uint64_t>(pair * all_tiles + tile) * kQueries;
        char* b = record_of(tile) + head * kHeadKeys;
        const uint32_t a_codes = last ? 1024 : head * 512 + (block >> 1) * 256 + (block & 1) * 8;
        const uint32_t b_codes = last ? second * 128 : second * 512 + (block & 1) * 32 + (block >> 1) * 4;
        return BlockPlace(key ? b + b_codes : a + a_codes,
                          key ? b + (last ? 256 : 1024) + second * 8 + block : a + kQueryScales + head * 64 + block);
    }, [&](int) { return true; },
       LanePlace{last ? last_code : key ? columns.codes : rows.codes, key ? columns.scale : rows.scale});
}

// ── Attention within a picture ──────────────────────────────────────────────────────
// A pair of heads and 32 query rows a block; a warp has one head and 16 rows and holds the scores of all 256 keys: a row's
// largest is known before the first power is taken, and one scale does for all of its probabilities (0 .. 255 of the largest).
struct Attention {
    static constexpr int QUERIES_AT = 64, RECORDS_AT = 2816, SWAP_AT = RECORDS_AT + kRecords, SHARED_BYTES = SWAP_AT + 1024;
};
FUSED_KERNEL(vision_attention, 128,
             const char* queries, const char* records, float scale, float gain, char* output, char* clear_sums_of,
             uint32_t first_tile, uint32_t tiles, uint32_t all_tiles) {
    using A = Attention;
    const uint32_t shared = shared_address(stages), warp = threadIdx.x >> 5, lane = threadIdx.x & 31, q = lane >> 2, j = lane & 3;
    const uint32_t head = warp & 1, row_tile = warp >> 1, pair = blockIdx.x % PAIRS, tile0 = first_tile + blockIdx.x / PAIRS * 2;
    const uint32_t queries_there = shared, records_there = shared + 8;
    if (threadIdx.x == 0) {
        barrier_init(queries_there, 1);
        barrier_init(records_there, 1);
        barrier_init_fence();
    }
    block_barrier();
    wait_for_predecessor();
    if (threadIdx.x == 0) {
        barrier_expect(queries_there, 2 * kQueries);
        copy_in(shared + A::QUERIES_AT, queries + static_cast<uint64_t>(pair * all_tiles + tile0) * kQueries, 2 * kQueries,
                queries_there);
        barrier_expect(records_there, kRecords);
        const char* from = records + static_cast<uint64_t>(tile0 / PICTURE_TILES * PAIRS + pair) * kRecords;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            copy_in(shared + A::RECORDS_AT + i * (kRecords / 4), from + i * (kRecords / 4), kRecords / 4, records_there);
    }
    clear_squares(clear_sums_of, first_tile, tiles);
    barrier_wait(queries_there, 0);
    uint32_t a[2][4], a_scale[2];                             // the first 64 columns, and the last eight with zeros behind them
    const uint32_t mine = shared + A::QUERIES_AT + row_tile * kQueries, row = ((lane & 1) << 3) + q;
    load_matrices(a[0], mine + head * 512 + lane * 16);
    a_scale[0] = load_shared_word(mine + kQueryScales + head * 64 + row * 4);
    a_scale[1] = load_shared_word(mine + kQueryScales + 128 + row * 4);
    FUSED_FOR_HALVES(h) {
        a[1][h] = j == head ? load_shared_word(mine + 1024 + (q + 8 * h) * 8 + (j & 1) * 4) : 0u;      // (not the other head's)
        a[1][2 + h] = 0u;
    }
    barrier_wait(records_there, 0);
    let_successor_start();
    float s[32][4], best[2], total[2] = {0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 128; ++i) s[i / 4][i % 4] = 0.f;
#pragma unroll
    for (int r = 0; r < 8; ++r)
#pragma unroll
        for (int k = 0; k < 2; ++k)
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const uint32_t from = shared + A::RECORDS_AT + r * kRecord + (k ? kLastKeys : head * kHeadKeys);
                uint32_t b[4], b_scale[2];
                if (k) {
                    uint32_t two[2];
                    load_shared_words(two, from + p * 128 + q * 16 + (j & 1) * 8);
                    b[0] = two[0]; b[2] = two[1]; b[1] = b[3] = 0u;
                } else {
                    load_shared_words(b, from + p * 512 + lane * 16);
                }
                load_shared_words(b_scale, from + (k ? 256 : 1024) + q * 16 + p * 8);
                mma_nvfp4(s[4 * r + 2 * p], a[k], b, a_scale[k], b_scale[0], uint16_t(0));
                mma_nvfp4(s[4 * r + 2 * p + 1], a[k], b + 2, a_scale[k], b_scale[1], uint16_t(0));
            }
    FUSED_FOR_HALVES(h) {
        best[h] = s[0][2 * h];
#pragma unroll
        for (int i = 1; i < 64; ++i) best[h] = fmaxf(best[h], s[i / 2][2 * h + i % 2]);
    }
#pragma unroll
    for (int o = 1; o < 4; o *= 2) FUSED_FOR_HALVES(h) best[h] = fmaxf(best[h], lane_xor(best[h], o));
    float out[9][4], units[5];                                // units: what the values' scales add up to, for the bias of the sums
#pragma unroll
    for (int i = 0; i < 36; ++i) out[i / 4][i % 4] = 0.f;
#pragma unroll
    for (int i = 0; i < 5; ++i) units[i] = 0.f;
    const float less[2] = {-best[0] * scale, -best[1] * scale};
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        uint32_t code[4];
        FUSED_FOR_HALVES(h)
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                float x[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    x[i] = exp2_approx(fmaf(s[4 * r + 2 * c + i / 2][2 * h + i % 2], scale, less[h]));
                    total[h] += x[i];
                }
                code[2 * c + h] = to_uint8(x);
            }
        const uint32_t record = shared + A::RECORDS_AT + r * kRecord;
        float u[5];
#pragma unroll
        for (int p = 0; p < 5; ++p) {
            u[p] = load_shared(record + kValueScales + (p < 4 ? head * 4 + p : 8) * 4);
            units[p] += u[p];
        }
#pragma unroll
        for (int d = 0; d < 9; ++d) {
            uint32_t b[2], t[4];
            load_shared_words(b, record + kValues + (d < 8 ? head * 8 + d : 16 + head) * 256 + lane * 8);
            mma_uint8_int8_from(kRoundBits, t, code, b);      // the sum of whole numbers is then a float, but for kRound
#pragma unroll
            for (int i = 0; i < 4; ++i) out[d][i] = fmaf(as_float(t[i]), u[d / 2], out[d][i]);
        }
    }
#pragma unroll
    for (int o = 1; o < 4; o *= 2) FUSED_FOR_HALVES(h) total[h] += lane_xor(total[h], o);
    float y[5][2][4], one[5][2];
    fill(one, 1.f);
    FUSED_FOR_HALVES(h) {
        const float f = rcp_approx(total[h]) * (gain / 255.f);
#pragma unroll
        for (int i = 0; i < 18; ++i) y[i / 4][h][i % 4] = fmaf(units[i / 4], -kRound, out[i / 2][2 * h + i % 2]) * f;
    }
    // The last eight columns of the two heads are a panel: the first head's warp writes it
    const uint32_t swap = shared + A::SWAP_AT + row_tile * 512 + lane * 16;
    if (head == 1) store_shared4(swap, {y[4][0][0], y[4][0][1], y[4][1][0], y[4][1][1]});
    block_barrier();
    const float2 u = load_shared2(swap), v = load_shared2(swap + 8);
    y[4][0][2] = u.x; y[4][0][3] = u.y; y[4][1][2] = v.x; y[4][1][3] = v.y;
    store_blocks(y, one, [&](int p) {
        const uint32_t panel = pair * PAIR_PANELS + (p < 4 ? head * 4 + p : 8);
        return place_in_input(input_unit(output, all_tiles, panel >> 3, tile0 + row_tile), panel & 7);
    }, [&](int p) { return p < 4 || head == 0; });
}

// ── The attention's output product ──────────────────────────────────────────────────
using Output = Shape<4, 2, 8, RowSquares<16 * 4>::BYTES, 7>;
FUSED_KERNEL(vision_attention_output, 128,
             const char* input, const char* weight, float gain, const char* bias, char* residual, const char* scale, char* output,
             char* squares, uint32_t first_tile, uint32_t tiles, uint32_t all_tiles) {
    using R = Ring<Output, StripSource<WIDTH / 32>>;
    constexpr int M = Output::TILES;
    const R ring(strip_of<Output, WIDTH / 32>(input, weight, all_tiles, 0, first_tile, tiles));
    const uint32_t warp = threadIdx.x >> 5, panel = ring.source.group0 * 2 + warp, tile0 = ring.source.tile0;
    const RowSquares<M * 16> rows{computed_here(ring.extra())};
    rows.prepare();
    ring.prepare();
    FUSED_KEEP_LOADS_ABOVE();
    wait_for_predecessor();
    ring.start();
    bool real[M];
    all_true(real);
    const ResidualPanels<M, 1, true> panels([&](int m) { return uint2{panel, tile0 + m}; }, real, residual, scale, all_tiles, bias);
    float sum[M][1][2][4], y[M][2][4];
    clear_sums(sum);
    Worker<R> w(ring, 0, warp >> 1, warp & 1);
    w.multiply_half(sum, Output::STAGES);
    w.look();
    in_panels(y, sum);
    panels.add(y, gain, output, all_tiles, [&](int m, uint32_t row, float s) { rows.add(m * 16 + row, s); });
    rows.through(squares, [&](uint32_t r) { return tile0 * 16 + r; }, M * 16);
}

// ── FFN ─────────────────────────────────────────────────────────────────────────────
using Up = Shape<8, 4, 4, 256, 7>;
// gain and constants: halves of the product's (gelu_of_twice). clear_counts: those of the product behind this one.
FUSED_KERNEL(vision_ffn_up, 256,
             const char* input, const char* weight, float gain, const char* input_squares, float eps, const char* constants,
             float output_gain, char* output, char* clear_counts, uint32_t first_tile, uint32_t tiles, uint32_t all_tiles) {
    using R = Ring<Up, StripSource<FFN / 32>>;
    constexpr int M = Up::TILES;
    const R ring(strip_of<Up, FFN / 32>(input, weight, all_tiles, 0, first_tile, tiles));
    const uint32_t warp = threadIdx.x >> 5, panel = ring.source.group0 * 2 + (warp & ~1u), first = (warp & 1) * (M / 2);
    const uint32_t tile0 = ring.source.tile0;
    ring.prepare();
    uint32_t more[2][4];
    FUSED_FOR_HALVES(p) load_uncached(more[p], constants + (panel + p) * 64, (threadIdx.x & 3) * 16);
    FUSED_KEEP_LOADS_ABOVE();
    wait_for_predecessor();
    ring.start();
    if (blockIdx.x == 0) store<uint4>(clear_counts, threadIdx.x * 16, uint4{0, 0, 0, 0});
    { const RowNorms<R> norms(input_squares + tile0 * 128); norms.keep(ring, WIDTH, eps); }
    float sum[M / 2][2][2][4], y[M][2][4], factor[M][2];
    clear_sums(sum);
    Worker<R> w(ring, first, warp >> 1);
    w.template multiply<M / 2, 1>(sum, Up::STAGES);
    w.look();
    barrier_wait(ring.extra_there(), 0);
    normed(y, sum, ring, first, gain * (1.f / kNormUnit), more);
#pragma unroll
    for (int i = 0; i < M * 8; ++i) y[i / 8][i / 4 % 2][i % 4] = gelu_of_twice(y[i / 8][i / 4 % 2][i % 4]);
    fill(factor, output_gain);
    store_blocks(y, factor, [&](int m) {
        return place_in_input(input_unit(output, all_tiles, panel >> 3, tile0 + first + m / 2), (panel & 7) + m % 2);
    }, [&](int) { return true; });
}

// K in PARTS; every part finishes the tiles dealt to it: its own sums, which never leave it, then those of the parts behind it in
// turn
struct Down : Shape<8, 4, 4, RowSquares<8 / 4 * 16>::BYTES, 3> {
    static constexpr int PARTS = 4, K = FFN, STAGES = K / kStageK;
};
// parts [part][panel][tile][256 B]; counts [band of tiles][panel]
FUSED_KERNEL(vision_ffn_down, 256,
             const char* input, const char* weight, float gain, const char* bias, char* parts, char* counts, char* residual,
             const char* scale, char* output, char* squares, uint32_t first_tile, uint32_t all_tiles) {
    constexpr int M = Down::TILES, P = Down::PARTS, MINE = M / P;
    constexpr int STRIPS = WIDTH / 32 / Down::GROUPS, PANELS = WIDTH / 16, UNIT = 256;
    using R = Ring<Down, StripSource<WIDTH / 32>>;
    const uint32_t part = blockIdx.x % P, cell = blockIdx.x / P, band = cell / STRIPS, first = part * Down::STAGES / P;
    const R ring({input, weight, all_tiles, first_tile + band * M, M, cell % STRIPS * Down::GROUPS, first,
                  (part + 1) * Down::STAGES / P - first});
    const uint32_t warp = threadIdx.x >> 5, panel = ring.source.group0 * 2 + warp, tile0 = ring.source.tile0;
    const RowSquares<MINE * 16> rows{computed_here(ring.extra())};
    rows.prepare();
    ring.prepare();
    FUSED_KEEP_LOADS_ABOVE();
    wait_for_predecessor();
    ring.start();
    bool real[MINE];
    all_true(real);
    const uint32_t mine = tile0 + part * MINE;
    const ResidualPanels<MINE, 1, true> panels([&](int t) { return uint2{panel, mine + t}; }, real, residual, scale, all_tiles,
                                               bias);
    float sum[M][1][2][4], y[MINE][2][4];
    clear_sums(sum);
    Worker<R> w(ring, 0, warp >> 1, warp & 1);
    w.multiply_half(sum, ring.source.count);
    w.look();
    const uint64_t a_part = static_cast<uint64_t>(all_tiles * PANELS) * UNIT;
    char* const at = parts + static_cast<uint64_t>(panel * all_tiles + tile0) * UNIT + (threadIdx.x & 31) * 8;
    float x[M][8], own[MINE][8];
#pragma unroll
    for (int i = 0; i < M * 8; ++i) x[i / 8][i % 8] = sum[i / 8][0][i % 4 / 2][i % 8 / 4 * 2 + i % 2];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        uint32_t v[2];
        pack_sevens(v, x[m]);
        store_if(uint32_t(m / MINE) != part, at + part * a_part + m * UNIT, uint2{v[0], v[1]});
    }
#pragma unroll
    for (int i = 0; i < MINE * 8; ++i) {
        float& o = own[i / 8][i % 8];
        o = x[i / 8][i % 8];
#pragma unroll
        for (int p = 1; p < P; ++p) o = part == uint32_t(p) ? x[p * MINE + i / 8][i % 8] : o;
    }
    meet_the_others(counts + (band * PANELS + panel) * 4, P);
    uint32_t v[MINE][P - 1][2];
#pragma unroll
    for (int p = 0; p < P - 1; ++p)
#pragma unroll
        for (int t = 0; t < MINE; ++t) load_written(v[t][p], at + (part + 1 + p) % P * a_part + (part * MINE + t) * UNIT);
#pragma unroll
    for (int p = 0; p < P - 1; ++p)
#pragma unroll
        for (int t = 0; t < MINE; ++t) add_sevens(own[t], v[t][p]);
#pragma unroll
    for (int i = 0; i < MINE * 8; ++i) y[i / 8][i / 4 % 2][i % 4] = own[i / 8][i % 8];
    panels.add(y, gain, output, all_tiles, [&](int t, uint32_t row, float s) { rows.add(t * 16 + row, s); });
    rows.through(squares, [&](uint32_t r) { return mine * 16 + r; }, MINE * 16);
}

// ── Pictures ────────────────────────────────────────────────────────────────────────
// 14 x 14 x 3 bytes a patch, K a row of 42 filled up to 48: 672. Pixels less 128 are whole numbers of 8 bits; a weight is one of
// 16 in two halves. So the product is exact, and the number a patch's columns start from (position, bias, the half a pixel is
// off) is a table.
constexpr int PATCH_K = 672, PATCH_STEPS = PATCH_K / 32, SIDE = 224, LINE = SIDE * 3;
// pictures [picture][224][224][3] -> [16 patches][32 of K][lane][16 B]. Nothing is in the sums of squares yet of the rows that go
// into the tower (tiles) and into the language model (prefix_tiles).
FUSED_KERNEL(vision_pictures, 256,
             const uint8_t* pictures, char* output, uint32_t tiles, char* clear_sums_of, char* clear_prefix_sums,
             uint32_t prefix_tiles) {
    let_successor_start();
    wait_for_predecessor();
    clear_squares(clear_sums_of, 0, tiles);
    clear_squares(clear_prefix_sums, 0, prefix_tiles);
    const uint32_t at = blockIdx.x * 256 + threadIdx.x, q = (at & 31) >> 2, j = at & 3;
    const uint32_t step = (at >> 5) % PATCH_STEPS, tile = (at >> 5) / PATCH_STEPS;             // a tile: a line of 16 patches
    if (tile >= tiles) return;
    const uint8_t* line = pictures + static_cast<uint64_t>(tile) * 14 * LINE;
    uint32_t w[4];
#pragma unroll
    for (int c = 0; c < 2; ++c)
        FUSED_FOR_HALVES(h) {
            const uint32_t k = step * 32 + 16 * c + 4 * j, x = k % 48;
            const uint16_t* from = reinterpret_cast<const uint16_t*>(line + k / 48 * LINE + (q + 8 * h) * 42 + x);
            const uint32_t low = x < 42 ? from[0] : 0x8080u, high = x + 2 < 42 ? from[1] : 0x8080u;
            w[2 * c + h] = (low | high << 16) ^ 0x80808080u;
        }
    store<uint4>(output, static_cast<uint64_t>(at) * 16, uint4{w[0], w[1], w[2], w[3]});
}
// A block: 32 columns of eight tiles, a tile a warp. weight [32 columns][8 columns][32 of K][upper, lower half][lane][8 B]
constexpr int PATCH_WEIGHT = 4 * PATCH_STEPS * 2 * 256;
FUSED_KERNEL(vision_patches, 256,
             const char* input, const char* weight, const char* column_scales, const char* table, char* residual, const char* scale,
             char* output, char* squares, uint32_t all_tiles) {
    constexpr int WEIGHT_AT = 128, SQUARES_AT = WEIGHT_AT + PATCH_WEIGHT;
    let_successor_start();
    const uint32_t shared = shared_address(stages), warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint32_t group = blockIdx.x % (WIDTH / 32), tile0 = blockIdx.x / (WIDTH / 32) * 8, tile = tile0 + warp;
    const RowSquares<128> rows{computed_here(shared + SQUARES_AT)};
    rows.prepare();
    if (threadIdx.x == 0) {
        barrier_init(shared, 1);
        barrier_init_fence();
        barrier_expect(shared, PATCH_WEIGHT);
        const char* from = weight + static_cast<uint64_t>(group) * PATCH_WEIGHT;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            copy_in(shared + WEIGHT_AT + i * (PATCH_WEIGHT / 4), from + i * (PATCH_WEIGHT / 4), PATCH_WEIGHT / 4, shared);
    }
    block_barrier();
    uint32_t by[2][4];
    FUSED_FOR_HALVES(p) load_uncached(by[p], column_scales + (group * 2 + p) * 64, (lane & 3) * 16);
    FUSED_KEEP_LOADS_ABOVE();
    wait_for_predecessor();
    const bool real[2] = {true, true};
    const ResidualPanels<2, 2, false, Start::kTable> panels([&](int p) { return uint2{group * 2 + p, tile}; }, real, residual,
                                                            scale, all_tiles, nullptr, table);
    uint32_t a[PATCH_STEPS][4], sum[4][2][4];                 // sum [8 columns][upper, lower half]
#pragma unroll
    for (int k = 0; k < PATCH_STEPS; ++k)
        load_written(a[k], input + static_cast<uint64_t>(tile * PATCH_STEPS + k) * 512 + lane * 16);
    barrier_wait(shared, 0);
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int k = 0; k < PATCH_STEPS; ++k) {
            uint32_t b[2];
            load_shared_words(b, shared + WEIGHT_AT + ((i / 2 * PATCH_STEPS + k) * 2 + i % 2) * 256 + lane * 8);
            if (k == 0) mma_int8_from(0u, sum[i / 2][i % 2], a[k], b); else mma_int8(sum[i / 2][i % 2], a[k], b);
        }
    float y[2][2][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int n = i / 8 * 2 + i % 4 / 2, c = i / 4 % 2 * 2 + i % 2;
        const float upper = static_cast<float>(static_cast<int32_t>(sum[n][0][c]));
        const float lower = static_cast<float>(static_cast<int32_t>(sum[n][1][c]));
        y[i / 8][i / 4 % 2][i % 4] = fmaf(upper, 256.f, lower) * as_float(by[i / 8][i % 4]);
    }
    panels.add(y, 1.f, output, all_tiles, [&](int, uint32_t row, float s) { rows.add(warp * 16 + row, s); });
    rows.through(squares, [&](uint32_t r) { return tile0 * 16 + r; }, 128);
}

// ── The end: the last norm and the projection, into the first rows of the language model ──
constexpr int PREFIX_WIDTH = 2048;
// Both ends project exactly the same packed rows. When only 256 rows survive, four tiles per block keep the grid at 128 CTAs.
template <class End>
FUSED_FN void tower_end(const char* input, const char* weight, float gain, const char* input_squares, float eps, const char* constants,
                        char* residual, const char* scale, char* output, char* squares, uint32_t tiles, uint32_t all_tiles,
                        uint32_t output_tiles) {
    constexpr int M = End::TILES;
    using R = Ring<End, StripSource<PREFIX_WIDTH / 32>>;
    let_successor_start();
    const R ring(strip_of<End, PREFIX_WIDTH / 32>(input, weight, all_tiles, 0, 0, tiles));
    const uint32_t warp = threadIdx.x >> 5, panel = ring.source.group0 * 2 + warp, tile0 = ring.source.tile0;
    const RowSquares<M * 16> rows{computed_here(ring.extra() + 256)};
    rows.prepare();
    ring.prepare();
    uint32_t more[1][4];
    load_uncached(more[0], constants + panel * 64, (threadIdx.x & 3) * 16);
    FUSED_KEEP_LOADS_ABOVE();
    wait_for_predecessor();
    ring.start();
    { const RowNorms<R, M * 16> norms(input_squares + tile0 * 128); norms.keep(ring, WIDTH, eps); }
    bool real[M];
    all_true(real);
    const ResidualPanels<M, 1, false, Start::kNothing> panels([&](int m) { return uint2{panel, tile0 + m}; }, real, residual, scale,
                                                              output_tiles);
    float sum[M][1][2][4], y[M][2][4];
    clear_sums(sum);
    Worker<R> w(ring, 0, warp >> 1, warp & 1);
    w.multiply_half(sum, End::STAGES);
    w.look();
    barrier_wait(ring.extra_there(), 0);
    normed(y, sum, ring, 0, gain * (1.f / kNormUnit), more);
    panels.add(y, 1.f, output, output_tiles, [&](int m, uint32_t row, float s) { rows.add(m * 16 + row, s); });
    rows.through(squares, [&](uint32_t r) { return tile0 * 16 + r; }, M * 16);
}
FUSED_KERNEL(vision_end, 128,
             const char* input, const char* weight, float gain, const char* input_squares, float eps, const char* constants,
             char* residual, const char* scale, char* output, char* squares, uint32_t tiles, uint32_t all_tiles,
             uint32_t output_tiles) {
    tower_end<Shape<8, 2, 6, 256 + RowSquares<128>::BYTES, 0>>(input, weight, gain, input_squares, eps, constants, residual, scale,
                                                               output, squares, tiles, all_tiles, output_tiles);
}
FUSED_KERNEL(lite_vision_end, 128,
             const char* input, const char* weight, float gain, const char* input_squares, float eps, const char* constants,
             char* residual, const char* scale, char* output, char* squares, uint32_t tiles, uint32_t all_tiles,
             uint32_t output_tiles) {
    tower_end<Shape<4, 2, 6, 256 + RowSquares<64>::BYTES, 0>>(input, weight, gain, input_squares, eps, constants, residual, scale,
                                                              output, squares, tiles, all_tiles, output_tiles);
}

}  // namespace vision
}  // namespace pi05
}  // namespace fused
}  // namespace flash_rt
