// pi0.5's vision tower (SigLIP So400m: 27 layers, 256 patches a picture, 1152 wide, 16 heads of 72, FFN 4304) and its projection to the
// language model, for sm_89: two pictures, 512 rows. Every launch has a block for each of the 128 multiprocessors.
//
// 72 columns (O), 136 (FFN up) or 144 (FFN down) go to a block, so that all have the same to do; the FFN is filled up to 4352. The order of
// the outputs: a block's columns are its pieces of 64 of the next operand and then its eighth of a tail (put_tiled).
#include "pi05_sm89_attention.cuh"
#include "pi05_sm89_tiles.cuh"

namespace flash_rt {
namespace pi05_fused {
namespace sm89 {
namespace vision {

constexpr int PATCHES = 256, ROWS = 512, WIDTH = 1152, HEADS = 16, HEAD = 72, FFN = 4352, ACROSS = WIDTH / 8;
struct PatchEmbed : TileDefaults {
    static constexpr int ROW_WARPS = 4, CELLS = 9, STAGES = 20, BOX_ROWS = 4;
};
struct Qkv : TileDefaults {
    static constexpr int ROW_WARPS = 4, COLUMN_WARPS = 3, CELLS = 9, STAGES = WIDTH / 64;
};
struct AttentionOutput : TileDefaults {
    static constexpr int ROW_WARPS = 4, CELLS = 9, STAGES = WIDTH / 64, BOX_ROWS = 4;
};
struct FfnUp : TileDefaults {
    static constexpr int ROW_WARPS = 8, CELLS = 17, STAGES = WIDTH / 64;
};
struct FfnDown : TileDefaults {
    static constexpr int ROW_WARPS = 8, CELLS = 18, STAGES = FFN / 64 / 4, BOX_ROWS = 2;
};  // a quarter of K
struct Project : TileDefaults {
    static constexpr int ROW_WARPS = 4, COLUMN_WARPS = 2, CELLS = 8, STAGES = WIDTH / 64;
};

// Pictures, bytes [picture][224][224][3] -> patches of 14 x 14, pixel - 128, twice: INT8 [2][64 of 588][patch][64]
FUSED_KERNEL(vision_patches, 256, const uint8_t* pictures, char* output) {
    constexpr uint32_t kPieces = 10 * ROWS * 4;  // of 16 bytes
    FUSED_ROLLED
    for (uint32_t n = blockIdx.x * 256 + threadIdx.x; n < kPieces; n += gridDim.x * 256) {
        const uint32_t row = n / 4 % ROWS, first = n / 4 / ROWS * 64 + n % 4 * 16, patch = row % PATCHES;
        const uint8_t* from = pictures + ((row / PATCHES * 224 + patch / 16 * 14) * 224 + patch % 16 * 14) * 3;
        uint32_t w[4] = {0u, 0u, 0u, 0u};
        each<16>([&](auto i) {
            const uint32_t k = first + i;
            if (k < 588u) w[i / 4] |= (uint32_t(from[k / 42 * 672 + k % 42]) ^ 128u) << (8 * (i % 4));
        });
        const uint4 x = {w[0], w[1], w[2], w[3]};
        store(output, n * 16ull, x);
        store(output, (n + kPieces) * 16ull, x);
    }
}

// residual (or the patches' positions) + the product + bias, the next operand and the rows' sums. A block has 72 columns
template <class Shape>
FUSED_FN void add_to_residual(const char* input, const char* input_scale, const char* weight, const char* ahead, uint32_t ahead_lines,
                              const float* weight_scale, const float* bias, const char* was, char* residual, const float* next_norm_weight,
                              char* output, float* output_scale, char* tails, uint32_t tag, char* output_stats, char* clear_stats) {
    using P = TileProduct<Shape>;
    P p;
    const uint32_t part = blockIdx.x % 16, row0 = blockIdx.x / 16 * P::ROWS, row_cell = row0 / 16 + p.warp;
    p.run(input + row0 * 64, input_scale + row0 * 4, ROWS,
          {weight + static_cast<uint64_t>(part) * (P::COLUMNS * Shape::STAGES * 64), ahead, ahead_lines}, [&] {
              p.bring_constants(0, weight_scale + part * 72);
              p.bring_constants(1, bias + part * 72);
              p.bring_constants(2, next_norm_weight + part * 72);
              p.bring_box(was + cell_at(row0 / 16, part * 9, ACROSS, 0), ACROSS * 256);
          });
    each<9>([&](auto c) {
        const float2 w = p.constant(0, c), b = p.constant(1, c);
        each<4>([&](auto i) { p.sum[c][i] = fmaf(p.sum[c][i], i % 2 ? w.y : w.x, i % 2 ? b.y : b.x); });
    });
    to_tiled_residual<WIDTH>(
        p.sum, p.lane, row_cell, part, [&](auto c) { return p.box(p.warp, c); }, [&](auto c) { return p.constant(2, c); }, residual,
        {output, output_scale, ROWS}, {tails, tag, ROWS}, {output_stats, clear_stats});
}
FUSED_KERNEL(vision_patch_embed, 128, const char* input, const char* input_scale, const char* weight, const char* ahead, uint32_t ahead_lines,
             const float* weight_scale, const float* bias, const char* position, char* residual, const float* next_norm_weight, char* output,
             float* output_scale, char* tails, uint32_t tag, char* output_stats, char* clear_stats) {
    add_to_residual<PatchEmbed>(input, input_scale, weight, ahead, ahead_lines, weight_scale, bias, position, residual, next_norm_weight, output,
                                output_scale, tails, tag, output_stats, clear_stats);
}
FUSED_KERNEL(vision_attention_output, 128, const char* input, const char* input_scale, const char* weight, const char* ahead, uint32_t ahead_lines,
             const float* weight_scale, const float* bias, char* residual, const float* next_norm_weight, char* output, float* output_scale,
             char* tails, uint32_t tag, char* output_stats, char* clear_stats) {
    add_to_residual<AttentionOutput>(input, input_scale, weight, ahead, ahead_lines, weight_scale, bias, residual, residual, next_norm_weight, output,
                                     output_scale, tails, tag, output_stats, clear_stats);
}

// LayerNorm behind a product: constants weight_scale, weight_scale x (W w), weight_scale x (W t) + b (w, t: the norm's weight and bias)
struct Norms {
    RowNorm of[2];
    FUSED_FN Norms(const char* stats, uint32_t row, float eps) {
        each<2>([&](auto h) { of[h] = row_norm(row_sums(stats, row + 8 * h), WIDTH, eps); });
    }
    template <class P> FUSED_FN void apply(P& p) const {
        each<P::C>([&](auto c) {
            const uint32_t cell = p.first_cell + c;
            const float2 w = p.constant(0, cell), c1 = p.constant(1, cell), c2 = p.constant(2, cell);
            each<4>([&](auto i) {
                constexpr int h = i / 2;
                float& s = p.sum[c][i];
                s = fmaf(s * (i % 2 ? w.y : w.x), of[h].scale, fmaf(-of[h].mean, i % 2 ? c1.y : c1.x, i % 2 ? c2.y : c2.x));
            });
        });
    }
};
// Queries, keys and values: INT8 with a scale per 16 rows and head. Queries, keys [head of both][row][72 and 8 zeros]; values [head][column][row],
// the rows of each 16 in the order 2 j, 2 j + 8, 2 j + 1, 2 j + 9; scales [head of the three][16 rows]
FUSED_KERNEL(vision_qkv, 384, const char* input, const char* input_scale, const char* weight, const char* ahead, uint32_t ahead_lines,
             const float* weight_scale, const float* norm_c1, const float* norm_c2, const char* input_stats, float eps, char* output, char* values,
             float* scales) {
    using P = TileProduct<Qkv>;
    P p;
    const uint32_t tile = blockIdx.x % 16, row0 = blockIdx.x / 16 * P::ROWS, row = row0 + p.row_cell * 16, q = p.lane >> 2, two = (p.lane & 3) << 1,
                   head = tile * 3 + p.warp % 3;
    const Norms norms(input_stats, row + q, eps);
    p.run(input + row0 * 64, input_scale + row0 * 4, ROWS, {weight + static_cast<uint64_t>(tile) * (P::COLUMNS * WIDTH), ahead, ahead_lines}, [&] {
        p.bring_constants(0, weight_scale + tile * P::COLUMNS);
        p.bring_constants(1, norm_c1 + tile * P::COLUMNS);
        p.bring_constants(2, norm_c2 + tile * P::COLUMNS);
    });
    block_barrier();
    norms.apply(p);
    float m = 0.f;
    each<36>([&](auto i) { m = fmaxf(m, fabsf(p.sum[i / 4][i % 4])); });
    each<5>([&](auto i) { m = fmaxf(m, lane_xor(m, 1 << i)); });
    const Quantizer z(m);
    const uint32_t box = p.shared + P::SLOTS_AT + p.warp * 1280;
    const bool is_value = head >= uint32_t(2 * HEADS);
    if (is_value)
        each<18>([&](auto c) {
            store_shared(box + (c / 2 * 8 + two + c % 2) * 16 + 4 * (q >> 1) + 2 * (q & 1),
                         static_cast<uint16_t>(z.codes(p.sum[c / 2][c % 2], p.sum[c / 2][2 + c % 2])));
        });
    else {
        each<18>([&](auto i) {
            constexpr int c = i / 2, h = i % 2;
            store_shared(box + (q + 8 * h) * 80 + 8 * c + two, static_cast<uint16_t>(z.codes(p.sum[c][2 * h], p.sum[c][2 * h + 1])));
        });
        each<2>([&](auto h) { store_shared(box + (q + 8 * h) * 80 + 72 + two, uint16_t(0)); });
    }
    warp_barrier();
    FUSED_ROLLED
    for (uint32_t i = p.lane; i < (is_value ? 72u : 80u); i += 32)
        store(is_value ? values : output,
              is_value ? static_cast<uint64_t>((head - 2 * HEADS) * HEAD + i) * ROWS + row : static_cast<uint64_t>(head * ROWS + row) * 80 + i * 16,
              load_shared_words4(box + i * 16));
    if (p.lane == 0) scales[head * (ROWS / 16) + row / 16] = z.scale;
}

// A head's attention of 64 rows to all 256 of their picture. The keys come 64 at a time; the largest score so far is the softmax's reference
FUSED_KERNEL(vision_attention, 128, const char* query_key, const char* value, const float* scales, float query_scale, char* output,
             float* output_scale, char* tails, uint32_t tag) {
    constexpr int KEYS = 64, CHUNKS = PATCHES / KEYS, KEY_TAILS = KEYS * 64, VALUES = KEY_TAILS + KEYS * 16, CHUNK_BYTES = VALUES + HEAD * KEYS,
                  QUERY_AT = 256, CHUNKS_AT = QUERY_AT + 64 * 80;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, shared = shared_address(block_memory), head = blockIdx.x % HEADS,
                   picture = blockIdx.x / HEADS / 4, first_row = blockIdx.x / HEADS * 64, first_key = picture * PATCHES, row8 = lane & 7,
                   quarter = lane >> 3;
    const char *from_q = query_key + static_cast<uint64_t>(head * ROWS + first_row) * 80,
               *from_k = query_key + static_cast<uint64_t>((HEADS + head) * ROWS + first_key) * 80,
               *from_v = value + static_cast<uint64_t>(head * HEAD) * ROWS + first_key;
    if (tid < PATCHES / 16) {
        store_shared(shared + tid * 4, load<float>(scales + (HEADS + head) * (ROWS / 16) + first_key / 16 + tid));
        store_shared(shared + 64 + tid * 4, load<float>(scales + (2 * HEADS + head) * (ROWS / 16) + first_key / 16 + tid));
    }
    const float own = load<float>(scales + head * (ROWS / 16) + first_row / 16 + warp) * query_scale;
    rows_in<128, 64, 64>(shared + QUERY_AT, from_q, 80);
    if (tid < 64) copy16_in(shared + QUERY_AT + 4096 + tid * 16, from_q + tid * 80 + 64);
    each<CHUNKS>([&](auto i) {
        const uint32_t to = shared + CHUNKS_AT + i * CHUNK_BYTES;
        rows_in<128, 64, KEYS>(to, from_k + i * KEYS * 80, 80);
        if (tid < uint32_t(KEYS)) copy16_in(to + KEY_TAILS + tid * 16, from_k + (i * KEYS + tid) * 80 + 64);
        rows_in<128, 64, HEAD>(to + VALUES, from_v + i * KEYS, ROWS);
        copies_end();
    });
    uint32_t start[4], zero = computed_here(0u), query[3][4];
    each<4>([&](auto i) { start[i] = computed_here(kRoundBits); });
    float out[9][4], largest[2] = {kMinusInfinity, kMinusInfinity}, total[2] = {0.f, 0.f}, units[2] = {0.f, 0.f};
    each<36>([&](auto i) { out[i / 4][i % 4] = 0.f; });
    each<CHUNKS>([&](auto n) {
        copies_wait<CHUNKS - 1 - n>();
        block_barrier();
        const uint32_t at = shared + CHUNKS_AT + n * CHUNK_BYTES;
        const float4 by_key = load_shared4(shared + n * 16), by_value = load_shared4(shared + 64 + n * 16);
        if constexpr (n == 0) {
            each<2>([&](auto k) {
                load_matrices(query[k], shared + QUERY_AT + in_rows<64>(warp * 16 + row8 + ((quarter & 1) << 3), 2 * k + (quarter >> 1)));
            });
            load_two_matrices(query[2], shared + QUERY_AT + 4096 + (warp * 16 + row8 + ((quarter & 1) << 3)) * 16);
            query[2][2] = query[2][3] = zero;
        }
        const float of_key[4] = {by_key.x * own, by_key.y * own, by_key.z * own, by_key.w * own},
                    of_value[4] = {by_value.x, by_value.y, by_value.z, by_value.w},
                    widest = fmaxf(fmaxf(by_value.x, by_value.y), fmaxf(by_value.z, by_value.w)), to_code = rcp_approx(widest) * 255.f;
        float x[2][KEYS / 4], here[2], unit[2];
        uint32_t a[2][4];
        each<4>([&](auto g) {
            uint32_t b[3][4];
            each<2>([&](auto k) { load_matrices(b[k], at + in_rows<64>(g * 16 + row8 + ((quarter >> 1) << 3), 2 * k + (quarter & 1))); });
            load_two_matrices(b[2], at + KEY_TAILS + (g * 16 + row8 + ((quarter & 1) << 3)) * 16);
            each<2>([&](auto c) {
                uint32_t t[4];
                const uint32_t w[2] = {b[0][2 * c], b[0][2 * c + 1]}, last[2] = {b[2][c], zero};
                mma_int8(t, query[0], w, start);
                mma_int8(t, query[1], &b[1][2 * c]);
                mma_int8(t, query[2], last);
                each<4>([&](auto i) { x[i / 2][4 * g + 2 * c + i % 2] = fmaf(as_float(t[i]), of_key[g], -kRound * of_key[g]); });
            });
        });
        each<2>([&](auto h) {
            here[h] = x[h][0];
            each<KEYS / 4 - 1>([&](auto i) { here[h] = fmaxf(here[h], x[h][i + 1]); });
            here[h] = fmaxf(here[h], lane_xor(here[h], 1));
            here[h] = fmaxf(here[h], lane_xor(here[h], 2));
        });
        each<2>([&](auto h) {
            each<KEYS / 4>([&](auto i) { x[h][i] = exp2_approx(x[h][i] - here[h]); });
            each<4>([&](auto g) {
                const auto code = [&](auto i) { return bits(fmaf(x[h][4 * g + i], of_value[g] * to_code, code_rounding(4 * g + i))); };
                const uint32_t even = __byte_perm(code(Index<0>{}), code(Index<2>{}), 0x0051),
                               odd = __byte_perm(code(Index<1>{}), code(Index<3>{}), 0x0051);
                a[g / 2][2 * (g % 2) + h] = __byte_perm(even, odd, 0x5410);
            });
            const float m = fmaxf(largest[h], here[h]), shrink = exp2_approx(largest[h] - m), share = exp2_approx(here[h] - m);
            largest[h] = m;
            unit[h] = widest * (1.f / 255.f) * share;
            units[h] = fmaf(units[h], shrink, unit[h]);
            each<18>([&](auto i) {
                float& o = out[i / 2][2 * h + i % 2];
                o = o * shrink;
            });
            float sum = x[h][0] + x[h][1];
            each<KEYS / 8 - 1>([&](auto i) { sum = sum + (x[h][2 * i + 2] + x[h][2 * i + 3]); });
            total[h] = fmaf(total[h], shrink, sum * share);
        });
        each<5>([&](auto d) {
            uint32_t b[2][4];
            each<2>([&](auto k) {
                if constexpr (d < 4) load_matrices(b[k], at + VALUES + in_rows<64>(d * 16 + row8 + ((quarter >> 1) << 3), 2 * k + (quarter & 1)));
                else load_two_matrices(b[k], at + VALUES + in_rows<64>(d * 16 + row8, 2 * k + (quarter & 1)));
            });
            each<(d < 4) ? 2 : 1>([&](auto c) {
                uint32_t t[4];
                each<4>([&](auto i) { t[i] = start[i]; });
                each<2>([&](auto k) { mma_uint8_int8(t, a[k], &b[k][2 * c]); });
                each<4>([&](auto i) {
                    float& o = out[2 * d + c][i];
                    o = fmaf(as_float(t[i]), unit[i / 2], o);
                });
            });
        });
    });
    float inverse[2];
    each<2>([&](auto h) { inverse[h] = rcp_approx(sum_over_4_lanes(total[h])); });
    each<36>([&](auto i) {
        float& o = out[i / 4][i % 4];
        constexpr int h = i % 4 / 2;
        o = fmaf(units[h], -kRound, o) * inverse[h];
    });
    put_tiled<1>(out, lane, first_row / 16 + warp, head, HEADS, head / 8, head % 8, {output, output_scale, ROWS}, {tails, tag, ROWS});
}

// GELU of the FFN's first product: 136 columns a block
FUSED_KERNEL(vision_ffn_up, 256, const char* input, const char* input_scale, const char* weight, const char* ahead, uint32_t ahead_lines,
             const float* weight_scale, const float* norm_c1, const float* norm_c2, const char* input_stats, float eps, char* output,
             float* output_scale, char* tails, uint32_t tag) {
    using P = TileProduct<FfnUp>;
    P p;
    const uint32_t tile = blockIdx.x % 32, row0 = blockIdx.x / 32 * P::ROWS, row_cell = row0 / 16 + p.warp;
    const Norms norms(input_stats, row_cell * 16 + (p.lane >> 2), eps);
    p.run(input + row0 * 64, input_scale + row0 * 4, ROWS, {weight + static_cast<uint64_t>(tile) * (P::COLUMNS * WIDTH), ahead, ahead_lines}, [&] {
        p.bring_constants(0, weight_scale + tile * P::COLUMNS);
        p.bring_constants(1, norm_c1 + tile * P::COLUMNS);
        p.bring_constants(2, norm_c2 + tile * P::COLUMNS);
    });
    norms.apply(p);
    each<P::C * 4>([&](auto i) {
        float& s = p.sum[i / 4][i % 4];
        s = gelu(s);
    });
    put_tiled<2>(p.sum, p.lane, row_cell, tile * 2, 64, tile / 8, tile % 8, {output, output_scale, ROWS}, {tails, tag, ROWS});
}
// Its second one: a block has 144 columns of 128 rows and a quarter of K, gives the three others its sums, and finishes 32 rows. partials:
// [tile][quarter][16 rows][cell], whose words say which launch wrote them, as Tails do
FUSED_KERNEL(vision_ffn_down, 256, const char* input, const char* input_scale, const char* weight, const char* ahead, uint32_t ahead_lines,
             const float* weight_scale, const float* bias, char* residual, const float* next_norm_weight, char* output, float* output_scale,
             char* partials, char* tails, uint32_t tag, char* output_stats, char* clear_stats) {
    using P = TileProduct<FfnDown>;
    P p;
    const uint32_t tile = blockIdx.x % 8, row_tile = blockIdx.x / 8 % 4, quarter = blockIdx.x / 32, row0 = row_tile * P::ROWS, mine = quarter * 2,
                   first = quarter * FfnDown::STAGES;
    p.run(input + static_cast<uint64_t>(first * ROWS + row0) * 64, input_scale + (first * ROWS + row0) * 4, ROWS,
          {weight + static_cast<uint64_t>(tile * 4 + quarter) * (P::COLUMNS * FfnDown::STAGES * 64), ahead, ahead_lines}, [&] {
              p.bring_constants(0, weight_scale + tile * P::COLUMNS);
              p.bring_constants(1, bias + tile * P::COLUMNS);
              p.bring_constants(2, next_norm_weight + tile * P::COLUMNS);
              p.bring_box(residual + cell_at(row0 / 16 + mine, tile * P::C, ACROSS, 0), ACROSS * 256);
          });
    partials += static_cast<uint64_t>(row_tile * 8 + tile) * (4 * 8 * P::C * 256);
    const auto at = [&](uint32_t of, uint32_t row_cell, uint32_t cell) { return partials + ((of * 8 + row_cell) * P::C + cell) * 256 + p.lane * 8; };
    each<P::C>([&](auto c) {
        const float2 w = p.constant(0, c);
        const float* s = p.sum[c];
        store_word_pair_if(true, at(quarter, p.warp, c), to_fp16(s[0] * w.x, s[1] * w.y) & ~1u | (tag & 1),
                           to_fp16(s[2] * w.x, s[3] * w.y) & ~1u | (tag >> 1));
    });
    if (p.warp >= 4) return;
    const uint32_t row = mine + p.warp / 2, half = p.warp % 2, cell0 = half * 9;
    float v[9][4];
    uint2 x[4][9];
    uint32_t off;
    do {
        off = 0;
        each<36>([&](auto i) {
            uint2& y = x[i / 9][i % 9];
            y = look_at_two(at(i / 9, row, cell0 + i % 9));
            off |= (y.x ^ tag) | (y.y ^ (tag >> 1));
        });
    } while (off & 1u);
    each<9>([&](auto c) {
        const float2 b = p.constant(1, cell0 + c);
        each<4>([&](auto i) { v[c][i] = i % 2 ? b.y : b.x; });
        each<4>([&](auto k) {
            const float2 y = from_fp16(x[k][c].x & ~1u), z = from_fp16(x[k][c].y & ~1u);
            v[c][0] = v[c][0] + y.x;
            v[c][1] = v[c][1] + y.y;
            v[c][2] = v[c][2] + z.x;
            v[c][3] = v[c][3] + z.y;
        });
    });
    to_tiled_residual<WIDTH>(
        v, p.lane, row0 / 16 + row, tile * 2 + half, [&](auto c) { return p.box(p.warp / 2, cell0 + c); },
        [&](auto c) { return p.constant(2, cell0 + c); }, residual, {output, output_scale, ROWS}, {tails, tag, ROWS}, {output_stats, clear_stats});
}

// The last norm and the projection: rows of the language model, FP16 [row][2048]
FUSED_KERNEL(vision_project, 256, const char* input, const char* input_scale, const char* weight, const char* ahead, uint32_t ahead_lines,
             const float* weight_scale, const float* norm_c1, const float* norm_c2, const char* input_stats, float eps, char* output) {
    using P = TileProduct<Project>;
    P p;
    const uint32_t tile = blockIdx.x % 16, row0 = blockIdx.x / 16 * P::ROWS, row = row0 + p.row_cell * 16 + (p.lane >> 2);
    const Norms norms(input_stats, row, eps);
    p.run(input + row0 * 64, input_scale + row0 * 4, ROWS, {weight + static_cast<uint64_t>(tile) * (P::COLUMNS * WIDTH), ahead, ahead_lines}, [&] {
        p.bring_constants(0, weight_scale + tile * P::COLUMNS);
        p.bring_constants(1, norm_c1 + tile * P::COLUMNS);
        p.bring_constants(2, norm_c2 + tile * P::COLUMNS);
    });
    norms.apply(p);
    each<4>([&](auto i) {
        constexpr int e = i / 2, h = i % 2;
        uint32_t w[4];
        each<4>([&](auto c) {
            const float* s = p.sum[4 * e + c];
            w[c] = to_fp16(s[2 * h], s[2 * h + 1]);
        });
        store(output, (static_cast<uint64_t>(row + 8 * h) * 256 + tile * 16 + p.first_cell + 4 * e + (p.lane & 3)) * 16, turned(w, p.lane));
    });
}

}  // namespace vision
}  // namespace sm89
}  // namespace pi05_fused
}  // namespace flash_rt
