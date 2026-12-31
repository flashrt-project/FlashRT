// pi0.5's language model (Gemma 2B: 18 layers, 2048 wide, 8 query heads and one key / value head of 256, gated FFN of 16384) on the prefix:
// the pictures' rows and the prompt's, for sm_89. The rows are filled up to whole tiles; those behind the prompt are no keys.
// Kernels come for tiles of 9 and 11 x 16 rows: three of 11 hold a prompt of up to 16 tokens, four of 9 one of up to 64.
#include "pi05_sm89_attention.cuh"

namespace flash_rt {
namespace pi05_fused {
namespace sm89 {
namespace language {

constexpr int WIDTH = 2048, FFN = 16384, HEAD = 256, QUERY_TILES = WIDTH / 64, KEY_TILES = HEAD / 64;
template <int R_> struct FfnUp : StreamDefaults {
    static constexpr int ROW_CELLS = R_, CELLS = 2, SCALE_COLUMNS = 256, ROOM = 16 * R_ * 64 + 2 * 8 * ((2 * R_ + 3) / 4 * 4) * 4;
};
template <int R_> struct FfnDown : StreamDefaults {
    static constexpr int ROW_CELLS = R_, CELLS = 2, SCALE_COLUMNS = 64;
};
template <int R_> struct AttentionOutput : StreamDefaults {
    static constexpr int ROW_CELLS = R_, CELLS = 1, SCALE_COLUMNS = 64;
};
template <int R_> struct Qkv : StreamDefaults {
    static constexpr int ROW_CELLS = R_, CELLS = 1, SCALE_COLUMNS = 64, ROOM = 16 * R_ * 64 + 2 * 8 * ((2 * R_ + 3) / 4 * 4) * 4;
};

// Rows FP16 [row][WIDTH] -> the residual, the first layer's operand and row sums
FUSED_KERNEL(prefix_in, 256, uint32_t cells, const char* rows, char* residual, const float* next_norm_weight, char* output, float* output_scale,
             uint32_t next_row_cells, char* output_stats, char* clear_stats, char* clear_more) {
    const uint32_t lane = threadIdx.x & 31;
    to_residual<WIDTH, 64>(
        cells,
        {nullptr, residual, next_norm_weight, {output, output_scale, cells * 16, next_row_cells, WIDTH / 64}, output_stats, clear_stats, clear_more},
        [&](float(&v)[4][4], uint32_t row_cell, uint32_t col_cell) {
            each<8>([&](auto i) {
                constexpr int c = i / 2, h = i % 2;
                const float2 x = from_fp16(load<uint32_t>(
                    rows, (static_cast<uint64_t>(row_cell * 16 + (lane >> 2) + 8 * h) * WIDTH + (col_cell + c) * 8 + ((lane & 3) << 1)) * 2));
                v[c][2 * h] = x.x;
                v[c][2 * h + 1] = x.y;
            });
        });
}

// Queries, keys, values behind the RMS norm; queries and keys turned. A block has 64 columns, the grid row_tiles x those from `first_tile` on.
template <int R>
FUSED_FN void project_qkv(uint32_t row_tiles, uint32_t first_tile, const char* input, const char* input_scale, const char* weight,
                          const float* weight_scale, const char* input_stats, float eps, const float2* rope, char* query, char* key, char* value,
                          float* query_scale, float* key_scale, float* value_scale) {
    using P = Stream<Qkv<R>>;
    P p;
    const uint32_t me = blockIdx.x, row_tile = me % row_tiles, tile = first_tile + me / row_tiles, rows = row_tiles * P::ROWS;
    const bool turned = tile < QUERY_TILES + KEY_TILES;
    constexpr int NORMS_AT = P::ROOM_AT, LARGEST_AT = NORMS_AT + P::ROW_NUMBERS * 4, CODES_AT = LARGEST_AT + P::ROW_NUMBERS * 4;
    p.run(
        1, rows,
        [&](uint32_t) {
            return Piece{input + row_tile * P::ROWS * 64, input_scale + static_cast<uint64_t>(row_tile) * (WIDTH / 64) * P::ROW_NUMBERS * 4,
                         weight + static_cast<uint64_t>(tile) * WIDTH * 64, WIDTH / 64};
        },
        [&](uint32_t) {
            const uint32_t norms = p.shared + NORMS_AT, largest = p.shared + LARGEST_AT, codes = p.shared + CODES_AT, row0 = row_tile * P::ROWS,
                           col = p.column(0), plane = ((tile & 3) * 64 + col) / 2;
            if (p.tid < uint32_t(P::ROWS)) {
                store_shared(norms + P::lane_order(p.tid) * 4, row_rms_scale(input_stats, row0 + p.tid, WIDTH, eps));
                if (p.tid < uint32_t(R)) store_shared(largest + p.tid * 4, 0u);
            }
            const float2 w = load<float2>(weight_scale, (tile * 64 + col) * 4ull);
            float2 cs[R][2];
            each<R * 2>([&](auto i) {
                cs[i / 2][i % 2] = load<float2>(rope, (static_cast<uint64_t>(row0 + p.row(i / 2, i % 2)) * (HEAD / 2) + plane) * 8);
                if (!turned) cs[i / 2][i % 2] = {1.f, 0.f};
            });
            block_barrier();
            p.each_row_number(norms, [&](auto r, auto h, float n) {
                float* s = p.sum[r][0];
                const float a = s[2 * h] * (w.x * n), b = s[2 * h + 1] * (w.y * n), c = cs[r][h].x, d = cs[r][h].y;
                s[2 * h] = fmaf(a, c, -(b * d));
                s[2 * h + 1] = fmaf(a, d, b * c);
            });
            each<R>([&](auto r) {
                float m = own_largest(p.sum[r][0]);
                each<5>([&](auto i) { m = fmaxf(m, lane_xor(m, 1 << i)); });
                largest_if(p.lane == 0, largest + r * 4, m);
            });
            block_barrier();
            float* scales = tile < QUERY_TILES               ? query_scale + tile * kScaleCells
                            : tile < QUERY_TILES + KEY_TILES ? key_scale + (tile - QUERY_TILES) * kScaleCells
                                                             : value_scale + (tile - QUERY_TILES - KEY_TILES) * kScaleCells;
            each<R>([&](auto r) {
                const Quantizer z(load_shared(largest + r * 4));
                const float* s = p.sum[r][0];
                if (p.tid == 0) scales[row_tile * R + r] = z.scale;
                if (tile < uint32_t(QUERY_TILES + KEY_TILES))
                    each<2>([&](auto h) { store_shared(codes + p.row(r, h) * 64 + col, static_cast<uint16_t>(z.codes(s[2 * h], s[2 * h + 1]))); });
                else
                    each<2>([&](auto e) {
                        store_shared(codes + ((col + e) * R + r) * 16 + (p.lane >> 2) * 2, static_cast<uint16_t>(z.codes(s[e], s[2 + e])));
                    });  // [column][16 keys]
            });
            block_barrier();
            FUSED_ROLLED
            for (uint32_t i = p.tid; i < uint32_t(P::ROWS * 4); i += P::THREADS) {
                const uint4 x = load_shared_words4(codes + i * 16);
                if (tile < uint32_t(QUERY_TILES)) store(query, (static_cast<uint64_t>(tile) * rows + row0) * 64 + i * 16, x);
                else if (tile < uint32_t(QUERY_TILES + KEY_TILES))
                    store(key, (static_cast<uint64_t>(tile - QUERY_TILES) * rows + row0) * 64 + i * 16, x);
                else store(value, value_piece(row_tile * R + i % R, (tile - QUERY_TILES - KEY_TILES) * 64 + i / R), x);
            }
        });
}

// GELU(gate) x up behind the RMS norm: a block has the 64 units of a tile, its 8 columns of gates and 8 of ups in every warp, for all tiles of its turn
template <int R>
FUSED_FN void ffn_up(uint32_t row_tiles, const char* input, const char* input_scale, const char* weight, const float* weight_scale,
                     const char* input_stats, float eps, char* output, float* output_scale) {
    using P = Stream<FfnUp<R>>;
    P p;
    const uint32_t me = blockIdx.x, rows = row_tiles * P::ROWS;
    const Operand to = {output, output_scale, rows, R, FFN / 64};
    constexpr int NORMS_AT = P::ROOM_AT, LARGEST_AT = NORMS_AT + P::ROW_NUMBERS * 4, CODES_AT = LARGEST_AT + P::ROW_NUMBERS * 4;
    p.run(
        row_tiles * (FFN / 64) / 128, rows,
        [&](uint32_t i) {
            const uint32_t t = i * 128 + me, row_tile = t % row_tiles, tile = t / row_tiles;
            return Piece{input + row_tile * P::ROWS * 64, input_scale + static_cast<uint64_t>(row_tile) * (WIDTH / 256) * P::ROW_NUMBERS * 4,
                         weight + static_cast<uint64_t>(tile) * (WIDTH * P::COLUMNS), WIDTH / 64};
        },
        [&](uint32_t i) {
            const uint32_t t = i * 128 + me, row_tile = t % row_tiles, tile = t / row_tiles, row0 = row_tile * P::ROWS, norms = p.shared + NORMS_AT,
                           largest = p.shared + LARGEST_AT, codes = p.shared + CODES_AT, col = p.warp * 8 + ((p.lane & 3) << 1);
            if (p.tid < uint32_t(P::ROWS)) {
                const uint32_t at = P::lane_order(p.tid) * 4;
                store_shared(norms + at, row_rms_scale(input_stats, row0 + p.tid, WIDTH, eps));
                store_shared(largest + at, 0u);
            }
            const float2 g = load<float2>(weight_scale, (tile * P::COLUMNS + p.column(0)) * 4ull),
                         u = load<float2>(weight_scale, (tile * P::COLUMNS + p.column(1)) * 4ull);
            block_barrier();
            p.each_row_number(norms, [&](auto r, auto h, float n) {
                float *a = &p.sum[r][0][2 * h], *b = &p.sum[r][1][2 * h];
                a[0] = gelu(a[0] * (g.x * n)) * (b[0] * (u.x * n));
                a[1] = gelu(a[1] * (g.y * n)) * (b[1] * (u.y * n));
                largest_if((p.lane & 3) == 0, largest + P::lane_order(p.row(r, h)) * 4, largest_of_4_lanes(fmaxf(fabsf(a[0]), fabsf(a[1]))));
            });
            block_barrier();
            p.each_row_number(largest, [&](auto r, auto h, float m) {
                const Quantizer z(m);
                const float* a = &p.sum[r][0][2 * h];
                store_shared(codes + p.row(r, h) * 64 + col, static_cast<uint16_t>(z.codes(a[0], a[1])));
                if (p.warp == 0 && (p.lane & 3) == 0)
                    to.scales[(static_cast<uint64_t>(row_tile) * (FFN / 64) + tile) * P::ROW_NUMBERS + P::lane_order(p.row(r, h))] = z.scale;
            });
            block_barrier();
            FUSED_ROLLED
            for (uint32_t n = p.tid; n < uint32_t(P::ROWS * 4); n += P::THREADS)
                store(output, to.piece_at(row0, tile * 64) + n * 16, load_shared_words4(codes + n * 16));
        });
}

#define PI05_LANGUAGE_KERNELS(R)                                                                                                                     \
    FUSED_KERNEL(language_attention_output_##R, 256, uint32_t row_tiles, const char* input, const char* input_scale, const char* weight,             \
                 const float* weight_scale, char* partials, uint32_t tag, char* residual, const float* next_norm_weight, char* output,               \
                 float* output_scale, char* output_stats, char* clear_stats) {                                                                       \
        leave_sums<AttentionOutput<R>, WIDTH, WIDTH>(row_tiles, input, input_scale, weight, weight_scale, partials, tag);                            \
        add_sums<AttentionOutput<R>, WIDTH, WIDTH, 256>(                                                                                             \
            row_tiles, partials, tag,                                                                                                                \
            {residual, residual, next_norm_weight, {output, output_scale, row_tiles * R * 16, R, WIDTH / 256}, output_stats, clear_stats, nullptr}); \
    }                                                                                                                                                \
    FUSED_KERNEL(language_ffn_up_##R, 256, uint32_t row_tiles, const char* input, const char* input_scale, const char* weight,                       \
                 const float* weight_scale, const char* input_stats, float eps, char* output, float* output_scale) {                                 \
        ffn_up<R>(row_tiles, input, input_scale, weight, weight_scale, input_stats, eps, output, output_scale);                                      \
    }                                                                                                                                                \
    FUSED_KERNEL(language_ffn_down_##R, 256, uint32_t row_tiles, const char* input, const char* input_scale, const char* weight,                     \
                 const float* weight_scale, char* partials, uint32_t tag, char* residual, const float* next_norm_weight, char* output,               \
                 float* output_scale, uint32_t next_row_cells, char* output_stats, char* clear_stats) {                                              \
        leave_sums<FfnDown<R>, FFN, WIDTH>(row_tiles, input, input_scale, weight, weight_scale, partials, tag);                                      \
        add_sums<FfnDown<R>, FFN, WIDTH, 64>(row_tiles, partials, tag,                                                                               \
                                             {residual,                                                                                              \
                                              residual,                                                                                              \
                                              next_norm_weight,                                                                                      \
                                              {output, output_scale, row_tiles * R * 16, next_row_cells, WIDTH / 64},                                \
                                              output_stats,                                                                                          \
                                              clear_stats,                                                                                           \
                                              nullptr});                                                                                             \
    }
#define PI05_LANGUAGE_QKV(R)                                                                                                                     \
    FUSED_KERNEL(language_qkv_##R, 256, uint32_t row_tiles, uint32_t first_tile, const char* input, const char* input_scale, const char* weight, \
                 const float* weight_scale, const char* input_stats, float eps, const float2* rope, char* query, char* key, char* value,         \
                 float* query_scale, float* key_scale, float* value_scale) {                                                                     \
        project_qkv<R>(row_tiles, first_tile, input, input_scale, weight, weight_scale, input_stats, eps, rope, query, key, value, query_scale,  \
                       key_scale, value_scale);                                                                                                  \
    }
PI05_LANGUAGE_KERNELS(9)
PI05_LANGUAGE_KERNELS(11)
PI05_LANGUAGE_QKV(9)
PI05_LANGUAGE_QKV(11)

// Grid: rows / 48, the heads
FUSED_KERNEL(language_attention_9, 384, uint32_t rows, uint32_t key_rows, const char* query, const char* key, const char* value,
             const float* query_scale, const float* key_scale, const float* value_scale, const float* output_weight, char* output,
             float* output_scale, uint32_t next_row_cells) {
    SharedKeyAttention<3, 9> attention;
    attention.run(rows, key_rows, blockIdx.x * 48, blockIdx.y, query, key, value, query_scale, key_scale, value_scale, output_weight,
                  {output, output_scale, rows, next_row_cells, WIDTH / 64});
}

}  // namespace language
}  // namespace sm89
}  // namespace pi05_fused
}  // namespace flash_rt
