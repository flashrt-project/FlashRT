// What the language model's kernels do with a product's sums. Numbers stay with the lanes that computed them: the residual, and the
// sums that several blocks have of the same outputs, lie in cells of 16 rows x 8 columns, FP16 [lane][4]: rows q, q + 8 (q: the lane's
// number / 4), columns 2 j, 2 j + 1 (j: its number % 4). Only the next product's operand is put into rows, through shared memory.
#pragma once
#include "pi05_sm89_stream.cuh"

namespace flash_rt {
namespace pi05_fused {
namespace sm89 {

FUSED_FN uint64_t cell_at(uint32_t row_cell, uint32_t col_cell, uint32_t across, uint32_t lane) {  // across: cells of a row
    return (static_cast<uint64_t>(row_cell) * across + col_cell) * 256 + lane * 8;
}
FUSED_FN void largest_if(bool mine, uint32_t at, float x) {  // x >= 0
    asm volatile("{ .reg .pred p;\n setp.ne.u32 p, %2, 0;\n @p red.relaxed.cta.shared.max.u32 [%0], %1; }" ::"r"(at), "r"(bits(x)),
                 "r"(uint32_t(mine))
                 : "memory");
}
FUSED_FN void store_shared_words4(uint32_t at, uint4 x) {
    asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" ::"r"(at), "r"(x.x), "r"(x.y), "r"(x.z), "r"(x.w) : "memory");
}
FUSED_FN float largest_of_4_lanes(float m) {
    m = fmaxf(m, lane_xor(m, 1));
    return fmaxf(m, lane_xor(m, 2));
}
FUSED_FN float sum_over_4_lanes(float s) {
    s = s + lane_xor(s, 1);
    return s + lane_xor(s, 2);
}

// An operand INT8 [64 columns][rows][64] with a scale for COLUMNS (64 or 256) columns of a row, FP32 [tile of rows][COLUMNS][lane_order]:
// `row_cells` x 16 rows are a tile of the product that reads it
struct Operand {
    char* codes;
    float* scales;
    uint32_t rows, row_cells, blocks;  // blocks: the scales' of a row
    FUSED_FN uint64_t piece_at(uint32_t row, uint32_t col) const { return (static_cast<uint64_t>(col / 64) * rows + row) * 64 + col % 64; }
    FUSED_FN uint64_t scale_at(uint32_t row, uint32_t block) const {
        const uint32_t lane_rows = (2 * row_cells + 3) / 4 * 4, tile = row / (row_cells * 16), in = row % (row_cells * 16);
        return static_cast<uint64_t>((tile * blocks + block) * 8 + (in & 7)) * lane_rows + (in >> 3);
    }
};

// ── Products whose K several blocks divide between them ─────────────────
// 128 / row_tiles groups of `row_tiles` blocks: a group's blocks have the same weights at the same time, for a tile of rows each.
// The groups divide the rounds (four stages) of all tiles of columns between them, one after the other.
struct Share {
    uint32_t groups, rounds;  // rounds: of a tile, `tiles` of them
    uint32_t all;
    FUSED_FN Share(uint32_t row_tiles, uint32_t rounds_, uint32_t tiles) : groups(128 / row_tiles), rounds(rounds_), all(rounds_ * tiles) {}
    FUSED_FN uint32_t begin(uint32_t group) const { return group * all / groups; }
    FUSED_FN uint32_t owner(uint32_t round) const { return ((round + 1) * groups - 1) / all; }
};
constexpr int kMostParts = 4;  // blocks with sums of the same outputs

// Y += the product; every block leaves its sums of the tile at partials [part][cell]. Eight bytes say in the last bits of
// their two words which launch wrote them: `tag` (0 .. 3) has to change from each launch that uses the memory to the next one.
template <class Shape, int K, int N>
FUSED_FN void leave_sums(uint32_t row_tiles, const char* input, const char* input_scale, const char* weight, const float* weight_scale,
                         char* partials, uint32_t tag) {
    using P = Stream<Shape>;
    const uint32_t me = blockIdx.x, group = me / row_tiles, row_tile = me % row_tiles, cells = row_tiles * P::R;
    const Share share(row_tiles, K / 256, N / P::COLUMNS);
    if (group >= share.groups) return;
    const uint32_t begin = share.begin(group), end = share.begin(group + 1), first_tile = begin / share.rounds,
                   pieces = (end - 1) / share.rounds - first_tile + 1;
    P p;
    const auto start = [&](uint32_t i) { return max(begin, (first_tile + i) * share.rounds); };
    p.run(
        pieces, cells * 16,
        [&](uint32_t i) {
            const uint32_t tile = first_tile + i, from = start(i), to = min(end, (tile + 1) * share.rounds), stage = (from - tile * share.rounds) * 4;
            return Piece{input + (static_cast<uint64_t>(stage) * cells * 16 + row_tile * P::ROWS) * 64,
                         input_scale + (static_cast<uint64_t>(row_tile) * (K / Shape::SCALE_COLUMNS) + stage / P::SCALE_STAGES) * P::ROW_NUMBERS * 4,
                         weight + (static_cast<uint64_t>(tile) * (K / 64) + stage) * (P::COLUMNS * 64), (to - from) * 4};
        },
        [&](uint32_t i) {
            const uint32_t tile = first_tile + i, part = group - share.owner(tile * share.rounds);
            float2 w[P::C];
            each<P::C>([&](auto c) { w[c] = load<float2>(weight_scale, (tile * P::COLUMNS + p.column(c)) * 4ull); });
            each<P::R * P::C>([&](auto e) {
                constexpr int r = e / P::C, c = e % P::C;
                const auto& s = p.sum[r][c];
                const uint32_t x = to_fp16(s[0] * w[c].x, s[1] * w[c].y), y = to_fp16(s[2] * w[c].x, s[3] * w[c].y);
                store_word_pair_if(
                    true, partials + cell_at((part * cells) + row_tile * P::R + r, tile * (P::COLUMNS / 8) + p.warp * P::C + c, N / 8, p.lane),
                    x & ~1u | (tag & 1), y & ~1u | (tag >> 1));
            });
        });
}

// ── The residual ────────────────────────────────────────────────────────
struct Residual {  // of WIDTH columns
    const char* from;
    char* to;  // cells; from: null for zeros
    const float* next_norm_weight;
    Operand next;
    char *next_stats, *clear_stats, *clear_more;  // the last may be null
};
FUSED_FN void look_at_pair_if(bool there, uint32_t (&x)[2], const char* at) {  // x stays as it is where there is nothing
    asm volatile(
        "{ .reg .pred p;\n .reg .b64 v;\n mov.b64 v, {%0, %1};\n setp.ne.u32 p, %3, 0;\n @p ld.relaxed.gpu.global.u64 v, [%2];\n mov.b64 {%0, %1}, "
        "v; }"
        : "+r"(x[0]), "+r"(x[1])
        : "l"(at), "r"(uint32_t(there))
        : "memory");
}
// Units of 16 rows x 256 columns, dealt over 128 blocks of 256 threads: what is added to the residual, the residual, its rows' sums of
// squares, and the next product's operand, with a scale for COLUMNS columns. add(v, row cell, column cell): the lane's four numbers
template <int WIDTH, int COLUMNS, class Add> FUSED_FN void to_residual(uint32_t cells, const Residual& to, const Add& add) {
    constexpr int ACROSS = WIDTH / 8, SUMS_AT = 0, LARGEST_AT = SUMS_AT + 16 * 8 * 4, CODES_AT = LARGEST_AT + 16 * 4 * 4;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, shared = shared_address(block_memory), q = lane >> 2, two = (lane & 3) << 1;
    FUSED_ROLLED
    for (uint32_t unit = blockIdx.x; unit < cells * (WIDTH / 256); unit += 128) {
        const uint32_t row_cell = unit / (WIDTH / 256), part = unit % (WIDTH / 256), col_cell = part * 32 + warp * 4;
        float v[4][4];
        if (tid < 64) store_shared(shared + LARGEST_AT + tid * 4, 0u);
        add(v, row_cell, col_cell);
        if (to.from)
            each<4>([&](auto c) {
                const uint2 x = load<uint2>(to.from, cell_at(row_cell, col_cell + c, ACROSS, lane));
                const float2 a = from_fp16(x.x), b = from_fp16(x.y);
                v[c][0] = v[c][0] + a.x;
                v[c][1] = v[c][1] + a.y;
                v[c][2] = v[c][2] + b.x;
                v[c][3] = v[c][3] + b.y;
            });
        each<4>([&](auto c) {
            store(to.to, cell_at(row_cell, col_cell + c, ACROSS, lane), uint2{to_fp16(v[c][0], v[c][1]), to_fp16(v[c][2], v[c][3])});
        });
        block_barrier();
        each<2>([&](auto h) {
            float s = 0.f;
            each<8>([&](auto i) {
                const float x = v[i / 2][2 * h + i % 2];
                s = fmaf(x, x, s);
            });
            s = sum_over_4_lanes(s);
            if ((lane & 3) == 0) store_shared(shared + SUMS_AT + ((q + 8 * h) * 8 + warp) * 4, s);
        });
        each<4>([&](auto c) {
            const float2 w = load<float2>(to.next_norm_weight, (col_cell + c) * 32ull + two * 4);
            each<4>([&](auto i) { v[c][i] = v[c][i] * (i % 2 ? w.y : w.x); });
        });
        const uint32_t group = COLUMNS == 64 ? warp >> 1 : 0;
        each<2>([&](auto h) {
            float m = 0.f;
            each<8>([&](auto i) { m = fmaxf(m, fabsf(v[i / 2][2 * h + i % 2])); });
            largest_if((lane & 3) == 0, shared + LARGEST_AT + ((q + 8 * h) * 4 + group) * 4, largest_of_4_lanes(m));
        });
        block_barrier();
        each<2>([&](auto h) {
            const uint32_t in = q + 8 * h;
            const Quantizer z(load_shared(shared + LARGEST_AT + (in * 4 + group) * 4));
            each<4>([&](auto c) {
                store_shared(shared + CODES_AT + in * 256 + (warp * 4 + c) * 8 + two, static_cast<uint16_t>(z.codes(v[c][2 * h], v[c][2 * h + 1])));
            });
            if ((lane & 3) == 0 && (COLUMNS == 64 ? (warp & 1) == 0 : warp == 0))
                to.next.scales[to.next.scale_at(row_cell * 16 + in, COLUMNS == 64 ? part * 4 + group : part)] = z.scale;
        });
        if (tid < 16) {
            const float4 a = load_shared4(shared + SUMS_AT + tid * 32), b = load_shared4(shared + SUMS_AT + tid * 32 + 16);
            const uint32_t row = row_cell * 16 + tid;
            add_to_counter_if(true, to.next_stats + row * kStatsStride + 8,
                              round_to_int64((((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w))) * kFixed));
            if (part == 0) {
                clear_row_sums(to.clear_stats, row);
                if (to.clear_more) clear_row_sums(to.clear_more, row);
            }
        }
        block_barrier();
        store(to.next.codes, to.next.piece_at(row_cell * 16 + (tid >> 4), part * 256 + (tid & 15) * 16),
              load_shared_words4(shared + CODES_AT + tid * 16));
        block_barrier();
    }
}
// .. with the sums that leave_sums left, as soon as they are there
template <class Shape, int K, int N, int COLUMNS> FUSED_FN void add_sums(uint32_t row_tiles, const char* partials, uint32_t tag, const Residual& to) {
    using P = Stream<Shape>;
    const uint32_t cells = row_tiles * P::R, lane = threadIdx.x & 31;
    const Share share(row_tiles, K / 256, N / P::COLUMNS);
    to_residual<N, COLUMNS>(cells, to, [&](float(&v)[4][4], uint32_t row_cell, uint32_t col_cell) {
        const uint32_t first = col_cell / (P::COLUMNS / 8) * share.rounds, parts = share.owner(first + share.rounds - 1) - share.owner(first) + 1;
        uint32_t x[kMostParts][4][2], off;
        do {
            off = 0;
            each<kMostParts * 4>([&](auto e) {
                constexpr int part = e / 4, c = e % 4;
                auto& w = x[part][c];
                w[0] = tag & 1;
                w[1] = tag >> 1;
                look_at_pair_if(uint32_t(part) < parts, w, partials + cell_at(part * cells + row_cell, col_cell + c, N / 8, lane));
                off |= (w[0] ^ tag) | (w[1] ^ tag >> 1);
            });
        } while (off & 1u);
        each<4>([&](auto c) {
            each<4>([&](auto i) { v[c][i] = 0.f; });
            each<kMostParts>([&](auto part) {
                const float2 a = from_fp16(x[part][c][0] & ~1u), b = from_fp16(x[part][c][1] & ~1u);
                v[c][0] = v[c][0] + a.x;
                v[c][1] = v[c][1] + a.y;
                v[c][2] = v[c][2] + b.x;
                v[c][3] = v[c][3] + b.y;
            });
        });
    });
}

}  // namespace sm89
}  // namespace pi05_fused
}  // namespace flash_rt
