// INT8 products of which a multiprocessor has one tile, and transformer layers of a width that is no multiple of 64 on them.
//
// A warp computes 16 rows of its block's tile and all their columns (or one of COLUMN_WARPS parts), so that sums, norms, the residual and
// what a row's largest number is stay with the lanes that have the row. All warps copy and multiply; K passes through a ring of four stages
// of 64 in shared memory, as in pi05_sm89_stream.cuh.
//
// Operands lie as INT8 [64 of K][row][64], their scales as FP32 [64 of K][16 rows][row % 8][row / 8 % 2]. A tile that is 64 C + 8 columns
// wide has C pieces of 64 of the next operand, and an eighth of another one, a tail: eight blocks give each other the largest numbers of
// their eighths of a row (Tails), and have one scale for it.
#pragma once
#include "pi05_sm89_layers.cuh"

namespace flash_rt {
namespace pi05_fused {
namespace sm89 {

FUSED_FN uint2 look_at_two(const void* at) {
    unsigned long long x;
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(x) : "l"(at) : "memory");
    return {uint32_t(x), uint32_t(x >> 32)};
}
FUSED_FN uint32_t word_xor(uint32_t x, int mask) { return __shfl_xor_sync(0xffffffffu, x, mask); }
FUSED_FN uint32_t chosen(bool first, uint32_t a, uint32_t b) {
    uint32_t x;
    asm("{ .reg .pred p;\n setp.ne.u32 p, %3, 0;\n selp.b32 %0, %1, %2, p; }" : "=r"(x) : "r"(a), "r"(b), "r"(uint32_t(first)));
    return x;
}
// w[i] of four neighbouring lanes to lane i of them, in the order of the lanes
FUSED_FN uint4 turned(const uint32_t (&w)[4], uint32_t lane) {
    const bool low = (lane & 2) == 0, even = (lane & 1) == 0;
    uint32_t mine[2][2];  // [own, partner's][of the two words left]
    each<2>([&](auto i) {
        const uint32_t a = chosen(low, w[i], w[i + 2]), b = word_xor(chosen(low, w[i + 2], w[i]), 2);
        mine[0][i] = chosen(low, a, b);
        mine[1][i] = chosen(low, b, a);
    });
    uint32_t r[2][2];
    each<2>([&](auto h) {
        const uint32_t a = chosen(even, mine[h][0], mine[h][1]), b = word_xor(chosen(even, mine[h][1], mine[h][0]), 1);
        r[h][0] = chosen(even, a, b);
        r[h][1] = chosen(even, b, a);
    });
    return {r[0][0], r[0][1], r[1][0], r[1][1]};
}

struct TileWeight {
    const char *at, *ahead;
    uint32_t ahead_lines;
};  // [stage][COLUMNS][64] of the block; what launches behind this one will read
struct TileDefaults {
    static constexpr int COLUMN_WARPS = 1, CONSTANTS = 3, BOX_ROWS = 0;
};  // FP32 numbers a column; 16 rows each of FP16 cells of the block's columns, to read
template <class Shape> struct TileProduct {
    using S = Shape;
    static constexpr int WARPS = S::ROW_WARPS * S::COLUMN_WARPS, THREADS = WARPS * 32, STAGE = 64, SLOTS = 4, C = S::CELLS, ROWS = 16 * S::ROW_WARPS,
                         COLUMNS = 8 * C * S::COLUMN_WARPS;
    static constexpr int LANDED_AT = 0, READ_AT = 32, CONSTANTS_AT = 128, BOX_CELLS = S::BOX_ROWS * COLUMNS / 8,
                         BOX_AT = CONSTANTS_AT + (S::CONSTANTS * COLUMNS * 4 + 127) / 128 * 128, SLOTS_AT = BOX_AT + BOX_CELLS * 256;
    static constexpr int SCALES_IN = (ROWS + COLUMNS) * STAGE, SLOT_BYTES = SCALES_IN + (ROWS * 4 + 127) / 128 * 128,
                         SHARED_BYTES = SLOTS_AT + SLOTS * SLOT_BYTES;
    static_assert(SHARED_BYTES <= 101376 && S::STAGES >= SLOTS, "shape");

    uint32_t tid, warp, lane, shared, row_cell, first_cell;  // row_cell, first_cell: of the warp, in the tile
    float sum[C][4];                                         // rows q, q + 8 (q: lane / 4), columns 2 j, 2 j + 1 (j: lane % 4) of a cell of 16 x 8

    FUSED_FN TileProduct() {
        tid = computed_here(threadIdx.x);
        warp = tid >> 5;
        lane = tid & 31;
        shared = shared_address(block_memory);
        row_cell = warp / S::COLUMN_WARPS;
        first_cell = warp % S::COLUMN_WARPS * C;
    }
    // Copies that arrive while the product goes on (from `along`)
    FUSED_FN void bring_constants(int which, const float* from) const {
        each<(COLUMNS / 4 + THREADS - 1) / THREADS>([&](auto n) {
            const uint32_t i = tid + n * THREADS;
            copy16_in(shared + CONSTANTS_AT + (which * COLUMNS + i * 4) * 4, from + i * 4, 16, i < uint32_t(COLUMNS / 4));
        });
    }
    FUSED_FN void bring_box(const char* from, uint64_t apart) const {  // BOX_ROWS rows of cells
        constexpr uint32_t kAcross = COLUMNS / 8 * 16;
        FUSED_ROLLED
        for (uint32_t n = tid; n < BOX_CELLS * 16; n += THREADS) copy16_in(shared + BOX_AT + n * 16, from + n / kAcross * apart + n % kAcross * 16);
    }
    FUSED_FN float2 constant(int which, uint32_t cell) const {
        return load_shared2(shared + CONSTANTS_AT + (which * COLUMNS + cell * 8 + ((lane & 3) << 1)) * 4);
    }
    FUSED_FN float4 box(uint32_t row, uint32_t cell) const {
        const uint2 x = load_shared_words(shared + BOX_AT + (row * (COLUMNS / 8) + cell) * 256 + lane * 8);
        const float2 a = from_fp16(x.x), b = from_fp16(x.y);
        return {a.x, a.y, b.x, b.y};
    }

    // The tile's product; input, scales: at its first row and stage, `rows` in all
    template <class Along> FUSED_FN void run(const char* input_, const char* scales_, uint32_t rows, const TileWeight& w, const Along& along) {
        if (tid < SLOTS) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(shared + LANDED_AT + tid * 8), "r"(THREADS) : "memory");
            store_shared(shared + READ_AT + tid * 4, 0u);
        }
        const uint32_t row8 = lane & 7, quarter = lane >> 3;
        uint32_t start[4];
        each<4>([&](auto i) { start[i] = computed_here(kRoundBits); });
        each<2>([&](auto k) {
            input_at[k] = computed_here(shared + SLOTS_AT + in_rows<STAGE>(row_cell * 16 + row8 + ((quarter & 1) << 3), 2 * k + (quarter >> 1)));
            weight_at[k] = computed_here(shared + SLOTS_AT + ROWS * STAGE +
                                         in_rows<STAGE>(first_cell * 8 + row8 + ((quarter >> 1) << 3), 2 * k + (quarter & 1)));
        });
        scale_at = computed_here(shared + SLOTS_AT + SCALES_IN + (row_cell * 16 + (lane >> 2) * 2) * 4);
        to = computed_here(shared + SLOTS_AT + warp * 512 + in_rows<STAGE>(lane >> 2, lane & 3));
        input = input_ + warp * 512 + lane * 16;
        weight = w.at + warp * 512 + lane * 16;
        scales = scales_ + (tid - (THREADS - ROWS / 4)) * 16;
        input_apart = static_cast<uint64_t>(rows) * STAGE;
        left = S::STAGES;
        const uint32_t each_time = gridDim.x * 32;
        ahead = w.ahead + static_cast<uint64_t>(blockIdx.x * 32 + lane) * 128;
        ahead_left = warp == 0 ? static_cast<int32_t>(w.ahead_lines) - static_cast<int32_t>(blockIdx.x * 32 + lane) : 0;
        ahead_apart = each_time;
        block_barrier();
        each<SLOTS - 1>([&](auto j) { send<j>(); });
        along();
        float total[2] = {0.f, 0.f};
        each<C * 4>([&](auto i) { sum[i / 4][i % 4] = 0.f; });
        FUSED_ROLLED
        for (uint32_t round = 0; round < uint32_t(S::STAGES / SLOTS); ++round) each<SLOTS>([&](auto j) { stage<j>(round, total, start); });
        each<S::STAGES % SLOTS>([&](auto j) { stage<j>(S::STAGES / SLOTS, total, start); });
        each<C * 4>([&](auto i) {
            float& s = sum[i / 4][i % 4];
            s = fmaf(total[i % 4 / 2], -kRound, s);
        });
    }

private:
    uint32_t input_at[2], weight_at[2], scale_at, to, left, ahead_apart;
    int32_t ahead_left;
    uint64_t input_apart;
    const char *input, *weight, *scales, *ahead;
    template <int J> FUSED_FN void send() {
        constexpr int kRows = ROWS / 8, kColumns = COLUMNS / 8;
        each<(kRows + WARPS - 1) / WARPS>([&](auto n) {
            copy<J * SLOT_BYTES + n * WARPS * 512, n * WARPS * 512, (n + 1) * WARPS <= kRows>(warp < uint32_t(kRows % WARPS), to, input);
        });
        each<(kColumns + WARPS - 1) / WARPS>([&](auto n) {
            copy<J * SLOT_BYTES + ROWS * STAGE + n * WARPS * 512, n * WARPS * 512, (n + 1) * WARPS <= kColumns>(warp < uint32_t(kColumns % WARPS), to,
                                                                                                                weight);
        });
        copy<SLOTS_AT + SCALES_IN + J * SLOT_BYTES - (THREADS - ROWS / 4) * 16, 0, THREADS == ROWS / 4>(tid >= uint32_t(THREADS - ROWS / 4),
                                                                                                        shared + tid * 16, scales);
        input += input_apart;
        weight += COLUMNS * STAGE;
        scales += input_apart / STAGE * 4;
        --left;
        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0 + %1];" ::"r"(shared), "n"(LANDED_AT + J * 8) : "memory");
        if (warp == 0) {
            if (ahead_left > 0) fetch_line(ahead);
            ahead += static_cast<uint64_t>(ahead_apart) * 128;
            ahead_left -= ahead_apart;
        }
    }
    template <int TO, int FROM, bool ALL> FUSED_FN static void copy(bool mine, uint32_t to, const char* from) {
        if constexpr (ALL) copy16_at<TO, FROM>(to, from);
        else
            asm volatile("{ .reg .pred p;\n setp.ne.u32 p, %4, 0;\n @p cp.async.cg.shared.global [%0 + %2], [%1 + %3], 16; }" ::"r"(to), "l"(from),
                         "n"(TO), "n"(FROM), "r"(uint32_t(mine))
                         : "memory");
    }
    template <int J> FUSED_FN void stage(uint32_t round, float (&total)[2], const uint32_t (&start)[4]) {
        constexpr int AT = J * SLOT_BYTES, kBefore = (J + SLOTS - 1) % SLOTS, kPairs = (C + 1) / 2;
        uint32_t t[C][4], there, times;
        do
            asm volatile("{ .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1 + %3], %2;\n selp.u32 %0, 1, 0, p; }"
                         : "=r"(there)
                         : "r"(shared), "r"(round & 1), "n"(LANDED_AT + J * 8)
                         : "memory");
        while (!there);
        each<2>([&](auto k) {
            uint32_t a[4], b[3][4];
            matrices<AT, true>(a, input_at[k]);
            each<2>([&](auto p) { matrices<AT + p * 16 * STAGE, 2 * p + 1 < C>(b[p], weight_at[k]); });
            each<kPairs>([&](auto p) {
                if constexpr (p + 2 < kPairs) matrices<AT + (p + 2) * 16 * STAGE, 2 * p + 5 < C>(b[(p + 2) % 3], weight_at[k]);
                each<(2 * p + 1 < C) ? 2 : 1>([&](auto e) {
                    const uint32_t w[2] = {b[p % 3][2 * e], b[p % 3][2 * e + 1]};
                    if constexpr (k == 0) mma_int8(t[2 * p + e], a, w, start);
                    else mma_int8(t[2 * p + e], a, w);
                });
            });
            if constexpr (k == 0)
                if (left > 0) {  // the slot before this one takes the stage three further on
                    do asm volatile("ld.relaxed.cta.shared.u32 %0, [%1 + %2];" : "=r"(times) : "r"(shared), "n"(READ_AT + kBefore * 4) : "memory");
                    while (times < (J == 0 ? round : round + 1) * WARPS);
                    send<kBefore>();
                }
        });
        asm volatile("{ .reg .pred p;\n setp.eq.u32 p, %1, 0;\n @p red.relaxed.cta.shared.add.u32 [%0 + %2], 1; }" ::"r"(shared), "r"(lane),
                     "n"(READ_AT + J * 4)
                     : "memory");
        const float2 scale = load_shared2(scale_at + AT);
        total[0] = total[0] + scale.x;
        total[1] = total[1] + scale.y;
        each<C * 4>([&](auto i) {
            float& s = sum[i / 4][i % 4];
            s = fmaf(as_float(t[i / 4][i % 4]), i % 4 < 2 ? scale.x : scale.y, s);
        });
    }
    template <int AT, bool FOUR> FUSED_FN static void matrices(uint32_t (&r)[4], uint32_t at) {
        if constexpr (FOUR)
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4 + %5];"
                         : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                         : "r"(at), "n"(AT)
                         : "memory");
        else asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2 + %3];" : "=r"(r[0]), "=r"(r[1]) : "r"(at), "n"(AT) : "memory");
    }
};

// ── What a warp has of 16 rows becomes an operand ───────────────────────
// The largest numbers of the tails' eighths: words [tail][row][eighth], whose last two bits say which launch wrote them: `tag` changes from
// each launch that uses the memory to the next one
struct Tails {
    char* at;
    uint32_t tag, rows;
};
struct TiledOperand {
    char* codes;
    float* scales;
    uint32_t rows;
};
// v: 64 PIECES + 8 columns of rows q, q + 8. first: the first of the pieces of 64; tail, eighth: where the last 8 columns go; row_cell: of all rows
template <int PIECES>
FUSED_FN void put_tiled(const float (&v)[8 * PIECES + 1][4], uint32_t lane, uint32_t row_cell, uint32_t first, uint32_t first_tail, uint32_t tail,
                        uint32_t eighth, const TiledOperand& to, const Tails& tails) {
    const uint32_t q = lane >> 2, j = lane & 3, row = row_cell * 16 + q;
    const auto scale_at = [&](uint32_t piece, int h) { return to.scales + static_cast<uint64_t>(piece) * to.rows + row_cell * 16 + q * 2 + h; };
    const auto tail_at = [&](int h, uint32_t place) { return tails.at + (static_cast<uint64_t>(tail * tails.rows + row + 8 * h) * 8 + place) * 4; };
    each<2>([&](auto h) {
        const float m = largest_of_4_lanes(fmaxf(fabsf(v[8 * PIECES][2 * h]), fabsf(v[8 * PIECES][2 * h + 1])));
        store_word_if(j == 0, tail_at(h, eighth), bits(m) & ~3u | tails.tag);
    });
    each<PIECES * 2>([&](auto i) {
        constexpr int p = i / 2, h = i % 2;
        float m = 0.f;
        each<16>([&](auto c) { m = fmaxf(m, fabsf(v[8 * p + c / 2][2 * h + c % 2])); });
        const Quantizer z(largest_of_4_lanes(m));
        uint32_t w[4];
        each<4>([&](auto c) {
            const float *a = v[8 * p + 2 * c], *b = v[8 * p + 2 * c + 1];
            w[c] = z.codes(a[2 * h], a[2 * h + 1]) | z.codes(b[2 * h], b[2 * h + 1]) << 16;
        });
        const uint4 x = turned(w, lane);
        store(to.codes, (static_cast<uint64_t>((first + p) * to.rows + row + 8 * h) * 4 + j) * 16,
              uint4{__byte_perm(x.x, x.y, 0x5410), __byte_perm(x.z, x.w, 0x5410), __byte_perm(x.x, x.y, 0x7632), __byte_perm(x.z, x.w, 0x7632)});
        if (j == 0) *scale_at(first + p, h) = z.scale;
    });
    uint2 x[2];
    uint32_t off;
    do {
        off = 0;
        each<2>([&](auto h) {
            x[h] = look_at_two(tail_at(h, j * 2));
            off |= (x[h].x ^ tails.tag) | (x[h].y ^ tails.tag);
        });
    } while (off & 3u);
    each<2>([&](auto h) {
        const Quantizer z(largest_of_4_lanes(fmaxf(as_float(x[h].x & ~3u), as_float(x[h].y & ~3u))));
        uint32_t w = z.codes(v[8 * PIECES][2 * h], v[8 * PIECES][2 * h + 1]);
        w = (j & 1) ? word_xor(w, 1) | w << 16 : w | word_xor(w, 1) << 16;
        const uint32_t other = word_xor(w, 2);
        if (j == 0) {
            store(to.codes, static_cast<uint64_t>((first_tail + tail) * to.rows + row + 8 * h) * 64 + eighth * 8, uint2{w, other});
            if (eighth == 0) *scale_at(first_tail + tail, h) = z.scale;
        }
    });
}
// Rows' sums, for the norm in front of the next product; who has the first columns clears those of the norm after the next one
struct Stats {
    char *add, *clear;
};
// 72 columns of 16 rows: v + what is there already is the residual, FP16 cells [16 rows][ACROSS cells]; times the next norm's weight: the operand
template <int WIDTH, class Was, class Weights>
FUSED_FN void to_tiled_residual(float (&v)[9][4], uint32_t lane, uint32_t row_cell, uint32_t part, const Was& was, const Weights& weights,
                                char* residual, const TiledOperand& to, const Tails& tails, const Stats& stats) {
    float s[2] = {0.f, 0.f}, s2[2] = {0.f, 0.f};
    const uint32_t q = lane >> 2;
    const bool first = (lane & 3) == 0;
    if (part == 0 && lane < 16) clear_row_sums(stats.clear, row_cell * 16 + lane);
    each<9>([&](auto c) {
        const float4 x = was(c);
        const uint32_t a = to_fp16(v[c][0] + x.x, v[c][1] + x.y), b = to_fp16(v[c][2] + x.z, v[c][3] + x.w);
        store(residual, cell_at(row_cell, part * 9 + c, WIDTH / 8, lane), uint2{a, b});
        const float2 y = from_fp16(a), z = from_fp16(b), w = weights(c);
        s[0] = s[0] + (y.x + y.y);
        s[1] = s[1] + (z.x + z.y);
        s2[0] = fmaf(y.x, y.x, fmaf(y.y, y.y, s2[0]));
        s2[1] = fmaf(z.x, z.x, fmaf(z.y, z.y, s2[1]));
        v[c][0] = y.x * w.x;
        v[c][1] = y.y * w.y;
        v[c][2] = z.x * w.x;
        v[c][3] = z.y * w.y;
    });
    each<2>([&](auto h) { add_row_sums_if(first, stats.add, row_cell * 16 + q + 8 * h, sum_over_4_lanes(s[h]), sum_over_4_lanes(s2[h])); });
    put_tiled<1>(v, lane, row_cell, part, WIDTH / 72, part / 8, part % 8, to, tails);
}

}  // namespace sm89
}  // namespace pi05_fused
}  // namespace flash_rt
