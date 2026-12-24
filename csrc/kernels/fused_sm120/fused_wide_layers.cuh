// What the layers of a vision tower and of a language model share around their wide products (fused_wide_product.cuh): strips of a
// product, the residual, INT8 values, partial sums on their way from block to block.
//
// A warp works on panels, 16 rows x 16 columns; a lane has rows q, q + 8 (h: 0, 1) and columns 2 j, 2 j + 1, 2 j + 8, 2 j + 9.
#pragma once
#include "fused_wide_product.cuh"

namespace flash_rt {
namespace fused {

// Source of a Ring: `count` stages of K from `first` on, some tiles, and some of ALL_GROUPS groups
template <int ALL_GROUPS>
struct StripSource {
    const char *input_, *weight_; uint32_t all_tiles, tile0, tiles_, group0, first, count;
    FUSED_FN uint32_t stages() const { return count; }
    FUSED_FN uint32_t tiles(uint32_t) const { return tiles_; }
    FUSED_FN const char* input(uint32_t at) const {
        return input_ + static_cast<uint64_t>((first + at) * all_tiles + tile0) * kInputUnit;
    }
    FUSED_FN const char* weight(uint32_t at) const {
        return weight_ + static_cast<uint64_t>((first + at) * ALL_GROUPS + group0) * kWeightUnit;
    }
    FUSED_FN void behind_the_last(uint32_t, uint32_t, uint32_t) const {}
};
// A block's strip when it takes all of K: of `tiles` tiles from first_tile on, and of the strips of columns from first_strip on
template <class Shape, int ALL_GROUPS>
FUSED_FN StripSource<ALL_GROUPS> strip_of(const char* input, const char* weight, uint32_t all_tiles, uint32_t first_strip,
                                          uint32_t first_tile, uint32_t tiles) {
    const uint32_t strips = ALL_GROUPS / Shape::GROUPS - first_strip, at = blockIdx.x / strips * Shape::TILES;
    return {input, weight, all_tiles, first_tile + at, min(uint32_t(Shape::TILES), tiles - at),
            (blockIdx.x % strips + first_strip) * Shape::GROUPS, 0, uint32_t(Shape::STAGES)};
}

// A warp's sums as the panels the rest works on: sum [tile][16 columns], x [a tile's 16 columns, one behind the other][h][4 columns]
template <int M, int PAIRS>
FUSED_FN void in_panels(float (&x)[M * PAIRS][2][4], const float (&sum)[M][PAIRS][2][4]) {
#pragma unroll
    for (int i = 0; i < M * PAIRS * 8; ++i) {
        const int t = i / 8;
        x[t][i / 4 % 2][i % 4] = sum[t / PAIRS][t % PAIRS][i % 4 / 2][i / 4 % 2 * 2 + i % 2];
    }
}

// GELU(2 h), the tanh form: h (1 + tanh(h (2 a + 8 b h^2)))
FUSED_FN float gelu_of_twice(float h) {
    return fmaf(h, tanh_approx(h * fmaf(h * h, 8.f * 0.044715f * 0.7978845608028654f, 2.f * 0.7978845608028654f)), h);
}

// ── The residual ────────────────────────────────────────────────────────────────────
// It lies as the lanes have it: [16 columns][tile][lane][h][4 columns] of 16 bits: a warp's access is 512 bytes in a row, whole
// sectors. It is FP16 and an eighth of what it stands for, which may pass 65504.
constexpr int kPanel = 512;
FUSED_FN char* panel_at(char* p, uint32_t all_tiles, uint32_t panel, uint32_t tile) {
    return p + static_cast<uint64_t>(panel * all_tiles + tile) * kPanel + (threadIdx.x & 31) * 16;
}
FUSED_FN const char* panel_at(const char* p, uint32_t all_tiles, uint32_t panel, uint32_t tile) {
    return panel_at(const_cast<char*>(p), all_tiles, panel, tile);
}

// The sums of squares of a block's rows, added up in shared memory; the last warp takes them to those of the other blocks. Of the
// residual as it lies: 64 bits with 26 of fraction, as many as 20 of what it stands for.
template <int ROWS>
struct RowSquares {
    static constexpr int BYTES = ROWS * 8 + 8;                // the last one counts the warps that are through
    uint32_t at;
    FUSED_FN void prepare() const {                           // in front of a barrier for the block
        if (threadIdx.x < uint32_t(ROWS)) store_shared2(at + threadIdx.x * 8, {0.f, 0.f});
        if (threadIdx.x == 0) store_shared2(at + ROWS * 8, {0.f, 0.f});
    }
    // By one lane of four. s < 2^24: in two pieces, for a conversion to 64 bits holds a quarter of the multiprocessor for 64 cycles
    FUSED_FN void add(uint32_t row, float s) const {
        const float high = fmaf(s, 0x1p-5f, kRound), rest = fmaf(high - kRound, -32.f, s);
        const int64_t v = (static_cast<int64_t>(static_cast<int32_t>(bits(high) - kRoundBits)) << 31)
                          + static_cast<int64_t>(__float2int_rn(rest * 0x1p26f));
        asm volatile("{ .reg .pred p;\n setp.eq.u32 p, %2, 0;\n @p red.relaxed.cta.shared.add.u64 [%0], %1; }"
                     :: "r"(at + row * 8), "l"(v), "r"(threadIdx.x & 3) : "memory");
    }
    // row(i): which of all rows the block's i-th is
    template <class Row> FUSED_FN void through(char* squares, const Row& row, uint32_t rows) const {
        const uint32_t lane = threadIdx.x & 31;
        uint32_t before;
        asm volatile("fence.acq_rel.cta;" ::: "memory");
        asm volatile("{ .reg .pred p;\n setp.eq.u32 p, %2, 0;\n mov.u32 %0, 0;\n"
                     " @p atom.acq_rel.cta.shared.add.u32 %0, [%1], 1; }"
                     : "=&r"(before) : "r"(at + ROWS * 8), "r"(lane) : "memory");
        if (lanes_that(before == blockDim.x / 32 - 1) == 0) return;
        for (uint32_t r = lane; r < rows; r += 32) {
            uint64_t v;
            asm volatile("ld.shared.u64 %0, [%1];" : "=l"(v) : "r"(at + r * 8) : "memory");
            add_to_counter(squares + static_cast<uint64_t>(row(r)) * 8, v);
        }
    }
};
// A kernel's share of clearing the sums that a later one adds up again (their reader is done)
FUSED_FN void clear_squares(char* squares, uint32_t first_tile, uint32_t tiles) {
    const uint32_t at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at < tiles * 8) store<uint4>(squares, (first_tile * 8 + at) * 16, uint4{0, 0, 0, 0});
}

// What a product is added to: the residual so far, nothing, or a table like it
enum class Start { kResidual, kNothing, kTable };
// residual += y gain + bias, all in the residual's units; and what goes with it: the operand of the next product, residual x scale
// (by columns), and the rows' sums of squares. T panels, where(t): {panel of columns, tile}; every SCALES-th has the same columns.
// What it reads is sent for when it is made.
template <int T, int SCALES, bool BIAS = false, Start START = Start::kResidual>
struct ResidualPanels {
    char* at[T]; uint32_t panel[T], tile[T]; bool real[T];
    uint32_t old[T][4], by[SCALES][4], more[SCALES][4];
    template <class Where>
    FUSED_FN ResidualPanels(const Where& where, const bool (&real_)[T], char* residual, const char* scale, uint32_t all_tiles,
                            const char* bias = nullptr, const char* table = nullptr) {
        const int mine = (threadIdx.x & 3) * 16;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const uint2 w = where(t);
            panel[t] = w.x; tile[t] = w.y; real[t] = real_[t];
            at[t] = panel_at(residual, all_tiles, panel[t], tile[t]);
            if (START == Start::kResidual) load_written(old[t], at[t]);
            if (START == Start::kTable) load_written(old[t], panel_at(table, all_tiles, panel[t], tile[t]));
        }
#pragma unroll
        for (int t = 0; t < SCALES; ++t) {
            load_uncached(by[t], scale + panel[t] * 64, mine);
            if (BIAS) load_uncached(more[t], bias + panel[t] * 64, mine);
        }
    }
    // row(t, row of the tile, sum of squares): by all lanes
    template <class Squares>
    FUSED_FN void add(const float (&y)[T][2][4], float gain, char* output, uint32_t all_tiles, const Squares& row) const {
        const uint32_t q = (threadIdx.x & 31) >> 2;
        float s[T][2], x[T][2][4], factor[T][2];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const uint32_t *scale = by[t % SCALES], *bias = more[t % SCALES];
            uint32_t w[4];
            FUSED_FOR_HALVES(h) {
                s[t][h] = 0.f; factor[t][h] = 1.f;
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    float2 r = {0.f, 0.f};
                    if (START != Start::kNothing) r = from_fp16(old[t][2 * h + c]);
                    if (BIAS) r = {r.x + as_float(bias[2 * c]), r.y + as_float(bias[2 * c + 1])};
                    const float a = fmaf(y[t][h][2 * c], gain, r.x), b = fmaf(y[t][h][2 * c + 1], gain, r.y);
                    w[2 * h + c] = to_fp16(a, b);
                    s[t][h] = fmaf(b, b, fmaf(a, a, s[t][h]));
                    x[t][h][2 * c] = a * as_float(scale[2 * c]); x[t][h][2 * c + 1] = b * as_float(scale[2 * c + 1]);
                }
            }
            store_if(real[t], at[t], w);
        }
#pragma unroll
        for (int o = 1; o < 4; o *= 2)
#pragma unroll
            for (int t = 0; t < T; ++t) FUSED_FOR_HALVES(h) s[t][h] = s[t][h] + lane_xor(s[t][h], o);
#pragma unroll
        for (int t = 0; t < T; ++t) FUSED_FOR_HALVES(h) row(t, q + 8 * h, real[t] ? s[t][h] : 0.f);
        store_blocks(x, factor,
                     [&](int t) { return place_in_input(input_unit(output, all_tiles, panel[t] >> 3, tile[t]), panel[t] & 7); },
                     [&](int t) { return real[t]; });
    }
};

// ── INT8 values of an attention ─────────────────────────────────────────────────────
// Of 32 rows x 16 columns, two panels y: [panel][8 columns][lane of the product with the probabilities][8 B], and from `scales`
// on a scale for each panel. (A word takes rows of two lanes, four apart.)
FUSED_FN void store_values(const float (&y)[2][2][4], char* to, uint32_t scales, uint32_t panel) {
    const uint32_t lane = threadIdx.x & 31, q = lane >> 2, j = lane & 3;
    float most = fmaxf(fmaxf(own_largest(y[0][0]), own_largest(y[0][1])), fmaxf(own_largest(y[1][0]), own_largest(y[1][1])));
#pragma unroll
    for (int o = 1; o < 32; o *= 2) most = fmaxf(most, lane_xor(most, o));
    const Quantizer c(most);
    if (lane == 0) store<float>(to, scales + panel * 4, c.scale);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        uint32_t w[2];
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const uint32_t a = c.code(y[t][0][2 * i]) | c.code(y[t][1][2 * i]) << 16;
            const uint32_t b = c.code(y[t][0][2 * i + 1]) | c.code(y[t][1][2 * i + 1]) << 16;
            const uint32_t other = __shfl_xor_sync(0xffffffffu, q & 1 ? a : b, 4);
            w[t] = q & 1 ? other | b << 8 : a | other << 8;
        }
        store<uint2>(to, (panel * 2 + i) * 256 + ((2 * j + (q & 1)) * 4 + (q >> 1)) * 8, uint2{w[0], w[1]});
    }
}
// Four probabilities, x of 0 .. 1, as codes of 0 .. 255
FUSED_FN uint32_t to_uint8(const float (&x)[4]) {
    uint32_t v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = bits(fmaf(x[i], 255.f, kRound));
    return __byte_perm(__byte_perm(v[0], v[1], 0x0040), __byte_perm(v[2], v[3], 0x0040), 0x5410);
}

// ── Partial sums on their way between blocks ────────────────────────────────────────
// Eight numbers in 8 bytes: 7 bits each and a scale of 8 bits (four steps an octave, from 2^-32 on) in the words' upper four. What
// this adds is half a percent of the numbers; what they are sums of has the noise of NVFP4, ten times that. The L2 cache takes some
// 9 bytes a cycle from a multiprocessor: with 16 bits a number the stores were 4 us.
constexpr uint32_t kSevensFrom = (127 - 32) << 2;
FUSED_FN void pack_sevens(uint32_t* w, const float (&x)[8]) {
    const uint32_t up = (bits(own_largest(x) * (1.0001f / 63.f)) + 0x1fffffu) >> 21;
    const uint32_t code = up < kSevensFrom ? 0u : up - kSevensFrom;
    const float inverse = rcp_approx(as_float((code + kSevensFrom) << 21));
    w[0] = code << 28; w[1] = (code >> 4) << 28;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int at = i % 4 * 7;
        w[i / 4] |= (bits(fmaf(x[i], inverse, kRound + 64.f)) << at) & (127u << at);
    }
}
FUSED_FN void add_sevens(float (&sum)[8], const uint32_t* w) {
    const float scale = as_float((((w[0] >> 28) | (w[1] >> 28) << 4) + kSevensFrom) << 21);
    const float by = scale * 128.f, less = scale * -192.f;    // of a number 1 + v / 128
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int at = i % 4 * 7;
        const uint32_t v = (at < 16 ? w[i / 4] << (16 - at) : w[i / 4] >> (at - 16)) & 0x7f0000u;
        sum[i] += fmaf(as_float(v | 0x3f800000u), by, less);
    }
}
// A warp's part of a sum is on its way: counts it, and comes back when all `parts` of them have been
FUSED_FN void meet_the_others(char* count, uint32_t parts) {
    stores_seen();
    if ((threadIdx.x & 31) == 0) asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" :: "l"(count) : "memory");
    while (true) {
        uint32_t n;
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(n) : "l"(count) : "memory");
        if (lanes_that(n >= parts) == 0xffffffffu) return;
    }
}

}  // namespace fused
}  // namespace flash_rt
