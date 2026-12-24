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
    FUSED_FN Stage stage(uint32_t at) const {
        return {input_ + static_cast<uint64_t>((first + at) * all_tiles + tile0) * kInputUnit,
                weight_ + static_cast<uint64_t>((first + at) * ALL_GROUPS + group0) * kWeightUnit, tiles_ * kInputUnit, 0};
    }
    FUSED_FN void wait_for(uint32_t) const {}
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
        add_some(0, y, gain, output, all_tiles, row);
    }
    // N of the panels, from the given one on
    template <int N, class Squares>
    FUSED_FN void add_some(int first, const float (&y)[N][2][4], float gain, char* output, uint32_t all_tiles,
                           const Squares& row) const {
        const uint32_t q = (threadIdx.x & 31) >> 2;
        float s[N][2], x[N][2][4], factor[N][2];
#pragma unroll
        for (int t = 0; t < N; ++t) {
            const uint32_t *scale = by[(first + t) % SCALES], *bias = more[(first + t) % SCALES];
            uint32_t w[4];
            FUSED_FOR_HALVES(h) {
                s[t][h] = 0.f; factor[t][h] = 1.f;
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    float2 r = {0.f, 0.f};
                    if (START != Start::kNothing) r = from_fp16(old[first + t][2 * h + c]);
                    if (BIAS) r = {r.x + as_float(bias[2 * c]), r.y + as_float(bias[2 * c + 1])};
                    const float a = fmaf(y[t][h][2 * c], gain, r.x), b = fmaf(y[t][h][2 * c + 1], gain, r.y);
                    w[2 * h + c] = to_fp16(a, b);
                    s[t][h] = fmaf(b, b, fmaf(a, a, s[t][h]));
                    x[t][h][2 * c] = a * as_float(scale[2 * c]); x[t][h][2 * c + 1] = b * as_float(scale[2 * c + 1]);
                }
            }
            store_if(real[first + t], at[first + t], w);
        }
#pragma unroll
        for (int o = 1; o < 4; o *= 2)
#pragma unroll
            for (int t = 0; t < N; ++t) FUSED_FOR_HALVES(h) s[t][h] = s[t][h] + lane_xor(s[t][h], o);
#pragma unroll
        for (int t = 0; t < N; ++t) FUSED_FOR_HALVES(h) row(first + t, q + 8 * h, real[first + t] ? s[t][h] : 0.f);
        store_blocks(x, factor, [&](int t) {
            const uint32_t p = panel[first + t];
            return place_in_input(input_unit(output, all_tiles, p >> 3, tile[first + t]), p & 7);
        }, [&](int t) { return real[first + t]; });
    }
};

// ── INT8 values of an attention ─────────────────────────────────────────────────────
// Of 32 rows x 16 columns, two panels y: [panel][8 columns][lane of the product with the probabilities][8 B], and from `scales`
// on a scale for each panel. (A word takes rows of two lanes, four apart.)
FUSED_FN void store_values(const float (&y)[2][2][4], char* to, uint32_t scales, uint32_t panel) {
    warp_barrier();                                           // see store_blocks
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
constexpr uint32_t kSevensFrom = (127 - 32) << 23;
FUSED_FN uint32_t choose_bits(uint32_t mask, uint32_t a, uint32_t b) {           // a's where the mask has ones
    uint32_t y; asm("lop3.b32 %0, %1, %2, %3, 0xCA;" : "=r"(y) : "r"(mask), "r"(a), "r"(b)); return y;
}
FUSED_FN void pack_sevens(uint32_t* w, const float (&x)[8]) {
    const float least = fmaxf(own_largest(x) * (1.0001f / 63.f), 0x1p-32f);
    const uint32_t scale = (bits(least) + 0x1fffffu) & 0xffe00000u, code = scale - kSevensFrom;
    const float inverse = rcp_approx(as_float(scale));
#pragma unroll
    for (int i = 0; i < 2; ++i) {                             // added to 1.5 x 2^23, 2^16, 2^9 a number has its ones in bit 0, 7, 14
        const uint32_t a = bits(fmaf(x[4 * i], inverse, kRound + 64.f)), b = bits(fmaf(x[4 * i + 1], inverse, 0x1.8p16f + 64.5f));
        const uint32_t c = bits(fmaf(x[4 * i + 2], inverse, 0x1.8p9f + 64.5f)), d = bits(fmaf(x[4 * i + 3], inverse, kRound + 64.f));
        const uint32_t low = choose_bits(0xffffc000u, c, choose_bits(0xffffff80u, b, a));
        w[i] = choose_bits(0xf0000000u, i ? code << 3 : code << 7, choose_bits(0xffe00000u, d << 21, low));
    }
}
// sum += what is in w, and too much: `off` adds up of how many scales. take_off() once all of them are in
FUSED_FN void add_sevens(float (&sum)[8], float& off, const uint32_t* w) {
    const float scale = as_float(choose_bits(0x1e000000u, w[1] >> 3, (w[0] >> 7) & 0x1e00000u) + kSevensFrom);
    const uint32_t one = 0x3f800000u;                         // with the seven bits where they are, of 1 + v / 2^7, 2^16, 2^9
    off += scale;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        sum[4 * i] = fmaf(as_float(choose_bits(0x7f0000u, w[i] << 16, one)), scale * 0x1p7f, sum[4 * i]);
        sum[4 * i + 1] = fmaf(as_float(choose_bits(0x3f80u, w[i], one)), scale * 0x1p16f, sum[4 * i + 1]);
        sum[4 * i + 2] = fmaf(as_float(choose_bits(0x1fc000u, w[i], one)), scale * 0x1p9f, sum[4 * i + 2]);
        sum[4 * i + 3] = fmaf(as_float(choose_bits(0x7f0000u, w[i] >> 5, one)), scale * 0x1p7f, sum[4 * i + 3]);
    }
}
FUSED_FN void take_off(float (&sum)[8], float off) {
#pragma unroll
    for (int i = 0; i < 8; ++i) sum[i] = fmaf(off, i % 4 == 1 ? -(0x1p16f + 64.f) : i % 4 == 2 ? -(0x1p9f + 64.f) : -192.f, sum[i]);
}

// Such a part says itself that it is there: none of its words is ever 0, it is written over zeros, and who has read it leaves zeros
// again. So its way to another block is a store and a load, without a fence, a counter and a look at that; and what is there first
// is fetched first. (A word of numbers that are none would be 0, and waited for in vain: it is made 1.)
FUSED_FN void store_part_if(bool ok, char* at, const uint32_t (&x)[2]) {
    asm volatile("{ .reg .pred p;\n setp.ne.u32 p, %2, 0;\n @p st.relaxed.gpu.global.b64 [%0], %1; }"
                 :: "l"(at), "l"(uint64_t(max(x[1], 1u)) << 32 | max(x[0], 1u)), "r"(uint32_t(ok)) : "memory");
}
FUSED_FN void store_part_if(bool ok, char* at, const uint32_t (&x)[4]) {
    asm volatile("{ .reg .pred p;\n .reg .b128 q;\n setp.ne.u32 p, %3, 0;\n mov.b128 q, {%1, %2};\n"
                 " @p st.relaxed.gpu.global.b128 [%0], q; }"
                 :: "l"(at), "l"(uint64_t(max(x[1], 1u)) << 32 | max(x[0], 1u)),
                    "l"(uint64_t(max(x[3], 1u)) << 32 | max(x[2], 1u)), "r"(uint32_t(ok)) : "memory");
}
// One look for a part that is wanted; x stays as it is where it is not
FUSED_FN void look_for_part(bool wanted, uint32_t (&x)[2], const char* at) {
    uint64_t v = uint64_t(x[1]) << 32 | x[0];
    asm volatile("{ .reg .pred p;\n setp.ne.u32 p, %2, 0;\n @p ld.relaxed.gpu.global.b64 %0, [%1]; }"
                 : "+l"(v) : "l"(at), "r"(uint32_t(wanted)) : "memory");
    x[0] = uint32_t(v); x[1] = uint32_t(v >> 32);
}
FUSED_FN void look_for_part(bool wanted, uint32_t (&x)[4], const char* at) {
    uint64_t low = uint64_t(x[1]) << 32 | x[0], high = uint64_t(x[3]) << 32 | x[2];
    asm volatile("{ .reg .pred p;\n .reg .b128 q;\n setp.ne.u32 p, %3, 0;\n mov.b128 q, {%0, %1};\n"
                 " @p ld.relaxed.gpu.global.b128 q, [%2];\n mov.b128 {%0, %1}, q; }"
                 : "+l"(low), "+l"(high) : "l"(at), "r"(uint32_t(wanted)) : "memory");
    x[0] = uint32_t(low); x[1] = uint32_t(low >> 32); x[2] = uint32_t(high); x[3] = uint32_t(high >> 32);
}
FUSED_FN void clear_part_if(bool ok, char* at, const uint32_t (&)[2]) { store_if(ok, at, uint2{0, 0}); }
FUSED_FN void clear_part_if(bool ok, char* at, const uint32_t (&)[4]) { const uint32_t none[4] = {}; store_if(ok, at, none); }
// x [unit][part] from where(unit, part), for the units that has(unit); comes back when the warp has all of them
template <int UNITS, int PARTS, int WORDS, class Where, class Has>
FUSED_FN void take_parts(uint32_t (&x)[UNITS][PARTS][WORDS], const Where& where, const Has& has) {
    constexpr int ALL = UNITS * PARTS;
#pragma unroll
    for (int i = 0; i < ALL * WORDS; ++i) x[i / WORDS / PARTS][i / WORDS % PARTS][i % WORDS] = 0;
    bool all;
#pragma unroll 1
    do {
        all = true;
#pragma unroll
        for (int i = 0; i < ALL; ++i) {
            uint32_t (&part)[WORDS] = x[i / PARTS][i % PARTS];
            look_for_part(has(i / PARTS) && part[0] == 0, part, where(i / PARTS, i % PARTS));
        }
#pragma unroll
        for (int i = 0; i < ALL; ++i) all = all && (x[i / PARTS][i % PARTS][0] != 0 || !has(i / PARTS));
    } while (lanes_that(all) != 0xffffffffu);
#pragma unroll
    for (int i = 0; i < ALL; ++i) clear_part_if(has(i / PARTS), where(i / PARTS, i % PARTS), x[0][0]);
}

}  // namespace fused
}  // namespace flash_rt
