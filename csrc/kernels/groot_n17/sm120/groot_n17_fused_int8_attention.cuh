// Softmax attention of BF16 or INT8 queries, keys and values with INT8 output (a scale per row and 64 columns). A block has some
// query rows of one head and every key; a warp 16 of the rows. Attention takes the softmax to base 2: the queries' scale
// includes log2(e).
#pragma once
#include "../../fused_sm120/fused_ops.cuh"

namespace flash_rt {
namespace fused {
namespace groot_n17 {

constexpr float kMinusInfinity = -__builtin_huge_valf();

// How 64 head dimensions of consecutive rows, eight pieces of 16 bytes each, lie in shared memory, so that the eight rows a
// matrix load reads are in different banks: rows a piece apart, or with the pieces exchanged by the row's number (as the
// bulk copies lay them down).
struct SpacedRows {
    static constexpr int STRIDE = 144;
    FUSED_FN static uint32_t at(uint32_t row, uint32_t piece) { return row * STRIDE + piece * 16; }
};
struct SwizzledRows {
    static constexpr int STRIDE = 128;
    FUSED_FN static uint32_t at(uint32_t row, uint32_t piece) { return row * STRIDE + ((piece ^ (row & 7)) << 4); }
};

// A lane's quarter of a row of HEAD outputs: its INT8 codes to the box at `to` in shared memory, its scale to scales[row]
template <int HEAD>
FUSED_FN void put_attention_row(const float (&x)[HEAD / 4], uint32_t lane, uint32_t row, uint32_t to, float* scales) {
    const Quantizer q(largest_magnitude(x));
    if ((lane & 3) == 0) scales[row] = q.scale;
#pragma unroll
    for (int i = 0; i < HEAD / 8; ++i)
        store_shared(to + in_box<HEAD, 1>(row, row & 7, i / 2) + 8 * (i % 2) + ((lane & 3) << 1),
                     static_cast<uint16_t>(q.codes(x[2 * i], x[2 * i + 1])));
}

// 16 query rows of a head of 64 over keys that come KEYS at a time. The largest score so far is the softmax's reference; when
// it grows, what has been added up is scaled down.
template <int KEYS, class Rows>
struct RunningAttention {
    static constexpr int HEAD = 64;
    uint32_t lane, quarter;
    uint32_t query[HEAD / 16][4];
    float out[HEAD / 8][4], largest[2], total[2];             // of the lane's rows q, q + 8 (q: its number / 4)

    FUSED_FN RunningAttention() {
        lane = threadIdx.x & 31; quarter = lane >> 3;
#pragma unroll
        for (int i = 0; i < HEAD / 8 * 4; ++i) out[i / 4][i % 4] = 0.f;
        largest[0] = largest[1] = kMinusInfinity; total[0] = total[1] = 0.f;
    }
    FUSED_FN uint32_t row(int h) const { return (threadIdx.x >> 5) * 16 + (lane >> 2) + 8 * h; }        // in the block
    // score(h, k, s): the score s of row(h) and key k of these, scaled, or minus infinity
    template <class Score> FUSED_FN void take(uint32_t keys_at, uint32_t values_at, const Score& score) {
        float s[KEYS / 8][4];
#pragma unroll
        for (int i = 0; i < KEYS / 8 * 4; ++i) s[i / 4][i % 4] = 0.f;
#pragma unroll
        for (int d = 0; d < HEAD / 16; ++d) {
            const uint32_t at = keys_at + Rows::at((lane & 7) + ((quarter >> 1) << 3), 2 * d + (quarter & 1));
#pragma unroll
            for (int k = 0; k < KEYS / 16; ++k) {
                uint32_t b[4];
                load_matrices(b, at + k * 16 * Rows::STRIDE);
                mma_bf16(s[2 * k], query[d], b); mma_bf16(s[2 * k + 1], query[d], b + 2);
            }
        }
        uint32_t weights[KEYS / 8][2];
        FUSED_FOR_HALVES(h) {
            float x[KEYS / 4];
#pragma unroll
            for (int i = 0; i < KEYS / 4; ++i) x[i] = score(h, ((lane & 3) << 1) + 8 * (i / 2) + i % 2, s[i / 2][2 * h + i % 2]);
            float m = x[0];
#pragma unroll
            for (int i = 1; i < KEYS / 4; ++i) m = fmaxf(m, x[i]);
            m = fmaxf(m, lane_xor(m, 1)); m = fmaxf(m, lane_xor(m, 2)); m = fmaxf(largest[h], m);
            const float shrink = exp2_approx(largest[h] - m);
            largest[h] = m;
#pragma unroll
            for (int i = 0; i < HEAD / 4; ++i) out[i / 2][2 * h + i % 2] = out[i / 2][2 * h + i % 2] * shrink;
#pragma unroll
            for (int i = 0; i < KEYS / 4; ++i) x[i] = exp2_approx(x[i] - m);
            total[h] = fmaf(total[h], shrink, x[0] + x[1]);
#pragma unroll
            for (int i = 1; i < KEYS / 8; ++i) total[h] = total[h] + (x[2 * i] + x[2 * i + 1]);
#pragma unroll
            for (int i = 0; i < KEYS / 8; ++i) weights[i][h] = to_bf16(x[2 * i], x[2 * i + 1]);
        }
#pragma unroll
        for (int k = 0; k < KEYS / 16; ++k) {
            const uint32_t a[4] = {weights[2 * k][0], weights[2 * k][1], weights[2 * k + 1][0], weights[2 * k + 1][1]};
#pragma unroll
            for (int d = 0; d < HEAD / 16; ++d) {
                uint32_t b[4];
                load_matrices_transposed(b, values_at + Rows::at((lane & 7) + ((quarter & 1) << 3), 2 * d + (quarter >> 1))
                                                + k * 16 * Rows::STRIDE);
                mma_bf16(out[2 * d], a, b); mma_bf16(out[2 * d + 1], a, b + 2);
            }
        }
    }
    // INT8 codes at `to` in shared memory, a box of rows of HEAD bytes (in_box); the rows' scales to scales[first_row + row]
    FUSED_FN void put(uint32_t to, float* scales, uint32_t first_row) const {
        FUSED_FOR_HALVES(h) {
            float sum = total[h], x[HEAD / 4];
            sum = sum + lane_xor(sum, 1); sum = sum + lane_xor(sum, 2);
            const float inverse = rcp_approx(sum);
#pragma unroll
            for (int i = 0; i < HEAD / 4; ++i) x[i] = out[i / 2][2 * h + i % 2] * inverse;
            put_attention_row<HEAD>(x, lane, row(h), to, scales + first_row);
        }
    }
};

// The same on INT8 products: queries, keys and values with a scale per 16 rows, keys that come 64 at a time. Their probabilities
// are taken relative to the largest score of the 64 and become unsigned codes; the largest score so far is the softmax's
// reference here, too. Values lie as [dimension][key], the keys of each 16 in the order 2 j, 2 j + 8, 2 j + 1, 2 j + 9.
struct RunningAttentionInt8 {
    static constexpr int HEAD = 64, KEYS = 64;
    uint32_t lane, quarter, row8;
    uint32_t query[HEAD / 32][4];
    float query_scale;
    float out[HEAD / 8][4], largest[2], total[2];             // of the lane's rows q, q + 8 (q: its number / 4)
    float units[2];                                           // of the codes added up: kRound comes off their sum at the end

    FUSED_FN RunningAttentionInt8() {
        lane = threadIdx.x & 31; quarter = lane >> 3; row8 = lane & 7;
#pragma unroll
        for (int i = 0; i < HEAD / 8 * 4; ++i) out[i / 4][i % 4] = 0.f;
        largest[0] = largest[1] = kMinusInfinity; total[0] = total[1] = units[0] = units[1] = 0.f;
    }
    FUSED_FN uint32_t row(int h) const { return (threadIdx.x >> 5) * 16 + (lane >> 2) + 8 * h; }        // in the block
    // Rows of 64 bytes at `at` in shared memory; scales: one for each 16 of them, times `by`
    FUSED_FN void take_queries(uint32_t at, uint32_t scales, float by) {
#pragma unroll
        for (int k = 0; k < HEAD / 32; ++k)
            load_matrices(query[k], at + ((threadIdx.x >> 5) * 16 + row8 + ((quarter & 1) << 3)) * HEAD
                                        + (((2 * k + (quarter >> 1)) ^ (row8 >> 1)) << 4));
        query_scale = load_shared(scales + (threadIdx.x >> 5) * 4) * by;
    }
    FUSED_FN void take(uint32_t keys_at, uint32_t values_at, uint32_t key_scales, uint32_t value_scales) {
        uint32_t from[KEYS / 32];                             // of a matrix load, in keys and values alike
#pragma unroll
        for (int k = 0; k < KEYS / 32; ++k)
            from[k] = (row8 + ((quarter >> 1) << 3)) * 64 + (((2 * k + (quarter & 1)) ^ (row8 >> 1)) << 4);
        float by_key[KEYS / 16], by_value[KEYS / 16], widest = 0.f;
#pragma unroll
        for (int i = 0; i < KEYS / 32; ++i) {
            const float2 k = load_shared2(key_scales + 8 * i), v = load_shared2(value_scales + 8 * i);
            by_key[2 * i] = k.x * query_scale; by_key[2 * i + 1] = k.y * query_scale;
            by_value[2 * i] = v.x; by_value[2 * i + 1] = v.y;
            widest = fmaxf(widest, fmaxf(v.x, v.y));
        }
        const float to_code = rcp_approx(widest) * 255.f;     // a probability's code includes the scale of its value
#pragma unroll
        for (int i = 0; i < KEYS / 16; ++i) by_value[i] = by_value[i] * to_code;

        float x[2][KEYS / 4], here[2];                        // the scores, and the largest of these keys'
#pragma unroll
        for (int g = 0; g < KEYS / 16; ++g) {
            uint32_t b[HEAD / 32][4], t[2][4];
#pragma unroll
            for (int k = 0; k < HEAD / 32; ++k) load_matrices(b[k], keys_at + from[k] + g * 16 * HEAD);
            const float off = -kRound * by_key[g];
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                t[c][0] = t[c][1] = t[c][2] = t[c][3] = kRoundBits;
#pragma unroll
                for (int k = 0; k < HEAD / 32; ++k) mma_int8(t[c], query[k], &b[k][2 * c]);
#pragma unroll
                for (int i = 0; i < 4; ++i) x[i >> 1][4 * g + 2 * c + i % 2] = fmaf(as_float(t[c][i]), by_key[g], off);
            }
        }
        FUSED_FOR_HALVES(h) {
            here[h] = x[h][0];
#pragma unroll
            for (int i = 1; i < KEYS / 4; ++i) here[h] = fmaxf(here[h], x[h][i]);
        }
#pragma unroll
        for (int o = 1; o < 4; o *= 2) FUSED_FOR_HALVES(h) here[h] = fmaxf(here[h], lane_xor(here[h], o));

        uint32_t a[KEYS / 32][4];
        float unit[2];
        FUSED_FOR_HALVES(h) {
#pragma unroll
            for (int i = 0; i < KEYS / 4; ++i) x[h][i] = exp2_approx(x[h][i] - here[h]);
            const auto code = [&](int g, int i) { return bits(fmaf(x[h][4 * g + i], by_value[g], kRound)) & 255u; };
#pragma unroll
            for (int g = 0; g < KEYS / 16; ++g)
                a[g / 2][2 * (g % 2) + h] = code(g, 0) | code(g, 2) << 8 | code(g, 1) << 16 | code(g, 3) << 24;
            const float m = fmaxf(largest[h], here[h]);
            const float shrink = exp2_approx(largest[h] - m), share = exp2_approx(here[h] - m);
            largest[h] = m;
            unit[h] = widest * (1.f / 255.f) * share;
            units[h] = fmaf(units[h], shrink, unit[h]);
#pragma unroll
            for (int i = 0; i < HEAD / 4; ++i) out[i / 2][2 * h + i % 2] = out[i / 2][2 * h + i % 2] * shrink;
            float sum = x[h][0] + x[h][1];
#pragma unroll
            for (int i = 1; i < KEYS / 8; ++i) sum = sum + (x[h][2 * i] + x[h][2 * i + 1]);
            total[h] = fmaf(total[h], shrink, sum * share);
        }
#pragma unroll
        for (int d = 0; d < HEAD / 16; ++d) {
            uint32_t b[KEYS / 32][4], t[2][4];
#pragma unroll
            for (int k = 0; k < KEYS / 32; ++k) load_matrices(b[k], values_at + from[k] + d * 16 * KEYS);
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                t[c][0] = t[c][1] = t[c][2] = t[c][3] = kRoundBits;
#pragma unroll
                for (int k = 0; k < KEYS / 32; ++k) mma_uint8_int8(t[c], a[k], &b[k][2 * c]);
#pragma unroll
                for (int i = 0; i < 4; ++i) out[2 * d + c][i] = fmaf(as_float(t[c][i]), unit[i >> 1], out[2 * d + c][i]);
            }
        }
    }
    // As RunningAttention's
    FUSED_FN void put(uint32_t to, float* scales, uint32_t first_row) const {
        FUSED_FOR_HALVES(h) {
            float sum = total[h], x[HEAD / 4];
            sum = sum + lane_xor(sum, 1); sum = sum + lane_xor(sum, 2);
            const float inverse = rcp_approx(sum), off = units[h] * -kRound;
#pragma unroll
            for (int i = 0; i < HEAD / 4; ++i) x[i] = (out[i / 2][2 * h + i % 2] + off) * inverse;
            put_attention_row<HEAD>(x, lane, row(h), to, scales + first_row);
        }
    }
};

}  // namespace groot_n17
}  // namespace fused
}  // namespace flash_rt
