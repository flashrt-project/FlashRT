// Softmax attention of BF16 queries, keys and values with INT8 output (a scale per row and 64 columns). A block has some
// query rows of one head and every key; a warp 16 of the rows. Attention takes the softmax to base 2: the queries' scale
// includes log2(e).
#pragma once
#include "groot_n17_fused_ops.cuh"

namespace flash_rt {
namespace groot_n17_fused {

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
            const Quantizer q(largest_magnitude(x));
            if ((lane & 3) == 0) scales[first_row + row(h)] = q.scale;
#pragma unroll
            for (int i = 0; i < HEAD / 8; ++i)
                store_shared(to + in_box<HEAD, 1>(row(h), row(h) & 7, i / 2) + 8 * (i % 2) + ((lane & 3) << 1),
                             static_cast<uint16_t>(q.codes(x[2 * i], x[2 * i + 1])));
        }
    }
};

}  // namespace groot_n17_fused
}  // namespace flash_rt
