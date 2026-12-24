// Softmax attention of BF16 or INT8 queries, keys and values with INT8 output (a scale per row and 64 columns). A block has some
// query rows of one head and every key; a warp 16 of the rows. Attention takes the softmax to base 2: the queries' scale includes
// log2(e). Rows of 64 or 128 bytes lie in shared memory with their 16-byte pieces exchanged (in_rows).
#pragma once
#include "groot_n17_sm89_int8_product.cuh"

namespace flash_rt {
namespace groot_n17_fused {
namespace sm89 {

constexpr float kMinusInfinity = -__builtin_huge_valf();

// ROWS rows of ROW_BYTES from `from` on, `pitch` bytes apart, to shared memory at `to`: the copies are dealt over the block's
// threads; rows from `limit` on are left out.
template <int THREADS, int ROW_BYTES, int ROWS> FUSED_FN void rows_in(uint32_t to, const char* from, uint32_t pitch, uint32_t limit = ROWS) {
    constexpr uint32_t kAcross = ROW_BYTES / 16;
    FUSED_ROLLED for (uint32_t n = threadIdx.x; n < min(limit, uint32_t(ROWS)) * kAcross; n += THREADS)
        copy16_in(to + in_rows<ROW_BYTES>(n / kAcross, n % kAcross), from + static_cast<uint64_t>(n / kAcross) * pitch + n % kAcross * 16);
}
// A lane's quarter of a row of HEAD outputs, columns 8 i + 2 j, + 1 (j: its number % 4): INT8 codes to shared memory, eight of its
// neighbours' beside them, the scale to scales[row]
template <int HEAD> FUSED_FN void put_attention_row(const float (&x)[HEAD / 4], uint32_t lane, uint32_t row, uint32_t to, float* scales) {
    const Quantizer q(largest_of_lanes(own_largest(x), 4));
    if ((lane & 3) == 0) scales[row] = q.scale;
    each<HEAD / 8>(
        [&](auto i) { store_shared(to + row * (HEAD + 16) + 8 * i + ((lane & 3) << 1), static_cast<uint16_t>(q.codes(x[2 * i], x[2 * i + 1]))); });
}
template <int THREADS, int HEAD, int ROWS> FUSED_FN void put_attention_out(uint32_t from, char* output, uint32_t pitch) {  // behind a barrier
    constexpr uint32_t kAcross = HEAD / 16;
    FUSED_ROLLED for (uint32_t n = threadIdx.x; n < ROWS * kAcross; n += THREADS)
        store(output, static_cast<uint64_t>(n / kAcross) * pitch + n % kAcross * 16,
              load_shared_words4(from + n / kAcross * (HEAD + 16) + n % kAcross * 16));
}

// 16 query rows of a head of 64 over keys that come KEYS at a time. The largest score so far is the softmax's reference; when it
// grows, what has been added up is scaled down.
template <int KEYS> struct RunningAttention {
    static constexpr int HEAD = 64, ROW = 128;                // bytes of a row
    uint32_t lane, quarter, query[HEAD / 16][4];
    float out[HEAD / 8][4], largest[2], total[2];             // of the lane's rows q, q + 8 (q: its number / 4)

    FUSED_FN RunningAttention() {
        lane = threadIdx.x & 31; quarter = lane >> 3; each<HEAD / 8 * 4>([&](auto i) { out[i / 4][i % 4] = 0.f; });
        largest[0] = largest[1] = kMinusInfinity; total[0] = total[1] = 0.f;
    }
    FUSED_FN uint32_t row(int h) const { return (threadIdx.x >> 5) * 16 + (lane >> 2) + 8 * h; }        // in the block
    FUSED_FN void take_queries(uint32_t at) {
        each<HEAD / 16>([&](auto d) {
            load_matrices(query[d], at + in_rows<ROW>((threadIdx.x >> 5) * 16 + (lane & 7) + ((quarter & 1) << 3), 2 * d + (quarter >> 1)));
        });
    }
    // score(k, s): the score s of a query and key k of these, scaled, or minus infinity
    template <class Score> FUSED_FN void take(uint32_t keys_at, uint32_t values_at, const Score& score) {
        float s[KEYS / 8][4]; uint32_t weights[KEYS / 8][2]; each<KEYS / 8 * 4>([&](auto i) { s[i / 4][i % 4] = 0.f; });
        each<HEAD / 16>([&](auto d) {
            const uint32_t at = keys_at + in_rows<ROW>((lane & 7) + ((quarter >> 1) << 3), 2 * d + (quarter & 1));
            each<KEYS / 16>([&](auto k) {
                uint32_t b[4];
                load_matrices(b, at + k * 16 * ROW);
                mma_bf16(s[2 * k], query[d], b);
                mma_bf16(s[2 * k + 1], query[d], b + 2);
            });
        });
        each<2>([&](auto h) {
            float x[KEYS / 4]; each<KEYS / 4>([&](auto i) { x[i] = score(((lane & 3) << 1) + 8 * (i / 2) + i % 2, s[i / 2][2 * h + i % 2]); });
            float m = x[0]; each<KEYS / 4 - 1>([&](auto i) { m = fmaxf(m, x[i + 1]); });
            m = fmaxf(largest[h], largest_of_lanes(m, 4)); const float shrink = exp2_approx(largest[h] - m); largest[h] = m;
            each<HEAD / 4>([&](auto i) { float& o = out[i / 2][2 * h + i % 2]; o = o * shrink; });
            each<KEYS / 4>([&](auto i) { x[i] = exp2_approx(x[i] - m); });
            total[h] = fmaf(total[h], shrink, x[0] + x[1]); each<KEYS / 8 - 1>([&](auto i) { total[h] = total[h] + (x[2 * i + 2] + x[2 * i + 3]); });
            each<KEYS / 8>([&](auto i) { weights[i][h] = to_bf16(x[2 * i], x[2 * i + 1]); });
        });
        each<KEYS / 16>([&](auto k) {
            const uint32_t a[4] = {weights[2 * k][0], weights[2 * k][1], weights[2 * k + 1][0], weights[2 * k + 1][1]};
            each<HEAD / 16>([&](auto d) {
                uint32_t b[4];
                load_matrices_transposed(b, values_at + in_rows<ROW>((lane & 7) + ((quarter & 1) << 3), 2 * d + (quarter >> 1)) + k * 16 * ROW);
                mma_bf16(out[2 * d], a, b);
                mma_bf16(out[2 * d + 1], a, b + 2);
            });
        });
    }
    FUSED_FN void put(uint32_t to, float* scales) const {     // scales: from the block's first row on
        each<2>([&](auto h) {
            float sum = total[h], x[HEAD / 4]; sum = sum + lane_xor(sum, 1); sum = sum + lane_xor(sum, 2); const float inverse = rcp_approx(sum);
            each<HEAD / 4>([&](auto i) { x[i] = out[i / 2][2 * h + i % 2] * inverse; }); put_attention_row<HEAD>(x, lane, row(h), to, scales);
        });
    }
};

// What turns a probability's code into the second byte of a float: 1.5 * 2^15, and a fraction that is cut off. The fractions of 16
// keys are spread evenly: small probabilities, most of them under half a code, are then right in their sum rather than all zero.
constexpr float code_rounding(int key) {
    const int spread = (key & 1) << 3 | (key & 2) << 1 | (key & 4) >> 1 | (key & 8) >> 3;
    return 49152.f + (static_cast<float>(spread) + 0.5f) / 16.f;
}

// The same on INT8 products: queries, keys and values with a scale per 16 rows, keys that come 64 at a time. Their probabilities are
// taken relative to the largest score of the 64 and become unsigned codes; the largest score so far is the softmax's reference here,
// too. Values lie as [dimension][key], the keys of each 16 in the order 2 j, 2 j + 8, 2 j + 1, 2 j + 9.
struct RunningAttentionInt8 {
    static constexpr int HEAD = 64, KEYS = 64;
    uint32_t lane, quarter, row8, query[HEAD / 32][4]; float query_scale;
    float out[HEAD / 8][4], largest[2], total[2];             // of the lane's rows q, q + 8 (q: its number / 4)
    float units[2];                                           // of the codes added up: kRound comes off their sum at the end

    FUSED_FN RunningAttentionInt8() {
        lane = threadIdx.x & 31; quarter = lane >> 3; row8 = lane & 7; each<HEAD / 8 * 4>([&](auto i) { out[i / 4][i % 4] = 0.f; });
        largest[0] = largest[1] = kMinusInfinity; total[0] = total[1] = units[0] = units[1] = 0.f;
    }
    FUSED_FN uint32_t row(int h) const { return (threadIdx.x >> 5) * 16 + (lane >> 2) + 8 * h; }        // in the block
    // Rows of 64 bytes at `at` in shared memory; scale: of the warp's 16, times log2(e) and the root of the head's width
    FUSED_FN void take_queries(uint32_t at, float scale) {
        each<HEAD / 32>([&](auto k) {
            load_matrices(query[k], at + in_rows<HEAD>((threadIdx.x >> 5) * 16 + row8 + ((quarter & 1) << 3), 2 * k + (quarter >> 1)));
        });
        query_scale = scale;
    }
    FUSED_FN void take(uint32_t keys_at, uint32_t values_at, uint32_t key_scales, uint32_t value_scales) {
        uint32_t from[KEYS / 32], start[4];                   // from: of a matrix load, in keys and values alike
        each<KEYS / 32>([&](auto k) { from[k] = in_rows<64>(row8 + ((quarter >> 1) << 3), 2 * k + (quarter & 1)); });
        each<4>([&](auto i) { start[i] = computed_here(kRoundBits); });
        float by_key[KEYS / 16], by_value[KEYS / 16], widest = 0.f;
        each<KEYS / 32>([&](auto i) {
            const float2 k = load_shared2(key_scales + 8 * i), v = load_shared2(value_scales + 8 * i);
            by_key[2 * i] = k.x * query_scale; by_key[2 * i + 1] = k.y * query_scale; by_value[2 * i] = v.x; by_value[2 * i + 1] = v.y;
            widest = fmaxf(widest, fmaxf(v.x, v.y));
        });
        const float to_code = rcp_approx(widest) * 255.f;     // a probability's code includes the scale of its value
        each<KEYS / 16>([&](auto i) { by_value[i] = by_value[i] * to_code; });
        float x[2][KEYS / 4], here[2], unit[2]; uint32_t a[KEYS / 32][4];          // the scores; the largest of these keys'
        each<KEYS / 16>([&](auto g) {
            uint32_t b[HEAD / 32][4]; const float off = -kRound * by_key[g];
            each<HEAD / 32>([&](auto k) { load_matrices(b[k], keys_at + from[k] + g * 16 * HEAD); });
            each<2>([&](auto c) {
                uint32_t t[4];
                const uint32_t w[2] = {b[0][2 * c], b[0][2 * c + 1]};
                mma_int8(t, query[0], w, start);
                mma_int8(t, query[1], &b[1][2 * c]);
                each<4>([&](auto i) { x[i / 2][4 * g + 2 * c + i % 2] = fmaf(as_float(t[i]), by_key[g], off); });
            });
        });
        each<2>([&](auto h) { here[h] = x[h][0]; each<KEYS / 4 - 1>([&](auto i) { here[h] = fmaxf(here[h], x[h][i + 1]); }); });
        each<2>([&](auto o) { each<2>([&](auto h) { here[h] = fmaxf(here[h], lane_xor(here[h], 1 << o)); }); });
        each<2>([&](auto h) {
            each<KEYS / 4>([&](auto i) { x[h][i] = exp2_approx(x[h][i] - here[h]); });
            each<KEYS / 16>([&](auto g) {
                const auto code = [&](auto i) { return bits(fmaf(x[h][4 * g + i], by_value[g], code_rounding(4 * g + i))); };       // the second byte
                const uint32_t even = __byte_perm(code(std::integral_constant<int, 0>{}), code(std::integral_constant<int, 2>{}), 0x0051);
                const uint32_t odd = __byte_perm(code(std::integral_constant<int, 1>{}), code(std::integral_constant<int, 3>{}), 0x0051);
                a[g / 2][2 * (g % 2) + h] = __byte_perm(even, odd, 0x5410);
            });
            const float m = fmaxf(largest[h], here[h]), shrink = exp2_approx(largest[h] - m), share = exp2_approx(here[h] - m);
            largest[h] = m; unit[h] = widest * (1.f / 255.f) * share; units[h] = fmaf(units[h], shrink, unit[h]);
            each<HEAD / 4>([&](auto i) { float& o = out[i / 2][2 * h + i % 2]; o = o * shrink; });
            float sum = x[h][0] + x[h][1]; each<KEYS / 8 - 1>([&](auto i) { sum = sum + (x[h][2 * i + 2] + x[h][2 * i + 3]); });
            total[h] = fmaf(total[h], shrink, sum * share);
        });
        each<HEAD / 16>([&](auto d) {
            uint32_t b[KEYS / 32][4]; each<KEYS / 32>([&](auto k) { load_matrices(b[k], values_at + from[k] + d * 16 * KEYS); });
            each<2>([&](auto c) {
                uint32_t t[4]; each<4>([&](auto i) { t[i] = start[i]; }); each<KEYS / 32>([&](auto k) { mma_uint8_int8(t, a[k], &b[k][2 * c]); });
                each<4>([&](auto i) { float& o = out[2 * d + c][i]; o = fmaf(as_float(t[i]), unit[i / 2], o); });
            });
        });
    }
    // Rows q, q + 8, columns 8 c + 2 j, + 1 (j: the lane's number % 4)
    FUSED_FN void put(uint32_t to, float* scales) const {
        each<2>([&](auto h) {
            float sum = total[h], x[HEAD / 4]; sum = sum + lane_xor(sum, 1); sum = sum + lane_xor(sum, 2);
            const float inverse = rcp_approx(sum), off = units[h] * -kRound;
            each<HEAD / 4>([&](auto i) { x[i] = (out[i / 2][2 * h + i % 2] + off) * inverse; }); put_attention_row<HEAD>(x, lane, row(h), to, scales);
        });
    }
};

}  // namespace sm89
}  // namespace groot_n17_fused
}  // namespace flash_rt
