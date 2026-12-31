// Softmax attention of one key / value head of 256 for eight query heads, all keys for all queries, on INT8 products.
//
// Queries, keys and values have a scale for 16 rows and 64 columns. A block has UNITS x 16 rows of a head's queries, four warps to
// each 16: first every warp has the scores of a quarter of the keys, then a quarter of the columns of the result. All scores
// lie in shared memory in between, so that a probability is taken once its row's largest score is known, as an 8-bit code
// relative to the largest of 128 keys. Keys, then values pass through a ring of stages of 8 KB, as in pi05_sm89_stream.cuh.
//
// Queries and keys lie as [64 columns][row][64]; values, for a stage of 32 keys, as [16 columns][column % 8][columns c, c + 8][16 keys],
// each 16 keys in the order 2 j, 2 j + 8, 2 j + 1, 2 j + 9 in which the lanes have their probabilities.
#pragma once
#include "pi05_sm89_layers.cuh"

namespace flash_rt {
namespace pi05_fused {
namespace sm89 {

constexpr int kScaleCells = 48;  // scales: [64 columns][kScaleCells], of 16 rows each
FUSED_FN uint64_t value_piece(uint32_t key_cell, uint32_t col) {
    return ((static_cast<uint64_t>(key_cell / 2) * 16 + col / 16) * 8 + (col & 7)) * 64 + (((col >> 3) & 1) * 2 + (key_cell & 1)) * 16;
}

template <int UNITS, int KEY_CHUNKS> struct SharedKeyAttention {  // keys: at most 64 x KEY_CHUNKS
    static constexpr int WARPS = UNITS * 4, THREADS = WARPS * 32, SLOTS = 5, STAGE_BYTES = 8192, KEY_STAGES = 2 * KEY_CHUNKS, STAGES = 4 * KEY_CHUNKS,
                         CELLS = 4 * KEY_CHUNKS;
    static constexpr int GROUPS = (KEY_CHUNKS + 1) / 2;  // of 128 keys, that share the reference of their probabilities' codes
    static constexpr int LANDED_AT = 0, READ_AT = 64, KEY_SCALES_AT = 128, VALUE_SCALES_AT = KEY_SCALES_AT + CELLS * 16,
                         LARGEST_AT = VALUE_SCALES_AT + CELLS * 16;
    static constexpr int SLOTS_AT = (LARGEST_AT + UNITS * GROUPS * 16 * 4 + 127) / 128 * 128, SCORES_AT = SLOTS_AT + SLOTS * STAGE_BYTES,
                         SHARED_BYTES = SCORES_AT + UNITS * CELLS * 512;
    static_assert(SHARED_BYTES <= 101376, "more shared memory than a block can have");
    static constexpr float kCodes = 254.9f;  // with the rounding of kLift and of the code still under 256
    static constexpr float kLift = 4096.f;   // makes scores positive, whose bits are then in their order

    uint32_t tid, lane, unit, shared;

    FUSED_FN uint32_t slot_at(uint32_t slot) const { return shared + SLOTS_AT + slot * STAGE_BYTES; }
    FUSED_FN void send(uint32_t stage, uint32_t slot, const char* key, const char* value, uint32_t rows) const {
        // Keys: 64 rows of two blocks of columns; values: 32 keys of all columns. Pieces of 512 bytes, one for a warp's instruction.
        each<(16 + WARPS - 1) / WARPS>([&](auto n) {
            const uint32_t i = (tid >> 5) + n * WARPS;
            const bool mine = i < 16;
            const char* from = stage < KEY_STAGES
                                   ? key + (static_cast<uint64_t>((stage & 1) * 2 + (i >> 3)) * rows + (stage >> 1) * 64 + (i & 7) * 8) * 64
                                   : value + (static_cast<uint64_t>(stage - KEY_STAGES) * 16 + i) * 512;
            copy16_in(slot_at(slot) + i * 512 + in_rows<64>(lane >> 2, lane & 3), from + lane * 16, 16, mine);
        });
        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(shared + LANDED_AT + slot * 8) : "memory");
    }
    FUSED_FN void wait_landed(uint32_t slot, uint32_t parity) const {
        uint32_t there;
        do
            asm volatile("{ .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p; }"
                         : "=r"(there)
                         : "r"(shared + LANDED_AT + slot * 8), "r"(parity)
                         : "memory");
        while (!there);
    }
    FUSED_FN void have_read(uint32_t slot) const {
        asm volatile("{ .reg .pred p;\n setp.eq.u32 p, %1, 0;\n @p red.relaxed.cta.shared.add.u32 [%0], 1; }" ::"r"(shared + READ_AT + slot * 4),
                     "r"(lane)
                     : "memory");
    }
    FUSED_FN void wait_read(uint32_t slot, uint32_t times) const {
        while (look_at_count(shared + READ_AT + slot * 4) < times * WARPS) {}
    }

    // first_row: of the block's queries; key_rows: how many keys there are; output_weight: of the 2048 columns of all heads
    FUSED_FN void run(uint32_t rows, uint32_t key_rows, uint32_t first_row, uint32_t head, const char* query, const char* key, const char* value,
                      const float* query_scale, const float* key_scale, const float* value_scale, const float* output_weight, const Operand& output) {
        tid = threadIdx.x;
        lane = tid & 31;
        unit = tid >> 7;
        const uint32_t z = (tid >> 5) & 3, lanes8 = lane & 7, matrix = lane >> 3, q = lane >> 2, two = (lane & 3) << 1;
        shared = shared_address(block_memory);
        if (tid < SLOTS) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(shared + LANDED_AT + tid * 8), "r"(THREADS) : "memory");
            store_shared(shared + READ_AT + tid * 4, 0u);
        }
        each<2>([&](auto n) {
            const uint32_t i = tid + n * THREADS;
            if (i < uint32_t(CELLS)) {
                store_shared4(shared + KEY_SCALES_AT + i * 16,
                              {key_scale[i], key_scale[i + kScaleCells], key_scale[i + 2 * kScaleCells], key_scale[i + 3 * kScaleCells]});
                store_shared4(shared + VALUE_SCALES_AT + i * 16,
                              {value_scale[i], value_scale[i + kScaleCells], value_scale[i + 2 * kScaleCells], value_scale[i + 3 * kScaleCells]});
            }
            const uint32_t j = tid + n * THREADS;
            if (j < uint32_t(UNITS * GROUPS * 16)) store_shared(shared + LARGEST_AT + j * 4, 0u);
        });
        // The queries, by way of the scores' place
        const uint32_t unit_row = first_row + unit * 16;
        FUSED_ROLLED
        for (uint32_t i = tid & 127; i < 256; i += 128)
            copy16_in(shared + SCORES_AT + unit * 4096 + (i >> 6) * 1024 + in_rows<64>((i >> 2) & 15, i & 3),
                      query + ((static_cast<uint64_t>(head * 4 + (i >> 6)) * rows + unit_row + ((i >> 2) & 15)) * 64 + (i & 3) * 16));
        copies_end();
        copies_wait<0>();
        block_barrier();
        uint32_t a[8][4];
        each<8>([&](auto k) {
            load_matrices(a[k],
                          shared + SCORES_AT + unit * 4096 + k / 2 * 1024 + in_rows<64>(lanes8 + ((matrix & 1) << 3), 2 * (k % 2) + (matrix >> 1)));
        });
        float by_query[4];
        each<4>([&](auto d) { by_query[d] = load<float>(query_scale, ((head * 4 + d) * kScaleCells + unit_row / 16) * 4ull); });
        uint32_t start[4];
        each<4>([&](auto i) { start[i] = computed_here(kRoundBits); });
        FUSED_ROLLED
        for (uint32_t s = 0; s < uint32_t(SLOTS - 1); ++s) send(s, s, key, value, rows);
        block_barrier();
        uint32_t slot = 0, uses = 0, before = SLOTS - 1;
        const uint32_t scores_at = shared + SCORES_AT + unit * (CELLS * 512) + lane * 16;
        const auto next_stage = [&](uint32_t stage) {  // behind a stage's products: the slot before it takes the stage SLOTS - 1 further on
            have_read(slot);
            if (stage + SLOTS - 1 < uint32_t(STAGES)) {
                const uint32_t times = before > slot ? uses : uses + 1;
                wait_read(before, times);
                send(stage + SLOTS - 1, before, key, value, rows);
            }
            before = slot;
            if (++slot == uint32_t(SLOTS)) {
                slot = 0;
                ++uses;
            }
        };
        // ---- Scores: of the warp's 16 queries and 16 of each 64 keys
        float most[2] = {0.f, 0.f};
        FUSED_ROLLED
        for (uint32_t chunk = 0; chunk < uint32_t(KEY_CHUNKS); ++chunk) {
            const uint32_t cell = chunk * 4 + z;
            const float4 k4 = load_shared4(shared + KEY_SCALES_AT + cell * 16);
            const float by[4] = {k4.x * by_query[0], k4.y * by_query[1], k4.z * by_query[2], k4.w * by_query[3]};
            const float off = ((by[0] + by[1]) + (by[2] + by[3])) * -kRound;
            float s[2][4];
            each<8>([&](auto i) { s[i / 4][i % 4] = off; });
            each<2>([&](auto e) {
                const uint32_t stage = chunk * 2 + e;
                wait_landed(slot, uses & 1);
                const uint32_t at = slot_at(slot) + in_rows<64>(z * 16 + lanes8 + ((matrix >> 1) << 3), matrix & 1),
                               at2 = slot_at(slot) + in_rows<64>(z * 16 + lanes8 + ((matrix >> 1) << 3), 2 + (matrix & 1));
                uint32_t b[4][4];
                each<2>([&](auto d) {
                    load_matrices(b[2 * d], at + d * 4096);
                    load_matrices(b[2 * d + 1], at2 + d * 4096);
                });
                each<2>([&](auto d) {
                    uint32_t t[2][4];
                    each<2>([&](auto c) {
                        const uint32_t w[2] = {b[2 * d][c * 2], b[2 * d][c * 2 + 1]};
                        mma_int8(t[c], a[(e * 2 + d) * 2], w, start);
                        mma_int8(t[c], a[(e * 2 + d) * 2 + 1], &b[2 * d + 1][c * 2]);
                    });
                    each<8>([&](auto i) {
                        float& x = s[i / 4][i % 4];
                        x = fmaf(as_float(t[i / 4][i % 4]), by[e * 2 + d], x);
                    });
                });
                next_stage(stage);
            });
            const uint32_t k0 = cell * 16 + two;
            each<4>([&](auto i) {
                if (k0 + (i / 2) * 8 + i % 2 >= key_rows) {
                    s[i / 2][i % 2] = kMinusInfinity;
                    s[i / 2][2 + i % 2] = kMinusInfinity;
                }
            });
            const uint4 w = {to_fp16(s[0][0], s[0][1]), to_fp16(s[1][0], s[1][1]), to_fp16(s[0][2], s[0][3]), to_fp16(s[1][2], s[1][3])};
            store_shared_words4(scores_at + cell * 512, w);
            each<2>([&](auto h) {
                const float2 y = from_fp16(h ? w.z : w.x), z = from_fp16(h ? w.w : w.y);
                most[h] = fmaxf(most[h], fmaxf(fmaxf(y.x, y.y), fmaxf(z.x, z.y)) + kLift);
            });  // of the rounded scores: no probability is above 1
            if ((chunk & 1) || chunk + 1 == uint32_t(KEY_CHUNKS))
                each<2>([&](auto h) {
                    largest_if((lane & 3) == 0, shared + LARGEST_AT + ((unit * GROUPS + (chunk >> 1)) * 16 + q + 8 * h) * 4,
                               largest_of_4_lanes(most[h]));
                    most[h] = 0.f;
                });
        }
        block_barrier();
        // ---- The result's 64 columns: all keys
        float of[GROUPS][2], top[2] = {0.f, 0.f}, total[2] = {0.f, 0.f}, out[8][4];
        each<32>([&](auto i) { out[i / 4][i % 4] = 0.f; });
        each<GROUPS * 2>([&](auto i) {
            of[i / 2][i % 2] = load_shared(shared + LARGEST_AT + ((unit * GROUPS + i / 2) * 16 + q + 8 * (i % 2)) * 4);
            top[i % 2] = fmaxf(top[i % 2], of[i / 2][i % 2]);
        });
        each<GROUPS>([&](auto g) {
            constexpr int kSteps = g == GROUPS - 1 && KEY_CHUNKS % 2 ? 2 : 4;
            float by_value[2 * kSteps], widest = 0.f;
            uint32_t t[8][4];
            float sum[2] = {0.f, 0.f};
            each<2 * kSteps>([&](auto i) {
                by_value[i] = load_shared(shared + VALUE_SCALES_AT + (g * 8 + i) * 16 + z * 4);
                if (g * 8 + i < (key_rows + 15) / 16) widest = fmaxf(widest, by_value[i]);
            });
            const float to_code = rcp_approx(widest) * kCodes;
            each<kSteps>([&](auto step) {
                const uint32_t stage = KEY_STAGES + g * 4 + step;
                float x[2][8];
                uint32_t code[4];
                each<2>([&](auto c) {
                    const uint4 w = load_shared_words4(scores_at + (g * 8 + step * 2 + c) * 512);
                    const float2 y[4] = {from_fp16(w.x), from_fp16(w.y), from_fp16(w.z), from_fp16(w.w)};
                    each<8>([&](auto i) { x[i / 4][c * 4 + i % 4] = i % 2 ? y[i / 2].y : y[i / 2].x; });
                });
                each<2>([&](auto h) {
                    const float down = kLift - of[g][h];
                    each<8>([&](auto i) { x[h][i] = exp2_approx(x[h][i] + down); });
                    each<4>([&](auto i) { sum[h] = sum[h] + (x[h][2 * i] + x[h][2 * i + 1]); });
                    each<2>([&](auto c) {
                        const float w = by_value[step * 2 + c] * to_code;
                        const auto as_code = [&](auto i) {
                            return bits(fmaf(x[h][4 * c + i], w, code_rounding(4 * c + i)));
                        };  // keys 2 j, 2 j + 1, 2 j + 8, 2 j + 9
                        const uint32_t even = __byte_perm(as_code(Index<0>{}), as_code(Index<2>{}), 0x0051),
                                       odd = __byte_perm(as_code(Index<1>{}), as_code(Index<3>{}), 0x0051);
                        code[2 * c + h] = __byte_perm(even, odd, 0x5410);
                    });
                });
                wait_landed(slot, uses & 1);
                const uint32_t at = slot_at(slot) + z * 2048 + in_rows<64>(lanes8, 2 * (matrix >> 1) + (matrix & 1));
                uint32_t b[4][4];
                each<4>([&](auto c) { load_matrices(b[c], at + c * 512); });
                each<8>([&](auto c) {
                    if constexpr (step == 0) {
                        each<4>([&](auto i) { t[c][i] = start[i]; });
                    }
                    mma_uint8_int8(t[c], code, &b[c / 2][c % 2 * 2]);
                });
                next_stage(stage);
            });
            each<2>([&](auto h) {
                const float share = exp2_approx(of[g][h] - top[h]), by = widest * (1.f / kCodes) * share, off = by * -kRound;
                total[h] = fmaf(sum[h], share, total[h]);
                each<16>([&](auto i) {
                    float& o = out[i / 2][2 * h + i % 2];
                    o = fmaf(as_float(t[i / 2][2 * h + i % 2]), by, o);
                });
                each<16>([&](auto i) {
                    float& o = out[i / 2][2 * h + i % 2];
                    o = o + off;
                });
            });
        });
        // ---- The next product's operand
        block_barrier();
        const uint32_t codes_at = shared + SLOTS_AT + (unit * 4 + z) * 1024;
        float2 w[8];
        each<8>([&](auto c) { w[c] = load<float2>(output_weight, ((head * 4 + z) * 64 + c * 8 + two) * 4ull); });
        each<2>([&](auto h) {
            const float inverse = rcp_approx(sum_over_4_lanes(total[h]));
            float m = 0.f;
            each<16>([&](auto i) {
                float& o = out[i / 2][2 * h + i % 2];
                o = o * inverse * (i % 2 ? w[i / 2].y : w[i / 2].x);
                m = fmaxf(m, fabsf(o));
            });
            const Quantizer y(largest_of_4_lanes(m));
            const uint32_t row = unit_row + q + 8 * h;
            if ((lane & 3) == 0) output.scales[output.scale_at(row, head * 4 + z)] = y.scale;
            each<8>([&](auto c) {
                store_shared(codes_at + (q + 8 * h) * 64 + c * 8 + two, static_cast<uint16_t>(y.codes(out[c][2 * h], out[c][2 * h + 1])));
            });
        });
        block_barrier();  // 64 pieces of 16 bytes for a warp: 16 rows
        each<2>([&](auto n) {
            const uint32_t i = lane + n * 32;
            store(output.codes, output.piece_at(unit_row + (i >> 2), (head * 4 + z) * 64 + (i & 3) * 16), load_shared_words4(codes_at + i * 16));
        });
    }
};

}  // namespace sm89
}  // namespace pi05_fused
}  // namespace flash_rt
