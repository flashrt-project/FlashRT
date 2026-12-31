// The steps of a transformer block of GR00T N1.7's action head on INT4-weight products (groot_n17_sm89_w4_product.cuh).
//
// A step is a product and what is done with its sums, by all warps of a block together: a thread has eight columns of a row, and
// is through in one go.
#pragma once
#include "groot_n17_sm89_w4_product.cuh"

namespace flash_rt {
namespace groot_n17_fused {
namespace sm89 {

FUSED_FN float largest_of_8_lanes(const float (&v)[8]) {
    float m = 0.f;
    each<8>([&](auto i) { m = fmaxf(m, fabsf(v[i])); }); each<3>([&](auto i) { m = fmaxf(m, lane_xor(m, 1 << i)); });
    return m;
}
FUSED_FN float sum_of_8_lanes(float s) { each<3>([&](auto i) { s = s + lane_xor(s, 1 << i); }); return s; }

// INT8 [row][width], FP32 [row][width / 64]. The last bit of the first code of eight, and of a scale, is `bit`: that code is
// rounded to the nearest that has it.
struct Operand { char* codes; char* scales; };
// Eight codes of the 64 that eight neighbouring lanes have, and their scale where `first`
FUSED_FN void put_codes(char* codes, char* scale, uint32_t bit, bool ok, bool first, const float (&x)[8]) {
    const float largest = fmaxf(largest_of_8_lanes(x), 1e-30f), inverse = rcp_approx(largest) * 126.f, odd = static_cast<float>(bit);
    uint32_t code[8];
    code[0] = 2u * bits(fmaf(fmaf(x[0], inverse, -odd), 0.5f, kRound)) + bit;
    each<7>([&](auto i) { code[i + 1] = bits(fmaf(x[i + 1], inverse, kRound)); });
    each<8>([&](auto i) { code[i] &= 255u; });
    store_word_pair_if(ok, codes, code[0] | code[1] << 8 | code[2] << 16 | code[3] << 24, code[4] | code[5] << 8 | code[6] << 16 | code[7] << 24);
    store_word_if(ok && first, scale, bits(largest * (1.f / 126.f)) & ~1u | bit);
}
FUSED_FN void put_operand(const Operand& to, uint32_t bit, bool ok, uint32_t row, uint32_t col, int width, const float (&x)[8]) {
    put_codes(to.codes + static_cast<uint64_t>(row * width + col), to.scales + static_cast<uint64_t>(row * (width / 64) + (col >> 6)) * 4,
              bit, ok, (col & 63) == 0, x);
}
// Eight BF16 numbers, the last bit of the first and of the fifth `bit`: those are rounded to the nearest that has it.
FUSED_FN float4 tagged_bf16(const float (&v)[8], uint32_t bit) {
    const auto pair = [&](float x, float y) { return to_bf16(0.f, y) & 0xffff0000u | ((bits(x) - (bit << 16) + 0x10000u) >> 17 << 1 | bit); };
    return {as_float(pair(v[0], v[1])), as_float(to_bf16(v[2], v[3])), as_float(pair(v[4], v[5])), as_float(to_bf16(v[6], v[7]))};
}

// The sums of the rows of r and r^2, for a norm (groot_n17_sm89_ops.cuh), counted: the low eight bits of either have the number of
// blocks that have added theirs. Nobody clears them: a block keeps what it saw the time before, and takes the difference.
struct RowSums { char* at; uint32_t blocks; };                // blocks: that add to a row
FUSED_FN void add_counted_if(bool ok, const RowSums& to, uint32_t row, float sum, float squares) {
    char* at = to.at + static_cast<uint64_t>(row * kStatsStride);
    add_to_counter_if(ok, at, (round_to_int64(sum * kFixed) << 8) + 1); add_to_counter_if(ok, at + 8, (round_to_int64(squares * kFixed) << 8) + 1);
}

template <int ROWS> struct Steps : Block<ROWS> {
    using B = Block<ROWS>; using B::tid; using B::warp; using B::lane; using B::shared;
    static constexpr int OWN = (ROWS + 3) / 4;                // rows of a block of four that share a tile

    FUSED_FN uint32_t columns_at(uint32_t turn, uint32_t which) const { return shared + B::kColumns + (turn * 2 + which) * (TILE_N * 4); }
    FUSED_FN void of_columns(float (&v)[8], uint32_t turn, uint32_t which, uint32_t col) const {
        each<2>([&](auto i) {
            const float4 x = load_shared4(columns_at(turn, which) + col * 4 + i * 16);
            v[4 * i] = x.x;
            v[4 * i + 1] = x.y;
            v[4 * i + 2] = x.z;
            v[4 * i + 3] = x.w;
        });
    }
    FUSED_FN uint32_t before_at(uint32_t which, uint32_t row) const { return shared + B::kBefore + (which * ROWS + row) * 16; }
    // The norm of every row, to shared memory, once all blocks have added to its sums. which: the place for what was seen
    FUSED_FN void take_norms(const RowSums& sums, uint32_t which, uint32_t turn, int width, float eps) const {
        const uint32_t row = tid - (MULTIPLIERS + 1) * 32; if (row >= uint32_t(ROWS)) return;
        const longlong2 was = load_shared_pair(before_at(which, row)); longlong2 now;
        do now = look_at_counters(sums.at + static_cast<uint64_t>(row * kStatsStride));
        while (((static_cast<uint32_t>(now.x - was.x) ^ sums.blocks) | (static_cast<uint32_t>(now.y - was.y) ^ sums.blocks)) & 255u);
        store_shared_pair(before_at(which, row), now);
        const RowNorm norm = row_norm({(now.x - was.x) >> 8, (now.y - was.y) >> 8}, width, eps);
        store_shared2(shared + B::kRows + (turn * ROWS + row) * 8, {norm.mean, norm.scale});
    }
    // The product; its sums, two arrays of numbers of the block's columns, and the norms are there for all when it is through.
    template <int PER_GROUP>
    FUSED_FN void run(const Product& p, const Product& next, HeldWeights& held, uint32_t turn, const float* first, const float* second,
                      const RowSums& sums, uint32_t which, int width, float eps) const {
        const bool idle = B::tile_of(p) >= p.tiles;
        if (warp < uint32_t(MULTIPLIERS)) {
            if (idle) this->fetch_weights(held, next, B::group_of(next, 0)); else this->template multiply<PER_GROUP>(p, next, held);
        } else {
            float4 x = {0.f, 0.f, 0.f, 0.f}; const bool columns = warp == uint32_t(MULTIPLIERS);
            if (columns) x = load_uncached4((lane < 16 ? first : second) + (lane & 15) * 4);
            if (!idle) this->template bring_operand<PER_GROUP>(p);
            if (columns) store_shared4(columns_at(turn, lane >> 4) + (lane & 15) * 16, x);
            if (sums.at) take_norms(sums, which, turn, width, eps);
        }
        block_barrier();
    }
    // Norm of the operand, projection and bias
    FUSED_FN void normed(float (&v)[8], uint32_t turn) const {
        const uint32_t row = min(tid >> 3, uint32_t(ROWS - 1)), col = (tid & 7) * 8; float c1[8], c2[8];
        const float2 norm = load_shared2(shared + B::kRows + (turn * ROWS + row) * 8);
        this->sums(v, row, col); of_columns(c1, turn, 0, col); of_columns(c2, turn, 1, col);
        each<8>([&](auto i) { v[i] = fmaf(c1[i], -norm.x, fmaf(v[i], norm.y, c2[i])); });
    }
    // .. to BF16 [row][n]
    FUSED_FN void projection(uint32_t turn, uint32_t col0, uint32_t n, uint32_t bit, char* output) const {
        float v[8]; normed(v, turn); const uint32_t row = tid >> 3;
        store_pairs_if(row < uint32_t(ROWS), output + (static_cast<uint64_t>(row) * n + col0 + (tid & 7) * 8) * 2, tagged_bf16(v, bit));
    }
    // .. and GELU, to the operand of the next product
    FUSED_FN void activation(uint32_t turn, uint32_t col0, int n, const Operand& output, uint32_t bit) const {
        float v[8]; normed(v, turn); each<8>([&](auto i) { v[i] = gelu(v[i]); });
        put_operand(output, bit, tid >> 3 < uint32_t(ROWS), tid >> 3, col0 + (tid & 7) * 8, n, v);
    }

    // ── The residual ────────────────────────────────────────────────────
    // A tile's K is divided over four blocks, and each has the rows whose number leaves its own when divided by four: of them it
    // keeps the residual, in shared memory, for as long as the launch stays; the others give it their sums.
    // n-th of the threads with a block's own rows: eight columns each
    FUSED_FN uint32_t kept_at(uint32_t n) const { return shared + B::kKept + n * 32; }
    FUSED_FN char* in_residual(char* residual, uint32_t n) const {
        return residual + (static_cast<uint64_t>((n >> 3) * 4 + blockIdx.x % 4) * WIDTH_ + blockIdx.x / 4 * TILE_N + (n & 7) * 8) * 4;
    }
    static constexpr int WIDTH_ = 1536;
    FUSED_FN void take_residual(const char* residual) const {
        if (tid < uint32_t(OWN * 8) && (tid >> 3) * 4 + blockIdx.x % 4 < uint32_t(ROWS)) each<2>([&](auto i) {
            store_shared4(kept_at(tid) + i * 16, load<float4>(in_residual(const_cast<char*>(residual), tid), i * 16)); });
    }
    FUSED_FN void give_residual(char* residual) const {
        if (tid < uint32_t(OWN * 8) && (tid >> 3) * 4 + blockIdx.x % 4 < uint32_t(ROWS)) each<2>([&](auto i) {
            store(in_residual(residual, tid), i * 16, load_shared4(kept_at(tid) + i * 16)); });
    }
    // residual (FP32) += product + bias. What the next product takes is residual x its norm's weight; the sums of the rows are for
    // that norm. bit: of the sums the blocks give each other; output_bit: of the operand. last: there is no next product
    FUSED_FN void add_to_residual(uint32_t turn, char* partials, uint32_t bit, const Operand& output, uint32_t output_bit, bool last,
                                  const RowSums& to) const {
        const uint32_t part = blockIdx.x % 4, tile = blockIdx.x / 4;
        const auto place = [&](uint32_t of, uint32_t row, uint32_t col) {
            return partials + (static_cast<uint64_t>((tile * 4 + of) * ROWS + row) * TILE_N + col) * 4;
        };
        { const uint32_t row = min(tid >> 3, uint32_t(ROWS - 1)), col = (tid & 7) * 8; float v[8]; this->sums(v, row, col);
          each<4>([&](auto i) { v[2 * i] = as_float(bits(v[2 * i]) & ~1u | bit); });
          const bool ok = tid >> 3 < uint32_t(ROWS) && row % 4 != part;
          each<2>([&](auto i) { store_pairs_if(ok, place(part, row, col) + i * 16, {v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]}); }); }
        const uint32_t n = tid - (THREADS - 96); if (tid < uint32_t(THREADS - 96)) return;
        const bool ok = n < uint32_t(OWN * 8) && (n >> 3) * 4 + part < uint32_t(ROWS);
        const uint32_t row = ok ? (n >> 3) * 4 + part : part, col = (n & 7) * 8, kept = kept_at(ok ? n : 0);
        float v[8], x[8], bias[8], weight[8];
        uint4 of[4][2];
        this->sums(v, row, col);
        of_columns(bias, turn, 0, col);
        of_columns(weight, turn, 1, col);
        bool wait;
        do {
            uint32_t off = 0;
            each<8>([&](auto i) {
                if (part != uint32_t(i / 2)) {
                    of[i / 2][i % 2] = look_at_pairs(place(i / 2, row, col) + i % 2 * 16);
                    off |= (of[i / 2][i % 2].x ^ bit) | (of[i / 2][i % 2].z ^ bit);
                } else of[i / 2][i % 2] = {bits(v[4 * (i % 2)]), bits(v[4 * (i % 2) + 1]), bits(v[4 * (i % 2) + 2]), bits(v[4 * (i % 2) + 3])};
            });
            wait = ok && (off & 1u) != 0;
        } while (wait);
        each<2>([&](auto h) {                                 // in the order of the parts, whichever comes first
            const float4 r = load_shared4(kept + h * 16);
            const auto sum = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
                return ((as_float(a) + as_float(b)) + as_float(c)) + as_float(d);
            };
            x[4 * h] = r.x + (sum(of[0][h].x, of[1][h].x, of[2][h].x, of[3][h].x) + bias[4 * h]);
            x[4 * h + 1] = r.y + (sum(of[0][h].y, of[1][h].y, of[2][h].y, of[3][h].y) + bias[4 * h + 1]);
            x[4 * h + 2] = r.z + (sum(of[0][h].z, of[1][h].z, of[2][h].z, of[3][h].z) + bias[4 * h + 2]);
            x[4 * h + 3] = r.w + (sum(of[0][h].w, of[1][h].w, of[2][h].w, of[3][h].w) + bias[4 * h + 3]);
            if (ok) store_shared4(kept + h * 16, {x[4 * h], x[4 * h + 1], x[4 * h + 2], x[4 * h + 3]});
        });
        float s = 0.f, s2 = 0.f; each<8>([&](auto i) { s = s + x[i]; s2 = fmaf(x[i], x[i], s2); v[i] = x[i] * weight[i]; });
        put_operand(output, output_bit, ok && !last, row, tile * TILE_N + col, WIDTH_, v);
        s = sum_of_8_lanes(s); s2 = sum_of_8_lanes(s2);
        add_counted_if(ok && (n & 7) == 0, to, row, s, s2);
    }
};

}  // namespace sm89
}  // namespace groot_n17_fused
}  // namespace flash_rt
