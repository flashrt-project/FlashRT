// Products of a few dozen rows with INT4 weights, one behind the other in a launch that stays.
//
//   Y[m][n] = sum over parts p of K:  scale[p][n]  sum over k in p of  input[m][k] input_scale[m][k / 64]  code[n][k] times[n][k / 32]
//
// The operand's scales: per 64 of K, or per 48, an attention head's width (PER_GROUP: 3 or 4 of a GROUP).
//
// At these sizes the device memory sets the pace, not the tensor cores: four bits a weight halve the time. Codes are -7 .. 7, and
// every 32 of K have a whole number 1 .. 17 beside them. The tensor cores take INT8: a code times its number fits, and four are
// spread out and multiplied by three instructions, once for all rows. What is left to do in floats is an operation for every sum
// and 64 of K, for the rows' scales.
//
// All products have the same tile, 64 columns by 384 of K or four times that, and run the same instructions: written out for
// each shape they do not fit the instruction cache. Weights lie as the tensor cores read them, for every 8 columns and 192 of K:
//   codes + 8    [N / 8][K / 192]   768 bytes. Lane l has column l / 4; byte i of its word w has the weight of K
//                                   32 w + 4 (l % 4) + i in the low half and that of 16 further on in the high half. First words
//                                   0 .. 3 of all lanes, then 4 and 5.
//   times        [N / 8][K / 192][8 columns]    8 bytes, one for every 32 of K, two are spare
//   scale        [K / part][N]      FP32; a part is what a warp has of K
//
// Nobody waits for all blocks between two products. Whatever a block reads of others carries a bit that changes every time its
// place is written: in the last bit of one INT8 code of eight, of a scale, of one sum of two. Who reads looks until the bit is
// the one to come. That takes neither flags nor fences, and a block goes on as soon as what it reads is there. A place is
// written again only when all who read it have been seen to be through: a product needs what all blocks made of the one before.
#pragma once
#include "groot_n17_sm89_ops.cuh"

namespace flash_rt {
namespace groot_n17_fused {
namespace sm89 {

// A block's warps: the first MULTIPLIERS fetch weights, to registers, and multiply. The others, the hands, bring the operand. A
// thread whose request finds the memory pipe full waits, whatever else it could do. What is behind a product all do together.
constexpr int WARPS_K = 2, WARPS_N = 4, MULTIPLIERS = WARPS_K * WARPS_N, HANDS = 4, HAND_THREADS = HANDS * 32;
constexpr int THREADS = (MULTIPLIERS + HANDS) * 32, TILE_N = 64, PIECES_N = TILE_N / 8 / WARPS_N;
constexpr int GROUP = 192, GROUPS = 4, WARP_K = GROUP * GROUPS;                       // of K: at a time, and at most, by a warp
constexpr int BARRIER_OPERAND = 1;                            // + c: the c-th GROUP of every warp's K is there

constexpr float kLift = 9437184.f;                            // 2^23 + 2^20: 64 products of at most 127 * 119 are below 2^20
constexpr uint32_t kLiftBits = 0x4B100000u;

// A product, as all blocks have it. parts: blocks a tile's K is divided over. groups: of a warp's K. bit: of the operand.
struct Product {
    const char* weight; const char* input; const char* input_scale; uint32_t tiles, parts, groups, bit;
    __host__ FUSED_FN constexpr uint32_t across() const { return parts * WARPS_K * groups; }                       // K / GROUP
    __host__ FUSED_FN constexpr uint64_t code_bytes() const { return static_cast<uint64_t>(tiles) * (TILE_N / 8 * 768) * across(); }
    __host__ FUSED_FN constexpr uint64_t weight_bytes() const {
        return code_bytes() + code_bytes() / 12 + static_cast<uint64_t>(tiles) * TILE_N * parts * WARPS_K * 4;
    }
};
struct HeldWeights { uint32_t codes[PIECES_N][6], times[PIECES_N][2]; };              // a multiplier's, for a GROUP

// Shared memory for ROWS rows
template <int ROWS_> struct Block {
    static constexpr int ROWS = ROWS_, PIECES_M = (ROWS + 15) / 16, TILE_M = PIECES_M * 16;
    static constexpr int PITCH = WARPS_K * WARP_K + 16, SCALES_K = WARP_K / 64, SCALE_PITCH = WARPS_K * SCALES_K * 4 + 16,
                         SUMS_PITCH = TILE_N * 4 + 16;
    static constexpr int kSums = (ROWS * (PITCH + SCALE_PITCH) + 127) / 128 * 128, kColumns = kSums + WARPS_K * TILE_M * SUMS_PITCH;
    static constexpr int kRows = kColumns + 2 * 2 * TILE_N * 4, kBefore = kRows + 2 * ROWS * 8, kKept = (kBefore + 2 * ROWS * 16 + 15) / 16 * 16;
    static constexpr int BYTES = kKept + (ROWS + 3) / 4 * TILE_N * 4;

    uint32_t tid, warp, lane, shared;
    FUSED_FN Block() {
        tid = computed_here(threadIdx.x); warp = tid >> 5; lane = tid & 31; shared = shared_address(block_memory);
    }
    FUSED_FN static uint32_t part_of(const Product& p) { return blockIdx.x % p.parts; }
    FUSED_FN static uint32_t tile_of(const Product& p) { return blockIdx.x / p.parts; }

    // Blocks begin with different GROUPs of K: all asking for the same few lines of the operand wait for the few slices of the
    // L2 cache that have them. n-th in order:
    FUSED_FN static uint32_t group_of(const Product& p, uint32_t n) {
        return (n + blockIdx.x + (blockIdx.x >> 2)) & (p.groups - 1);
    }

    // ── Multipliers ─────────────────────────────────────────────────────
    // Where the c-th GROUP of the warp's weights is, for the lane
    struct Weights { const char *codes, *times; uint32_t across; };
    FUSED_FN Weights weights_at(const Product& p, uint32_t c) const {
        const uint32_t across = p.across(), tile = tile_of(p);
        const uint32_t piece = (tile < p.tiles ? tile : 0) * (TILE_N / 8) + warp % WARPS_N * PIECES_N;
        const uint64_t at = static_cast<uint64_t>(piece * across + (part_of(p) * WARPS_K + warp / WARPS_N) * p.groups + c);
        return {p.weight + at * 768, p.weight + p.code_bytes() + at * 64 + (lane >> 2) * 8, across};
    }
    // Sends for them, a request at a time
    static constexpr int REQUESTS = 3 * PIECES_N;
    template <int I> FUSED_FN void send_for(HeldWeights& held, const Weights& at) const {
        constexpr int t = I / 3;
        if constexpr (I % 3 == 0) load_uncached(held.times[t], at.times + t * (at.across * 64));
        if constexpr (I % 3 == 1) {
            uint32_t x[4];
            load_uncached(x, at.codes + t * (at.across * 768) + lane * 16);
            each<4>([&](auto i) { held.codes[t][i] = x[i]; });
        }
        if constexpr (I % 3 == 2) {
            uint32_t x[2];
            load_uncached(x, at.codes + t * (at.across * 768) + 512 + lane * 8);
            each<2>([&](auto i) { held.codes[t][4 + i] = x[i]; });
        }
    }
    FUSED_FN void fetch_weights(HeldWeights& held, const Product& p, uint32_t c) const {
        const Weights at = weights_at(p, c); each<REQUESTS>([&](auto i) { send_for<i>(held, at); });
    }
    // The sums, times the weights' scales, to shared memory, those of the two halves of K side by side. held: the weights of the
    // first GROUP; comes back with those of the next product's first.
    template <int PER_GROUP> FUSED_FN void multiply(const Product& p, const Product& next, HeldWeights& held) const {
        float sum[PIECES_M][PIECES_N][4], lifted[PIECES_M][2], scale[PIECES_N][2]; uint32_t start[4];
        each<PIECES_M * PIECES_N * 4>([&](auto i) { sum[i / 4 / PIECES_N][i / 4 % PIECES_N][i % 4] = 0.f; });
        each<4>([&](auto i) { start[i] = computed_here(kLiftBits); });
        each<PIECES_M * 2>([&](auto i) { lifted[i / 2][i % 2] = 0.f; });
        const uint32_t half = warp / WARPS_N, column = warp % WARPS_N * (PIECES_N * 8) + (lane & 3) * 2;
        const char* scales = p.weight + p.code_bytes() + p.code_bytes() / 12 +
                             (static_cast<uint64_t>((part_of(p) * WARPS_K + half) * p.tiles + tile_of(p)) * TILE_N + column) * 4;
        each<PIECES_N>([&](auto t) { const float2 s = load_uncached2(scales + t * 32); scale[t][0] = s.x; scale[t][1] = s.y; });
        for (uint32_t c = 0;;) {
            barrier_meet(BARRIER_OPERAND + c, THREADS);
            HeldWeights behind; const bool last = c + 1 == p.groups;
            const Weights at = weights_at(last ? next : p, group_of(last ? next : p, last ? 0 : c + 1));
            group<PER_GROUP>(held, half * WARP_K + group_of(p, c) * GROUP, start, sum, lifted, [&](auto i) {
                if constexpr (i < REQUESTS) send_for<i>(behind, at);
            });
            held = behind;
            if (last) break;
            ++c;
        }
        const uint32_t to = shared + kSums + (half * TILE_M + (lane >> 2)) * SUMS_PITCH + column * 4;
        each<PIECES_M * PIECES_N * 2>([&](auto i) {
            constexpr int m = i / 2 / PIECES_N, t = i / 2 % PIECES_N, h = i % 2;
            store_shared2(to + (m * 16 + h * 8) * SUMS_PITCH + t * 32, {fmaf(-kLift, lifted[m][h], sum[m][t][2 * h]) * scale[t][0],
                                                                       fmaf(-kLift, lifted[m][h], sum[m][t][2 * h + 1]) * scale[t][1]});
        });
    }

    // ── Hands ───────────────────────────────────────────────────────────
    // The operand, a GROUP of every warp's K at a time
    template <int PER_GROUP> FUSED_FN void bring_operand(const Product& p) const {
        const uint32_t me = tid - MULTIPLIERS * 32, warp_k = p.groups * GROUP, stride = p.parts * WARPS_K * warp_k, bit = p.bit;
        const char* from = p.input + part_of(p) * WARPS_K * warp_k;
        const char* scale_from = p.input_scale + part_of(p) * WARPS_K * p.groups * PER_GROUP * 4;
        constexpr int kAcross = WARPS_K * GROUP / 16, kPieces = ROWS * kAcross, kEach = (kPieces + HAND_THREADS - 1) / HAND_THREADS;
        constexpr int kScales = ROWS * WARPS_K * PER_GROUP, kScalesEach = (kScales + HAND_THREADS - 1) / HAND_THREADS;
        for (uint32_t n_th = 0; n_th < p.groups; ++n_th) {
            const uint32_t c = group_of(p, n_th);
            // A thread looks at its pieces until all of them are there
            uint4 x[kEach]; uint32_t s[kScalesEach];
            const auto piece = [&](int i) {
                const uint32_t n = me + i * HAND_THREADS, m = n < uint32_t(kPieces) ? n : 0, at = m % kAcross;
                return look_at_pairs(from + static_cast<uint64_t>(m / kAcross * stride) +
                                     (at / (GROUP / 16) * warp_k + c * GROUP + at % (GROUP / 16) * 16));
            };
            const auto scale = [&](int i) {
                const uint32_t n = me + i * HAND_THREADS, m = n < uint32_t(kScales) ? n : 0, at = m % (WARPS_K * PER_GROUP);
                return look_at_word(reinterpret_cast<const uint32_t*>(
                    scale_from + static_cast<uint64_t>(m / (WARPS_K * PER_GROUP) * (p.parts * WARPS_K * p.groups * PER_GROUP * 4)) +
                    ((at / PER_GROUP * p.groups + c) * PER_GROUP + at % PER_GROUP) * 4));
            };
            bool wait;
            do {
                each<kEach>([&](auto i) { x[i] = piece(i); }); each<kScalesEach>([&](auto i) { s[i] = scale(i); });
                uint32_t off = 0;
                each<kEach>([&](auto i) { off |= (x[i].x ^ bit) | (x[i].z ^ bit); });
                each<kScalesEach>([&](auto i) { off |= s[i] ^ bit; });
                wait = (off & 1u) != 0;
            } while (wait);
            each<kEach>([&](auto i) {
                const uint32_t n = me + i * HAND_THREADS, at = n % kAcross;
                if (n < uint32_t(kPieces))
                    store_shared4(shared + n / kAcross * PITCH + at / (GROUP / 16) * WARP_K + c * GROUP + at % (GROUP / 16) * 16,
                                  {as_float(x[i].x), as_float(x[i].y), as_float(x[i].z), as_float(x[i].w)});
            });
            each<kScalesEach>([&](auto i) {
                const uint32_t n = me + i * HAND_THREADS, at = n % (WARPS_K * PER_GROUP);
                if (n < uint32_t(kScales))
                    store_shared(shared + ROWS * PITCH + n / (WARPS_K * PER_GROUP) * SCALE_PITCH +
                                     (at / PER_GROUP * SCALES_K + c * PER_GROUP + at % PER_GROUP) * 4,
                                 s[i]);
            });
            barrier_arrive(BARRIER_OPERAND + n_th, THREADS);
        }
    }

    // ── Behind a product ────────────────────────────────────────────────
    // Eight columns of a row a thread: a row's 64 are with eight neighbouring lanes
    FUSED_FN uint32_t sums_at(uint32_t row, uint32_t col) const { return shared + kSums + row * SUMS_PITCH + col * 4; }
    FUSED_FN void sums(float (&v)[8], uint32_t row, uint32_t col) const {
        each<2>([&](auto i) {
            const float4 x = load_shared4(sums_at(row, col) + i * 16), y = load_shared4(sums_at(TILE_M + row, col) + i * 16);
            v[4 * i] = x.x + y.x; v[4 * i + 1] = x.y + y.y; v[4 * i + 2] = x.z + y.z; v[4 * i + 3] = x.w + y.w;
        });
    }

    FUSED_FN static uint32_t existing(uint32_t row) { return row < uint32_t(ROWS) ? row : ROWS - 1; }
    // Four codes of a word, the low or the high halves of its bytes, times the group's number
    FUSED_FN static uint32_t spread(uint32_t half, uint32_t times) {
        return ((half & 0x0f0f0f0fu) * times + (0x80808080u - times * 0x08080808u)) ^ 0x80808080u;
    }
    // The tensor cores' sums of 64 of K start at the bits of 2^23 + 2^20: taken for a float they are that number, kLift, plus the
    // sum. It is taken off at the end, once for all: `lifted` has the rows' scales added up. Rows from ROWS on do not exist: who
    // would have them reads the last one, and nobody looks at the sums.
    // meanwhile(i): what else there is to do, a little before each of its GROUP / 64 x PIECES_M steps
    template <int PER_GROUP, class F>
    FUSED_FN void group(const HeldWeights& held, uint32_t k, const uint32_t (&start)[4], float (&sum)[PIECES_M][PIECES_N][4],
                        float (&lifted)[PIECES_M][2], const F& meanwhile) const {
        const uint32_t q = lane >> 2, last = (PIECES_M - 1) * 16;
        const uint32_t row[2] = {(lane & 15) * PITCH, existing(last + (lane & 15)) * PITCH};
        const uint32_t scale_row[3] = {q * SCALE_PITCH, existing(last + q) * SCALE_PITCH, existing(last + 8 + q) * SCALE_PITCH};
        const uint32_t from = shared + k + (lane >> 4) * 16, scales_from = shared + ROWS * PITCH + k / 16;
        const auto row_scale = [&](int m, int h, int g) {
            return load_shared(scales_from + g * 4 + (m == PIECES_M - 1 ? scale_row[1 + h] : scale_row[0] + (m * 16 + h * 8) * SCALE_PITCH));
        };
        const auto weights = [&](uint32_t(&b)[PIECES_N][2], int of) {
            each<PIECES_N>([&](auto t) {
                const uint32_t w = held.codes[t][of], times = held.times[t][of / 4] >> (8 * (of % 4)) & 0xffu;
                b[t][0] = spread(w, times);
                b[t][1] = spread(w >> 4, times);
            });
        };
        if constexpr (PER_GROUP == 4) {                       // two heads of 48 at a time: the middle one of three 32s is of both
            static_assert(GROUP == 192 && 2 * PIECES_M >= REQUESTS, "the weights to come are asked for in these steps");
            each<2>([&](auto g) {
                uint32_t b[3][PIECES_N][2]; each<3>([&](auto s) { weights(b[s], 3 * g + s); });
                each<PIECES_M>([&](auto m) {
                    uint32_t a[3][4], y[2][PIECES_N][4]; float r[2][2]; meanwhile(Index<g * PIECES_M + m>{});
                    each<4>([&](auto i) { r[i / 2][i % 2] = row_scale(m, i % 2, 2 * g + i / 2); });
                    each<3>([&](auto s) { load_matrices(a[s], from + (m == PIECES_M - 1 ? row[1] : row[0] + m * 16 * PITCH) + g * 96 + s * 32); });
                    const uint32_t none = computed_here(0), low[4] = {a[1][0], a[1][1], none, none}, high[4] = {none, none, a[1][2], a[1][3]};
                    each<PIECES_N>([&](auto t) { mma_int8(y[0][t], a[0], b[0][t], start); });
                    each<PIECES_N>([&](auto t) { mma_int8(y[1][t], a[2], b[2][t], start); });
                    each<PIECES_N>([&](auto t) { mma_int8(y[0][t], low, b[1][t], y[0][t]); });
                    each<PIECES_N>([&](auto t) { mma_int8(y[1][t], high, b[1][t], y[1][t]); });
                    each<PIECES_N * 8>([&](auto i) {
                        float& to = sum[m][i / 8][i % 4];
                        to = fmaf(as_float(y[i / 4 % 2][i / 8][i % 4]), r[i / 4 % 2][i % 4 / 2], to);
                    });
                    each<4>([&](auto i) { lifted[m][i % 2] = lifted[m][i % 2] + r[i / 2][i % 2]; });
                });
            });
            return;
        }
        each<GROUP / 64>([&](auto g) {
            uint32_t b[2][PIECES_N][2];
            each<2>([&](auto s) { weights(b[s], 2 * g + s); });
            each<PIECES_M>([&](auto m) {
                constexpr bool end = m == PIECES_M - 1; uint32_t a[2][4], y[PIECES_N][4]; float r[2];
                meanwhile(Index<g * PIECES_M + m>{});
                each<2>([&](auto h) { r[h] = row_scale(m, h, g); });
                each<2>([&](auto s) { load_matrices(a[s], from + (end ? row[1] : row[0] + m * 16 * PITCH) + g * 64 + s * 32); });
                // All columns of a step before the next one: a sum is ready when its turn comes again.
                each<PIECES_N>([&](auto t) { mma_int8(y[t], a[0], b[0][t], start); });
                each<PIECES_N>([&](auto t) { mma_int8(y[t], a[1], b[1][t], y[t]); });
                each<PIECES_N * 4>([&](auto i) {
                    float& to = sum[m][i / 4][i % 4]; to = fmaf(as_float(y[i / 4][i % 4]), r[i % 4 / 2], to);
                });
                each<2>([&](auto h) { lifted[m][h] = lifted[m][h] + r[h]; });
            });
        });
    }
};

}  // namespace sm89
}  // namespace groot_n17_fused
}  // namespace flash_rt
