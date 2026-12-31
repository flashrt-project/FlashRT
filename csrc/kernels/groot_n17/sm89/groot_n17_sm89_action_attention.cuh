// The attention of GR00T N1.7's action head between two products of a launch that stays (groot_n17_sm89_action_layers.cuh).
//
// A block has 16 of the queries of one head: block b head b / 3, rows 16 (b % 3) on. Keys and values, up to 128, are those of
// the same rows or lie in memory from the start. All three are BF16 and lie in the shared memory of the operand, where the
// products in front and behind have nothing. Four warps, one for each of the multiprocessor's tensor cores, have the keys dealt
// out, 16 at a time; the rows' largest scores and the sums over the warps go through shared memory, where the product's were.
#pragma once
#include "groot_n17_sm89_action_layers.cuh"

namespace flash_rt {
namespace groot_n17_fused {
namespace sm89 {

template <int ROWS> struct AttentionSteps : Steps<ROWS> {
    using B = Block<ROWS>; using S = Steps<ROWS>; using B::tid; using B::warp; using B::lane; using B::shared;
    static constexpr int WIDTH = 1536, HEAD = 48, QUERIES = 16, KEYS = 16, SCORERS = 4, CHUNKS = 2;      // CHUNKS: of KEYS keys, a warp
    static constexpr int kKeys = 192, kQueries = 576, kValues = 960, kHeadRow = HEAD * 2;
    static constexpr int SPACING = HEAD * 4 + 16, kLargest = B::kSums + SCORERS * QUERIES * SPACING, kTotal = kLargest + SCORERS * QUERIES * 4;
    static constexpr float QUERY_SCALE = 0.2082350925539453f;                                           // log2(e) / sqrt(HEAD)
    static_assert(ROWS >= 32 && kKeys >= GROUP && kQueries + kHeadRow <= WARP_K && kValues >= WARP_K + GROUP &&
                  kValues + 4 * kHeadRow <= 2 * WARP_K && kTotal + SCORERS * QUERIES * 4 <= B::kColumns, "shared memory");

    FUSED_FN static uint32_t head() { return blockIdx.x / (ROWS / QUERIES + 1); }
    FUSED_FN static uint32_t first_row() { return blockIdx.x % (ROWS / QUERIES + 1) * QUERIES; }
    // Rows of a head: 32 below each other as those of the operand, the next 32 beside them
    FUSED_FN uint32_t head_row(uint32_t base, uint32_t row) const { return shared + base + (row & 31) * B::PITCH + (row >> 5) * kHeadRow; }

    // Keys and values from memory, [row][WIDTH keys, WIDTH values ..], `stride` bytes a row: on their way when this is through. The
    // hands, while the queries' product runs
    FUSED_FN void send_for_keys(const char* from, uint32_t stride, uint32_t keys) const {
        const uint32_t pieces = kHeadRow / 16, count = (keys + KEYS - 1) / KEYS * KEYS * 2 * pieces;
        FUSED_ROLLED for (uint32_t n = tid - MULTIPLIERS * 32; n < count; n += HAND_THREADS) {
            const uint32_t row = n / (2 * pieces), at = n % (2 * pieces), piece = at % pieces, value = at / pieces;
            copy16_in(head_row(value ? kValues : kKeys, row) + piece * 16,
                      from + static_cast<uint64_t>(min(row, keys - 1)) * stride + (value * WIDTH + head() * HEAD) * 2 + piece * 16);
        }
        copies_end();
    }
    // The queries' product: every block has some of K for 64 columns. It gives its sums away, and takes what the four that have a
    // tile have of its head.
    FUSED_FN void give_sums(char* partials, uint32_t bit) const {
        const uint32_t row = min(tid >> 3, uint32_t(ROWS - 1)), col = (tid & 7) * 8; float v[8]; this->sums(v, row, col);
        each<4>([&](auto i) { v[2 * i] = as_float(bits(v[2 * i]) & ~1u | bit); });
        char* to = partials + (static_cast<uint64_t>(blockIdx.x * ROWS + row) * TILE_N + col) * 4;
        each<2>([&](auto i) { store_pairs_if(tid >> 3 < uint32_t(ROWS), to + i * 16, {v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]}); });
    }
    FUSED_FN void take_queries(const char* partials, uint32_t turn, uint32_t bit) const {
        constexpr uint32_t kAcross = HEAD / 4;                // four columns a thread
        const uint32_t to = tid / kAcross, piece = tid % kAcross, col = head() * HEAD + piece * 4, row = B::existing(first_row() + to);
        if (to < uint32_t(QUERIES)) {
            const char* from = partials + (static_cast<uint64_t>(col / TILE_N * 4 * ROWS + row) * TILE_N + col % TILE_N) * 4;
            uint4 of[4]; bool wait;
            do {
                uint32_t off = 0;
                each<4>([&](auto i) { of[i] = look_at_pairs(from + i * (ROWS * TILE_N * 4)); off |= (of[i].x ^ bit) | (of[i].z ^ bit); });
                wait = (off & 1u) != 0;
            } while (wait);
            const float2 norm = load_shared2(shared + B::kRows + (turn * ROWS + row) * 8);
            const float4 c1 = load_shared4(this->columns_at(turn, 0) + piece * 16), c2 = load_shared4(this->columns_at(turn, 1) + piece * 16);
            const auto query = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t d, float w, float t) {
                return fmaf(w, -norm.x, fmaf(((as_float(a) + as_float(b)) + as_float(c)) + as_float(d), norm.y, t));
            };
            store_shared2(
                head_row(kQueries, to) + piece * 8,
                {as_float(to_bf16(query(of[0].x, of[1].x, of[2].x, of[3].x, c1.x, c2.x), query(of[0].y, of[1].y, of[2].y, of[3].y, c1.y, c2.y))),
                 as_float(to_bf16(query(of[0].z, of[1].z, of[2].z, of[3].z, c1.z, c2.z), query(of[0].w, of[1].w, of[2].w, of[3].w, c1.w, c2.w)))});
        }
        copies_wait<0>();                                     // the keys and values
    }
    // Queries, keys and values of all ROWS rows from [row][3 x WIDTH] with tags (projection)
    FUSED_FN void take_heads(const char* qkv, uint32_t bit) const {
        constexpr uint32_t kPieces = kHeadRow / 16, kKeyRows = (ROWS + KEYS - 1) / KEYS * KEYS, kAll = (QUERIES + 2 * kKeyRows) * kPieces;
        constexpr int kEach = (kAll + THREADS - 1) / THREADS;
        uint4 x[kEach]; uint32_t to[kEach]; const char* from[kEach];
        each<kEach>([&](auto i) {
            const uint32_t n = tid + i * THREADS, m = n < kAll ? n : 0, row = m / kPieces, piece = m % kPieces;
            const uint32_t which = row < QUERIES ? 0 : 1 + (row - QUERIES) / kKeyRows, r = which ? (row - QUERIES) % kKeyRows : row;
            to[i] = head_row(which == 0 ? kQueries : which == 1 ? kKeys : kValues, r) + piece * 16;
            from[i] = qkv + (static_cast<uint64_t>(B::existing(which ? r : first_row() + r)) * (3 * WIDTH) + which * WIDTH + head() * HEAD) * 2 +
                      piece * 16;
        });
        bool wait;
        do {
            uint32_t off = 0;
            each<kEach>([&](auto i) { x[i] = look_at_pairs(from[i]); off |= (x[i].x ^ bit) | (x[i].z ^ bit); });
            wait = (off & 1u) != 0;
        } while (wait);
        each<kEach>([&](auto i) { store_shared4(to[i], {as_float(x[i].x), as_float(x[i].y), as_float(x[i].z), as_float(x[i].w)}); });
    }

    // Every query sees every one of the `keys` keys. output: INT8 [row][WIDTH], a scale per row and head.
    FUSED_FN void attention(uint32_t keys, const Operand& output, uint32_t bit) const {
        constexpr int kSteps = HEAD / 16, kColumns8 = HEAD / 8;
        const uint32_t in8 = lane & 7, quarter = lane >> 3, pair = (lane & 3) << 1; const bool scores = warp < uint32_t(SCORERS);
        const auto row = [&](int h) { return (lane >> 2) + 8 * h; };              // of the block's
        const auto key = [&](int i) { return (warp + i * SCORERS) * KEYS; };      // the first of the warp's i-th chunk
        bool live[CHUNKS]; float x[2][CHUNKS * 4];
        block_barrier();
        if (scores) {
            uint32_t q[kSteps][4];
            each<kSteps>([&](auto d) { load_matrices(q[d], head_row(kQueries, in8 + ((quarter & 1) << 3)) + (2 * d + (quarter >> 1)) * 16); });
            float s[CHUNKS][2][4]; each<CHUNKS * 8>([&](auto e) { s[e / 8][e / 4 % 2][e % 4] = 0.f; });
            each<CHUNKS>([&](auto i) {
                live[i] = key(i) < keys;
                if (live[i]) each<kSteps>([&](auto d) {
                    uint32_t b[4]; load_matrices(b, head_row(kKeys, key(i) + in8 + ((quarter >> 1) << 3)) + (2 * d + (quarter & 1)) * 16);
                    mma_bf16(s[i][0], q[d], b); mma_bf16(s[i][1], q[d], b + 2);
                });
            });
            each<2 * CHUNKS * 4>([&](auto n) {                // h: of the lane's two rows; e: of the chunk's four of the lane's keys
                constexpr int h = n / (CHUNKS * 4), i = n % (CHUNKS * 4) / 4, e = n % 4;
                x[h][4 * i + e] = key(i) + pair + e / 2 * 8 + e % 2 < keys ? s[i][e / 2][2 * h + e % 2] * QUERY_SCALE : kMinusInfinity;
            });
            each<2>([&](auto h) {
                float m = own_max(x[h]); m = fmaxf(m, lane_xor(m, 1)); m = fmaxf(m, lane_xor(m, 2));
                if (pair == 0) store_shared(shared + kLargest + (warp * QUERIES + row(h)) * 4, m);
            });
        }
        block_barrier();
        if (scores) {                                         // weights and sums
            float total[2], out[kColumns8][4]; each<kColumns8 * 4>([&](auto e) { out[e / 4][e % 4] = 0.f; });
            each<2>([&](auto h) {
                float m = load_shared(shared + kLargest + row(h) * 4);
                each<SCORERS - 1>([&](auto w) { m = fmaxf(m, load_shared(shared + kLargest + ((w + 1) * QUERIES + row(h)) * 4)); });
                each<CHUNKS * 4>([&](auto i) { x[h][i] = exp2_approx(x[h][i] - m); });
                total[h] = x[h][0]; each<CHUNKS * 4 - 1>([&](auto i) { total[h] = total[h] + x[h][i + 1]; });
                total[h] = total[h] + lane_xor(total[h], 1); total[h] = total[h] + lane_xor(total[h], 2);
            });
            each<CHUNKS>([&](auto i) {
                const uint32_t a[4] = {to_bf16(x[0][4 * i], x[0][4 * i + 1]), to_bf16(x[1][4 * i], x[1][4 * i + 1]),
                                       to_bf16(x[0][4 * i + 2], x[0][4 * i + 3]), to_bf16(x[1][4 * i + 2], x[1][4 * i + 3])};
                if (live[i])
                    each<kSteps>([&](auto d) {
                        uint32_t b[4];
                        load_matrices_transposed(b, head_row(kValues, key(i) + in8 + ((quarter & 1) << 3)) + (2 * d + (quarter >> 1)) * 16);
                        mma_bf16(out[2 * d], a, b);
                        mma_bf16(out[2 * d + 1], a, b + 2);
                    });
            });
            each<2>([&](auto h) {
                if (pair == 0) store_shared(shared + kTotal + (warp * QUERIES + row(h)) * 4, total[h]);
                each<kColumns8>([&](auto i) {
                    store_shared2(shared + B::kSums + (warp * QUERIES + row(h)) * SPACING + (pair + 8 * i) * 4, {out[i][2 * h], out[i][2 * h + 1]});
                });
            });
        }
        block_barrier();
        // Eight columns of a row a thread, eight lanes a row: two have none
        const uint32_t r = tid >> 3, piece = tid & 7, to = first_row() + r; if (r >= uint32_t(QUERIES)) return;
        const bool ok = piece < uint32_t(kColumns8); const uint32_t at = shared + B::kSums + r * SPACING + (ok ? piece : 0) * 32;
        float v[8], sum = load_shared(shared + kTotal + r * 4); each<8>([&](auto i) { v[i] = 0.f; });
        each<SCORERS - 1>([&](auto w) { sum = sum + load_shared(shared + kTotal + ((w + 1) * QUERIES + r) * 4); });
        each<SCORERS * 2>([&](auto n) {
            constexpr int e = n % 2 * 4; const float4 t = load_shared4(at + n / 2 * (QUERIES * SPACING) + e * 4);
            v[e] = v[e] + t.x; v[e + 1] = v[e + 1] + t.y; v[e + 2] = v[e + 2] + t.z; v[e + 3] = v[e + 3] + t.w;
        });
        const float inverse = ok ? rcp_approx(sum) : 0.f; each<8>([&](auto i) { v[i] = v[i] * inverse; });
        put_codes(output.codes + static_cast<uint64_t>(to * WIDTH + head() * HEAD + piece * 8),
                  output.scales + static_cast<uint64_t>(to * (WIDTH / HEAD) + head()) * 4, bit, ok && to < uint32_t(ROWS), piece == 0, v);
    }
    static constexpr float kMinusInfinity = -__builtin_huge_valf();
    FUSED_FN static float own_max(const float (&v)[CHUNKS * 4]) {
        float m = v[0];
        each<CHUNKS * 4 - 1>([&](auto i) { m = fmaxf(m, v[i + 1]); });
        return m;
    }
};

}  // namespace sm89
}  // namespace groot_n17_fused
}  // namespace flash_rt
