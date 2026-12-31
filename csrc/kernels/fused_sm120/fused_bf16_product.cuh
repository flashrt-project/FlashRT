// BF16 products of a few dozen rows: 16 rows, TILE_N columns and all of K in a block. Weights are requested in front of the
// wait and stay in registers; they lie as the tensor cores read them, 256 bytes for every 8 columns and 16 of K (zeros behind the
// last): lane l has column l / 4 at K 2 j, 2 j + 1 and 2 j + 8, 2 j + 9 (j: l % 4).
#pragma once
#include "fused_ops.cuh"

namespace flash_rt {
namespace fused {

struct Bf16Defaults {
    static constexpr Successor SUCCESSOR = Successor::kFromTheTop;
    static constexpr bool FREE_THREADS_WORK = false;          // the layer has something to do for threads without an output
};
template <class Shape>
struct Bf16Product {                                          // Shape: K, TILE_N, WARPS, PARTS (groups of warps that divide K)
    using S = Shape;
    static constexpr int THREADS = S::WARPS * 32, GROUPS = S::WARPS / S::PARTS, TILES_N = S::TILE_N / 8 / GROUPS;
    static constexpr int CHUNKS = (S::K + 16 * S::PARTS - 1) / (16 * S::PARTS) * S::PARTS, MINE = CHUNKS / S::PARTS;
    static constexpr int SPACING = CHUNKS * 32 + 16, SUMS_AT = 16 * SPACING, ACROSS = S::TILE_N / 4;
    static constexpr int SHARED_BYTES = SUMS_AT + S::PARTS * 16 * S::TILE_N * 4;

    uint32_t tid, warp, lane, part, group, shared, row0, col0, rows, weights[TILES_N][MINE][2], from, to;
    const char *weight, *input;
    static constexpr bool WHOLE = S::K == CHUNKS * 16;        // rows are whole numbers of 16-byte pieces
    RowsIn<THREADS, WHOLE ? 16 : 0, WHOLE ? S::K / 8 : 1> copies;

    FUSED_FN Bf16Product(char* memory, const char* weight_, const char* input_, uint32_t rows_)
        : rows(rows_), weight(weight_), input(input_) {
        tid = threadIdx.x; warp = tid >> 5; lane = tid & 31; part = warp / GROUPS; group = warp % GROUPS;
        shared = shared_address(memory); row0 = blockIdx.z * 16; col0 = blockIdx.x * S::TILE_N;
        copies.prepare(shared, SPACING, input, S::K * 2, row0, rows);
        from = shared + (lane >> 2) * SPACING + (lane & 3) * 4 + part * (MINE * 32);
        to = shared + SUMS_AT + ((part * 16 + (lane >> 2)) * S::TILE_N + group * TILES_N * 8 + ((lane & 3) << 1)) * 4;
    }
    FUSED_FN void load_weights() {
        const uint32_t first = (blockIdx.x * (S::TILE_N / 8) + group * TILES_N) * CHUNKS + part * MINE;
        const char* w = weight + static_cast<uint64_t>(first) * 256 + lane * 8;
#pragma unroll
        for (int t = 0; t < TILES_N; ++t)
#pragma unroll
            for (int c = 0; c < MINE; ++c) load_uncached(weights[t][c], w, (t * CHUNKS + c) * 256);
    }
    FUSED_FN uint64_t seen() const {
        uint64_t x = copies.seen() ^ from ^ to;
#pragma unroll
        for (int i = 0; i < TILES_N * MINE; ++i) x ^= weights[i / MINE][i % MINE][0] ^ weights[i / MINE][i % MINE][1];
        return x;
    }
    FUSED_FN void send() const {
        if constexpr (WHOLE) {
            copies.start(); copies16_in_end();
        } else {                                              // loads, and zeros behind a row
            constexpr int kEights = CHUNKS * 4;
#pragma unroll
            for (int base = 0; base < 16 * kEights; base += THREADS) {
                const uint32_t i = tid + base, row = i / kEights, piece = i % kEights;
                uint2 v = {0, 0};
                if (row0 + row < rows && piece < S::K / 4)
                    v = load<uint2>(input, static_cast<uint64_t>(row0 + row) * (S::K * 2) + piece * 8);
                if (i < 16 * kEights) store_shared2(shared + row * SPACING + piece * 8, {as_float(v.x), as_float(v.y)});
            }
        }
    }
    FUSED_FN void multiply() const {
        if (WHOLE) copies16_in_wait(0);
        block_barrier();
        float sum[TILES_N][4];
#pragma unroll
        for (int i = 0; i < TILES_N * 4; ++i) sum[i / 4][i % 4] = 0.f;
#pragma unroll
        for (int c = 0; c < MINE; ++c) {
            const uint32_t a[4] = {load_shared_word(from + c * 32), load_shared_word(from + c * 32 + 8 * SPACING),
                                   load_shared_word(from + c * 32 + 16), load_shared_word(from + c * 32 + 8 * SPACING + 16)};
#pragma unroll
            for (int t = 0; t < TILES_N; ++t) mma_bf16(sum[t], a, weights[t][c]);
        }
#pragma unroll
        for (int t = 0; t < TILES_N; ++t)
            FUSED_FOR_HALVES(h) store_shared2(to + (h * 8 * S::TILE_N + t * 8) * 4, {sum[t][2 * h], sum[t][2 * h + 1]});
        block_barrier();
    }
    static constexpr int QUADS = 1;                          // of a thread: one for the first 16 * ACROSS
    // Threads of warps that have any, or are needed otherwise
    static constexpr int BUSY = 16 * ACROSS < THREADS && !S::FREE_THREADS_WORK ? (16 * ACROSS + 31) / 32 * 32 : THREADS;
    FUSED_FN Quad piece(int) const {
        const uint32_t row = tid / ACROSS;
        const bool ok = tid < uint32_t(16 * ACROSS) && row0 + row < rows;
        return {row0 + (ok ? row : 0), col0 + tid % ACROSS * 4, ok};
    }
    FUSED_FN uint32_t sums_of(const Quad& at) const { return shared + SUMS_AT + ((at.row - row0) * S::TILE_N + at.col - col0) * 4; }
    FUSED_FN void sums(float (&v)[4], uint32_t from) const {   // from: sums_of()
#pragma unroll
        for (int p = 0; p < S::PARTS; ++p) {
            const float4 x = load_shared4(from + p * (16 * S::TILE_N * 4));
            v[0] = p ? v[0] + x.x : x.x; v[1] = p ? v[1] + x.y : x.y; v[2] = p ? v[2] + x.z : x.z; v[3] = p ? v[3] + x.w : x.w;
        }
    }
};

}  // namespace fused
}  // namespace flash_rt
