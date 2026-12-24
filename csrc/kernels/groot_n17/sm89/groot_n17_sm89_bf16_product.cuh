// BF16 products of a few dozen rows: 16 rows, TILE_N columns and all of K in a block. Weights go to registers; they lie as the
// tensor cores read them, 256 bytes for every 8 columns and 16 of K (zeros behind the last): lane l has column l / 4 at K 2 j,
// 2 j + 1 and 2 j + 8, 2 j + 9 (j: l % 4).
#pragma once
#include "groot_n17_sm89_ops.cuh"

namespace flash_rt {
namespace groot_n17_fused {
namespace sm89 {

template <class Shape> struct Bf16Product {                   // Shape: K, TILE_N, WARPS, PARTS (groups of warps that divide K)
    using S = Shape;
    static constexpr int THREADS = S::WARPS * 32, GROUPS = S::WARPS / S::PARTS, TILES_N = S::TILE_N / 8 / GROUPS;
    static constexpr int CHUNKS = (S::K + 16 * S::PARTS - 1) / (16 * S::PARTS) * S::PARTS, MINE = CHUNKS / S::PARTS;
    static constexpr int SPACING = CHUNKS * 32 + 16, SUMS_AT = 16 * SPACING, SUMS_PITCH = S::TILE_N * 4 + 16, ACROSS = S::TILE_N / 8;
    static constexpr int SHARED_BYTES = SUMS_AT + S::PARTS * 16 * SUMS_PITCH;

    uint32_t tid, warp, lane, part, group, shared, row0, col0;
    FUSED_FN Bf16Product() {
        tid = threadIdx.x; warp = tid >> 5; lane = tid & 31; part = warp / GROUPS; group = warp % GROUPS;
        shared = shared_address(block_memory); row0 = blockIdx.z * 16; col0 = blockIdx.x * S::TILE_N;
    }
    // input: `rows` rows of S::K BF16 numbers, or FP32 ones. The sums are there for all when it is through.
    template <bool FP32 = false> FUSED_FN void run(const char* weight, const char* input, uint32_t rows) const {
        uint32_t weights[TILES_N][MINE][2];
        const char* w = weight + static_cast<uint64_t>((blockIdx.x * (S::TILE_N / 8) + group * TILES_N) * CHUNKS + part * MINE) * 256 + lane * 8;
        each<TILES_N * MINE>([&](auto i) { load_uncached(weights[i / MINE][i % MINE], w + (i / MINE * CHUNKS + i % MINE) * 256); });
        if constexpr (FP32) {                                 // four numbers at a time
            constexpr int kPieces = CHUNKS * 4, kEach = (16 * kPieces + THREADS - 1) / THREADS;
            uint32_t x[kEach][2];
            each<kEach>([&](auto n) {
                const uint32_t i = tid + n * THREADS, row = row0 + i / kPieces, piece = i % kPieces; x[n][0] = x[n][1] = 0;
                if (row < rows && piece < uint32_t(S::K / 4)) {
                    const float4 v = load<float4>(input + (static_cast<uint64_t>(row) * S::K + piece * 4) * 4);
                    x[n][0] = to_bf16(v.x, v.y); x[n][1] = to_bf16(v.z, v.w);
                }
            });
            each<kEach>([&](auto n) {
                const uint32_t i = tid + n * THREADS;
                if (i < uint32_t(16 * kPieces))
                    store_shared2(shared + i / kPieces * SPACING + i % kPieces * 8, {as_float(x[n][0]), as_float(x[n][1])});
            });
        } else {                                              // eight
            static_assert(S::K == CHUNKS * 16, "nothing to fill up"); constexpr int kPieces = CHUNKS * 2;
            each<(16 * kPieces + THREADS - 1) / THREADS>([&](auto n) {
                const uint32_t i = tid + n * THREADS, row = i / kPieces, at = i % kPieces * 16; const bool there = row0 + row < rows;
                copy16_in(shared + row * SPACING + at, input + static_cast<uint64_t>(there ? row0 + row : 0) * (S::K * 2) + at, there ? 16 : 0,
                          i < uint32_t(16 * kPieces));
            });
            copies_end(); copies_wait<0>();
        }
        block_barrier();
        const uint32_t from = shared + (lane >> 2) * SPACING + (lane & 3) * 4 + part * (MINE * 32);
        float sum[TILES_N][4]; each<TILES_N * 4>([&](auto i) { sum[i / 4][i % 4] = 0.f; });
        each<MINE>([&](auto c) {
            const uint32_t a[4] = {load_shared_word(from + c * 32), load_shared_word(from + c * 32 + 8 * SPACING),
                                   load_shared_word(from + c * 32 + 16), load_shared_word(from + c * 32 + 8 * SPACING + 16)};
            each<TILES_N>([&](auto t) { mma_bf16(sum[t], a, weights[t][c]); });
        });
        const uint32_t to = shared + SUMS_AT + (part * 16 + (lane >> 2)) * SUMS_PITCH + (group * TILES_N * 8 + ((lane & 3) << 1)) * 4;
        each<TILES_N * 2>(
            [&](auto i) { store_shared2(to + i % 2 * 8 * SUMS_PITCH + i / 2 * 32, {sum[i / 2][2 * (i % 2)], sum[i / 2][2 * (i % 2) + 1]}); });
        block_barrier();
    }
    // Behind it: eight columns of a row a thread, for the first 16 * ACROSS
    FUSED_FN uint32_t row() const { return tid / ACROSS; }    // in the block
    FUSED_FN uint32_t col() const { return col0 + tid % ACROSS * 8; }
    FUSED_FN bool has(uint32_t rows) const { return tid < uint32_t(16 * ACROSS) && row0 + row() < rows; }
    FUSED_FN void sums(float (&v)[8]) const {
        const uint32_t at = shared + SUMS_AT + (row() & 15) * SUMS_PITCH + tid % ACROSS * 32;
        each<8>([&](auto i) { v[i] = 0.f; });
        each<S::PARTS * 2>([&](auto n) {
            constexpr int h = n % 2 * 4; const float4 x = load_shared4(at + n / 2 * (16 * SUMS_PITCH) + h * 4);
            v[h] = v[h] + x.x; v[h + 1] = v[h + 1] + x.y; v[h + 2] = v[h + 2] + x.z; v[h + 3] = v[h + 3] + x.w;
        });
    }
};
FUSED_FN void load_constants8(float (&v)[8], const float* at) {
    each<2>([&](auto i) { const float4 x = load<float4>(at + i * 4); v[4 * i] = x.x; v[4 * i + 1] = x.y; v[4 * i + 2] = x.z; v[4 * i + 3] = x.w; });
}
FUSED_FN void store_bf16_if(bool ok, char* to, const float (&v)[8]) {
    store_if(ok, to,
             float4{as_float(to_bf16(v[0], v[1])), as_float(to_bf16(v[2], v[3])), as_float(to_bf16(v[4], v[5])), as_float(to_bf16(v[6], v[7]))});
}

}  // namespace sm89
}  // namespace groot_n17_fused
}  // namespace flash_rt
