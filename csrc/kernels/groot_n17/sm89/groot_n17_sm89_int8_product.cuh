// INT8 products with block-scaled operands, and what the fused kernels do with the sums.
//
//   Y[m][n] = weight_scale[n] * sum over blocks b of K of input_scale[b][m] * (input[m][b] . weight[n][b])
//
// input [row][K] and weight are INT8, input_scale [block of K][row] FP32. The weight lies in the order it is read in, [stage of K]
// [part of K][tile of columns][TILE_N columns][STAGE]. A block of threads computes a tile of
// TILE_M rows and TILE_N columns. All of K passes through a ring of stages in shared memory. The last HANDS warps do nothing but
// fill it, 16 bytes a thread; the others do nothing but multiply. A count says how many stages have landed; that all have read a
// stage the hands learn from a barrier, one for each place in the ring, at which the others only arrive.
//
// Behind the product the sums lie in shared memory, where the stages were, and all warps work them up together: a thread has
// eight neighbouring columns of a row. So what is written is whole pieces of rows, and a scale's 64 columns are with eight lanes.
//
//     struct Shape : Int8Defaults { static constexpr int M = .., N = .., K = .., TILE_M = .., ...; };
//     Int8Product<Shape> p;
//     p.run(input, input_scale, weight, [&] { .. }, constants ..);           // [&]: what the hands do behind the last stage
//     p.each_piece([&](uint32_t row, uint32_t col) { float v[8]; p.sums(v, row, col); .. });
#pragma once
#include "groot_n17_sm89_ops.cuh"

namespace flash_rt {
namespace groot_n17_fused {
namespace sm89 {

struct Int8Defaults {
    static constexpr int STAGE = 128;                         // K a stage holds
    static constexpr int SCALE_COLUMNS = 64;                  // K that shares a scale (32 or 64)
    static constexpr int STAGES = 3, HANDS = 1;
    static constexpr int PARTS = 1;                           // blocks (grid z) a tile's K is divided over
    static constexpr int CONSTANTS = 3;                       // room for so many FP32 numbers per column
    static constexpr int BOXES = 0;                           // FP16 tensors of which the block's outputs are read, too
};
// The place of a row's 16-byte piece in rows of ROW_BYTES: rows of 64 or 128 bytes have their pieces exchanged by the row's
// number, so that the eight rows a matrix load reads lie in different banks.
template <int ROW_BYTES> FUSED_FN uint32_t in_rows(uint32_t row, uint32_t piece) {
    static_assert(ROW_BYTES == 64 || ROW_BYTES == 128, "rows of a matrix load");
    return row * ROW_BYTES + ((piece ^ (ROW_BYTES == 128 ? row & 7 : (row & 7) >> 1)) << 4);
}

// The weights of a launch, and lines (128 bytes) of those that launches behind it will read: a launch would wait for the device
// memory, which has nothing to do while others compute. So whoever reads weights also sends for as many of those that come some
// dozens of megabytes further on, an instruction with every stage. More at a time would not wait, but be dropped.
struct Weight { const char* at; const char* ahead; uint32_t ahead_lines; };
template <class Shape> struct Int8Product {
    using S = Shape;
    static constexpr int WARPS = S::WARPS_M * S::WARPS_N, THREADS = (WARPS + S::HANDS) * 32;
    // A warp computes PIECES_M x PIECES_N pieces of 16 x 8, its rows of pieces WARPS_M apart
    static constexpr int PIECES_M = S::TILE_M / (16 * S::WARPS_M), PIECES_N = S::TILE_N / (8 * S::WARPS_N);
    static constexpr int STEPS = S::K / S::PARTS / S::STAGE, SCALES = S::STAGE / S::SCALE_COLUMNS, MMAS = S::SCALE_COLUMNS / 32;
    static constexpr int OUT_M = S::TILE_M / S::PARTS;        // rows of the tile that a block finishes
    static constexpr int BARRIER_READ = 2;                    // + slot
    // Shared memory: counts; the columns' constants; the rows' norms; the boxes; the stages, and in their place the sums
    static constexpr int CONSTANTS_AT = 128, NORMS_AT = CONSTANTS_AT + S::TILE_N * 4 * S::CONSTANTS, BOXES_AT = NORMS_AT + S::TILE_M * 8;
    static constexpr int BOX_BYTES = OUT_M * S::TILE_N * 2, STAGES_AT = (BOXES_AT + S::BOXES * BOX_BYTES + 127) / 128 * 128;
    static constexpr int WEIGHT_AT = S::TILE_M * S::STAGE, SCALE_AT = (S::TILE_M + S::TILE_N) * S::STAGE;     // in a stage
    static constexpr int STAGE_BYTES = SCALE_AT + (S::TILE_M * 4 * SCALES + 127) / 128 * 128;
    static constexpr int SUMS_PITCH = S::TILE_N * 4 + 16, SUMS_BYTES = S::TILE_M * SUMS_PITCH;
    static constexpr int SHARED_BYTES = STAGES_AT + (S::STAGES * STAGE_BYTES > SUMS_BYTES ? S::STAGES * STAGE_BYTES : SUMS_BYTES);
    static_assert(SHARED_BYTES <= 101376, "more shared memory than a block can have");
    static_assert(S::HANDS <= 4 && BARRIER_READ + S::STAGES <= 16 && S::K % (S::PARTS * S::STAGE) == 0 && S::TILE_M % S::PARTS == 0, "shape");

    uint32_t tid, warp, lane, part, shared, row0, col0;       // row0, col0: the tile's first output
    uint32_t piece_row, piece_col;                            // a multiplying warp's first piece in the tile
    float sum[PIECES_M][PIECES_N][4];                         // of rows row(r, 0), row(r, 1) and columns column(c), + 1

    FUSED_FN Int8Product() {
        tid = computed_here(threadIdx.x); warp = tid >> 5; lane = tid & 31; part = S::PARTS > 1 ? blockIdx.z : 0;
        shared = shared_address(block_memory); row0 = blockIdx.y * S::TILE_M; col0 = blockIdx.x * S::TILE_N;
        piece_row = warp / S::WARPS_N * 16; piece_col = warp % S::WARPS_N * (PIECES_N * 8);
    }
    FUSED_FN bool multiplies() const { return warp < uint32_t(WARPS); }
    FUSED_FN uint32_t row(int r, int h) const { return piece_row + (lane >> 2) + r * 16 * S::WARPS_M + 8 * h; }        // in the tile
    FUSED_FN uint32_t column(int c) const { return piece_col + ((lane & 3) << 1) + 8 * c; }

    // The product. behind(): what the hands do when all of K is on its way (norms, boxes); constants: FP32 numbers per column.
    template <class Behind, class... Values>
    FUSED_FN void run(const char* input, const char* input_scale, const Weight& weight, const Behind& behind, const Values*... constants) {
        static_assert(sizeof...(constants) <= S::CONSTANTS, "too many constants");
        if (tid < 32) store_shared(shared + tid * 4, 0u);
        block_barrier();
        if (multiplies()) multiply();
        else {
            feed(input, input_scale, weight);
            int which = 0; (keep_constant(which++, constants), ...);
            behind();
        }
    }
    // .. and the sums, to shared memory, there for all
    FUSED_FN void share_sums() const {
        if (multiplies()) {
            barrier_meet(1, WARPS * 32);                      // nobody reads the stages any more
            each<PIECES_M * PIECES_N * 2>([&](auto i) {
                constexpr int r = i / 2 / PIECES_N, c = i / 2 % PIECES_N, h = i % 2;
                store_shared2(sums_at(row(r, h), column(c)), {sum[r][c][2 * h], sum[r][c][2 * h + 1]});
            });
        }
        block_barrier();
    }
    // f(row, col): of the tile, for every thread's eight columns, `rows` rows from `first` on. Whole warps go round, or do not.
    template <class F> FUSED_FN void each_piece(uint32_t first, uint32_t rows, const F& f) const {
        constexpr uint32_t kAcross = S::TILE_N / 8;
        FUSED_ROLLED for (uint32_t n = tid; n < rows * kAcross; n += THREADS) f(first + n / kAcross, n % kAcross * 8);
    }
    FUSED_FN void sums(float (&v)[8], uint32_t of_row, uint32_t col) const { load8(v, sums_at(of_row, col)); }
    FUSED_FN void constant(float (&v)[8], int which, uint32_t col) const {
        load8(v, shared + CONSTANTS_AT + (which * S::TILE_N + col) * 4);
    }
    FUSED_FN static void load8(float (&v)[8], uint32_t at) {
        each<2>([&](auto i) {
            const float4 x = load_shared4(at + i * 16);
            v[4 * i] = x.x;
            v[4 * i + 1] = x.y;
            v[4 * i + 2] = x.z;
            v[4 * i + 3] = x.w;
        });
    }

    // ---- Norms of the tile's rows (the hands): LayerNorm's {mean / deviation, 1 / deviation}, or RMSNorm's {0, 1 / root mean square}
    FUSED_FN void keep_norms(const char* stats, float eps, bool rms = false) const {
        const uint32_t me = tid - WARPS * 32;
        each<(S::TILE_M + S::HANDS * 32 - 1) / (S::HANDS * 32)>([&](auto i) {
            const uint32_t r = me + i * (S::HANDS * 32); if (r >= uint32_t(S::TILE_M)) return;
            const RowNorm n = rms ? RowNorm{0.f, row_rms_scale(stats, row0 + r, S::K, eps)} : row_norm(row_sums(stats, row0 + r), S::K, eps);
            store_shared2(shared + NORMS_AT + r * 8, {n.mean, n.scale});
        });
    }
    FUSED_FN RowNorm norm(uint32_t of_row) const { const float2 n = load_shared2(shared + NORMS_AT + of_row * 8); return {n.x, n.y}; }

    // ---- FP16 [row][N], the rows and columns the block finishes (the hands bring them)
    FUSED_FN void bring_box(int which, const char* from) const {
        constexpr int kMine = S::HANDS * 32, kAcross = S::TILE_N / 8;
        const uint32_t me = tid - WARPS * 32;
        FUSED_ROLLED for (uint32_t n = me; n < uint32_t(OUT_M * kAcross); n += kMine)
            copy16_in(shared + BOXES_AT + which * BOX_BYTES + n * 16,
                      from + (static_cast<uint64_t>(row0 + part * OUT_M + n / kAcross) * S::N + col0 + n % kAcross * 8) * 2);
        copies_end();
    }
    FUSED_FN void box(float (&v)[8], int which, uint32_t out_row, uint32_t col) const {                      // out_row: from the block's first on
        const uint4 w = load_shared_words4(shared + BOXES_AT + which * BOX_BYTES + (out_row * S::TILE_N + col) * 2);
        const uint32_t x[4] = {w.x, w.y, w.z, w.w};
        each<4>([&](auto i) { const float2 y = from_fp16(x[i]); v[2 * i] = y.x; v[2 * i + 1] = y.y; });
    }

    // ---- The parts of a tile (PARTS > 1): each block gives the others its sums of the rows they finish, and adds theirs, in the
    // parts' order. partials [tile][part][row][column]: every eight bytes say in their last bit which launch wrote them: `bit`
    // has to change from launch to launch, and whoever reads looks until it is there. All parts are on the device at once.
    FUSED_FN char* partial_at(char* partials, uint32_t of_part, uint32_t of_row, uint32_t col) const {
        const uint32_t tile = blockIdx.y * gridDim.x + blockIdx.x;
        return partials + (static_cast<uint64_t>((tile * S::PARTS + of_part) * S::TILE_M + of_row) * S::TILE_N + col) * 4;
    }
    FUSED_FN void give_sums(char* partials, uint32_t bit) const {
        each_piece(0, S::TILE_M, [&](uint32_t r, uint32_t col) {
            float v[8]; sums(v, r, col);
            const bool ok = r / OUT_M != part; char* to = partial_at(partials, part, r, col);
            each<4>([&](auto i) { v[2 * i] = as_float(bits(v[2 * i]) & ~1u | bit); });
            each<2>([&](auto i) { store_pairs_if(ok, to + i * 16, {v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]}); });
        });
    }
    FUSED_FN void take_sums(float (&v)[8], const char* partials, uint32_t bit, uint32_t r, uint32_t col) const {
        float own[8]; sums(own, r, col); each<4>([&](auto i) { own[2 * i] = as_float(bits(own[2 * i]) & ~1u | bit); });
        float of[S::PARTS][8]; uint32_t off;
        do {
            off = 0;
            each<S::PARTS * 2>([&](auto i) {
                constexpr int q = i / 2, half = i % 2 * 4;
                if (part == uint32_t(q)) { each<4>([&](auto e) { of[q][half + e] = own[half + e]; }); return; }
                const uint4 x = look_at_pairs(partial_at(const_cast<char*>(partials), q, r, col) + half * 4);
                of[q][half] = as_float(x.x); of[q][half + 1] = as_float(x.y); of[q][half + 2] = as_float(x.z); of[q][half + 3] = as_float(x.w);
                off |= (x.x ^ bit) | (x.z ^ bit);
            });
        } while (off & 1u);
        each<8>([&](auto e) { v[e] = of[0][e]; each<S::PARTS - 1>([&](auto q) { v[e] = v[e] + of[q + 1][e]; }); });
    }

private:
    FUSED_FN uint32_t landed(uint32_t hand) const { return shared + hand * 4; }
    FUSED_FN uint32_t stage_at(uint32_t slot) const { return shared + STAGES_AT + slot * STAGE_BYTES; }
    FUSED_FN uint32_t sums_at(uint32_t of_row, uint32_t col) const { return shared + STAGES_AT + of_row * SUMS_PITCH + col * 4; }

    FUSED_FN void keep_constant(int which, const float* from) const {
        const uint32_t me = tid - WARPS * 32; constexpr int kMine = S::HANDS * 32;
        each<(S::TILE_N / 4 + kMine - 1) / kMine>([&](auto n) {
            const uint32_t at = (me + n * kMine) * 4;
            if (at < uint32_t(S::TILE_N)) store_shared4(shared + CONSTANTS_AT + (which * S::TILE_N + at) * 4, load_uncached4(from + col0 + at));
        });
    }

    // ---- The hands
    // Rows FIRST .. FIRST + ROWS - 1 of a stage, STAGE bytes each, PITCH apart where they come from: a warp's instruction has whole rows
    template <int FIRST, int ROWS, int PITCH> FUSED_FN void send_rows(uint32_t to, const char* from) const {
        constexpr int kAcross = S::STAGE / 16, kMine = S::HANDS * 32, kRows = kMine / kAcross;
        static_assert(ROWS % kRows == 0 && FIRST % 8 == 0, "whole rows");
        const uint32_t me = tid - WARPS * 32, r = me / kAcross, piece = me % kAcross;
        from += static_cast<uint64_t>(r) * PITCH + piece * 16;
        const uint32_t at[2] = {to + FIRST * S::STAGE + in_rows<S::STAGE>(r, piece),
                                to + FIRST * S::STAGE + in_rows<S::STAGE>(r + kRows, piece) - kRows * S::STAGE};
        each<ROWS / kRows>([&](auto n) { copy16_at<n * kRows * S::STAGE, n * kRows * PITCH>(at[n % 2], from); });
    }
    FUSED_FN void send(uint32_t slot, uint32_t step, const char* input, const char* input_scale, const char* weight) const {
        const uint32_t to = stage_at(slot), me = tid - WARPS * 32; const uint64_t k = (part * STEPS + step) * S::STAGE;
        send_rows<0, S::TILE_M, S::K>(to, input + static_cast<uint64_t>(row0) * S::K + k);
        send_rows<S::TILE_M, S::TILE_N, S::STAGE>(
            to, weight + static_cast<uint64_t>((step * S::PARTS + part) * (S::N / S::TILE_N) + blockIdx.x) * (S::TILE_N * S::STAGE));
        constexpr int kPieces = S::TILE_M / 4 * SCALES;       // of scales
        each<(kPieces + S::HANDS * 32 - 1) / (S::HANDS * 32)>([&](auto n) {
            const uint32_t i = me + n * (S::HANDS * 32), block = i / (S::TILE_M / 4), at = i % (S::TILE_M / 4) * 16;
            copy16_in(to + SCALE_AT + block * (S::TILE_M * 4) + at,
                      input_scale + ((static_cast<uint64_t>(k / S::SCALE_COLUMNS) + block) * S::M + row0) * 4 + at, 16, i < uint32_t(kPieces));
        });
        copies_end();
    }
    FUSED_FN void feed(const char* input, const char* input_scale, const Weight& weight) const {
        const uint32_t blocks = gridDim.x * gridDim.y * gridDim.z, me = ((blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) * 32 + lane;
        const uint32_t hand = warp - WARPS; uint32_t slot = 0;
        FUSED_ROLLED for (uint32_t step = 0; step < uint32_t(STEPS); ++step) {
            if (step >= uint32_t(S::STAGES)) barrier_meet(BARRIER_READ + slot, THREADS);      // until everyone has read what was there
            send(slot, step, input, input_scale, weight.at);
            if (hand == 0) FUSED_ROLLED
            for (uint32_t i = me + step * blocks * 32; i < weight.ahead_lines; i += STEPS * blocks * 32)
                fetch_line(weight.ahead + static_cast<uint64_t>(i) * 128);
            slot = slot == S::STAGES - 1 ? 0 : slot + 1;
            if (step == S::STAGES - 1) { copies_wait<S::STAGES - 1>(); warp_barrier(); say(landed(hand), 1, lane == 0); }
            if (step >= S::STAGES - 1) { copies_wait<S::STAGES - 2>(); warp_barrier(); say(landed(hand), step - S::STAGES + 3, lane == 0); }
        }
        copies_wait<0>(); warp_barrier(); say(landed(hand), STEPS, lane == 0);
    }

    // ---- The multiplying warps
    // The integer sums of a block of K start at the bits of 1.5 * 2^23: their bits, taken for a float, are then that number plus
    // the sum, and no conversion is needed; 1.5 * 2^23 times the scales comes off once, behind the loop.
    FUSED_FN void multiply() {
        constexpr int kPairs = (PIECES_N + 1) / 2;            // a matrix of the weight serves two pieces
        const uint32_t row8 = lane & 7, quarter = lane >> 3; uint32_t input_at[S::STAGE / 32], weight_at[S::STAGE / 32], start[4];
        each<S::STAGE / 32>([&](auto k) {
            input_at[k] = computed_here(in_rows<S::STAGE>(piece_row + row8 + ((quarter & 1) << 3), 2 * k + (quarter >> 1)));
            weight_at[k] = computed_here(WEIGHT_AT + in_rows<S::STAGE>(piece_col + row8 + ((quarter >> 1) << 3), 2 * k + (quarter & 1)));
        });
        const uint32_t scale_at = computed_here((piece_row + (lane >> 2)) * 4 + SCALE_AT);
        float scales[PIECES_M][2]; uint32_t slot = 0;
        each<PIECES_M * PIECES_N * 4>([&](auto i) { sum[i / 4 / PIECES_N][i / 4 % PIECES_N][i % 4] = 0.f; });
        each<PIECES_M * 2>([&](auto i) { scales[i / 2][i % 2] = 0.f; }); each<4>([&](auto i) { start[i] = computed_here(kRoundBits); });
        FUSED_ROLLED for (uint32_t step = 0; step < uint32_t(STEPS); ++step) {
            const uint32_t at = stage_at(slot);
            each<S::HANDS>([&](auto h) { wait_for(landed(h), step + 1); });
            each<SCALES>([&](auto block) {
                uint32_t b[kPairs][MMAS][4];
                each<kPairs * MMAS>([&](auto i) {
                    constexpr int c = i / MMAS, e = i % MMAS; const uint32_t from = at + weight_at[block * MMAS + e] + c * 16 * S::STAGE;
                    if constexpr (2 * c + 1 < PIECES_N) load_matrices(b[c][e], from); else load_two_matrices(b[c][e], from);
                });
                each<PIECES_M>([&](auto r) {
                    uint32_t a[MMAS][4], t[PIECES_N][4]; float scale[2];
                    each<MMAS>([&](auto e) { load_matrices(a[e], at + input_at[block * MMAS + e] + r * 16 * S::WARPS_M * S::STAGE); });
                    each<2>([&](auto h) { scale[h] = load_shared(at + scale_at + (block * S::TILE_M + r * 16 * S::WARPS_M + 8 * h) * 4); });
                    each<PIECES_N>([&](auto c) {
                        const uint32_t w[2] = {b[c / 2][0][c % 2 * 2], b[c / 2][0][c % 2 * 2 + 1]};
                        mma_int8(t[c], a[0], w, start);
                    });
                    each<(MMAS - 1) * PIECES_N>([&](auto i) {
                        constexpr int e = i / PIECES_N + 1, c = i % PIECES_N;
                        mma_int8(t[c], a[e], &b[c / 2][e][c % 2 * 2]);
                    });
                    each<PIECES_N * 4>([&](auto i) { float& s = sum[r][i / 4][i % 4]; s = fmaf(as_float(t[i / 4][i % 4]), scale[i % 4 / 2], s); });
                    each<2>([&](auto h) { scales[r][h] = scales[r][h] + scale[h]; });
                });
            });
            if (step + S::STAGES < uint32_t(STEPS)) barrier_arrive(BARRIER_READ + slot, THREADS);
            slot = slot == S::STAGES - 1 ? 0 : slot + 1;
        }
        each<PIECES_M * PIECES_N * 4>([&](auto i) {
            float& s = sum[i / 4 / PIECES_N][i / 4 % PIECES_N][i % 4]; s = fmaf(scales[i / 4 / PIECES_N][i % 4 / 2], -kRound, s);
        });
    }
};

// ── The next product's operand ──────────────────────────────────────────
FUSED_FN float largest_of_lanes(float m, int lanes) {         // over groups of 4 or 8
    m = fmaxf(m, lane_xor(m, 1)); m = fmaxf(m, lane_xor(m, 2)); return lanes == 8 ? fmaxf(m, lane_xor(m, 4)) : m;
}
FUSED_FN float sum_over_8_lanes(float s) { each<3>([&](auto i) { s = s + lane_xor(s, 1 << i); }); return s; }
// Eight columns of a row, from `col` on, of an operand INT8 [row][width] with a scale per COLUMNS (32 or 64) of them and row,
// FP32 [block of columns][rows]
struct Int8Operand { char* codes; float* scales; int width, rows; };
template <int COLUMNS> FUSED_FN void put_int8(const Int8Operand& to, uint32_t row, uint32_t col, const float (&x)[8]) {
    const Quantizer q(largest_of_lanes(own_largest(x), COLUMNS / 8));
    store(to.codes, static_cast<uint64_t>(row) * to.width + col,
          uint2{q.codes(float4{x[0], x[1], x[2], x[3]}), q.codes(float4{x[4], x[5], x[6], x[7]})});
    if (col % COLUMNS == 0) to.scales[static_cast<uint64_t>(col / COLUMNS) * to.rows + row] = q.scale;
}

}  // namespace sm89
}  // namespace groot_n17_fused
}  // namespace flash_rt
