// INT8 products with block-scaled operands, and what the fused kernels do with the sums.
//
//   Y[m][n] = weight_scale[n] * sum over blocks b of K of input_scale[b][m] * (input[m][b] . weight[n][b])
//
// input [row][K] and weight [column][K] are INT8, input_scale [block of K][row] FP32. A block of threads computes a tile of
// TILE_M rows and TILE_N columns. All of K passes through a ring of stages in shared memory: one more warp than the tensor
// cores need issues the bulk copies, and a pair of copy barriers a stage says "full" (its copies have landed) and "empty"
// (every warp has read it). The next stages are on their way while one is in use.
//
// A kernel is written as
//
//     struct Shape : Int8Defaults { static constexpr int M = .., N = .., K = .., TILE_M = .., ...; };
//     Int8Product<Shape> p;
//     p.start(weight);                      // in front of the wait: constants only
//     p.keep_constants(weight_scale, ..);
//     FUSED_KEEP_LOADS_ABOVE();
//     p.wait(rows_ready_in, input, input_scale);
//     p.run(input, input_scale, weight);    // -> p.sum
//     ...                                   // the block's output into shared memory
//     p.finish(rows_ready_out, [&] { copy_box_out(..); });
#pragma once
#include "groot_n17_fused_ops.cuh"

namespace flash_rt {
namespace groot_n17_fused {

struct Int8Defaults {
    static constexpr int STAGE = 128;                         // K a stage holds
    static constexpr int SCALE_COLUMNS = 64;                  // K that shares a scale (32 or 64)
    static constexpr int PARTS = 1;                           // blocks (grid z) a tile's K is divided over
    static constexpr int OUT_BYTES = 2;                       // shared memory per output of the block
    static constexpr int BOXES = 0;                           // FP16 boxes of the output's place that are read, too
    static constexpr int FACTORS = 1;                         // product columns that become one output column
    static constexpr int CONSTANTS = 4;                       // room for so many FP32 numbers per column
    static constexpr int WAIT_ROWS = 0, WAIT_BLOCKS = 0;      // rows and blocks of a counter waited for; 0: for the launch
    static constexpr bool COUNTS_ROWS = false;
};

template <class Shape>
struct Int8Product {
    using S = Shape;
    static constexpr int WARPS = S::WARPS_M * S::WARPS_N, THREADS = (WARPS + 1) * 32;
    static constexpr int PIECES_M = S::TILE_M / (16 * S::WARPS_M), PIECES_N = S::TILE_N / (8 * S::WARPS_N);
    // A warp computes PIECES_M x PIECES_N pieces of 16 x 8, its rows of pieces WARPS_M apart. With PARTS > 1 a block finishes
    // OUT_M of the tile's rows, a warp OUT_PIECES of its rows of pieces (or, if it has only one, some warps finish theirs).
    static constexpr int OUT_M = S::TILE_M / S::PARTS;
    static constexpr int OUT_PIECES = PIECES_M % S::PARTS == 0 ? PIECES_M / S::PARTS : PIECES_M;
    static constexpr int STEPS = S::K / S::STAGE, SCALES = S::STAGE / S::SCALE_COLUMNS, MMAS = S::SCALE_COLUMNS / 32;
    // Shared memory: the barriers, the columns' constants, then the stages; the output goes where the stages were
    // and the boxes behind both.
    static constexpr int CONSTANTS_AT = 128;
    static constexpr int STAGES_AT = (CONSTANTS_AT + S::TILE_N * 4 * S::CONSTANTS + 1023) / 1024 * 1024;
    static constexpr int WEIGHT_AT = S::TILE_M * S::STAGE, SCALE_AT = (S::TILE_M + S::TILE_N) * S::STAGE;     // in a stage
    static constexpr int STAGE_BYTES = SCALE_AT + (S::TILE_M * 4 * SCALES + 1023) / 1024 * 1024;
    static constexpr int COPIED_BYTES = SCALE_AT + S::TILE_M * 4 * SCALES;
    static constexpr int OUTPUT_BYTES = (OUT_M * S::TILE_N * S::OUT_BYTES + 127) / 128 * 128;
    static constexpr int BOX_BYTES = OUT_M * S::TILE_N * 2;
    static constexpr int BOXES_AT
        = STAGES_AT + (S::STAGES * STAGE_BYTES > OUTPUT_BYTES ? S::STAGES * STAGE_BYTES : OUTPUT_BYTES);
    static constexpr int SHARED_BYTES = BOXES_AT + S::BOXES * BOX_BYTES;
    static_assert(16 * S::STAGES + 8 <= CONSTANTS_AT && S::TILE_N <= THREADS, "too many stages or columns");
    static_assert(PIECES_M % S::PARTS == 0 || S::WARPS_M % S::PARTS == 0, "parts must divide the rows");

    uint32_t tid, warp, lane, part, shared;
    bool copies, computes;                                    // this thread issues the copies; belongs to a computing warp
    uint32_t row0, col0;                                      // the tile's first output
    uint32_t piece_row, piece_col;                            // this warp's first piece in the tile
    float sum[PIECES_M][PIECES_N][4];                         // of rows row(r, 0), row(r, 1) and columns column(c), + 1

    FUSED_FN Int8Product() {
        tid = threadIdx.x; warp = tid >> 5; lane = tid & 31; part = S::PARTS > 1 ? blockIdx.z : 0;
        shared = shared_address(stages);
        copies = tid == WARPS * 32; computes = warp < WARPS;
        row0 = blockIdx.y * S::TILE_M; col0 = blockIdx.x * S::TILE_N;
        const uint32_t place = computes ? warp : 0;           // the copying warp goes along with warp 0 and stores nothing
        piece_row = place / S::WARPS_N * 16; piece_col = place % S::WARPS_N * (PIECES_N * 8);
    }
    // Row of the sums of piece r, half h, and column of piece c, in the tile
    FUSED_FN uint32_t row(int r, int h) const { return piece_row + (lane >> 2) + r * 16 * S::WARPS_M + 8 * h; }
    FUSED_FN uint32_t column(int c) const { return piece_col + ((lane & 3) << 1) + 8 * c; }

    // ---- in front of the wait
    FUSED_FN void start(const TensorMap& weight) const {
        let_successor_start();
        if (!copies) return;
#pragma unroll
        for (int s = 0; s < S::STAGES; ++s) { barrier_init(full(s), 1); barrier_init(empty(s), WARPS); }
        if (S::BOXES) barrier_init(boxes_landed(), 1);
        barrier_init_fence();
#pragma unroll
        for (int s = 0; s < S::STAGES - 1; ++s) { barrier_expect(full(s), COPIED_BYTES); copy_weight(s, s, weight); }
    }
    // FP32 numbers per output column; constant(i, c): those of columns column(c), + 1 of the i-th
    template <class... Values> FUSED_FN void keep_constants(const Values*... values) const {
        static_assert(sizeof...(values) <= S::CONSTANTS, "too many constants");
        const float* all[] = {values...};
#pragma unroll
        for (int i = 0; i < int(sizeof...(values)); ++i)
            if (tid < S::TILE_N && col0 + tid < S::N)
                store_shared(shared + CONSTANTS_AT + (i * S::TILE_N + tid) * 4, all[i][col0 + tid]);
    }
    FUSED_FN float2 constant(int i, int c) const {
        return load_shared2(shared + CONSTANTS_AT + (i * S::TILE_N + column(c)) * 4);
    }

    // ---- the product
    // Waits for the operand and sends for its first stages; whatever else is read behind the wait comes after this, so that
    // no load holds the copying warp up. boxes: the FP16 tensors whose box at the block's outputs is wanted, too (box(i, ..),
    // once boxes_wait() is over).
    template <class... Boxes>
    FUSED_FN void wait(const char* rows_ready, const TensorMap& input, const TensorMap& input_scale, const Boxes&... boxes) const {
        static_assert(sizeof...(boxes) == S::BOXES, "as many boxes as the shape says");
        if constexpr (S::WAIT_ROWS > 0) {
            constexpr int kCounters = S::TILE_M > S::WAIT_ROWS ? S::TILE_M / S::WAIT_ROWS : 1;
            if (warp == WARPS) await_rows(rows_ready, row0 / S::WAIT_ROWS, kCounters, S::WAIT_BLOCKS);
            block_barrier();
        } else {
            wait_for_predecessor();
        }
        if (!copies) return;
#pragma unroll
        for (int s = 0; s < S::STAGES - 1; ++s) copy_input(s, s, input, input_scale);
        if constexpr (S::BOXES > 0) {
            const TensorMap* all[] = {&boxes...};
            barrier_expect(boxes_landed(), S::BOXES * BOX_BYTES);
#pragma unroll
            for (int i = 0; i < S::BOXES; ++i)
                copy_box_in(shared + BOXES_AT + i * BOX_BYTES, *all[i], col0 >> 1, row0 + part * OUT_M, boxes_landed());
        }
    }
    FUSED_FN void run(const TensorMap& input, const TensorMap& input_scale, const TensorMap& weight) {
        const uint32_t steps = S::PARTS == 1 ? STEPS : first_step(part + 1) - first_step(part);
#pragma unroll
        for (int r = 0; r < PIECES_M; ++r)
#pragma unroll
            for (int c = 0; c < PIECES_N; ++c)
#pragma unroll
                for (int i = 0; i < 4; ++i) sum[r][c][i] = 0.f;
        block_barrier();                                                      // the copy barriers exist
        if (copies) feed(steps, input, input_scale, weight);
        if (computes) multiply(steps);
        block_barrier();
    }
    FUSED_FN void boxes_wait() const { barrier_wait(boxes_landed(), 0); }
    FUSED_FN float2 box(int i, int r, int h, int c) const {
        return from_fp16(load_shared_word(shared + BOXES_AT + i * BOX_BYTES + (row(r, h) * S::TILE_N + column(c)) * 2));
    }

    // ---- the parts of a tile (PARTS > 1): every block adds up the rows it finishes, its own sums first, then those of the
    // blocks behind it, round. All of them are on the device at once. partials: room for the sums; flags: a word for each
    // hand-over, zero between launches.
    FUSED_FN void add_parts(char* partials, uint32_t* flags) {
        static_assert(S::PARTS > 1, "the tile's K is in one block");
        if constexpr (PIECES_M % S::PARTS == 0) add_parts_of_warps(partials, flags); else add_parts_by_warps(partials, flags);
        row0 += part * OUT_M;
    }

    // ---- the output: pairs of columns to shared memory, and the block's boxes from there
    FUSED_FN uint32_t output_at(int bytes_in_front = 0) const { return shared + STAGES_AT + bytes_in_front; }
    FUSED_FN void put(int r, int h, int c, uint32_t pair) const {
        if (computes) store_shared(output_at() + (row(r, h) * S::TILE_N + column(c)) * 2, pair);
    }
    template <class Copies> FUSED_FN void finish(char* rows_ready, const Copies& copy_boxes) const {
        shared_to_copy_fence();
        block_barrier();
        if (copies) {
            copy_boxes();
            copies_out_wait();
            if constexpr (S::COUNTS_ROWS) count_rows(rows_ready, blockIdx.y);
        }
        if constexpr (S::WAIT_ROWS > 0) wait_for_predecessor();               // so that this launch ends behind the one in front
    }

private:
    FUSED_FN uint32_t full(uint32_t stage) const { return shared + 8 * stage; }
    FUSED_FN uint32_t empty(uint32_t stage) const { return shared + 8 * S::STAGES + 8 * stage; }
    FUSED_FN uint32_t boxes_landed() const { return shared + 16 * S::STAGES; }
    FUSED_FN uint32_t stage_at(uint32_t stage) const { return shared + STAGES_AT + stage * STAGE_BYTES; }
    FUSED_FN static uint32_t first_step(uint32_t of_part) { return of_part * STEPS / S::PARTS; }
    FUSED_FN uint32_t step0() const { return S::PARTS == 1 ? 0 : first_step(part); }

    FUSED_FN void copy_weight(uint32_t slot, uint32_t step, const TensorMap& weight) const {
        copy_box_in(stage_at(slot) + WEIGHT_AT, weight, (step0() + step) * S::STAGE, col0, full(slot));
    }
    FUSED_FN void copy_input(uint32_t slot, uint32_t step, const TensorMap& input, const TensorMap& input_scale) const {
        copy_box_in(stage_at(slot), input, (step0() + step) * S::STAGE, row0, full(slot));
        copy_box_in(stage_at(slot) + SCALE_AT, input_scale, row0, (step0() + step) * SCALES, full(slot));
    }
    FUSED_FN static void next(uint32_t& slot, uint32_t& parity) {
        const bool last = slot == S::STAGES - 1;
        parity = last ? parity ^ 1 : parity;
        slot = last ? 0 : slot + 1;
    }
    FUSED_FN void feed(uint32_t steps, const TensorMap& input, const TensorMap& input_scale, const TensorMap& weight) const {
        uint32_t slot = S::STAGES - 1, parity = 1;
#pragma unroll 1
        for (uint32_t step = S::STAGES - 1; step < steps; ++step) {
            if (step >= S::STAGES) barrier_wait(empty(slot), parity);
            barrier_expect(full(slot), COPIED_BYTES);
            copy_weight(slot, step, weight);
            copy_input(slot, step, input, input_scale);
            next(slot, parity);
        }
    }

    // The integer sums of a block of K start at the bits of 1.5 * 2^23: their bits, taken for a float, are then that number
    // plus the sum, and no conversion is needed; 1.5 * 2^23 times the scales comes off once, behind the loop.
    FUSED_FN void multiply(uint32_t steps) {
        // The copies lay rows of 128 (64) bytes down with their 16-byte pieces exchanged by the row's number, so that the
        // eight rows a matrix load reads lie in different banks.
        const uint32_t row8 = lane & 7, quarter = lane >> 3, swizzle = S::STAGE == 128 ? row8 : row8 >> 1;
        uint32_t input_at[S::STAGE / 32], weight_at[S::STAGE / 32];
#pragma unroll
        for (int k = 0; k < S::STAGE / 32; ++k) {
            input_at[k] = computed_here((piece_row + row8 + ((quarter & 1) << 3)) * S::STAGE
                                        + (((2 * k + (quarter >> 1)) ^ swizzle) << 4));
            weight_at[k] = computed_here((piece_col + row8 + ((quarter >> 1) << 3)) * S::STAGE
                                         + (((2 * k + (quarter & 1)) ^ swizzle) << 4) + WEIGHT_AT);
        }
        const uint32_t scale_at = computed_here((piece_row + (lane >> 2)) * 4 + SCALE_AT);
        float scales[PIECES_M][2];
#pragma unroll
        for (int r = 0; r < PIECES_M; ++r) scales[r][0] = scales[r][1] = 0.f;
        uint32_t slot = 0, parity = 0;
#pragma unroll 1
        for (uint32_t step = 0; step < steps; ++step) {
            const uint32_t at = stage_at(slot);
            barrier_wait(full(slot), parity);
#pragma unroll
            for (int block = 0; block < SCALES; ++block) {
                uint32_t b[MMAS][(PIECES_N + 1) / 2][4];
#pragma unroll
                for (int c = 0; c < PIECES_N; c += 2)
#pragma unroll
                    for (int e = 0; e < MMAS; ++e) {
                        const uint32_t from = at + weight_at[block * MMAS + e] + c * 8 * S::STAGE;
                        if (c + 1 < PIECES_N) load_matrices(b[e][c / 2], from); else load_two_matrices(b[e][c / 2], from);
                    }
#pragma unroll
                for (int r = 0; r < PIECES_M; ++r) {
                    uint32_t a[MMAS][4];
                    float scale[2];
#pragma unroll
                    for (int e = 0; e < MMAS; ++e)
                        load_matrices(a[e], at + input_at[block * MMAS + e] + r * 16 * S::WARPS_M * S::STAGE);
#pragma unroll
                    for (int h = 0; h < 2; ++h)
                        scale[h] = load_shared(at + scale_at + (block * S::TILE_M + r * 16 * S::WARPS_M + 8 * h) * 4);
#pragma unroll
                    for (int c = 0; c < PIECES_N; ++c) {
                        uint32_t t[4] = {kRoundBits, kRoundBits, kRoundBits, kRoundBits};
#pragma unroll
                        for (int e = 0; e < MMAS; ++e) mma_int8(t, a[e], &b[e][c / 2][2 * (c & 1)]);
#pragma unroll
                        for (int i = 0; i < 4; ++i) sum[r][c][i] = fmaf(as_float(t[i]), scale[i >> 1], sum[r][c][i]);
                    }
#pragma unroll
                    for (int h = 0; h < 2; ++h) scales[r][h] = scales[r][h] + scale[h];
                }
            }
            shared_to_copy_fence();
            warp_barrier();
            if (lane == 0) barrier_arrive(empty(slot));
            next(slot, parity);
        }
#pragma unroll
        for (int r = 0; r < PIECES_M; ++r)
#pragma unroll
            for (int c = 0; c < PIECES_N; ++c)
#pragma unroll
                for (int i = 0; i < 4; ++i) sum[r][c][i] = fmaf(scales[r][i >> 1], -kRound, sum[r][c][i]);
    }

    // Hand-overs: 16 bytes a lane and piece, written by a warp of one part for the same warp of another.
    static constexpr int GIVEN = OUT_PIECES * PIECES_N;
    static constexpr bool SHARED_OUT = PIECES_M % S::PARTS == 0;              // every warp finishes some of its pieces
    FUSED_FN uint32_t giver(uint32_t p) const {
        return ((blockIdx.y * gridDim.x + blockIdx.x) * S::PARTS + p) * WARPS + warp;
    }
    FUSED_FN char* given_at(char* partials, uint32_t p, uint32_t to) const {
        const uint32_t which = SHARED_OUT ? giver(p) * S::PARTS + to : giver(p);
        return partials + static_cast<uint64_t>(which) * (GIVEN * 512) + (lane << 4);
    }
    FUSED_FN volatile uint32_t* flag_at(uint32_t* flags, uint32_t p, uint32_t to) const {
        return flags + (SHARED_OUT ? giver(p) * S::PARTS + to : giver(p));
    }
    FUSED_FN void give(char* to, int first_piece) const {
#pragma unroll
        for (int i = 0; i < GIVEN; ++i) {
            const float (&v)[4] = sum[first_piece + i / PIECES_N][i % PIECES_N];
            store<float4>(to, i * 512, float4{v[0], v[1], v[2], v[3]});
        }
    }
    FUSED_FN void take(const char* from) {                                    // on top of the first OUT_PIECES rows of pieces
        float4 v[GIVEN];
#pragma unroll
        for (int i = 0; i < GIVEN; ++i) v[i] = load<float4>(from, i * 512);
#pragma unroll
        for (int i = 0; i < GIVEN; ++i) {
            float (&s)[4] = sum[i / PIECES_N][i % PIECES_N];
            s[0] = s[0] + v[i].x; s[1] = s[1] + v[i].y; s[2] = s[2] + v[i].z; s[3] = s[3] + v[i].w;
        }
    }

    FUSED_FN void add_parts_of_warps(char* partials, uint32_t* flags) {
        if (!computes) return;
        float own[OUT_PIECES][PIECES_N][4];
#pragma unroll
        for (int p = 0; p < S::PARTS; ++p) {
#pragma unroll
            for (int i = 0; i < GIVEN * 4; ++i) {
                const float v = sum[p * OUT_PIECES + i / 4 / PIECES_N][i / 4 % PIECES_N][i % 4];
                float& o = own[i / 4 / PIECES_N][i / 4 % PIECES_N][i % 4];
                o = p == 0 || part == p ? v : o;
            }
            if (part != p) give(given_at(partials, part, p), p * OUT_PIECES);
        }
#pragma unroll
        for (int i = 0; i < GIVEN * 4; ++i)
            sum[i / 4 / PIECES_N][i / 4 % PIECES_N][i % 4] = own[i / 4 / PIECES_N][i / 4 % PIECES_N][i % 4];
        __threadfence();
        warp_barrier();
        volatile uint32_t* come[S::PARTS];
        const char* from[S::PARTS];
#pragma unroll
        for (int i = 1; i < S::PARTS; ++i) {
            const uint32_t other = (part + i) % S::PARTS;
            if (lane == 0) *flag_at(flags, part, other) = 1;
            come[i] = flag_at(flags, other, part); from[i] = given_at(partials, other, part);
        }
        uint32_t all;                                         // one look at all the words: a look is a trip to the L2 cache
        do {
            all = *come[1];
#pragma unroll
            for (int i = 2; i < S::PARTS; ++i) all &= *come[i];
        } while (all == 0);
        warp_barrier();
#pragma unroll
        for (int i = 1; i < S::PARTS; ++i)
            if (lane == 0) *come[i] = 0;
#pragma unroll
        for (int i = 1; i < S::PARTS; ++i) take(from[i]);
    }

    FUSED_FN void add_parts_by_warps(char* partials, uint32_t* flags) {
        constexpr int kOwn = S::WARPS_M / S::PARTS;                           // of a column of warps, those a part keeps
        const uint32_t warp_row = piece_row / 16, owner = warp_row / kOwn;
        if (computes && owner != part) {
            give(given_at(partials, part, 0), 0);
            __threadfence();
            warp_barrier();
            if (lane == 0) *flag_at(flags, part, 0) = 1;
        } else if (computes) {
#pragma unroll
            for (int i = 1; i < S::PARTS; ++i) {
                const uint32_t other = (part + i) % S::PARTS;
                volatile uint32_t* come = flag_at(flags, other, 0);
                while (*come == 0) {}
                warp_barrier();
                if (lane == 0) *come = 0;
                take(given_at(partials, other, 0));
            }
        }
        computes = computes && owner == part;
        piece_row = warp_row % kOwn * 16;
    }
};

// ── The next product's operand from a block's outputs ───────────────────
// Codes of x[piece][half][two values per piece of 8 columns] go to shared memory at `to`, rows `pitch` bytes apart, and a scale
// per row and BLOCK columns to scales [block of columns][row]. Warps that share such a block of columns agree on its largest
// magnitude first. With stats, the row sums of r (the residual behind x) go there.
template <int BLOCK, int N, class P>
FUSED_FN void put_operand(const P& p, const float (&x)[P::OUT_PIECES][2][N], uint32_t to, int pitch, float* scales,
                          const float (*r)[2][N] = nullptr, char* stats = nullptr) {
    using S = typename P::S;
    constexpr int kSharing = BLOCK / (4 * N), kGroups = S::WARPS_N / kSharing;
    static_assert(kSharing >= 1 && S::WARPS_N % kSharing == 0, "a warp has at most one block of columns in a row");
    const uint32_t warp_n = p.piece_col / (P::PIECES_N * 8), pair = (p.lane & 3) << 1;
    const uint32_t first_col = p.piece_col / S::FACTORS;
    const bool sums = stats != nullptr, leads = p.computes && (p.lane & 3) == 0 && warp_n % kSharing == 0;
    float largest[P::OUT_PIECES][2];
    float2 moments[P::OUT_PIECES][2];
#pragma unroll
    for (int i = 0; i < P::OUT_PIECES * 2; ++i) {
        largest[i / 2][i % 2] = largest_magnitude(x[i / 2][i % 2]);
        if (sums) moments[i / 2][i % 2] = sum_and_squares(r[i / 2][i % 2]);
    }
    if constexpr (kSharing > 1) {
        const int kNumbers = sums ? 3 : 1;
        const auto place = [&](int i, int w) {
            const uint32_t row = p.row(i / 2, i % 2);
            return p.output_at(P::OUTPUT_BYTES) + ((row * kGroups + warp_n / kSharing) * kSharing + w) * kNumbers * 4;
        };
        static_assert(P::STAGES_AT + P::OUTPUT_BYTES + P::OUT_M * S::WARPS_N * 12 <= P::BOXES_AT, "no room for the exchange");
#pragma unroll
        for (int i = 0; i < P::OUT_PIECES * 2; ++i) {
            const uint32_t at = place(i, warp_n % kSharing);
            if (!p.computes || (p.lane & 3) != 0) continue;
            store_shared(at, largest[i / 2][i % 2]);
            if (sums) { store_shared(at + 4, moments[i / 2][i % 2].x); store_shared(at + 8, moments[i / 2][i % 2].y); }
        }
        block_barrier();
#pragma unroll
        for (int i = 0; i < P::OUT_PIECES * 2; ++i)
#pragma unroll
            for (int w = 0; w < kSharing; ++w) {
                const uint32_t at = place(i, w);
                const float m = load_shared(at);
                largest[i / 2][i % 2] = w == 0 ? m : fmaxf(largest[i / 2][i % 2], m);
                if (sums) {
                    const float2 v = {load_shared(at + 4), load_shared(at + 8)};
                    float2& s = moments[i / 2][i % 2];
                    s = w == 0 ? v : float2{s.x + v.x, s.y + v.y};
                }
            }
    }
#pragma unroll
    for (int i = 0; i < P::OUT_PIECES * 2; ++i) {
        const Quantizer q(largest[i / 2][i % 2]);
        const uint32_t row = p.row(i / 2, i % 2);
#pragma unroll
        for (int c = 0; c < N / 2; ++c) {
            const uint16_t two = static_cast<uint16_t>(q.codes(x[i / 2][i % 2][2 * c], x[i / 2][i % 2][2 * c + 1]));
            if (p.computes) store_shared(to + row * pitch + first_col + pair + 8 * c, two);
        }
        if (leads) {
            const uint32_t block = (p.col0 / S::FACTORS + first_col) / BLOCK;
            scales[static_cast<uint64_t>(block) * S::M + p.row0 + row] = q.scale;
            if (sums) add_row_sums(stats, p.row0 + row, moments[i / 2][i % 2].x, moments[i / 2][i % 2].y);
        }
    }
}

// This lane's outputs in a piece: of rows row(r, 0) and row(r, 1), two columns each
struct Piece { float2 half[2]; };

// The sums as the product of the normalized operand: norm_c1 = weight_scale * W w, norm_c2 = weight_scale * W t + b.
template <class P>
struct BlockNorm {
    RowNorm of[P::OUT_PIECES][2];
    FUSED_FN BlockNorm(const P& p, const char* stats, float eps) {
#pragma unroll
        for (int i = 0; i < P::OUT_PIECES * 2; ++i) {
            const uint32_t row = p.row0 + p.row(i / 2, i % 2);
            of[i / 2][i % 2] = row_norm(row_moments(stats, row < P::S::M ? row : 0, P::S::K), eps);
        }
    }
    // Constants 0, 1, 2 of the product: weight_scale, norm_c1, norm_c2
    FUSED_FN Piece operator()(const P& p, int r, int c) const {
        const float2 scale = p.constant(0, c), c1 = p.constant(1, c), c2 = p.constant(2, c);
        const float (&s)[4] = p.sum[r][c];
        const RowNorm n0 = of[r][0], n1 = of[r][1];
        return {{{fmaf(s[0] * scale.x, n0.scale, fmaf(-n0.mean, c1.x, c2.x)),
                  fmaf(s[1] * scale.y, n0.scale, fmaf(-n0.mean, c1.y, c2.y))},
                 {fmaf(s[2] * scale.x, n1.scale, fmaf(-n1.mean, c1.x, c2.x)),
                  fmaf(s[3] * scale.y, n1.scale, fmaf(-n1.mean, c1.y, c2.y))}}};
    }
};
// The same for a norm without mean and shift (RMSNorm)
template <class P>
struct BlockRms {
    float scale[P::OUT_PIECES][2];
    FUSED_FN BlockRms(const P& p, const char* stats, float eps) {
#pragma unroll
        for (int i = 0; i < P::OUT_PIECES * 2; ++i)
            scale[i / 2][i % 2] = row_rms_scale(stats, p.row0 + p.row(i / 2, i % 2), P::S::K, eps);
    }
    FUSED_FN Piece operator()(const P& p, int r, int c) const {
        const float2 w = p.constant(0, c);
        const float (&s)[4] = p.sum[r][c];
        return {{{s[0] * w.x * scale[r][0], s[1] * w.y * scale[r][0]}, {s[2] * w.x * scale[r][1], s[3] * w.y * scale[r][1]}}};
    }
};
template <class P>
FUSED_FN Piece with_bias(const P& p, int r, int c) {                          // constants 0, 1: weight_scale, bias
    const float2 w = p.constant(0, c), b = p.constant(1, c);
    const float (&s)[4] = p.sum[r][c];
    return {{{fmaf(s[0], w.x, b.x), fmaf(s[1], w.y, b.y)}, {fmaf(s[2], w.x, b.x), fmaf(s[3], w.y, b.y)}}};
}
// A pair (x, y) turned by the angle whose (cosine, sine) is t
FUSED_FN uint32_t rotated(float2 v, float2 t) {
    return to_bf16(fmaf(v.x, t.x, -(v.y * t.y)), fmaf(v.y, t.x, v.x * t.y));
}

#define FUSED_FOR_PIECES(P, r, c) \
    _Pragma("unroll") for (int r = 0; r < P::OUT_PIECES; ++r) _Pragma("unroll") for (int c = 0; c < P::PIECES_N; ++c)

}  // namespace groot_n17_fused
}  // namespace flash_rt
