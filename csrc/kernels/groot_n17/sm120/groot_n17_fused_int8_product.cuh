// INT8 products with block-scaled operands, and what the fused kernels do with the sums.
//
//   Y[m][n] = weight_scale[n] * sum over blocks b of K of input_scale[b][m] * (input[m][b] . weight[n][b])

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
#include "../../fused_sm120/fused_ops.cuh"

namespace flash_rt {
namespace fused {
namespace groot_n17 {

struct Int8Defaults {
    static constexpr int STAGE = 128;                         // K a stage holds
    static constexpr int SCALE_COLUMNS = 64;                  // K that shares a scale (32 or 64)
    static constexpr int PARTS = 1;                           // blocks (side by side in grid x) a tile's K is divided over
    static constexpr int OUT_BYTES = 2;                       // shared memory per output of the block
    static constexpr int BOXES = 0;                           // FP16 boxes of the output's place that are read, too
    static constexpr int FACTORS = 1;                         // product columns that become one output column
    static constexpr int CONSTANTS = 4;                       // room for so many FP32 numbers per column
    static constexpr int FROM_M = 0, FROM_N = 1;              // by tiles: rows and columns of the operand that a block of the
                                                              // launch in front writes; FROM_M == 0: wait for that whole launch
    static constexpr bool SETS_WORDS = false;                 // say of every tile that it is written
    static constexpr bool AHEAD = false;                      // load a block of K while the one in front of it is multiplied
    static constexpr bool NORMS_ROWS = false;                 // the operand's rows are normalized behind the product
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
    // Shared memory: the barriers, the columns' constants, by tiles the rows' norms, then the stages; the output goes where
    // the stages were and the boxes behind both.
    static constexpr bool BY_TILES = S::FROM_M > 0;
    static constexpr int CONSTANTS_AT = 128;
    static constexpr int NORMS_AT = CONSTANTS_AT + S::TILE_N * 4 * S::CONSTANTS;
    static constexpr int STAGES_AT = (NORMS_AT + (BY_TILES && S::NORMS_ROWS ? S::TILE_M * 8 : 0) + 1023) / 1024 * 1024;
    static constexpr int WEIGHT_AT = S::TILE_M * S::STAGE, SCALE_AT = (S::TILE_M + S::TILE_N) * S::STAGE;     // in a stage
    static constexpr int STAGE_BYTES = SCALE_AT + (S::TILE_M * 4 * SCALES + 1023) / 1024 * 1024;
    static constexpr int COPIED_BYTES = SCALE_AT + S::TILE_M * 4 * SCALES;
    static constexpr int OUTPUT_BYTES = (OUT_M * S::TILE_N * S::OUT_BYTES + 127) / 128 * 128;
    static constexpr int BOX_BYTES = OUT_M * S::TILE_N * 2;
    static constexpr int BOXES_AT
        = STAGES_AT + ((S::STAGES * STAGE_BYTES > OUTPUT_BYTES ? S::STAGES * STAGE_BYTES : OUTPUT_BYTES) + 1023) / 1024 * 1024;
    static constexpr int SHARED_BYTES = BOXES_AT + S::BOXES * BOX_BYTES;
    static_assert(16 * S::STAGES + 8 <= CONSTANTS_AT && S::TILE_N <= THREADS, "too many stages or columns");
    static_assert(PIECES_M % S::PARTS == 0 || S::WARPS_M % S::PARTS == 0, "parts must divide the rows");

    uint32_t tid, warp, lane, part, shared;
    bool copies, computes;                                    // this thread issues the copies; belongs to a computing warp
    uint32_t row0, col0;                                      // the tile's first output
    uint32_t bx, gx;                                          // the tile's column, of how many; blocks that wait for each other are side by side
    uint32_t piece_row, piece_col;                            // this warp's first piece in the tile
    const TensorMap* box_of[S::BOXES + 1];                    // the boxes to send for
    // By tiles, for feed_by_tiles(): the words it waits for, the row sums it makes norms of
    const char* words;
    const char* norm_stats; float norm_eps;
    float sum[PIECES_M][PIECES_N][4];                         // of rows row(r, 0), row(r, 1) and columns column(c), + 1

    FUSED_FN Int8Product() {
        tid = threadIdx.x; warp = tid >> 5; lane = tid & 31; part = S::PARTS > 1 ? blockIdx.x % S::PARTS : 0;
        bx = blockIdx.x / S::PARTS; gx = gridDim.x / S::PARTS;
        shared = shared_address(stages);
        copies = tid == WARPS * 32; computes = warp < WARPS;
        row0 = blockIdx.y * S::TILE_M; col0 = bx * S::TILE_N;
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
            if (tid < S::TILE_N && (S::N % S::TILE_N != 0 || col0 + tid < S::N))     // (zero for columns behind the last)
                store_shared(shared + CONSTANTS_AT + (i * S::TILE_N + tid) * 4, col0 + tid < S::N ? all[i][col0 + tid] : 0.f);
    }
    FUSED_FN float2 constant(int i, int c) const {
        return load_shared2(shared + CONSTANTS_AT + (i * S::TILE_N + column(c)) * 4);
    }

    // ---- the product
    // Waits for the operand and sends for its first stages; whatever else is read behind the wait comes after this, so that
    // no load holds the copying warp up. boxes: the FP16 tensors whose box at the block's outputs is wanted, too (box(i, ..),
    // once boxes_wait() is over); they are sent for behind the last stage, by tiles with the first.
    template <class... Boxes>
    FUSED_FN void wait(const char* words_in, const TensorMap& input, const TensorMap& input_scale, const Boxes&... boxes) {
        static_assert(sizeof...(boxes) == S::BOXES, "as many boxes as the shape says");
        if constexpr (S::BOXES > 0) {
            const TensorMap* all[] = {&boxes...};
#pragma unroll
            for (int i = 0; i < S::BOXES; ++i) box_of[i] = all[i];
        }
        if constexpr (BY_TILES) { words = words_in; return; }  // feed_by_tiles() waits, step by step
        wait_for_predecessor();
        if (!copies) return;
#pragma unroll
        for (int s = 0; s < S::STAGES - 1; ++s) copy_input(s, s, input, input_scale);
    }
    FUSED_FN void run(const TensorMap& input, const TensorMap& input_scale, const TensorMap& weight) {
        const uint32_t steps = S::PARTS == 1 ? STEPS : first_step(part + 1) - first_step(part);
#pragma unroll
        for (int r = 0; r < PIECES_M; ++r)
#pragma unroll
            for (int c = 0; c < PIECES_N; ++c)
#pragma unroll
                for (int i = 0; i < 4; ++i) sum[r][c][i] = 0.f;
        block_barrier();                                      // the copy barriers exist
        if constexpr (BY_TILES) { if (warp == WARPS) feed_by_tiles(steps, input, input_scale, weight); }
        else if (copies) {
            feed(steps, input, input_scale, weight);
            if constexpr (S::BOXES > 0) copy_boxes_in(box_of);
        }
        if (computes) { if constexpr (S::AHEAD) multiply_ahead(steps); else multiply(steps); }
        block_barrier();
    }
    FUSED_FN void boxes_wait() const { barrier_wait(boxes_landed(), 0); }
    FUSED_FN float2 box(int i, int r, int h, int c) const {
        return from_fp16(load_shared_word(shared + BOXES_AT + i * BOX_BYTES + of_pair(r, h, c)));
    }

    // ---- the parts of a tile (PARTS > 1): every block adds up the rows it finishes, its own sums first, then those of the
    // blocks behind it, round. All of them are on the device at once. partials: room for the sums; flags: a word for each
    // hand-over, zero between launches.
    FUSED_FN void add_parts(char* partials, uint32_t* flags) {
        static_assert(S::PARTS > 1, "the tile's K is in one block");
        if constexpr (PIECES_M % S::PARTS == 0) add_parts_of_warps(partials, flags); else add_parts_by_warps(partials, flags);
        row0 += part * OUT_M;
    }

    // Where a pair of this lane's 16-bit outputs lies in their box
    static constexpr int WIDE = exchanged(S::TILE_N * 2) && S::TILE_N > 64 ? S::TILE_N / 64 : 1;       // boxes side by side
    FUSED_FN uint32_t of_pair(int r, int h, int c) const {
        if constexpr (!exchanged(S::TILE_N * 2)) return (row(r, h) * S::TILE_N + column(c)) * 2;
        else return computed_here(in_box<S::TILE_N * 2, OUT_M>(piece_row + (lane >> 2), lane >> 2, (piece_col >> 3) + c)
                                  + ((lane & 3) << 2))
                    + (r * 16 * S::WARPS_M + 8 * h) * (S::TILE_N >= 64 ? 128 : S::TILE_N * 2);
    }

    // ---- the output: pairs of columns to shared memory, and the block's boxes from there
    FUSED_FN uint32_t output_at(int bytes_in_front = 0) const { return shared + STAGES_AT + bytes_in_front; }
    FUSED_FN void put(int r, int h, int c, uint32_t pair) const {
        store_shared_if(computes, output_at() + of_pair(r, h, c), pair);
    }
    FUSED_FN void copy_pairs_out(const TensorMap& to) const {  // what put() has left, a tensor of pairs of columns
#pragma unroll
        for (int w = 0; w < WIDE; ++w) copy_box_out(to, (col0 >> 1) + 32 * w, row0, output_at(w * (OUT_M * 128)));
    }
    template <class Copies> FUSED_FN void finish(char* words_out, const Copies& copy_boxes) const {
        shared_to_copy_fence();
        block_barrier();
        if (copies) {
            copy_boxes();
            copies_out_wait();
            if constexpr (S::SETS_WORDS) {                    // the copies have only been sent off when the wait returns
                stores_seen();
                tile_done(words_out, tile_at(row0, bx));     // row0: of the rows this part finishes
            }
        }
        if constexpr (BY_TILES) wait_for_predecessor();       // so that this launch ends behind the one in front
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
    FUSED_FN void copy_boxes_in(const TensorMap* const* all) const {
        barrier_expect(boxes_landed(), S::BOXES * BOX_BYTES);
#pragma unroll
        for (int i = 0; i < S::BOXES; ++i)
#pragma unroll
            for (int w = 0; w < WIDE; ++w)
                copy_box_in(shared + BOXES_AT + i * BOX_BYTES + w * (OUT_M * 128), *all[i], (col0 >> 1) + 32 * w,
                            row0 + part * OUT_M, boxes_landed());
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

    // ---- the same by tiles: a step is sent for as soon as the blocks that write its operand (FROM_M x FROM_N each) have said
    // so. Each lane of the copying warp looks at a column of those tiles, from the block's first one on, over all of its rows.
    static constexpr int FROM_ROWS = (S::TILE_M + S::FROM_M - 1) / S::FROM_M, FROM_ALL = (S::K + S::FROM_N - 1) / S::FROM_N;
    static_assert(!S::SETS_WORDS || (S::N + S::TILE_N - 1) / S::TILE_N <= OUT_M / 2, "a row of tiles has a word for two rows");
    static_assert(!BY_TILES || (S::PARTS == 1 ? FROM_ALL : (S::K / S::PARTS + S::STAGE) / S::FROM_N + 1) <= 32, "a column a lane");
    FUSED_FN uint32_t from_first() const { return step0() * S::STAGE / S::FROM_N; }
    FUSED_FN uint32_t tiles_of(uint32_t step) const {
        const uint32_t k = (step0() + step) * S::STAGE;
        const uint32_t a = k / S::FROM_N - from_first(), b = (k + S::STAGE - 1) / S::FROM_N - from_first();
        return (2u << b) - (1u << a);
    }
    FUSED_FN uint32_t tiles_done() const {
        const uint32_t column = from_first() + lane, last = (row0 + S::TILE_M - 1) / S::FROM_M;
        uint32_t n = 1;
        if (column < FROM_ALL) {
            uint32_t v[FROM_ROWS];
#pragma unroll
            for (int r = 0; r < FROM_ROWS; ++r)
                v[r] = tile_word(words, tile_at(min(row0 / S::FROM_M + r, last) * S::FROM_M, column));
#pragma unroll
            for (int r = 0; r < FROM_ROWS; ++r) n &= v[r];
        }
        const uint32_t m = lanes_that(n != 0);
        warp_barrier();
        copies_see_loads();
        return m;
    }
    FUSED_FN void feed_by_tiles(uint32_t steps, const TensorMap& input, const TensorMap& input_scale,
                                const TensorMap& weight) const {
        uint32_t slot = 0, parity = 1, done = 0;
#pragma unroll 1
        for (uint32_t step = 0; step < steps; ++step) {
            if (step >= S::STAGES) barrier_wait(empty(slot), parity);
            const uint32_t want = tiles_of(step);
            while ((done & want) != want) {
                done = tiles_done();
                if ((done & want) != want) look_again_later();
            }
            if (lane == 0) {
                if (step >= S::STAGES - 1) { barrier_expect(full(slot), COPIED_BYTES); copy_weight(slot, step, weight); }
                copy_input(slot, step, input, input_scale);
                if constexpr (S::BOXES > 0) if (step == 0) copy_boxes_in(box_of);
            }
            next(slot, parity);
        }
        if constexpr (S::NORMS_ROWS)                          // every tile of the rows is written now
#pragma unroll
            for (int i = 0; i < (S::TILE_M + 31) / 32; ++i) {
                const uint32_t row = i * 32 + lane;
                if (row >= S::TILE_M) continue;
                const RowNorm n = row_norm(row_moments(norm_stats, row0 + row, S::K), norm_eps);
                store_shared(shared + NORMS_AT + row * 8, n.scale); store_shared(shared + NORMS_AT + row * 8 + 4, n.mean);
            }
    }

    // ---- the product. A block of K is loaded, then multiplied; or (AHEAD) loaded while the one in front of it is multiplied:
    // worth its registers where the tensor cores set the pace.
    // Operands: what a block of K takes from shared memory. A matrix of the weight serves two pieces.
    struct Operands {
        uint32_t b[MMAS][(PIECES_N + 1) / 2][4], a[PIECES_M][MMAS][4];
        float scale[PIECES_M][2];
    };
    struct Places { uint32_t input[S::STAGE / 32], weight[S::STAGE / 32], scale; };
    FUSED_FN static void take_weight(Operands& o, const Places& p, uint32_t at, int block, int pair) {
#pragma unroll
        for (int e = 0; e < MMAS; ++e) {
            const uint32_t from = at + p.weight[block * MMAS + e] + pair * 16 * S::STAGE;
            if (2 * pair + 1 < PIECES_N) load_matrices(o.b[e][pair], from); else load_two_matrices(o.b[e][pair], from);
        }
    }
    FUSED_FN static void take_input(Operands& o, const Places& p, uint32_t at, int block, int r) {
#pragma unroll
        for (int e = 0; e < MMAS; ++e) load_matrices(o.a[r][e], at + p.input[block * MMAS + e] + r * 16 * S::WARPS_M * S::STAGE);
#pragma unroll
        for (int h = 0; h < 2; ++h)
            o.scale[r][h] = load_shared(at + p.scale + (block * S::TILE_M + r * 16 * S::WARPS_M + 8 * h) * 4);
    }
    FUSED_FN void release(uint32_t slot) const {
        shared_to_copy_fence();                               // the next copies into the stage come behind these reads
        warp_barrier();
        if (lane == 0) barrier_arrive(empty(slot));
    }
    // One step: its SCALES blocks, each with the loads of the block behind it (MORE: the last one's lies in the next step).
    template <bool MORE>
    FUSED_FN void step_ahead(Operands& now, const Places& p, float (&scales)[PIECES_M][2], uint32_t& slot, uint32_t& parity) {
#pragma unroll
        for (int block = 0; block < SCALES; ++block) {
            const bool turns = block == SCALES - 1, more = !turns || MORE;
            const int behind = turns ? 0 : block + 1;
            Operands then;
            uint32_t at = stage_at(slot);
#pragma unroll
            for (int pair = 0; pair < (PIECES_N + 1) / 2; ++pair) {
                const int columns = 2 * pair + 1 < PIECES_N ? 2 : 1;
                uint32_t t[PIECES_M][2][4];
#pragma unroll
                for (int e = 0; e < MMAS; ++e)
#pragma unroll
                    for (int r = 0; r < PIECES_M; ++r)
#pragma unroll
                        for (int c = 0; c < columns; ++c) {
                            if (e == 0) t[r][c][0] = t[r][c][1] = t[r][c][2] = t[r][c][3] = kRoundBits;
                            mma_int8(t[r][c], now.a[r][e], &now.b[e][pair][2 * c]);
                        }
                if (more) {
                    if (pair == 0) {
                        if (turns) { next(slot, parity); at = stage_at(slot); barrier_wait(full(slot), parity); }
#pragma unroll
                        for (int r = 0; r < PIECES_M; ++r) take_input(then, p, at, behind, r);
                    }
                    take_weight(then, p, at, behind, pair);
                }
#pragma unroll
                for (int r = 0; r < PIECES_M; ++r)
#pragma unroll
                    for (int c = 0; c < columns; ++c)
#pragma unroll
                        for (int i = 0; i < 4; ++i)
                            sum[r][2 * pair + c][i] = fmaf(as_float(t[r][c][i]), now.scale[r][i >> 1], sum[r][2 * pair + c][i]);
            }
#pragma unroll
            for (int r = 0; r < PIECES_M; ++r)
#pragma unroll
                for (int h = 0; h < 2; ++h) scales[r][h] = scales[r][h] + now.scale[r][h];
            if (more && behind == SCALES - 1) release(slot);
            if (more) now = then;
        }
    }
    FUSED_FN void multiply_ahead(uint32_t steps) {
        const uint32_t row8 = lane & 7, quarter = lane >> 3, swizzle = S::STAGE == 128 ? row8 : row8 >> 1;
        Places p;
#pragma unroll
        for (int k = 0; k < S::STAGE / 32; ++k) {
            p.input[k] = computed_here((piece_row + row8 + ((quarter & 1) << 3)) * S::STAGE
                                       + (((2 * k + (quarter >> 1)) ^ swizzle) << 4));
            p.weight[k] = computed_here((piece_col + row8 + ((quarter >> 1) << 3)) * S::STAGE
                                        + (((2 * k + (quarter & 1)) ^ swizzle) << 4) + WEIGHT_AT);
        }
        p.scale = computed_here((piece_row + (lane >> 2)) * 4 + SCALE_AT);
        float scales[PIECES_M][2];
#pragma unroll
        for (int r = 0; r < PIECES_M; ++r) scales[r][0] = scales[r][1] = 0.f;
        uint32_t slot = 0, parity = 0;
        Operands now;
        barrier_wait(full(slot), parity);
#pragma unroll
        for (int r = 0; r < PIECES_M; ++r) take_input(now, p, stage_at(0), 0, r);
#pragma unroll
        for (int pair = 0; pair < (PIECES_N + 1) / 2; ++pair) take_weight(now, p, stage_at(0), 0, pair);
        if (SCALES == 1) release(0);
#pragma unroll 1
        for (uint32_t step = 1; step < steps; ++step) step_ahead<true>(now, p, scales, slot, parity);
        step_ahead<false>(now, p, scales, slot, parity);
#pragma unroll
        for (int r = 0; r < PIECES_M; ++r)
#pragma unroll
            for (int c = 0; c < PIECES_N; ++c)
#pragma unroll
                for (int i = 0; i < 4; ++i) sum[r][c][i] = fmaf(scales[r][i >> 1], -kRound, sum[r][c][i]);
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
            release(slot);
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
        return ((blockIdx.y * gx + bx) * S::PARTS + p) * WARPS + warp;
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
            if (all == 0) look_again_later();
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
template <int BLOCK, int PITCH, int N, class P>
FUSED_FN void put_operand(const P& p, const float (&x)[P::OUT_PIECES][2][N], uint32_t to, float* scales,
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
        largest[i / 2][i % 2] = own_largest(x[i / 2][i % 2]);
        if (sums) moments[i / 2][i % 2] = own_sums(r[i / 2][i % 2]);
    }
#pragma unroll
    for (int o = 1; o < 4; o *= 2)                            // over the lanes of a row; all rows at once, their exchanges overlap
#pragma unroll
        for (int i = 0; i < P::OUT_PIECES * 2; ++i) {
            float& m = largest[i / 2][i % 2];
            float2& s = moments[i / 2][i % 2];
            m = fmaxf(m, lane_xor(m, o));
            if (sums) s = {s.x + lane_xor(s.x, o), s.y + lane_xor(s.y, o)};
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
            const bool tells = p.computes && (p.lane & 3) == 0;
            store_shared_if(tells, at, largest[i / 2][i % 2]);
            if (sums) {
                store_shared_if(tells, at + 4, moments[i / 2][i % 2].x);
                store_shared_if(tells, at + 8, moments[i / 2][i % 2].y);
            }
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
            if constexpr (exchanged(PITCH)) {
                const uint32_t row8 = p.lane >> 2, at = first_col + 8 * c;
                store_shared_if(p.computes,
                                to + computed_here(in_box<PITCH, P::OUT_M>(p.piece_row + row8, row8, at >> 4) + (at & 15) + pair)
                                    + (i / 2 * 16 * S::WARPS_M + 8 * (i % 2)) * PITCH, two);
            } else store_shared_if(p.computes, to + row * PITCH + first_col + pair + 8 * c, two);
        }
        if (leads) {
            const uint32_t block = (p.col0 / S::FACTORS + first_col) / BLOCK;
            if (S::N % S::TILE_N == 0 || block < S::N / S::FACTORS / BLOCK)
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
    FUSED_FN BlockNorm(P& p, const char* stats, float eps) {   // in front of run()
        if constexpr (P::BY_TILES) {
            p.norm_stats = stats; p.norm_eps = eps;
        } else {
#pragma unroll
            for (int i = 0; i < P::OUT_PIECES * 2; ++i) {
                const uint32_t row = p.row0 + p.row(i / 2, i % 2);
                of[i / 2][i % 2] = row_norm(row_moments(stats, row < P::S::M ? row : 0, P::S::K), eps);
            }
        }
    }
    FUSED_FN void behind(const P& p) {                         // behind run(); by tiles the copying warp has made them
        if constexpr (P::BY_TILES)
#pragma unroll
            for (int i = 0; i < P::OUT_PIECES * 2; ++i) {
                const float2 v = load_shared2(p.shared + P::NORMS_AT + p.row(i / 2, i % 2) * 8);
                of[i / 2][i % 2] = {v.y, v.x};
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

#define FUSED_FOR_PIECES(P, r, c) \
    _Pragma("unroll") for (int r = 0; r < P::OUT_PIECES; ++r) _Pragma("unroll") for (int c = 0; c < P::PIECES_N; ++c)

}  // namespace groot_n17
}  // namespace fused
}  // namespace flash_rt
