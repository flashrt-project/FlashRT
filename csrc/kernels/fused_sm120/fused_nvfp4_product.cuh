// NVFP4 products for operands of a few dozen rows, and what the fused kernels do with the sums.
//
// At these sizes the tensor cores need a fraction of the time the weights take to arrive. So a block requests its weights in
// front of the wait and keeps them in registers, and takes all of K, so that nobody has to write and add partial sums.
//
// Weights lie as the tensor cores read them: for every 8 columns and 128 of K 512 bytes of E2M1 codes (16 a lane) and 64 of
// UE4M3 scales (one for 16 of K). Operands lie in one of three ways:
//   rows    codes [row][K / 2] and scales [row][K / 16];
//   units   of 16 rows x 256 of K: 128 bytes of codes a row, its eight 16-byte pieces exchanged by the row's number (the rows a
//           tensor-core step reads then meet no bank of shared memory twice), then 2 x 16 rows of 8 bytes of scales. With K
//           in parts the first 256 of every part lie together, then the next of every part: a step's units, which come at once;
//   sheets  for blocks of 48 rows: 48 rows x 256 of K, first the scales of its three units, then their codes row by row. A
//           copy ends behind the last row there is, and the empty rows stay where they are.
// A hundred blocks want the same operand at the same time and the L2 cache serves a line to one after the other, so its
// writer leaves several copies and the readers share them out.
#pragma once
#include "fused_nvfp4.cuh"

namespace flash_rt {
namespace fused {

// ── Operands ────────────────────────────────────────────────────────────
// Where 16 values of a row go: 8 bytes, and one
struct Place { char *codes, *scale; FUSED_FN uint64_t seen() const { return as_word(codes) ^ as_word(scale); } };
// A unit. One of fewer than 16 rows has its scales in front, so that a copy of it ends behind its last row. What a tensor-core
// step then takes for the other rows is whatever lies there, and nobody uses their sums.
template <int ROWS>
struct Unit {
    static constexpr int BYTES = 256 + ROWS * 128, SCALES = ROWS < 16 ? 0 : 2048, CODES = ROWS < 16 ? 256 : 0;
    FUSED_FN static Place place(char* unit, uint32_t row, uint32_t block) {      // block: of the 16 in a row
        return {unit + (CODES + (row << 7) + ((((block >> 1) & 7) ^ (row & 7)) << 4) + ((block & 1) << 3)),
                unit + ((((block >> 3) & 1) << 7) + (row << 3) + (block & 7) + SCALES)};
    }
};
constexpr int kSheetBytes = 3 * Unit<16>::BYTES, kSheetCodes = 768;

struct InRows {                                               // codes and scales apart
    char *codes, *scales; int width;
    FUSED_FN Place operator()(uint32_t row, uint32_t block) const {
        return {codes + static_cast<uint64_t>(row) * (width / 2) + (block << 3),
                scales + static_cast<uint64_t>(row) * (width / 16) + block};
    }
};
// For a reader with 16 rows and K in PARTS parts: a tile's units step by step
template <int PARTS, int UNIT_ROWS = 16>
struct InSteps {
    char* units; int per_row_tile;
    FUSED_FN Place operator()(uint32_t row, uint32_t block) const {
        const uint32_t unit = block >> 4, steps = per_row_tile / PARTS;
        const uint64_t at = (row >> 4) * per_row_tile + unit % steps * PARTS + unit / steps;
        return Unit<UNIT_ROWS>::place(units + at * Unit<UNIT_ROWS>::BYTES, row & 15, block & 15);
    }
};
// For a reader with 48 rows and K = 1536 in two halves: the sheets of columns 0, 768, 256, 1024, 512, 1280
struct InSheets {
    char* sheets;
    FUSED_FN Place operator()(uint32_t row, uint32_t block) const {
        const uint32_t columns = block >> 4, run = columns < 3 ? columns * 2 : columns * 2 - 5, b = block & 15;
        char* sheet = sheets + static_cast<uint64_t>(run) * kSheetBytes;
        return {sheet + (kSheetCodes + (row << 7) + (((b >> 1) ^ (row & 7)) << 4) + ((b & 1) << 3)),
                sheet + (((row >> 4) << 8) + ((b >> 3) << 7) + ((row & 15) << 3) + (b & 7))};
    }
};
// Four neighbouring lanes' part of 16 values of a row, from the piece's column on, in COPIES copies, SPACING bytes from one to
// the next. to: the place of the 16
template <int COPIES, int SPACING = 0>
FUSED_FN void put_nvfp4(uint32_t codes, uint32_t scale, const Quad& piece, const Place& to) {
    static_assert(COPIES == 1 || SPACING > 0, "copies one over the other");
    char* at = to.codes + ((piece.col & 15) >> 1);
#pragma unroll
    for (int i = 0; i < COPIES; ++i) store_if(piece.ok, at + i * SPACING, static_cast<uint16_t>(codes));
#pragma unroll
    for (int i = 0; i < COPIES; ++i) store_byte_if(piece.ok && (piece.col & 15) == 0, to.scale + i * SPACING, scale);
}
template <int COPIES, int SPACING = 0>
FUSED_FN void store_nvfp4(const float (&x)[4], const Quad& piece, const Place& to) {
    const BlockScale scale(largest_magnitude(x));
    put_nvfp4<COPIES, SPACING>(scale.codes(x[0], x[1], x[2], x[3]), scale.code, piece, to);
}

struct Nothing { FUSED_FN void operator()() const {} };

// ── The product ─────────────────────────────────────────────────────────
// When the copies of an operand in units are sent for: all at once; a step's kApart cycles behind those of the step in front, so
// that not all blocks ask for everything in the same moment; or the first step's, and the others' once those are there.
enum class Send { kAtOnce, kApart, kFirstStepFirst };
constexpr int kApart = 500;

struct Nvfp4Defaults {
    static constexpr int COPIES = 1, SPACING = 0;             // of the operand: block x takes the (x % COPIES)-th
    static constexpr int UNIT_ROWS = 16;                      // of an operand in units (Unit)
    static constexpr Cached WEIGHTS = Cached::kAsUsual;       // what the L2 cache is told about the weights
    static constexpr Successor SUCCESSOR = Successor::kFromTheTop;
    static constexpr bool SCALES_SHARED_OUT = false;          // a quad's lanes hold scales of different steps: fewer registers
    static constexpr bool SUMS_OVER_OPERAND = false;          // the sums go where the operand was
    static constexpr Send SEND = Send::kAtOnce;
    static constexpr int WEIGHTS_AFTER = 0;                   // cycles a block leaves the memory to the launch in front
    static constexpr bool IN_TURNS = false;                   // a block begins with another piece of K than its neighbours do
    static constexpr int SUMS_GAP = 0;                        // bytes between rows of the sums: a store's rows in different banks
    static constexpr int NORMS_WARP = 0;                      // the first warp whose threads take a row's norm each (run_layer);
                                                              // the first of all sends the copies, and its loads queue behind them
    static constexpr bool HOLDS = false;                      // the norms' parameters go into registers in front of the wait
};
// All rows of the operand's TILE_M x K in a block (ROWS of them exist), TILE_N columns; PARTS groups of warps divide K and
// put their sums side by side in shared memory, where sums() adds them.
enum class Operand { kRows, kUnits };

template <class Shape>
struct Nvfp4Layout {
    using S = Shape;
    static constexpr int THREADS = S::WARPS * 32, GROUPS = S::WARPS / S::PARTS;       // GROUPS: of columns
    static constexpr int TILES_M = S::TILE_M / 16, TILES_N = S::TILE_N / 8 / GROUPS;  // of a warp, 16 rows and 8 columns each
    static constexpr int CHUNKS = S::K / 128, MINE = CHUNKS / S::PARTS;               // of 128 of K: in all, of a warp
    static constexpr int CODES_SPACING = S::K / 2 + 16, SCALES_SPACING = S::K / 16 + 16;
    static constexpr bool UNITS = S::OPERAND == Operand::kUnits;
    // A run: what one bulk copy brings, a step's units or an even share of them
    using U = Unit<S::UNIT_ROWS>;
    static constexpr int RUNS = S::RUNS, RUN_BYTES = CHUNKS / 2 / (RUNS > 0 ? RUNS : 1) * TILES_M * U::BYTES;
    static constexpr int STEPS = MINE / 2, RUNS_A_STEP = RUNS / STEPS;
    // A run is a sheet if the block has 48 rows. In shared memory, too: where a unit's codes and scales begin, and how far
    // apart those of the next 16 rows are
    static constexpr bool SHEETS = UNITS && S::TILE_M == 48;
    static constexpr int COPIED_BYTES = SHEETS ? kSheetCodes + S::ROWS * 128 : RUN_BYTES;
    static constexpr int UNIT_CODES_AT = SHEETS ? kSheetCodes : U::CODES, UNIT_SCALES_AT = SHEETS ? 0 : U::SCALES;
    static constexpr int UNIT_CODES_SPACING = SHEETS ? 2048 : U::BYTES, UNIT_SCALES_SPACING = SHEETS ? 256 : U::BYTES;
    static constexpr int SCALES_AT = S::TILE_M * CODES_SPACING;                      // (rows)
    static constexpr int OPERAND_BYTES = UNITS ? RUNS * RUN_BYTES : SCALES_AT + S::TILE_M * SCALES_SPACING;
    static constexpr int SUMS_PITCH = S::TILE_N * 4 + S::SUMS_GAP, SUMS_BYTES = S::PARTS * S::TILE_M * SUMS_PITCH;
    static constexpr int SUMS_AT = S::SUMS_OVER_OPERAND ? 0 : OPERAND_BYTES;
    static constexpr int LANDED_AT = SUMS_AT + SUMS_BYTES > OPERAND_BYTES ? SUMS_AT + SUMS_BYTES : OPERAND_BYTES;
    static constexpr int NORMS_AT = LANDED_AT + (UNITS ? 8 * RUNS : 0), SHARED_BYTES = NORMS_AT + S::TILE_M * 8;
    // The operand comes in pieces, a step's one behind the other: runs, or of rows what a part has in a step. All blocks send for
    // all of them at the same time, and the L2 cache serves the readers of a line one by one. IN_TURNS: a block's piece i is the
    // (first + i)-th, with `first` going round from block to block, and its part's weights are those of that place in K. The order
    // of the sums changes with it, and their last bit wherever FP32 does not hold them exactly, which is rare.
    static constexpr int A_STEP = UNITS ? RUNS_A_STEP : S::PARTS, PIECES = STEPS * A_STEP;
    static constexpr int PARTS_A_PIECE = S::PARTS / (A_STEP > 0 ? A_STEP : 1);
    FUSED_FN static uint32_t first_piece() { return S::IN_TURNS ? (blockIdx.x / S::COPIES + blockIdx.z) % PIECES : 0; }
    FUSED_FN static uint32_t piece_of(uint32_t i, uint32_t first) {
        return !S::IN_TURNS ? i : first + i < uint32_t(PIECES) ? first + i : first + i - PIECES;
    }
    // Where a part's step begins, in chunks
    FUSED_FN static uint32_t chunk_of(uint32_t part, uint32_t step, uint32_t first) {
        const uint32_t piece = piece_of(step * A_STEP + part / PARTS_A_PIECE, first);
        return (piece % A_STEP * PARTS_A_PIECE + part % PARTS_A_PIECE) * MINE + piece / A_STEP * 2;
    }
    static_assert(S::TILE_N % (8 * GROUPS) == 0 && MINE % 2 == 0, "the warps must divide the tile evenly");
    static_assert(RUNS % STEPS == 0, "whole runs in a step");
    static_assert(!SHEETS || (RUN_BYTES == kSheetBytes && S::ROWS <= S::TILE_M), "a run brings one sheet, of all rows");
    static_assert(S::UNIT_ROWS == 16 || (UNITS && S::TILE_M == 16 && S::ROWS <= S::UNIT_ROWS), "short units hold all rows");
    static_assert(S::COPIES == 1 || S::SPACING > 0, "copies one over the other");
};

// The operand on its way to shared memory
template <class Shape, Operand = Shape::OPERAND>
struct Sender;

template <class Shape>
struct Sender<Shape, Operand::kUnits> : Nvfp4Layout<Shape> {
    using L = Nvfp4Layout<Shape>;
    static constexpr int STEPS = L::STEPS, A_STEP = L::RUNS_A_STEP;
    uint32_t to, landed, run, first; const char* from;        // run: which this thread sends for, of a step or of all

    FUSED_FN void prepare(uint32_t shared, const char* units, const char*, uint32_t row0, uint32_t) {
        to = shared; landed = shared + L::LANDED_AT;
        if (threadIdx.x == 0) {
#pragma unroll
            for (int i = 0; i < L::RUNS; ++i) barrier_init(landed + 8 * i, 1);
            barrier_init_fence();
        }
        block_barrier();
        run = threadIdx.x; first = L::first_piece();
        from = units + static_cast<uint64_t>(row0 >> 4) * (L::CHUNKS / 2 * L::U::BYTES);
    }
    FUSED_FN uint64_t seen() const { return as_word(from) ^ run ^ first; }
    FUSED_FN void send(uint32_t i) const {
        barrier_expect(landed + 8 * i, L::COPIED_BYTES);
        copy_in(to + i * L::RUN_BYTES, from + static_cast<uint64_t>(L::piece_of(i, first)) * L::RUN_BYTES, L::COPIED_BYTES,
                landed + 8 * i);
    }
    FUSED_FN void start() const {
        if constexpr (Shape::SEND == Send::kAtOnce) {
            // By one thread, straight on: with a thread for each the assembler makes a loop over the threads, thirty cycles a turn
            if (threadIdx.x == 0)
#pragma unroll
                for (int i = 0; i < L::RUNS; ++i) send(i);
        } else if constexpr (Shape::SEND == Send::kFirstStepFirst) {
            if (run < uint32_t(A_STEP)) send(run);
        } else if (run < 32) {
            const uint32_t begin = clock_now();
#pragma unroll
            for (int s = 0; s < STEPS; ++s) {
                if (s > 0) while (clock_now() - begin < uint32_t(s * kApart)) {}
                if (run < uint32_t(A_STEP)) send(s * A_STEP + run);
            }
        }
    }
    // Before chunk c of a part's: until it is there
    FUSED_FN void wait_for(uint32_t part, int c) const {
        if (c % 2 == 0) barrier_wait(landed + 8 * (part * A_STEP / Shape::PARTS) + 8 * (c / 2 * A_STEP), 0);
        if (Shape::SEND == Send::kFirstStepFirst && c == 0 && run < uint32_t(A_STEP * (STEPS - 1))) send(A_STEP + run);
    }
};

// The next 256 of K of every part make a group of copies, a thread bringing 16 bytes of one row of each tile; the scales come
// with the first.
template <class Shape>
struct Sender<Shape, Operand::kRows> : Nvfp4Layout<Shape> {
    using L = Nvfp4Layout<Shape>;
    static constexpr int SHARING = L::THREADS / 128;          // with more than 128 threads they divide the parts among them
    RowsIn<L::THREADS, Shape::TILE_M, Shape::K / 256> scales;
    Copy16 codes[L::TILES_M];
    int turned[L::PIECES];                                    // IN_TURNS: which bytes of a row a piece is

    FUSED_FN void prepare(uint32_t shared, const char* input, const char* input_scales, uint32_t row0, uint32_t rows) {
        const uint32_t t = threadIdx.x & 127, along = ((t >> 6) << 6) + ((t & 3) << 4);
#pragma unroll
        for (int m = 0; m < L::TILES_M; ++m) {
            const uint32_t row = ((t >> 5 & 1) << 3) + ((t & 31) >> 2) + 16 * m;
            const bool inside = row0 + row < rows;
            codes[m].prepare(shared + row * L::CODES_SPACING + along,
                             input + static_cast<uint64_t>(inside ? row0 + row : 0) * (Shape::K / 2) + along, inside, true);
        }
        scales.prepare(shared + L::SCALES_AT, L::SCALES_SPACING, input_scales, Shape::K / 16, row0, rows);
#pragma unroll
        for (int i = 0; i < L::PIECES; ++i)
            turned[i] = Shape::IN_TURNS ? L::chunk_of(i % Shape::PARTS, i / Shape::PARTS, L::first_piece()) * 64 : 0;
    }
    FUSED_FN uint64_t seen() const {
        uint64_t x = scales.seen();
#pragma unroll
        for (int m = 0; m < L::TILES_M; ++m) x ^= codes[m].seen();
#pragma unroll
        for (int i = 0; i < L::PIECES; ++i) x ^= turned[i];
        return x;
    }
    FUSED_FN void start() const {
        scales.start();
#pragma unroll
        for (int g = 0; g < L::MINE / 2; ++g) {
#pragma unroll
            for (int p = 0; p < Shape::PARTS; ++p) {
                const int at = p * (Shape::K / 2 / Shape::PARTS) + g * 128;
#pragma unroll
                for (int m = 0; m < L::TILES_M; ++m)
                    codes[m].start(at, Shape::IN_TURNS ? turned[g * Shape::PARTS + p] : at,
                                   SHARING == 1 || (threadIdx.x >> 7) == uint32_t(p % SHARING));
            }
            copies16_in_end();
        }
    }
    FUSED_FN void wait_for(uint32_t, int c) const {
        if (c % 2 == 0) { copies16_in_wait(L::MINE / 2 - 1 - c / 2); block_barrier(); }
    }
};

template <class Shape>
struct Nvfp4Product : Nvfp4Layout<Shape> {
    using S = Shape; using L = Nvfp4Layout<Shape>;
    using L::THREADS; using L::GROUPS; using L::TILES_M; using L::TILES_N; using L::CHUNKS; using L::MINE; using L::UNITS;
    using L::CODES_SPACING; using L::SCALES_SPACING; using L::SCALES_AT; using L::SUMS_AT; using L::SUMS_PITCH;
    uint32_t tid, warp, lane, j, q, part, group, shared, row0, col0;
    uint32_t codes[TILES_N][MINE][4], scales[TILES_N][MINE][2];                      // the weights
    const char *weight, *weight_scales;
    float sum[TILES_M][TILES_N][4];
    Sender<Shape> sender;                                     // of the operand
    // The lane's places in shared memory. Rows IN_TURNS have their scales where they belong in K: a place for each step
    static constexpr int SCALE_PLACES = S::IN_TURNS && !UNITS ? L::STEPS : 1;
    uint32_t codes_at[8], scales_at[SCALE_PLACES], sums_to;
    uint32_t started;                                         // when the block came in

    // In front of the wait: prepares what follows it. The operand: units, or rows and their scales, of which there are `rows`.
    FUSED_FN Nvfp4Product(char* memory, const char* weight_, const char* weight_scales_, const char* input,
                          const char* input_scales, uint32_t rows = S::ROWS) {
        if constexpr (S::WEIGHTS_AFTER > 0) started = clock_now();
        weight = weight_; weight_scales = weight_scales_;
        tid = threadIdx.x; warp = tid >> 5; lane = tid & 31; j = lane & 3; q = lane >> 2;
        part = warp / GROUPS; group = warp % GROUPS; shared = shared_address(memory);
        row0 = S::TILE_M >= S::ROWS ? 0 : blockIdx.z * S::TILE_M; col0 = blockIdx.x * S::TILE_N;
        const uint64_t turn = S::COPIES > 1 ? static_cast<uint64_t>(blockIdx.x % S::COPIES) * S::SPACING : 0;
        sender.prepare(shared, input + turn, input_scales + turn, row0, rows);
        find_operand();
        sums_to = shared + SUMS_AT + (part * S::TILE_M + q) * SUMS_PITCH + (group * TILES_N * 8 + (j << 1)) * 4;
    }
    // Also in front of it
    FUSED_FN void load_weights() {
        // A step's codes and scales begin at w[step], s[step], with its chunk of_step(c)
        const uint64_t first = static_cast<uint64_t>(blockIdx.x * (S::TILE_N / 8) + group * TILES_N) * CHUNKS
                               + (S::IN_TURNS ? 0 : part * MINE);
        const auto of_step = [](int c) { return S::IN_TURNS ? c % 2 : c; };
        const char *w[L::STEPS], *s[L::STEPS];
#pragma unroll
        for (int i = 0; i < L::STEPS; ++i) {
            const uint64_t turned = S::IN_TURNS ? L::chunk_of(part, i, L::first_piece()) : 0;
            w[i] = weight + (first << 9) + (lane << 4) + turned * 512;
            s[i] = weight_scales + (first << 6) + (q << 3) + (S::SCALES_SHARED_OUT ? ((j & 1) << 2) + ((j >> 1) << 6) : 0)
                   + turned * 64;
        }
        const CacheHint<S::WEIGHTS> hint;
        if constexpr (S::WEIGHTS_AFTER > 0) while (clock_now() - started < uint32_t(S::WEIGHTS_AFTER)) {}
        // A region of its own: the assembler puts nothing else between these loads.
        if (computed_here(warp) < uint32_t(S::WARPS)) {
#pragma unroll
            for (int t = 0; t < TILES_N; ++t)
#pragma unroll
                for (int c = 0; c < MINE; ++c) hint.load(codes[t][c], w[c / 2], (t * CHUNKS + of_step(c)) * 512);
#pragma unroll
            for (int t = 0; t < TILES_N; ++t)
#pragma unroll
                for (int c = 0; c < MINE; ++c) {
                    const int at = (t * CHUNKS + of_step(c)) * 64;
                    if (!S::SCALES_SHARED_OUT) hint.load(scales[t][c], s[c / 2], at);
                    else if (c % 2 == 0) scales[t][c][0] = load_uncached(s[c / 2], at);
                }
        }
    }
    // A word made of all this, for FUSED_KEEP_ABOVE
    FUSED_FN uint64_t seen() const {
        uint64_t x = sender.seen() ^ sums_to ^ scales_at[0];              // (the later steps' places have time)
#pragma unroll
        for (int i = 0; i < (UNITS ? 8 : 1); ++i) x ^= codes_at[i];
#pragma unroll
        for (int t = 0; t < TILES_N; ++t)
#pragma unroll
            for (int c = 0; c < MINE; ++c) {
                x ^= codes[t][c][0] ^ codes[t][c][1] ^ codes[t][c][2] ^ codes[t][c][3];
                if (!S::SCALES_SHARED_OUT) x ^= scales[t][c][0] ^ scales[t][c][1];
                else if (c % 2 == 0) x ^= scales[t][c][0];
            }
        return x;
    }

    // Behind the wait
    FUSED_FN void send() const { sender.start(); }
    // between(): something short, behind the first step's products
    template <class Between = Nothing> FUSED_FN void multiply(const Between& between = Between()) {
#pragma unroll
        for (int i = 0; i < TILES_M * TILES_N * 4; ++i) sum[i / 4 / TILES_N][i / 4 % TILES_N][i % 4] = 0.f;
#pragma unroll
        for (int c = 0; c < MINE; ++c) {
            if (c == 2) between();
            sender.wait_for(part, c);
#pragma unroll
            for (int half = 0; half < 2; ++half)
#pragma unroll
                for (int m = 0; m < TILES_M; ++m) {
                    uint32_t a[4], a_scale;
                    if constexpr (UNITS) {
                        const int step = c / 2 * S::PARTS * TILES_M * L::U::BYTES;
#pragma unroll
                        for (int i = 0; i < 4; ++i)
                            a[i] = load_shared_word(codes_at[c % 2 * 4 + half * 2 + i / 2] + step + m * L::UNIT_CODES_SPACING
                                                    + i % 2 * 1024);
                        a_scale = load_shared_word(scales_at[0] + step + m * L::UNIT_SCALES_SPACING + c % 2 * 128 + half * 4);
                    } else {
#pragma unroll
                        for (int i = 0; i < 4; ++i)
                            a[i] = load_shared_word(codes_at[0] + c * 64 + half * 32 + i / 2 * 16
                                                    + (i % 2 * 8 + m * 16) * CODES_SPACING);
                        a_scale = load_shared_word((SCALE_PLACES > 1 ? scales_at[c / 2 % SCALE_PLACES] + c % 2 * 8 : scales_at[0] + c * 8)
                                                   + half * 4 + m * 16 * SCALES_SPACING);
                    }
#pragma unroll
                    for (int t = 0; t < TILES_N; ++t)
                        mma_nvfp4(sum[m][t], a, &codes[t][c][2 * half], a_scale,
                                  S::SCALES_SHARED_OUT ? scales[t][c & ~1][0] : scales[t][c][half],
                                  S::SCALES_SHARED_OUT ? uint16_t(2 * (c & 1) + half) : uint16_t(0));
                }
        }
        if (S::SUMS_OVER_OPERAND) block_barrier();
#pragma unroll
        for (int m = 0; m < TILES_M; ++m)
#pragma unroll
            for (int t = 0; t < TILES_N; ++t)
                FUSED_FOR_HALVES(h)
                    store_shared2(sums_to + (m * 16 + h * 8) * SUMS_PITCH + t * 32,
                                  {sum[m][t][2 * h], sum[m][t][2 * h + 1]});
        block_barrier();
    }
    // The sums of a part at a place of the block's tile
    FUSED_FN uint32_t sums_at(int of_part, uint32_t row, uint32_t col) const {
        return shared + SUMS_AT + (of_part * S::TILE_M + row) * SUMS_PITCH + col * 4;
    }
    // The tile's pieces, dealt over the threads: a thread's i-th, and its sums.
    static constexpr int TILE_ROWS = S::TILE_M < S::ROWS ? S::TILE_M : S::ROWS, ACROSS = S::TILE_N / 4;
    static constexpr int QUADS = (TILE_ROWS * ACROSS + THREADS - 1) / THREADS;          // of a thread
    static constexpr int BUSY = QUADS > 1 ? THREADS : (TILE_ROWS * ACROSS + 31) / 32 * 32;       // threads of warps that have any
    FUSED_FN Quad piece(int i) const {
        constexpr bool kEveryRow = S::TILE_M >= S::ROWS;
        const uint32_t n = tid + i * THREADS, row = n / ACROSS;
        const bool ok = (kEveryRow && (i + 1) * THREADS <= TILE_ROWS * ACROSS)            // one for each thread
                        || (n < uint32_t(TILE_ROWS * ACROSS) && (kEveryRow || row0 + row < uint32_t(S::ROWS)));
        return {row0 + (ok ? row : 0), col0 + n % ACROSS * 4, ok};
    }
    FUSED_FN uint32_t sums_of(const Quad& at) const { return sums_at(0, at.row - row0, at.col - col0); }
    FUSED_FN void sums(float (&v)[4], uint32_t from) const {   // from: sums_of()
#pragma unroll
        for (int p = 0; p < S::PARTS; ++p) {
            const float4 x = load_shared4(from + p * (S::TILE_M * SUMS_PITCH));
            v[0] = p ? v[0] + x.x : x.x; v[1] = p ? v[1] + x.y : x.y; v[2] = p ? v[2] + x.z : x.z; v[3] = p ? v[3] + x.w : x.w;
        }
    }

private:
    FUSED_FN void find_operand() {
        if constexpr (UNITS) {
            const uint32_t mine = shared + part * TILES_M * L::U::BYTES;
#pragma unroll
            for (uint32_t i = 0; i < 8; ++i)
                codes_at[i] = computed_here(mine + L::UNIT_CODES_AT + (q << 7) + ((i ^ q) << 4) + (j << 2));
            scales_at[0] = computed_here(mine + ((((lane & 1) << 3) + q) << 3) + L::UNIT_SCALES_AT);
        } else {
            codes_at[0] = computed_here(shared + q * CODES_SPACING + (j << 2) + part * (S::K / 2 / S::PARTS));
#pragma unroll
            for (int i = 0; i < SCALE_PLACES; ++i)
                scales_at[i] = computed_here(shared + SCALES_AT + (((lane & 1) << 3) + q) * SCALES_SPACING
                                             + (S::IN_TURNS ? L::chunk_of(part, i, L::first_piece()) : part * MINE) * 8);
        }
    }
};

}  // namespace fused
}  // namespace flash_rt
