// NVFP4 products for operands of a few dozen rows, and what the fused kernels do with the sums.
//
// At these sizes the tensor cores need a fraction of the time the weights take to arrive. So a block requests its weights in
// front of the wait and keeps them in registers, and takes all of K, so that nobody has to write and add partial sums.
//
// Weights lie as the tensor cores read them: for every 8 columns and 128 of K 512 bytes of E2M1 codes (16 a lane) and 64 of
// UE4M3 scales (one for 16 of K). Operands lie in one of two ways:
//   rows    codes [row][K / 2] and scales [row][K / 16];
//   units   of 16 rows x 256 of K: 128 bytes of codes a row, its eight 16-byte pieces exchanged by the row's number (the rows a
//           tensor-core step reads then meet no bank of shared memory twice), then 2 x 16 rows of 8 bytes of scales. The units a
//           warp needs next lie one behind the other, so they come as one bulk copy.
// A hundred blocks want the same operand at the same time and the L2 cache serves a line to one after the other, so its
// writer leaves several copies and the readers share them out.
#pragma once
#include "groot_n17_fused_ops.cuh"

namespace flash_rt {
namespace groot_n17_fused {

// ── Formats ─────────────────────────────────────────────────────────────
FUSED_FN uint32_t e2m1_pair(float lo, float hi) {
    uint32_t y;
    asm("{ .reg .b8 t;\n cvt.rn.satfinite.e2m1x2.f32 t, %1, %2;\n cvt.u32.u8 %0, t; }" : "=r"(y) : "f"(hi), "f"(lo));
    return y;
}
// The scale of 16 values: a sixth of the largest magnitude, rounded to UE4M3; and what the values are multiplied with
struct BlockScale {
    uint32_t code; float inverse;
    FUSED_FN explicit BlockScale(float largest) {
        const float scale = largest * 0.16666667163372039795f;
        uint16_t c, v;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(c) : "f"(0.f), "f"(scale));
        code = scale > 0.f ? (scale >= 448.f ? 0x7eu : c & 255u) : 0u;
        uint32_t w;
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(w) : "h"(static_cast<uint16_t>(code)));
        v = static_cast<uint16_t>(w);
        const float value = from_fp16(v);
        inverse = value > 0.f ? rcp_approx(value) : 0.f;
    }
    FUSED_FN uint32_t codes(float a, float b, float c, float d) const {        // of four values, 16 bits
        return e2m1_pair(a * inverse, b * inverse) | e2m1_pair(c * inverse, d * inverse) << 8;
    }
};

constexpr int kUnitBytes = 2304, kUnitScales = 2048;
constexpr int kActionWidth = 1536;
constexpr int kOperandBytes = 48 * kActionWidth * 9 / 16;     // one copy of an operand 1536 wide: 48 rows of it either way

struct Place { char *codes, *scale; FUSED_FN uint64_t seen() const { return as_word(codes) ^ as_word(scale); } };
// Where 16 values of a row go: 8 bytes, and one
FUSED_FN Place in_unit(char* unit, uint32_t row, uint32_t block) {               // row of 16, block of 16
    return {unit + ((row << 7) + ((((block >> 1) & 7) ^ (row & 7)) << 4) + ((block & 1) << 3)),
            unit + ((((block >> 3) & 1) << 7) + (row << 3) + (block & 7) + kUnitScales)};
}
struct InRows {                                               // codes and scales apart
    char *codes, *scales; int width;
    FUSED_FN Place operator()(uint32_t row, uint32_t block) const {
        return {codes + static_cast<uint64_t>(row) * (width / 2) + (block << 3),
                scales + static_cast<uint64_t>(row) * (width / 16) + block};
    }
};
struct InUnits {                                              // a tile's units one behind the other along K
    char* units; int per_row_tile;
    FUSED_FN Place operator()(uint32_t row, uint32_t block) const {
        return in_unit(units + static_cast<uint64_t>((row >> 4) * per_row_tile + (block >> 4)) * kUnitBytes, row & 15, block & 15);
    }
};
// For a reader with 48 rows and K = 1536 in two halves: columns 0, 768, 256, 1024, 512, 1280, all rows of each together, so
// that a copy brings what both halves need next.
struct InHalves {
    char* units;
    FUSED_FN Place operator()(uint32_t row, uint32_t block) const {
        const uint32_t columns = block >> 4, run = columns < 3 ? columns * 2 : columns * 2 - 5;
        return in_unit(units + static_cast<uint64_t>(run * 3 + (row >> 4)) * kUnitBytes, row & 15, block & 15);
    }
};
// Four neighbouring lanes' values of a row, four each from the piece's column on -> NVFP4, in COPIES copies. to: the place of
// the 16 columns
template <int COPIES>
FUSED_FN void store_nvfp4(const float (&x)[4], const Quad& piece, const Place& to) {
    const BlockScale scale(largest_magnitude(x));
    const uint16_t codes = static_cast<uint16_t>(scale.codes(x[0], x[1], x[2], x[3]));
    char* at = to.codes + ((piece.col & 15) >> 1);
#pragma unroll
    for (int i = 0; i < COPIES; ++i) store_if(piece.ok, at + i * kOperandBytes, codes);
#pragma unroll
    for (int i = 0; i < COPIES; ++i) store_byte_if(piece.ok && (piece.col & 15) == 0, to.scale + i * kOperandBytes, scale.code);
}

// ── The tensor-core step ────────────────────────────────────────────────
// sum (16 rows x 8 columns) += a . b over 64 of K. b_scale_of: which of a quad's four lanes has the weight's scale
FUSED_FN void mma_nvfp4(float (&sum)[4], const uint32_t (&a)[4], const uint32_t* b, uint32_t a_scale, uint32_t b_scale,
                        uint16_t b_scale_of) {
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%12, %12}, {%11}, {%12, %13};"
                 : "+f"(sum[0]), "+f"(sum[1]), "+f"(sum[2]), "+f"(sum[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(a_scale), "r"(b_scale),
                   "h"(uint16_t(0)), "h"(b_scale_of));
}
// ── The product ─────────────────────────────────────────────────────────
struct Nvfp4Defaults {
    static constexpr int COPIES = 1;                          // of the operand: block x takes the (x % COPIES)-th
    static constexpr bool SCALES_SHARED_OUT = false;          // a quad's lanes hold scales of different steps: fewer registers
    static constexpr bool SUMS_OVER_OPERAND = false;          // the sums go where the operand was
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
    // A run: what one bulk copy brings. With all rows in a block the next 256 of K of every part, else some units of the tile
    static constexpr int RUNS = S::RUNS, RUN_BYTES = CHUNKS / 2 / (RUNS > 0 ? RUNS : 1) * TILES_M * kUnitBytes;
    static constexpr int SCALES_AT = S::TILE_M * CODES_SPACING;                      // (rows)
    static constexpr int OPERAND_BYTES = UNITS ? RUNS * RUN_BYTES : SCALES_AT + S::TILE_M * SCALES_SPACING;
    static constexpr int SUMS_BYTES = S::PARTS * S::TILE_M * S::TILE_N * 4;
    static constexpr int SUMS_AT = S::SUMS_OVER_OPERAND ? 0 : OPERAND_BYTES;
    static constexpr int LANDED_AT = SUMS_AT + SUMS_BYTES > OPERAND_BYTES ? SUMS_AT + SUMS_BYTES : OPERAND_BYTES;
    static constexpr int SHARED_BYTES = LANDED_AT + (UNITS ? 8 * RUNS : 0);
    static_assert(S::TILE_N % (8 * GROUPS) == 0 && MINE % 2 == 0, "the warps must divide the tile evenly");
};

// The operand on its way to shared memory
template <class Shape, Operand = Shape::OPERAND>
struct Sender;

template <class Shape>
struct Sender<Shape, Operand::kUnits> : Nvfp4Layout<Shape> {
    using L = Nvfp4Layout<Shape>;
    // The instruction holds its warp until the copy engine has taken the request. The few of a block with all rows: a thread
    // each, all at once; else one thread, one after the other in the order they are needed, of the warp that needs its own last.
    static constexpr bool AT_ONCE = Shape::TILE_M >= Shape::ROWS;
    static constexpr int WARP = AT_ONCE ? 0 : Shape::WARPS - 1;
    uint32_t to, landed, run; const char* from;               // run: which this thread sends for

    FUSED_FN void prepare(uint32_t shared, const char* units, const char*, uint32_t row0, uint32_t) {
        to = shared; landed = shared + L::LANDED_AT;
        if (threadIdx.x == 0) {
#pragma unroll
            for (int i = 0; i < L::RUNS; ++i) barrier_init(landed + 8 * i, 1);
            barrier_init_fence();
        }
        block_barrier();
        run = (threadIdx.x >> 5) == uint32_t(WARP) ? threadIdx.x & 31 : 1u << 20;
        from = units + static_cast<uint64_t>(row0 >> 4) * (L::CHUNKS / 2 * kUnitBytes);
    }
    FUSED_FN uint64_t seen() const { return as_word(from) ^ run; }
    FUSED_FN void send(uint32_t i) const {
        barrier_expect(landed + 8 * i, L::RUN_BYTES);
        copy_in(to + i * L::RUN_BYTES, from + static_cast<uint64_t>(i) * L::RUN_BYTES, L::RUN_BYTES, landed + 8 * i);
    }
    FUSED_FN void start() const {
        if constexpr (AT_ONCE) { if (run < uint32_t(L::RUNS)) send(run); }
        else if (run == 0)
#pragma unroll
            for (int i = 0; i < L::RUNS; ++i) send(i);
    }
    // Before chunk c of a part's: until it is there
    FUSED_FN void wait_for(uint32_t part, int c) const {
        constexpr int kChunks = AT_ONCE ? 2 : L::CHUNKS / L::RUNS;                   // of a part in a run
        if (c % kChunks == 0) barrier_wait(landed + 8 * (AT_ONCE ? 0 : part * L::MINE / kChunks) + 8 * (c / kChunks), 0);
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
    }
    FUSED_FN uint64_t seen() const {
        uint64_t x = scales.seen();
#pragma unroll
        for (int m = 0; m < L::TILES_M; ++m) x ^= codes[m].seen();
        return x;
    }
    FUSED_FN void start() const {
        scales.start();
#pragma unroll
        for (int g = 0; g < L::MINE / 2; ++g) {
#pragma unroll
            for (int p = 0; p < Shape::PARTS; ++p)
#pragma unroll
                for (int m = 0; m < L::TILES_M; ++m)
                    codes[m].start(p * (Shape::K / 2 / Shape::PARTS) + g * 128,
                                   SHARING == 1 || (threadIdx.x >> 7) == uint32_t(p % SHARING));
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
    using L::CODES_SPACING; using L::SCALES_SPACING; using L::SCALES_AT; using L::SUMS_AT;
    uint32_t tid, warp, lane, j, q, part, group, shared, row0, col0;
    uint32_t codes[TILES_N][MINE][4], scales[TILES_N][MINE][2];                      // the weights
    const char *weight, *weight_scales;
    float sum[TILES_M][TILES_N][4];
    Sender<Shape> sender;                                     // of the operand
    uint32_t codes_at[8], scales_at, sums_to;                 // the lane's places in shared memory

    // In front of the wait: prepares what follows it. The operand: units, or rows and their scales, of which there are `rows`.
    FUSED_FN Nvfp4Product(char* memory, const char* weight_, const char* weight_scales_, const char* input,
                          const char* input_scales, uint32_t rows = S::ROWS) {
        weight = weight_; weight_scales = weight_scales_;
        tid = threadIdx.x; warp = tid >> 5; lane = tid & 31; j = lane & 3; q = lane >> 2;
        part = warp / GROUPS; group = warp % GROUPS; shared = shared_address(memory);
        row0 = S::TILE_M >= S::ROWS ? 0 : blockIdx.z * S::TILE_M; col0 = blockIdx.x * S::TILE_N;
        const uint64_t turn = S::COPIES > 1 ? static_cast<uint64_t>(blockIdx.x % S::COPIES) * kOperandBytes : 0;
        sender.prepare(shared, input + turn, input_scales + turn, row0, rows);
        find_operand();
        sums_to = shared + SUMS_AT + ((part * S::TILE_M + q) * S::TILE_N + group * TILES_N * 8 + (j << 1)) * 4;
    }
    // Also in front of it
    FUSED_FN void load_weights() {
        const uint64_t first = static_cast<uint64_t>(blockIdx.x * (S::TILE_N / 8) + group * TILES_N) * CHUNKS + part * MINE;
        const char* w = weight + (first << 9) + (lane << 4);
        const char* s = weight_scales + (first << 6) + (q << 3)
                        + (S::SCALES_SHARED_OUT ? ((j & 1) << 2) + ((j >> 1) << 6) : 0);
        // A region of its own: the assembler puts nothing else between these loads.
        if (computed_here(warp) < uint32_t(S::WARPS)) {
#pragma unroll
            for (int t = 0; t < TILES_N; ++t)
#pragma unroll
                for (int c = 0; c < MINE; ++c) load_uncached(codes[t][c], w, (t * CHUNKS + c) * 512);
#pragma unroll
            for (int t = 0; t < TILES_N; ++t)
#pragma unroll
                for (int c = 0; c < MINE; ++c) {
                    if (!S::SCALES_SHARED_OUT) load_uncached(scales[t][c], s, (t * CHUNKS + c) * 64);
                    else if (c % 2 == 0) scales[t][c][0] = load_uncached(s, (t * CHUNKS + c) * 64);
                }
        }
    }
    // A word made of all this, for FUSED_KEEP_ABOVE
    FUSED_FN uint64_t seen() const {
        uint64_t x = sender.seen() ^ sums_to ^ scales_at;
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
    FUSED_FN void multiply() {
#pragma unroll
        for (int i = 0; i < TILES_M * TILES_N * 4; ++i) sum[i / 4 / TILES_N][i / 4 % TILES_N][i % 4] = 0.f;
#pragma unroll
        for (int c = 0; c < MINE; ++c) {
            sender.wait_for(part, c);
#pragma unroll
            for (int half = 0; half < 2; ++half)
#pragma unroll
                for (int m = 0; m < TILES_M; ++m) {
                    uint32_t a[4], a_scale;
                    if constexpr (UNITS) {
                        const int unit = (S::TILE_M >= S::ROWS ? c / 2 * S::PARTS * TILES_M + m : c / 2) * kUnitBytes;
#pragma unroll
                        for (int i = 0; i < 4; ++i)
                            a[i] = load_shared_word(codes_at[c % 2 * 4 + half * 2 + i / 2] + unit + i % 2 * 1024);
                        a_scale = load_shared_word(scales_at + unit + c % 2 * 128 + half * 4);
                    } else {
#pragma unroll
                        for (int i = 0; i < 4; ++i)
                            a[i] = load_shared_word(codes_at[0] + c * 64 + half * 32 + i / 2 * 16
                                                    + (i % 2 * 8 + m * 16) * CODES_SPACING);
                        a_scale = load_shared_word(scales_at + c * 8 + half * 4 + m * 16 * SCALES_SPACING);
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
                    store_shared2(sums_to + ((m * 16 + h * 8) * S::TILE_N + t * 8) * 4,
                                  {sum[m][t][2 * h], sum[m][t][2 * h + 1]});
        block_barrier();
    }
    // The sums of a part at a place of the block's tile
    FUSED_FN uint32_t sums_at(int of_part, uint32_t row, uint32_t col) const {
        return shared + SUMS_AT + ((of_part * S::TILE_M + row) * S::TILE_N + col) * 4;
    }
    // The tile's pieces, dealt over the threads: a thread's i-th, and its sums.
    static constexpr int TILE_ROWS = S::TILE_M < S::ROWS ? S::TILE_M : S::ROWS, ACROSS = S::TILE_N / 4;
    static constexpr int QUADS = (TILE_ROWS * ACROSS + THREADS - 1) / THREADS;          // of a thread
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
            const float4 x = load_shared4(from + p * (S::TILE_M * S::TILE_N * 4));
            v[0] = p ? v[0] + x.x : x.x; v[1] = p ? v[1] + x.y : x.y; v[2] = p ? v[2] + x.z : x.z; v[3] = p ? v[3] + x.w : x.w;
        }
    }

private:
    FUSED_FN void find_operand() {
        if constexpr (UNITS) {
            const uint32_t mine = shared + part * (S::TILE_M >= S::ROWS ? TILES_M : MINE / 2) * kUnitBytes;
#pragma unroll
            for (uint32_t i = 0; i < 8; ++i) codes_at[i] = computed_here(mine + (q << 7) + ((i ^ q) << 4) + (j << 2));
            scales_at = computed_here(mine + ((((lane & 1) << 3) + q) << 3) + kUnitScales);
        } else {
            codes_at[0] = computed_here(shared + q * CODES_SPACING + (j << 2) + part * (S::K / 2 / S::PARTS));
            scales_at = computed_here(shared + SCALES_AT + (((lane & 1) << 3) + q) * SCALES_SPACING
                                      + part * (S::K / 16 / S::PARTS));
        }
    }
};

}  // namespace groot_n17_fused
}  // namespace flash_rt
