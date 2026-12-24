// The parts of pi0.5's action expert (1024 wide, 8 heads of 256 that share keys and values, FFN 4096 gated) on its ten rows.
//
// Ten rows are little to compute; the device memory sets the pace, so weights are INT4: codes -7 .. 7, a whole number 1 .. 17 for every
// 32 of K, a scale for a column. All of it runs in one launch that stays (pi05_sm89_action.cu): what blocks give each other carries a bit
// that changes every time its place is written, as in groot_n17_sm89_w4_product.cuh, and who reads looks until the bit is there.
//
// Eight warps of a block compute. Four more bring what lies in memory from the start, weights and the prefix's keys and values, in slabs, in
// the order of their use, through a ring of SLOTS in shared memory: a slab is brought as soon as the one SLOTS before it has been read.
//
// A block takes no more than an eighth of ten kilobytes a warp of any operand: all blocks read the same few lines, and that takes its time. So
// the products that go to the residual, attention output and FFN down, have 64 columns and a quarter of K to a block. The four blocks of
// the same columns give each other their sums, and each keeps the residual of all 64: then each knows the largest number, for the scale
// of the next operand, and writes 16 columns of it.
//
//   operand     INT8 [64 of K][row][4 pieces][16]   piece j: columns 4 j .. + 3, 16 + 4 j .., 32 + 4 j .., 48 + 4 j ..; bits in bytes 0, 8
//   its scales  FP32 [row][64 of K]
//   weights     [slab][block][warp]: 4 columns' eights x 128 of K [lane][16], then their whole numbers [8 columns][eight][4]
#pragma once
#include "pi05_sm89_attention.cuh"

namespace flash_rt {
namespace pi05_fused {
namespace sm89 {
namespace action {

constexpr int ROWS = 10, WIDTH = 1024, HEADS = 8, HEAD = 256, FFN = 4096, LAYERS = 18, VALUES = 32, WARPS = 8, COMPUTE = WARPS * 32, BRINGERS = 128,
              THREADS = COMPUTE + BRINGERS;
constexpr int OWNERS = 64, HEAD_BLOCKS = 80;
constexpr int KEYS = 64, PREFIX_PARTS = 9, PARTS = PREFIX_PARTS + 1,
              ATTENDING = HEADS * PREFIX_PARTS;      // a block attends to KEYS keys of the prefix with a head, or to the rows' own (the last part)
constexpr float kLift = 9437184.f, kCodes = 254.9f;  // 2^23 + 2^20: 64 products of at most 127 * 119 are below 2^20
constexpr uint32_t kLiftBits = 0x4B100000u;

// A warp's part of a slab: the weights of 32 columns x 128 of K. A layer's slabs: queries, keys and values (HEAD_BLOCKS blocks); the prefix's
// keys; its values; attention output; the gate's 64 columns and up's (4); down (2)
constexpr uint32_t WARP_BYTES = 4 * 512 + 128, SLAB = WARPS * WARP_BYTES, SLABS = 10, SLOTS = 4;
constexpr uint32_t OUT_AT = HEAD_BLOCKS * SLAB, UP_AT = OUT_AT + OWNERS * SLAB, DOWN_AT = UP_AT + 4 * OWNERS * SLAB,
                   LAYER_BYTES = DOWN_AT + 2 * OWNERS * SLAB, LAYER_LINES = LAYER_BYTES / 128;
// Numbers of a layer and denoising step: for each product two arrays as long as it has columns
constexpr uint32_t C_HEADS = 0, C_OUT = 2 * HEAD_BLOCKS * 32, C_UP = C_OUT + 2 * WIDTH, C_DOWN = C_UP + 4 * FFN, LAYER_CONSTANTS = C_DOWN + 2 * WIDTH;

constexpr uint64_t in_lines(uint64_t bytes) { return (bytes + 127) / 128 * 128; }
struct Operand4 {
    char *codes, *scales;
};
struct Memory {  // of the launch. All zeros in front of the first one
    static constexpr uint64_t OPERAND = ROWS * WIDTH, X1 = OPERAND, XO = 2 * OPERAND, XM = XO + 2 * OPERAND, X0_SCALES = XM + 4 * OPERAND,
                              X1_SCALES = X0_SCALES + 640, XO_SCALES = X1_SCALES + 640, XM_SCALES = XO_SCALES + 1280;
    static constexpr uint64_t OF_HEADS = XM_SCALES + 2560, OF_HEADS_SCALES = OF_HEADS + HEAD_BLOCKS * 512,
                              PARTIAL = OF_HEADS_SCALES + HEAD_BLOCKS * 64, SOFTMAX = PARTIAL + HEADS * PARTS * ROWS * 512;
    static constexpr uint64_t SUMS = SOFTMAX + HEADS * ROWS * 128, SQUARES = SUMS + 2 * OWNERS * ROWS * 256, VELOCITY = SQUARES + 3 * ROWS * 128,
                              COUNTS = VELOCITY + ROWS * VALUES * 8, USED = COUNTS + 10 * 128, BYTES = USED + 128;
    char* at;
    FUSED_FN Operand4 x0() const { return {at, at + X0_SCALES}; }
    FUSED_FN Operand4 x1() const { return {at + X1, at + X1_SCALES}; }
    FUSED_FN Operand4 xo() const { return {at + XO, at + XO_SCALES}; }
    FUSED_FN Operand4 xm() const { return {at + XM, at + XM_SCALES}; }
    FUSED_FN char* squares(uint32_t which) const { return at + SQUARES + which * (ROWS * 128); }
    FUSED_FN uint32_t* used() const { return reinterpret_cast<uint32_t*>(at + USED); }
};

FUSED_FN uint2 look_at_pair(const void* at) {
    unsigned long long x;
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(x) : "l"(at) : "memory");
    return {uint32_t(x), uint32_t(x >> 32)};
}
FUSED_FN unsigned long long look_at_counter(const void* at) {
    unsigned long long x;
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(x) : "l"(at) : "memory");
    return x;
}
FUSED_FN void store_shared2_if(bool ok, uint32_t at, float2 x) {
    asm volatile("{ .reg .pred p;\n setp.ne.u32 p, %3, 0;\n @p st.shared.v2.f32 [%0], {%1, %2}; }" ::"r"(at), "f"(x.x), "f"(x.y), "r"(uint32_t(ok))
                 : "memory");
}
FUSED_FN void store_shared4_if(bool ok, uint32_t at, float4 x) {
    asm volatile("{ .reg .pred p;\n setp.ne.u32 p, %5, 0;\n @p st.shared.v4.f32 [%0], {%1, %2, %3, %4}; }" ::"r"(at), "f"(x.x), "f"(x.y), "f"(x.z),
                 "f"(x.w), "r"(uint32_t(ok))
                 : "memory");
}
FUSED_FN uint32_t word_from_lane(uint32_t x, uint32_t lane) { return __shfl_sync(0xffffffffu, x, lane); }
FUSED_FN float largest_of(const float4& x) { return fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w))); }
FUSED_FN float4 times_plus(const float4& a, const float4& b, const float4& c) {
    return {fmaf(a.x, b.x, c.x), fmaf(a.y, b.y, c.y), fmaf(a.z, b.z, c.z), fmaf(a.w, b.w, c.w)};
}
FUSED_FN float4 times(const float4& a, const float4& b) { return {a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w}; }

// Codes up to 126; the first of a word may have to end in a given bit, and is rounded to the nearest that does.
struct Coder {
    float inverse, odd;
    uint32_t bit, scale;
    FUSED_FN Coder(float largest, uint32_t bit_) : odd(static_cast<float>(bit_)), bit(bit_) {
        largest = fmaxf(largest, 1e-30f);
        inverse = rcp_approx(largest) * 126.f;
        scale = bits(largest * (1.f / 126.f)) & ~1u | bit;
    }
    FUSED_FN uint32_t code(float x) const { return bits(fmaf(x, inverse, kRound)) & 255u; }
    FUSED_FN uint32_t marked(float x) const { return (2u * bits(fmaf(fmaf(x, inverse, -odd), 0.5f, kRound)) + bit) & 255u; }
    FUSED_FN uint32_t word(const float4& x, bool mark) const {
        return (mark ? marked(x.x) : code(x.x)) | code(x.y) << 8 | code(x.z) << 16 | code(x.w) << 24;
    }
};

struct Block {
    // Shared memory: the ring; sums [warp][row][column] or the attention's work; what a block keeps
    static constexpr int PITCH = 64 * 4 + 32, RING = 0, SUMS = RING + SLOTS * SLAB, NORMS_AT = SUMS + WARPS * ROWS * PITCH, TOTALS = NORMS_AT + 48,
                         SEEN_AT = TOTALS + 48;
    static constexpr int KEPT_AT = SEEN_AT + 3 * ROWS * 8, X_AT = KEPT_AT + ROWS * 256, SEEN_X_AT = X_AT + ROWS * VALUES * 4,
                         LANDED_AT = SEEN_X_AT + ROWS * VALUES * 8, READ_AT = LANDED_AT + SLOTS * 8, BYTES = READ_AT + SLOTS * 4;
    static_assert(KEPT_AT % 16 == 0 && BYTES <= 101376, "shared memory");
    uint32_t tid, warp, lane, shared;
    Memory m;
    FUSED_FN explicit Block(char* memory) : m{memory} {
        tid = computed_here(threadIdx.x);
        warp = tid >> 5;
        lane = tid & 31;
        shared = shared_address(block_memory);
    }
    FUSED_FN static void meet() { barrier_meet(1, COMPUTE); }  // the warps that compute

    // ── The ring ────────────────────────────────────────────────────────
    // Keys and values of the prefix: K INT8 [64 columns][row][64], V as SharedKeyAttention has them; scales [64 columns][16 rows]
    struct Prefix {
        const char *key, *value;
        const float *key_scale, *value_scale;
        uint32_t stride, rows;
    };                                       // stride: rows that K has room for; rows: that count
    static constexpr int SCALES_IN = 16384;  // of a slab of keys or values: where their scales are
    FUSED_FN void begin() const {
        if (tid < SLOTS) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(shared + LANDED_AT + tid * 8), "r"(BRINGERS) : "memory");
            store_shared(shared + READ_AT + tid * 4, 0u);
        }
    }
    FUSED_FN uint32_t slot_at(uint32_t slab) const { return shared + RING + slab % SLOTS * SLAB; }
    FUSED_FN uint32_t landed(uint32_t slab) const {  // waits; -> where it is
        uint32_t there;
        do
            asm volatile("{ .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p; }"
                         : "=r"(there)
                         : "r"(shared + LANDED_AT + slab % SLOTS * 8), "r"(slab / SLOTS & 1)
                         : "memory");
        while (!there);
        return slot_at(slab);
    }
    FUSED_FN void have_read(uint32_t slab) const {
        asm volatile(
            "{ .reg .pred p;\n setp.eq.u32 p, %1, 0;\n @p red.relaxed.cta.shared.add.u32 [%0], 1; }" ::"r"(shared + READ_AT + slab % SLOTS * 4),
            "r"(lane)
            : "memory");
    }
    FUSED_FN void room_for(uint32_t slab) const {
        while (look_at_count(shared + READ_AT + slab % SLOTS * 4) < slab / SLOTS * WARPS) {}
    }
    FUSED_FN void slab_landed(uint32_t slab) const {
        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(shared + LANDED_AT + slab % SLOTS * 8) : "memory");
    }
    FUSED_FN void bring(uint32_t slab, const char* weight) const {
        const uint32_t to = slot_at(slab);
        FUSED_ROLLED
        for (uint32_t n = tid - COMPUTE; n < SLAB / 16; n += BRINGERS) copy16_in(to + n * 16, weight + n * 16);
        slab_landed(slab);
    }
    // KEYS keys of this block, or their values
    FUSED_FN void bring_prefix(uint32_t slab, const Prefix& p, bool values) const {
        const uint32_t part = blockIdx.x % PREFIX_PARTS, to = slot_at(slab), me = tid - COMPUTE;
        FUSED_ROLLED
        for (uint32_t n = me; n < 1024; n += BRINGERS) {
            const uint32_t at = n >> 2 & 63, piece = n & 3, stage = n >> 9, line = n >> 2 & 127, row = part * KEYS + at;
            const bool ok = values ? (part * 2 + stage) * 32 < p.stride : row < p.stride;
            const char* from = values ? p.value + (static_cast<uint64_t>(part * 2 + stage) * 128 + line) * 64 + piece * 16
                                      : p.key + (static_cast<uint64_t>(n >> 8) * p.stride + (ok ? row : 0)) * 64 + piece * 16;
            copy16_in(to + (values ? stage * 8192 + in_rows<64>(line, piece) : (n >> 8) * 4096 + in_rows<64>(at, piece)), from, 16, ok);
        }
        copy16_in(to + SCALES_IN + (me & 3) * 16, (values ? p.value_scale : p.key_scale) + (me & 3) * kScaleCells + part * 4, 16, me < 4);
        slab_landed(slab);
    }

    // ── Waiting ─────────────────────────────────────────────────────────
    // Who has written its part of something adds one to a count; one thread of a block looks at the count, and only then do all read. It is
    // no more than a hint, there is no fence behind what is written: the bits decide. But blocks that ask for all they need until it is
    // there fill the queues of the L2 cache, and what they wait for stands behind their own requests.
    static constexpr uint32_t COMBINED = 0, HIDDEN = 1, ATTENDED = 2;
    FUSED_FN void add_to_count(uint32_t which) const {
        asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" ::"l"(m.at + Memory::COUNTS + which * 128) : "memory");
    }
    FUSED_FN void look_for(uint32_t which, uint32_t n) const {
        while (static_cast<int32_t>(look_at_word(reinterpret_cast<const uint32_t*>(m.at + Memory::COUNTS + which * 128)) - n) < 0) {}
    }
    FUSED_FN void block_waits_for(uint32_t which, uint32_t n) const {
        if (tid == 0) look_for(which, n);
        meet();
    }
    FUSED_FN void warp_waits_for(uint32_t which, uint32_t n) const {
        if (lane == 0) look_for(which, n);
        warp_barrier();
    }

    // ── Products ────────────────────────────────────────────────────────
    struct Taken {
        uint32_t a[2][2][4];
        float scale[2][2];
    };  // 128 of K: of rows q, q + 8
    FUSED_FN void take(Taken& t, const Operand4& from, uint32_t chunks, uint32_t first,
                       uint32_t bit) const {  // chunks: of 64 in K; first: of the warp's two
        const uint32_t q = lane >> 2, row[2] = {q, min(q + 8, uint32_t(ROWS - 1))};
        uint4 x[2][2];
        uint2 s[2];
        uint32_t off;
        const char* codes = from.codes + (first * ROWS * 64 + (lane & 3) * 16);
        const char* scales = from.scales + first * 4;
        do {
            off = 0;
            each<4>([&](auto i) { x[i / 2][i % 2] = look_at_pairs(codes + (i / 2 * ROWS + row[i % 2]) * 64); });
            each<2>([&](auto h) { s[h] = look_at_pair(scales + row[h] * (chunks * 4)); });
            each<4>([&](auto i) {
                const uint4& y = x[i / 2][i % 2];
                off |= (y.x ^ bit) | (y.z ^ bit);
            });
            each<2>([&](auto h) { off |= (s[h].x ^ bit) | (s[h].y ^ bit); });
        } while (off & 1u);
        each<2>([&](auto c) {
            const uint4 &u = x[c][0], &v = x[c][1];
            const uint32_t of[2][4] = {{u.x, v.x, u.y, v.y}, {u.z, v.z, u.w, v.w}};
            each<8>([&](auto i) { t.a[c][i / 4][i % 4] = of[i / 4][i % 4]; });
        });
        each<2>([&](auto h) {
            t.scale[0][h] = as_float(s[h].x);
            t.scale[1][h] = as_float(s[h].y);
        });
    }
    FUSED_FN static uint32_t spread(uint32_t half, uint32_t number) {
        return ((half & 0x0f0f0f0fu) * number + (0x80808080u - number * 0x08080808u)) ^ 0x80808080u;
    }
    // The product of a slab: the warp's sums to shared memory, columns `first` .. + 31, without the columns' scales
    FUSED_FN void multiply(uint32_t slab, const Taken& t, uint32_t first) const {
        uint32_t start[4], codes[4][4];
        each<4>([&](auto i) { start[i] = computed_here(kLiftBits); });
        float sum[4][4];
        each<16>([&](auto i) { sum[i / 4][i % 4] = 0.f; });
        const uint32_t from = landed(slab) + warp * WARP_BYTES;
        const uint4 w = load_shared_words4(from + 2048 + (lane >> 2) * 16);
        const uint32_t numbers[4] = {w.x, w.y, w.z, w.w};
        each<4>([&](auto n) {
            const uint4 x = load_shared_words4(from + n * 512 + lane * 16);
            codes[n][0] = x.x;
            codes[n][1] = x.y;
            codes[n][2] = x.z;
            codes[n][3] = x.w;
        });
        each<2>([&](auto c) {
            uint32_t y[4][4];
            each<2>([&](auto s) {
                each<4>([&](auto n) {
                    constexpr int word = c * 2 + s;
                    const uint32_t code = codes[n][word], number = numbers[n] >> (8 * word) & 255u,
                                   b[2] = {spread(code, number), spread(code >> 4, number)};
                    if constexpr (s == 0) mma_int8(y[n], t.a[c][s], b, start);
                    else mma_int8(y[n], t.a[c][s], b);
                });
            });
            each<16>([&](auto i) { sum[i / 4][i % 4] = fmaf(as_float(y[i / 4][i % 4]), t.scale[c][i % 4 / 2], sum[i / 4][i % 4]); });
        });
        have_read(slab);
        const float lifted[2] = {(t.scale[0][0] + t.scale[1][0]) * -kLift, (t.scale[0][1] + t.scale[1][1]) * -kLift};
        const uint32_t q = lane >> 2, to = shared + SUMS + (warp * ROWS + q) * PITCH + (lane & 3) * 8 + first * 4;
        each<8>([&](auto i) {
            constexpr int n = i / 2, h = i % 2;
            store_shared2_if(h == 0 || q < uint32_t(ROWS - 8), to + h * 8 * PITCH + n * 32,
                             {sum[n][2 * h] + lifted[h], sum[n][2 * h + 1] + lifted[h]});
        });
    }
    template <int PARTS_K = WARPS>
    FUSED_FN float4 total(uint32_t row, uint32_t four, uint32_t first = 0) const {  // columns 4 four .. + 3 over PARTS_K warps from the first on
        const uint32_t at = shared + SUMS + (first * ROWS + row) * PITCH + four * 16;
        float4 s = load_shared4(at);
        each<PARTS_K - 1>([&](auto w) {
            const float4 x = load_shared4(at + (w + 1) * (ROWS * PITCH));
            s.x = s.x + x.x;
            s.y = s.y + x.y;
            s.z = s.z + x.z;
            s.w = s.w + x.w;
        });
        return s;
    }

    // ── Norms ───────────────────────────────────────────────────────────
    static constexpr uint32_t ADDERS = OWNERS;
    // 1 / rms of every row, to shared memory, once all owners have added to its sum of squares. Counted: the low eight bits of a sum have the
    // number of blocks that added to it. Nobody clears it; a block keeps what it saw the time before and takes the difference.
    FUSED_FN void take_norms(uint32_t which) const {
        if (tid >= uint32_t(ROWS)) return;
        const uint32_t seen = shared + SEEN_AT + (which * ROWS + tid) * 8;
        const uint2 w = load_shared_words(seen);
        const unsigned long long was = w.x | static_cast<unsigned long long>(w.y) << 32;
        unsigned long long now;
        do now = look_at_counter(m.squares(which) + tid * 128);
        while ((static_cast<uint32_t>(now - was) ^ ADDERS) & 255u);
        store_shared2(seen, {as_float(uint32_t(now)), as_float(uint32_t(now >> 32))});
        store_shared(shared + NORMS_AT + tid * 4,
                     rsqrt_approx(fmaf(static_cast<float>(static_cast<long long>(now - was) >> 8), 1.f / (WIDTH * kFixed), 1e-6f)));
    }
    FUSED_FN float norm(uint32_t row) const { return load_shared(shared + NORMS_AT + row * 4); }

    // ── The residual ────────────────────────────────────────────────────
    static constexpr uint32_t KEEPERS = ROWS * 16;  // threads with four neighbouring ones of the block's 64 columns of a row
    FUSED_FN uint32_t kept_at() const { return shared + KEPT_AT + tid * 16; }
    // += the product: this block's sums and those of the three others with the same columns. which: of the two products of a layer
    FUSED_FN float4 add_to_residual(const float4& mine, const float4& scale, uint32_t which, uint32_t bit) const {
        const uint32_t row = tid >> 4, t = tid & 15, part = blockIdx.x % 4;
        char* at = m.at + Memory::SUMS + ((which * OWNERS + blockIdx.x - part) * ROWS + row) * 256 + t * 16;
        const uint4 own = {bits(mine.x) & ~1u | bit, bits(mine.y), bits(mine.z) & ~1u | bit, bits(mine.w)};
        store_pairs_if(true, at + part * (ROWS * 256), {as_float(own.x), as_float(own.y), as_float(own.z), as_float(own.w)});
        uint4 x[3];
        uint32_t off;
        do {
            off = 0;
            each<3>([&](auto i) {
                x[i] = look_at_pairs(at + ((part + 1 + i) & 3) * (ROWS * 256));
                off |= (x[i].x ^ bit) | (x[i].z ^ bit);
            });
        } while (off & 1u);
        // In the order of the parts, whoever adds: 0 + 1 + (2 + 3)
        const auto of = [&](uint32_t p) {
            const uint32_t i = (p - part) & 3;
            return i == 0 ? own : i == 1 ? x[0] : i == 2 ? x[1] : x[2];
        };
        const uint4 a = of(0), b = of(1), c = of(2), d = of(3);
        const auto sum = [](uint32_t a, uint32_t b, uint32_t c, uint32_t d) { return (as_float(a) + as_float(b)) + (as_float(c) + as_float(d)); };
        const float4 r = times_plus({sum(a.x, b.x, c.x, d.x), sum(a.y, b.y, c.y, d.y), sum(a.z, b.z, c.z, d.z), sum(a.w, b.w, c.w, d.w)}, scale,
                                    load_shared4(kept_at()));
        store_shared4(kept_at(), r);
        return r;
    }
    // The next product's operand: the residual r times its norm's weight w. which: of the norms, in front of attention, FFN and the end
    FUSED_FN void publish(const float4& r, const float4& w, uint32_t which, const Operand4& to, uint32_t bit) const {
        const uint32_t row = tid >> 4, t = tid & 15, chunk = blockIdx.x / 4, part = blockIdx.x % 4, first = lane & 16 | part;
        const float4 x = times(r, w);
        float most = largest_of(x);
        each<4>([&](auto i) { most = fmaxf(most, lane_xor(most, 1 << i)); });
        const Coder c(most, bit);
        const uint32_t mine = c.word(x, (t & 4) == 0);
        const uint4 all = {word_from_lane(mine, first), word_from_lane(mine, first + 4), word_from_lane(mine, first + 8),
                           word_from_lane(mine, first + 12)};
        store_pairs_if(t == 0, to.codes + (chunk * ROWS + row) * 64 + part * 16,
                       {as_float(all.x), as_float(all.y), as_float(all.z), as_float(all.w)});
        store_word_if(t == 0 && part == 0, to.scales + (row * (WIDTH / 64) + chunk) * 4, c.scale);
        add_squares(r, which);
    }
    FUSED_FN void add_squares(const float4& r, uint32_t which) const {  // of the 16 columns that this block writes
        float s = (tid & 3) == blockIdx.x % 4 ? fmaf(r.x, r.x, r.y * r.y) + fmaf(r.z, r.z, r.w * r.w) : 0.f;
        each<4>([&](auto i) { s = s + lane_xor(s, 1 << i); });
        add_to_counter_if((tid & 15) == 0, m.squares(which) + (tid >> 4) * 128, (round_to_int64(s * kFixed) << 8) + 1);
    }

    // ── Attention ───────────────────────────────────────────────────────
    // The queries of a head: rows q, q + 8, the warp's 32 columns of 256
    struct Queries {
        uint32_t a[4];
        float scale[2];
    };
    FUSED_FN Queries queries(uint32_t head, uint32_t bit) const {
        const uint32_t q = lane >> 2, row1 = min(q + 8, uint32_t(ROWS - 1)), block = head * 8 + warp;
        const char* from = m.at + Memory::OF_HEADS + block * 512 + (lane & 3) * 8;
        const char* scale = m.at + Memory::OF_HEADS_SCALES + block * 64;
        uint2 x[2];
        uint32_t s[2], off;
        do {
            x[0] = look_at_pair(from + q * 32);
            x[1] = look_at_pair(from + row1 * 32);
            s[0] = look_at_word(reinterpret_cast<const uint32_t*>(scale + q * 4));
            s[1] = look_at_word(reinterpret_cast<const uint32_t*>(scale + row1 * 4));
            off = (x[0].x ^ bit) | (x[1].x ^ bit) | (s[0] ^ bit) | (s[1] ^ bit);
        } while (off & 1u);
        return {{x[0].x, x[1].x, x[0].y, x[1].y}, {as_float(s[0]), as_float(s[1])}};
    }
    // What a part of the keys gives a row: the warp's 32 columns y of 256, INT32 from kRound on, times by / the row's total; and that it is there
    FUSED_FN void leave_part(const uint32_t (&y)[4][4], float by, uint32_t head, uint32_t part, uint32_t bit) const {
        const uint32_t q = lane >> 2, row1 = min(q + 8, uint32_t(ROWS - 1));
        each<2>([&](auto h) {
            const float f = by * rcp_approx(load_shared(shared + TOTALS + (h ? row1 : q) * 4));
            uint32_t w[4];
            each<4>([&](auto n) { w[n] = to_fp16((as_float(y[n][2 * h]) - kRound) * f, (as_float(y[n][2 * h + 1]) - kRound) * f); });
            store_pairs_if(h == 0 || q < uint32_t(ROWS - 8),
                           m.at + Memory::PARTIAL + ((head * PARTS + part) * ROWS + q + 8 * h) * 512 + warp * 64 + (lane & 3) * 16,
                           {as_float(w[0] & ~1u | bit), as_float(w[1]), as_float(w[2] & ~1u | bit), as_float(w[3])});
        });
        meet();
        if (tid == 0) add_to_count(ATTENDED + head);
    }
    // Scores, four a thread and FOURS threads a row, to probabilities relative to the row's largest, in their place; the total and the largest
    template <int LOG_FOURS> FUSED_FN void softmax(float4 t, uint32_t row, uint32_t at, uint32_t head, uint32_t part, uint32_t bit) const {
        float top = fmaxf(fmaxf(t.x, t.y), fmaxf(t.z, t.w));
        each<LOG_FOURS>([&](auto i) { top = fmaxf(top, lane_xor(top, 1 << i)); });
        const bool first = (lane & ((1 << LOG_FOURS) - 1)) == 0 && row < uint32_t(ROWS);
        t = {exp2_approx(t.x - top), exp2_approx(t.y - top), exp2_approx(t.z - top), exp2_approx(t.w - top)};
        float sum = (t.x + t.y) + (t.z + t.w);
        each<LOG_FOURS>([&](auto i) { sum = sum + lane_xor(sum, 1 << i); });
        store_shared4_if(row < uint32_t(ROWS), at, t);
        if (first) store_shared(shared + TOTALS + row * 4, sum);
        store_word_pair_if(first, m.at + Memory::SOFTMAX + (head * ROWS + row) * 128 + part * 8, bits(top) & ~1u | bit, bits(sum));
    }
    // Every row's queries of a head, and KEYS of the prefix's keys: the sums over the values, relative to the row's largest score here and
    // its total. slab: the keys', and the next one; rows: of the prefix
    FUSED_FN void attend(uint32_t slab, uint32_t rows, uint32_t bit) const {
        const uint32_t head = blockIdx.x / PREFIX_PARTS, part = blockIdx.x % PREFIX_PARTS, q = lane >> 2, j = lane & 3,
                       row1 = min(q + 8, uint32_t(ROWS - 1)), lanes8 = lane & 7, matrix = lane >> 3, keys_at = landed(slab),
                       values_at = landed(slab + 1);
        uint32_t start[4];
        each<4>([&](auto i) { start[i] = computed_here(kRoundBits); });
        {
            uint32_t b[4][4];
            each<4>([&](auto g) {
                load_matrices(b[g], keys_at + warp / 2 * 4096 + in_rows<64>(g * 16 + lanes8 + ((matrix >> 1) << 3), (warp & 1) * 2 + (matrix & 1)));
            });
            const float4 f4 = load_shared4(keys_at + SCALES_IN + warp / 2 * 16);
            const float by[4] = {f4.x, f4.y, f4.z, f4.w};
            const Queries x = queries(head, bit);
            uint32_t y[8][4];
            have_read(slab);
            each<4>([&](auto g) {
                const uint32_t b0[2] = {b[g][0], b[g][1]}, b1[2] = {b[g][2], b[g][3]};
                mma_int8(y[2 * g], x.a, b0, start);
                mma_int8(y[2 * g + 1], x.a, b1, start);
            });
            each<8>([&](auto i) {  // keys 2 j, 2 j + 8, 2 j + 1, 2 j + 9 of 16
                constexpr int g = i / 2, h = i % 2;
                const float f = by[g] * x.scale[h];
                const auto of = [&](uint32_t z) { return (as_float(z) - kRound) * f; };
                store_shared4_if(h == 0 || q < uint32_t(ROWS - 8), shared + SUMS + (warp * ROWS + q + 8 * h) * PITCH + (g * 4 + j) * 16,
                                 {of(y[2 * g][2 * h]), of(y[2 * g + 1][2 * h]), of(y[2 * g][2 * h + 1]), of(y[2 * g + 1][2 * h + 1])});
            });
        }
        meet();
        if (tid < ROWS * 16) {
            const uint32_t row = tid >> 4, first = part * KEYS + (tid >> 2 & 3) * 16 + 2 * j;
            const float4 t = total(row, tid & 15);
            const auto there = [&](float z, uint32_t key) { return first + key < rows ? z : kMinusInfinity; };
            softmax<4>({there(t.x, 0), there(t.y, 8), there(t.z, 1), there(t.w, 9)}, row, shared + SUMS + row * PITCH + (tid & 15) * 16, head, part,
                       bit);
        }
        meet();
        const float4 f4 = load_shared4(values_at + SCALES_IN + warp / 2 * 16);
        const float by[4] = {f4.x, f4.y, f4.z, f4.w};
        float widest = 0.f;
        const uint32_t cells = (rows + 15) / 16;
        each<4>([&](auto g) {
            if (part * 4 + g < cells) widest = fmaxf(widest, by[g]);
        });
        const float to_code = rcp_approx(widest) * kCodes;
        uint32_t y[4][4], a[2][4];
        each<8>([&](auto i) {
            constexpr int g = i / 2, h = i % 2;
            const float4 p = load_shared4(shared + SUMS + (h ? row1 : q) * PITCH + (g * 4 + j) * 16);
            const float f = by[g] * to_code;
            const uint32_t low = __byte_perm(bits(fmaf(p.x, f, code_rounding(0))), bits(fmaf(p.y, f, code_rounding(1))), 0x0051),
                           high = __byte_perm(bits(fmaf(p.z, f, code_rounding(2))), bits(fmaf(p.w, f, code_rounding(3))), 0x0051);
            a[g / 2][g % 2 * 2 + h] = __byte_perm(low, high, 0x5410);
        });
        each<2>([&](auto stage) {
            each<2>([&](auto c) {
                uint32_t b[4];
                load_matrices(b, values_at + stage * 8192 + (warp * 2 + c) * 512 + in_rows<64>(lanes8, 2 * (matrix >> 1) + (matrix & 1)));
                each<2>([&](auto n) {
                    uint32_t(&z)[4] = y[2 * c + n];
                    if constexpr (stage == 0) each<4>([&](auto i) { z[i] = start[i]; });
                    mma_uint8_int8(z, a[stage], b + 2 * n);
                });
            });
        });
        have_read(slab + 1);
        leave_part(y, widest * (1.f / kCodes), head, part, bit);
    }
    // .. and to the rows' own keys: straight to registers, as put_heads left them. Keys [32 columns][row][4][8], values [32 columns][column][4 rows][4]
    FUSED_FN void attend_own(uint32_t head, uint32_t bit) const {
        const uint32_t q = lane >> 2, j = lane & 3, row1 = min(q + 8, uint32_t(ROWS - 1));
        const bool second = q < uint32_t(ROWS - 8);
        const char* keys = m.at + Memory::OF_HEADS + (64 + warp) * 512 + j * 8;
        const char* scales = m.at + Memory::OF_HEADS_SCALES + (64 + warp) * 64;
        uint32_t start[4];
        each<4>([&](auto i) { start[i] = computed_here(kRoundBits); });
        {
            const Queries x = queries(head, bit);
            uint2 k[2];
            uint32_t s, off;
            do {
                k[0] = look_at_pair(keys + q * 32);
                k[1] = look_at_pair(keys + row1 * 32);
                s = look_at_word(reinterpret_cast<const uint32_t*>(scales));
                off = (k[0].x ^ bit) | (k[1].x ^ bit) | (s ^ bit);
            } while (off & 1u);
            uint32_t y[2][4];
            each<2>([&](auto n) {
                const uint32_t b[2] = {k[n].x, k[n].y};
                mma_int8(y[n], x.a, b, start);
            });
            each<4>([&](auto i) {
                constexpr int n = i / 2, h = i % 2;
                const float f = as_float(s) * x.scale[h];
                store_shared2_if(h == 0 || second, shared + SUMS + (warp * ROWS + q + 8 * h) * PITCH + n * 32 + j * 8,
                                 {(as_float(y[n][2 * h]) - kRound) * f, (as_float(y[n][2 * h + 1]) - kRound) * f});
            });
        }
        meet();
        if (tid < 64) {
            const uint32_t row = tid >> 2, key = j * 4;
            const bool ok = row < uint32_t(ROWS);
            const float4 t = total(ok ? row : 0, j);
            const auto there = [&](float z, uint32_t i) { return key + i < uint32_t(ROWS) ? z : kMinusInfinity; };
            softmax<2>({there(t.x, 0), there(t.y, 1), there(t.z, 2), there(t.w, 3)}, row, shared + SUMS + row * PITCH + j * 16, head, PARTS - 1, bit);
        }
        meet();
        const char* values = m.at + Memory::OF_HEADS + (72 + warp) * 512 + q * 16 + (j < 3 ? j : 0) * 4;
        const char* value_scale = m.at + Memory::OF_HEADS_SCALES + (72 + warp) * 64;
        uint32_t v[4], s, off, y[4][4], a[4];
        a[2] = a[3] = computed_here(0);
        do {
            s = look_at_word(reinterpret_cast<const uint32_t*>(value_scale));
            off = s ^ bit;
            each<4>([&](auto n) {
                v[n] = look_at_word(reinterpret_cast<const uint32_t*>(values + n * 128));
                off |= v[n] ^ bit;
            });
        } while (off & 1u);
        each<2>([&](auto h) {
            const float4 p = load_shared4(shared + SUMS + (h ? row1 : q) * PITCH + j * 16);
            const uint32_t low = __byte_perm(bits(fmaf(p.x, kCodes, code_rounding(0))), bits(fmaf(p.y, kCodes, code_rounding(1))), 0x0051),
                           high = __byte_perm(bits(fmaf(p.z, kCodes, code_rounding(2))), bits(fmaf(p.w, kCodes, code_rounding(3))), 0x0051);
            a[h] = __byte_perm(low, high, 0x5410);
        });
        each<4>([&](auto n) {
            const uint32_t b[2] = {j < 3 ? v[n] : 0u, 0u};
            each<4>([&](auto i) { y[n][i] = start[i]; });
            mma_uint8_int8(y[n], a, b);
        });
        leave_part(y, as_float(s) * (1.f / kCodes), head, PARTS - 1, bit);
    }
    // The parts' sums become the next product's operand: a block has 64 columns of four rows, one warp does it
    FUSED_FN void combine(uint32_t bit, uint32_t count) const {
        if (warp) return;
        const uint32_t unit = blockIdx.x * 4 + (lane >> 3), chunk = unit / ROWS, row = unit % ROWS, half = lane >> 2 & 1, j = lane & 3,
                       head = chunk / 4;
        const bool even = (j & 1) == 0;
        const char* from = m.at + Memory::PARTIAL + (head * PARTS * ROWS + row) * 512 + ((chunk % 4 * 2 + half) * 4 + j) * 16;
        const char* softmax = m.at + Memory::SOFTMAX + (head * ROWS + row) * 128;
        uint4 x[PARTS], y[(PARTS + 1) / 2];
        uint32_t off;
        warp_waits_for(ATTENDED + head, count * PARTS);
        do {
            off = 0;
            each<PARTS>([&](auto p) {
                x[p] = look_at_pairs(from + p * (ROWS * 512));
                off |= (x[p].x ^ bit) | (x[p].z ^ bit);
            });
            each<(PARTS + 1) / 2>([&](auto p) {
                y[p] = look_at_pairs(softmax + p * 16);
                off |= y[p].x ^ bit;
                off |= y[p].z ^ bit;
            });
        } while (off & 1u);
        float share[PARTS], top = kMinusInfinity, all = 0.f, v[8];
        const auto largest = [&](auto p) { return as_float(p % 2 ? y[p / 2].z : y[p / 2].x); };
        each<PARTS>([&](auto p) { top = fmaxf(top, largest(p)); });
        each<PARTS>([&](auto p) {
            share[p] = as_float(p % 2 ? y[p / 2].w : y[p / 2].y) * exp2_approx(largest(p) - top);
            all = all + share[p];
        });
        const float inverse = rcp_approx(all);
        each<8>([&](auto i) { v[i] = 0.f; });
        each<PARTS>([&](auto p) {
            const float f = share[p] * inverse;
            const uint32_t w[4] = {x[p].x, x[p].y, x[p].z, x[p].w};
            each<4>([&](auto n) {
                const float2 z = from_fp16(w[n]);
                v[2 * n] = fmaf(z.x, f, v[2 * n]);
                v[2 * n + 1] = fmaf(z.y, f, v[2 * n + 1]);
            });
        });
        float most = own_largest(v);
        each<3>([&](auto i) { most = fmaxf(most, lane_xor(most, 1 << i)); });
        const Coder c(most, bit);
        uint32_t two[4];
        each<4>([&](auto n) { two[n] = (n < 2 && even ? c.marked(v[2 * n]) : c.code(v[2 * n])) | c.code(v[2 * n + 1]) << 8; });
        const uint32_t mine = even ? two[0] | two[2] << 16 : two[1] | two[3] << 16,
                       other = __shfl_xor_sync(0xffffffffu, even ? two[1] | two[3] << 16 : two[0] | two[2] << 16, 1), lower = even ? mine : other,
                       upper = even ? other : mine;
        const Operand4 to = m.xo();
        store_word_pair_if(true, to.codes + (chunk * ROWS + row) * 64 + ((j >> 1) + (even ? 0 : 2)) * 16 + half * 8,
                           __byte_perm(lower, upper, 0x5410), __byte_perm(lower, upper, 0x7632));
        store_word_if((lane & 7) == 0, to.scales + (row * (HEADS * HEAD / 64) + chunk) * 4, c.scale);
        if (lane == 31) add_to_count(COMBINED);
    }
};

}  // namespace action
}  // namespace sm89
}  // namespace pi05_fused
}  // namespace flash_rt
