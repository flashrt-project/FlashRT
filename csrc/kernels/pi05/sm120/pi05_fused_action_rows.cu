// The action expert of pi0.5 on up to 64 rows (pi05_fused_action.cu: the same layers on ten).
//
// The weights are most of what a step reads, so a block takes two or all four tiles of 16 rows, for which it reads them once. Rows
// behind the last action are computed like the others, from zeros; only as keys they have to weigh nothing, which is what `rows` is
// for. K is divided as for ten rows, so that ten rows have the same bits here and there.
#include "../../fused_sm120/fused_layers.cuh"
#include "../../fused_sm120/fused_transfers.cuh"

namespace flash_rt {
namespace fused {
namespace pi05 {
namespace action_rows {

constexpr int ROWS = 64, TILES = ROWS / 16, WIDTH = 1024, HEADS = 8, HEAD = 256, QUERIES = HEADS * HEAD, FFN = 4096, VALUES = 32;
constexpr float kOperandGain = 16.f;                       // of attention outputs and FFN activations: into the range of the scales

// ── Shapes ──────────────────────────────────────────────────────────────
struct AllRows : Nvfp4Defaults {                              // TILE_M: of a block
    static constexpr int ROWS = action_rows::ROWS, TILE_M = ROWS, RUNS = 4, SUMS_GAP = 32;
    static constexpr Operand OPERAND = Operand::kUnits;
    static constexpr Cached WEIGHTS = Cached::kFirstToGo;
};
// The attention reads the prefix's keys in front of its wait: the launch that wrote them, the one in front of this one, has to be
// through before this one lets the attention start.
struct Qkv : AllRows {
    static constexpr int N = (HEADS + 2) * HEAD, K = WIDTH, TILE_N = 32, WARPS = 4, PARTS = 1, COPIES = 2, SPACING = 40960;
    static constexpr Successor SUCCESSOR = Successor::kBehindTheWait;
};
struct AttentionOutput : AllRows {
    static constexpr int N = WIDTH, K = QUERIES, TILE_M = 32, TILE_N = 32, WARPS = 8, PARTS = 4;
    static constexpr Successor SUCCESSOR = Successor::kBehindTheWait;
};
struct GateUp : AllRows {
    static constexpr int N = 2 * FFN, K = WIDTH, TILE_M = 32, TILE_N = 128, WARPS = 8, PARTS = 1, COPIES = 2, SPACING = 40960;
    static constexpr Cached WEIGHTS = Cached::kStays;
    static constexpr Successor SUCCESSOR = Successor::kBehindTheLoads;
};
struct Down : AllRows {
    static constexpr int N = WIDTH, K = FFN, TILE_M = 32, TILE_N = 32, WARPS = 16, PARTS = 8;
    static constexpr bool SUMS_OVER_OPERAND = true;           // beside it there is no room
    static constexpr Successor SUCCESSOR = Successor::kBehindTheLoads;
};
struct Decode : Bf16Defaults {
    static constexpr int K = WIDTH, TILE_N = 8, WARPS = 8, PARTS = 8;
    static constexpr Successor SUCCESSOR = Successor::kBehindTheWait;
};
// An operand as its reader's blocks take it, several tiles of rows each: step by step, a step's parts of K, a part's tiles
template <class Reader>
struct InTiles {
    char* units;
    FUSED_FN Place operator()(uint32_t row, uint32_t block) const {
        constexpr int TOGETHER = Reader::TILE_M / 16, PER_ROW = Reader::K / 256, STEPS = PER_ROW / Reader::PARTS;
        const uint32_t unit = block >> 4, tile = row >> 4;
        const uint64_t at = (tile / TOGETHER * PER_ROW + unit % STEPS * Reader::PARTS + unit / STEPS) * TOGETHER + tile % TOGETHER;
        return Unit<16>::place(units + at * Unit<16>::BYTES, row & 15, block & 15);
    }
};

// ── Parts of layers ─────────────────────────────────────────────────────
// Behind a product whose operand was r (1 + scale): v / rms(r) alpha + W shift
struct DeferredRms {
    const char* stats; float eps; const float* shift;
    uint32_t at; float4 b;                                    // at: the row's norm in shared memory (run_layer)
    FUSED_FN void before(const Quad& q) { b = load<float4>(shift + q.col); }
    FUSED_FN uint64_t seen() const { return word(b) ^ at; }
    FUSED_FN void apply(float (&v)[4], float alpha) const {
        const float s = load_shared2(at).y * alpha;
        v[0] = fmaf(v[0], s, b.x); v[1] = fmaf(v[1], s, b.y); v[2] = fmaf(v[2], s, b.z); v[3] = fmaf(v[3], s, b.w);
    }
};
FUSED_FN float row_rms_scale(long long squares, float eps) {
    return rsqrt_approx(fmaf(static_cast<float>(squares), 1.f / (WIDTH * kFixed), eps));
}
// 16 columns' share of a row's sum of r^2
struct RowSum {
    char* counter; long long squares;
    FUSED_FN void before(char* stats, const Quad& at) { counter = stats + at.row * kStatsStride + 8; }
    FUSED_FN void work_out(const float4& r) {
        float q = fmaf(r.w, r.w, fmaf(r.z, r.z, fmaf(r.y, r.y, r.x * r.x)));
#pragma unroll
        for (int o = 1; o < 4; o *= 2) q = q + lane_xor(q, o);
        squares = round_to_int64(q * kFixed);
    }
    FUSED_FN void count(const Quad& at) const { add_to_counter_if(at.ok && (at.col & 15) == 0, counter, squares); }
};
// What a layer hands on when it has changed the residual r: the operand of the next product, r scale, and the rows' sums of r^2
template <class Reader>
struct HandOn {
    const float* scale; char *stats, *output;
    float4 w; Place place; RowSum sum; uint32_t codes, block;
    FUSED_FN void before(const Quad& at) {
        sum.before(stats, at);
        w = load<float4>(scale + at.col);
        place = InTiles<Reader>{output}(at.row, at.col >> 4);
    }
    FUSED_FN uint64_t seen() const { return as_word(sum.counter) ^ place.seen() ^ word(w); }
    FUSED_FN void work_out(const float4& r) {
        const float y[4] = {r.x * w.x, r.y * w.y, r.z * w.z, r.w * w.w};
        const BlockScale s(largest_magnitude(y));
        codes = s.codes(y[0], y[1], y[2], y[3]); block = s.code;
        sum.work_out(r);
    }
    FUSED_FN void put(const Quad& at) const { put_nvfp4<Reader::COPIES, Reader::SPACING>(codes, block, at, place); }
    FUSED_FN void count(const Quad& at) const { sum.count(at); }
};
template <>
struct HandOn<Decode> {                                       // the same in BF16
    const float* scale; char *stats, *output;
    float4 w; char* place; RowSum sum; uint2 pairs;
    FUSED_FN void before(const Quad& at) {
        sum.before(stats, at);
        w = load<float4>(scale + at.col); place = bf16_place(output, WIDTH, at);
    }
    FUSED_FN uint64_t seen() const { return as_word(sum.counter) ^ as_word(place) ^ word(w); }
    FUSED_FN void work_out(const float4& r) { pairs = to_bf16({r.x * w.x, r.y * w.y, r.z * w.z, r.w * w.w}); sum.work_out(r); }
    FUSED_FN void put(const Quad& at) const { store_if(at.ok, place, pairs); }
    FUSED_FN void count(const Quad& at) const { sum.count(at); }
};
FUSED_FN char* residual_place(char* residual, const Quad& at) {
    return residual + (static_cast<uint64_t>(at.row) * WIDTH + at.col) * 4;
}

// ── Layers ──────────────────────────────────────────────────────────────
// 16 query rows x 32 of K in INT8 (16 of K in BF16) as the tensor cores read them: for every lane the 8 bytes of its row q, then
// for every lane those of row q + 8.
constexpr int kStepBytes = 512;
FUSED_FN uint32_t step_place(uint32_t row, uint32_t j, uint32_t k8) {
    return ((row >> 3) << 8) + ((((row & 7) << 2) + j) << 3) + (k8 << 2);
}
struct StepsIn {                                              // a lane's part of the steps that begin at `base`
    uint32_t at;
    FUSED_FN explicit StepsIn(uint32_t base) { at = computed_here(base + ((threadIdx.x & 31) << 3)); }
    FUSED_FN uint32_t seen() const { return at; }
    FUSED_FN void load(uint32_t (&a)[4], int step) const {
        uint32_t x[2], y[2];
        load_shared_words(x, at + step * kStepBytes); load_shared_words(y, at + step * kStepBytes + 256);
        a[0] = x[0]; a[2] = x[1]; a[1] = y[0]; a[3] = y[1];
    }
};
// Queries, and the rows' own keys and values, as the tensor cores of the attention read them. Queries and keys: INT8 with a scale
// for 32 columns of a row (what a tensor-core step adds up). query [head][16 rows]: 8 steps of kStepBytes, then the scales
// [row][step]. key: [8 keys][step][lane][8 bytes], then the scales [8 keys][step][key]. value: BF16 [8 columns][16 keys][lane][4
// keys].
constexpr int kSteps = HEAD / 32, kQueryScales = kSteps * kStepBytes, kQueryBytes = kQueryScales + 16 * kSteps * 4;
constexpr int kOwnKeyScales = ROWS / 8 * kSteps * 256, kOwnSteps = ROWS / 16, kOwnUnits = ROWS / 32;
struct Rotated {
    float alpha; char *query, *key, *value; const float2* rope; DeferredRms norm;
    float4 turn; char *place, *scale; uint32_t kind;          // kind: query, key, value
    FUSED_FN void before(const Quad& at) {
        norm.before(at);
        const uint32_t r = at.row, c = at.col & (HEAD - 1), step = c >> 5, half = (c >> 4) & 1, j = (c >> 2) & 3;
        kind = at.col < uint32_t(QUERIES) ? 0 : at.col < uint32_t(QUERIES + HEAD) ? 1 : 2;
        turn = load<float4>(rope + (kind == 2 ? ROWS : r) * (HEAD / 2) + (c >> 1));            // row ROWS: no turn
        if (kind == 0) {
            char* tile = query + ((at.col >> 8) * TILES + (r >> 4)) * kQueryBytes;
            place = tile + step * kStepBytes + step_place(r & 15, j, half);
            scale = tile + kQueryScales + ((r & 15) * kSteps + step) * 4;
        } else if (kind == 1) {
            const uint32_t eight = (r >> 3) * kSteps + step;
            place = key + (eight << 8) + ((((r & 7) << 2) + j) << 3) + (half << 2);
            scale = key + kOwnKeyScales + ((eight << 3) + (r & 7)) * 4;
        } else {
            place = value + (((c >> 3) * kOwnSteps + (r >> 4)) << 8) + ((((c & 7) << 2) + ((r & 7) >> 1)) << 3)
                    + (((r >> 3) & 1) << 2) + ((r & 1) << 1);
            scale = place;
        }
    }
    FUSED_FN uint64_t seen() const { return norm.seen() ^ word(turn) ^ as_word(place) ^ as_word(scale) ^ bits(alpha); }
    FUSED_FN void behind(const Quad&) {}
    FUSED_FN void finish(const Quad& at, float (&v)[4]) const {
        norm.apply(v, alpha);
        const float x[4] = {fmaf(v[0], turn.x, -(v[1] * turn.y)), fmaf(v[1], turn.x, v[0] * turn.y),
                            fmaf(v[2], turn.z, -(v[3] * turn.w)), fmaf(v[3], turn.z, v[2] * turn.w)};
        if (kind < 2) {
            const float most = largest_magnitude(x);
            const Quantizer c(fmaxf(most, lane_xor(most, 4)));
            store_if(at.ok, place, c.codes(x[0], x[1]) | c.codes(x[2], x[3]) << 16);
            store_if(at.ok && (at.col & 31) == 0, scale, bits(c.scale));
        } else if (at.ok) {
            const uint2 y = to_bf16(x);
            store<uint16_t>(place, 0, uint16_t(y.x)); store<uint16_t>(place, 32, uint16_t(y.x >> 16));
            store<uint16_t>(place, 64, uint16_t(y.y)); store<uint16_t>(place, 96, uint16_t(y.y >> 16));
        }
    }
};
template <class Reader>
struct AddToResidual {                                        // residual += gain x product
    const float* gain; char* residual; HandOn<Reader> next;
    float4 g, r, sum; char* place;
    FUSED_FN void before(const Quad& at) {
        place = residual_place(residual, at); g = load<float4>(gain + at.col);
        next.before(at);
    }
    FUSED_FN uint64_t seen() const { return as_word(place) ^ word(g) ^ next.seen(); }
    FUSED_FN void behind(const Quad&) { r = load<float4>(place); }
    FUSED_FN void work_out(const Quad&, float (&v)[4]) {
        sum = {fmaf(v[0], g.x, r.x), fmaf(v[1], g.y, r.y), fmaf(v[2], g.z, r.z), fmaf(v[3], g.w, r.w)};
        next.work_out(sum);
    }
    FUSED_FN void put(const Quad& at) const { store_if(at.ok, place, sum); next.put(at); }
    FUSED_FN void count(const Quad& at) const { next.count(at); }
};
struct EulerStep {                                            // x += dt (v / rms + W shift + bias)
    const float* bias; char* x; float dt; const char* stats; float eps;
    float4 b, old; long long squares; char* place;
    FUSED_FN void before(const Quad& at) {
        place = x + (static_cast<uint64_t>(at.row) * VALUES + at.col) * 4; b = load<float4>(bias + at.col);
    }
    FUSED_FN uint64_t seen() const { return as_word(place) ^ word(b); }
    FUSED_FN void behind(const Quad& at) {
        old = load<float4>(place); squares = load<longlong2>(stats + at.row * kStatsStride).y;
    }
    FUSED_FN void finish(const Quad& at, float (&v)[4]) const {
        const float s = row_rms_scale(squares, eps);
        store_if(at.ok, place, float4{fmaf(dt, fmaf(v[0], s, b.x), old.x), fmaf(dt, fmaf(v[1], s, b.y), old.y),
                                      fmaf(dt, fmaf(v[2], s, b.z), old.z), fmaf(dt, fmaf(v[3], s, b.w), old.w)});
    }
};
// What a kernel does at its top
template <class Shape> FUSED_FN void begin() {
    if constexpr (Shape::SUCCESSOR == Successor::kFromTheTop) let_successor_start();
}
FUSED_FN void clear_sums_of_rows(char* stats) { if (blockIdx.x == 0 && blockIdx.z == 0) clear_rows(stats, ROWS); }
template <class Shape, class Reader>
FUSED_FN void add_to_residual(char* memory, const char* weight, const char* weight_scales, const char* input, const float* gain,
                              char* residual, const float* output_scale, char* output, char* output_stats, char* clear_stats) {
    begin<Shape>();
    Nvfp4Product<Shape> p(memory, weight, weight_scales, input, nullptr);
    run_layer(p, AddToResidual<Reader>{gain, residual, {output_scale, output_stats, output}},
              [&] { clear_sums_of_rows(clear_stats); });
}

// ── Queries, keys and values ────────────────────────────────────────────
FUSED_KERNEL(expert_rows_qkv, Nvfp4Product<Qkv>::THREADS,
             const char* weight, const char* weight_scales, const char* input, float alpha, const char* input_stats, float eps,
             const float* norm_shift, const float2* rope, char* query, char* key, char* value) {
    begin<Qkv>();
    Nvfp4Product<Qkv> p(stages, weight, weight_scales, input, nullptr);
    run_layer(p, Rotated{alpha, query, key, value, rope, {input_stats, eps, norm_shift}});
}

// ── Attention ───────────────────────────────────────────────────────────
// A block takes kTogether tiles of 16 query rows. Keys come in units of 32: those of the prefix (UNITS), then the rows' own.
// weights [head][16 rows]: for each unit of the prefix kStepBytes of INT8 (0 .. 255 of the unit's largest in the row, the key's
// scale of the value in it), for each 16 own keys kStepBytes of BF16, then for each row the units' scales and the units' sums.
constexpr int kTogether = 2;
FUSED_FN constexpr int unit_pitch(int units) { return (units + kOwnUnits + 3) / 4 * 4; }       // floats of a row's scales, and sums
FUSED_FN constexpr int weights_bytes(int units) { return (units + kOwnSteps) * kStepBytes + 16 * 2 * unit_pitch(units) * 4; }
template <int N>
FUSED_FN void load_shared_floats(float (&x)[N], uint32_t at) {
#pragma unroll
    for (int i = 0; i < N; i += 4) {
        const float4 v = load_shared4(at + i * 4);
        x[i] = v.x; x[i + 1] = v.y; x[i + 2] = v.z; x[i + 3] = v.w;
    }
}
// The scores of 16 keys, in two tensor-core tiles. The prefix has one scale for a key, the own keys one for each step.
template <bool OWN>
FUSED_FN void score_keys(float (&s)[2][4], const StepsIn& steps, const float (&query_scale)[2][kSteps],
                         const uint32_t (&b)[2][kSteps][2], const float (&key_scale)[2][OWN ? kSteps : 1][2]) {
    uint32_t sum[2][kSteps][4];
#pragma unroll
    for (int i = 0; i < kSteps; ++i) {
        uint32_t a[4];
        steps.load(a, i);
#pragma unroll
        for (int t = 0; t < 2; ++t) mma_int8_from(kRoundBits, sum[t][i], a, b[t][i]);          // the sum of whole numbers is then a
    }                                                                                          // float, but for kRound
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            float x = 0.f;
#pragma unroll
            for (int i = 0; i < kSteps; ++i) {
                const float y = as_float(sum[t][i][n]) - kRound, w = query_scale[n >> 1][i];
                x = OWN ? fmaf(y * key_scale[t][OWN ? i : 0][n & 1], w, x) : fmaf(y, w, x);
            }
            s[t][n] = OWN ? x : x * key_scale[t][0][n & 1];
        }
}
// exp(q . k scale) of a head and 64 keys, a warp sixteen of them. The scores stay far inside a float's exponent, so no largest
// one has to be found first; the reader divides by the rows' sums. rows: of the actions; prefix: rows of it.
FUSED_KERNEL(expert_rows_attention_weights, 128,
             uint32_t rows, uint32_t prefix, const char* key, const float* key_scale, const float* value_scale, const char* own_key,
             const char* query, float scale, char* weights) {
    constexpr int LANDED_AT = kTogether * kQueryBytes, MEET_AT = LANDED_AT + 16;
    static __shared__ __align__(128) char memory[MEET_AT + kTogether * 4 * 16 * 8];
    let_successor_start();
    const CacheHint<Cached::kStays> hint;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, q = lane >> 2, j = lane & 3, head = blockIdx.y;
    const uint32_t shared = shared_address(memory), landed = shared + LANDED_AT, tile0 = blockIdx.z * kTogether;
    const uint32_t units = (prefix + 31) / 32, unit = blockIdx.x * 2 + (warp >> 1), side = warp & 1;
    const bool own = unit >= units, there = unit < units + kOwnUnits;
    const uint32_t of_kind = own ? unit - units : unit, first = of_kind * 32 + side * 16 + 2 * j;      // of the lane's keys
    const uint32_t eight = there ? of_kind * 4 + side * 2 : 0;
    const char* from = (own ? own_key : key) + ((static_cast<uint64_t>(eight) * kSteps) << 8) + (lane << 3);
    const char* from_scale = own_key + kOwnKeyScales + (own ? eight * kSteps * 32 : 0) + (j << 3);
    char* const out = weights + static_cast<uint64_t>(head * TILES + tile0) * weights_bytes(units);
    if (tid == 0) { barrier_init(landed, 1); barrier_init_fence(); }
    uint32_t b[2][kSteps][2];
    float ks[2][1][2], vs[2][2], own_scale[2][kSteps][2];
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        if (!own)
#pragma unroll
            for (int i = 0; i < kSteps; ++i) hint.load(b[t][i], from, (t * kSteps + i) * 256);
        const uint32_t k = own ? 2 * j : first + 8 * t;
        const float2 x = load<float2>(key_scale + k), y = load<float2>(value_scale + k);
        ks[t][0][0] = x.x; ks[t][0][1] = x.y; vs[t][0] = y.x; vs[t][1] = y.y;
    }
    FUSED_KEEP_ABOVE([&] {
        uint64_t x = as_word(out) ^ as_word(from) ^ as_word(from_scale) ^ first;
#pragma unroll
        for (int i = 0; i < 2 * kSteps; ++i) x ^= b[i / kSteps][i % kSteps][0] ^ b[i / kSteps][i % kSteps][1];
#pragma unroll
        for (int i = 0; i < 4; ++i) x ^= bits(ks[i / 2][0][i % 2]) ^ bits(vs[i / 2][i % 2]);
        return x;
    }());
    wait_for_predecessor();
    if (tid == 0) {
        barrier_expect(landed, kTogether * kQueryBytes);
        copy_in(shared, query + (head * TILES + tile0) * kQueryBytes, kTogether * kQueryBytes, landed);
    }
    if (own)
#pragma unroll
        for (int i = 0; i < 2 * kSteps; ++i) {
            uint32_t x[2];
            load_written(b[i / kSteps][i % kSteps], from + i * 256);
            load_written(x, from_scale + i * 32);
            own_scale[i / kSteps][i % kSteps][0] = as_float(x[0]); own_scale[i / kSteps][i % kSteps][1] = as_float(x[1]);
        }
    block_barrier();
    barrier_wait(landed, 0);
    const uint32_t limit = there ? (own ? rows : prefix) : 0;
    float s[kTogether][2][4], total[kTogether][2], most[kTogether][2];
    const uint32_t meet = shared + MEET_AT + (warp * 16 + q) * 8, other = shared + MEET_AT + ((warp ^ 1) * 16 + q) * 8;
#pragma unroll
    for (int m = 0; m < kTogether; ++m) {
        const uint32_t query_at = shared + m * kQueryBytes;
        const StepsIn steps(query_at);
        float qs[2][kSteps];
        load_shared_floats(qs[0], query_at + kQueryScales + q * (kSteps * 4));
        load_shared_floats(qs[1], query_at + kQueryScales + (8 + q) * (kSteps * 4));
        if (own) score_keys<true>(s[m], steps, qs, b, own_scale); else score_keys<false>(s[m], steps, qs, b, ks);
        FUSED_FOR_HALVES(h) total[m][h] = most[m][h] = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {                         // tile, row, column
            float& x = s[m][i >> 2][i & 3];
            const int h = (i >> 1) & 1;
            x = first + 8 * (i >> 2) + (i & 1) < limit ? exp2_approx(fminf(x * scale, 100.f)) : 0.f;
            total[m][h] = total[m][h] + x;
            if (!own) x = x * vs[i >> 2][i & 1];
            most[m][h] = fmaxf(most[m][h], x);
        }
        FUSED_FOR_HALVES(h) {
#pragma unroll
            for (int o = 1; o < 4; o *= 2) {
                total[m][h] = total[m][h] + lane_xor(total[m][h], o);
                most[m][h] = fmaxf(most[m][h], lane_xor(most[m][h], o));
            }
            if (j == 0) store_shared2(meet + m * 512 + 64 * h, {total[m][h], most[m][h]});
        }
    }
    block_barrier();
#pragma unroll
    for (int m = 0; m < kTogether; ++m) {
        char *const steps_out = out + m * weights_bytes(units), *const table = steps_out + (units + kOwnSteps) * kStepBytes;
        FUSED_FOR_HALVES(h) {
            const uint32_t row = q + 8 * h;
            const float2 o = load_shared2(other + m * 512 + 64 * h);
            const float largest = fmaxf(fmaxf(most[m][h], o.y), 1e-30f), inverse = 255.f * rcp_approx(largest);
            char* const line = table + row * (2 * unit_pitch(units) * 4) + unit * 4;
            char* const step = steps_out + (own ? units + of_kind * 2 + side : unit) * kStepBytes;
            if (own) {
#pragma unroll
                for (int t = 0; t < 2; ++t)
                    store_if(there, step + step_place(row, j, t), to_bf16(s[m][t][2 * h], s[m][t][2 * h + 1]));
            } else {
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const uint32_t x = bits(fmaf(s[m][t][2 * h], inverse, kRound)) & 255u;
                    const uint32_t y = bits(fmaf(s[m][t][2 * h + 1], inverse, kRound)) & 255u;
                    store_if(there, step + step_place(row, 2 * t + (j >> 1), side) + ((j & 1) << 1), uint16_t(x | y << 8));
                }
            }
            store_if(there && j == 0 && side == 0, line, bits(largest * (1.f / 255.f)));
            store_if(there && j == 0 && side == 0, line + unit_pitch(units) * 4, bits(total[m][h] + o.x));
        }
    }
}

// The values' sum with those weights over the rows' sums: 32 columns of a head, a warp eight, as the output projection's operand.
// A kernel for every number of units there is, so that no step has to ask whether it exists.
template <int UNITS>
struct ValuesLayout {
    static constexpr int WEIGHTS = weights_bytes(UNITS), TABLE_AT = (UNITS + kOwnSteps) * kStepBytes, PITCH = unit_pitch(UNITS);
    static constexpr int LANDED_AT = kTogether * WEIGHTS, SUMS_AT = LANDED_AT + 16, SPACING = 32 * 4 + 16;
    static constexpr int SHARED_BYTES = SUMS_AT + kTogether * 16 * SPACING;
};
template <int UNITS>
FUSED_FN void attention_values(char* memory, const char* value, const char* own_value, const char* weights, char* output) {
    using L = ValuesLayout<UNITS>;
    using Reader = AttentionOutput;
    let_successor_start();
    const CacheHint<Cached::kStays> hint;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, q = lane >> 2, j = lane & 3, head = blockIdx.y;
    const uint32_t shared = shared_address(memory), landed = shared + L::LANDED_AT, columns = blockIdx.x * 4 + warp;
    const uint32_t tile0 = blockIdx.z * kTogether;
    const char* from = value + ((static_cast<uint64_t>(columns) * UNITS) << 8) + (lane << 3);
    const char* from_own = own_value + ((columns * kOwnSteps) << 8) + (lane << 3);
    const char* from_weights = weights + static_cast<uint64_t>(head * TILES + tile0) * L::WEIGHTS;
    uint32_t b[UNITS][2];
    if (tid == 0) { barrier_init(landed, 1); barrier_init_fence(); }
#pragma unroll
    for (int i = 0; i < UNITS; ++i) hint.load(b[i], from, i * 256);
    constexpr int LINE = 2 * L::PITCH * 4;                    // of the table: a row's scales, then its sums
    Quad piece[kTogether];
    Place place[kTogether];
#pragma unroll
    for (int m = 0; m < kTogether; ++m) {
        piece[m] = {(tile0 + m) * 16 + (tid >> 3), head * HEAD + blockIdx.x * 32 + (tid & 7) * 4, true};
        place[m] = InTiles<Reader>{output}(piece[m].row, piece[m].col >> 4);
    }
    FUSED_KEEP_ABOVE([&] {
        uint64_t x = as_word(from_own) ^ as_word(from_weights);
#pragma unroll
        for (int m = 0; m < kTogether; ++m) x ^= place[m].seen();
#pragma unroll
        for (int i = 0; i < UNITS; ++i) x ^= b[i][0] ^ b[i][1];
        return x;
    }());
    wait_for_predecessor();
    if (tid == 0) {
        barrier_expect(landed, kTogether * L::WEIGHTS);
        copy_in(shared, from_weights, kTogether * L::WEIGHTS, landed);
    }
    uint32_t own[kOwnSteps][2];
#pragma unroll
    for (int i = 0; i < kOwnSteps; ++i) load_written(own[i], from_own + i * 256);
    block_barrier();
    barrier_wait(landed, 0);
    float inverse[kTogether];
#pragma unroll
    for (int m = 0; m < kTogether; ++m) {
        const uint32_t at = shared + m * L::WEIGHTS;
        const StepsIn steps(at);
        uint32_t sum[UNITS][4];
        float s[4] = {0.f, 0.f, 0.f, 0.f}, w[2][L::PITCH], t[L::PITCH];
#pragma unroll
        for (int i = 0; i < UNITS; ++i) {
            uint32_t a[4];
            steps.load(a, i);
            mma_uint8_int8_from(kRoundBits, sum[i], a, b[i]);
        }
        load_shared_floats(w[0], at + L::TABLE_AT + q * LINE);
        load_shared_floats(w[1], at + L::TABLE_AT + (8 + q) * LINE);
#pragma unroll
        for (int i = 0; i < kOwnSteps; ++i) {
            uint32_t a[4];
            steps.load(a, UNITS + i);
            mma_bf16(s, a, own[i]);
        }
#pragma unroll
        for (int i = 0; i < 4 * UNITS; ++i)
            s[i % 4] = fmaf(as_float(sum[i / 4][i % 4]) - kRound, w[i % 4 / 2][i / 4], s[i % 4]);
        const uint32_t sums_to = shared + L::SUMS_AT + (m * 16 + q) * L::SPACING + (warp * 8 + 2 * j) * 4;
        FUSED_FOR_HALVES(h) store_shared2(sums_to + 8 * h * L::SPACING, {s[2 * h], s[2 * h + 1]});
        load_shared_floats(t, at + L::TABLE_AT + (tid >> 3) * LINE + L::PITCH * 4);
        float total = 0.f;
#pragma unroll
        for (int i = 0; i < UNITS + kOwnUnits; ++i) total = total + t[i];
        inverse[m] = kOperandGain * rcp_approx(total);
    }
    block_barrier();
#pragma unroll
    for (int m = 0; m < kTogether; ++m) {
        const float4 x = load_shared4(shared + L::SUMS_AT + (m * 16 + (tid >> 3)) * L::SPACING + (tid & 7) * 16);
        store_nvfp4<Reader::COPIES, Reader::SPACING>({x.x * inverse[m], x.y * inverse[m], x.z * inverse[m], x.w * inverse[m]},
                                                     piece[m], place[m]);
    }
}
#define EXPERT_ROWS_ATTENTION_VALUES(UNITS)                                                                                   \
    FUSED_KERNEL(expert_rows_attention_values_##UNITS, 128,                                                                   \
                 const char* value, const char* own_value, const char* weights, char* output) {                               \
        static __shared__ __align__(128) char memory[ValuesLayout<UNITS>::SHARED_BYTES];                                      \
        attention_values<UNITS>(memory, value, own_value, weights, output);                                                   \
    }
EXPERT_ROWS_ATTENTION_VALUES(17)
EXPERT_ROWS_ATTENTION_VALUES(18)
EXPERT_ROWS_ATTENTION_VALUES(19)
EXPERT_ROWS_ATTENTION_VALUES(20)
EXPERT_ROWS_ATTENTION_VALUES(21)
EXPERT_ROWS_ATTENTION_VALUES(22)
EXPERT_ROWS_ATTENTION_VALUES(23)

FUSED_KERNEL(expert_rows_attention_output, Nvfp4Product<AttentionOutput>::THREADS,
             const char* weight, const char* weight_scales, const char* input, const float* gain, char* residual,
             const float* output_scale, char* output, char* output_stats, char* clear_stats) {
    add_to_residual<AttentionOutput, GateUp>(stages, weight, weight_scales, input, gain, residual, output_scale, output,
                                             output_stats, clear_stats);
}

// ── FFN ─────────────────────────────────────────────────────────────────
// Gate and up side by side, eight columns of each in turn: GELU(gate) x up. A thread's pieces have four columns of both.
FUSED_KERNEL(expert_rows_ffn_up, Nvfp4Product<GateUp>::THREADS,
             const char* weight, const char* weight_scales, const char* input, float alpha, const char* input_stats, float eps,
             const float* norm_shift, char* output) {
    using P = Nvfp4Product<GateUp>;
    constexpr int ACROSS = GateUp::TILE_N / 8, QUADS = P::TILE_ROWS * ACROSS / P::THREADS;
    static_assert(P::TILE_ROWS * ACROSS % P::THREADS == 0, "as many pieces for every thread");
    begin<GateUp>();
    P p(stages, weight, weight_scales, input, nullptr);
    Quad at[QUADS];
    Place place[QUADS];
    float4 bg[QUADS], bu[QUADS];
    uint32_t gate_at[QUADS], norm_at[QUADS];
#pragma unroll
    for (int i = 0; i < QUADS; ++i) {
        const uint32_t n = p.tid + i * P::THREADS, row = n / ACROSS, c = n % ACROSS * 4, gate_col = 2 * (c & ~7u) + (c & 7);
        at[i] = {p.row0 + row, p.col0 / 2 + c, true};
        place[i] = InTiles<Down>{output}(at[i].row, at[i].col >> 4);
        bg[i] = load<float4>(norm_shift + p.col0 + gate_col); bu[i] = load<float4>(norm_shift + p.col0 + gate_col + 8);
        gate_at[i] = p.sums_at(0, row, gate_col); norm_at[i] = p.shared + P::NORMS_AT + row * 8;
    }
    const char* stats = input_stats + static_cast<uint64_t>(p.row0 + p.tid) * kStatsStride + 8;
    p.load_weights();
    FUSED_KEEP_ABOVE([&] {
        uint64_t x = p.seen() ^ as_word(stats);
#pragma unroll
        for (int i = 0; i < QUADS; ++i) x ^= place[i].seen() ^ word(bg[i]) ^ word(bu[i]) ^ gate_at[i] ^ norm_at[i];
        return x;
    }());
    static_assert(GateUp::SUCCESSOR == Successor::kBehindTheLoads, "here");
    let_successor_start();
    wait_for_predecessor();
    p.send();
    const bool norms = p.tid < uint32_t(P::TILE_ROWS);         // a row's norm, by a thread each
    long long squares = 0;
    if (norms) squares = load<long long>(stats);
    p.multiply([&] {
        if (norms) store_shared(p.shared + P::NORMS_AT + p.tid * 8, row_rms_scale(squares, eps));
    });
#pragma unroll
    for (int i = 0; i < QUADS; ++i) {
        const float s = alpha * load_shared(norm_at[i]);
        float g[4], u[4];
        p.sums(g, gate_at[i]);
        p.sums(u, gate_at[i] + 32);
        store_nvfp4<Down::COPIES, Down::SPACING>({gelu(fmaf(g[0], s, bg[i].x)) * fmaf(u[0], s, bu[i].x) * kOperandGain,
                                                  gelu(fmaf(g[1], s, bg[i].y)) * fmaf(u[1], s, bu[i].y) * kOperandGain,
                                                  gelu(fmaf(g[2], s, bg[i].z)) * fmaf(u[2], s, bu[i].z) * kOperandGain,
                                                  gelu(fmaf(g[3], s, bg[i].w)) * fmaf(u[3], s, bu[i].w) * kOperandGain},
                                                 at[i], place[i]);
    }
}
FUSED_KERNEL(expert_rows_ffn_down, Nvfp4Product<Down>::THREADS,
             const char* weight, const char* weight_scales, const char* input, const float* gain, char* residual,
             const float* output_scale, char* output, char* output_stats, char* clear_stats) {
    add_to_residual<Down, Qkv>(stages, weight, weight_scales, input, gain, residual, output_scale, output, output_stats,
                               clear_stats);
}
// Behind the last layer: its reader takes BF16.
FUSED_KERNEL(expert_rows_ffn_down_last, Nvfp4Product<Down>::THREADS,
             const char* weight, const char* weight_scales, const char* input, const float* gain, char* residual,
             const float* output_scale, char* output, char* output_stats, char* clear_stats) {
    add_to_residual<Down, Decode>(stages, weight, weight_scales, input, gain, residual, output_scale, output, output_stats,
                                  clear_stats);
}

// ── Between two denoising steps ─────────────────────────────────────────
FUSED_KERNEL(expert_rows_decode, Bf16Product<Decode>::THREADS,
             uint32_t rows, const char* weight, const char* input, const float* bias, const char* input_stats, float eps, char* x,
             float dt) {
    static __shared__ __align__(16) char memory[Bf16Product<Decode>::SHARED_BYTES];
    begin<Decode>();
    Bf16Product<Decode> p(memory, weight, input, rows);
    run_layer(p, EulerStep{bias, x, dt, input_stats, eps});
}
// The first operand of a step: residual = W x + b, in FP32. weight [4 columns][32 of K]. A block: half of four rows.
FUSED_KERNEL(expert_rows_encode, 128,
             const float4* weight, const float4* bias, const char* x, char* residual, const float* output_scale, char* output,
             char* output_stats, char* clear_stats) {
    constexpr int MINE = 4;
    const uint32_t quad = blockIdx.x * 128 + threadIdx.x;
    Quad at[MINE];
    HandOn<Qkv> next[MINE];
    char* place[MINE];
#pragma unroll
    for (int i = 0; i < MINE; ++i) {
        at[i] = {blockIdx.y * MINE + i, quad * 4, true};
        next[i].scale = output_scale; next[i].stats = output_stats; next[i].output = output;
        next[i].before(at[i]);
        place[i] = residual_place(residual, at[i]);
    }
    float4 w[VALUES], b = bias[quad];
#pragma unroll
    for (int k = 0; k < VALUES; ++k) w[k] = weight[quad * VALUES + k];
    FUSED_KEEP_ABOVE([&] {
        uint64_t s = word(b);
#pragma unroll
        for (int i = 0; i < MINE; ++i) s ^= next[i].seen() ^ as_word(place[i]);
#pragma unroll
        for (int k = 0; k < VALUES; ++k) s ^= word(w[k]);
        return s;
    }());
    wait_for_predecessor();
    let_successor_start();
    if (blockIdx.y == 0) clear_sums_of_rows(clear_stats);
#pragma unroll
    for (int i = 0; i < MINE; ++i) {
        float4 v[VALUES / 4], r = b;
#pragma unroll
        for (int k = 0; k < VALUES / 4; ++k) v[k] = load<float4>(x + at[i].row * (VALUES * 4), k * 16);
#pragma unroll
        for (int k = 0; k < VALUES; ++k) {
            const float4 u = v[k / 4];
            const float z = k % 4 == 0 ? u.x : k % 4 == 1 ? u.y : k % 4 == 2 ? u.z : u.w;
            r = {fmaf(z, w[k].x, r.x), fmaf(z, w[k].y, r.y), fmaf(z, w[k].z, r.z), fmaf(z, w[k].w, r.w)};
        }
        next[i].work_out(r);
        store_if(true, place[i], r);
        next[i].put(at[i]);
        next[i].count(at[i]);
    }
}
FUSED_KERNEL(expert_rows_to_host, 256, uint32_t count, const char* input, char* output, uint32_t* done) {  // count: up to 512
    hand_to_host<ROWS * VALUES / 4>(count, input, output, done, [] { return 1u; });
}

}  // namespace action_rows
}  // namespace pi05
}  // namespace fused
}  // namespace flash_rt
