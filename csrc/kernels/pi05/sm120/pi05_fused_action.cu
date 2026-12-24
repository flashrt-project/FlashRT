// The action expert of pi0.5 (1024 wide, 8 query heads of 256 and one key / value head, gated FFN of 4096) on ten rows, an action
// each, with the keys and values of the language model as a prefix of up to 736 rows.
//
// At ten rows a kernel is as long as its round trips to memory (../../fused_sm120/fused_layers.cuh). The timestep's part of a norm,
// scale, shift and gate, is worked out beforehand for every step: an operand is residual x (1 + scale) as it is before the norm,
// and 1 / rms of the row and W shift follow behind the product. The residual is FP32.
#include "../../fused_sm120/fused_layers.cuh"

namespace flash_rt {
namespace fused {
namespace pi05 {
namespace action {

constexpr int ROWS = 10, WIDTH = 1024, HEADS = 8, HEAD = 256, QUERIES = HEADS * HEAD, FFN = 4096, VALUES = 32;
constexpr float kOperandGain = 16.f;                       // of attention outputs and FFN activations: into the range of the scales

// ── Shapes ──────────────────────────────────────────────────────────────
// Weights are read once a step: the first to leave the L2 cache. Those of the gated half of the FFN, two thirds of all, stay.
struct Small : Nvfp4Defaults {
    static constexpr int ROWS = action::ROWS, UNIT_ROWS = ROWS, TILE_M = 16, RUNS = 4, SUMS_GAP = 32, SPACING = 49152;
    static constexpr Operand OPERAND = Operand::kUnits;
    static constexpr Cached WEIGHTS = Cached::kFirstToGo;
    static constexpr bool HOLDS = true, IN_TURNS = true;
};
struct Qkv : Small {
    static constexpr int N = (HEADS + 2) * HEAD, K = WIDTH, TILE_N = 32, WARPS = 4, PARTS = 1, COPIES = 2;
    static constexpr int NORMS_WARP = 3;                      // which has no output
    static constexpr Successor SUCCESSOR = Successor::kBehindTheWait;
};
struct AttentionOutput : Small {
    static constexpr int N = WIDTH, K = QUERIES, TILE_N = 32, WARPS = 8, PARTS = 4;
};
struct GateUp : Small {
    static constexpr int N = 2 * FFN, K = WIDTH, TILE_N = 128, WARPS = 8, PARTS = 2, COPIES = 3;
    static constexpr Cached WEIGHTS = Cached::kStays;
    static constexpr Successor SUCCESSOR = Successor::kBehindTheLoads;
};
struct Down : Small {
    static constexpr int N = WIDTH, K = FFN, TILE_N = 16, WARPS = 8, PARTS = 8, COPIES = 3;
    static constexpr Successor SUCCESSOR = Successor::kBehindTheLoads;
};
struct Decode : Bf16Defaults {
    static constexpr int K = WIDTH, TILE_N = 8, WARPS = 8, PARTS = 8;
    static constexpr Successor SUCCESSOR = Successor::kBehindTheWait;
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
// What a layer hands on when it has changed the residual r: the operand of the next product, r scale, in as many copies as that
// one's shape says, and the rows' sums of r^2
template <class Reader>
struct HandOn {
    const float* scale; char *stats, *output;
    float4 w; Place place; RowSum sum; uint32_t codes, block;
    FUSED_FN void before(const Quad& at) {
        sum.before(stats, at);
        w = load<float4>(scale + at.col);
        place = InSteps<Reader::PARTS, Reader::UNIT_ROWS>{output, Reader::K / 256}(at.row, at.col >> 4);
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
// 16 query rows x 32 of K in INT8 (16 of K in BF16) as the tensor cores read them, of which ten rows exist: for every lane the 8
// bytes of its row q, then for lanes 0 .. 7 those of row q + 8.
constexpr int kStepBytes = 32 * 8 + 8 * 8;
FUSED_FN uint32_t step_place(uint32_t row, uint32_t j, uint32_t k8) {
    return ((row >> 3) << 8) + ((((row & 7) << 2) + j) << 3) + (k8 << 2);
}
struct StepsIn {                                              // a lane's part of the steps that begin at `base`
    uint32_t at, second;
    FUSED_FN explicit StepsIn(uint32_t base) {
        const uint32_t lane = threadIdx.x & 31;
        at = computed_here(base + (lane << 3)); second = computed_here(base + 256 + ((lane & 7) << 3));
    }
    FUSED_FN uint32_t seen() const { return at ^ second; }
    FUSED_FN void load(uint32_t (&a)[4], int step) const {
        uint32_t x[2], y[2];
        load_shared_words(x, at + step * kStepBytes); load_shared_words(y, second + step * kStepBytes);
        a[0] = x[0]; a[2] = x[1]; a[1] = y[0]; a[3] = y[1];
    }
};
// Queries, and the rows' own keys and values, as the tensor cores of the attention read them. Queries and keys: INT8 with a scale
// for 32 columns of a row (what a tensor-core step adds up). query [head]: 8 steps of kStepBytes, then the scales [row][step]. key:
// [8 keys][step][lane][8 bytes], then the scales [8 keys][step][key]. value: BF16 [8 columns][lane][4 keys].
constexpr int kSteps = HEAD / 32, kQueryScales = kSteps * kStepBytes, kQueryBytes = kQueryScales + ROWS * kSteps * 4;
constexpr int kOwnKeyScales = 2 * kSteps * 256;
struct Rotated {
    float alpha; char *query, *key, *value; const float2* rope; DeferredRms norm;
    float4 turn; char *place, *scale; uint32_t kind;          // kind: query, key, value
    FUSED_FN void before(const Quad& at) {
        norm.before(at);
        const uint32_t r = at.row, c = at.col & (HEAD - 1), step = c >> 5, half = (c >> 4) & 1, j = (c >> 2) & 3;
        kind = at.col < uint32_t(QUERIES) ? 0 : at.col < uint32_t(QUERIES + HEAD) ? 1 : 2;
        turn = load<float4>(rope + (kind == 2 ? ROWS : r) * (HEAD / 2) + (c >> 1));            // row ROWS: no turn
        if (kind == 0) {
            char* head = query + (at.col >> 8) * kQueryBytes;
            place = head + step * kStepBytes + step_place(r, j, half);
            scale = head + kQueryScales + (r * kSteps + step) * 4;
        } else if (kind == 1) {
            const uint32_t eight = (r >> 3) * kSteps + step;
            place = key + (eight << 8) + ((((r & 7) << 2) + j) << 3) + (half << 2);
            scale = key + kOwnKeyScales + ((eight << 3) + (r & 7)) * 4;
        } else {
            place = value + ((c >> 3) << 8) + ((((c & 7) << 2) + ((r & 7) >> 1)) << 3) + ((r >> 3) << 2) + ((r & 1) << 1);
            scale = place;
        }
    }
    FUSED_FN uint64_t seen() const { return norm.seen() ^ word(turn) ^ as_word(place) ^ as_word(scale) ^ bits(alpha); }
    FUSED_FN void hold() { alpha = held(alpha); }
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
FUSED_FN void clear_sums_of_rows(char* stats) { if (blockIdx.x == 0) clear_rows(stats, ROWS); }
template <class Shape, class Reader>
FUSED_FN void add_to_residual(char* memory, const char* weight, const char* weight_scales, const char* input, const float* gain,
                              char* residual, const float* output_scale, char* output, char* output_stats, char* clear_stats) {
    begin<Shape>();
    Nvfp4Product<Shape> p(memory, weight, weight_scales, input, nullptr);
    run_layer(p, AddToResidual<Reader>{gain, residual, {output_scale, output_stats, output}},
              [&] { clear_sums_of_rows(clear_stats); });
}

// ── Queries, keys and values ────────────────────────────────────────────
FUSED_KERNEL_ALONE(expert_qkv, Nvfp4Product<Qkv>::THREADS,
             const char* weight, const char* weight_scales, const char* input, float alpha, const char* input_stats, float eps,
             const float* norm_shift, const float2* rope, char* query, char* key, char* value) {
    static __shared__ __align__(128) char memory[Nvfp4Product<Qkv>::SHARED_BYTES];
    begin<Qkv>();
    Nvfp4Product<Qkv> p(memory, weight, weight_scales, input, nullptr);
    run_layer(p, Rotated{alpha, query, key, value, rope, {input_stats, eps, norm_shift}});
}

// ── Attention ───────────────────────────────────────────────────────────
// Keys come in units of 32: those of the prefix (UNITS), then the rows' own. weights [head]: for each unit of the prefix
// kStepBytes of INT8 (0 .. 255 of the unit's largest in the row, the key's scale of the value in it), for the own keys kStepBytes
// of BF16, then for each row the units' scales and the units' sums.
FUSED_FN constexpr int unit_pitch(int units) { return (units + 1 + 3) / 4 * 4; }               // floats of a row's scales, and sums
FUSED_FN constexpr int weights_bytes(int units) { return (units + 1) * kStepBytes + ROWS * 2 * unit_pitch(units) * 4; }
template <int N>
FUSED_FN void load_shared_floats(float (&x)[N], uint32_t at) {
#pragma unroll
    for (int i = 0; i < N; i += 4) {
        const float4 v = load_shared4(at + i * 4);
        x[i] = v.x; x[i + 1] = v.y; x[i + 2] = v.z; x[i + 3] = v.w;
    }
}
// The scores of 8 TILES keys, a tensor-core tile for eight. The prefix has one scale for a key, the own keys one for each step.
template <bool OWN, int TILES>
FUSED_FN void score_keys(float (&s)[2][4], const StepsIn& steps, const float (&query_scale)[2][kSteps],
                         const uint32_t (&b)[2][kSteps][2], const float (&key_scale)[TILES][OWN ? kSteps : 1][2]) {
    uint32_t sum[TILES][kSteps][4];
#pragma unroll
    for (int i = 0; i < kSteps; ++i) {
        uint32_t a[4];
        steps.load(a, i);
#pragma unroll
        for (int t = 0; t < TILES; ++t) mma_int8_from(kRoundBits, sum[t][i], a, b[t][i]);      // the sum of whole numbers is then a
    }                                                                                          // float, but for kRound
#pragma unroll
    for (int t = 0; t < TILES; ++t)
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
// exp(q . k scale) of a head and 64 keys, a warp sixteen of them (of the own keys eight). The scores stay far inside a float's exponent, so no largest
// one has to be found first; the reader divides by the rows' sums. prefix: rows of it.
FUSED_KERNEL_ALONE(expert_attention_weights, 128,
             uint32_t prefix, const char* key, const float* key_scale, const float* value_scale, const char* own_key,
             const char* query, float scale, char* weights) {
    constexpr int LANDED_AT = kQueryBytes, MEET_AT = LANDED_AT + 16;
    static __shared__ __align__(128) char memory[MEET_AT + 4 * 16 * 8];
    let_successor_start();
    const CacheHint<Cached::kStays> hint;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, q = lane >> 2, j = lane & 3, head = blockIdx.y;
    const uint32_t shared = shared_address(memory), landed = shared + LANDED_AT;
    const uint32_t units = (prefix + 31) / 32, unit = blockIdx.x * 2 + (warp >> 1), side = warp & 1;
    const uint32_t first = unit * 32 + side * 16 + 2 * j;     // of the lane's keys
    const bool own = unit == units, there = unit <= units;
    const uint32_t tile = there && !own ? unit * 4 + side * 2 : 0;
    const char* from = (own ? own_key : key) + ((static_cast<uint64_t>(own ? side : tile) * kSteps) << 8) + (lane << 3);
    const char* from_scale = own_key + kOwnKeyScales + side * (kSteps * 32) + (j << 3);
    const StepsIn steps(shared);
    char* const out = weights + static_cast<uint64_t>(head) * weights_bytes(units);
    char* const table = out + (units + 1) * kStepBytes;
    if (tid == 0) { barrier_init(landed, 1); barrier_init_fence(); }
    uint32_t b[2][kSteps][2];
    float ks[2][1][2], vs[2][2], own_scale[1][kSteps][2];
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        if (!own)
#pragma unroll
            for (int i = 0; i < kSteps; ++i) hint.load(b[t][i], from, (t * kSteps + i) * 256);
        const uint32_t k = there && !own ? first + 8 * t : 2 * j;
        const float2 x = load<float2>(key_scale + k), y = load<float2>(value_scale + k);
        ks[t][0][0] = x.x; ks[t][0][1] = x.y; vs[t][0] = y.x; vs[t][1] = y.y;
    }
    FUSED_KEEP_ABOVE([&] {
        uint64_t x = as_word(out) ^ as_word(table) ^ as_word(from) ^ as_word(from_scale) ^ steps.seen() ^ first;
#pragma unroll
        for (int i = 0; i < 2 * kSteps; ++i) x ^= b[i / kSteps][i % kSteps][0] ^ b[i / kSteps][i % kSteps][1];
#pragma unroll
        for (int i = 0; i < 4; ++i) x ^= bits(ks[i / 2][0][i % 2]) ^ bits(vs[i / 2][i % 2]);
        return x;
    }());
    wait_for_predecessor();
    if (tid == 0) {
        barrier_expect(landed, kQueryBytes);
        copy_in(shared, query + head * kQueryBytes, kQueryBytes, landed);
    }
    if (own)
#pragma unroll
        for (int i = 0; i < kSteps; ++i) {                     // a warp for eight of them
            uint32_t x[2];
            load_written(b[0][i], from + i * 256);
            load_written(x, from_scale + i * 32);
            own_scale[0][i][0] = as_float(x[0]); own_scale[0][i][1] = as_float(x[1]);
        }
    block_barrier();
    barrier_wait(landed, 0);
    float s[2][4], qs[2][kSteps];
    load_shared_floats(qs[0], shared + kQueryScales + q * (kSteps * 4));
    load_shared_floats(qs[1], shared + kQueryScales + (8 + (q & 1)) * (kSteps * 4));
    if (own) score_keys<true, 1>(s, steps, qs, b, own_scale); else score_keys<false, 2>(s, steps, qs, b, ks);
    const uint32_t limit = own ? ROWS : prefix, base = own ? 8 * side + 2 * j : first;
    float total[2] = {0.f, 0.f}, most[2] = {0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 8; ++i) {                             // tile, row, column
        float& x = s[i >> 2][i & 3];
        const int h = (i >> 1) & 1;
        x = there && !(own && i > 3) && base + 8 * (i >> 2) + (i & 1) < limit ? exp2_approx(fminf(x * scale, 100.f)) : 0.f;
        total[h] = total[h] + x;
        if (!own) x = x * vs[i >> 2][i & 1];
        most[h] = fmaxf(most[h], x);
    }
    const uint32_t meet = shared + MEET_AT + (warp * 16 + q) * 8, other = shared + MEET_AT + ((warp ^ 1) * 16 + q) * 8;
    FUSED_FOR_HALVES(h) {
#pragma unroll
        for (int o = 1; o < 4; o *= 2) {
            total[h] = total[h] + lane_xor(total[h], o);
            most[h] = fmaxf(most[h], lane_xor(most[h], o));
        }
        if (j == 0) store_shared2(meet + 64 * h, {total[h], most[h]});
    }
    block_barrier();
    FUSED_FOR_HALVES(h) {
        const uint32_t row = q + 8 * h;
        const bool ok = there && row < uint32_t(ROWS);
        const float2 o = load_shared2(other + 64 * h);
        const float largest = fmaxf(fmaxf(most[h], o.y), 1e-30f), inverse = 255.f * rcp_approx(largest);
        char *const line = table + row * (2 * unit_pitch(units) * 4) + unit * 4, *const step = out + unit * kStepBytes;
        if (own) {
            store_if(ok, step + step_place(row, j, side), to_bf16(s[0][2 * h], s[0][2 * h + 1]));
        } else {
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const uint32_t x = bits(fmaf(s[t][2 * h], inverse, kRound)) & 255u;
                const uint32_t y = bits(fmaf(s[t][2 * h + 1], inverse, kRound)) & 255u;
                store_if(ok, step + step_place(row, 2 * t + (j >> 1), side) + ((j & 1) << 1), uint16_t(x | y << 8));
            }
        }
        store_if(ok && j == 0 && side == 0, line, bits(largest * (1.f / 255.f)));
        store_if(ok && j == 0 && side == 0, line + unit_pitch(units) * 4, bits(total[h] + o.x));
    }
}

// The values' sum with those weights over the rows' sums: 32 columns of a head, a warp eight, as the output projection's operand.
// A kernel for every number of units there is, so that no step has to ask whether it exists.
template <int UNITS>
struct ValuesLayout {
    static constexpr int WEIGHTS = weights_bytes(UNITS), TABLE_AT = (UNITS + 1) * kStepBytes, PITCH = unit_pitch(UNITS);
    static constexpr int LANDED_AT = WEIGHTS, SUMS_AT = LANDED_AT + 16, SPACING = 32 * 4 + 16;
    static constexpr int SHARED_BYTES = SUMS_AT + 16 * SPACING;
};
template <int UNITS>
FUSED_FN void attention_values(char* memory, const char* value, const char* own_value, const char* weights, char* output) {
    using L = ValuesLayout<UNITS>;
    using Reader = AttentionOutput;
    let_successor_start();
    const CacheHint<Cached::kStays> hint;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, q = lane >> 2, j = lane & 3, head = blockIdx.y;
    const uint32_t shared = shared_address(memory), landed = shared + L::LANDED_AT, tile = blockIdx.x * 4 + warp;
    const char* from = value + ((static_cast<uint64_t>(tile) * UNITS) << 8) + (lane << 3);
    const char* from_own = own_value + (tile << 8) + (lane << 3);
    const char* from_weights = weights + static_cast<uint64_t>(head) * L::WEIGHTS;
    const StepsIn steps(shared);
    uint32_t b[UNITS][2];
    if (tid == 0) { barrier_init(landed, 1); barrier_init_fence(); }
#pragma unroll
    for (int i = 0; i < UNITS; ++i) hint.load(b[i], from, i * 256);
    const bool mine = tid < ROWS * 8;
    const Quad piece{mine ? tid >> 3 : 0, head * HEAD + blockIdx.x * 32 + (tid & 7) * 4, mine};
    const Place place = InSteps<Reader::PARTS, Reader::UNIT_ROWS>{output, QUERIES / 256}(piece.row, piece.col >> 4);
    constexpr int LINE = 2 * L::PITCH * 4;                    // of the table: a row's scales, then its sums
    const uint32_t scales = shared + L::TABLE_AT + q * LINE, scales8 = shared + L::TABLE_AT + (8 + (q & 1)) * LINE;
    const uint32_t totals = shared + L::TABLE_AT + piece.row * LINE + L::PITCH * 4;
    const uint32_t sums_to = shared + L::SUMS_AT + q * L::SPACING + (warp * 8 + 2 * j) * 4;
    const uint32_t sums = shared + L::SUMS_AT + piece.row * L::SPACING + (tid & 7) * 16;
    FUSED_KEEP_ABOVE([&] {
        uint64_t x = place.seen() ^ as_word(from_own) ^ as_word(from_weights) ^ steps.seen();
        x ^= sums_to ^ sums ^ scales ^ scales8 ^ totals;
#pragma unroll
        for (int i = 0; i < UNITS; ++i) x ^= b[i][0] ^ b[i][1];
        return x;
    }());
    wait_for_predecessor();
    if (tid == 0) {
        barrier_expect(landed, L::WEIGHTS);
        copy_in(shared, from_weights, L::WEIGHTS, landed);
    }
    uint32_t own[2], sum[UNITS][4], a_own[4];
    load_written(own, from_own);
    block_barrier();
    barrier_wait(landed, 0);
    float s[4] = {0.f, 0.f, 0.f, 0.f}, w[2][L::PITCH], t[L::PITCH];
#pragma unroll
    for (int i = 0; i < UNITS; ++i) {
        uint32_t a[4];
        steps.load(a, i);
        mma_uint8_int8_from(kRoundBits, sum[i], a, b[i]);
    }
    load_shared_floats(w[0], scales);
    load_shared_floats(w[1], scales8);
    steps.load(a_own, UNITS);
    mma_bf16(s, a_own, own);
#pragma unroll
    for (int i = 0; i < 4 * UNITS; ++i) s[i % 4] = fmaf(as_float(sum[i / 4][i % 4]) - kRound, w[i % 4 / 2][i / 4], s[i % 4]);
    FUSED_FOR_HALVES(h) store_shared2(sums_to + 8 * h * L::SPACING, {s[2 * h], s[2 * h + 1]});
    load_shared_floats(t, totals);
    float total = 0.f;
#pragma unroll
    for (int i = 0; i <= UNITS; ++i) total = total + t[i];
    const float inverse = kOperandGain * rcp_approx(total);
    block_barrier();
    const float4 x = load_shared4(sums);
    store_nvfp4<Reader::COPIES, Reader::SPACING>({x.x * inverse, x.y * inverse, x.z * inverse, x.w * inverse}, piece, place);
}
#define EXPERT_ATTENTION_VALUES(UNITS)                                                                                        \
    FUSED_KERNEL_ALONE(expert_attention_values_##UNITS, 128,                                                                  \
                 const char* value, const char* own_value, const char* weights, char* output) {                               \
        static __shared__ __align__(128) char memory[ValuesLayout<UNITS>::SHARED_BYTES];                                      \
        attention_values<UNITS>(memory, value, own_value, weights, output);                                                   \
    }
EXPERT_ATTENTION_VALUES(17)
EXPERT_ATTENTION_VALUES(18)
EXPERT_ATTENTION_VALUES(19)
EXPERT_ATTENTION_VALUES(20)
EXPERT_ATTENTION_VALUES(21)
EXPERT_ATTENTION_VALUES(22)
EXPERT_ATTENTION_VALUES(23)

FUSED_KERNEL(expert_attention_output, Nvfp4Product<AttentionOutput>::THREADS,
             const char* weight, const char* weight_scales, const char* input, const float* gain, char* residual,
             const float* output_scale, char* output, char* output_stats, char* clear_stats) {
    static __shared__ __align__(128) char memory[Nvfp4Product<AttentionOutput>::SHARED_BYTES];
    add_to_residual<AttentionOutput, GateUp>(memory, weight, weight_scales, input, gain, residual, output_scale, output,
                                             output_stats, clear_stats);
}

// ── FFN ─────────────────────────────────────────────────────────────────
// Gate and up side by side, eight columns of each in turn: GELU(gate) x up. A thread has four columns of both.
FUSED_KERNEL(expert_ffn_up, Nvfp4Product<GateUp>::THREADS,
             const char* weight, const char* weight_scales, const char* input, float alpha, const char* input_stats, float eps,
             const float* norm_shift, char* output) {
    using P = Nvfp4Product<GateUp>;
    constexpr int ACROSS = GateUp::TILE_N / 8, BUSY = (ROWS * ACROSS + 31) / 32 * 32;
    static_assert(ROWS * ACROSS <= P::THREADS, "four columns a thread");
    static __shared__ __align__(128) char memory[P::SHARED_BYTES];
    begin<GateUp>();
    P p(memory, weight, weight_scales, input, nullptr);
    const bool ok = p.tid < uint32_t(ROWS * ACROSS);
    const uint32_t row = ok ? p.tid / ACROSS : 0, c = p.tid % ACROSS * 4, gate_col = 2 * (c & ~7u) + (c & 7);
    const Quad at{row, p.col0 / 2 + c, ok};
    const Place place = InSteps<Down::PARTS, Down::UNIT_ROWS>{output, FFN / 256}(at.row, at.col >> 4);
    const float4 bg = load<float4>(norm_shift + p.col0 + gate_col), bu = load<float4>(norm_shift + p.col0 + gate_col + 8);
    const char* stats = input_stats + row * kStatsStride + 8;
    const uint32_t gate_at = p.sums_at(0, row, gate_col), up_at = gate_at + 32;
    p.load_weights();
    FUSED_KEEP_ABOVE(p.seen() ^ place.seen() ^ word(bg) ^ word(bu) ^ as_word(stats) ^ gate_at ^ up_at);
    static_assert(GateUp::SUCCESSOR == Successor::kBehindTheLoads, "here");
    let_successor_start();
    wait_for_predecessor();
    p.send();
    const long long squares = load<long long>(stats);
    p.multiply();
    if (p.tid >= uint32_t(BUSY)) return;                      // as in run_layer
    const float s = alpha * row_rms_scale(squares, eps);
    float g[4], u[4];
    p.sums(g, gate_at);
    p.sums(u, up_at);
    store_nvfp4<Down::COPIES, Down::SPACING>({gelu(fmaf(g[0], s, bg.x)) * fmaf(u[0], s, bu.x) * kOperandGain,
                                              gelu(fmaf(g[1], s, bg.y)) * fmaf(u[1], s, bu.y) * kOperandGain,
                                              gelu(fmaf(g[2], s, bg.z)) * fmaf(u[2], s, bu.z) * kOperandGain,
                                              gelu(fmaf(g[3], s, bg.w)) * fmaf(u[3], s, bu.w) * kOperandGain}, at, place);
}
FUSED_KERNEL(expert_ffn_down, Nvfp4Product<Down>::THREADS,
             const char* weight, const char* weight_scales, const char* input, const float* gain, char* residual,
             const float* output_scale, char* output, char* output_stats, char* clear_stats) {
    static __shared__ __align__(128) char memory[Nvfp4Product<Down>::SHARED_BYTES];
    add_to_residual<Down, Qkv>(memory, weight, weight_scales, input, gain, residual, output_scale, output, output_stats,
                               clear_stats);
}
// Behind the last layer: its reader takes BF16.
FUSED_KERNEL(expert_ffn_down_last, Nvfp4Product<Down>::THREADS,
             const char* weight, const char* weight_scales, const char* input, const float* gain, char* residual,
             const float* output_scale, char* output, char* output_stats, char* clear_stats) {
    static __shared__ __align__(128) char memory[Nvfp4Product<Down>::SHARED_BYTES];
    add_to_residual<Down, Decode>(memory, weight, weight_scales, input, gain, residual, output_scale, output, output_stats,
                                  clear_stats);
}

// ── Between two denoising steps ─────────────────────────────────────────
FUSED_KERNEL(expert_decode, Bf16Product<Decode>::THREADS,
             const char* weight, const char* input, const float* bias, const char* input_stats, float eps, char* x, float dt) {
    static __shared__ __align__(16) char memory[Bf16Product<Decode>::SHARED_BYTES];
    begin<Decode>();
    Bf16Product<Decode> p(memory, weight, input, ROWS);
    run_layer(p, EulerStep{bias, x, dt, input_stats, eps});
}
// The first operand of a step: residual = W x + b, in FP32. weight [4 columns][32 of K]. A block: half a row.
FUSED_KERNEL(expert_encode, 128,
             const float4* weight, const float4* bias, const char* x, char* residual, const float* output_scale, char* output,
             char* output_stats, char* clear_stats) {
    const uint32_t quad = blockIdx.x * 128 + threadIdx.x;
    const Quad at{blockIdx.y, quad * 4, true};
    HandOn<Qkv> next{output_scale, output_stats, output};
    next.before(at);
    float4 w[VALUES], v[VALUES / 4], b = bias[quad];
#pragma unroll
    for (int k = 0; k < VALUES; ++k) w[k] = weight[quad * VALUES + k];
    char* place = residual_place(residual, at);
    FUSED_KEEP_ABOVE([&] {
        uint64_t s = next.seen() ^ word(b) ^ as_word(place);
#pragma unroll
        for (int k = 0; k < VALUES; ++k) s ^= word(w[k]);
        return s;
    }());
    wait_for_predecessor();
    let_successor_start();
    if (blockIdx.y == 0) clear_sums_of_rows(clear_stats);
#pragma unroll
    for (int k = 0; k < VALUES / 4; ++k) v[k] = load<float4>(x + at.row * (VALUES * 4), k * 16);
#pragma unroll
    for (int k = 0; k < VALUES; ++k) {
        const float4 u = v[k / 4];
        const float z = k % 4 == 0 ? u.x : k % 4 == 1 ? u.y : k % 4 == 2 ? u.z : u.w;
        b = {fmaf(z, w[k].x, b.x), fmaf(z, w[k].y, b.y), fmaf(z, w[k].z, b.z), fmaf(z, w[k].w, b.w)};
    }
    next.work_out(b);
    store_if(true, place, b);
    next.put(at);
    next.count(at);
}
FUSED_KERNEL(expert_start, 256, const float* noise, float* x) {
    let_successor_start();
    wait_for_predecessor();
    for (uint32_t i = threadIdx.x; i < uint32_t(ROWS * VALUES); i += 256) x[i] = noise[i];
}

}  // namespace action
}  // namespace pi05
}  // namespace fused
}  // namespace flash_rt
