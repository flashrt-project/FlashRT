// The layers of an action transformer of a few dozen rows: a product with all that happens to its output before the next one.
// Norms are applied behind the product that reads them (row_norm); norm_c1 = alpha W w and norm_c2 = alpha W t + b.
//
// At this size a kernel is as long as its round trips to memory, so what a layer needs is asked for as early as it exists:
// constants in front of the wait, with the weights; what the kernel in front has written right behind the wait, while the
// operand is on its way. A layer is a struct with these steps for a piece (four columns of a row; a thread has several):
//   before(piece)      loads constants and works out addresses
//   seen()             a word made of them (FUSED_KEEP_ABOVE)
//   behind(piece)      loads what changes
//   finish(piece, v)   takes the four sums; or, for the pieces side by side, work_out(piece, v), put(piece) and count(piece)
#pragma once
#include "groot_n17_fused_bf16_product.cuh"
#include "groot_n17_fused_nvfp4_product.cuh"

namespace flash_rt {
namespace groot_n17_fused {

// Whether a layer normalizes the product's rows (SharedNorm norm), and whether it finishes in steps
template <class Layer> FUSED_FN constexpr bool normalizes(decltype(Layer::norm.at)) { return true; }
template <class Layer> FUSED_FN constexpr bool normalizes(...) { return false; }
template <class Layer> FUSED_FN constexpr bool in_steps(decltype(&Layer::work_out)) { return true; }
template <class Layer> FUSED_FN constexpr bool in_steps(...) { return false; }

// also_behind(): behind the wait. ahead(): in front of it, when the weights have been asked for.
template <class Product, class Layer, class Also = Nothing, class Ahead = Nothing>
FUSED_FN void run_layer(Product& product, const Layer& common, const Also& also_behind = Also(), const Ahead& ahead = Ahead()) {
    constexpr bool kNorm = normalizes<Layer>(0);
    Layer layer[Product::QUADS];
    Quad piece[Product::QUADS];
    uint32_t sums[Product::QUADS];
#pragma unroll
    for (int i = 0; i < Product::QUADS; ++i) {
        layer[i] = common; piece[i] = product.piece(i); sums[i] = product.sums_of(piece[i]);
        layer[i].before(piece[i]);
        if constexpr (kNorm) layer[i].norm.at = product.shared + Product::NORMS_AT + (piece[i].row - product.row0) * 8;
    }
    // The rows' norms: a thread works out one, which is in shared memory before the barrier the sums meet at.
    const char* row_stats = nullptr;
    uint32_t norm_row = 0;
    if constexpr (kNorm) {
        norm_row = product.tid - Product::S::NORMS_WARP * 32u;
        row_stats = common.norm.stats + static_cast<uint64_t>(product.row0 + norm_row) * kStatsStride;
    }
    product.load_weights();
    ahead();
    FUSED_KEEP_ABOVE([&] {
        uint64_t x = product.seen() ^ as_word(row_stats);
#pragma unroll
        for (int i = 0; i < Product::QUADS; ++i) x ^= sums[i] ^ layer[i].seen();
        return x;
    }());
    wait_for_predecessor();
    product.send();
    also_behind();
#pragma unroll
    for (int i = 0; i < Product::QUADS; ++i) layer[i].behind(piece[i]);
    if constexpr (kNorm) {
        const bool mine = norm_row < uint32_t(Product::TILE_ROWS) && product.row0 + norm_row < uint32_t(Product::S::ROWS);
        longlong2 row_sums = {0, 0};
        if (mine) row_sums = load<longlong2>(row_stats);
        product.multiply([&] {
            if (!mine) return;
            const RowNorm n = row_norm(row_moments(row_sums, Product::S::K), common.norm.eps);
            store_shared2(product.shared + Product::NORMS_AT + norm_row * 8, {n.mean, n.scale});
        });
    } else product.multiply();
    if constexpr (in_steps<Layer>(0)) {
        float v[Product::QUADS][4];
#pragma unroll
        for (int i = 0; i < Product::QUADS; ++i) product.sums(v[i], sums[i]);
#pragma unroll
        for (int i = 0; i < Product::QUADS; ++i) layer[i].work_out(piece[i], v[i]);
#pragma unroll
        for (int i = 0; i < Product::QUADS; ++i) layer[i].put(piece[i]);
#pragma unroll
        for (int i = 0; i < Product::QUADS; ++i) layer[i].count(piece[i]);
    } else {
#pragma unroll
        for (int i = 0; i < Product::QUADS; ++i) {
            float v[4];
            product.sums(v, sums[i]);
            layer[i].finish(piece[i], v);
        }
    }
}
FUSED_FN uint32_t word(const uint2& x) { return x.x ^ x.y; }
FUSED_FN uint32_t word(const float4& x) { return bits(x.x) ^ bits(x.y) ^ bits(x.z) ^ bits(x.w); }

// The scales of a product's two operands. They are asked for in front of the weights and multiplied where the product is
// used: a value in use in front of the weights would hold them up until it has arrived.
struct Gain {
    float input, weight;
    FUSED_FN Gain() {}
    FUSED_FN Gain(const float* input_gs, const float* weight_gs)
        : input(load<float>(input_gs)), weight(load<float>(weight_gs)) {}
    FUSED_FN uint32_t seen() const { return bits(input) ^ bits(weight); }
    FUSED_FN operator float() const { return input * weight; }
};

// ── Parts of layers ─────────────────────────────────────────────────────
struct DeferredNorm {
    const char* stats; float eps; const float *c1, *c2;
    float4 a, b; longlong2 row_sums; const char* from;
    FUSED_FN void before(const Quad& at) {
        from = stats + at.row * kStatsStride;
        a = load<float4>(c1 + at.col); b = load<float4>(c2 + at.col);
    }
    FUSED_FN uint64_t seen() const { return as_word(from) ^ word(a) ^ word(b); }
    FUSED_FN void behind(const Quad&) { row_sums = load<longlong2>(from); }
    FUSED_FN void apply(float (&v)[4], float alpha, int width) const {
        apply(v, alpha, row_norm(row_moments(row_sums, width), eps));
    }
    FUSED_FN void apply(float (&v)[4], float alpha, const RowNorm& norm) const {
        const float scale = alpha * norm.scale;
        v[0] = fmaf(v[0], scale, fmaf(-norm.mean, a.x, b.x)); v[1] = fmaf(v[1], scale, fmaf(-norm.mean, a.y, b.y));
        v[2] = fmaf(v[2], scale, fmaf(-norm.mean, a.z, b.z)); v[3] = fmaf(v[3], scale, fmaf(-norm.mean, a.w, b.w));
    }
};
// The same behind an NVFP4 product, where one thread works a row's norm out (run_layer): to turn a 64-bit whole number into a
// float holds a quarter of the multiprocessor for 64 cycles.
struct SharedNorm : DeferredNorm {
    uint32_t at;                                              // the row's norm in shared memory
    FUSED_FN SharedNorm() {}
    FUSED_FN SharedNorm(const char* stats_, float eps_, const float* c1_, const float* c2_) : at(0) {
        stats = stats_; eps = eps_; c1 = c1_; c2 = c2_;
    }
    FUSED_FN uint64_t seen() const { return DeferredNorm::seen() ^ at; }
    FUSED_FN void apply(float (&v)[4], float alpha) const {
        const float2 n = load_shared2(at);
        DeferredNorm::apply(v, alpha, RowNorm{n.x, n.y});
    }
};
struct Bf16Bias {                                             // v alpha + bias, rounded to BF16 after each step
    const char* values;
    uint2 b;
    FUSED_FN void before(const Quad& at) { b = load<uint2>(values, static_cast<uint64_t>(at.col) * 2); }
    FUSED_FN uint64_t seen() const { return word(b); }
    FUSED_FN void add(float (&v)[4], float alpha) const {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const float2 x = from_bf16(to_bf16(v[2 * e] * alpha, v[2 * e + 1] * alpha)), y = from_bf16(e ? b.y : b.x);
            const float2 s = from_bf16(to_bf16(x.x + y.x, x.y + y.y));
            v[2 * e] = s.x; v[2 * e + 1] = s.y;
        }
    }
};
template <class T> FUSED_FN T* bf16_place(T* matrix, uint32_t width, const Quad& at) {
    return matrix + (static_cast<uint64_t>(at.row) * width + at.col) * 2;
}
FUSED_FN uint2 to_bf16(const float (&v)[4]) { return {to_bf16(v[0], v[1]), to_bf16(v[2], v[3])}; }

// What a layer hands on when it has changed the residual: the operand of the next product (residual x norm weight, as it is
// before the norm) in COPIES copies, and the sums of each row for that product's norm.
// PAIRED: the lanes of 32 consecutive columns lie in one half of a warp, and add to the row's sums together. They are whole
// numbers: the result is the same, and half as many additions queue at a row's counter.
template <int COPIES, bool PAIRED, class To>
struct HandOn {
    const char* norm_scale;                                   // [width] BF16: the norm's weight is 1 + this
    char* stats; To to;
    uint2 w; Place place; char* counters;
    uint32_t codes, scale; long long n1, n2;
    FUSED_FN void before(const Quad& at) {
        counters = stats + at.row * kStatsStride;
        if (COPIES == 0) return;
        w = load<uint2>(norm_scale, static_cast<uint64_t>(at.col) * 2); place = to(at.row, at.col >> 4);
    }
    FUSED_FN uint64_t seen() const { return as_word(counters) ^ (COPIES > 0 ? place.seen() ^ word(w) : 0); }
    FUSED_FN void work_out(const Quad& at, const uint2& residual) {
        const float2 a = from_bf16(residual.x), b = from_bf16(residual.y);
        const float x[4] = {a.x, a.y, b.x, b.y};
        if constexpr (COPIES > 0) {
            const float2 u = from_bf16(w.x), v = from_bf16(w.y);
            const float y[4] = {x[0] * (u.x + 1.f), x[1] * (u.y + 1.f), x[2] * (v.x + 1.f), x[3] * (v.y + 1.f)};
            const BlockScale s(largest_magnitude(y));
            codes = s.codes(y[0], y[1], y[2], y[3]); scale = s.code;
        }
        float s = (x[0] + x[1]) + (x[2] + x[3]);
        float s2 = fmaf(x[3], x[3], fmaf(x[2], x[2], fmaf(x[1], x[1], x[0] * x[0])));
#pragma unroll
        for (int o = 1; o < 4; o *= 2) { s = s + lane_xor(s, o); s2 = s2 + lane_xor(s2, o); }
        n1 = round_to_int64(s * kFixed); n2 = round_to_int64(s2 * kFixed);
        if (PAIRED) { n1 += __shfl_xor_sync(0xffffffffu, n1, 4); n2 += __shfl_xor_sync(0xffffffffu, n2, 4); }
    }
    FUSED_FN void put(const Quad& at) const { if constexpr (COPIES > 0) put_nvfp4<COPIES>(codes, scale, at, place); }
    FUSED_FN void count(const Quad& at) const {
        const bool mine = at.ok && (at.col & (PAIRED ? 31 : 15)) == 0;
        add_to_counter_if(mine, counters, n1); add_to_counter_if(mine, counters + 8, n2);
    }
};
FUSED_FN void clear_rows(char* stats, int rows) {             // by one block
    if (threadIdx.x < uint32_t(rows)) clear_row_sums(stats, threadIdx.x);
}

// ── Layers behind an NVFP4 product ──────────────────────────────────────
template <int WIDTH>
struct NormedProjection {                                     // to BF16, times a factor
    Gain alpha; float factor; char* output; uint32_t out_features; SharedNorm norm;
    char* place;
    FUSED_FN void before(const Quad& at) {
        place = bf16_place(output, out_features, at);
        norm.before(at);
    }
    FUSED_FN uint64_t seen() const { return norm.seen() ^ as_word(place) ^ alpha.seen() ^ bits(factor); }
    FUSED_FN void behind(const Quad&) {}
    FUSED_FN void finish(const Quad& at, float (&v)[4]) const {
        norm.apply(v, alpha);
        store_if(at.ok, place, to_bf16({v[0] * factor, v[1] * factor, v[2] * factor, v[3] * factor}));
    }
};
struct Projection {                                           // with a bias
    Gain alpha; float factor; char* output; uint32_t out_features; const char* bias;
    uint2 b; char* place;
    FUSED_FN void before(const Quad& at) {
        b = load<uint2>(bias, static_cast<uint64_t>(at.col) * 2); place = bf16_place(output, out_features, at);
    }
    FUSED_FN uint64_t seen() const { return as_word(place) ^ word(b) ^ alpha.seen() ^ bits(factor); }
    FUSED_FN void behind(const Quad&) {}
    FUSED_FN void finish(const Quad& at, float (&v)[4]) const {
        const float2 x = from_bf16(b.x), y = from_bf16(b.y);
        const float gain = alpha;
        store_if(at.ok, place, to_bf16({fmaf(v[0], gain, x.x) * factor, fmaf(v[1], gain, x.y) * factor,
                    fmaf(v[2], gain, y.x) * factor, fmaf(v[3], gain, y.y) * factor}));
    }
};
template <int WIDTH, class To>
struct NormedGelu {                                           // to the operand of the next product
    Gain alpha; To to; SharedNorm norm;
    Place place;
    FUSED_FN void before(const Quad& at) {
        place = to(at.row, at.col >> 4);
        norm.before(at);
    }
    FUSED_FN uint64_t seen() const { return norm.seen() ^ place.seen() ^ alpha.seen(); }
    FUSED_FN void behind(const Quad&) {}
    FUSED_FN void finish(const Quad& at, float (&v)[4]) const {
        norm.apply(v, alpha);
        const float2 a = from_bf16(to_bf16(v[0], v[1])), b = from_bf16(to_bf16(v[2], v[3]));
        store_nvfp4<1>({gelu(a.x), gelu(a.y), gelu(b.x), gelu(b.y)}, at, place);
    }
};
template <int WIDTH, class Next>
struct AddToResidual {
    Gain alpha; char* residual; Bf16Bias bias; Next next;
    uint2 r, sum; char* place;
    FUSED_FN void before(const Quad& at) {
        place = bf16_place(residual, WIDTH, at);
        bias.before(at); next.before(at);
    }
    FUSED_FN uint64_t seen() const { return as_word(place) ^ alpha.seen() ^ bias.seen() ^ next.seen(); }
    FUSED_FN void behind(const Quad&) { r = load<uint2>(place); }
    FUSED_FN void work_out(const Quad& at, float (&v)[4]) {
        bias.add(v, alpha);
        const float2 a = from_bf16(r.x), b = from_bf16(r.y);
        sum = {to_bf16(a.x + v[0], a.y + v[1]), to_bf16(b.x + v[2], b.y + v[3])};
        next.work_out(at, sum);
    }
    FUSED_FN void put(const Quad& at) const { store_if(at.ok, place, sum); next.put(at); }
    FUSED_FN void count(const Quad& at) const { next.count(at); }
};

// ── Attention ───────────────────────────────────────────────────────────
// Softmax attention of 16 query rows of a head of 48 over KEYS keys, by four warps with a quarter of the keys each. The rows'
// largest score and the warps' sums meet in shared memory. Keys and values: BF16 rows kRowSpacing apart.
constexpr int kActionHead = 48, kRowSpacing = kActionHead * 2 + 16;

template <int KEYS>
struct SplitAttention {
    static constexpr int MINE = KEYS / 4, PIECES = MINE / 8, HEAD = kActionHead;
    static constexpr int SUMS_SPACING = HEAD + 8;             // floats: the rows a warp stores at once lie in different banks
    struct Shared {
        alignas(16) char keys[KEYS * kRowSpacing];
        alignas(16) char values[KEYS * kRowSpacing];
        alignas(16) float largest[4][16], total[4][16], sums[4][16][SUMS_SPACING];
    };
    static constexpr int BLOCKS = HEAD / 16;                  // of 16 columns; a thread takes one of a row at the end
    uint32_t query[HEAD / 16][4];                             // the lane's part of the queries, scaled (log2(e) included)
    uint32_t warp, q, j, keys_at, values_at, largest_at, total_at, sums_at, row, block;
    Place place; bool mine;

    // Output: the operand of the next product, columns head * 48 on, rows row0 on (of `rows`).
    template <class To>
    FUSED_FN SplitAttention(Shared& shared, uint32_t head, uint32_t row0, uint32_t rows, const To& to) {
        const uint32_t tid = threadIdx.x, lane = tid & 31;
        warp = tid >> 5; q = lane >> 2; j = lane & 3;
        keys_at = shared_address(shared.keys) + (warp * MINE + q) * kRowSpacing + j * 4;
        values_at = shared_address(shared.values) + (warp * MINE + (lane & 15)) * kRowSpacing;
        largest_at = shared_address(shared.largest); total_at = shared_address(shared.total);
        sums_at = shared_address(shared.sums);
        row = tid < 16 * BLOCKS ? tid / BLOCKS : 0; block = tid % BLOCKS;
        mine = tid < 16 * BLOCKS && row0 + row < rows; place = to(row0 + row, head * BLOCKS + block);
    }
    FUSED_FN uint64_t seen() const { return place.seen() ^ keys_at ^ values_at ^ row ^ block ^ uint32_t(mine); }
    // Behind a block barrier. Rows of keys from `keys` on do not take part.
    template <int COPIES>
    FUSED_FN void run(uint32_t keys) const {
        float score[PIECES][4], out[HEAD / 8][4], total[2];
#pragma unroll
        for (int i = 0; i < PIECES * 4; ++i) score[i / 4][i % 4] = 0.f;
#pragma unroll
        for (int i = 0; i < HEAD / 8 * 4; ++i) out[i / 4][i % 4] = 0.f;
#pragma unroll
        for (int n = 0; n < PIECES; ++n)
#pragma unroll
            for (int d = 0; d < HEAD / 16; ++d) {
                const uint32_t at = keys_at + n * 8 * kRowSpacing + d * 32;
                const uint32_t b[2] = {load_shared_word(at), load_shared_word(at + 16)};
                mma_bf16(score[n], query[d], b);
            }
        FUSED_FOR_HALVES(h) {
            float m = 0.f;
#pragma unroll
            for (int i = 0; i < 2 * PIECES; ++i) {
                float& s = score[i / 2][2 * h + i % 2];
                if (!(warp * MINE + (j << 1) + 8 * (i / 2) + i % 2 < keys)) s = -__builtin_huge_valf();
                m = i ? fmaxf(m, s) : s;
            }
            m = fmaxf(m, lane_xor(m, 1)); m = fmaxf(m, lane_xor(m, 2));
            if (j == 0) store_shared(largest_at + (warp * 16 + q + 8 * h) * 4, m);
        }
        block_barrier();
        uint32_t weights[PIECES][2];
        FUSED_FOR_HALVES(h) {
            float m = load_shared(largest_at + (q + 8 * h) * 4), l = 0.f;
#pragma unroll
            for (int w = 1; w < 4; ++w) m = fmaxf(m, load_shared(largest_at + (w * 16 + q + 8 * h) * 4));
#pragma unroll
            for (int n = 0; n < PIECES; ++n) {
                const float a = exp2_approx(score[n][2 * h] - m), b = exp2_approx(score[n][2 * h + 1] - m);
                l = l + a; l = l + b; weights[n][h] = to_bf16(a, b);
            }
            l = l + lane_xor(l, 1); l = l + lane_xor(l, 2); total[h] = l;
        }
#pragma unroll
        for (int k = 0; k < PIECES / 2; ++k) {
            const uint32_t a[4] = {weights[2 * k][0], weights[2 * k][1], weights[2 * k + 1][0], weights[2 * k + 1][1]};
#pragma unroll
            for (int d = 0; d < HEAD / 8; ++d) {
                uint32_t b[2];
                load_two_matrices_transposed(b, values_at + k * 16 * kRowSpacing + d * 16);
                mma_bf16(out[d], a, b);
            }
        }
        FUSED_FOR_HALVES(h) {
            if (j == 0) store_shared(total_at + (warp * 16 + q + 8 * h) * 4, total[h]);
#pragma unroll
            for (int d = 0; d < HEAD / 8; ++d)
                store_shared2(sums_at + ((warp * 16 + q + 8 * h) * SUMS_SPACING + (j << 1) + d * 8) * 4,
                              {out[d][2 * h], out[d][2 * h + 1]});
        }
        block_barrier();
        // A thread to 16 columns of a row
        float l = 0.f, x[16];
#pragma unroll
        for (int w = 0; w < 4; ++w) l = l + load_shared(total_at + (w * 16 + row) * 4);
        const float inverse = rcp_approx(l);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float4 y = load_shared4(sums_at + ((w * 16 + row) * SUMS_SPACING + block * 16 + i * 4) * 4);
                s[0] = s[0] + y.x; s[1] = s[1] + y.y; s[2] = s[2] + y.z; s[3] = s[3] + y.w;
            }
            const float2 a = from_bf16(to_bf16(s[0] * inverse, s[1] * inverse));
            const float2 b = from_bf16(to_bf16(s[2] * inverse, s[3] * inverse));
            x[4 * i] = a.x; x[4 * i + 1] = a.y; x[4 * i + 2] = b.x; x[4 * i + 3] = b.y;
        }
        float m = fabsf(x[0]);
#pragma unroll
        for (int i = 1; i < 16; ++i) m = fmaxf(m, fabsf(x[i]));
        const BlockScale scale(m);
        const uint2 codes = {scale.codes(x[0], x[1], x[2], x[3]) | scale.codes(x[4], x[5], x[6], x[7]) << 16,
                             scale.codes(x[8], x[9], x[10], x[11]) | scale.codes(x[12], x[13], x[14], x[15]) << 16};
#pragma unroll
        for (int i = 0; i < COPIES; ++i) {
            store_if(mine, place.codes + i * kOperandBytes, codes);
            store_byte_if(mine, place.scale + i * kOperandBytes, scale.code);
        }
    }
};

}  // namespace groot_n17_fused
}  // namespace flash_rt
