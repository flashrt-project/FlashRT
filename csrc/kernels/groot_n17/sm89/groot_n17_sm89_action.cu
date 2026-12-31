// GR00T N1.7's action head (1536 wide, 32 heads of 48, FFN 6144) on 41 rows, the state's and 40 actions', for sm_89.
//
// A denoising step's 32 layers are one launch that stays: 96 blocks compute, a multiprocessor each, and those on the others send
// for the weights. The layers take turns: the even ones attend to the backbone's text or image rows, the odd ones to their own.
// Launched one at a time their products and attentions, four or five a layer, would each wait for the last block of the one in
// front, and for the launch.
#include "groot_n17_sm89_action_attention.cuh"
#include "groot_n17_sm89_bf16_product.cuh"

namespace flash_rt {
namespace groot_n17_fused {
namespace sm89 {
namespace action {

constexpr int ACTION_ROWS = 41, HORIZON = 40, WIDTH = 1536, HEADS = 32, FFN = 6144, LAYERS = 32, BLOCKS = 96;
constexpr int ACTION_VALUES = 132, DECODER = 1024, CROSS_VALUES = 8 * 2 * WIDTH;
constexpr float EPS = 1e-5f, EPS_OUT = 1e-6f;           // of the layers' norms, of the one in front of the decoder
using Layer = AttentionSteps<ACTION_ROWS>;

constexpr uint64_t in_lines(uint64_t bytes) { return (bytes + 127) / 128 * 128; }

// The products of a layer: query (even layers) or queries, keys and values (odd ones), attention output, FFN up, FFN down
__host__ FUSED_FN constexpr Product shape(int layer, int step) {
    return step == 0   ? (layer % 2 ? Product{nullptr, nullptr, nullptr, 3 * WIDTH / TILE_N, 1, 4, 0}
                                    : Product{nullptr, nullptr, nullptr, WIDTH / TILE_N, 4, 1, 0})
           : step == 1 ? Product{nullptr, nullptr, nullptr, WIDTH / TILE_N, 4, 1, 0}
           : step == 2 ? Product{nullptr, nullptr, nullptr, FFN / TILE_N, 1, 4, 0}
                       : Product{nullptr, nullptr, nullptr, WIDTH / TILE_N, 4, 4, 0};
}
// Weights: all products in the order of their use, each from a new line of 128 bytes on. at(8): a pair of layers
__host__ FUSED_FN constexpr uint64_t weights_at(int n) {
    uint64_t at = 0; for (int i = 0; i < n; ++i) at += in_lines(shape(i / 4, i % 4).weight_bytes()); return at;
}
constexpr uint64_t PAIR_BYTES = weights_at(8);
static __constant__ const uint32_t WEIGHTS_AT[8] = {weights_at(0), weights_at(1), weights_at(2), weights_at(3),
                                                    weights_at(4), weights_at(5), weights_at(6), weights_at(7)};
constexpr uint32_t WEIGHT_LINES = static_cast<uint32_t>(PAIR_BYTES / 128) * (LAYERS / 2);
// FP32 numbers of a denoising step, for a pair of layers: for each product two arrays as long as it has columns. Behind a norm W w
// and W t + b (groot_n17_sm89_ops.cuh), and in front of one the bias and that norm's w.
static __constant__ const uint32_t CONSTANTS_AT[8] = {0, 2 * WIDTH, 4 * WIDTH, 4 * WIDTH + 2 * FFN, 6 * WIDTH + 2 * FFN, 12 * WIDTH + 2 * FFN,
                                      14 * WIDTH + 2 * FFN, 14 * WIDTH + 4 * FFN};
constexpr uint32_t PAIR_CONSTANTS = 16 * WIDTH + 4 * FFN;

// The memory the steps work in, and the encoder and decoder around them. All zeros in front of the first call.
struct Memory {
    static constexpr uint64_t ROWS = ACTION_ROWS, STATS = in_lines(ROWS * kStatsStride);
    static constexpr uint64_t RESIDUAL = 0, X0 = in_lines(ROWS * WIDTH * 4), X1 = X0 + in_lines(ROWS * WIDTH),
                              ATTENTION = X1 + in_lines(ROWS * WIDTH);
    static constexpr uint64_t MIDDLE = ATTENTION + in_lines(ROWS * WIDTH), X0_SCALES = MIDDLE + in_lines(ROWS * FFN),
                              X1_SCALES = X0_SCALES + in_lines(ROWS * WIDTH / 16);
    static constexpr uint64_t ATTENTION_SCALES = X1_SCALES + in_lines(ROWS * WIDTH / 16),
                              MIDDLE_SCALES = ATTENTION_SCALES + in_lines(ROWS * HEADS * 4);
    static constexpr uint64_t QKV = MIDDLE_SCALES + in_lines(ROWS * FFN / 16), PARTIALS = QKV + in_lines(ROWS * 3 * WIDTH * 2);
    static constexpr uint64_t PARTIAL_BYTES = in_lines(BLOCKS * ROWS * TILE_N * 4), STATISTICS = PARTIALS + 3 * PARTIAL_BYTES,
                              USED = STATISTICS + 3 * STATS;
    static constexpr uint64_t BYTES = USED + 128;
    char* at;
    FUSED_FN char* partials(int which) const { return at + PARTIALS + which * PARTIAL_BYTES; }     // of attention output, FFN down, queries
    FUSED_FN char* stats(int which) const { return at + STATISTICS + which * STATS; }              // in front of attention, FFN, decoder
    FUSED_FN uint32_t* used() const { return reinterpret_cast<uint32_t*>(at + USED); }
};
static_assert(PAIR_BYTES == 28495872 && Memory::BYTES == 4138240 && Layer::BYTES == 100144, "pipeline_rtx_fused_sm89.py has these numbers");

// The n-th product of a step. Every buffer is written LAYERS or LAYERS / 2 times in a step, both even, and its bit starts with 1:
// after a step it is what it was before. X0 gets its first operand from the encoder, the others from the layer in front.
struct Step {
    const char* weight; Memory memory;
    FUSED_FN Product product(uint32_t n) const {
        const uint32_t layer = n / 4, step = n % 4; const char* m = memory.at;
        Product p = shape(layer % 2, step);
        p.weight = weight + static_cast<uint64_t>(layer / 2) * PAIR_BYTES + WEIGHTS_AT[n % 8];
        p.input = m + (step == 0 ? Memory::X0 : step == 1 ? Memory::ATTENTION : step == 2 ? Memory::X1 : Memory::MIDDLE);
        p.input_scale = m + (step == 0   ? Memory::X0_SCALES
                             : step == 1 ? Memory::ATTENTION_SCALES
                             : step == 2 ? Memory::X1_SCALES
                                         : Memory::MIDDLE_SCALES);
        p.bit = (layer + 1) & 1; return p;
    }
};

// first: lines of the weights the steps before have used. sent .. send: the lines to be sent for, from the first step's first on
// (pump). text, image: BF16 keys and values [row][block of layers][keys, values], of layers 0, 4, .. and 2, 6, ..
FUSED_KERNEL(action_step, THREADS,
             const char* weight, const float* constants, const char* text, uint32_t text_rows, const char* image, uint32_t image_rows,
             char* memory, uint32_t first, uint32_t sent, uint32_t send, uint32_t window, uint32_t period) {
    const Memory m{memory}; const Step step{weight, m};
    if (blockIdx.x >= uint32_t(BLOCKS)) { pump(weight, WEIGHT_LINES, m.used(), sent, send, window, BLOCKS, period); return; }
    Layer l; HeldWeights held;
    l.take_residual(memory + Memory::RESIDUAL);
    if (l.tid < 2 * ACTION_ROWS) store_shared_pair(l.before_at(0, 0) + l.tid * 16, longlong2{0, 0});
    block_barrier();
    { const Product p = step.product(0); if (l.warp < uint32_t(MULTIPLIERS)) l.fetch_weights(held, p, l.group_of(p, 0)); }
    FUSED_ROLLED for (uint32_t n = 0; n < 4 * LAYERS; ++n) {
        const uint32_t layer = n / 4, which = n % 4, turn = n & 1, bit = (layer + 1) & 1; const bool own = layer & 1;
        const Product p = step.product(n), next = step.product((n + 1) % (4 * LAYERS));
        const uint32_t tile = l.tile_of(p), columns = p.tiles * TILE_N, mine = which == 0 && !own ? l.head() * Layer::HEAD : tile * TILE_N;
        const float* c = constants + layer / 2 * PAIR_CONSTANTS + CONSTANTS_AT[n % 8] + mine;
        const bool on_image = layer & 2; const uint32_t keys = own ? ACTION_ROWS : on_image ? image_rows : text_rows;
        if (blockIdx.x == 0 && l.tid == 0) set_word(m.used(), first + static_cast<uint32_t>((p.weight - weight) / 128));
        if (which == 0 && !own && l.warp >= uint32_t(MULTIPLIERS))
            l.send_for_keys((on_image ? image : text) + layer / 4 * (2 * WIDTH * 2), CROSS_VALUES * 2, keys);
        if (which == 1) l.run<4>(p, next, held, turn, c, c + columns, {nullptr, 0}, 0, WIDTH, EPS);
        else l.run<3>(p, next, held, turn, c, c + columns, {which == 3 ? nullptr : m.stats(which == 2), WIDTH / TILE_N}, which == 2, WIDTH, EPS);
        if (which == 0) {
            if (own) {
                if (tile < p.tiles) l.projection(turn, tile * TILE_N, 3 * WIDTH, layer / 2 + 1 & 1, memory + Memory::QKV);
                l.take_heads(memory + Memory::QKV, layer / 2 + 1 & 1);
            } else {
                l.give_sums(m.partials(2), layer / 2 + 1 & 1);
                l.take_queries(m.partials(2), turn, layer / 2 + 1 & 1);
            }
            l.attention(keys, {memory + Memory::ATTENTION, memory + Memory::ATTENTION_SCALES}, bit);
        } else if (which == 2) l.activation(turn, tile * TILE_N, FFN, {memory + Memory::MIDDLE, memory + Memory::MIDDLE_SCALES}, bit);
        else {
            const bool down = which == 3, last = n == 4 * LAYERS - 1;
            l.add_to_residual(turn, m.partials(down), bit,
                              {memory + (down ? Memory::X0 : Memory::X1), memory + (down ? Memory::X0_SCALES : Memory::X1_SCALES)},
                              down ? bit ^ 1 : bit, last,
                              {m.stats(last   ? 2
                                       : down ? 0
                                              : 1),
                               WIDTH / TILE_N});
        }
    }
    block_barrier();
    if (blockIdx.x == 0 && l.tid == 0) set_word(m.used(), first + WEIGHT_LINES);  // the blocks that send go on to the next step's
    l.give_residual(memory + Memory::RESIDUAL);
}

// ── Between two denoising steps ─────────────────────────────────────────
// Neighbouring products with nothing nonlinear between them are one matrix; the timestep's part of the encoder is a constant.
struct EncodeIn { static constexpr int K = ACTION_VALUES, TILE_N = 64, WARPS = 8, PARTS = 1; };
struct EncodeOut { static constexpr int K = WIDTH, TILE_N = 64, WARPS = 16, PARTS = 4; };
struct DecodeIn { static constexpr int K = WIDTH, TILE_N = 32, WARPS = 8, PARTS = 2; };
struct DecodeOut { static constexpr int K = DECODER, TILE_N = 32, WARPS = 8, PARTS = 2; };

// actions: FP32 [HORIZON][ACTION_VALUES]. first: as for action_step
FUSED_KERNEL(action_encode_in, Bf16Product<EncodeIn>::THREADS,
             const char* weight, const char* actions, const float* bias, char* output, char* memory, uint32_t first) {
    const Bf16Product<EncodeIn> p; const Memory m{memory};
    if (blockIdx.x == 0 && blockIdx.z == 0) {
        if (p.tid < 3 * ACTION_ROWS) clear_row_sums(m.stats(0), p.tid);          // all three: they lie one behind the other
        if (p.tid == 0) *m.used() = first;
    }
    p.run<true>(weight, actions, HORIZON);
    float v[8], b[8]; p.sums(v); load_constants8(b, bias + p.col()); each<8>([&](auto i) { v[i] = silu(v[i] + b[i]); });
    store_bf16_if(p.has(HORIZON), output + (static_cast<uint64_t>(p.row0 + p.row()) * WIDTH + p.col()) * 2, v);
}
// Action a is row a + 1 of the sequence, the encoded state (FP32) row 0: threads the product leaves free take it along. bias: with the
// position's embedding, [HORIZON][WIDTH]
FUSED_KERNEL(action_encode_out, Bf16Product<EncodeOut>::THREADS,
             const char* weight, const char* input, const float* bias, const float* state, const float* next_norm_weight, char* memory) {
    const Bf16Product<EncodeOut> p; const Memory m{memory};
    p.run(weight, input, HORIZON);
    const bool action = p.has(HORIZON), ok = action || (p.row0 == 0 && p.row() == 16); if (p.row() > 16) return;
    const uint32_t from = action ? p.row0 + p.row() : 0, row = action ? from + 1 : 0, col = p.col();
    float v[8], b[8], w[8];
    p.sums(v);
    load_constants8(b, action ? bias + static_cast<uint64_t>(from) * WIDTH + col : state + col);
    load_constants8(w, next_norm_weight + col);
    float s = 0.f, s2 = 0.f;
    each<8>([&](auto i) {
        v[i] = action ? v[i] + b[i] : b[i];
        s = s + v[i];
        s2 = fmaf(v[i], v[i], s2);
        w[i] = v[i] * w[i];
    });
    each<2>([&](auto i) {
        store_if(ok, memory + Memory::RESIDUAL + (static_cast<uint64_t>(row) * WIDTH + col + 4 * i) * 4,
                 float4{v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]});
    });
    put_operand({memory + Memory::X0, memory + Memory::X0_SCALES}, 1, ok, row, col, WIDTH, w);
    s = sum_of_8_lanes(s); s2 = sum_of_8_lanes(s2); add_counted_if(ok && (p.tid & 7) == 0, {m.stats(0), WIDTH / TILE_N}, row, s, s2);
}
FUSED_KERNEL(action_decode_in, Bf16Product<DecodeIn>::THREADS,
             const char* weight, const float* norm_c1, const float* norm_c2, char* output, char* memory) {
    const Bf16Product<DecodeIn> p; const Memory m{memory};
    p.run<true>(weight, memory + Memory::RESIDUAL + WIDTH * 4, HORIZON);
    float v[8], c1[8], c2[8]; p.sums(v); load_constants8(c1, norm_c1 + p.col()); load_constants8(c2, norm_c2 + p.col());
    const longlong2 sums = row_sums(m.stats(2), min(p.row0 + p.row(), uint32_t(HORIZON - 1)) + 1);
    const RowNorm n = row_norm({sums.x >> 8, sums.y >> 8}, WIDTH, EPS_OUT);
    each<8>([&](auto i) { v[i] = fmaxf(fmaf(c1[i], -n.mean, fmaf(v[i], n.scale, c2[i])), 0.f); });
    store_bf16_if(p.has(HORIZON), output + (static_cast<uint64_t>(p.row0 + p.row()) * DECODER + p.col()) * 2, v);
}
// actions += dt * velocity
FUSED_KERNEL(action_decode_out, Bf16Product<DecodeOut>::THREADS,
             const char* weight, const char* input, const float* bias, char* actions, float dt) {
    const Bf16Product<DecodeOut> p;
    p.run(weight, input, HORIZON);
    float v[8], b[8]; p.sums(v); load_constants8(b, bias + p.col()); const uint32_t row = p.has(HORIZON) ? p.row0 + p.row() : 0;
    each<2>([&](auto i) {
        const bool ok = p.has(HORIZON) && p.col() + 4 * i < uint32_t(ACTION_VALUES);
        char* at = actions + (static_cast<uint64_t>(row) * ACTION_VALUES + (ok ? p.col() + 4 * i : 0)) * 4; const float4 x = load<float4>(at);
        store_if(ok, at,
                 float4{fmaf(dt, v[4 * i] + b[4 * i], x.x), fmaf(dt, v[4 * i + 1] + b[4 * i + 1], x.y), fmaf(dt, v[4 * i + 2] + b[4 * i + 2], x.z),
                        fmaf(dt, v[4 * i + 3] + b[4 * i + 3], x.w)});
    });
}

// ── The state's encoder ─────────────────────────────────────────────────
FUSED_KERNEL(state_encode_in, Bf16Product<EncodeIn>::THREADS, const char* weight, const char* state, const float* bias, char* output) {
    const Bf16Product<EncodeIn> p;
    p.run<true>(weight, state, 1);
    float v[8], b[8]; p.sums(v); load_constants8(b, bias + p.col()); each<8>([&](auto i) { v[i] = fmaxf(v[i] + b[i], 0.f); });
    store_bf16_if(p.has(1), output + p.col() * 2, v);
}
FUSED_KERNEL(state_encode_out, Bf16Product<DecodeOut>::THREADS, const char* weight, const char* input, const float* bias, char* output) {
    const Bf16Product<DecodeOut> p;
    p.run(weight, input, 1);
    float v[8], b[8]; p.sums(v); load_constants8(b, bias + p.col());
    each<2>([&](auto i) {
        store_if(p.has(1), output + (p.col() + 4 * i) * 4,
                 float4{v[4 * i] + b[4 * i], v[4 * i + 1] + b[4 * i + 1], v[4 * i + 2] + b[4 * i + 2], v[4 * i + 3] + b[4 * i + 3]});
    });
}

}  // namespace action
}  // namespace sm89
}  // namespace groot_n17_fused
}  // namespace flash_rt
