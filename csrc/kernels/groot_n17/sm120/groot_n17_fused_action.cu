// GR00T N1.7's action head (1536 wide, 32 heads of 48, FFN 6144) on 41 rows, the state's and 40 actions', and the keys and
// values it takes from the backbone. An operand 1536 wide lies in as many copies as its readers' shapes say.
#include "groot_n17_fused_action_layers.cuh"

namespace flash_rt {
namespace fused {
namespace groot_n17 {
namespace action {

constexpr int ACTION_ROWS = 41, TEXT_ROWS = 32, FEATURES = 2048, WIDTH = kActionWidth, HEAD = kActionHead, FFN = 6144;
constexpr int ACTION_VALUES = 132, DECODER = 1024;

struct ActionProduct : Nvfp4Defaults { static constexpr int SPACING = kOperandBytes; };
struct Query : ActionProduct {
    static constexpr int N = WIDTH, K = WIDTH, TILE_M = 16, TILE_N = HEAD, WARPS = 4, PARTS = 2, RUNS = 0, COPIES = 2;
    static constexpr int ROWS = ACTION_ROWS;
    static constexpr Operand OPERAND = Operand::kRows;
    static constexpr bool SCALES_SHARED_OUT = true, IN_TURNS = true;
    static constexpr int SUMS_GAP = 32, NORMS_WARP = 1;
};
struct SelfQkv : ActionProduct {                              // 72 blocks: they and FfnDown's 96 are on the device together
    static constexpr int N = 3 * WIDTH, K = WIDTH, TILE_M = 48, TILE_N = 64, WARPS = 4, PARTS = 2, RUNS = 0, COPIES = 2;
    static constexpr int ROWS = ACTION_ROWS;
    static constexpr Operand OPERAND = Operand::kRows;
    static constexpr bool SUMS_OVER_OPERAND = true, IN_TURNS = true;
    static constexpr int SUMS_GAP = 32;
};
struct AttentionOutput : ActionProduct {                      // 16 rows a block: the weights are read three times, but in front
    // of the wait; what a block has to get behind it is a third of what it would be with 48 rows.
    static constexpr int N = WIDTH, K = WIDTH, TILE_M = 16, TILE_N = 96, WARPS = 4, PARTS = 2, RUNS = 3, COPIES = 2;
    static constexpr int ROWS = ACTION_ROWS;
    static constexpr Operand OPERAND = Operand::kUnits;
    static constexpr bool SCALES_SHARED_OUT = true;
    static constexpr int SUMS_GAP = 32;
};
struct FfnUp : ActionProduct {
    static constexpr int N = FFN, K = WIDTH, TILE_M = 48, TILE_N = 96, WARPS = 8, PARTS = 2, RUNS = 6, COPIES = 3;
    static constexpr int ROWS = ACTION_ROWS;
    static constexpr Operand OPERAND = Operand::kUnits;
    static constexpr bool SCALES_SHARED_OUT = true, IN_TURNS = true;
    static constexpr Send SEND = Send::kApart;
    static constexpr int SUMS_GAP = 32, NORMS_WARP = 1;
};
struct FfnDown : ActionProduct {
    static constexpr int N = WIDTH, K = FFN, TILE_M = 16, TILE_N = 48, WARPS = 8, PARTS = 8, RUNS = 12;
    static constexpr int ROWS = ACTION_ROWS;
    static constexpr Operand OPERAND = Operand::kUnits;
    static constexpr bool SCALES_SHARED_OUT = true;
    static constexpr Send SEND = Send::kFirstStepFirst;
    static constexpr int WEIGHTS_AFTER = 1250;
};
struct TextKv : ActionProduct {
    static constexpr int N = 2 * WIDTH, K = FEATURES, TILE_M = 32, TILE_N = 96, WARPS = 8, PARTS = 4, RUNS = 0;
    static constexpr int ROWS = TEXT_ROWS;
    static constexpr Operand OPERAND = Operand::kRows;
};
struct EncodeIn : Bf16Defaults { static constexpr int K = ACTION_VALUES, TILE_N = 64, WARPS = 8, PARTS = 1; };
struct EncodeOut : Bf16Defaults {
    static constexpr int K = WIDTH, TILE_N = 32, WARPS = 8, PARTS = 2;
    static constexpr bool FREE_THREADS_WORK = true;           // ToSequence
};
struct DecodeIn : Bf16Defaults { static constexpr int K = WIDTH, TILE_N = 32, WARPS = 8, PARTS = 2; };
struct DecodeOut : Bf16Defaults { static constexpr int K = DECODER, TILE_N = 32, WARPS = 8, PARTS = 2; };

// Rows row_index[..] of the backbone's features (FP16) as NVFP4: scales [row][K / 16], or where a block-scaled GEMM reads them,
// in tiles of 128 rows by 4 blocks.
template <bool SCALES_IN_TILES>
FUSED_FN void gather_rows(uint32_t rows, const uint32_t* row_index, const float* input_gs, const char* input, char* output,
                          char* output_sf) {
    let_successor_start();
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x, col = i % (FEATURES / 4) * 4;
    const bool ok = i / (FEATURES / 4) < rows;
    const uint32_t row = ok ? i / (FEATURES / 4) : 0;
    const float inverse = rcp_approx(load<float>(input_gs));
    const uint32_t from = load<uint32_t>(row_index + row);
    wait_for_predecessor();
    const uint2 w = load<uint2>(input, (static_cast<uint64_t>(from) * FEATURES + col) * 2);
    const float2 a = from_fp16(w.x), b = from_fp16(w.y);
    const Quad piece{row, col, ok};
    const InRows to{output, output_sf, FEATURES};
    Place at = to(row, col >> 4);
    if (SCALES_IN_TILES) {
        const uint32_t block = col >> 4, tile = (block >> 2) + (row >> 7) * (FEATURES / 64);
        at.scale = output_sf + ((tile << 9) + ((row & 31) << 4) + (((row & 127) >> 5) << 2) + (block & 3));
    }
    store_nvfp4<1>({a.x * inverse, a.y * inverse, b.x * inverse, b.y * inverse}, piece, at);
}

// residual += product alpha + bias
template <int COPIES, bool PAIRED, class S, class To>
FUSED_FN void add_to_residual(Nvfp4Product<S>& p, const float* input_gs, const float* weight_gs, const char* bias,
                              char* residual, char* clear_stats, const char* norm_scale, char* output_stats, const To& to) {
    using Next = HandOn<COPIES, PAIRED, To>;
    run_layer(p, AddToResidual<WIDTH, Next>{Gain(input_gs, weight_gs), residual, {bias}, {norm_scale, output_stats, to}},
              [&] { if (blockIdx.x == 0 && blockIdx.z == 0) clear_rows(clear_stats, ACTION_ROWS); });
}

// FFN up reads 4.7 MB of weights and would wait for them. So the launch a layer begins with, when it has asked for its own, sends
// for the first `bytes` of every FFN_PIECE of them. Its first blocks share that out: they are in long before the launch in
// front has ended, and a block that sends for much holds its own copies up.
constexpr int FFN_PIECES = 2048, FFN_PIECE = FFN / 8 * (WIDTH / 128) * 512 / FFN_PIECES, FFN_FETCHERS = 64;
FUSED_FN void fetch_ffn_weight(const char* weight, uint32_t bytes) {
    const uint32_t block = blockIdx.z * gridDim.x + blockIdx.x, piece = threadIdx.x * FFN_FETCHERS + block;
    if (block < FFN_FETCHERS && piece < FFN_PIECES) fetch_into_cache(weight + static_cast<uint64_t>(piece) * FFN_PIECE, bytes);
}

// Queries of a head from the normalized residual; keys and values are made before the first step.
template <int KEYS>
FUSED_FN void cross_attention(const char* weight, const char* weight_sf, uint32_t kv_rows, uint32_t rows, uint32_t kv_stride,
                              const char* key, const char* value, const char* input, const char* input_sf, const float* norm_c1,
                              const float* norm_c2, const char* input_stats, float eps, const float* input_gs,
                              const float* weight_gs, float query_scale, char* output, const char* ffn_weight,
                              uint32_t ffn_bytes) {
    using Attention = SplitAttention<KEYS>;
    static __shared__ typename Attention::Shared attention;
    static __shared__ __align__(16) char memory[Nvfp4Product<Query>::SHARED_BYTES];
    Nvfp4Product<Query> p(memory, weight, weight_sf, input, input_sf, rows);
    const uint32_t head = blockIdx.x;
    RowsIn<128, KEYS, HEAD / 8> keys;
    keys.prepare(shared_address(attention.keys), kRowSpacing, key + head * (HEAD * 2), kv_stride * 2ull, 0, kv_rows);
    RowsIn<128, KEYS, HEAD / 8> values;
    values.prepare(shared_address(attention.values), kRowSpacing, value + head * (HEAD * 2), kv_stride * 2ull, 0, kv_rows);
    keys.start(); values.start();
    copies16_in_end();
    let_successor_start();
    const Gain alpha(input_gs, weight_gs);
    float2 c1[HEAD / 8], c2[HEAD / 8];
#pragma unroll
    for (int d = 0; d < HEAD / 8; ++d) {
        c1[d] = load<float2>(norm_c1 + p.col0 + 2 * p.j + 8 * d); c2[d] = load<float2>(norm_c2 + p.col0 + 2 * p.j + 8 * d);
    }
    RowNormsBeside<Nvfp4Product<Query>> norms(p, input_stats, eps, rows);
    p.load_weights();
    fetch_ffn_weight(ffn_weight, ffn_bytes);
    const InSteps<AttentionOutput::PARTS> to{output, WIDTH / 256};
    Attention a(attention, head, p.row0, rows, to);
    FUSED_KEEP_ABOVE([&] {
        uint64_t x = p.seen() ^ a.seen() ^ alpha.seen() ^ norms.seen();
#pragma unroll
        for (int d = 0; d < HEAD / 8; ++d) x ^= bits(c1[d].x) ^ bits(c1[d].y) ^ bits(c2[d].x) ^ bits(c2[d].y);
        return x;
    }());
    wait_for_predecessor();
    p.send();
    norms.behind();
    p.multiply(norms);
    float2 norm[2];                                           // mean and scale of the lane's rows
    FUSED_FOR_HALVES(h) norm[h] = load_shared2(norms.at(p, p.q + 8 * h));
#pragma unroll
    for (int d = 0; d < HEAD / 8; ++d)
        FUSED_FOR_HALVES(h) {
            const float2 x = load_shared2(p.sums_at(0, p.q + 8 * h, 2 * p.j + 8 * d));
            const float2 y = load_shared2(p.sums_at(1, p.q + 8 * h, 2 * p.j + 8 * d));
            const float scale = alpha * norm[h].y;
            const float lo = fmaf(x.x + y.x, scale, fmaf(-norm[h].x, c1[d].x, c2[d].x));
            const float hi = fmaf(x.y + y.y, scale, fmaf(-norm[h].x, c1[d].y, c2[d].y));
            a.query[d / 2][2 * (d % 2) + h] = to_bf16(lo * query_scale, hi * query_scale);
        }
    a.template run<AttentionOutput::COPIES>(kv_rows);
}

// Behind the BF16 products
struct BiasSilu {
    const float* bias; char* output;
    float4 b;
    FUSED_FN void before(const Quad& at) { b = load<float4>(bias + at.col); }
    FUSED_FN uint64_t seen() const { return word(b); }
    FUSED_FN void behind(const Quad&) {}
    FUSED_FN void finish(const Quad& at, float (&v)[4]) const {
        const auto swish = [](float x) { return x * rcp_approx(exp2_approx(x * -1.4426950408889634f) + 1.f); };
        store_if(at.ok, bf16_place(output, WIDTH, at),
                 to_bf16({swish(v[0] + b.x), swish(v[1] + b.y), swish(v[2] + b.z), swish(v[3] + b.w)}));
    }
};
struct ToSequence {                                           // Action a is row a + 1; threads the product leaves free take the
    const float* bias; const char* state; char* residual;     // state's row 0 along.
    bool first; HandOn<Query::COPIES, false, InRows> next;
    float4 b; uint2 s;
    FUSED_FN Quad to(const Quad& at) const { return {at.ok ? at.row + 1 : 0, at.col, at.ok || first}; }
    FUSED_FN void before(const Quad& at) {
        b = load<float4>(bias + static_cast<uint64_t>(at.ok ? at.row : 0) * WIDTH + at.col);
        next.before(to(at));
    }
    FUSED_FN uint64_t seen() const { return word(b) ^ next.seen(); }
    FUSED_FN void behind(const Quad& at) { s = load<uint2>(state, static_cast<uint64_t>(at.col) * 2); }
    FUSED_FN void finish(const Quad& at, float (&v)[4]) {
        const uint2 x = {first ? s.x : to_bf16(v[0] + b.x, v[1] + b.y), first ? s.y : to_bf16(v[2] + b.z, v[3] + b.w)};
        const Quad row = to(at);
        store_if(row.ok, bf16_place(residual, WIDTH, row), x);
        next.work_out(row, x); next.put(row); next.count(row);
    }
};
struct NormedRelu {
    char* output; DeferredNorm norm;
    FUSED_FN void before(const Quad& at) { norm.before(at); }
    FUSED_FN uint64_t seen() const { return norm.seen(); }
    FUSED_FN void behind(const Quad& at) { norm.behind(at); }
    FUSED_FN void finish(const Quad& at, float (&v)[4]) const {
        norm.apply(v, 1.f, WIDTH);
        store_if(at.ok, bf16_place(output, DECODER, at),
                 to_bf16({fmaxf(v[0], 0.f), fmaxf(v[1], 0.f), fmaxf(v[2], 0.f), fmaxf(v[3], 0.f)}));
    }
};
struct EulerStep {                                            // actions += dt * velocity
    const float* bias; char* actions; float dt;
    float4 b; uint2 x;
    FUSED_FN bool inside(const Quad& at) const { return at.ok && at.col < uint32_t(ACTION_VALUES); }
    FUSED_FN char* place(const Quad& at) const { return bf16_place(actions, ACTION_VALUES, at); }
    FUSED_FN void before(const Quad& at) { b = load<float4>(bias + (at.col < uint32_t(ACTION_VALUES) ? at.col : 0)); }
    FUSED_FN uint64_t seen() const { return word(b); }
    FUSED_FN void behind(const Quad& at) { x = {0, 0}; if (inside(at)) x = load<uint2>(place(at)); }
    FUSED_FN void finish(const Quad& at, float (&v)[4]) const {
        const float2 p = from_bf16(x.x), q = from_bf16(x.y);
        store_if(inside(at), place(at), to_bf16({fmaf(dt, v[0] + b.x, p.x), fmaf(dt, v[1] + b.y, p.y),
                                                 fmaf(dt, v[2] + b.z, q.x), fmaf(dt, v[3] + b.w, q.y)}));
    }
};

// ── Keys and values from the backbone ───────────────────────────────────
FUSED_KERNEL(cross_text_rows, 256,
             uint32_t rows, const uint32_t* row_index, const float* input_gs, const char* input, char* output, char* output_sf) {
    gather_rows<false>(rows, row_index, input_gs, input, output, output_sf);
}
FUSED_KERNEL(cross_image_rows, 256,
             uint32_t rows, const uint32_t* row_index, const float* input_gs, const char* input, char* output, char* output_sf) {
    gather_rows<true>(rows, row_index, input_gs, input, output, output_sf);
}
// The keys (the first WIDTH columns) are multiplied with `scale`.
FUSED_KERNEL(cross_text_kv, Nvfp4Product<TextKv>::THREADS,
             const char* weight, const char* weight_sf, const char* input, const char* input_sf,
             uint32_t out_features, char* output, const float* input_gs, const float* weight_gs, float scale, const char* bias) {
    static __shared__ __align__(16) char memory[Nvfp4Product<TextKv>::SHARED_BYTES];
    let_successor_start();
    Nvfp4Product<TextKv> p(memory, weight, weight_sf, input, input_sf);
    run_layer(p, Projection{Gain(input_gs, weight_gs), p.col0 < uint32_t(WIDTH) ? scale : 1.f, output, out_features, bias});
}

// ── A block ─────────────────────────────────────────────────────────────
FUSED_KERNEL(dit_cross_attention_kv64, 128,
             const char* weight, const char* weight_sf, uint32_t kv_rows, uint32_t rows, uint32_t kv_stride, const char* key,
             const char* value, const char* input, const char* input_sf, const float* norm_c1, const float* norm_c2,
             const char* input_stats, float eps, const float* input_gs, const float* weight_gs, float query_scale, char* output,
             const char* ffn_weight, uint32_t ffn_bytes) {
    cross_attention<64>(weight, weight_sf, kv_rows, rows, kv_stride, key, value, input, input_sf, norm_c1, norm_c2, input_stats,
                        eps, input_gs, weight_gs, query_scale, output, ffn_weight, ffn_bytes);
}
FUSED_KERNEL(dit_cross_attention_kv128, 128,
             const char* weight, const char* weight_sf, uint32_t kv_rows, uint32_t rows, uint32_t kv_stride, const char* key,
             const char* value, const char* input, const char* input_sf, const float* norm_c1, const float* norm_c2,
             const char* input_stats, float eps, const float* input_gs, const float* weight_gs, float query_scale, char* output,
             const char* ffn_weight, uint32_t ffn_bytes) {
    cross_attention<128>(weight, weight_sf, kv_rows, rows, kv_stride, key, value, input, input_sf, norm_c1, norm_c2, input_stats,
                         eps, input_gs, weight_gs, query_scale, output, ffn_weight, ffn_bytes);
}
FUSED_KERNEL(dit_self_qkv, Nvfp4Product<SelfQkv>::THREADS,
             const char* weight, const char* weight_sf, const char* input, const char* input_sf,
             uint32_t out_features, char* output, const float* input_gs, const float* weight_gs, float query_scale,
             const char* input_stats, float eps, const float* norm_c1, const float* norm_c2, const char* ffn_weight,
             uint32_t ffn_bytes) {
    static __shared__ __align__(16) char memory[Nvfp4Product<SelfQkv>::SHARED_BYTES];
    let_successor_start();
    Nvfp4Product<SelfQkv> p(memory, weight, weight_sf, input, input_sf);
    run_layer(p, NormedProjection<WIDTH>{Gain(input_gs, weight_gs), p.col0 < uint32_t(WIDTH) ? query_scale : 1.f, output,
                                         out_features, {input_stats, eps, norm_c1, norm_c2}},
              Nothing(), [&] { fetch_ffn_weight(ffn_weight, ffn_bytes); });
}
FUSED_KERNEL(dit_self_attention, 128, uint32_t rows, const char* input, char* output) {
    using Attention = SplitAttention<64>;
    static __shared__ Attention::Shared attention;
    static __shared__ __align__(16) char queries[16 * kRowSpacing];
    let_successor_start();
    const uint32_t head = blockIdx.x, row0 = blockIdx.z * 16, q = (threadIdx.x & 31) >> 2, j = threadIdx.x & 3;
    const char* from = input + head * (HEAD * 2);
    constexpr uint64_t kPitch = 3 * WIDTH * 2;
    RowsIn<128, 16, HEAD / 8> query;
    RowsIn<128, 64, HEAD / 8> keys, values;
    query.prepare(shared_address(queries), kRowSpacing, from, kPitch, row0, rows);
    keys.prepare(shared_address(attention.keys), kRowSpacing, from + 2 * WIDTH, kPitch, 0, rows);
    values.prepare(shared_address(attention.values), kRowSpacing, from + 4 * WIDTH, kPitch, 0, rows);
    const InSteps<AttentionOutput::PARTS> to{output, WIDTH / 256};
    Attention a(attention, head, row0, rows, to);
    const uint32_t at = shared_address(queries) + q * kRowSpacing + j * 4;
    FUSED_KEEP_ABOVE(query.seen() ^ keys.seen() ^ values.seen() ^ a.seen() ^ at);
    wait_for_predecessor();
    query.start(); keys.start(); values.start();
    copies16_in_end(); copies16_in_wait(0);
    block_barrier();
#pragma unroll
    for (int d = 0; d < HEAD / 8; ++d)
        FUSED_FOR_HALVES(h) a.query[d / 2][2 * (d % 2) + h] = load_shared_word(at + d * 16 + h * 8 * kRowSpacing);
    a.run<AttentionOutput::COPIES>(rows);
}
FUSED_KERNEL(dit_attention_output, Nvfp4Product<AttentionOutput>::THREADS,
             const char* input, const char* weight, const char* weight_sf, const float* input_gs,
             const float* weight_gs, char* clear_stats, const char* bias, char* residual, const char* output_scale, char* output,
             char* output_stats) {
    static __shared__ __align__(128) char memory[Nvfp4Product<AttentionOutput>::SHARED_BYTES];
    let_successor_start();
    Nvfp4Product<AttentionOutput> p(memory, weight, weight_sf, input, nullptr);
    add_to_residual<FfnUp::COPIES, true>(p, input_gs, weight_gs, bias, residual, clear_stats, output_scale, output_stats,
                                         InSheets{output});
}
FUSED_KERNEL(dit_ffn_up, Nvfp4Product<FfnUp>::THREADS,
             const char* input, const char* weight, const char* weight_sf, const float* input_gs,
             const float* weight_gs, const char* input_stats, float eps, const float* norm_c1, const float* norm_c2, char* output) {
    static __shared__ __align__(128) char memory[Nvfp4Product<FfnUp>::SHARED_BYTES];
    let_successor_start();
    Nvfp4Product<FfnUp> p(memory, weight, weight_sf, input, nullptr);
    run_layer(p, NormedGelu<WIDTH, InSteps<FfnDown::PARTS>>{Gain(input_gs, weight_gs), {output, FFN / 256},
                                                            {input_stats, eps, norm_c1, norm_c2}});
}
FUSED_KERNEL(dit_ffn_down, Nvfp4Product<FfnDown>::THREADS,
             const char* weight, const char* weight_sf, const char* input, const float* input_gs,
             const float* weight_gs, char* clear_stats, const char* bias, char* residual, const char* output_scale, char* output,
             char* output_sf, char* output_stats) {
    static __shared__ __align__(128) char memory[Nvfp4Product<FfnDown>::SHARED_BYTES];
    let_successor_start();
    Nvfp4Product<FfnDown> p(memory, weight, weight_sf, input, nullptr);
    add_to_residual<Query::COPIES, false>(p, input_gs, weight_gs, bias, residual, clear_stats, output_scale, output_stats,
                                          InRows{output, output_sf, WIDTH});
}
// Behind the last layer: its reader takes BF16.
FUSED_KERNEL(dit_ffn_down_last, Nvfp4Product<FfnDown>::THREADS,
             const char* weight, const char* weight_sf, const char* input, const float* input_gs,
             const float* weight_gs, char* clear_stats, const char* bias, char* residual, char* output_stats) {
    static __shared__ __align__(128) char memory[Nvfp4Product<FfnDown>::SHARED_BYTES];
    let_successor_start();
    Nvfp4Product<FfnDown> p(memory, weight, weight_sf, input, nullptr);
    add_to_residual<0, false>(p, input_gs, weight_gs, bias, residual, clear_stats, nullptr, output_stats,
                              InRows{nullptr, nullptr, WIDTH});
}

// ── Between two denoising steps ─────────────────────────────────────────
// Neighbouring products with nothing nonlinear between them are one matrix; the timestep's part of the encoder is a constant.
FUSED_KERNEL(action_encode_in, Bf16Product<EncodeIn>::THREADS,
             uint32_t rows, const char* weight, const char* input, const float* bias, char* output) {
    static __shared__ __align__(16) char memory[Bf16Product<EncodeIn>::SHARED_BYTES];
    let_successor_start();
    Bf16Product<EncodeIn> p(memory, weight, input, rows);
    run_layer(p, BiasSilu{bias, output});
}
FUSED_KERNEL(action_encode_out, Bf16Product<EncodeOut>::THREADS,
             uint32_t rows, const char* weight, const char* input, char* clear_stats, const float* bias, const char* state,
             char* residual, const char* output_scale, char* output, char* output_sf, char* output_stats) {
    static __shared__ __align__(16) char memory[Bf16Product<EncodeOut>::SHARED_BYTES];
    let_successor_start();
    Bf16Product<EncodeOut> p(memory, weight, input, rows);
    run_layer(p, ToSequence{bias, state, residual, p.row0 == 0 && p.tid / p.ACROSS == 16,
                            {output_scale, output_stats, {output, output_sf, WIDTH}}},
              [&] { if (p.row0 == 0 && p.col0 == 0) clear_rows(clear_stats, ACTION_ROWS); });
}
FUSED_KERNEL(action_decode_in, Bf16Product<DecodeIn>::THREADS,
             uint32_t rows, const char* weight, const char* input, const char* input_stats, float eps, const float* norm_c1,
             const float* norm_c2, char* output) {
    static __shared__ __align__(16) char memory[Bf16Product<DecodeIn>::SHARED_BYTES];
    let_successor_start();
    Bf16Product<DecodeIn> p(memory, weight, input, rows);
    run_layer(p, NormedRelu{output, {input_stats, eps, norm_c1, norm_c2}});
}
FUSED_KERNEL(action_decode_out, Bf16Product<DecodeOut>::THREADS,
             uint32_t rows, const char* weight, const char* input, const float* bias, char* actions, float dt) {
    static __shared__ __align__(16) char memory[Bf16Product<DecodeOut>::SHARED_BYTES];
    let_successor_start();
    Bf16Product<DecodeOut> p(memory, weight, input, rows);
    run_layer(p, EulerStep{bias, actions, dt});
}

}  // namespace action
}  // namespace groot_n17
}  // namespace fused
}  // namespace flash_rt
