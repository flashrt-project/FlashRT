// GR00T N1.7's language model (2048 wide, 16 query and 8 key / value heads of 128, gated FFN of 6144) and the VL self-attention
// behind it (32 heads of 64, FFN 8192), on 160 rows, for sm_89. Rows behind the prompt's length are zeros. A launch has 128 blocks,
// one for every multiprocessor; device memory sets the pace, so weights are sent for ahead of the launches (fetch_ahead).
#include "groot_n17_sm89_attention.cuh"
#include "groot_n17_sm89_int8_layers.cuh"

namespace flash_rt {
namespace groot_n17_fused {
namespace sm89 {
namespace language {

constexpr int ROWS = 160, WIDTH = 2048, HEAD = 128, QUERY_HEADS = 16, KEY_HEADS = 8, FFN = 6144, VL_FFN = 8192;

struct Qkv : Int8Defaults {
    static constexpr int M = ROWS, N = (QUERY_HEADS + 2 * KEY_HEADS) * HEAD, K = WIDTH, TILE_M = 80, TILE_N = 64, WARPS_M = 5, WARPS_N = 2,
                         STAGES = 4;
};
struct AttentionOutput : Int8Defaults {
    static constexpr int M = ROWS, N = WIDTH, K = WIDTH, TILE_M = ROWS, TILE_N = 64, WARPS_M = 5, WARPS_N = 2, PARTS = 4, STAGE = 64, STAGES = 4,
                         BOXES = 1;
};
struct FfnGateUp : Int8Defaults {
    static constexpr int M = ROWS, N = 2 * FFN, K = WIDTH, TILE_M = 80, TILE_N = 192, WARPS_M = 1, WARPS_N = 8, STAGE = 64, STAGES = 3, CONSTANTS = 1;
};
struct FfnDown : AttentionOutput { static constexpr int K = FFN, SCALE_COLUMNS = 32; };
struct FfnDownDeepstack : FfnDown { static constexpr int BOXES = 2; };
struct VlQkv : Int8Defaults {
    static constexpr int M = ROWS, N = 3 * WIDTH, K = WIDTH, TILE_M = 80, TILE_N = 96, WARPS_M = 1, WARPS_N = 4;
};
struct VlFfnUp : Int8Defaults {
    static constexpr int M = ROWS, N = VL_FFN, K = WIDTH, TILE_M = 80, TILE_N = 128, WARPS_M = 5, WARPS_N = 2, STAGE = 64, STAGES = 4;
};
struct VlFfnDown : AttentionOutput { static constexpr int K = VL_FFN; };

FUSED_KERNEL(llm_qkv, Int8Product<Qkv>::THREADS, const char* input, const char* input_scale, const char* weight, const char* ahead,
             uint32_t ahead_lines, const float* weight_scale, const float* head_norm_weight, char* output, const char* input_stats, float eps,
             char* clear_head_sums, char* head_sums, const float2* rope) {
    rms_qkv<Qkv, HEAD, QUERY_HEADS, KEY_HEADS>(input, input_scale, {weight, ahead, ahead_lines}, weight_scale, head_norm_weight, output, input_stats,
                                               eps, clear_head_sums, head_sums, rope);
}
// Of both stacks (the language model's bias is zero).
FUSED_KERNEL(llm_attention_output, Int8Product<AttentionOutput>::THREADS, const char* input, const char* input_scale, const char* weight,
             const char* ahead, uint32_t ahead_lines, char* residual, uint32_t rows, char* partials, uint32_t bit, const float* weight_scale,
             const float* bias, const float* next_norm_weight, char* output, char* clear_stats, float* output_scale, char* output_stats) {
    add_to_residual<AttentionOutput>(input, input_scale, {weight, ahead, ahead_lines}, weight_scale, bias,
                                     {residual, nullptr, residual, rows, next_norm_weight, {output, output_scale, WIDTH, ROWS}, output_stats,
                                      clear_stats, nullptr, partials, bit});
}
FUSED_KERNEL(llm_ffn_up, Int8Product<FfnGateUp>::THREADS, const char* input, const char* input_scale, const char* weight, const char* ahead,
             uint32_t ahead_lines, const float* weight_scale, char* output, const char* input_stats, float eps, float* output_scale) {
    rms_ffn_gate_up<FfnGateUp>(input, input_scale, {weight, ahead, ahead_lines}, weight_scale, input_stats, eps, {output, output_scale, FFN, ROWS});
}
FUSED_KERNEL(llm_ffn_down, Int8Product<FfnDown>::THREADS, const char* input, const char* input_scale, const char* weight, const char* ahead,
             uint32_t ahead_lines, char* residual, uint32_t rows, char* partials, uint32_t bit, const float* weight_scale, const float* bias,
             const float* next_norm_weight, char* output, char* clear_stats, float* output_scale, char* output_stats) {
    add_to_residual<FfnDown>(input, input_scale, {weight, ahead, ahead_lines}, weight_scale, bias,
                             {residual, nullptr, residual, rows, next_norm_weight, {output, output_scale, WIDTH, ROWS}, output_stats, clear_stats,
                              nullptr, partials, bit});
}
// With a DeepStack feature added to the residual.
FUSED_KERNEL(llm_ffn_down_deepstack, Int8Product<FfnDownDeepstack>::THREADS, const char* input, const char* input_scale, const char* weight,
             const char* ahead, uint32_t ahead_lines, char* residual, const char* injected, uint32_t rows, char* partials, uint32_t bit,
             const float* weight_scale, const float* bias, const float* next_norm_weight, char* output, char* clear_stats, float* output_scale,
             char* output_stats) {
    add_to_residual<FfnDownDeepstack>(input, input_scale, {weight, ahead, ahead_lines}, weight_scale, bias,
                                      {residual, injected, residual, rows, next_norm_weight, {output, output_scale, WIDTH, ROWS}, output_stats,
                                       clear_stats, nullptr, partials, bit});
}
FUSED_KERNEL(vlsa_qkv, Int8Product<VlQkv>::THREADS, const char* input, const char* input_scale, const char* weight, const char* ahead,
             uint32_t ahead_lines, const float* weight_scale, const float* norm_c1, const float* norm_c2, char* output, const char* input_stats,
             float eps) {
    norm_qkv<VlQkv>(input, input_scale, {weight, ahead, ahead_lines}, weight_scale, norm_c1, norm_c2, output, input_stats, eps);
}
FUSED_KERNEL(vlsa_ffn_up, Int8Product<VlFfnUp>::THREADS, const char* input, const char* input_scale, const char* weight, const char* ahead,
             uint32_t ahead_lines, const float* weight_scale, const float* norm_c1, const float* norm_c2, char* output, const char* input_stats,
             float eps, float* output_scale) {
    norm_ffn_up<VlFfnUp>(input, input_scale, {weight, ahead, ahead_lines}, weight_scale, norm_c1, norm_c2, input_stats, eps,
                         {output, output_scale, VL_FFN, ROWS});
}
FUSED_KERNEL(vlsa_ffn_down, Int8Product<VlFfnDown>::THREADS, const char* input, const char* input_scale, const char* weight, const char* ahead,
             uint32_t ahead_lines, char* residual, uint32_t rows, char* partials, uint32_t bit, const float* weight_scale, const float* bias,
             const float* next_norm_weight, char* output, char* clear_stats, float* output_scale, char* output_stats) {
    add_to_residual<VlFfnDown>(input, input_scale, {weight, ahead, ahead_lines}, weight_scale, bias,
                               {residual, nullptr, residual, rows, next_norm_weight, {output, output_scale, WIDTH, ROWS}, output_stats, clear_stats,
                                nullptr, partials, bit});
}
// Behind the last layer: the residual only (the backbone's output).
FUSED_KERNEL(vlsa_ffn_down_last, Int8Product<VlFfnDown>::THREADS, const char* input, const char* input_scale, const char* weight, const char* ahead,
             uint32_t ahead_lines, char* residual, uint32_t rows, char* partials, uint32_t bit, const float* weight_scale, const float* bias) {
    add_to_residual<VlFfnDown, true>(input, input_scale, {weight, ahead, ahead_lines}, weight_scale, bias,
                                     {residual, nullptr, residual, rows, nullptr, {nullptr, nullptr, WIDTH, ROWS}, nullptr, nullptr, nullptr,
                                      partials, bit});
}

// ── The first operand of each stack ─────────────────────────────────────
// Rows from `rows` on become zeros. With NORM the residual is first the LayerNorm of `input`.
template <bool NORM>
FUSED_FN void first_operand(uint32_t rows, char* clear_stats, char* clear_end_stats, const char* input, const char* input_stats,
                            float eps, const float* next_norm_weight, const float* norm_weight, const float* norm_bias, char* residual,
                            const Int8Operand& output, char* output_stats) {
    const RowPiece at(WIDTH); const uint32_t tid = threadIdx.x; const bool real = at.row < rows;
    if (blockIdx.x == 0 && tid < ROWS) { clear_row_sums(clear_stats, tid); if (clear_end_stats) clear_row_sums(clear_end_stats, tid); }
    const uint64_t place = (static_cast<uint64_t>(at.row) * WIDTH + at.col) * 2;
    float r[8], w[8], nw[8], nb[8]; load_fp16(r, input, place); load_constants(w, next_norm_weight, at.col);
    if constexpr (NORM) {
        load_constants(nw, norm_weight, at.col); load_constants(nb, norm_bias, at.col);
        const RowNorm norm = row_norm(row_sums(input_stats, real ? at.row : 0), WIDTH, eps);
        each<8>([&](auto i) { r[i] = fmaf(fmaf(r[i], norm.scale, -norm.mean), nw[i], nb[i]); });
    }
    uint32_t pair[4]; float s = 0.f, s2 = 0.f;
    each<4>([&](auto i) {
        pair[i] = real ? to_fp16(r[2 * i], r[2 * i + 1]) : 0u;
        const float2 v = from_fp16(pair[i]);
        r[2 * i] = v.x;
        r[2 * i + 1] = v.y;
    });
    store(residual, place, uint4{pair[0], pair[1], pair[2], pair[3]});
    each<8>([&](auto i) { s = s + r[i]; s2 = fmaf(r[i], r[i], s2); r[i] = r[i] * w[i]; });
    put_int8<64>(output, at.row, at.col, r);
    s = sum_over_8_lanes(s); s2 = sum_over_8_lanes(s2); add_row_sums_if((tid & 7) == 0, output_stats, at.row, s, s2);
}
FUSED_KERNEL(llm_first_norm, 256,
             uint32_t rows, char* clear_stats, char* clear_end_stats, char* input, const float* next_norm_weight, float* output_scale,
             char* output, char* output_stats) {
    first_operand<false>(rows, clear_stats, clear_end_stats, input, nullptr, 0.f, next_norm_weight, nullptr, nullptr, input,
                         {output, output_scale, WIDTH, ROWS}, output_stats);
}
FUSED_KERNEL(vlsa_first_norm, 256,
             uint32_t rows, char* clear_stats, const char* input, const char* input_stats, float eps, const float* next_norm_weight,
             const float* norm_weight, const float* norm_bias, char* residual, float* output_scale, char* output, char* output_stats) {
    first_operand<true>(rows, clear_stats, nullptr, input, input_stats, eps, next_norm_weight, norm_weight, norm_bias, residual,
                        {output, output_scale, WIDTH, ROWS}, output_stats);
}

// ── Attention ───────────────────────────────────────────────────────────
// Every query sees every one of the `rows` keys. Block: one head (grid y) of 64, 32 query rows, two warps; keys come 32 at a time.
FUSED_KERNEL(vlsa_attention, 64,
             uint32_t rows, const char* qkv, float query_scale, char* output, float* output_scale) {
    constexpr int DIMS = 64, TILE = 32, CHUNK = 32, ROW = 128, PITCH = 3 * WIDTH * 2;
    constexpr int KEYS_AT = 0, VALUES_AT = KEYS_AT + ROWS * ROW, QUERY_AT = VALUES_AT + ROWS * ROW, OUTPUT_AT = 0;
    const uint32_t shared = shared_address(block_memory), head = blockIdx.y, first_row = blockIdx.x * TILE, chunks = (rows + CHUNK - 1) / CHUNK;
    const char* of_head = qkv + head * DIMS * 2;
    rows_in<64, ROW, TILE>(shared + QUERY_AT, of_head + static_cast<uint64_t>(first_row) * PITCH, PITCH);
    rows_in<64, ROW, ROWS>(shared + KEYS_AT, of_head + WIDTH * 2, PITCH, chunks * CHUNK);
    rows_in<64, ROW, ROWS>(shared + VALUES_AT, of_head + WIDTH * 4, PITCH, chunks * CHUNK);
    copies_end(); copies_wait<0>(); block_barrier();
    RunningAttention<CHUNK> attention; attention.take_queries(shared + QUERY_AT);
    FUSED_ROLLED for (uint32_t i = 0; i < chunks; ++i)
        attention.take(shared + KEYS_AT + i * CHUNK * ROW, shared + VALUES_AT + i * CHUNK * ROW,
                       [&](uint32_t key, float s) { return i * CHUNK + key < rows ? s * query_scale : kMinusInfinity; });
    block_barrier();
    attention.put(shared + OUTPUT_AT, output_scale + static_cast<uint64_t>(head) * ROWS + first_row);
    block_barrier();
    put_attention_out<64, DIMS, TILE>(shared + OUTPUT_AT, output + static_cast<uint64_t>(first_row) * WIDTH + head * DIMS, WIDTH);
}

// Causal, two query heads a key / value head, with the RMSNorm of queries and keys (their sums of squares: head_sums). Block: one
// query head (grid y), 16 query rows. The keys are dealt out to the block's four warps, 16 at a time, so that all four of a
// multiprocessor's tensor cores work; a warp has all its scores first, the rows' largest and the sums over the warps go through
// shared memory. A head of 128 lies there as two halves of 64, one behind the other.
FUSED_KERNEL(llm_attention, 128,
             uint32_t rows, const char* qkv, char* output, const char* head_sums, float eps, float query_scale, float* output_scale) {
    constexpr int WARPS = 4, TILE = 16, KEYS = 16, ROW = 128, PITCH = 4 * WIDTH,
                  CHUNKS = (ROWS / KEYS + WARPS - 1) / WARPS;  // CHUNKS: of 16 keys, a warp
    constexpr int SUMS_SPACING = HEAD * 4 + 16, SUMS_BYTES = TILE * SUMS_SPACING;                                             // of a warp
    constexpr int KEY_NORMS_AT = 0, LARGEST_AT = 4 * ROWS, TOTAL_AT = LARGEST_AT + WARPS * TILE * 4;
    constexpr int KEYS_AT = 1280, VALUES_AT = KEYS_AT + ROWS * ROW * 2, QUERY_AT = VALUES_AT + ROWS * ROW * 2,
                  SUMS_AT = KEYS_AT;  // the sums go where the keys were
    static_assert(WARPS * SUMS_BYTES <= VALUES_AT - KEYS_AT && TOTAL_AT + WARPS * TILE * 4 <= KEYS_AT, "shared memory");
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, quarter = lane >> 3, pair = (lane & 3) << 1;
    const uint32_t shared = shared_address(block_memory), head = blockIdx.y, kv_head = head / 2, first_row = blockIdx.x * TILE;
    const uint32_t keys = min(rows, first_row + TILE), count = (keys + KEYS - 1) / KEYS * KEYS;
    const auto row = [&](int h) { return (lane >> 2) + 8 * h; };                  // in the block
    const auto key_scale = [&](uint32_t of_row, uint32_t of_head) {
        return rsqrt_approx(fmaf(static_cast<float>(load<long long>(head_sums, (of_head * ROWS + of_row) * 8ull)), 1.f / (HEAD * kFixed), eps));
    };
    each<2>([&](auto half) {
        const char* from = qkv + half * 128; const uint32_t kv = kv_head * HEAD * 2;
        rows_in<128, ROW, TILE>(shared + QUERY_AT + half * TILE * ROW, from + static_cast<uint64_t>(first_row) * PITCH + head * HEAD * 2, PITCH);
        rows_in<128, ROW, ROWS>(shared + KEYS_AT + half * ROWS * ROW, from + QUERY_HEADS * HEAD * 2 + kv, PITCH, count);
        rows_in<128, ROW, ROWS>(shared + VALUES_AT + half * ROWS * ROW, from + (QUERY_HEADS + KEY_HEADS) * HEAD * 2 + kv, PITCH, count);
    });
    copies_end();
    each<2>([&](auto i) {
        const uint32_t key = tid + 128 * i;
        if (key < ROWS) store_shared(shared + KEY_NORMS_AT + key * 4, key_scale(key, QUERY_HEADS + kv_head));
    });
    float scale[2]; each<2>([&](auto h) { scale[h] = key_scale(first_row + row(h), head) * query_scale; });
    copies_wait<0>(); block_barrier();

    // Scores: minus infinity where a key does not count
    uint32_t q[HEAD / 16][4];
    each<HEAD / 16>([&](auto d) {
        load_matrices(q[d], shared + QUERY_AT + d / 4 * TILE * ROW + in_rows<ROW>((lane & 7) + ((quarter & 1) << 3), 2 * (d % 4) + (quarter >> 1)));
    });
    const uint32_t mine = shared + warp * KEYS * ROW; float s[CHUNKS][2][4], x[2][CHUNKS * 4]; bool live[CHUNKS];
    each<CHUNKS>([&](auto i) {
        live[i] = warp + i * WARPS < count / KEYS; each<8>([&](auto e) { s[i][e / 4][e % 4] = 0.f; });
        if (live[i])
            each<HEAD / 16>([&](auto d) {
                uint32_t b[4];
                load_matrices(b, mine + KEYS_AT + (d / 4 * ROWS + i * WARPS * KEYS) * ROW +
                                     in_rows<ROW>((lane & 7) + ((quarter >> 1) << 3), 2 * (d % 4) + (quarter & 1)));
                mma_bf16(s[i][0], q[d], b);
                mma_bf16(s[i][1], q[d], b + 2);
            });
    });
    each<CHUNKS * 2>([&](auto n) {
        constexpr int i = n / 2, e = n % 2; const uint32_t first = (warp + i * WARPS) * KEYS + pair + 8 * e;
        const float2 norm = load_shared2(shared + KEY_NORMS_AT + (live[i] ? first : pair) * 4);
        each<4>([&](auto c) {
            constexpr int h = c / 2, j = c % 2; const uint32_t key = first + j;
            x[h][4 * i + 2 * e + j] =
                key <= first_row + row(h) && key < keys ? s[i][e][2 * h + j] * scale[h] * (j ? norm.y : norm.x) : kMinusInfinity;
        });
    });
    each<2>([&](auto h) {
        float m = x[h][0]; each<CHUNKS * 4 - 1>([&](auto i) { m = fmaxf(m, x[h][i + 1]); }); m = largest_of_lanes(m, 4);
        if (pair == 0) store_shared(shared + LARGEST_AT + (warp * TILE + row(h)) * 4, m);
    });
    block_barrier();

    // Weights and sums
    float total[2], out[HEAD / 8][4]; each<HEAD / 8 * 4>([&](auto e) { out[e / 4][e % 4] = 0.f; });
    each<2>([&](auto h) {
        float m = load_shared(shared + LARGEST_AT + row(h) * 4);
        each<WARPS - 1>([&](auto w) { m = fmaxf(m, load_shared(shared + LARGEST_AT + ((w + 1) * TILE + row(h)) * 4)); });
        each<CHUNKS * 4>([&](auto i) { x[h][i] = exp2_approx(x[h][i] - m); });
        total[h] = x[h][0]; each<CHUNKS * 4 - 1>([&](auto i) { total[h] = total[h] + x[h][i + 1]; });
        total[h] = total[h] + lane_xor(total[h], 1); total[h] = total[h] + lane_xor(total[h], 2);
    });
    each<CHUNKS>([&](auto i) {
        const uint32_t a[4] = {to_bf16(x[0][4 * i], x[0][4 * i + 1]), to_bf16(x[1][4 * i], x[1][4 * i + 1]),
                               to_bf16(x[0][4 * i + 2], x[0][4 * i + 3]), to_bf16(x[1][4 * i + 2], x[1][4 * i + 3])};
        if (live[i])
            each<HEAD / 16>([&](auto d) {
                uint32_t b[4];
                load_matrices_transposed(b, mine + VALUES_AT + (d / 4 * ROWS + i * WARPS * KEYS) * ROW +
                                                in_rows<ROW>((lane & 7) + ((quarter & 1) << 3), 2 * (d % 4) + (quarter >> 1)));
                mma_bf16(out[2 * d], a, b);
                mma_bf16(out[2 * d + 1], a, b + 2);
            });
    });
    block_barrier();                                          // all are through with the keys
    each<2>([&](auto h) {
        if (pair == 0) store_shared(shared + TOTAL_AT + (warp * TILE + row(h)) * 4, total[h]);
        each<HEAD / 8>([&](auto i) {
            store_shared2(shared + SUMS_AT + warp * SUMS_BYTES + row(h) * SUMS_SPACING + (pair + 8 * i) * 4, {out[i][2 * h], out[i][2 * h + 1]});
        });
    });
    block_barrier();

    // A thread has 16 columns of a row, four threads a scale.
    const uint32_t r = tid / (HEAD / 16), piece = tid % (HEAD / 16); float sum = load_shared(shared + TOTAL_AT + r * 4), v[16];
    each<WARPS - 1>([&](auto w) { sum = sum + load_shared(shared + TOTAL_AT + ((w + 1) * TILE + r) * 4); });
    each<16>([&](auto i) { v[i] = 0.f; });
    each<WARPS * 4>([&](auto n) {
        constexpr int e = n % 4; const float4 t = load_shared4(shared + SUMS_AT + n / 4 * SUMS_BYTES + r * SUMS_SPACING + (piece * 16 + 4 * e) * 4);
        v[4 * e] = v[4 * e] + t.x; v[4 * e + 1] = v[4 * e + 1] + t.y; v[4 * e + 2] = v[4 * e + 2] + t.z; v[4 * e + 3] = v[4 * e + 3] + t.w;
    });
    const float inverse = rcp_approx(sum); each<16>([&](auto i) { v[i] = v[i] * inverse; });
    const Quantizer quantizer(largest_of_lanes(own_largest(v), 4)); uint32_t code[4];
    if (piece % 4 == 0) output_scale[(head * 2 + piece / 4) * ROWS + first_row + r] = quantizer.scale;
    each<4>([&](auto e) { code[e] = quantizer.codes(float4{v[4 * e], v[4 * e + 1], v[4 * e + 2], v[4 * e + 3]}); });
    store(output, static_cast<uint64_t>(first_row + r) * WIDTH + head * HEAD + piece * 16, uint4{code[0], code[1], code[2], code[3]});
}

}  // namespace language
}  // namespace sm89
}  // namespace groot_n17_fused
}  // namespace flash_rt
