// GR00T N1.7's language model (2048 wide, 16 query and 8 key / value heads of 128, gated FFN of 6144) and the VL
// self-attention behind it (32 heads of 64, FFN 8192), on up to 160 rows. The tensors of the residual end at the prompt's
// length: a box reads zeros behind it and stores nothing there; the others have 160 rows.
#include "groot_n17_fused_int8_attention.cuh"
#include "groot_n17_fused_int8_layers.cuh"

namespace flash_rt {
namespace fused {
namespace groot_n17 {
namespace language {

constexpr int ROWS = 160, WIDTH = 2048, HEAD = 128, QUERY_HEADS = 16, KEY_HEADS = 8, FFN = 6144, VL_FFN = 8192;

struct Qkv : Int8Defaults {
    static constexpr int M = ROWS, N = (QUERY_HEADS + 2 * KEY_HEADS) * HEAD, K = WIDTH, TILE_M = 80, TILE_N = 64, WARPS_M = 5,
                         WARPS_N = 2, STAGES = 4;
};
struct AttentionOutput : Int8Defaults {
    static constexpr int M = ROWS, N = WIDTH, K = WIDTH, TILE_M = 32, TILE_N = 64, WARPS_M = 2, WARPS_N = 2, STAGES = 4,
                         OUT_BYTES = 3, BOXES = 1;
};
// Two shapes in one launch, for no tile divides the rows such that all multiprocessors have the same to do: the first 96 rows in
// tiles of 96 x 128, the others in tiles of 64 x 192. That is 160 blocks of the same size, each with three warps a tensor core.
struct FfnGateUp : Int8Defaults {
    static constexpr int M = ROWS, N = 2 * FFN, K = WIDTH, TILE_M = 96, TILE_N = 128, WARPS_M = 6, WARPS_N = 2, STAGES = 2,
                         FACTORS = 2, OUT_BYTES = 1, CONSTANTS = 1;
};
struct FfnGateUpWide : FfnGateUp {
    static constexpr int TILE_M = 64, TILE_N = 192, WARPS_M = 4, WARPS_N = 3, FIRST_ROW = FfnGateUp::TILE_M,
                         FIRST_BLOCK = FfnGateUp::N / FfnGateUp::TILE_N;
};
static_assert(FfnGateUpWide::FIRST_ROW + FfnGateUpWide::TILE_M == ROWS
                  && Int8Product<FfnGateUpWide>::THREADS == Int8Product<FfnGateUp>::THREADS, "together they are all of the rows");
struct FfnDown : Int8Defaults {
    static constexpr int M = ROWS, N = WIDTH, K = FFN, TILE_M = ROWS, TILE_N = 64, WARPS_M = 2, WARPS_N = 4, STAGES = 3,
                         SCALE_COLUMNS = 32, PARTS = 5, OUT_BYTES = 3, BOXES = 1;
};
struct FfnDownDeepstack : FfnDown { static constexpr int STAGES = 2, BOXES = 2; };
struct VlQkv : Int8Defaults {
    static constexpr int M = ROWS, N = 3 * WIDTH, K = WIDTH, TILE_M = 80, TILE_N = 96, WARPS_M = 1, WARPS_N = 4, STAGES = 3;
};
struct VlFfnUp : Int8Defaults {
    static constexpr int M = ROWS, N = VL_FFN, K = WIDTH, TILE_M = 80, TILE_N = 128, WARPS_M = 5, WARPS_N = 2, STAGES = 3,
                         OUT_BYTES = 1;
};
struct VlFfnDown : FfnDown { static constexpr int K = VL_FFN, STAGES = 2, SCALE_COLUMNS = 64; };
struct VlFfnDownLast : VlFfnDown { static constexpr int OUT_BYTES = 2; };

// Weights on their way into the L2 cache while the launches beside this one leave the device memory alone: rows of 2048 bytes,
// `whole_rows` of them whole and of `part_rows` the first bytes. No launch may be behind it: it ends when all of them are there.
FUSED_KERNEL(fetch_weights, 256,
             const char* whole, uint32_t whole_rows, const char* part, uint32_t part_rows, uint32_t part_bytes) {
    let_successor_start();
    wait_for_predecessor();
    const uint32_t first = blockIdx.x * blockDim.x + threadIdx.x, threads = gridDim.x * blockDim.x;
    for (uint32_t row = first; row < whole_rows; row += threads) fetch_into_cache(whole + row * 2048ull, 2048);
    for (uint32_t row = first; row < part_rows; row += threads) fetch_into_cache(part + row * 2048ull, part_bytes);
}
FUSED_KERNEL(llm_qkv, Int8Product<Qkv>::THREADS,
             TENSOR input, TENSOR input_scale, TENSOR weight, const float* weight_scale, const float* head_norm_weight,
             TENSOR output, const char* input_stats, float eps, char* clear_head_sums, char* head_sums, const float2* rope) {
    rms_qkv<Qkv, HEAD, QUERY_HEADS, KEY_HEADS>(input, input_scale, weight, weight_scale, head_norm_weight, output, input_stats,
                                               eps, clear_head_sums, head_sums, rope);
}
// Of both stacks (the language model's bias is zero).
FUSED_KERNEL(llm_attention_output, Int8Product<AttentionOutput>::THREADS,
             TENSOR input, TENSOR input_scale, TENSOR weight, TENSOR residual, const float* weight_scale, const float* bias,
             const float* next_norm_weight, TENSOR output, char* clear_stats, float* output_scale, char* output_stats) {
    add_to_residual<AttentionOutput>(input, input_scale, weight, nullptr, weight_scale, bias,
                                     {&residual, &residual, nullptr, next_norm_weight, &output, output_scale, output_stats,
                                      clear_stats, nullptr, nullptr, nullptr}, nullptr);
}
FUSED_KERNEL(llm_ffn_up, Int8Product<FfnGateUp>::THREADS,
             TENSOR input, TENSOR input_scale, TENSOR weight, TENSOR output, TENSOR wide_input, TENSOR wide_input_scale,
             TENSOR wide_weight, TENSOR wide_output, const float* weight_scale, const char* input_stats, float eps,
             float* output_scale) {
    if (blockIdx.x < FfnGateUpWide::FIRST_BLOCK)
        rms_ffn_gate_up<FfnGateUp>(input, input_scale, weight, weight_scale, output, input_stats, eps, output_scale);
    else
        rms_ffn_gate_up<FfnGateUpWide>(wide_input, wide_input_scale, wide_weight, weight_scale, wide_output, input_stats, eps,
                                       output_scale);
}
FUSED_KERNEL(llm_ffn_down, Int8Product<FfnDown>::THREADS,
             TENSOR input, TENSOR input_scale, TENSOR weight, TENSOR residual, char* partials, uint32_t* partial_flags,
             const float* weight_scale, const float* bias, const float* next_norm_weight, TENSOR output, char* clear_stats,
             float* output_scale, char* output_stats) {
    add_to_residual<FfnDown>(input, input_scale, weight, nullptr, weight_scale, bias,
                             {&residual, &residual, nullptr, next_norm_weight, &output, output_scale, output_stats,
                              clear_stats, nullptr, partials, partial_flags}, nullptr);
}
// With a DeepStack feature added to the residual.
FUSED_KERNEL(llm_ffn_down_deepstack, Int8Product<FfnDownDeepstack>::THREADS,
             TENSOR input, TENSOR input_scale, TENSOR weight, TENSOR residual, TENSOR injected, char* partials,
             uint32_t* partial_flags, const float* weight_scale, const float* bias, const float* next_norm_weight,
             TENSOR output, char* clear_stats, float* output_scale, char* output_stats) {
    add_to_residual<FfnDownDeepstack>(input, input_scale, weight, nullptr, weight_scale, bias,
                                      {&residual, &residual, &injected, next_norm_weight, &output, output_scale, output_stats,
                                       clear_stats, nullptr, partials, partial_flags}, nullptr);
}

FUSED_KERNEL(vlsa_qkv, Int8Product<VlQkv>::THREADS,
             TENSOR input, TENSOR input_scale, TENSOR weight, const float* weight_scale, const float* norm_c1,
             const float* norm_c2, TENSOR output, const char* input_stats, float eps) {
    norm_qkv<VlQkv>(input, input_scale, weight, weight_scale, norm_c1, norm_c2, output, input_stats, eps);
}
FUSED_KERNEL(vlsa_ffn_up, Int8Product<VlFfnUp>::THREADS,
             TENSOR input, TENSOR input_scale, TENSOR weight, const float* weight_scale, const float* norm_c1,
             const float* norm_c2, TENSOR output, const char* input_stats, float eps, float* output_scale) {
    norm_ffn_up<VlFfnUp>(input, input_scale, weight, nullptr, weight_scale, norm_c1, norm_c2, output, input_stats, eps,
                         output_scale, nullptr);
}
FUSED_KERNEL(vlsa_ffn_down, Int8Product<VlFfnDown>::THREADS,
             TENSOR input, TENSOR input_scale, TENSOR weight, TENSOR residual, char* partials, uint32_t* partial_flags,
             const float* weight_scale, const float* bias, const float* next_norm_weight, TENSOR output, char* clear_stats,
             float* output_scale, char* output_stats) {
    add_to_residual<VlFfnDown>(input, input_scale, weight, nullptr, weight_scale, bias,
                               {&residual, &residual, nullptr, next_norm_weight, &output, output_scale, output_stats,
                                clear_stats, nullptr, partials, partial_flags}, nullptr);
}
// Behind the last layer: the residual only (the backbone's output).
FUSED_KERNEL(vlsa_ffn_down_last, Int8Product<VlFfnDownLast>::THREADS,
             TENSOR input, TENSOR input_scale, TENSOR weight, TENSOR residual, char* partials, uint32_t* partial_flags,
             const float* weight_scale, const float* bias) {
    add_to_residual<VlFfnDownLast, true>(input, input_scale, weight, nullptr, weight_scale, bias,
                                         {&residual, &residual, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                          partials, partial_flags}, nullptr);
}

// ── The first operand of each stack ─────────────────────────────────────
// Rows from `rows` on become zeros. With NORM the residual is first the LayerNorm of `input`, and is written.
template <bool NORM>
FUSED_FN void first_operand(uint32_t rows, char* clear_stats, char* clear_end_stats, const char* input, const char* input_stats,
                            float eps, const float* next_norm_weight, const float* norm_weight, const float* norm_bias,
                            char* residual, float* output_scale, int8_t* output, char* output_stats) {
    let_successor_start();
    const RowPiece at(WIDTH / 64);
    const uint32_t tid = threadIdx.x, column = at.column();
    const bool real = at.row < rows;
    const uint64_t from = (static_cast<uint64_t>(real ? at.row : 0) * WIDTH + column) * 2;
    float w[4][4], nw[4][4], nb[4][4], r[16], x[16];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        load_constants(w[e], next_norm_weight, column + 16 * e);
        if (NORM) { load_constants(nw[e], norm_weight, column + 16 * e); load_constants(nb[e], norm_bias, column + 16 * e); }
    }
    FUSED_KEEP_LOADS_ABOVE();
    wait_for_predecessor();
    if (blockIdx.x == 0 && tid < ROWS) clear_row_sums(clear_stats, tid);
    if (clear_end_stats != nullptr && blockIdx.x == 1 && tid < ROWS) clear_row_sums(clear_end_stats, tid);
    RowNorm norm = {0.f, 0.f};
    if (NORM) norm = row_norm(row_moments(input_stats, real ? at.row : 0, WIDTH), eps);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        float v[4];
        load_fp16(v, input, from + 32 * e);
        if (NORM) {
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = fmaf(fmaf(v[i], norm.scale, -norm.mean), nw[e][i], nb[e][i]);
            const uint2 pairs = {to_fp16(v[0], v[1]), to_fp16(v[2], v[3])};
            if (real) store<uint2>(residual, from + 32 * e, pairs);
            const float2 a = from_fp16(pairs.x), b = from_fp16(pairs.y);
            v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) { r[4 * e + i] = v[i] * (real ? 1.f : 0.f); x[4 * e + i] = r[4 * e + i] * w[e][i]; }
    }
    store_operand(at, x, output, output_scale, WIDTH, ROWS);
    const float2 sums = sum_and_squares(r);
    if (at.quad == 0) add_row_sums(output_stats, at.row, sums.x, sums.y);
}

FUSED_KERNEL(llm_first_norm, 256,
             uint32_t rows, char* clear_stats, char* clear_end_stats, const char* input, const float* next_norm_weight,
             float* output_scale, int8_t* output, char* output_stats) {
    first_operand<false>(rows, clear_stats, clear_end_stats, input, nullptr, 0.f, next_norm_weight, nullptr, nullptr, nullptr,
                         output_scale, output, output_stats);
}
FUSED_KERNEL(vlsa_first_norm, 256,
             uint32_t rows, char* clear_stats, const char* input, const char* input_stats, float eps,
             const float* next_norm_weight, const float* norm_weight, const float* norm_bias, char* residual,
             float* output_scale, int8_t* output, char* output_stats) {
    first_operand<true>(rows, clear_stats, nullptr, input, input_stats, eps, next_norm_weight, norm_weight, norm_bias, residual,
                        output_scale, output, output_stats);
}

// ── Attention ───────────────────────────────────────────────────────────
// Every query sees every one of the `rows` keys. Block: one head of 64, 32 query rows, two warps. The keys and values come 32
// rows at a time, each such chunk with a copy barrier of its own behind the queries'.
FUSED_KERNEL(vlsa_attention, 64,
             uint32_t rows, TENSOR keys_values, TENSOR query, TENSOR output, float query_scale, float* output_scale) {
    constexpr int DIMS = 64, TILE = 32, CHUNK = 32, STRIDE = SwizzledRows::STRIDE;
    constexpr int KEYS_AT = 1024, VALUES_AT = KEYS_AT + ROWS * STRIDE, QUERY_AT = VALUES_AT + ROWS * STRIDE,
                  OUTPUT_AT = QUERY_AT + TILE * STRIDE;
    let_successor_start();
    const uint32_t tid = threadIdx.x, shared = shared_address(stages), head = blockIdx.y, first_row = blockIdx.x * TILE;
    const uint32_t chunks = (rows + CHUNK - 1) / CHUNK, chunk_here = shared + 8;
    if (tid == 0) {
#pragma unroll
        for (int i = 0; i <= ROWS / CHUNK; ++i) barrier_init(shared + 8 * i, 1);
        barrier_init_fence();
    }
    FUSED_KEEP_LOADS_ABOVE();
    wait_for_predecessor();
    if (tid == 0) {
        barrier_expect(shared, TILE * STRIDE);
        copy_box_in(shared + QUERY_AT, query, head * DIMS * 2, first_row, shared);
#pragma unroll
        for (uint32_t i = 0; i < ROWS / CHUNK; ++i)
            if (i < chunks) {
                const uint32_t here = chunk_here + 8 * i;
                barrier_expect(here, CHUNK * STRIDE * 2);
                copy_box_in(shared + KEYS_AT + i * CHUNK * STRIDE, keys_values, (WIDTH + head * DIMS) * 2, i * CHUNK, here);
                copy_box_in(shared + VALUES_AT + i * CHUNK * STRIDE, keys_values, (2 * WIDTH + head * DIMS) * 2, i * CHUNK, here);
            }
    }
    block_barrier();
    barrier_wait(shared, 0);
    RunningAttention<CHUNK, SwizzledRows> attention;
    const uint32_t lane = attention.lane, quarter = attention.quarter;
#pragma unroll
    for (int d = 0; d < DIMS / 16; ++d)
        load_matrices(attention.query[d], shared + QUERY_AT
                          + SwizzledRows::at((tid >> 5) * 16 + (lane & 7) + ((quarter & 1) << 3), 2 * d + (quarter >> 1)));
#pragma unroll 1
    for (uint32_t i = 0; i < chunks; ++i) {
        barrier_wait(chunk_here + 8 * i, 0);
        attention.take(shared + KEYS_AT + i * CHUNK * STRIDE, shared + VALUES_AT + i * CHUNK * STRIDE,
                       [&](int, uint32_t key, float s) { return i * CHUNK + key < rows ? s * query_scale : kMinusInfinity; });
    }
    attention.put(shared + OUTPUT_AT, output_scale + head * ROWS, first_row);
    shared_to_copy_fence();
    block_barrier();
    if (tid == 0) {
        copy_box_out(output, head * DIMS, first_row, shared + OUTPUT_AT);
        copies_out_wait();
    }
}

// Causal, two query heads a key / value head, with the RMSNorm of queries and keys (their sums of squares: head_sums).
// Block: one query head, 16 query rows. The keys are dealt out to the block's four warps, 16 at a time, so that all four of a
// multiprocessor's tensor-core partitions work; a warp has all its scores first, the rows' largest and the sums over the
// warps go through shared memory. The values are sent for when queries and keys have landed: all blocks read at the same
// moment, and the scores need only those two.
FUSED_KERNEL(llm_attention, 128,
             uint32_t rows, TENSOR keys_values, TENSOR query, TENSOR output, const char* head_sums, float eps, float query_scale,
             float* output_scale) {
    constexpr int WARPS = 4, TILE = 16, KEYS = 16, BOX = 32, STRIDE = SwizzledRows::STRIDE;
    constexpr int CHUNKS = (ROWS / KEYS + WARPS - 1) / WARPS;                    // of 16 keys, a warp
    constexpr int SUMS_SPACING = HEAD * 4 + 32;                                  // eight rows at once: in different banks
    constexpr int SUMS_BYTES = TILE * SUMS_SPACING;                              // of a warp
    constexpr int KEY_NORMS_AT = 16, LARGEST_AT = KEY_NORMS_AT + 4 * ROWS, TOTAL_AT = LARGEST_AT + WARPS * TILE * 4;
    constexpr int KEYS_AT = 2048, VALUES_AT = KEYS_AT + ROWS * STRIDE * 2, QUERY_AT = VALUES_AT + ROWS * STRIDE * 2,
                  OUTPUT_AT = QUERY_AT + TILE * STRIDE * 2, SUMS_AT = KEYS_AT;    // the sums go where the keys were
    static_assert(WARPS * SUMS_BYTES <= VALUES_AT - KEYS_AT && TOTAL_AT + WARPS * TILE * 4 <= KEYS_AT, "shared memory");
    let_successor_start();
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, quarter = lane >> 3, pair = (lane & 3) << 1;
    const uint32_t shared = shared_address(stages), head = blockIdx.y, kv_head = head / 2, first_row = blockIdx.x * TILE;
    const uint32_t keys = min(rows, first_row + TILE), boxes = (keys + BOX - 1) / BOX;
    const uint32_t values_here = shared + 8;                                     // their copy barrier; the other one is at `shared`
    const auto row = [&](int h) { return (lane >> 2) + 8 * h; };                 // in the block
    const auto key_scale = [&](uint32_t of_row, uint32_t of_head) {
        const int64_t s = load<long long>(head_sums, (of_head * ROWS + of_row) * 8);
        return rsqrt_approx(fmaf(static_cast<float>(s), 1.f / (HEAD * kFixed), eps));
    };
    // The head's keys or values, from column `column` of keys_values on, as many rows as the block's queries see
    const auto copy_rows_in = [&](int to, uint32_t column, uint32_t here) {
#pragma unroll
        for (uint32_t i = 0; i < ROWS / BOX; ++i)
            if (i < boxes)
#pragma unroll
                for (int half = 0; half < 2; ++half)
                    copy_box_in(shared + to + (half * ROWS + i * BOX) * STRIDE, keys_values, (column + 64 * half) * 2, i * BOX,
                                here);
    };
    if (tid == 0) { barrier_init(shared, 1); barrier_init(values_here, 1); barrier_init_fence(); }
    FUSED_KEEP_LOADS_ABOVE();
    wait_for_predecessor();
    if (tid == 0) {
        barrier_expect(shared, boxes * (BOX * STRIDE * 2) + TILE * STRIDE * 2);
#pragma unroll
        for (int half = 0; half < 2; ++half)
            copy_box_in(shared + QUERY_AT + half * TILE * STRIDE, query, (head * HEAD + 64 * half) * 2, first_row, shared);
        copy_rows_in(KEYS_AT, (QUERY_HEADS + kv_head) * HEAD, shared);
    }
#pragma unroll
    for (uint32_t key = tid; key < ROWS; key += 128)
        store_shared(shared + KEY_NORMS_AT + key * 4, key_scale(key, QUERY_HEADS + kv_head));
    float scale[2];
    FUSED_FOR_HALVES(h) scale[h] = key_scale(first_row + row(h), head) * query_scale;
    block_barrier();
    barrier_wait(shared, 0);
    if (tid == 0) {
        barrier_expect(values_here, boxes * (BOX * STRIDE * 2));
        copy_rows_in(VALUES_AT, (QUERY_HEADS + KEY_HEADS + kv_head) * HEAD, values_here);
    }

    // Scores: minus infinity where a key does not count
    uint32_t q[HEAD / 16][4];
#pragma unroll
    for (int d = 0; d < HEAD / 16; ++d)
        load_matrices(q[d], shared + QUERY_AT + d / 4 * TILE * STRIDE
                                + SwizzledRows::at((lane & 7) + ((quarter & 1) << 3), 2 * (d % 4) + (quarter >> 1)));
    const uint32_t mine = warp * KEYS * STRIDE;
    float s[CHUNKS][2][4], x[2][CHUNKS * 4];
    bool live[CHUNKS];
#pragma unroll
    for (int i = 0; i < CHUNKS; ++i) {
        live[i] = warp + i * WARPS < (keys + KEYS - 1) / KEYS;
#pragma unroll
        for (int e = 0; e < 8; ++e) s[i][e / 4][e % 4] = kMinusInfinity;
        if (live[i]) {
#pragma unroll
            for (int e = 0; e < 8; ++e) s[i][e / 4][e % 4] = 0.f;
#pragma unroll
            for (int d = 0; d < HEAD / 16; ++d) {
                uint32_t b[4];
                load_matrices(b, shared + mine + KEYS_AT + (d / 4 * ROWS + i * WARPS * KEYS) * STRIDE
                                     + SwizzledRows::at((lane & 7) + ((quarter >> 1) << 3), 2 * (d % 4) + (quarter & 1)));
                mma_bf16(s[i][0], q[d], b); mma_bf16(s[i][1], q[d], b + 2);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < CHUNKS; ++i) {
        const uint32_t first = (warp + i * WARPS) * KEYS + pair;
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const float2 norm = load_shared2(shared + KEY_NORMS_AT + (live[i] ? first : pair) * 4 + 32 * e);
            FUSED_FOR_HALVES(h) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const uint32_t key = first + 8 * e + j;
                    const float v = s[i][e][2 * h + j] * scale[h] * (j ? norm.y : norm.x);
                    x[h][4 * i + 2 * e + j] = key <= first_row + row(h) && key < ROWS ? v : kMinusInfinity;
                }
            }
        }
    }
    FUSED_FOR_HALVES(h) {
        float m = x[h][0];
#pragma unroll
        for (int i = 1; i < CHUNKS * 4; ++i) m = fmaxf(m, x[h][i]);
        m = fmaxf(m, lane_xor(m, 1)); m = fmaxf(m, lane_xor(m, 2));
        if (pair == 0) store_shared(shared + LARGEST_AT + (warp * TILE + row(h)) * 4, m);
    }
    block_barrier();

    // Weights and sums
    float total[2], out[HEAD / 8][4];
    FUSED_FOR_HALVES(h) {
        float m = load_shared(shared + LARGEST_AT + row(h) * 4);
#pragma unroll
        for (int w = 1; w < WARPS; ++w) m = fmaxf(m, load_shared(shared + LARGEST_AT + (w * TILE + row(h)) * 4));
#pragma unroll
        for (int i = 0; i < CHUNKS * 4; ++i) x[h][i] = exp2_approx(x[h][i] - m);
        total[h] = x[h][0];
#pragma unroll
        for (int i = 1; i < CHUNKS * 4; ++i) total[h] = total[h] + x[h][i];
        total[h] = total[h] + lane_xor(total[h], 1); total[h] = total[h] + lane_xor(total[h], 2);
    }
#pragma unroll
    for (int e = 0; e < HEAD / 8 * 4; ++e) out[e / 4][e % 4] = 0.f;
    barrier_wait(values_here, 0);
#pragma unroll
    for (int i = 0; i < CHUNKS; ++i) {
        const uint32_t a[4] = {to_bf16(x[0][4 * i], x[0][4 * i + 1]), to_bf16(x[1][4 * i], x[1][4 * i + 1]),
                               to_bf16(x[0][4 * i + 2], x[0][4 * i + 3]), to_bf16(x[1][4 * i + 2], x[1][4 * i + 3])};
        if (live[i])
#pragma unroll
            for (int d = 0; d < HEAD / 16; ++d) {
                uint32_t b[4];
                const uint32_t in_box = SwizzledRows::at((lane & 7) + ((quarter & 1) << 3), 2 * (d % 4) + (quarter >> 1));
                load_matrices_transposed(b, shared + mine + VALUES_AT + (d / 4 * ROWS + i * WARPS * KEYS) * STRIDE + in_box);
                mma_bf16(out[2 * d], a, b); mma_bf16(out[2 * d + 1], a, b + 2);
            }
    }
    FUSED_FOR_HALVES(h) {
        if (pair == 0) store_shared(shared + TOTAL_AT + (warp * TILE + row(h)) * 4, total[h]);
#pragma unroll
        for (int i = 0; i < HEAD / 8; ++i)
            store_shared2(shared + SUMS_AT + warp * SUMS_BYTES + row(h) * SUMS_SPACING + (pair + 8 * i) * 4,
                          {out[i][2 * h], out[i][2 * h + 1]});
    }
    block_barrier();

    // A thread has 16 columns of a row, four threads a scale.
    const uint32_t r = tid / (HEAD / 16), piece = tid % (HEAD / 16);
    float sum = load_shared(shared + TOTAL_AT + r * 4), v[16];
#pragma unroll
    for (int w = 1; w < WARPS; ++w) sum = sum + load_shared(shared + TOTAL_AT + (w * TILE + r) * 4);
#pragma unroll
    for (int w = 0; w < WARPS; ++w)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float4 t = load_shared4(shared + SUMS_AT + w * SUMS_BYTES + r * SUMS_SPACING + (piece * 16 + 4 * e) * 4);
            const float add[4] = {t.x, t.y, t.z, t.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) v[4 * e + i] = w == 0 ? add[i] : v[4 * e + i] + add[i];
        }
    const float inverse = rcp_approx(sum);
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = v[i] * inverse;
    const Quantizer quantizer(largest_magnitude(v));
    if (piece % 4 == 0) output_scale[(head * 2 + piece / 4) * ROWS + first_row + r] = quantizer.scale;
#pragma unroll
    for (int e = 0; e < 4; ++e)
        store_shared(shared + OUTPUT_AT + r * HEAD + piece * 16 + 4 * e, quantizer.codes(v[4 * e], v[4 * e + 1])
                                                                            | quantizer.codes(v[4 * e + 2], v[4 * e + 3]) << 16);
    shared_to_copy_fence();
    block_barrier();
    if (tid == 0) {
        copy_box_out(output, head * HEAD, first_row, shared + OUTPUT_AT);
        copies_out_wait();
    }
}

}  // namespace language
}  // namespace groot_n17
}  // namespace fused
}  // namespace flash_rt
