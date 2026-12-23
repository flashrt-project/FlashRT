// The launches of a transformer layer on INT8 products (int8_product.cuh). Each template is the body of several
// kernels, which differ in their Shape.
#pragma once
#include "groot_n17_fused_int8_product.cuh"

namespace flash_rt {
namespace groot_n17_fused {

// LayerNorm + Q/K/V projection + bias, BF16 output. HEAD > 0: queries and keys rotated by position; a head's columns 2 i and
// 2 i + 1 are its dimensions i and i + HEAD / 2 (the weight's rows are ordered so). rope [row][i]: (cosine, sine), and a
// row M with (1, 0) for the values.
template <class S, int HEAD>
FUSED_FN void norm_qkv(TensorMap const& input, TensorMap const& input_scale, TensorMap const& weight, const char* rows_ready_in,
                       const float* weight_scale, const float* norm_c1, const float* norm_c2, TensorMap const& output,
                       const char* input_stats, float eps, const float2* rope, char* rows_ready_out) {
    using P = Int8Product<S>;
    P p;
    p.start(weight);
    p.keep_constants(weight_scale, norm_c1, norm_c2);
    FUSED_KEEP_LOADS_ABOVE();
    p.wait(rows_ready_in, input, input_scale);
    const BlockNorm<P> norm(p, input_stats, eps);
    p.run(input, input_scale, weight);
    FUSED_FOR_PIECES(P, r, c) {
        const Piece y = norm(p, r, c);
        const uint32_t col = p.col0 + p.column(c);
        const bool value = col >= 2 * S::K;
        FUSED_FOR_HALVES(h) {
            if constexpr (HEAD > 0) {
                const uint32_t row = p.row0 + p.row(r, h);
                const uint32_t angle = (value || row >= S::M ? S::M : row) * (HEAD / 2) + (value ? 0 : (col & (HEAD - 1)) >> 1);
                p.put(r, h, c, rotated(y.half[h], rope[angle]));
            } else {
                p.put(r, h, c, to_bf16(y.half[h].x, y.half[h].y));
            }
        }
    }
    p.finish(rows_ready_out, [&] { copy_box_out(output, p.col0 >> 1, p.row0, p.output_at()); });
}

// LayerNorm + FFN up projection + bias + tanh-GELU, INT8 output.
template <class S>
FUSED_FN void norm_ffn_up(TensorMap const& input, TensorMap const& input_scale, TensorMap const& weight,
                          const char* rows_ready_in, const float* weight_scale, const float* norm_c1, const float* norm_c2,
                          TensorMap const& output, const char* input_stats, float eps, float* output_scale,
                          char* rows_ready_out) {
    using P = Int8Product<S>;
    P p;
    p.start(weight);
    p.keep_constants(weight_scale, norm_c1, norm_c2);
    FUSED_KEEP_LOADS_ABOVE();
    p.wait(rows_ready_in, input, input_scale);
    const BlockNorm<P> norm(p, input_stats, eps);
    p.run(input, input_scale, weight);
    float x[P::OUT_PIECES][2][2 * P::PIECES_N];
    FUSED_FOR_PIECES(P, r, c) {
        const Piece y = norm(p, r, c);
        FUSED_FOR_HALVES(h) { x[r][h][2 * c] = gelu(y.half[h].x); x[r][h][2 * c + 1] = gelu(y.half[h].y); }
    }
    put_operand<64>(p, x, p.output_at(), S::TILE_N, output_scale);
    p.finish(rows_ready_out, [&] { copy_box_out(output, p.col0, p.row0, p.output_at()); });
}

// RMSNorm + Q/K/V projection + the head norms' weights + rotary embedding, BF16 output; no bias. The RMSNorm of queries and
// keys is deferred, too: head_sums [row][head] takes the sum of squares of every query and key head, and the attention
// scales its scores. clear_head_sums: the next layer's.
constexpr int kHeadSumsStride = 256;                          // bytes a row
template <class S, int HEAD, int QUERY_HEADS, int KEY_HEADS>
FUSED_FN void rms_qkv(TensorMap const& input, TensorMap const& input_scale, TensorMap const& weight, const float* weight_scale,
                      const float* head_norm_weight, TensorMap const& output, const char* input_stats, float eps,
                      char* clear_head_sums, char* head_sums, const float2* rope) {
    using P = Int8Product<S>;
    constexpr int kSharing = 64 / (8 * P::PIECES_N);          // warps a block of 64 columns, half a head, is shared by
    P p;
    p.start(weight);
    p.keep_constants(weight_scale, head_norm_weight);
    FUSED_KEEP_LOADS_ABOVE();
    p.wait(nullptr, input, input_scale);
    const uint32_t which = (blockIdx.y * gridDim.x + blockIdx.x) * P::THREADS + p.tid;
    if (which < S::M * kHeadSumsStride / 16) store<longlong2>(clear_head_sums, which * 16, longlong2{0, 0});
    const BlockRms<P> norm(p, input_stats, eps);
    p.run(input, input_scale, weight);
    Piece y[P::OUT_PIECES][P::PIECES_N];
    FUSED_FOR_PIECES(P, r, c) y[r][c] = norm(p, r, c);
    const uint32_t warp_n = p.piece_col / (P::PIECES_N * 8), head = (p.col0 + p.piece_col) / HEAD;
    const auto place = [&](int r, int h, int w) { return p.output_at(P::OUTPUT_BYTES) + (p.row(r, h) * S::WARPS_N + w) * 4; };
    static_assert(S::TILE_N == 64 && S::WARPS_N == kSharing, "a block of threads has 64 columns");
#pragma unroll
    for (int r = 0; r < P::OUT_PIECES; ++r)
        FUSED_FOR_HALVES(h) {
            float s = 0.f;
#pragma unroll
            for (int c = 0; c < P::PIECES_N; ++c) {
                s = fmaf(y[r][c].half[h].x, y[r][c].half[h].x, s); s = fmaf(y[r][c].half[h].y, y[r][c].half[h].y, s);
            }
            s = s + lane_xor(s, 1); s = s + lane_xor(s, 2);
            if (p.computes && (p.lane & 3) == 0) store_shared(place(r, h, warp_n), s);
        }
    block_barrier();
#pragma unroll
    for (int r = 0; r < P::OUT_PIECES; ++r)
        FUSED_FOR_HALVES(h) {
            float s = load_shared(place(r, h, 0));
#pragma unroll
            for (int w = 1; w < kSharing; ++w) s = s + load_shared(place(r, h, w));
            if (p.computes && (p.lane & 3) == 0 && warp_n == 0 && head < QUERY_HEADS + KEY_HEADS)
                add_to_counter(head_sums + static_cast<uint64_t>((p.row0 + p.row(r, h)) * kHeadSumsStride + head * 8),
                               round_to_int64(s * kFixed));
        }
    FUSED_FOR_PIECES(P, r, c) {
        const uint32_t col = p.col0 + p.column(c);
        const bool value = col >= (QUERY_HEADS + KEY_HEADS) * HEAD;
        const float2 w = p.constant(1, c);
        FUSED_FOR_HALVES(h) {
            const uint32_t angle = (value ? S::M : p.row0 + p.row(r, h)) * (HEAD / 2) + (value ? 0 : (col & (HEAD - 1)) >> 1);
            p.put(r, h, c, rotated({y[r][c].half[h].x * w.x, y[r][c].half[h].y * w.y}, rope[angle]));
        }
    }
    p.finish(nullptr, [&] { copy_box_out(output, p.col0 >> 1, p.row0, p.output_at()); });
}

// RMSNorm + the gate and up projections of a gated FFN -> SiLU(gate) x up, INT8 output with a scale per row and 32 columns.
// The product's columns are eight of the gate, the eight of the other factor, and so on.
template <class S>
FUSED_FN void rms_ffn_gate_up(TensorMap const& input, TensorMap const& input_scale, TensorMap const& weight,
                              const float* weight_scale, TensorMap const& output, const char* input_stats, float eps,
                              float* output_scale) {
    using P = Int8Product<S>;
    static_assert(S::FACTORS == 2 && P::PIECES_N % 2 == 0, "pairs of pieces");
    P p;
    p.start(weight);
    p.keep_constants(weight_scale);
    FUSED_KEEP_LOADS_ABOVE();
    p.wait(nullptr, input, input_scale);
    const BlockRms<P> norm(p, input_stats, eps);
    p.run(input, input_scale, weight);
    float x[P::OUT_PIECES][2][P::PIECES_N];
#pragma unroll
    for (int r = 0; r < P::OUT_PIECES; ++r)
#pragma unroll
        for (int c = 0; c < P::PIECES_N; c += 2) {
            const Piece gate = norm(p, r, c), up = norm(p, r, c + 1);
            FUSED_FOR_HALVES(h) {
                x[r][h][c] = up.half[h].x * silu(gate.half[h].x); x[r][h][c + 1] = up.half[h].y * silu(gate.half[h].y);
            }
        }
    put_operand<32>(p, x, p.output_at(), S::TILE_N / 2, output_scale);
    p.finish(nullptr, [&] { copy_box_out(output, p.col0 >> 1, p.row0, p.output_at()); });
}

// Output projection + bias + residual (FP16, or what `from` and `injected` hold in its place and beside it), written back.
// Behind it, unless it is the LAST: the next product's operand, residual * next_norm_weight, and the row sums of its norm.
struct ResidualOut {
    TensorMap const* residual;                                // written
    TensorMap const* from;                                    // read: the residual, or another tensor
    TensorMap const* injected;                                // added, with BOXES == 2
    const float* next_norm_weight; TensorMap const* output; float* output_scale;
    char *output_stats, *clear_stats, *clear_end_stats;       // clear_end_stats: a second slot to clear, or null
    char* partials; uint32_t* partial_flags;                  // with PARTS > 1
};
template <class S, bool LAST = false>
FUSED_FN void add_to_residual(TensorMap const& input, TensorMap const& input_scale, TensorMap const& weight,
                              const char* rows_ready_in, const float* weight_scale, const float* bias, const ResidualOut out,
                              char* rows_ready_out) {
    using P = Int8Product<S>;
    P p;
    p.start(weight);
    if constexpr (LAST) p.keep_constants(weight_scale, bias);
    else p.keep_constants(weight_scale, bias, out.next_norm_weight);
    FUSED_KEEP_LOADS_ABOVE();
    if constexpr (S::BOXES == 2) p.wait(rows_ready_in, input, input_scale, *out.from, *out.injected);
    else p.wait(rows_ready_in, input, input_scale, *out.from);
    if constexpr (!LAST) {                                    // its own rows: every reader of the slot is in front of it by rows
        if (blockIdx.x == 0 && p.part == 0 && p.tid < S::TILE_M && p.row0 + p.tid < S::M)
            clear_row_sums(out.clear_stats, p.row0 + p.tid);
        if (out.clear_end_stats != nullptr && blockIdx.x == 1 && blockIdx.y == 0)
#pragma unroll
            for (uint32_t row = p.tid; row < S::M; row += P::THREADS) clear_row_sums(out.clear_end_stats, row);
    }
    p.run(input, input_scale, weight);
    if constexpr (S::PARTS > 1) p.add_parts(out.partials, out.partial_flags);
    p.boxes_wait();
    float residual[P::OUT_PIECES][2][2 * P::PIECES_N], x[P::OUT_PIECES][2][2 * P::PIECES_N];
    FUSED_FOR_PIECES(P, r, c) {
        const Piece y = with_bias(p, r, c);
        const float2 w = LAST ? float2{0.f, 0.f} : p.constant(2, c);
        FUSED_FOR_HALVES(h) {
            float2 o = p.box(0, r, h, c);
            if constexpr (S::BOXES == 2) { const float2 more = p.box(1, r, h, c); o = {o.x + more.x, o.y + more.y}; }
            const uint32_t pair = to_fp16(o.x + y.half[h].x, o.y + y.half[h].y);
            p.put(r, h, c, pair);
            const float2 now = from_fp16(pair);
            residual[r][h][2 * c] = now.x; residual[r][h][2 * c + 1] = now.y;
            x[r][h][2 * c] = now.x * w.x; x[r][h][2 * c + 1] = now.y * w.y;
        }
    }
    if constexpr (!LAST)
        put_operand<64>(p, x, p.output_at(P::BOX_BYTES), S::TILE_N, out.output_scale, residual, out.output_stats);
    p.finish(rows_ready_out, [&] {
        copy_box_out(*out.residual, p.col0 >> 1, p.row0, p.output_at());
        if constexpr (!LAST) copy_box_out(*out.output, p.col0, p.row0, p.output_at(P::BOX_BYTES));
    });
}

// Projection + bias + tanh-GELU, INT8 output.
template <class S>
FUSED_FN void project_gelu(TensorMap const& input, TensorMap const& input_scale, TensorMap const& weight,
                           const float* weight_scale, const float* bias, TensorMap const& output, float* output_scale) {
    using P = Int8Product<S>;
    P p;
    p.start(weight);
    p.keep_constants(weight_scale, bias);
    FUSED_KEEP_LOADS_ABOVE();
    p.wait(nullptr, input, input_scale);
    p.run(input, input_scale, weight);
    float x[P::OUT_PIECES][2][2 * P::PIECES_N];
    FUSED_FOR_PIECES(P, r, c) {
        const Piece y = with_bias(p, r, c);
        FUSED_FOR_HALVES(h) { x[r][h][2 * c] = gelu(y.half[h].x); x[r][h][2 * c + 1] = gelu(y.half[h].y); }
    }
    put_operand<64>(p, x, p.output_at(), S::TILE_N, output_scale);
    p.finish(nullptr, [&] { copy_box_out(output, p.col0, p.row0, p.output_at()); });
}

// Projection + bias, FP16 rows into another tensor: the first half of them from row0 on, the second from row1 on.
template <class S>
FUSED_FN void project_rows(TensorMap const& input, TensorMap const& input_scale, TensorMap const& weight,
                           const float* weight_scale, const float* bias, TensorMap const& output, uint32_t row0, uint32_t row1) {
    using P = Int8Product<S>;
    constexpr int kHalf = S::M / 2;
    static_assert(S::TILE_M == S::M || S::TILE_M == kHalf, "a block has one of the halves, or both");
    P p;
    p.start(weight);
    p.keep_constants(weight_scale, bias);
    FUSED_KEEP_LOADS_ABOVE();
    p.wait(nullptr, input, input_scale);
    p.run(input, input_scale, weight);
    FUSED_FOR_PIECES(P, r, c) {
        const Piece y = with_bias(p, r, c);
        FUSED_FOR_HALVES(h) p.put(r, h, c, to_fp16(y.half[h].x, y.half[h].y));
    }
    p.finish(nullptr, [&] {
        copy_box_out(output, p.col0 >> 1, p.row0 == 0 ? row0 : row1, p.output_at());
        if (S::TILE_M == S::M) copy_box_out(output, p.col0 >> 1, row1, p.output_at(kHalf * S::TILE_N * 2));
    });
}

// ── The first operand of a stack, from its residual ─────────────────────
// A warp quantizes 8 rows x 64 columns: a lane has columns 4 j .. 4 j + 3 (j: its number % 4) of each 16.
struct RowPiece {
    uint32_t row, block, group, quad;                         // block: of 64 columns; group: rows; quad: j
    FUSED_FN explicit RowPiece(int blocks_per_row) {
        const uint32_t tid = threadIdx.x, piece = blockIdx.x * (blockDim.x / 32) + (tid >> 5);
        group = piece / blocks_per_row * 8 + ((tid & 31) >> 2); block = piece % blocks_per_row; quad = tid & 3; row = group;
    }
    FUSED_FN uint32_t column() const { return (block << 6) + (quad << 2); }
};
// x: the lane's 16 values in order -> codes [row][width] and the scale [block][row]
FUSED_FN void store_operand(const RowPiece& at, const float (&x)[16], int8_t* codes, float* scales, int width, int rows) {
    const Quantizer q(largest_magnitude(x));
    if (at.quad == 0) scales[static_cast<uint64_t>(at.block) * rows + at.row] = q.scale;
    int8_t* to = codes + static_cast<uint64_t>(at.row) * width + at.column();
#pragma unroll
    for (int e = 0; e < 4; ++e)
        store<uint32_t>(to, 16 * e, q.codes(x[4 * e], x[4 * e + 1]) | q.codes(x[4 * e + 2], x[4 * e + 3]) << 16);
}
FUSED_FN void load_fp16(float (&x)[4], const void* at, uint64_t bytes) {
    const uint2 w = load<uint2>(at, bytes);
    const float2 a = from_fp16(w.x), b = from_fp16(w.y);
    x[0] = a.x; x[1] = a.y; x[2] = b.x; x[3] = b.y;
}
FUSED_FN void load_constants(float (&x)[4], const float* at, uint64_t index) {
    const float4 v = load<float4>(at, index * 4);
    x[0] = v.x; x[1] = v.y; x[2] = v.z; x[3] = v.w;
}

}  // namespace groot_n17_fused
}  // namespace flash_rt
