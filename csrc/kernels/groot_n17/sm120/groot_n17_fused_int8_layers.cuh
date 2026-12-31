// The launches of a transformer layer on INT8 products (int8_product.cuh). Each template is the body of several
// kernels, which differ in their Shape.
#pragma once
#include "groot_n17_fused_int8_product.cuh"

namespace flash_rt {
namespace fused {
namespace groot_n17 {

// The BF16 pairs a lane puts out. They are stored behind the last load: a load from shared memory cannot pass a store in front
// of it, and piece by piece every one would be waited for.
template <class P>
struct Pairs {
    uint32_t of[P::OUT_PIECES][P::PIECES_N][2];
    FUSED_FN void put(const P& p) const { FUSED_FOR_PIECES(P, r, c) FUSED_FOR_HALVES(h) p.put(r, h, c, of[r][c][h]); }
};

// The rotary embedding of a lane's outputs, read in front of the wait. A head's columns 2 i and 2 i + 1 are its
// dimensions i and i + HEAD / 2 (the weight's rows are ordered so). rope [row][i]: (cosine, sine), and a row M with (1, 0) for
// the values, the columns from `values` on.
template <class P, int HEAD>
struct Angles {
    float2 of[P::OUT_PIECES][P::PIECES_N][2];
    FUSED_FN Angles(const P& p, const float2* rope, uint32_t values) {
        FUSED_FOR_PIECES(P, r, c) {
            const uint32_t col = p.col0 + p.column(c), i = col >= values ? 0 : (col & (HEAD - 1)) >> 1;
            FUSED_FOR_HALVES(h) {
                const uint32_t row = p.row0 + p.row(r, h);
                of[r][c][h] = rope[(col >= values || row >= P::S::M ? P::S::M : row) * (HEAD / 2) + i];
            }
        }
    }
    FUSED_FN uint64_t seen() const {
        uint64_t x = 0;
        FUSED_FOR_PIECES(P, r, c) FUSED_FOR_HALVES(h) x ^= bits(of[r][c][h].x) ^ bits(of[r][c][h].y);
        return x;
    }
    FUSED_FN float2 turned(float2 v, int r, int c, int h) const {
        const float2 t = of[r][c][h];
        return {fmaf(v.x, t.x, -(v.y * t.y)), fmaf(v.y, t.x, v.x * t.y)};
    }
};
// LayerNorm + Q/K/V projection + bias, BF16 output
template <class S>
FUSED_FN void norm_qkv(TensorMap const& input, TensorMap const& input_scale, TensorMap const& weight, const float* weight_scale,
                       const float* norm_c1, const float* norm_c2, TensorMap const& output, const char* input_stats, float eps) {
    using P = Int8Product<S>;
    P p;
    p.start(weight);
    p.keep_constants(weight_scale, norm_c1, norm_c2);
    FUSED_KEEP_LOADS_ABOVE();
    p.wait(nullptr, input, input_scale);
    BlockNorm<P> norm(p, input_stats, eps);
    p.run(input, input_scale, weight);
    norm.behind(p);
    Pairs<P> out;
    FUSED_FOR_PIECES(P, r, c) {
        const Piece y = norm(p, r, c);
        FUSED_FOR_HALVES(h) out.of[r][c][h] = to_bf16(y.half[h].x, y.half[h].y);
    }
    out.put(p);
    p.finish(nullptr, [&] { p.copy_pairs_out(output); });
}

// The same with queries and keys rotated by position and INT8 output for RunningAttentionInt8: a scale per 16 rows and head,
// scales [head of the queries, keys, values][16 rows]. Queries and keys go to output [row][column], the values to
// values [column][row], the rows of each 16 in the order 2 j, 2 j + 8, 2 j + 1, 2 j + 9 (j: 0 .. 3).
template <class S, int HEAD>
FUSED_FN void norm_qkv_int8(TensorMap const& input, TensorMap const& input_scale, TensorMap const& weight,
                            const char* tiles_ready_in, const float* weight_scale, const float* norm_c1, const float* norm_c2,
                            TensorMap const& output, TensorMap const& values, float* scales, const char* input_stats, float eps,
                            const float2* rope, char* tiles_ready_out) {
    using P = Int8Product<S>;
    static_assert(P::OUT_PIECES == 1 && 8 * P::PIECES_N == HEAD, "a warp has 16 rows of a head");
    P p;
    p.start(weight);
    p.keep_constants(weight_scale, norm_c1, norm_c2);
    const Angles<P, HEAD> angles(p, rope, 2 * S::K);
    FUSED_KEEP_ABOVE(angles.seen());
    p.wait(tiles_ready_in, input, input_scale);
    BlockNorm<P> norm(p, input_stats, eps);
    p.run(input, input_scale, weight);
    norm.behind(p);
    float x[2][2 * P::PIECES_N];                              // of the lane's rows q, q + 8
#pragma unroll
    for (int c = 0; c < P::PIECES_N; ++c) {
        const Piece y = norm(p, 0, c);
        FUSED_FOR_HALVES(h) {
            const float2 v = angles.turned(y.half[h], 0, c, h);
            x[h][2 * c] = v.x; x[h][2 * c + 1] = v.y;
        }
    }
    float largest = fmaxf(own_largest(x[0]), own_largest(x[1]));
#pragma unroll
    for (int o = 1; o < 32; o *= 2) largest = fmaxf(largest, lane_xor(largest, o));
    const Quantizer quantizer(largest);
    const uint32_t q = p.lane >> 2, j = p.lane & 3, group = p.piece_row >> 4;
    const bool is_value = p.col0 >= 2 * S::K;
    if (p.computes) {                                         // (a branch around all of the stores: not one for each)
        if (is_value) {
            const uint32_t to = p.output_at() + (p.piece_col + 2 * j) * 64 + ((group ^ j) << 4) + 4 * (q >> 1) + 2 * (q & 1);
#pragma unroll
            for (int c = 0; c < 2 * P::PIECES_N; ++c)
                store_shared(to + (c / 2 * 8 + c % 2) * 64, static_cast<uint16_t>(quantizer.codes(x[0][c], x[1][c])));
        } else {
#pragma unroll
            for (int i = 0; i < 2 * P::PIECES_N; ++i) {
                const int h = i / P::PIECES_N, c = i % P::PIECES_N;
                const uint32_t at = p.piece_col + 8 * c;
                store_shared(p.output_at() + in_box<S::TILE_N, P::OUT_M>(p.piece_row + q, q, at >> 4) + (at & 15) + 2 * j
                                 + 8 * h * S::TILE_N,
                             static_cast<uint16_t>(quantizer.codes(x[h][2 * c], x[h][2 * c + 1])));
            }
        }
        if (p.lane == 0) scales[(p.col0 + p.piece_col) / HEAD * (S::M / 16) + p.row0 / 16 + group] = quantizer.scale;
    }
    p.finish(tiles_ready_out, [&] {
        if (is_value) copy_box_out(values, p.row0, p.col0 - 2 * S::K, p.output_at());
        else copy_box_out(output, p.col0, p.row0, p.output_at());
    });
}

// LayerNorm + FFN up projection + bias + tanh-GELU, INT8 output.
template <class S>
FUSED_FN void norm_ffn_up(TensorMap const& input, TensorMap const& input_scale, TensorMap const& weight,
                          const char* tiles_ready_in, const float* weight_scale, const float* norm_c1, const float* norm_c2,
                          TensorMap const& output, const char* input_stats, float eps, float* output_scale,
                          char* tiles_ready_out) {
    using P = Int8Product<S>;
    P p;
    p.start(weight);
    p.keep_constants(weight_scale, norm_c1, norm_c2);
    FUSED_KEEP_LOADS_ABOVE();
    p.wait(tiles_ready_in, input, input_scale);
    BlockNorm<P> norm(p, input_stats, eps);
    p.run(input, input_scale, weight);
    norm.behind(p);
    float x[P::OUT_PIECES][2][2 * P::PIECES_N];
    FUSED_FOR_PIECES(P, r, c) {
        const Piece y = norm(p, r, c);
        FUSED_FOR_HALVES(h) { x[r][h][2 * c] = gelu(y.half[h].x); x[r][h][2 * c + 1] = gelu(y.half[h].y); }
    }
    put_operand<64, S::TILE_N>(p, x, p.output_at(), output_scale);
    p.finish(tiles_ready_out, [&] { copy_box_out(output, p.col0, p.row0, p.output_at()); });
}

// RMSNorm + Q/K/V projection + the head norms' weights + rotary embedding, BF16 output; no bias. The RMSNorm of queries and
// keys is deferred, too: head_sums [head][row] takes the sum of squares of every query and key head, and the attention
// scales its scores. clear_head_sums: the next layer's.
template <class S, int HEAD, int QUERY_HEADS, int KEY_HEADS>
FUSED_FN void rms_qkv(TensorMap const& input, TensorMap const& input_scale, TensorMap const& weight, const float* weight_scale,
                      const float* head_norm_weight, TensorMap const& output, const char* input_stats, float eps,
                      char* clear_head_sums, char* head_sums, const float2* rope) {
    using P = Int8Product<S>;
    constexpr int kGroups = P::PIECES_N / 2, kSums = S::WARPS_N * kGroups;  // squares are added up by 16 columns: a warp's, a row's
    P p;
    p.start(weight);
    p.keep_constants(weight_scale, head_norm_weight);
    const Angles<P, HEAD> angles(p, rope, (QUERY_HEADS + KEY_HEADS) * HEAD);
    FUSED_KEEP_ABOVE(angles.seen());
    p.wait(nullptr, input, input_scale);
    const uint32_t which = (blockIdx.y * gridDim.x + blockIdx.x) * P::THREADS + p.tid;
    if (which < (QUERY_HEADS + KEY_HEADS) * S::M / 2) store<longlong2>(clear_head_sums, which * 16, longlong2{0, 0});
    const BlockRms<P> norm(p, input_stats, eps);
    p.run(input, input_scale, weight);
    Piece y[P::OUT_PIECES][P::PIECES_N];
    FUSED_FOR_PIECES(P, r, c) y[r][c] = norm(p, r, c);
    const uint32_t warp_n = p.piece_col / (P::PIECES_N * 8), head = (p.col0 + p.piece_col) / HEAD;
    const auto place = [&](int r, int h, int w) { return p.output_at(P::OUTPUT_BYTES) + (p.row(r, h) * kSums + w) * 4; };
    static_assert(S::TILE_N == 64 && kSums == 4, "a block of threads has 64 columns, half a head");
#pragma unroll
    for (int r = 0; r < P::OUT_PIECES; ++r)
        FUSED_FOR_HALVES(h) {
            float s[kGroups];
#pragma unroll
            for (int g = 0; g < kGroups; ++g) {
                s[g] = 0.f;
#pragma unroll
                for (int c = 2 * g; c < 2 * g + 2; ++c) {
                    const float2 v = y[r][c].half[h];
                    s[g] = fmaf(v.x, v.x, s[g]); s[g] = fmaf(v.y, v.y, s[g]);
                }
                s[g] = s[g] + lane_xor(s[g], 1); s[g] = s[g] + lane_xor(s[g], 2);
            }
#pragma unroll
            for (int g = 0; g < kGroups; ++g)
                store_shared_if(p.computes && (p.lane & 3) == 0, place(r, h, warp_n * kGroups + g), s[g]);
        }
    block_barrier();
    int64_t squares[P::OUT_PIECES][2];                        // first all of them, so that the conversions overlap
#pragma unroll
    for (int r = 0; r < P::OUT_PIECES; ++r)
        FUSED_FOR_HALVES(h) {
            float s = load_shared(place(r, h, 0));
#pragma unroll
            for (int w = 1; w < kSums; ++w) s = s + load_shared(place(r, h, w));
            squares[r][h] = round_to_int64(s * kFixed);
        }
    const bool adds = p.computes && (p.lane & 3) == 0 && head < QUERY_HEADS + KEY_HEADS;
#pragma unroll
    for (int r = 0; r < P::OUT_PIECES; ++r)                   // the warps that share the head take turns
        FUSED_FOR_HALVES(h)
            add_to_counter_if(adds && warp_n == uint32_t(2 * r + h) % S::WARPS_N,
                              head_sums + static_cast<uint64_t>(head * S::M + p.row0 + p.row(r, h)) * 8, squares[r][h]);
    Pairs<P> out;
    FUSED_FOR_PIECES(P, r, c) {
        const float2 w = p.constant(1, c);
        FUSED_FOR_HALVES(h) {
            const float2 v = angles.turned({y[r][c].half[h].x * w.x, y[r][c].half[h].y * w.y}, r, c, h);
            out.of[r][c][h] = to_bf16(v.x, v.y);
        }
    }
    out.put(p);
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
    put_operand<32, S::TILE_N / 2>(p, x, p.output_at(), output_scale);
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
                              const char* tiles_ready_in, const float* weight_scale, const float* bias, const ResidualOut out,
                              char* tiles_ready_out) {
    using P = Int8Product<S>;
    P p;
    p.start(weight);
    if constexpr (LAST) p.keep_constants(weight_scale, bias);
    else p.keep_constants(weight_scale, bias, out.next_norm_weight);
    FUSED_KEEP_LOADS_ABOVE();
    if constexpr (S::BOXES == 2) p.wait(tiles_ready_in, input, input_scale, *out.from, *out.injected);
    else p.wait(tiles_ready_in, input, input_scale, *out.from);
    if constexpr (P::BY_TILES) p.run(input, input_scale, weight);              // behind it every reader of the slot is through
    if constexpr (!LAST) {
        if (blockIdx.x == 0 && p.part == 0 && p.tid < S::TILE_M && p.row0 + p.tid < S::M)
            clear_row_sums(out.clear_stats, p.row0 + p.tid);
        if (out.clear_end_stats != nullptr && blockIdx.x == 1 && blockIdx.y == 0)
#pragma unroll
            for (uint32_t row = p.tid; row < S::M; row += P::THREADS) clear_row_sums(out.clear_end_stats, row);
    }
    if constexpr (!P::BY_TILES) p.run(input, input_scale, weight);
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
        put_operand<64, S::TILE_N>(p, x, p.output_at(P::BOX_BYTES), out.output_scale, residual, out.output_stats);
    p.finish(tiles_ready_out, [&] {
        p.copy_pairs_out(*out.residual);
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
    put_operand<64, S::TILE_N>(p, x, p.output_at(), output_scale);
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

}  // namespace groot_n17
}  // namespace fused
}  // namespace flash_rt
