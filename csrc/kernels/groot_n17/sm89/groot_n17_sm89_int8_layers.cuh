// The launches of a transformer layer on INT8 products (groot_n17_sm89_int8_product.cuh). Each template is the body of several
// kernels, which differ in their Shape.
#pragma once
#include "groot_n17_sm89_int8_product.cuh"

namespace flash_rt {
namespace groot_n17_fused {
namespace sm89 {

// LayerNorm behind the product: norm_c1 = weight_scale * W w, norm_c2 = weight_scale * W t + b (constants 0, 1, 2 of the product)
template <class P> FUSED_FN void normed(float (&v)[8], const P& p, uint32_t row, uint32_t col) {
    float w[8], c1[8], c2[8]; p.sums(v, row, col); p.constant(w, 0, col); p.constant(c1, 1, col); p.constant(c2, 2, col);
    const RowNorm n = p.norm(row);
    each<8>([&](auto i) { v[i] = fmaf(v[i] * w[i], n.scale, fmaf(-n.mean, c1[i], c2[i])); });
}
template <class P> FUSED_FN void with_bias(float (&v)[8], const P& p, uint32_t row, uint32_t col) {             // constants 0, 1
    float w[8], b[8]; p.sums(v, row, col); p.constant(w, 0, col); p.constant(b, 1, col); each<8>([&](auto i) { v[i] = fmaf(v[i], w[i], b[i]); });
}
FUSED_FN void store_bf16(char* to, uint64_t bytes, const float (&v)[8]) {
    store(to, bytes, uint4{to_bf16(v[0], v[1]), to_bf16(v[2], v[3]), to_bf16(v[4], v[5]), to_bf16(v[6], v[7])});
}

// LayerNorm + Q/K/V projection + bias, BF16 [row][N]
template <class S>
FUSED_FN void norm_qkv(const char* input, const char* input_scale, const Weight& weight, const float* weight_scale, const float* norm_c1,
                       const float* norm_c2, char* output, const char* input_stats, float eps) {
    Int8Product<S> p;
    p.run(input, input_scale, weight, [&] { p.keep_norms(input_stats, eps); }, weight_scale, norm_c1, norm_c2);
    p.share_sums();
    p.each_piece(0, S::TILE_M, [&](uint32_t row, uint32_t col) {
        float v[8]; normed(v, p, row, col);
        store_bf16(output, (static_cast<uint64_t>(p.row0 + row) * S::N + p.col0 + col) * 2, v);
    });
}

// LayerNorm + Q/K/V projection + bias + rotary embedding, INT8 for RunningAttentionInt8: a scale per 16 rows and head, scales
// [head of the queries, keys, values][16 rows]. Queries and keys go to output [row][column], the values to values [column][row],
// the rows of each 16 in the order 2 j, 2 j + 8, 2 j + 1, 2 j + 9 (j: 0 .. 3). A warp has 16 rows of a head, and is through with them
// by itself. The rotary embedding turns columns 2 i and 2 i + 1, a head's dimensions i and i + HEAD / 2 (the weight's rows are ordered
// so): rope [row][i], (cosine, sine). all_rows: that output and values have; first_row: of this launch's, a multiple of 16.
template <class S, int HEAD>
FUSED_FN void norm_qkv_int8(const char* input, const char* input_scale, const Weight& weight, const float* weight_scale,
                            const float* norm_c1, const float* norm_c2, char* output, char* values, float* scales, uint32_t all_rows,
                            const char* input_stats, float eps, const float2* rope) {
    using P = Int8Product<S>;
    static_assert(P::PIECES_M == 1 && 8 * P::PIECES_N == HEAD, "a warp has 16 rows of a head");
    P p; const uint32_t q = p.lane >> 2, j = p.lane & 3, column = p.col0 + p.piece_col, row = p.row0 + p.piece_row;
    const bool is_value = column >= uint32_t(2 * S::K);
    float2 turn[2][P::PIECES_N];
    if (p.multiplies()) each<2 * P::PIECES_N>([&](auto i) {
        turn[i / P::PIECES_N][i % P::PIECES_N] = is_value ? float2{1.f, 0.f}
            : load_uncached2(rope + (row + q + 8 * (i / P::PIECES_N)) * (HEAD / 2) + j + 4 * (i % P::PIECES_N)); });
    p.run(input, input_scale, weight, [&] { p.keep_norms(input_stats, eps); }, weight_scale, norm_c1, norm_c2);
    block_barrier();                                          // norms and constants are there, the stages read
    if (!p.multiplies()) return;
    float x[2][2 * P::PIECES_N];                              // of the lane's rows q, q + 8
    const RowNorm n[2] = {p.norm(p.row(0, 0)), p.norm(p.row(0, 1))};
    each<P::PIECES_N>([&](auto c) {
        const uint32_t at = p.shared + P::CONSTANTS_AT + p.column(c) * 4;
        const float2 w = load_shared2(at), c1 = load_shared2(at + S::TILE_N * 4), c2 = load_shared2(at + S::TILE_N * 8);
        each<2>([&](auto h) {
            const float a = fmaf(p.sum[0][c][2 * h] * w.x, n[h].scale, fmaf(-n[h].mean, c1.x, c2.x));
            const float b = fmaf(p.sum[0][c][2 * h + 1] * w.y, n[h].scale, fmaf(-n[h].mean, c1.y, c2.y)); const float2 t = turn[h][c];
            x[h][2 * c] = fmaf(a, t.x, -(b * t.y)); x[h][2 * c + 1] = fmaf(b, t.x, a * t.y);
        });
    });
    float largest = fmaxf(own_largest(x[0]), own_largest(x[1]));
    each<5>([&](auto i) { largest = fmaxf(largest, lane_xor(largest, 1 << i)); });
    const Quantizer quantizer(largest);
    // The warp's own kilobyte of shared memory, then 16 bytes a lane to where they belong
    const uint32_t box = p.shared + P::STAGES_AT + p.warp * (16 * HEAD);
    if (is_value)
        each<2 * P::PIECES_N>([&](auto c) {  // [column][16 rows]
            store_shared(box + (c / 2 * 8 + 2 * j + c % 2) * 16 + 4 * (q >> 1) + 2 * (q & 1),
                         static_cast<uint16_t>(quantizer.codes(x[0][c], x[1][c])));
        });
    else each<2 * P::PIECES_N>([&](auto i) {
        constexpr int h = i / P::PIECES_N, c = i % P::PIECES_N;
        store_shared(box + (q + 8 * h) * HEAD + 8 * c + 2 * j, static_cast<uint16_t>(quantizer.codes(x[h][2 * c], x[h][2 * c + 1]))); });
    warp_barrier();
    each<HEAD / 32>([&](auto n) {
        const uint32_t piece = p.lane + 32 * n; const uint4 v = load_shared_words4(box + piece * 16);
        if (is_value) store(values, static_cast<uint64_t>(column - 2 * S::K + piece) * all_rows + row, v);
        else store(output, static_cast<uint64_t>(row + piece / (HEAD / 16)) * (2 * S::K) + column + piece % (HEAD / 16) * 16, v);
    });
    if (p.lane == 0) scales[column / HEAD * (all_rows / 16) + row / 16] = quantizer.scale;
}

// LayerNorm + FFN up projection + bias + tanh-GELU, the next operand
template <class S>
FUSED_FN void norm_ffn_up(const char* input, const char* input_scale, const Weight& weight, const float* weight_scale,
                          const float* norm_c1, const float* norm_c2, const char* input_stats, float eps, const Int8Operand& output) {
    Int8Product<S> p;
    p.run(input, input_scale, weight, [&] { p.keep_norms(input_stats, eps); }, weight_scale, norm_c1, norm_c2);
    p.share_sums();
    p.each_piece(0, S::TILE_M, [&](uint32_t row, uint32_t col) {
        float v[8]; normed(v, p, row, col); each<8>([&](auto i) { v[i] = gelu(v[i]); }); put_int8<64>(output, p.row0 + row, p.col0 + col, v);
    });
}
// Projection + bias + tanh-GELU
template <class S>
FUSED_FN void project_gelu(const char* input, const char* input_scale, const Weight& weight, const float* weight_scale, const float* bias,
                           const Int8Operand& output) {
    Int8Product<S> p;
    p.run(input, input_scale, weight, [] {}, weight_scale, bias);
    p.share_sums();
    p.each_piece(0, S::TILE_M, [&](uint32_t row, uint32_t col) {
        float v[8]; with_bias(v, p, row, col); each<8>([&](auto i) { v[i] = gelu(v[i]); }); put_int8<64>(output, p.row0 + row, p.col0 + col, v);
    });
}
// Projection + bias, FP16 rows into another tensor: the first half of them from row0 on, the second from row1 on.
template <class S>
FUSED_FN void project_rows(const char* input, const char* input_scale, const Weight& weight, const float* weight_scale, const float* bias,
                           char* output, uint32_t row0, uint32_t row1) {
    Int8Product<S> p;
    p.run(input, input_scale, weight, [] {}, weight_scale, bias);
    p.share_sums();
    p.each_piece(0, S::TILE_M, [&](uint32_t row, uint32_t col) {
        float v[8]; with_bias(v, p, row, col); const uint32_t r = p.row0 + row, to = r < S::M / 2 ? row0 + r : row1 + r - S::M / 2;
        store(output, (static_cast<uint64_t>(to) * S::N + p.col0 + col) * 2,
              uint4{to_fp16(v[0], v[1]), to_fp16(v[2], v[3]), to_fp16(v[4], v[5]), to_fp16(v[6], v[7])});
    });
}

// RMSNorm + Q/K/V projection + the head norms' weights + rotary embedding, BF16 [row][N]; no bias. The RMSNorm of queries and
// keys is deferred, too: head_sums [head][row] takes the sum of squares of every query and key head, and the attention scales its
// scores. clear_head_sums: the next layer's.
template <class S, int HEAD, int QUERY_HEADS, int KEY_HEADS>
FUSED_FN void rms_qkv(const char* input, const char* input_scale, const Weight& weight, const float* weight_scale,
                      const float* head_norm_weight, char* output, const char* input_stats, float eps, char* clear_head_sums,
                      char* head_sums, const float2* rope) {
    constexpr uint32_t kTurned = (QUERY_HEADS + KEY_HEADS) * HEAD;                // columns in front of the values
    static_assert(S::TILE_N % 64 == 0, "eight lanes have half a head");
    Int8Product<S> p;
    const uint32_t which = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + p.tid;
    if (which < kTurned / HEAD * S::M / 2) store(clear_head_sums, which * 16ull, longlong2{0, 0});
    p.run(input, input_scale, weight, [&] { p.keep_norms(input_stats, eps, true); }, weight_scale, head_norm_weight);
    p.share_sums();
    p.each_piece(0, S::TILE_M, [&](uint32_t row, uint32_t col) {
        const uint32_t r = p.row0 + row, c = p.col0 + col; const bool turned = c < kTurned; const float scale = p.norm(row).scale;
        const float2* angles = rope + (turned ? r * (HEAD / 2) + (c & (HEAD - 1)) / 2 : S::M * (HEAD / 2));       // a row M: (1, 0)
        const float4 t[2] = {load<float4>(angles), load<float4>(angles, 16)};
        float v[8], w[8], squares = 0.f; p.sums(v, row, col); p.constant(w, 0, col);
        each<8>([&](auto i) { v[i] = v[i] * w[i] * scale; squares = fmaf(v[i], v[i], squares); });
        squares = sum_over_8_lanes(squares);
        add_to_counter_if(turned && (p.lane & 7) == 0, head_sums + static_cast<uint64_t>(c / HEAD * S::M + r) * 8, round_to_int64(squares * kFixed));
        p.constant(w, 1, col); each<8>([&](auto i) { v[i] = v[i] * w[i]; });
        each<4>([&](auto i) {
            const float2 a = i % 2 ? float2{t[i / 2].z, t[i / 2].w} : float2{t[i / 2].x, t[i / 2].y}; const float x = v[2 * i], y = v[2 * i + 1];
            v[2 * i] = fmaf(x, a.x, -(y * a.y)); v[2 * i + 1] = fmaf(y, a.x, x * a.y);
        });
        store_bf16(output, (static_cast<uint64_t>(r) * S::N + c) * 2, v);
    });
}

// RMSNorm + the gate and up projections of a gated FFN -> SiLU(gate) x up, an operand with a scale per 32 columns. The product's
// columns are eight of the gate, the eight of the other factor, and so on: a pair of lanes would have them, so a thread takes both.
template <class S>
FUSED_FN void rms_ffn_gate_up(const char* input, const char* input_scale, const Weight& weight, const float* weight_scale,
                              const char* input_stats, float eps, const Int8Operand& output) {
    using P = Int8Product<S>; constexpr uint32_t kAcross = S::TILE_N / 16;
    static_assert(S::TILE_N % 64 == 0, "four lanes have 32 columns of the output");
    P p;
    p.run(input, input_scale, weight, [&] { p.keep_norms(input_stats, eps, true); }, weight_scale);
    p.share_sums();
    FUSED_ROLLED for (uint32_t n = p.tid; n < S::TILE_M * kAcross; n += P::THREADS) {
        const uint32_t row = n / kAcross, col = n % kAcross * 16; const float scale = p.norm(row).scale;
        float gate[8], up[8], w[8];
        p.sums(gate, row, col); p.constant(w, 0, col); each<8>([&](auto i) { gate[i] = gate[i] * w[i] * scale; });
        p.sums(up, row, col + 8); p.constant(w, 0, col + 8); each<8>([&](auto i) { up[i] = up[i] * w[i] * scale * silu(gate[i]); });
        put_int8<32>(output, p.row0 + row, (p.col0 + col) / 2, up);
    }
}

// Output projection + bias + residual (FP16, or what `from` and `injected` hold in its place and beside it), written back. Behind
// it, unless it is the LAST: the next product's operand, residual * next_norm_weight, and the row sums of its norm. Rows from
// `rows` on do not exist: zeros.
struct ResidualOut {
    const char *from, *injected;                              // injected: with BOXES == 2
    char* residual; uint32_t rows;
    const float* next_norm_weight; Int8Operand output;
    char *output_stats, *clear_stats, *clear_end_stats;       // clear_end_stats: a second slot to clear, or null
    char* partials; uint32_t bit;                             // with PARTS > 1
};
template <class S, bool LAST = false>
FUSED_FN void add_to_residual(const char* input, const char* input_scale, const Weight& weight, const float* weight_scale,
                              const float* bias, const ResidualOut& out) {
    using P = Int8Product<S>;
    static_assert(S::TILE_N % 64 == 0 && S::BOXES >= 1, "eight lanes have a scale's columns; the residual is a box");
    P p;
    if (!LAST && blockIdx.x == 0 && p.part == 0 && p.tid < uint32_t(S::TILE_M)) {
        clear_row_sums(out.clear_stats, p.row0 + p.tid); if (out.clear_end_stats) clear_row_sums(out.clear_end_stats, p.row0 + p.tid);
    }
    const auto behind = [&] { p.bring_box(0, out.from); if constexpr (S::BOXES == 2) p.bring_box(1, out.injected); copies_wait<0>(); };
    if constexpr (LAST) p.run(input, input_scale, weight, behind, weight_scale, bias);
    else p.run(input, input_scale, weight, behind, weight_scale, bias, out.next_norm_weight);
    p.share_sums();
    if constexpr (S::PARTS > 1) p.give_sums(out.partials, out.bit);
    p.each_piece(p.part * P::OUT_M, P::OUT_M, [&](uint32_t row, uint32_t col) {
        float v[8], w[8], r[8]; const uint32_t to = p.row0 + row; const bool real = to < out.rows;
        if constexpr (S::PARTS > 1) p.take_sums(v, out.partials, out.bit, row, col); else p.sums(v, row, col);
        p.constant(w, 0, col); p.constant(r, 1, col); each<8>([&](auto i) { v[i] = fmaf(v[i], w[i], r[i]); });
        p.box(r, 0, row - p.part * P::OUT_M, col);
        if constexpr (S::BOXES == 2) { p.box(w, 1, row - p.part * P::OUT_M, col); each<8>([&](auto i) { r[i] = r[i] + w[i]; }); }
        uint32_t pair[4]; each<4>([&](auto i) {
            pair[i] = real ? to_fp16(r[2 * i] + v[2 * i], r[2 * i + 1] + v[2 * i + 1]) : 0u;
            const float2 now = from_fp16(pair[i]); r[2 * i] = now.x; r[2 * i + 1] = now.y;
        });
        store(out.residual, (static_cast<uint64_t>(to) * S::N + p.col0 + col) * 2, uint4{pair[0], pair[1], pair[2], pair[3]});
        if constexpr (!LAST) {
            float s = 0.f, s2 = 0.f; p.constant(w, 2, col);
            each<8>([&](auto i) { s = s + r[i]; s2 = fmaf(r[i], r[i], s2); v[i] = r[i] * w[i]; });
            put_int8<64>(out.output, to, p.col0 + col, v);
            s = sum_over_8_lanes(s); s2 = sum_over_8_lanes(s2); add_row_sums_if((p.lane & 7) == 0, out.output_stats, to, s, s2);
        }
    });
}

// ── The first operand of a stack, from its residual ─────────────────────
// Eight columns of a row for every thread of the launch
struct RowPiece {
    uint32_t row, col;
    FUSED_FN explicit RowPiece(int width) {
        const uint32_t n = blockIdx.x * blockDim.x + threadIdx.x;
        row = n / (width / 8);
        col = n % (width / 8) * 8;
    }
};
FUSED_FN void load_fp16(float (&x)[8], const char* at, uint64_t bytes) {
    const uint4 w = load<uint4>(at, bytes); const uint32_t v[4] = {w.x, w.y, w.z, w.w};
    each<4>([&](auto i) { const float2 y = from_fp16(v[i]); x[2 * i] = y.x; x[2 * i + 1] = y.y; });
}
FUSED_FN void load_constants(float (&x)[8], const float* at, uint32_t index) {
    each<2>([&](auto i) {
        const float4 v = load<float4>(at, (index + 4 * i) * 4ull);
        x[4 * i] = v.x;
        x[4 * i + 1] = v.y;
        x[4 * i + 2] = v.z;
        x[4 * i + 3] = v.w;
    });
}

}  // namespace sm89
}  // namespace groot_n17_fused
}  // namespace flash_rt
