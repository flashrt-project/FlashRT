// SPDX-License-Identifier: Apache-2.0
// The kernels of stated arithmetic behind plain entry points. See the header.
#include "shared_arith.cuh"

#include "attention.cuh"
#include "linear.cuh"
#include "vision_attention.cuh"

namespace flash_rt {
namespace shared_arith_kernels {

int linear_ordered(const void* x, bool x_bf16, const float* w, const float* bias, float* out,
                   long long rows, int in_features, int out_features, int lanes, cudaStream_t stream) {
    if (x_bf16) {
        return static_cast<int>(shared_arith::linear_ordered(
            static_cast<const uint16_t*>(x), w, bias, out, rows, in_features, out_features, lanes, stream));
    }
    return static_cast<int>(shared_arith::linear_ordered(
        static_cast<const float*>(x), w, bias, out, rows, in_features, out_features, lanes, stream));
}

int silu(const float* in, float* out, long long n, cudaStream_t stream) {
    return static_cast<int>(shared_arith::silu(in, out, n, stream));
}

int euler_step(const float* x, const float* v, float dt, float* out, uint16_t* out_bf16,
               long long n, cudaStream_t stream) {
    return static_cast<int>(shared_arith::euler_step(x, v, dt, out, out_bf16, n, stream));
}

int affine_step(const float* x, const float* v, const float* eps, const float* a, const float* b,
                const float* sigma, float* out, uint16_t* out_bf16, long long n, cudaStream_t stream) {
    return static_cast<int>(shared_arith::affine_step(x, v, eps, a, b, sigma, out, out_bf16, n, stream));
}

int widen_bf16(const uint16_t* in, float* out, long long n, cudaStream_t stream) {
    return static_cast<int>(shared_arith::widen_bf16(in, out, n, stream));
}

int attention(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out, const int* counts,
              int count, float scale, int groups, int minor, int rows, int head_dim, long long q_group,
              long long kv_group, bool pairs, cudaStream_t stream) {
    shared_arith::AttentionArgs a;
    a.pairs = pairs ? 1 : 0;
    a.q = q, a.k = k, a.v = v, a.out = out, a.counts = counts, a.count = count;
    a.q_group = q_group, a.kv_group = kv_group;
    a.groups = groups, a.minor = minor, a.rows = rows, a.head_dim = head_dim;
    a.c = shared_arith::scale_log2e(scale);
    if (head_dim > 80 && head_dim <= 256) return static_cast<int>(shared_arith::attention<256>(a, stream));
    if (head_dim <= 80) return static_cast<int>(shared_arith::attention<80>(a, stream));
    return static_cast<int>(cudaErrorInvalidValue);
}

int attention_view(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out, const int* counts,
                   int count, float scale, int groups, int minor, int rows, int head_dim, long long q_group,
                   long long kv_group, bool pairs, uint16_t* w, float* l, float* t, float* m, float* l_seg,
                   float* a_seg, int w_pitch, int seg_pitch, int spread, int block_rows, cudaStream_t stream) {
    shared_arith::AttentionArgs a;
    a.pairs = pairs ? 1 : 0;
    a.q = q, a.k = k, a.v = v, a.out = out, a.counts = counts, a.count = count;
    a.w_out = w, a.l_out = l, a.t_out = t, a.m_out = m, a.ls_out = l_seg, a.a_out = a_seg;
    a.w_pitch = w_pitch, a.seg_pitch = seg_pitch, a.spread = spread, a.block_rows = block_rows;
    a.q_group = q_group, a.kv_group = kv_group;
    a.groups = groups, a.minor = minor, a.rows = rows, a.head_dim = head_dim;
    a.c = shared_arith::scale_log2e(scale);
    if (head_dim > 80 && head_dim <= 256) return static_cast<int>(shared_arith::attention<256>(a, stream));
    if (head_dim <= 80) return static_cast<int>(shared_arith::attention<80>(a, stream));
    return static_cast<int>(cudaErrorInvalidValue);
}

bool attention_launch_available(int spread, int block_rows) {
    return shared_arith::attention_launch_available<256>(spread, block_rows);
}

int attention_form(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out, const int* counts,
                   int count, float scale, int groups, int minor, int rows, int head_dim, long long q_group,
                   long long kv_group, bool pairs, int form, cudaStream_t stream) {
    shared_arith::AttentionArgs a;
    a.pairs = pairs ? 1 : 0;
    a.q = q, a.k = k, a.v = v, a.out = out, a.counts = counts, a.count = count;
    a.q_group = q_group, a.kv_group = kv_group;
    a.groups = groups, a.minor = minor, a.rows = rows, a.head_dim = head_dim;
    a.c = shared_arith::scale_log2e(scale);
    a.form = form;
    if (head_dim > 80 && head_dim <= 256) return static_cast<int>(shared_arith::attention<256>(a, stream));
    if (head_dim <= 80) return static_cast<int>(shared_arith::attention<80>(a, stream));
    return static_cast<int>(cudaErrorInvalidValue);
}

int vision_attention(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out, float* row_m,
                     float* row_l, float scale, int batch, int tokens, int heads, int head_dim,
                     cudaStream_t stream) {
    return static_cast<int>(shared_arith::vision_attention::forward(
        q, k, v, out, row_m, row_l, scale, batch, tokens, heads, head_dim,
        static_cast<long long>(heads) * head_dim, stream));
}

}  // namespace shared_arith_kernels
}  // namespace flash_rt
