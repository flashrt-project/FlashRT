// SPDX-License-Identifier: Apache-2.0
// Passes of a batch of Pi0.5 samples in train_isomorphic. See the header.
#include "pi05_iso_batch.cuh"

#include <cstddef>
#include <cstdint>

#include "pi05/pi05_rope_bf16.cuh"

namespace flash_rt {
namespace pi05_iso_batch {
namespace {

inline bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }

// A row of the projection is `heads` query heads, K and V, head_dim wide each.
__global__ void __launch_bounds__(256)
qkv_split_rope_slab_kernel(const __nv_bfloat16* __restrict__ qkv, const __nv_bfloat16* __restrict__ rope,
                           __nv_bfloat16* __restrict__ Q, __nv_bfloat16* __restrict__ K,
                           __nv_bfloat16* __restrict__ V, const int* __restrict__ offsets, int rows,
                           int rows_per_sample, int slab, int heads, int head_dim) {
    const int head_chunks = head_dim / 8;
    const int row_chunks = (heads + 2) * head_chunks;
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= rows * row_chunks) return;
    const int row = idx / row_chunks, c = idx % row_chunks;
    const int section = c / head_chunks, in = c % head_chunks;
    const int sample = row / rows_per_sample;
    const size_t kv_row = static_cast<size_t>(sample) * slab + (offsets ? offsets[sample] : 0) + (row - sample * rows_per_sample);
    const __nv_bfloat16* src = qkv + static_cast<size_t>(row) * row_chunks * 8 + c * 8;
    if (section <= heads) {
        const uint4 v = pi05_rope_bf16::rope_chunk(src, rope + static_cast<size_t>(row) * head_dim + in * 8);
        __nv_bfloat16* dst = section < heads ? Q + static_cast<size_t>(row) * heads * head_dim + c * 8
                                             : K + kv_row * head_dim + in * 8;
        *reinterpret_cast<uint4*>(dst) = v;
    } else {
        *reinterpret_cast<uint4*>(V + kv_row * head_dim + in * 8) = *reinterpret_cast<const uint4*>(src);
    }
}

// One thread a (row, head, j): the pair (2j, 2j + 1) to (j, j + hd/2).
__global__ void __launch_bounds__(256)
keys_model_order_kernel(const uint32_t* __restrict__ src, __nv_bfloat16* __restrict__ dst, long long pairs, int half) {
    const long long i = static_cast<long long>(blockIdx.x) * 256 + threadIdx.x;
    if (i >= pairs) return;
    const long long head = i / half;
    const int j = static_cast<int>(i - head * half);
    const uint32_t p = src[i];
    __nv_bfloat16* out = dst + head * 2 * half;
    out[j] = __ushort_as_bfloat16(static_cast<unsigned short>(p & 0xffffu));
    out[j + half] = __ushort_as_bfloat16(static_cast<unsigned short>(p >> 16));
}

}  // namespace

int keys_model_order(const __nv_bfloat16* src, __nv_bfloat16* dst, long long rows, int heads, int head_dim,
                     cudaStream_t stream) {
    if (rows < 1 || heads < 1 || head_dim < 2 || (head_dim & 1) || (reinterpret_cast<uintptr_t>(src) & 3u)) return REFUSED;
    const long long pairs = rows * heads * (head_dim / 2);
    keys_model_order_kernel<<<static_cast<unsigned>((pairs + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<const uint32_t*>(src), dst, pairs, head_dim / 2);
    return static_cast<int>(cudaGetLastError());
}

int qkv_split_rope_slab(const __nv_bfloat16* qkv, const __nv_bfloat16* rope, __nv_bfloat16* Q,
                        __nv_bfloat16* K, __nv_bfloat16* V, const int* offsets, int samples,
                        int rows_per_sample, int slab, int heads, int head_dim, cudaStream_t stream) {
    if (samples < 1 || rows_per_sample < 1 || slab < rows_per_sample || heads < 1 || head_dim < 8 || (head_dim & 7) ||
        !aligned16(qkv) || !aligned16(rope) || !aligned16(Q) || !aligned16(K) || !aligned16(V))
        return REFUSED;
    const long long rows = static_cast<long long>(samples) * rows_per_sample;
    const long long chunks = rows * (heads + 2) * (head_dim / 8);
    if (chunks > 0x7fffffffLL) return REFUSED;
    qkv_split_rope_slab_kernel<<<static_cast<unsigned>((chunks + 255) / 256), 256, 0, stream>>>(
        qkv, rope, Q, K, V, offsets, static_cast<int>(rows), rows_per_sample, slab, heads, head_dim);
    return static_cast<int>(cudaGetLastError());
}

}  // namespace pi05_iso_batch
}  // namespace flash_rt
