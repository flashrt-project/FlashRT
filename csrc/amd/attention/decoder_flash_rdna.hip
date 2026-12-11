// ================================================================
// FlashRT AMD -- fused BF16 decoder GQA (RDNA, wave32)
// Portions of the split-key online-softmax variant are adapted from Comfy
// Kitchen's Apache-2.0 HIP flash-decode implementation.
//
// BF16 GQA contract:
//   Q [Sq, Hq, 256] BF16, Sq <= 16, Hq <= 16
//   K/V [Skv, 1, 256] BF16, Skv <= 2048
//   O [Sq, Hq, 256] BF16
// K/V have one shared head, while each output workgroup owns one (query, head)
// row. The row-owned comparison path is limited to Skv <= 1024 because it
// materializes scores in LDS; the production split-key path covers 2048.
// The valid mask is the union [0, valid_prefix) U [suffix_start, Skv),
// which represents both compact KV and the padded prefix-plus-decoder layout.
//
// Two implementations share the same raw-pointer ABI:
//
//   split-key (production): eight waves traverse disjoint KV rows. Each lane
//   owns eight contiguous head dimensions, computes its partial QK dot, and
//   updates an online-softmax/PV accumulator. One LDS exchange combines the
//   eight independently normalized wave results. KeysPerIteration controls
//   per-wave load ILP and is fixed when a HIP graph is captured.
//
//   row-owned (comparison/fallback): 256 threads stage Q, write all scores to
//   LDS, normalize them with wave32 reductions, then stream V by output
//   dimension. It uses more barriers but is useful as an independent native
//   implementation and can win in a hot-cache microbenchmark.
//
// Both paths accumulate in FP32 and write BF16 once. They allocate no global
// workspace, launch no reduction kernel, use no atomics, and are safe for HIP
// graph capture and replay.
//
// gfx1100 builds (FLASHRT_AMD_RDNA3) add a third, WMMA row-tile kernel used by
// the RDNA 3 attention backend. All Sq * Hq query rows attend to the single
// K/V head, so one workgroup owns a tile of 16 complete query rows and reuses
// every K/V tile across them instead of re-reading K/V once per row. It walks
// only the valid logical keys of the mask union, which makes the padded
// layout cost the same as the compact one. See the section at the end of
// this file for the ownership argument that keeps in-place calls race-free.
// ================================================================

#include "../kernels/common_hip_rdna.h"

#if defined(FLASHRT_AMD_RDNA3)
#include <hip/hip_ext.h>
#endif

#include <cfloat>
#include <cmath>
#include <stdexcept>

namespace {

constexpr int kAttentionThreads = 256;
constexpr int kAttentionDim = 256;
constexpr int kAttentionMaxQuery = 16;
// The row-owned comparison kernel materializes every score in LDS, so keep
// its original 1024-row allocation.  The production split-key kernel streams
// K/V and can cover the CDNA decoder contract without increasing LDS or
// changing the <=1024 hot specialization.
constexpr int kAttentionRowMaxKv = 1024;
constexpr int kAttentionSplitMaxKv = 2048;
constexpr int kAttentionMaxWaves = kAttentionThreads / FLASHRT_RDNA_WAVE_SIZE;

struct alignas(16) Bf16x8Rdna {
  __hip_bfloat162 p0;
  __hip_bfloat162 p1;
  __hip_bfloat162 p2;
  __hip_bfloat162 p3;
};

using Bf16Vec8Rdna = __bf16 __attribute__((ext_vector_type(8)));
using FloatVec8Rdna = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ FloatVec8Rdna
load_bf16x8_rdna(const __hip_bfloat16 *source) {
  const Bf16Vec8Rdna raw = *reinterpret_cast<const Bf16Vec8Rdna *>(source);
  FloatVec8Rdna result;
#pragma unroll
  for (int index = 0; index < 8; ++index) {
    result[index] = static_cast<float>(raw[index]);
  }
  return result;
}

__device__ __forceinline__ float attention_wave_sum_rdna(float value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_xor(value, offset, FLASHRT_RDNA_WAVE_SIZE);
  }
  return value;
}

constexpr int kSplitKeyWaves = 8;

// ── Split-key online-softmax kernel ──
// Every wave computes a locally normalized partial. The final correction by
// exp2(local_max - global_max) makes the merge algebraically equivalent to a
// single online-softmax traversal.
template <int KeysPerIteration>
__global__
__launch_bounds__(kSplitKeyWaves *FLASHRT_RDNA_WAVE_SIZE) void attention_decoder_gqa_splitkey_rdna_kernel(
    const __hip_bfloat16 *__restrict__ query,
    const __hip_bfloat16 *__restrict__ key,
    const __hip_bfloat16 *__restrict__ value,
    __hip_bfloat16 *__restrict__ output, int query_rows, int kv_rows,
    int query_heads, int valid_prefix, int suffix_start, float scale_log2) {
  const int head = blockIdx.x;
  const int query_row = blockIdx.y;
  const int wave = threadIdx.x / FLASHRT_RDNA_WAVE_SIZE;
  const int lane = threadIdx.x & (FLASHRT_RDNA_WAVE_SIZE - 1);

  const FloatVec8Rdna query_values = load_bf16x8_rdna(
      query +
      (static_cast<size_t>(query_row) * query_heads + head) * kAttentionDim +
      lane * 8);
  FloatVec8Rdna output_values = {0.0f, 0.0f, 0.0f, 0.0f,
                                 0.0f, 0.0f, 0.0f, 0.0f};
  float running_max = -FLT_MAX / 4.0f;
  float running_sum = 0.0f;

  constexpr int key_stride = kSplitKeyWaves * KeysPerIteration;
  for (int key_start = wave * KeysPerIteration; key_start < kv_rows;
       key_start += key_stride) {
    FloatVec8Rdna key_values[KeysPerIteration];
    FloatVec8Rdna value_values[KeysPerIteration];
#pragma unroll
    for (int item = 0; item < KeysPerIteration; ++item) {
      const int key_row = key_start + item;
      const int clamped_row = key_row < kv_rows ? key_row : kv_rows - 1;
      const size_t offset =
          static_cast<size_t>(clamped_row) * kAttentionDim + lane * 8;
      key_values[item] = load_bf16x8_rdna(key + offset);
      value_values[item] = load_bf16x8_rdna(value + offset);
    }

#pragma unroll
    for (int item = 0; item < KeysPerIteration; ++item) {
      const int key_row = key_start + item;
      const bool valid = key_row < kv_rows &&
                         (key_row < valid_prefix || key_row >= suffix_start);
#if defined(FLASHRT_AMD_RDNA3)
      // The gfx1100 workspace fallback must also exclude NaNs in padding.
      if (!valid) {
        continue;
      }
#endif
      float score = 0.0f;
#pragma unroll
      for (int dim = 0; dim < 8; ++dim) {
        score = fmaf(query_values[dim], key_values[item][dim], score);
      }
      score = attention_wave_sum_rdna(score) * scale_log2;
      const float masked_score = valid ? score : -FLT_MAX / 4.0f;
      const float next_max = fmaxf(running_max, masked_score);
      const float correction = exp2f(running_max - next_max);
      const float probability = valid ? exp2f(score - next_max) : 0.0f;
      running_sum = fmaf(running_sum, correction, probability);
#pragma unroll
      for (int dim = 0; dim < 8; ++dim) {
        output_values[dim] = fmaf(output_values[dim], correction,
                                  probability * value_values[item][dim]);
      }
      running_max = next_max;
    }
  }

  __shared__ float maxima[kSplitKeyWaves];
  __shared__ float denominators[kSplitKeyWaves];
  __shared__ float partial_output[kSplitKeyWaves][kAttentionDim];
  if (lane == 0) {
    maxima[wave] = running_max;
    denominators[wave] = running_sum;
  }
#pragma unroll
  for (int dim = 0; dim < 8; ++dim) {
    partial_output[wave][lane * 8 + dim] = output_values[dim];
  }
  __syncthreads();

  if (wave != 0) {
    return;
  }
  float maximum = maxima[0];
#pragma unroll
  for (int other_wave = 1; other_wave < kSplitKeyWaves; ++other_wave) {
    maximum = fmaxf(maximum, maxima[other_wave]);
  }
  float denominator = 0.0f;
  FloatVec8Rdna accumulated = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int other_wave = 0; other_wave < kSplitKeyWaves; ++other_wave) {
    const float correction = exp2f(maxima[other_wave] - maximum);
    denominator = fmaf(denominators[other_wave], correction, denominator);
#pragma unroll
    for (int dim = 0; dim < 8; ++dim) {
      accumulated[dim] = fmaf(partial_output[other_wave][lane * 8 + dim],
                              correction, accumulated[dim]);
    }
  }
  const float inverse_denominator = 1.0f / denominator;
  __hip_bfloat16 *destination =
      output +
      (static_cast<size_t>(query_row) * query_heads + head) * kAttentionDim +
      lane * 8;
#pragma unroll
  for (int dim = 0; dim < 8; ++dim) {
    destination[dim] = __float2bfloat16(accumulated[dim] * inverse_denominator);
  }
}

// ── Row-owned LDS-score kernel ──
// Phase A stages Q and computes one QK score per thread-owned KV row.
// Phase B normalizes the LDS score vector. Phase C assigns one output
// dimension to each thread and streams the corresponding V column.
__global__
__launch_bounds__(kAttentionThreads) void attention_decoder_gqa_rdna_kernel(
    const __hip_bfloat16 *__restrict__ query,
    const __hip_bfloat16 *__restrict__ key,
    const __hip_bfloat16 *__restrict__ value,
    __hip_bfloat16 *__restrict__ output, int query_rows, int kv_rows,
    int query_heads, int valid_prefix, int suffix_start, float scale) {
  const int head = blockIdx.x;
  const int query_row = blockIdx.y;
  const int tid = threadIdx.x;

  __shared__ float query_lds[kAttentionDim];
  __shared__ float scores[kAttentionRowMaxKv];
  // Block reductions broadcast without a trailing barrier. Keep their
  // scratch separate so a faster wave cannot overwrite unread maxima.
  __shared__ float wave_maxima[kAttentionMaxWaves];
  __shared__ float wave_sums[kAttentionMaxWaves];

  query_lds[tid] = __bfloat162float(
      query[(static_cast<size_t>(query_row) * query_heads + head) *
                kAttentionDim +
            tid]);
  __syncthreads();

  constexpr int packets = kAttentionDim / 8;
  for (int kv_row = tid; kv_row < kv_rows; kv_row += kAttentionThreads) {
    const bool valid = kv_row < valid_prefix || kv_row >= suffix_start;
    float score = -FLT_MAX;
    if (valid) {
      const Bf16x8Rdna *key_row = reinterpret_cast<const Bf16x8Rdna *>(
          key + static_cast<size_t>(kv_row) * kAttentionDim);
      float acc0 = 0.0f;
      float acc1 = 0.0f;
      float acc2 = 0.0f;
      float acc3 = 0.0f;
      float acc4 = 0.0f;
      float acc5 = 0.0f;
      float acc6 = 0.0f;
      float acc7 = 0.0f;
#pragma unroll 4
      for (int packet = 0; packet < packets; ++packet) {
        const Bf16x8Rdna keys = key_row[packet];
        const float4 *queries =
            reinterpret_cast<const float4 *>(query_lds + packet * 8);
        const float4 query_lo = queries[0];
        const float4 query_hi = queries[1];
        acc0 = fmaf(__bfloat162float(keys.p0.x), query_lo.x, acc0);
        acc1 = fmaf(__bfloat162float(keys.p0.y), query_lo.y, acc1);
        acc2 = fmaf(__bfloat162float(keys.p1.x), query_lo.z, acc2);
        acc3 = fmaf(__bfloat162float(keys.p1.y), query_lo.w, acc3);
        acc4 = fmaf(__bfloat162float(keys.p2.x), query_hi.x, acc4);
        acc5 = fmaf(__bfloat162float(keys.p2.y), query_hi.y, acc5);
        acc6 = fmaf(__bfloat162float(keys.p3.x), query_hi.z, acc6);
        acc7 = fmaf(__bfloat162float(keys.p3.y), query_hi.w, acc7);
      }
      score =
          (((acc0 + acc1) + (acc2 + acc3)) + ((acc4 + acc5) + (acc6 + acc7))) *
          scale;
    }
    scores[kv_row] = score;
  }
  __syncthreads();

  float local_maximum = -FLT_MAX;
  for (int kv_row = tid; kv_row < kv_rows; kv_row += kAttentionThreads) {
    local_maximum = fmaxf(local_maximum, scores[kv_row]);
  }
  const float maximum = rdna_block_reduce_max(local_maximum, wave_maxima);

  float local_sum = 0.0f;
  for (int kv_row = tid; kv_row < kv_rows; kv_row += kAttentionThreads) {
    const float probability = __expf(scores[kv_row] - maximum);
    scores[kv_row] = probability;
    local_sum += probability;
  }
  const float denominator = rdna_block_reduce_sum(local_sum, wave_sums);
  const float inverse_denominator = 1.0f / denominator;

  const auto load_value = [&](int row) {
#if defined(FLASHRT_AMD_RDNA3)
    if (row >= valid_prefix && row < suffix_start) {
      return 0.0f;
    }
#endif
    return __bfloat162float(
        value[static_cast<size_t>(row) * kAttentionDim + tid]);
  };
  float acc0 = 0.0f;
  float acc1 = 0.0f;
  float acc2 = 0.0f;
  float acc3 = 0.0f;
  int kv_row = 0;
  for (; kv_row + 3 < kv_rows; kv_row += 4) {
    const float p0 = scores[kv_row];
    const float p1 = scores[kv_row + 1];
    const float p2 = scores[kv_row + 2];
    const float p3 = scores[kv_row + 3];
    acc0 = fmaf(p0, load_value(kv_row), acc0);
    acc1 = fmaf(p1, load_value(kv_row + 1), acc1);
    acc2 = fmaf(p2, load_value(kv_row + 2), acc2);
    acc3 = fmaf(p3, load_value(kv_row + 3), acc3);
  }
  for (; kv_row < kv_rows; ++kv_row) {
    acc0 = fmaf(scores[kv_row], load_value(kv_row), acc0);
  }
  output[(static_cast<size_t>(query_row) * query_heads + head) * kAttentionDim +
         tid] =
      __float2bfloat16(((acc0 + acc1) + (acc2 + acc3)) * inverse_denominator);
}

// ── Materialized FP32 attention helpers ──

__global__ void attention_pack_kv_rdna_kernel(
    const float *__restrict__ key, const float *__restrict__ value,
    const float *__restrict__ suffix_key,
    const __hip_bfloat16 *__restrict__ suffix_value,
    float *__restrict__ packed_key, float *__restrict__ packed_value, int size,
    int prefix_rows, int heads, int kv_heads, int dim, int key_stride,
    int value_stride, int suffix_key_stride, int suffix_value_stride) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < size) {
    const int column = index % dim, head = index / dim % heads;
    const int row = index / (heads * dim), kv_head = head / (heads / kv_heads);
    const int source_column = kv_head * dim + column;
    packed_key[index] =
        row < prefix_rows ? key[row * key_stride + source_column]
                          : suffix_key[(row - prefix_rows) * suffix_key_stride +
                                       source_column];
    packed_value[index] =
        row < prefix_rows
            ? value[row * value_stride + source_column]
            : __bfloat162float(
                  suffix_value[(row - prefix_rows) * suffix_value_stride +
                               source_column]);
  }
}

// ── Rotate-half and grouped Q/K/V packing ──
// Write FP32 rotary results directly to the grouped query and suffix cache.

__global__ void attention_rope_pack_fp32_rdna_kernel(
    const __hip_bfloat16 *query, const __hip_bfloat16 *key,
    const __hip_bfloat16 *value, const float *cosine, const float *sine,
    float *packed_query, float *packed_key, float *packed_value, int queries,
    int heads, int kv_heads, int dim, int query_stride, int key_stride,
    int value_stride, int cosine_stride, int sine_stride) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int half = dim / 2, groups = heads / kv_heads;
  if (index >= queries * heads * half)
    return;
  const int column = index % half, group = index / half % groups;
  const int row = index / (half * groups) % queries;
  const int kv_head = index / (half * groups * queries);
  const int source =
      row * query_stride + (kv_head * groups + group) * dim + column;
  const float first = __bfloat162float(query[source]);
  const float second = __bfloat162float(query[source + half]);
  const float c0 = cosine[row * cosine_stride + column];
  const float c1 = cosine[row * cosine_stride + column + half];
  const float s0 = sine[row * sine_stride + column];
  const float s1 = sine[row * sine_stride + column + half];
  const int target =
      ((kv_head * queries + row) * groups + group) * dim + column;
  packed_query[target] = rdna_mul_f32(first, c0) + rdna_mul_f32(-second, s0);
  packed_query[target + half] =
      rdna_mul_f32(second, c1) + rdna_mul_f32(first, s1);
  if (group == 0) {
    const int k_source = row * key_stride + kv_head * dim + column;
    const float k0 = __bfloat162float(key[k_source]);
    const float k1 = __bfloat162float(key[k_source + half]);
    const int kv_target = row * kv_heads * dim + kv_head * dim + column;
    packed_key[kv_target] = rdna_mul_f32(k0, c0) + rdna_mul_f32(-k1, s0);
    packed_key[kv_target + half] = rdna_mul_f32(k1, c1) + rdna_mul_f32(k0, s1);
    const int v_source = row * value_stride + kv_head * dim + column;
    packed_value[kv_target] = __bfloat162float(value[v_source]);
    packed_value[kv_target + half] = __bfloat162float(value[v_source + half]);
  }
}

// Group each KV head's query heads into consecutive GEMM rows.
__global__ void attention_pack_q_rdna_kernel(const float *__restrict__ input,
                                             float *__restrict__ output,
                                             int size, int queries, int groups,
                                             int dim, int query_stride) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < size) {
    const int column = index % dim, group = index / dim % groups;
    const int query = index / (dim * groups) % queries;
    const int kv_head = index / (dim * groups * queries);
    output[index] =
        input[query * query_stride + (kv_head * groups + group) * dim + column];
  }
}

template <int Width, bool Grouped = false>
__global__ __launch_bounds__(128) void attention_softmax_fp32_rdna_kernel(
    const float *__restrict__ scores, const bool *__restrict__ mask,
    float *__restrict__ probs, int rows, int queries, int keys, int groups,
    float scale) {
  const int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x & 31;
  if (row >= rows)
    return;
  float values[Width / 32];
  float maximum = -INFINITY;
#pragma unroll
  for (int i = 0; i < Width / 32; ++i) {
    const int column = lane + i * 32;
    values[i] =
        column >= keys ? -INFINITY
        : mask[((Grouped ? row / groups : row) % queries) * keys + column]
            ? rdna_mul_f32(scores[row * keys + column], scale)
            : -2.3819763e38f;
    maximum = fmaxf(maximum, values[i]);
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset /= 2)
    maximum = fmaxf(maximum, __shfl_xor(maximum, offset, 32));
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < Width / 32; ++i) {
    values[i] = rdna_exp_f32(values[i] - maximum);
    sum += values[i];
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset /= 2)
    sum += __shfl_xor(sum, offset, 32);
#pragma unroll
  for (int i = 0; i < Width / 32; ++i)
    if (lane + i * 32 < keys)
      probs[row * keys + lane + i * 32] = values[i] / sum;
}

template <bool Grouped = false>
__global__ void
attention_store_bf16_rdna_kernel(const float *__restrict__ input,
                                 __hip_bfloat16 *__restrict__ output, int size,
                                 int queries, int heads, int groups, int dim) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < size) {
    const int column = index % dim, head = index / dim % heads,
              row = index / (heads * dim);
    const int source_row =
        Grouped ? (head / groups * queries + row) * groups + head % groups
                : head * queries + row;
    output[index] = __float2bfloat16(input[source_row * dim + column]);
  }
}

} // namespace

// ── Host launchers and shape contracts ──

void attention_decoder_gqa_rdna(const __hip_bfloat16 *query,
                                const __hip_bfloat16 *key,
                                const __hip_bfloat16 *value,
                                __hip_bfloat16 *output, int query_rows,
                                int kv_rows, int query_heads, int head_dim,
                                int valid_prefix, int suffix_start, float scale,
                                hipStream_t stream) {
  if (query_rows < 1 || query_rows > kAttentionMaxQuery || kv_rows < 1 ||
      kv_rows > kAttentionRowMaxKv || query_heads < 1 || query_heads > 16 ||
      head_dim != kAttentionDim || valid_prefix < 1 ||
      valid_prefix > suffix_start || suffix_start > kv_rows) {
    throw std::runtime_error(
        "attention_decoder_gqa_rdna: unsupported Pi0.5 shape");
  }
  const dim3 grid(query_heads, query_rows);
  attention_decoder_gqa_rdna_kernel<<<grid, kAttentionThreads, 0, stream>>>(
      query, key, value, output, query_rows, kv_rows, query_heads, valid_prefix,
      suffix_start, scale);
}

void attention_decoder_gqa_splitkey_rdna(
    const __hip_bfloat16 *query, const __hip_bfloat16 *key,
    const __hip_bfloat16 *value, __hip_bfloat16 *output, int query_rows,
    int kv_rows, int query_heads, int head_dim, int valid_prefix,
    int suffix_start, float scale, int keys_per_iteration, hipStream_t stream) {
  if (query_rows < 1 || query_rows > kAttentionMaxQuery || kv_rows < 1 ||
      kv_rows > kAttentionSplitMaxKv || query_heads < 1 || query_heads > 16 ||
      head_dim != kAttentionDim || valid_prefix < 1 ||
      valid_prefix > suffix_start || suffix_start > kv_rows) {
    throw std::runtime_error(
        "attention_decoder_gqa_splitkey_rdna: unsupported Pi0.5 shape");
  }
  const dim3 grid(query_heads, query_rows);
  const float scale_log2 = scale * 1.4426950408889634f;
#define FLASHRT_LAUNCH_SPLITKEY(keys)                                          \
  attention_decoder_gqa_splitkey_rdna_kernel<keys>                             \
      <<<grid, kSplitKeyWaves * FLASHRT_RDNA_WAVE_SIZE, 0, stream>>>(          \
          query, key, value, output, query_rows, kv_rows, query_heads,         \
          valid_prefix, suffix_start, scale_log2)
  switch (keys_per_iteration) {
  case 1:
    FLASHRT_LAUNCH_SPLITKEY(1);
    break;
  case 2:
    FLASHRT_LAUNCH_SPLITKEY(2);
    break;
  case 4:
    FLASHRT_LAUNCH_SPLITKEY(4);
    break;
  case 8:
    FLASHRT_LAUNCH_SPLITKEY(8);
    break;
  default:
    throw std::runtime_error(
        "attention_decoder_gqa_splitkey_rdna: keys/iteration must be 1/2/4/8");
  }
#undef FLASHRT_LAUNCH_SPLITKEY
}

void attention_rope_pack_fp32_rdna(
    const __hip_bfloat16 *query, const __hip_bfloat16 *key,
    const __hip_bfloat16 *value, const float *cosine, const float *sine,
    float *packed_query, float *packed_key, float *packed_value, int queries,
    int heads, int kv_heads, int dim, int query_stride, int key_stride,
    int value_stride, int cosine_stride, int sine_stride, hipStream_t stream) {
  constexpr int threads = 256;
  const int size = queries * heads * dim / 2;
  attention_rope_pack_fp32_rdna_kernel<<<(size + threads - 1) / threads,
                                         threads, 0, stream>>>(
      query, key, value, cosine, sine, packed_query, packed_key, packed_value,
      queries, heads, kv_heads, dim, query_stride, key_stride, value_stride,
      cosine_stride, sine_stride);
}

void attention_pack_kv_rdna(const float *key, const float *value,
                            const float *suffix_key,
                            const __hip_bfloat16 *suffix_value,
                            float *packed_key, float *packed_value,
                            int prefix_rows, int suffix_rows, int heads,
                            int kv_heads, int dim, int key_stride,
                            int value_stride, int suffix_key_stride,
                            int suffix_value_stride, hipStream_t stream) {
  const int size = (prefix_rows + suffix_rows) * heads * dim;
  attention_pack_kv_rdna_kernel<<<(size + 255) / 256, 256, 0, stream>>>(
      key, value, suffix_key, suffix_value, packed_key, packed_value, size,
      prefix_rows, heads, kv_heads, dim, key_stride, value_stride,
      suffix_key_stride, suffix_value_stride);
}

void attention_softmax_fp32_rdna(const float *scores, const bool *mask,
                                 float *probs, int queries, int keys, int heads,
                                 float scale, hipStream_t stream) {
  const int rows = queries * heads;
#define FLASHRT_LAUNCH_SOFTMAX(w)                                              \
  attention_softmax_fp32_rdna_kernel<w><<<(rows + 3) / 4, 128, 0, stream>>>(   \
      scores, mask, probs, rows, queries, keys, 1, scale)
  if (keys <= 32) {
    FLASHRT_LAUNCH_SOFTMAX(32);
  } else if (keys <= 64) {
    FLASHRT_LAUNCH_SOFTMAX(64);
  } else if (keys <= 128) {
    FLASHRT_LAUNCH_SOFTMAX(128);
  } else if (keys <= 256) {
    FLASHRT_LAUNCH_SOFTMAX(256);
  } else if (keys <= 512) {
    FLASHRT_LAUNCH_SOFTMAX(512);
  } else if (keys <= 1024) {
    FLASHRT_LAUNCH_SOFTMAX(1024);
  } else if (keys <= 2048) {
    FLASHRT_LAUNCH_SOFTMAX(2048);
  } else
    throw std::invalid_argument("RDNA FP32 attention supports up to 2048 keys");
#undef FLASHRT_LAUNCH_SOFTMAX
}

void attention_store_bf16_rdna(const float *input, __hip_bfloat16 *output,
                               int queries, int heads, int dim,
                               hipStream_t stream) {
  const int size = queries * heads * dim;
  attention_store_bf16_rdna_kernel<><<<(size + 255) / 256, 256, 0, stream>>>(
      input, output, size, queries, heads, 1, dim);
}

void attention_store_gqa_bf16_rdna(const float *input, __hip_bfloat16 *output,
                                   int queries, int heads, int groups, int dim,
                                   hipStream_t stream) {
  const int size = queries * heads * dim;
  attention_store_bf16_rdna_kernel<true>
      <<<(size + 255) / 256, 256, 0, stream>>>(input, output, size, queries,
                                               heads, groups, dim);
}

void attention_pack_q_fp32_rdna(const float *input, float *output, int queries,
                                int heads, int groups, int dim,
                                int query_stride, hipStream_t stream) {
  const int size = queries * heads * dim;
  attention_pack_q_rdna_kernel<<<(size + 255) / 256, 256, 0, stream>>>(
      input, output, size, queries, groups, dim, query_stride);
}

void attention_softmax_gqa_fp32_rdna(const float *scores, const bool *mask,
                                     float *probs, int queries, int keys,
                                     int heads, int groups, float scale,
                                     hipStream_t stream) {
  const int rows = queries * heads;
#define FLASHRT_LAUNCH_SOFTMAX(w)                                              \
  attention_softmax_fp32_rdna_kernel<w, true>                                  \
      <<<(rows + 3) / 4, 128, 0, stream>>>(scores, mask, probs, rows, queries, \
                                           keys, groups, scale)
  if (keys <= 32) {
    FLASHRT_LAUNCH_SOFTMAX(32);
  } else if (keys <= 64) {
    FLASHRT_LAUNCH_SOFTMAX(64);
  } else if (keys <= 128) {
    FLASHRT_LAUNCH_SOFTMAX(128);
  } else if (keys <= 256) {
    FLASHRT_LAUNCH_SOFTMAX(256);
  } else if (keys <= 512) {
    FLASHRT_LAUNCH_SOFTMAX(512);
  } else if (keys <= 1024) {
    FLASHRT_LAUNCH_SOFTMAX(1024);
  } else if (keys <= 2048) {
    FLASHRT_LAUNCH_SOFTMAX(2048);
  } else
    throw std::invalid_argument("RDNA FP32 attention supports up to 2048 keys");
#undef FLASHRT_LAUNCH_SOFTMAX
}

#if defined(FLASHRT_AMD_RDNA3)
// ================================================================
// gfx1100 WMMA row-tile decoder GQA
//
// Rows r = query * Hq + head turn Q and O into contiguous [Sq * Hq, 256]
// matrices that all attend to the single K/V head.
//
// Ownership: workgroup b owns rows [16 b, 16 b + 16). It is the only
// workgroup that reads those Q rows and the only one that writes the
// matching output rows. Each wave loads its Q fragments before its first QK
// product, which precedes the first workgroup barrier. The BF16 stores
// happen only after the final workgroup barrier. An exact in-place call
// (output == query) therefore cannot overwrite a Q element that any wave
// still reads, and no other workgroup touches these rows. The kernel keeps
// no global workspace, uses no atomics and holds no host-side state, so HIP
// graph capture, replay, recapture, concurrent streams and multiple backend
// instances need no further ownership rules.
//
// Keys: they are visited in logical order over the mask union
// [0, valid_prefix) U [suffix_start, kv_rows). Masked physical rows are never
// read, and lanes past the last valid key reuse a valid row with zero weight.
//
// Waves: a workgroup holds Groups x 4 waves. Group g processes every
// Groups-th tile of 16 logical keys. Wave q of a group owns head dimensions
// [64 q, 64 q + 64):
//   - it forms the QK partial product over that quarter;
//   - the four waves combine their partial scores from LDS with a
//     compensated (two-sum) addition in a fixed order, so a cancellation
//     between quarters cannot erase a small one, and apply the same online
//     softmax (identical inputs, identical results);
//   - each accumulates the PV product for its own quarter of the output.
// The groups merge their (maximum, sum, output) states through LDS at the
// end. Each FP32 probability enters the PV product as three BF16 terms whose
// sum is exactly that probability (see below), and every BF16 x BF16 product
// is exact in FP32, so a large V value cannot cancel against a rounded
// probability. Scores, softmax state and all products accumulate in FP32.
//
// Magnitude envelope: v_wmma_f32_16x16x16_bf16 adds its 16 exact products
// and the accumulator with an error of a few ulp of the largest addend (2 for
// equal magnitudes, at most 9 measured on W7900D), where a
// sequence of FP32 FMAs can be exact, e.g. when large terms cancel and leave
// a small one. Each workgroup therefore records over its rows and keys
//   R: the largest |q| x |k| bound and |partial QK sum| of a head quarter,
//   V: the largest |v|.
// Score errors e move an output by at most V * e / 16, with R and V taken
// over all keys of the row (score scale 1/16; a score error also moves the
// softmax denominator, which every key of the row shares), and the 16 chained
// instructions of a score err by at most 16 x 2 ulp of R when equal-magnitude
// terms cancel, so below R * V = 2^16 that moves an output by under 2^-6. PV
// sums are normalized by the probability sum, which grows with every
// contributing key; they stay accurate for V below 2^14. Rows with
// R * V >= 2^16, V >= 2^14, R >= 2^40 (no score overflows below it) or a
// non-finite input leave the WMMA path: the single-dispatch kernel decides on
// its own keys, which are all of them; the split kernels on R and V over all
// key chunks of a row tile, in the merge kernel. Such rows run the shared
// split-key kernel's algorithm (attention_decoder_gqa_splitkey_rdna_kernel<4>)
// and are bit-identical to it, except that for |V| >= 2^14 V is first divided
// by a power of two (and the output multiplied back), so that its FP32 sums
// cannot overflow; that changes no result the shared kernel computes without
// overflow or underflow. The largest R * V observed in the measured Pi0.5
// decoder calls was 2^15.3.
// ================================================================

#include "../kernels/wmma_rdna.h"

#include <algorithm>
#include <string>

namespace {

constexpr int kRowTileRows = 16;
constexpr int kRowTileKeys = 16;
constexpr int kRowTileWaves = 4;
constexpr int kRowTileQuarter = kAttentionDim / kRowTileWaves;
constexpr int kRowTileFragments = kRowTileQuarter / 16;
// 40-byte LDS rows place the 16 fragment rows on distinct bank pairs.
constexpr int kRowTilePitch = 20;
constexpr float kRowTileMaskedScore = -3.0e38f;
constexpr int kRowTileProbabilityTerms = 3;

// Magnitude envelope of the WMMA path (see above): R * V, V and R.
constexpr float kRowTileEnvelopeProduct = 65536.0f;      // 2^16
constexpr float kRowTileEnvelopeValue = 16384.0f;        // 2^14
constexpr float kRowTileEnvelopeScore = 1099511627776.0f; // 2^40
// BF16 magnitude bits of infinity; larger patterns are NaN.
constexpr unsigned int kRowTileInfinityBits = 0x7f80u;
// Keys per iteration of the shared kernel that rows outside the envelope
// reproduce (the backend's default).
constexpr int kRowTileSharedKeys = 4;

// Power-of-two exponent s by which rows outside the envelope divide V: 0
// below 2^14 or for a non-finite maximum (the shared kernel's results), else
// the one that brings the largest |V| below 2^14.
__device__ __forceinline__ int row_tile_value_shift_rdna(float value_range) {
  if (!(value_range >= kRowTileEnvelopeValue) || isinf(value_range)) {
    return 0;
  }
  const int exponent =
      static_cast<int>(__builtin_bit_cast(unsigned int, value_range) >> 23) -
      127;
  return exponent - 13;
}

// Splits a non-negative FP32 value into three BF16 terms that sum to it
// exactly. Truncation keeps the leading 8 significant bits; the remainder
// p - high has the same exponent as p, so the subtraction is exact and leaves
// at most 16 significant bits. The middle term keeps the leading 8 of those
// and the exact remainder has at most 8, which BF16 represents exactly. This
// holds while every intermediate is a normal number, i.e. for p >= 2^-103;
// below that the dropped tail is under 2^-103 per key, which cannot change
// an output for |V| < 2^14 (the envelope).
__device__ __forceinline__ void row_tile_split_bf16x3_rdna(float value,
                                                           __bf16 *terms) {
  const unsigned int high =
      __builtin_bit_cast(unsigned int, value) & 0xffff0000u;
  const float remainder = value - __builtin_bit_cast(float, high);
  const unsigned int middle =
      __builtin_bit_cast(unsigned int, remainder) & 0xffff0000u;
  const unsigned int low = __builtin_bit_cast(
      unsigned int, remainder - __builtin_bit_cast(float, middle));
  const unsigned int bits[kRowTileProbabilityTerms] = {high, middle, low};
#pragma unroll
  for (int term = 0; term < kRowTileProbabilityTerms; ++term) {
    terms[term] = __builtin_bit_cast(
        __bf16, static_cast<unsigned short>(bits[term] >> 16));
  }
}

// Magnitude bits (sign cleared) of the two BF16 halves of `word`, in place.
// For finite values their unsigned order is the order of the magnitudes.
using RowTileHalves = unsigned short __attribute__((ext_vector_type(2)));
using RowTileWords = unsigned int __attribute__((ext_vector_type(8)));
__device__ __forceinline__ RowTileHalves
row_tile_magnitudes_bf16x2_rdna(unsigned int word) {
  return __builtin_bit_cast(RowTileHalves, word & 0x7fff7fffu);
}

// Running maximum of the BF16 magnitudes in a WMMA fragment.
__device__ __forceinline__ RowTileHalves
row_tile_fragment_magnitude_rdna(RowTileHalves magnitude,
                                 RdnaWmmaFragment fragment) {
  const RowTileWords words = __builtin_bit_cast(RowTileWords, fragment);
#pragma unroll
  for (int word = 0; word < 8; ++word) {
    magnitude = __builtin_elementwise_max(
        magnitude, row_tile_magnitudes_bf16x2_rdna(words[word]));
  }
  return magnitude;
}

// Largest of a non-negative value over the wave: DPP16 row_xmask steps
// within each 16-lane row, then the two rows through scalar reads.
template <int LaneMask>
__device__ __forceinline__ unsigned int
row_tile_xor_bits_rdna(unsigned int value) {
  constexpr int kDppRowXmask = 0x160;
  return static_cast<unsigned int>(__builtin_amdgcn_update_dpp(
      0, static_cast<int>(value), kDppRowXmask | LaneMask, 0xf, 0xf, false));
}

__device__ __forceinline__ unsigned int
row_tile_wave_max_rdna(unsigned int value) {
  value = max(value, row_tile_xor_bits_rdna<1>(value));
  value = max(value, row_tile_xor_bits_rdna<2>(value));
  value = max(value, row_tile_xor_bits_rdna<4>(value));
  value = max(value, row_tile_xor_bits_rdna<8>(value));
  return max(static_cast<unsigned int>(
                 __builtin_amdgcn_readlane(static_cast<int>(value), 0)),
             static_cast<unsigned int>(
                 __builtin_amdgcn_readlane(static_cast<int>(value), 16)));
}

// Largest BF16 magnitude bits held by the wave.
__device__ __forceinline__ unsigned int
row_tile_wave_magnitude_rdna(RowTileHalves magnitude) {
  return row_tile_wave_max_rdna(max(static_cast<unsigned int>(magnitude.x),
                                    static_cast<unsigned int>(magnitude.y)));
}

__device__ __forceinline__ float row_tile_bf16_bits_rdna(unsigned int bits) {
  return __builtin_bit_cast(float, bits << 16);
}

// The probabilities of one wave for one tile, as [term][row][key]: the
// three BF16 terms of each FP32 probability.
struct RowTileProbabilities {
  __bf16 terms[kRowTileProbabilityTerms][kRowTileRows][kRowTilePitch];
};

template <int Groups> struct RowTileLoopLds {
  // Partial QK scores in accumulator layout, double buffered by iteration.
  float score[2][Groups][kRowTileWaves][8][FLASHRT_RDNA_WAVE_SIZE];
  // Each wave's V quarter transposed to [dimension][key].
  __bf16 value_t[Groups][kRowTileWaves][kRowTileQuarter][kRowTilePitch];
  RowTileProbabilities probability[Groups][kRowTileWaves];
};

template <int Groups> struct RowTileMergeLds {
  float output[Groups - 1][kRowTileWaves][kRowTileFragments][8]
              [FLASHRT_RDNA_WAVE_SIZE];
  float maximum[Groups - 1][kRowTileWaves][8][FLASHRT_RDNA_WAVE_SIZE];
  float sum[Groups - 1][kRowTileWaves][8][FLASHRT_RDNA_WAVE_SIZE];
};

// State of the shared split-key kernel's final merge.
struct RowTileSharedLds {
  float maxima[kSplitKeyWaves];
  float denominators[kSplitKeyWaves];
  float partial_output[kSplitKeyWaves][kAttentionDim];
};

template <int Groups> union RowTileLds {
  RowTileLoopLds<Groups> loop;
  RowTileMergeLds<Groups> merge;
  RowTileSharedLds shared;
};

// a + b, adding the exact rounding error of the sum to `error` (Knuth's
// two-sum; exact for the finite sums inside the envelope).
__device__ __forceinline__ float row_tile_two_sum_rdna(float a, float b,
                                                       float &error) {
  const float sum = a + b;
  const float b_part = sum - a;
  error += (a - (sum - b_part)) + (b - b_part);
  return sum;
}

// Reductions over the 16 lanes that hold one accumulator row. An accumulator
// row occupies exactly one DPP row, so DPP16 row_xmask exchanges stay inside
// the VALU instead of round-tripping through the LDS crossbar.
template <int LaneMask>
__device__ __forceinline__ float row_tile_xor_rdna(float value) {
  constexpr int kDppRowXmask = 0x160;
  return __builtin_bit_cast(
      float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, value),
                                         kDppRowXmask | LaneMask, 0xf, 0xf,
                                         false));
}

__device__ __forceinline__ float row_tile_max_rdna(float value) {
  value = fmaxf(value, row_tile_xor_rdna<1>(value));
  value = fmaxf(value, row_tile_xor_rdna<2>(value));
  value = fmaxf(value, row_tile_xor_rdna<4>(value));
  return fmaxf(value, row_tile_xor_rdna<8>(value));
}

__device__ __forceinline__ float row_tile_sum_rdna(float value) {
  value += row_tile_xor_rdna<1>(value);
  value += row_tile_xor_rdna<2>(value);
  value += row_tile_xor_rdna<4>(value);
  return value + row_tile_xor_rdna<8>(value);
}

// Lane 0's value, uniform across the wave.
__device__ __forceinline__ float row_tile_lane0_rdna(float value) {
  return __builtin_bit_cast(
      float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, value), 0));
}

// Workgroup barrier that orders LDS only. Inside the key loop the waves
// exchange data exclusively through LDS; __syncthreads() would additionally
// wait for the prefetched global loads of the next tile and invalidate the
// vector L0 cache on every iteration.
__device__ __forceinline__ void row_tile_lds_barrier_rdna() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// Output row `row` exactly as attention_decoder_gqa_splitkey_rdna_kernel
// computes it (same operations in the same order, so the same bits), run by
// the eight waves of the calling workgroup, which all must call it. V is
// multiplied by 2^-value_shift as it is loaded and the output by
// 2^value_shift; both are exact, and value_shift is 0 unless |V| >= 2^14
// (see row_tile_value_shift_rdna). Every wave reads the Q row before the
// internal barrier; wave 0 writes the output row after it, so the row may be
// computed in place.
template <int KeysPerIteration>
__device__ __forceinline__ void attention_decoder_gqa_shared_row_rdna3(
    const __hip_bfloat16 *query, const __hip_bfloat16 *__restrict__ key,
    const __hip_bfloat16 *__restrict__ value, __hip_bfloat16 *output, int row,
    int kv_rows, int valid_prefix, int suffix_start, float scale_log2,
    int value_shift, RowTileSharedLds &shared) {
  const int wave = threadIdx.x / FLASHRT_RDNA_WAVE_SIZE;
  const int lane = threadIdx.x & (FLASHRT_RDNA_WAVE_SIZE - 1);
  const float value_scale =
      __builtin_bit_cast(float, static_cast<unsigned int>(127 - value_shift)
                                    << 23);
  const float output_scale =
      __builtin_bit_cast(float, static_cast<unsigned int>(127 + value_shift)
                                    << 23);

  const FloatVec8Rdna query_values = load_bf16x8_rdna(
      query + static_cast<size_t>(row) * kAttentionDim + lane * 8);
  FloatVec8Rdna output_values = {0.0f, 0.0f, 0.0f, 0.0f,
                                 0.0f, 0.0f, 0.0f, 0.0f};
  float running_max = -FLT_MAX / 4.0f;
  float running_sum = 0.0f;

  constexpr int key_stride = kSplitKeyWaves * KeysPerIteration;
  for (int key_start = wave * KeysPerIteration; key_start < kv_rows;
       key_start += key_stride) {
#pragma unroll
    for (int item = 0; item < KeysPerIteration; ++item) {
      const int key_row = key_start + item;
      if (key_row >= kv_rows ||
          (key_row >= valid_prefix && key_row < suffix_start)) {
        continue;
      }
      // Masked K/V may contain NaNs. Exclude these rows before reading
      // either operand, including when a large valid value forced this path.
      const size_t offset =
          static_cast<size_t>(key_row) * kAttentionDim + lane * 8;
      const FloatVec8Rdna key_values = load_bf16x8_rdna(key + offset);
      const FloatVec8Rdna value_values =
          load_bf16x8_rdna(value + offset) * value_scale;
      float score = 0.0f;
#pragma unroll
      for (int dim = 0; dim < 8; ++dim) {
        score = fmaf(query_values[dim], key_values[dim], score);
      }
      score = attention_wave_sum_rdna(score) * scale_log2;
      const float next_max = fmaxf(running_max, score);
      const float correction = exp2f(running_max - next_max);
      const float probability = exp2f(score - next_max);
      running_sum = fmaf(running_sum, correction, probability);
#pragma unroll
      for (int dim = 0; dim < 8; ++dim) {
        output_values[dim] = fmaf(output_values[dim], correction,
                                  probability * value_values[dim]);
      }
      running_max = next_max;
    }
  }

  if (lane == 0) {
    shared.maxima[wave] = running_max;
    shared.denominators[wave] = running_sum;
  }
#pragma unroll
  for (int dim = 0; dim < 8; ++dim) {
    shared.partial_output[wave][lane * 8 + dim] = output_values[dim];
  }
  __syncthreads();

  if (wave != 0) {
    return;
  }
  float maximum = shared.maxima[0];
#pragma unroll
  for (int other_wave = 1; other_wave < kSplitKeyWaves; ++other_wave) {
    maximum = fmaxf(maximum, shared.maxima[other_wave]);
  }
  float denominator = 0.0f;
  FloatVec8Rdna accumulated = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int other_wave = 0; other_wave < kSplitKeyWaves; ++other_wave) {
    const float correction = exp2f(shared.maxima[other_wave] - maximum);
    denominator =
        fmaf(shared.denominators[other_wave], correction, denominator);
#pragma unroll
    for (int dim = 0; dim < 8; ++dim) {
      accumulated[dim] = fmaf(shared.partial_output[other_wave][lane * 8 + dim],
                              correction, accumulated[dim]);
    }
  }
  const float inverse_denominator = 1.0f / denominator;
  __hip_bfloat16 *destination =
      output + static_cast<size_t>(row) * kAttentionDim + lane * 8;
#pragma unroll
  for (int dim = 0; dim < 8; ++dim) {
    destination[dim] = __float2bfloat16(accumulated[dim] * inverse_denominator *
                                        output_scale);
  }
}

// Unnormalized FP32 state of one 16-row tile over one key chunk:
// output[16][256], then the running maximum and sum of each row.
constexpr int kRowTilePartialFloats =
    kRowTileRows * kAttentionDim + 2 * kRowTileRows;

// Split-key workspace bounds: row tiles of up to 128 rows and at most 16 key
// chunks. The chunk count targets one workgroup per WGP of a 48-WGP W7900D.
// The workspace holds kRowTileSplitWorkgroups chunk states, then R of every
// chunk state, then V of every chunk state (the envelope inputs; infinite
// for a non-finite input).
constexpr int kRowTileSplitMaxRowTiles = 8;
constexpr int kRowTileSplitMaxChunks = 16;
constexpr int kRowTileSplitWorkgroups = 48;
constexpr int kRowTileSplitFlagOffset =
    kRowTileSplitWorkgroups * kRowTilePartialFloats;

// Partial == false: one workgroup per row tile covers every valid key and
// writes the normalized BF16 rows (or, outside the envelope, the shared
// kernel's rows). Partial == true: workgroup (b, c) covers key tiles
// [c * chunk_tiles, (c + 1) * chunk_tiles) of row tile b and writes only its
// FP32 state and envelope flag to `partial`; the merge kernel launched next
// on the same stream combines the chunks and is the only writer of `output`.
template <int Groups, bool Partial>
__global__ __launch_bounds__(
    Groups *kRowTileWaves *FLASHRT_RDNA_WAVE_SIZE) void attention_decoder_gqa_wmma_rdna3_kernel(
    // query and output may alias exactly; see the ownership note above.
    const __hip_bfloat16 *query, const __hip_bfloat16 *__restrict__ key,
    const __hip_bfloat16 *__restrict__ value, __hip_bfloat16 *output,
    float *__restrict__ partial, int rows, int kv_rows, int valid_prefix,
    int suffix_start, float scale_log2, int chunk_tiles) {
  static_assert(Groups >= 2, "the merge layout needs at least two groups");
  static_assert(Groups * kRowTileWaves == kSplitKeyWaves,
                "the shared kernel's rows need its eight waves");
  __shared__ __align__(16) RowTileLds<Groups> lds;
  // Per wave: R and V of the envelope (outside the union, which the shared
  // kernel's rows reuse right after reading these).
  __shared__ float envelope[2][Groups * kRowTileWaves];
  const int wave = threadIdx.x / FLASHRT_RDNA_WAVE_SIZE;
  const int lane = threadIdx.x & (FLASHRT_RDNA_WAVE_SIZE - 1);
  const int group = wave / kRowTileWaves;
  const int quarter = wave % kRowTileWaves;
  const int column = lane & 15;
  const int row_start = blockIdx.x * kRowTileRows;
  const int dim_start = quarter * kRowTileQuarter;
  const int valid_keys = valid_prefix + (kv_rows - suffix_start);
  const int tiles = (valid_keys + kRowTileKeys - 1) / kRowTileKeys;
  const int tile_begin = Partial ? blockIdx.y * chunk_tiles : 0;
  const int tile_end = Partial ? min(tiles, tile_begin + chunk_tiles) : tiles;
  const int iterations = (tile_end - tile_begin + Groups - 1) / Groups;

  // Physical K/V row of a logical key; keys past the end reuse the last
  // valid row and are given zero weight below.
  const auto physical_row = [&](int logical) {
    logical = min(logical, valid_keys - 1);
    return logical < valid_prefix ? logical
                                  : logical - valid_prefix + suffix_start;
  };

  // Q fragments of this wave's head-dimension quarter. Rows past the end of
  // the matrix repeat the last row (owned by this workgroup) and are never
  // stored.
  RdnaWmmaFragment query_fragments[kRowTileFragments];
  {
    const int query_row = min(row_start + column, rows - 1);
    const __bf16 *source = reinterpret_cast<const __bf16 *>(query) +
                           static_cast<size_t>(query_row) * kAttentionDim +
                           dim_start;
#pragma unroll
    for (int fragment = 0; fragment < kRowTileFragments; ++fragment) {
      query_fragments[fragment] =
          rdna_wmma_load_fragment(source + 16 * fragment, lane);
    }
  }
  // Envelope inputs, per lane: BF16 magnitude bits of Q, K and V and the
  // largest |partial QK sum| of this wave's quarter.
  RowTileHalves query_magnitude = {0, 0};
#pragma unroll
  for (int fragment = 0; fragment < kRowTileFragments; ++fragment) {
    query_magnitude = row_tile_fragment_magnitude_rdna(
        query_magnitude, query_fragments[fragment]);
  }
  RowTileHalves key_magnitude = {0, 0};
  RowTileHalves value_magnitude = {0, 0};
  float partial_magnitude = 0.0f;

  // Register-staged K fragments and the V slice of the next tile. For V,
  // lane (pair, chunk) loads keys 2 * pair and 2 * pair + 1 over the 16
  // dimensions [16 * chunk, 16 * chunk + 16) of this quarter.
  RdnaWmmaFragment key_fragments[kRowTileFragments];
  uint4 first_value[2];
  uint4 second_value[2];
  const int value_pair = lane & 7;
  const int value_chunk = lane >> 3;
  const auto load_tile = [&](int tile) {
    const __bf16 *key_source =
        reinterpret_cast<const __bf16 *>(key) +
        static_cast<size_t>(physical_row(tile * kRowTileKeys + column)) *
            kAttentionDim +
        dim_start;
#pragma unroll
    for (int fragment = 0; fragment < kRowTileFragments; ++fragment) {
      key_fragments[fragment] =
          rdna_wmma_load_fragment(key_source + 16 * fragment, lane);
    }
    const int first_key = tile * kRowTileKeys + 2 * value_pair;
    const int column_offset = dim_start + 16 * value_chunk;
    const uint4 *first = reinterpret_cast<const uint4 *>(
        value + static_cast<size_t>(physical_row(first_key)) * kAttentionDim +
        column_offset);
    const uint4 *second = reinterpret_cast<const uint4 *>(
        value +
        static_cast<size_t>(physical_row(first_key + 1)) * kAttentionDim +
        column_offset);
    first_value[0] = first[0];
    first_value[1] = first[1];
    second_value[0] = second[0];
    second_value[1] = second[1];
  };

  float running_max[8];
  float running_sum[8];
  RdnaWmmaAccumulator accumulator[kRowTileFragments];
#pragma unroll
  for (int element = 0; element < 8; ++element) {
    running_max[element] = kRowTileMaskedScore;
    running_sum[element] = 0.0f;
  }
#pragma unroll
  for (int fragment = 0; fragment < kRowTileFragments; ++fragment) {
    accumulator[fragment] =
        (RdnaWmmaAccumulator){0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  }

  if (tile_begin + group < tile_end) {
    load_tile(tile_begin + group);
  }
  // Every wave runs the same number of iterations so that all of them reach
  // each workgroup barrier; groups without a tile simply idle.
  for (int iteration = 0; iteration < iterations; ++iteration) {
    const int tile = tile_begin + iteration * Groups + group;
    const bool active = tile < tile_end;
    const int buffer = iteration & 1;
    if (active) {
      RdnaWmmaAccumulator score_partial =
          (RdnaWmmaAccumulator){0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int fragment = 0; fragment < kRowTileFragments; ++fragment) {
        key_magnitude = row_tile_fragment_magnitude_rdna(
            key_magnitude, key_fragments[fragment]);
        score_partial = rdna_wmma_bf16(query_fragments[fragment],
                                       key_fragments[fragment], score_partial);
#pragma unroll
        for (int element = 0; element < 8; ++element) {
          partial_magnitude =
              fmaxf(partial_magnitude, fabsf(score_partial[element]));
        }
      }
#pragma unroll
      for (int element = 0; element < 8; ++element) {
        lds.loop.score[buffer][group][quarter][element][lane] =
            score_partial[element];
      }
      // Transpose this quarter of V into [dimension][key]. Each dword pairs
      // the same dimension of keys 2 * pair (low half) and 2 * pair + 1.
      const int first_key = tile * kRowTileKeys + 2 * value_pair;
      const bool first_valid = first_key < valid_keys;
      const bool second_valid = first_key + 1 < valid_keys;
      const unsigned int *first_words =
          reinterpret_cast<const unsigned int *>(first_value);
      const unsigned int *second_words =
          reinterpret_cast<const unsigned int *>(second_value);
#pragma unroll
      for (int word = 0; word < 8; ++word) {
        const unsigned int low = first_valid ? first_words[word] : 0u;
        const unsigned int high = second_valid ? second_words[word] : 0u;
        value_magnitude = __builtin_elementwise_max(
            value_magnitude, __builtin_elementwise_max(
                                 row_tile_magnitudes_bf16x2_rdna(low),
                                 row_tile_magnitudes_bf16x2_rdna(high)));
        const int dim = 16 * value_chunk + 2 * word;
        *reinterpret_cast<unsigned int *>(
            &lds.loop.value_t[group][quarter][dim][2 * value_pair]) =
            (low & 0xffffu) | (high << 16);
        *reinterpret_cast<unsigned int *>(
            &lds.loop.value_t[group][quarter][dim + 1][2 * value_pair]) =
            (low >> 16) | (high & 0xffff0000u);
      }
    }
    // Overlap the next tile's loads with the barrier, softmax and PV.
    if (tile + Groups < tile_end) {
      load_tile(tile + Groups);
    }
    // Publishes the partial scores of this iteration. The double buffer
    // ensures that the next write to a buffer happens after the following
    // barrier, by which time every wave finished reading it.
    row_tile_lds_barrier_rdna();
    if (active) {
      const bool valid_key = tile * kRowTileKeys + column < valid_keys;
      float scores[8];
#pragma unroll
      for (int element = 0; element < 8; ++element) {
        // Pairwise two-sum: the exact rounding errors of the three additions
        // are added back, so quarters that cancel do not erase a small one.
        float error = 0.0f;
        const float low_pair = row_tile_two_sum_rdna(
            lds.loop.score[buffer][group][0][element][lane],
            lds.loop.score[buffer][group][1][element][lane], error);
        const float high_pair = row_tile_two_sum_rdna(
            lds.loop.score[buffer][group][2][element][lane],
            lds.loop.score[buffer][group][3][element][lane], error);
        const float score = row_tile_two_sum_rdna(low_pair, high_pair, error);
        scores[element] =
            valid_key ? (score + error) * scale_log2 : kRowTileMaskedScore;
      }
#pragma unroll
      for (int element = 0; element < 8; ++element) {
        const float next_max =
            fmaxf(running_max[element], row_tile_max_rdna(scores[element]));
        const float correction = exp2f(running_max[element] - next_max);
        const float probability =
            valid_key ? exp2f(scores[element] - next_max) : 0.0f;
        running_sum[element] = fmaf(running_sum[element], correction,
                                    row_tile_sum_rdna(probability));
        running_max[element] = next_max;
#pragma unroll
        for (int fragment = 0; fragment < kRowTileFragments; ++fragment) {
          accumulator[fragment][element] *= correction;
        }
        // A rounded probability can cancel exactly against a large V value
        // where the FP32 product does not, so the PV product uses the exact
        // three-term split of the FP32 probability.
        const int tile_row = rdna_wmma_accumulator_row(lane, element);
        RowTileProbabilities &staged = lds.loop.probability[group][quarter];
        __bf16 terms[kRowTileProbabilityTerms];
        row_tile_split_bf16x3_rdna(probability, terms);
#pragma unroll
        for (int term = 0; term < kRowTileProbabilityTerms; ++term) {
          staged.terms[term][tile_row][column] = terms[term];
        }
      }
      // The probability tiles are private to this wave; LDS operations of
      // one wave complete in order, so only compiler ordering is required.
      __builtin_amdgcn_wave_barrier();
      const RowTileProbabilities &staged = lds.loop.probability[group][quarter];
      RdnaWmmaFragment probability_fragments[kRowTileProbabilityTerms];
#pragma unroll
      for (int term = 0; term < kRowTileProbabilityTerms; ++term) {
        probability_fragments[term] =
            rdna_wmma_load_fragment(&staged.terms[term][column][0], lane);
      }
#pragma unroll
      for (int fragment = 0; fragment < kRowTileFragments; ++fragment) {
        const RdnaWmmaFragment value_fragment = rdna_wmma_load_fragment(
            &lds.loop.value_t[group][quarter][16 * fragment + column][0],
            lane);
        // Smallest term first.
#pragma unroll
        for (int term = kRowTileProbabilityTerms - 1; term >= 0; --term) {
          accumulator[fragment] = rdna_wmma_bf16(
              probability_fragments[term], value_fragment,
              accumulator[fragment]);
        }
      }
    }
  }

  // The merge buffers alias the loop buffers: wait until every wave is done.
  __syncthreads();
  {
    const unsigned int query_bits =
        row_tile_wave_magnitude_rdna(query_magnitude);
    const unsigned int key_bits = row_tile_wave_magnitude_rdna(key_magnitude);
    const unsigned int value_bits =
        row_tile_wave_magnitude_rdna(value_magnitude);
    // Non-negative FP32 values (or NaN, caught as a non-finite input)
    // order like their bit patterns.
    const float partial_max = __builtin_bit_cast(
        float, row_tile_wave_max_rdna(
                   __builtin_bit_cast(unsigned int, partial_magnitude)));
    if (lane == 0) {
      const bool finite = max(query_bits, max(key_bits, value_bits)) <
                          kRowTileInfinityBits;
      envelope[0][wave] =
          finite ? fmaxf(partial_max, row_tile_bf16_bits_rdna(query_bits) *
                                          row_tile_bf16_bits_rdna(key_bits))
                 : INFINITY;
      envelope[1][wave] =
          finite ? row_tile_bf16_bits_rdna(value_bits) : INFINITY;
    }
  }
  if (group > 0) {
#pragma unroll
    for (int element = 0; element < 8; ++element) {
#pragma unroll
      for (int fragment = 0; fragment < kRowTileFragments; ++fragment) {
        lds.merge.output[group - 1][quarter][fragment][element][lane] =
            accumulator[fragment][element];
      }
      lds.merge.maximum[group - 1][quarter][element][lane] =
          running_max[element];
      lds.merge.sum[group - 1][quarter][element][lane] = running_sum[element];
    }
  }
  __syncthreads();
  // R and V of the workgroup, and whether they lie inside the envelope.
  float score_range = 0.0f;
  float value_range = 0.0f;
  const auto envelope_inside = [&] {
#pragma unroll
    for (int other = 0; other < Groups * kRowTileWaves; ++other) {
      score_range = fmaxf(score_range, envelope[0][other]);
      value_range = fmaxf(value_range, envelope[1][other]);
    }
    return score_range < kRowTileEnvelopeScore &&
           value_range < kRowTileEnvelopeValue &&
           score_range * value_range < kRowTileEnvelopeProduct;
  };
  if constexpr (Partial) {
    // The merge kernel decides over all chunks of the row tile.
    if (threadIdx.x == 0) {
      (void)envelope_inside();
      const int state = blockIdx.x * gridDim.y + blockIdx.y;
      partial[kRowTileSplitFlagOffset + state] = score_range;
      partial[kRowTileSplitFlagOffset + kRowTileSplitWorkgroups + state] =
          value_range;
    }
  } else {
    // Workgroup-uniform: every thread reads the same envelope values.
    if (__builtin_expect(!envelope_inside(), 0)) {
      // No output row has been written; each row is read again in full
      // before it is written (see attention_decoder_gqa_shared_row_rdna3).
      const int row_end = min(row_start + kRowTileRows, rows);
      const int value_shift = row_tile_value_shift_rdna(value_range);
      for (int row = row_start; row < row_end; ++row) {
        attention_decoder_gqa_shared_row_rdna3<kRowTileSharedKeys>(
            query, key, value, output, row, kv_rows, valid_prefix,
            suffix_start, scale_log2, value_shift, lds.shared);
        // The next row reuses the shared LDS state.
        __syncthreads();
      }
      return;
    }
  }
  if (group != 0) {
    return;
  }
#pragma unroll
  for (int element = 0; element < 8; ++element) {
    float maximum = running_max[element];
#pragma unroll
    for (int other = 1; other < Groups; ++other) {
      maximum =
          fmaxf(maximum, lds.merge.maximum[other - 1][quarter][element][lane]);
    }
    const float own_weight = exp2f(running_max[element] - maximum);
    float denominator = running_sum[element] * own_weight;
    float merged[kRowTileFragments];
#pragma unroll
    for (int fragment = 0; fragment < kRowTileFragments; ++fragment) {
      merged[fragment] = accumulator[fragment][element] * own_weight;
    }
#pragma unroll
    for (int other = 1; other < Groups; ++other) {
      const float weight = exp2f(
          lds.merge.maximum[other - 1][quarter][element][lane] - maximum);
      denominator = fmaf(lds.merge.sum[other - 1][quarter][element][lane],
                         weight, denominator);
#pragma unroll
      for (int fragment = 0; fragment < kRowTileFragments; ++fragment) {
        merged[fragment] = fmaf(
            lds.merge.output[other - 1][quarter][fragment][element][lane],
            weight, merged[fragment]);
      }
    }
    const int tile_row = rdna_wmma_accumulator_row(lane, element);
    if constexpr (Partial) {
      float *state = partial + (static_cast<size_t>(blockIdx.x) * gridDim.y +
                                blockIdx.y) *
                                   kRowTilePartialFloats;
#pragma unroll
      for (int fragment = 0; fragment < kRowTileFragments; ++fragment) {
        state[tile_row * kAttentionDim + dim_start + 16 * fragment + column] =
            merged[fragment];
      }
      if (quarter == 0 && column == 0) {
        state[kRowTileRows * kAttentionDim + tile_row] = maximum;
        state[kRowTileRows * kAttentionDim + kRowTileRows + tile_row] =
            denominator;
      }
    } else {
      const float inverse_denominator = 1.0f / denominator;
      const int row = row_start + tile_row;
      if (row < rows) {
        __hip_bfloat16 *destination = output +
                                      static_cast<size_t>(row) * kAttentionDim +
                                      dim_start + column;
#pragma unroll
        for (int fragment = 0; fragment < kRowTileFragments; ++fragment) {
          destination[16 * fragment] =
              __float2bfloat16(merged[fragment] * inverse_denominator);
        }
      }
    }
  }
}

// Combines the key chunks of one row: block (b, r) writes row 16 b + r. It
// runs after the partial kernel on the same stream, so every read of an
// aliased query row has completed before this kernel writes the output.
// Wave 0 reduces the row's chunk maxima and sums once, one chunk per lane,
// and publishes the chunk weights; every thread then combines its output
// column from independent, coalesced chunk loads. If any chunk of the row
// tile lies outside the magnitude envelope, the block computes the row as
// the shared kernel does instead; this block is the row's only reader and
// writer, so the in-place case stays safe.
__global__ __launch_bounds__(kAttentionDim) void attention_decoder_gqa_merge_rdna3_kernel(
    const float *__restrict__ partial, const __hip_bfloat16 *query,
    const __hip_bfloat16 *__restrict__ key,
    const __hip_bfloat16 *__restrict__ value, __hip_bfloat16 *output, int rows,
    int chunks, int kv_rows, int valid_prefix, int suffix_start,
    float scale_log2) {
  static_assert(kRowTileSplitMaxChunks <= 16,
                "one chunk per lane of the first DPP row");
  static_assert(kAttentionDim == kSplitKeyWaves * FLASHRT_RDNA_WAVE_SIZE,
                "the shared kernel's rows need its eight waves");
  __shared__ float chunk_weight[FLASHRT_RDNA_WAVE_SIZE];
  __shared__ float inverse_denominator;
  // -1 inside the envelope, else the shift for V (row_tile_value_shift_rdna).
  __shared__ int outside_shift;
  __shared__ RowTileSharedLds shared;
  const int tile_row = blockIdx.y;
  const int row = blockIdx.x * kRowTileRows + tile_row;
  if (row >= rows) {
    return;
  }
  const float *state = partial + static_cast<size_t>(blockIdx.x) * chunks *
                                     kRowTilePartialFloats;
  // This thread's output column of every chunk. The loads do not depend on
  // the chunk weights, so they are issued before wave 0 forms them. Absent
  // chunks reload the last chunk (with zero weight and a zero value below),
  // so every load is valid and independent of the others.
  float loaded[kRowTileSplitMaxChunks];
  const auto load_partials = [&] {
#pragma unroll
    for (int chunk = 0; chunk < kRowTileSplitMaxChunks; ++chunk) {
      loaded[chunk] = state[static_cast<size_t>(min(chunk, chunks - 1)) *
                                kRowTilePartialFloats +
                            tile_row * kAttentionDim + threadIdx.x];
    }
  };
  if (threadIdx.x < FLASHRT_RDNA_WAVE_SIZE) {
    const int chunk = threadIdx.x;
    const bool present = chunk < chunks;
    const float *statistics =
        state + static_cast<size_t>(present ? chunk : 0) *
                    kRowTilePartialFloats +
        kRowTileRows * kAttentionDim;
    const float chunk_max =
        present ? statistics[tile_row] : kRowTileMaskedScore;
    const float chunk_sum = present ? statistics[kRowTileRows + tile_row] : 0.0f;
    // R and V of the chunk (non-negative, infinite for non-finite input).
    const int state = blockIdx.x * chunks + chunk;
    const float chunk_score =
        present ? partial[kRowTileSplitFlagOffset + state] : 0.0f;
    const float chunk_value =
        present ? partial[kRowTileSplitFlagOffset + kRowTileSplitWorkgroups +
                          state]
                : 0.0f;
    load_partials();
    // Every chunk sits in lanes 0-15 (one DPP row): reduce within the row,
    // then read lane 0.
    const float maximum = row_tile_lane0_rdna(row_tile_max_rdna(chunk_max));
    const float weight = present ? exp2f(chunk_max - maximum) : 0.0f;
    const float denominator =
        row_tile_lane0_rdna(row_tile_sum_rdna(weight * chunk_sum));
    // R and V of the whole row tile (non-negative, never NaN).
    const float score_range =
        row_tile_lane0_rdna(row_tile_max_rdna(chunk_score));
    const float value_range =
        row_tile_lane0_rdna(row_tile_max_rdna(chunk_value));
    const bool inside = score_range < kRowTileEnvelopeScore &&
                        value_range < kRowTileEnvelopeValue &&
                        score_range * value_range < kRowTileEnvelopeProduct;
    const int shift = inside ? -1 : row_tile_value_shift_rdna(value_range);
    chunk_weight[chunk] = weight;
    if (chunk == 0) {
      inverse_denominator = 1.0f / denominator;
      outside_shift = shift;
    }
  } else {
    load_partials();
  }
  // Only LDS values are exchanged; the partial loads stay in flight.
  row_tile_lds_barrier_rdna();
  if (__builtin_expect(outside_shift >= 0, 0)) {
    attention_decoder_gqa_shared_row_rdna3<kRowTileSharedKeys>(
        query, key, value, output, row, kv_rows, valid_prefix, suffix_start,
        scale_log2, outside_shift, shared);
    return;
  }
  float value_sum = 0.0f;
#pragma unroll
  for (int chunk = 0; chunk < kRowTileSplitMaxChunks; ++chunk) {
    // An absent chunk contributes nothing, even if the reloaded state of the
    // last chunk is infinite (0 * inf would be NaN).
    value_sum = fmaf(chunk < chunks ? loaded[chunk] : 0.0f,
                     chunk_weight[chunk], value_sum);
  }
  output[static_cast<size_t>(row) * kAttentionDim + threadIdx.x] =
      __float2bfloat16(value_sum * inverse_denominator);
}

// The envelope's error bound assumes the Pi0.5 score scale 1/16 (= 1 /
// sqrt(256)); the launchers accept no other.
constexpr float kRowTileScoreScaleContract = 0.0625f;

bool attention_decoder_gqa_wmma_shape_rdna(int query_rows, int kv_rows,
                                           int query_heads, int head_dim,
                                           int valid_prefix,
                                           int suffix_start) {
  return query_rows >= 1 && query_rows <= kAttentionMaxQuery && kv_rows >= 1 &&
         kv_rows <= kAttentionSplitMaxKv && query_heads >= 1 &&
         query_heads <= 16 && head_dim == kAttentionDim && valid_prefix >= 1 &&
         valid_prefix <= suffix_start && suffix_start <= kv_rows;
}

} // namespace

size_t attention_decoder_gqa_wmma_split_workspace_rdna() {
  return kRowTileSplitFlagOffset + 2 * kRowTileSplitWorkgroups;
}

namespace {

// Launches a kernel and raises (leaving no HIP error pending) if the launch
// is rejected, e.g. on an invalidated capture.
void attention_decoder_gqa_launch_rdna3(const char *operation,
                                        const void *kernel, dim3 grid,
                                        dim3 block, void **arguments,
                                        hipStream_t stream,
                                        hipEvent_t completion = nullptr) {
  const hipError_t status = completion == nullptr
      ? hipLaunchKernel(kernel, grid, block, arguments, 0, stream)
      : hipExtLaunchKernel(kernel, grid, block, arguments, 0, stream,
                           nullptr, completion, 0);
  if (status != hipSuccess) {
    (void)hipGetLastError();
    throw std::runtime_error(std::string(operation) +
                             ": kernel launch failed: " +
                             hipGetErrorString(status));
  }
}

} // namespace

void attention_decoder_gqa_wmma_split_rdna(
    const __hip_bfloat16 *query, const __hip_bfloat16 *key,
    const __hip_bfloat16 *value, __hip_bfloat16 *output, float *workspace,
    size_t workspace_floats, int query_rows, int kv_rows, int query_heads,
    int head_dim, int valid_prefix, int suffix_start, float scale,
    hipStream_t stream, hipEvent_t completion, bool &partial_accepted) {
  partial_accepted = false;
  if (!attention_decoder_gqa_wmma_shape_rdna(query_rows, kv_rows, query_heads,
                                             head_dim, valid_prefix,
                                             suffix_start)) {
    throw std::runtime_error(
        "attention_decoder_gqa_wmma_split_rdna: unsupported shape");
  }
  if (scale != kRowTileScoreScaleContract) {
    throw std::runtime_error(
        "attention_decoder_gqa_wmma_split_rdna: the score scale must be "
        "1/16");
  }
  const int rows = query_rows * query_heads;
  const int row_tiles = (rows + kRowTileRows - 1) / kRowTileRows;
  if (row_tiles > kRowTileSplitMaxRowTiles || workspace == nullptr ||
      workspace_floats < attention_decoder_gqa_wmma_split_workspace_rdna()) {
    throw std::runtime_error(
        "attention_decoder_gqa_wmma_split_rdna: unsupported rows or "
        "workspace");
  }
  constexpr int groups = 2;
  const int valid_keys = valid_prefix + (kv_rows - suffix_start);
  const int tiles = (valid_keys + kRowTileKeys - 1) / kRowTileKeys;
  const int target_chunks = std::max(
      1, std::min(kRowTileSplitMaxChunks, kRowTileSplitWorkgroups / row_tiles));
  const int chunk_tiles = (tiles + target_chunks - 1) / target_chunks;
  const int chunks = (tiles + chunk_tiles - 1) / chunk_tiles;
  if (row_tiles * chunks > kRowTileSplitWorkgroups) {
    throw std::runtime_error(
        "attention_decoder_gqa_wmma_split_rdna: chunk states exceed workspace");
  }
  // The same scale as attention_decoder_gqa_splitkey_rdna, which rows outside
  // the envelope reproduce.
  float scale_log2 = scale * 1.4426950408889634f;
  int rows_argument = rows;
  int kv_rows_argument = kv_rows;
  int valid_prefix_argument = valid_prefix;
  int suffix_start_argument = suffix_start;
  int chunk_tiles_argument = chunk_tiles;
  int chunks_argument = chunks;
  const __hip_bfloat16 *query_argument = query;
  const __hip_bfloat16 *key_argument = key;
  const __hip_bfloat16 *value_argument = value;
  __hip_bfloat16 *output_argument = output;
  float *partial_argument = workspace;
  const float *merge_partial_argument = workspace;
  void *partial_arguments[] = {
      &query_argument,        &key_argument,          &value_argument,
      &output_argument,       &partial_argument,      &rows_argument,
      &kv_rows_argument,      &valid_prefix_argument, &suffix_start_argument,
      &scale_log2,            &chunk_tiles_argument};
  void *merge_arguments[] = {
      &merge_partial_argument, &query_argument,         &key_argument,
      &value_argument,         &output_argument,        &rows_argument,
      &chunks_argument,        &kv_rows_argument,       &valid_prefix_argument,
      &suffix_start_argument,  &scale_log2};
  // The merge reads the states the partial kernel writes: it is submitted
  // only after the partial launch was accepted. If the merge fails, the
  // caller must quarantine the scratch used by the accepted partial.
  attention_decoder_gqa_launch_rdna3(
      "attention_decoder_gqa_wmma_split_rdna",
      reinterpret_cast<const void *>(
          &attention_decoder_gqa_wmma_rdna3_kernel<groups, true>),
      dim3(row_tiles, chunks),
      dim3(groups * kRowTileWaves * FLASHRT_RDNA_WAVE_SIZE), partial_arguments,
      stream);
  partial_accepted = true;
  attention_decoder_gqa_launch_rdna3(
      "attention_decoder_gqa_wmma_split_rdna",
      reinterpret_cast<const void *>(&attention_decoder_gqa_merge_rdna3_kernel),
      dim3(row_tiles, kRowTileRows), dim3(kAttentionDim), merge_arguments,
      stream, completion);
}

void attention_decoder_gqa_wmma_rdna(const __hip_bfloat16 *query,
                                     const __hip_bfloat16 *key,
                                     const __hip_bfloat16 *value,
                                     __hip_bfloat16 *output, int query_rows,
                                     int kv_rows, int query_heads, int head_dim,
                                     int valid_prefix, int suffix_start,
                                     float scale, hipStream_t stream) {
  if (!attention_decoder_gqa_wmma_shape_rdna(query_rows, kv_rows, query_heads,
                                             head_dim, valid_prefix,
                                             suffix_start)) {
    throw std::runtime_error(
        "attention_decoder_gqa_wmma_rdna: unsupported Pi0.5 shape");
  }
  if (scale != kRowTileScoreScaleContract) {
    throw std::runtime_error(
        "attention_decoder_gqa_wmma_rdna: the score scale must be 1/16");
  }
  constexpr int groups = 2;
  int rows = query_rows * query_heads;
  const dim3 grid((rows + kRowTileRows - 1) / kRowTileRows);
  float scale_log2 = scale * 1.4426950408889634f;
  int chunk_tiles = 0;
  const __hip_bfloat16 *query_argument = query;
  const __hip_bfloat16 *key_argument = key;
  const __hip_bfloat16 *value_argument = value;
  __hip_bfloat16 *output_argument = output;
  float *partial_argument = nullptr;
  void *arguments[] = {&query_argument,   &key_argument,  &value_argument,
                       &output_argument,  &partial_argument, &rows,
                       &kv_rows,          &valid_prefix,  &suffix_start,
                       &scale_log2,       &chunk_tiles};
  attention_decoder_gqa_launch_rdna3(
      "attention_decoder_gqa_wmma_rdna",
      reinterpret_cast<const void *>(
          &attention_decoder_gqa_wmma_rdna3_kernel<groups, false>),
      grid, dim3(groups * kRowTileWaves * FLASHRT_RDNA_WAVE_SIZE), arguments,
      stream);
}
#endif // FLASHRT_AMD_RDNA3
