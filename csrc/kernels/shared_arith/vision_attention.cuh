// Attention of a SigLIP tower (256 tokens, heads of 72, no mask) on the token-major rows the projections write
// ([batch, 256, heads * 72]): no head permutes, no logits or probabilities in memory. The forward kernel of a training
// engine's fused vision attention, the same source, so that an inference pipeline that compiles it computes the
// trainer's bits. Compiled with the compiler's default math flags (expf and the division are the device library's).
//
// Arithmetic: s = fp32 dot(q_i, k_j) (tensor cores), logit = bf16(s), z = bf16(logit * scale); m = max z over the
// row, l = sum of exp(z - m) over 32-key tiles in key order with the running-maximum rescale
// (l = l exp(m_old - m_new) + tile sum); p = bf16(exp(z - m) / l); out = bf16(sum_j p_ij v_j) with fp32 accumulation.
// One block per (batch * head, 128 query rows), 8 warps of 16 rows, K and V streamed through shared memory in
// 32-key tiles. It writes m and l per row (fp32 [batch * heads * 256]).
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace shared_arith {
namespace vision_attention {

constexpr int kTokens = 256;     // SigLIP so400m at 224 x 224 with 14 x 14 patches
constexpr int kHeadDim = 72;
constexpr int kDimPad = 80;      // head columns padded to a multiple of 16 (the last 8 are zero in shared memory)
constexpr int kDimStride = 88;   // shared-memory row stride of [rows, dims] tiles: 176 bytes, 11 chunks (conflict-free ldmatrix)
constexpr int kQRows = 128;      // query rows per block (8 warps x 16)
constexpr int kKeyTile = 64;     // keys per backward pass-2 block
constexpr int kKvRows = 64;      // query rows per pass-2 tile
constexpr int kKeyStride = 72;   // shared-memory row stride of the [queries, 64 keys] g / p tiles: 144 bytes, 9 chunks
constexpr int kWarps = 8;
constexpr int kThreads = 32 * kWarps;
constexpr int kDimTiles = kDimPad / 8;       // n8-tiles over the head columns
constexpr int kDimSteps = kDimPad / 16;      // k-steps over the head columns
constexpr int kKeyChunk = 32;                // keys per streamed K / V tile and S / dP register chunk
constexpr int kChunks = kTokens / kKeyChunk;
constexpr int kChunkTiles = kKeyChunk / 8;   // n8-tiles of a chunk
constexpr float kLowest = -3.4028235e38f;

__device__ __forceinline__ uint32_t smem_addr(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

__device__ __forceinline__ void cp_async_16(void* smem, const void* gmem, bool valid) {
  const int src_size = valid ? 16 : 0;  // src_size 0 fills the 16 bytes with zeros without reading
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr(smem)), "l"(gmem), "r"(src_size));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::); }
__device__ __forceinline__ void cp_async_wait_one() { asm volatile("cp.async.wait_group 1;\n" ::); }  // all but the newest group
constexpr int kStages = 3;  // K / V tiles in flight: one computed, two loading; one barrier per tile

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_addr(p)));
}
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_addr(p)));
}

// D = A (16x16 bf16, row) * B (16x8 bf16, col) + D, fp32.
__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float bf16_round(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  const uint16_t a = __bfloat16_as_ushort(__float2bfloat16_rn(lo)), b = __bfloat16_as_ushort(__float2bfloat16_rn(hi));
  return static_cast<uint32_t>(a) | (static_cast<uint32_t>(b) << 16);
}
__device__ __forceinline__ float lo_bf16(uint32_t v) { return __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(v & 0xffffu))); }
__device__ __forceinline__ float hi_bf16(uint32_t v) { return __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(v >> 16))); }

// Queues `rows` head rows (token row0.. of one head, 72 columns + 8 zero columns) of a token-major matrix into a
// [rows, kDimStride] shared tile. gmem points at the head's column of token 0; row_stride in elements.
template <int kRows>
__device__ __forceinline__ void load_head_rows_async(uint16_t* smem, const uint16_t* gmem, int64_t row0, int64_t row_stride) {
  constexpr int kChunksPerRow = kDimPad / 8;  // 10 chunks of 16 bytes: 9 of data, one of zeros
  for (int c = threadIdx.x; c < kRows * kChunksPerRow; c += kThreads) {
    const int r = c / kChunksPerRow, piece = c % kChunksPerRow;
    const bool valid = piece < kHeadDim / 8;
    const uint16_t* src = gmem + (row0 + r) * row_stride + (valid ? piece * 8 : 0);
    cp_async_16(smem + r * kDimStride + piece * 8, src, valid);
  }
}

// A fragment addresses of a [rows, kDimStride] tile: this warp's 16 rows, the k-step's 16 columns.
__device__ __forceinline__ const uint16_t* a_frag_ptr(const uint16_t* tile, int row0, int lane) {
  return tile + (row0 + (lane & 15)) * kDimStride + (lane >> 4) * 8;
}
// B fragments (two n8-tiles) of a tile stored [n, k] (k contiguous): n0.. n0 + 15 rows, the k-step's 16 columns.
__device__ __forceinline__ const uint16_t* b_frag_ptr_nk(const uint16_t* tile, int n0, int stride, int lane) {
  return tile + (n0 + (lane & 7) + ((lane >> 4) << 3)) * stride + ((lane >> 3) & 1) * 8;
}
// B fragments (two n8-tiles) of a tile stored [k, n] (n contiguous), loaded transposed: k0.. k0 + 15 rows, n0.. n0 + 15.
__device__ __forceinline__ const uint16_t* b_frag_ptr_kn(const uint16_t* tile, int k0, int n0, int stride, int lane) {
  return tile + (k0 + (lane & 7) + ((lane >> 3) & 1) * 8) * stride + n0 + (lane >> 4) * 8;
}

// S chunk [16 rows of this warp, 8 kTiles keys] = Q K^T (or dP = dO V^T) against a [keys, dims] tile starting at key0.
template <int kTiles>
__device__ __forceinline__ void qk_chunk(float (&s)[kTiles][4], const uint16_t* q_tile, int warp_row0, const uint16_t* k_tile, int key0, int lane) {
#pragma unroll
  for (int n = 0; n < kTiles; ++n)
#pragma unroll
    for (int i = 0; i < 4; ++i) s[n][i] = 0.0f;
  const uint16_t* a_base = a_frag_ptr(q_tile, warp_row0, lane);
#pragma unroll
  for (int kk = 0; kk < kDimSteps; ++kk) {
    uint32_t a[4];
    ldmatrix_x4(a, a_base + kk * 16);
#pragma unroll
    for (int n2 = 0; n2 < kTiles / 2; ++n2) {
      uint32_t b[4];
      ldmatrix_x4(b, b_frag_ptr_nk(k_tile, key0 + n2 * 16, kDimStride, lane) + kk * 16);
      mma_bf16(s[2 * n2], a, b[0], b[1]);
      mma_bf16(s[2 * n2 + 1], a, b[2], b[3]);
    }
  }
}

// Row-wise reductions over the 4 lanes that share a row of a C fragment.
__device__ __forceinline__ float quad_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float quad_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v + __shfl_xor_sync(0xffffffffu, v, 2);
}

// out[16 rows, 80 dims] += P (A fragments from the probability chunk) V (tile [keys, dims] starting at key0, transposed
// loads). a_of(n2, i) gives the packed bf16x2 A register i of the k-step over keys 16 n2.. 16 n2 + 15 of the chunk.
template <int kTiles, typename AFn>
__device__ __forceinline__ void pv_chunk(float (&o)[kDimTiles][4], AFn a_of, const uint16_t* v_tile, int key0, int lane) {
#pragma unroll
  for (int n2 = 0; n2 < kTiles / 2; ++n2) {
    uint32_t a[4] = {a_of(n2, 0), a_of(n2, 1), a_of(n2, 2), a_of(n2, 3)};
#pragma unroll
    for (int d2 = 0; d2 < kDimTiles / 2; ++d2) {
      uint32_t b[4];
      ldmatrix_x4_trans(b, b_frag_ptr_kn(v_tile, key0 + n2 * 16, d2 * 16, kDimStride, lane));
      mma_bf16(o[2 * d2], a, b[0], b[1]);
      mma_bf16(o[2 * d2 + 1], a, b[2], b[3]);
    }
  }
}

// Stores a warp's [16 rows, 72 dims] fp32 accumulators as bf16 into token-major head rows.
__device__ __forceinline__ void store_rows(const float (&o)[kDimTiles][4], uint16_t* out, int64_t row0, int64_t row_stride, int lane) {
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int n = 0; n < kDimTiles; ++n) {
    const int col = n * 8 + 2 * t;
    if (col >= kHeadDim) continue;
    *reinterpret_cast<uint32_t*>(out + (row0 + g) * row_stride + col) = pack_bf16x2(o[n][0], o[n][1]);
    *reinterpret_cast<uint32_t*>(out + (row0 + g + 8) * row_stride + col) = pack_bf16x2(o[n][2], o[n][3]);
  }
}

struct FwdSmem {
  uint16_t q[kQRows * kDimStride];
  uint16_t k[kStages][kKeyChunk * kDimStride];
  uint16_t v[kStages][kKeyChunk * kDimStride];
};

// Waits for tile c of a kStages-deep cp.async stream (tiles c + 1 and c + 2 may stay in flight) and makes it visible to
// the block; after it every warp is also done with tile c - 1, so its stage is free for tile c + 2.
__device__ __forceinline__ void tile_ready(int c, int tiles) {
  if (c + 1 < tiles) cp_async_wait_one();  // tiles c and c + 1 are the groups in flight: only c + 1 may stay pending
  else cp_async_wait_all();
  __syncthreads();
}

// z of a chunk from the S accumulators, in place: s[n][0..1] row g keys (2t, 2t+1), s[n][2..3] row g + 8.
template <int kTiles>
__device__ __forceinline__ void chunk_z(float (&s)[kTiles][4], float scale) {
#pragma unroll
  for (int n = 0; n < kTiles; ++n)
#pragma unroll
    for (int i = 0; i < 4; ++i) s[n][i] = bf16_round(bf16_round(s[n][i]) * scale);
}

__global__ void __launch_bounds__(kThreads, 2) k_vision_attention_fwd(const uint16_t* __restrict__ q, const uint16_t* __restrict__ k,
                                                                       const uint16_t* __restrict__ v, uint16_t* __restrict__ out,
                                                                       float* __restrict__ row_m, float* __restrict__ row_l, float scale,
                                                                       int64_t heads, int64_t row_stride) {
  extern __shared__ __align__(128) uint8_t smem_raw[];
  FwdSmem& sm = *reinterpret_cast<FwdSmem*>(smem_raw);
  const int64_t bh = blockIdx.y, b = bh / heads, h = bh % heads;
  const int q0 = blockIdx.x * kQRows;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int64_t head_off = b * kTokens * row_stride + h * kHeadDim;
  const uint16_t* kh = k + head_off;
  const uint16_t* vh = v + head_off;
  load_head_rows_async<kQRows>(sm.q, q + head_off, q0, row_stride);
  load_head_rows_async<kKeyChunk>(sm.k[0], kh, 0, row_stride);
  cp_async_commit();
  load_head_rows_async<kKeyChunk>(sm.k[1], kh, kKeyChunk, row_stride);
  cp_async_commit();

  // pass 1: m and l per row, the K tiles streamed
  float m_lo = kLowest, m_hi = kLowest, l_lo = 0.0f, l_hi = 0.0f;
  for (int c = 0; c < kChunks; ++c) {
    const int stage = c % kStages;
    tile_ready(c, kChunks);
    if (c + 2 < kChunks) {
      load_head_rows_async<kKeyChunk>(sm.k[(c + 2) % kStages], kh, (c + 2) * kKeyChunk, row_stride);
      cp_async_commit();
    }
    float s[kChunkTiles][4];
    qk_chunk<kChunkTiles>(s, sm.q, warp * 16, sm.k[stage], 0, lane);
    chunk_z(s, scale);
    float cm_lo = kLowest, cm_hi = kLowest;
#pragma unroll
    for (int n = 0; n < kChunkTiles; ++n) {
      cm_lo = fmaxf(cm_lo, fmaxf(s[n][0], s[n][1]));
      cm_hi = fmaxf(cm_hi, fmaxf(s[n][2], s[n][3]));
    }
    const float mn_lo = fmaxf(m_lo, quad_max(cm_lo)), mn_hi = fmaxf(m_hi, quad_max(cm_hi));
    float part_lo = 0.0f, part_hi = 0.0f;
#pragma unroll
    for (int n = 0; n < kChunkTiles; ++n) {
      part_lo += expf(s[n][0] - mn_lo) + expf(s[n][1] - mn_lo);
      part_hi += expf(s[n][2] - mn_hi) + expf(s[n][3] - mn_hi);
    }
    l_lo = (c == 0 ? 0.0f : l_lo * expf(m_lo - mn_lo)) + quad_sum(part_lo);
    l_hi = (c == 0 ? 0.0f : l_hi * expf(m_hi - mn_hi)) + quad_sum(part_hi);
    m_lo = mn_lo;
    m_hi = mn_hi;
  }
  __syncthreads();  // pass 1's last tiles are done before pass 2 reuses the stages
  if (t == 0) {
    row_m[bh * kTokens + q0 + warp * 16 + g] = m_lo;
    row_l[bh * kTokens + q0 + warp * 16 + g] = l_lo;
    row_m[bh * kTokens + q0 + warp * 16 + g + 8] = m_hi;
    row_l[bh * kTokens + q0 + warp * 16 + g + 8] = l_hi;
  }
  // pass 2: p = bf16(exp(z - m) / l) as A fragments, out = P V, K and V tiles streamed
  float o[kDimTiles][4];
#pragma unroll
  for (int n = 0; n < kDimTiles; ++n)
#pragma unroll
    for (int i = 0; i < 4; ++i) o[n][i] = 0.0f;
  for (int c = 0; c < 2; ++c) {
    load_head_rows_async<kKeyChunk>(sm.k[c], kh, c * kKeyChunk, row_stride);
    load_head_rows_async<kKeyChunk>(sm.v[c], vh, c * kKeyChunk, row_stride);
    cp_async_commit();
  }
  for (int c = 0; c < kChunks; ++c) {
    const int stage = c % kStages;
    tile_ready(c, kChunks);
    if (c + 2 < kChunks) {
      load_head_rows_async<kKeyChunk>(sm.k[(c + 2) % kStages], kh, (c + 2) * kKeyChunk, row_stride);
      load_head_rows_async<kKeyChunk>(sm.v[(c + 2) % kStages], vh, (c + 2) * kKeyChunk, row_stride);
      cp_async_commit();
    }
    float s[kChunkTiles][4];
    qk_chunk<kChunkTiles>(s, sm.q, warp * 16, sm.k[stage], 0, lane);
    chunk_z(s, scale);
    const auto p_of = [&](int n2, int i) {
      const float* zz = s[2 * n2 + (i >> 1)];
      const float m = (i & 1) ? m_hi : m_lo, l = (i & 1) ? l_hi : l_lo;
      const int base = (i & 1) * 2;
      return pack_bf16x2(expf(zz[base] - m) / l, expf(zz[base + 1] - m) / l);
    };
    pv_chunk<kChunkTiles>(o, p_of, sm.v[stage], 0, lane);
  }
  store_rows(o, out + head_off, q0 + warp * 16, row_stride, lane);
}

// q, k, v, out [batch, 256, heads, 72] bf16 (row_stride = heads * 72 elements); row_m, row_l fp32 [batch * heads * 256].
// Returns cudaErrorInvalidValue for another shape (nothing is launched), else the launch's error code.
inline cudaError_t forward(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out, float* row_m, float* row_l, float scale,
                           long long batch, long long tokens, long long heads, long long head_dim, long long row_stride, cudaStream_t stream) {
  if (tokens != kTokens || head_dim != kHeadDim || batch <= 0 || heads <= 0 || batch * heads > 65535) return cudaErrorInvalidValue;
  static bool reserved = false;
  if (!reserved) {
    const cudaError_t err = cudaFuncSetAttribute(k_vision_attention_fwd, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(FwdSmem)));
    if (err != cudaSuccess) return err;
    reserved = true;
  }
  const dim3 grid(kTokens / kQRows, static_cast<unsigned>(batch * heads));
  k_vision_attention_fwd<<<grid, kThreads, sizeof(FwdSmem), stream>>>(q, k, v, out, row_m, row_l, scale, heads, row_stride);
  return cudaGetLastError();
}

}  // namespace vision_attention
}  // namespace shared_arith
