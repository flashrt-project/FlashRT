// Softmax attention of stated arithmetic: a query row's result depends on that row, on its sample's first `count` keys
// and values, and on nothing else (not on the batch, the launch grid, the block a row falls in, or what lies behind
// the valid keys). A training engine and an inference pipeline that compile this file compute the same bits. The file
// is self-contained (CUDA headers and ops.cuh) and is kept byte for byte the same wherever it is used.
//
// A sample's keys are compact: the valid ones in their order, key index 0 .. count - 1. Per query row q:
//   s[k]  the fp32 dot product of q and key k over the head dimension: tensor-core products (bf16 x bf16 into an fp32
//         accumulator), 16 columns a step in ascending order from +0; columns past the head dimension are zeros.
//         The columns are the model's: where q and k are stored with their rotary pairs adjacent (`pairs`: stored
//         column 2 j is column j, stored column 2 j + 1 is column head_dim / 2 + j) the kernel reads them back in
//         the model's order, so the products of a step are the same sixteen whichever way the rows are stored.
//   t[k]  = s[k] * c, rounded once (c = scale * log2 e, an fp32 constant: see scale_log2e).
//   n[k]  = t[k] rounded to the nearest integer (ties to even);  f[k] = t[k] - n[k]  (exact).
//   M     = the maximum of n[k] over the valid keys.
//   e[k]  = 2^f[k] * 2^(n[k] - M): 2^f is the chain g = fma(f, g, c_j) over j = 7 .. 1 from g = c_7, then
//         fma(f, g, 1), with c_j = (ln 2)^j / j!; the power of two scales it exactly. 0 when M - n[k] > 64.
//   l     = the sum of e[k] in a structure fixed by the key index: chunks of 32 keys in ascending order,
//         l = l + chunk from +0; a chunk's sum is (a0 + a1) + (a2 + a3), where a_j adds the chunk's keys with
//         (k mod 8) in {2j, 2j + 1} in ascending order from +0.
//   w[k]  = bf16(e[k]), nearest even; 0 for k >= count.
//   A[d]  = the sum over the keys of w[k] * v[k, d]: tensor-core products into an fp32 accumulator, 16 keys a step in
//         ascending order from +0.
//   O[d]  = bf16(A[d] / l), the quotient rounded to nearest, then to bf16.
// Every fp32 operation other than the tensor-core products is an IEEE instruction (ops.cuh), so a host evaluates
// t .. w and O from the device's s and A bit for bit; the tensor-core products themselves a host bounds.
//
// The maximum is exact and needs every score before any weight: the kernel walks the keys twice (the scores are cheap,
// the weights are the cost). The weights are not divided by l before the products with the values: one division per
// output element instead of one per key, and no third walk.
//
// With `w_out` the kernel also writes w (the keys of the tiles it walks, below the row pitch) and l per row, for a
// backward that wants the probabilities p = w / l, and optionally t; the output's bits are the same with and without.
//
// Layouts (bf16 row-major). q and out: [groups, rows, minor, head_dim], a block of `q_group` elements per group; k and
// v: [groups, keys, minor, head_dim], `kv_group` elements per group. `minor` interleaved heads share the rows (each
// head attends over its own keys and values); a model whose heads share one key / value head passes rows = tokens *
// heads and minor = 1. count: one int per group (`counts`), or the same for every group. head_dim a multiple of 8, at
// most HD (the padded head dimension the kernel is instantiated for, a multiple of 16).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "ops.cuh"

namespace shared_arith {

// c of the definition for a model's attention scale.
inline float scale_log2e(float scale) { return static_cast<float>(static_cast<double>(scale) * 1.4426950408889634); }

namespace attention_detail {

constexpr int kRows = 64;     // query rows a block (4 warps of 16)
constexpr int kWarps = kRows / 16;
constexpr int kThreads = kWarps * 32;
constexpr int kKeys = 32;     // keys a tile (the chunk of the definition)
constexpr int kNTiles = kKeys / 8;
constexpr int kKSteps = kKeys / 16;
constexpr int kStages = 2;    // K / V tiles in flight
constexpr float kLowest = -3.0e38f;

__device__ __forceinline__ uint32_t smem_addr(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
// 16 bytes from global to shared memory; zeros without a read when not valid.
__device__ __forceinline__ void cp_async_16(void* smem, const void* gmem, bool valid) {
  const int size = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr(smem)), "l"(gmem), "r"(size));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::); }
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
// D = A (16 x 16 bf16, rows) * B (16 x 8 bf16, columns) + D in fp32.
__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float round_int(float v) {
  float r;
  asm("cvt.rni.f32.f32 %0, %1;" : "=f"(r) : "f"(v));
  return r;
}
__device__ __forceinline__ uint32_t pack2(uint16_t lo, uint16_t hi) { return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16); }

}  // namespace attention_detail

// 2^f for |f| <= 1/2 as the definition's chain; host and device.
__host__ __device__ __forceinline__ float pow2_fraction_coefficient(int j) {
  // (ln 2)^j / j!, j = 1 .. 7
  return j == 1   ? 0.6931471805599453f
         : j == 2 ? 0.2402265069591007f
         : j == 3 ? 0.05550410866482158f
         : j == 4 ? 0.009618129107628477f
         : j == 5 ? 0.0013333558146428443f
         : j == 6 ? 0.00015403530393381608f
                  : 1.5252733804059841e-05f;
}

// e of the definition from t and M (the row's maximum of n), on the device.
__device__ __forceinline__ float attention_weight(float t, float m) {
  const float n = attention_detail::round_int(t);
  const float f = sub_rn(t, n);
  const float below = sub_rn(m, n);  // an integer >= 0
  float g = pow2_fraction_coefficient(7);
#pragma unroll
  for (int j = 6; j >= 1; --j) g = fma_rn(f, g, pow2_fraction_coefficient(j));
  g = fma_rn(f, g, 1.0f);
  if (below > 64.0f) return 0.0f;
  union {
    uint32_t u;
    float f;
  } scale;
  scale.u = static_cast<uint32_t>(127 - static_cast<int>(below)) << 23;
  return mul_rn(g, scale.f);
}

struct AttentionArgs {
  const uint16_t* q = nullptr;  // [groups, rows, minor, head_dim]
  const uint16_t* k = nullptr;  // [groups, keys, minor, head_dim]
  const uint16_t* v = nullptr;
  uint16_t* out = nullptr;      // as q
  const int* counts = nullptr;  // valid keys per group (device), or null: `count` for every group
  uint16_t* w_out = nullptr;    // optional: w [groups, minor, rows, w_pitch] bf16 (the keys of the processed tiles)
  float* l_out = nullptr;       // with w_out: l [groups, minor, rows]
  float* t_out = nullptr;       // with w_out, optional: t [groups, minor, rows, w_pitch] fp32 (a test's view of the scores)
  long long q_group = 0, kv_group = 0;  // elements per group of q / out and of k / v
  int groups = 0, minor = 1, rows = 0, head_dim = 0, count = 0, w_pitch = 0;
  float c = 0.0f;               // scale * log2 e (scale_log2e)
  int pairs = 0;                // 1: q and k are stored with their rotary pairs adjacent (head_dim must be HD)
};

template <int HD, bool kWriteW>
__global__ void __launch_bounds__(attention_detail::kThreads, 1) k_attention(AttentionArgs a) {
  using namespace attention_detail;
  constexpr int kStride = HD + 8;  // bf16 elements a shared-memory row: rows start in distinct bank groups
  constexpr int kTile = kKeys * kStride;
  constexpr int kDSteps = HD / 16, kDTiles = HD / 8;
  extern __shared__ __align__(128) uint8_t smem_raw[];
  uint16_t* q_smem = reinterpret_cast<uint16_t*>(smem_raw);
  uint16_t* k_stage = q_smem + kRows * kStride;   // [kStages][kTile]
  uint16_t* v_stage = k_stage + kStages * kTile;  // [kStages][kTile]

  const int group = blockIdx.y / a.minor, head = blockIdx.y % a.minor;
  const int row0 = blockIdx.x * kRows;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int count = a.counts ? a.counts[group] : a.count;
  const int tiles = (count + kKeys - 1) / kKeys;
  const size_t row_pitch = static_cast<size_t>(a.minor) * a.head_dim;
  const uint16_t* qb = a.q + static_cast<size_t>(group) * a.q_group + static_cast<size_t>(head) * a.head_dim;
  const uint16_t* kb = a.k + static_cast<size_t>(group) * a.kv_group + static_cast<size_t>(head) * a.head_dim;
  const uint16_t* vb = a.v + static_cast<size_t>(group) * a.kv_group + static_cast<size_t>(head) * a.head_dim;
  const int chunks = a.head_dim / 8;  // 16-byte pieces of a row

  // rows [first, first + n) of a [.., head_dim] matrix into a shared-memory tile; zeros past `limit` and past head_dim
  const auto load_rows = [&](uint16_t* smem, const uint16_t* base, int first, int n, int limit) {
    for (int c = threadIdx.x; c < n * (HD / 8); c += kThreads) {
      const int r = c / (HD / 8), piece = c % (HD / 8);
      const bool valid = first + r < limit && piece < chunks;
      const uint16_t* src = valid ? base + static_cast<size_t>(first + r) * row_pitch + piece * 8 : base;
      cp_async_16(smem + r * kStride + piece * 8, src, valid);
    }
  };
  // the same for rows stored with their rotary pairs adjacent, into the model's column order: a thread reads 16 bytes
  // (four pairs) and stores their first elements at columns 4 piece .. and their second ones half a row further
  const auto load_pairs = [&](uint16_t* smem, const uint16_t* base, int first, int n, int limit) {
    for (int c = threadIdx.x; c < n * (HD / 8); c += kThreads) {
      const int r = c / (HD / 8), piece = c % (HD / 8);
      uint4 src = make_uint4(0u, 0u, 0u, 0u);
      if (first + r < limit) src = *reinterpret_cast<const uint4*>(base + static_cast<size_t>(first + r) * row_pitch + piece * 8);
      const unsigned long long lo = static_cast<unsigned long long>(src.x & 0xffffu) | (static_cast<unsigned long long>(src.y & 0xffffu) << 16) |
                                    (static_cast<unsigned long long>(src.z & 0xffffu) << 32) | (static_cast<unsigned long long>(src.w & 0xffffu) << 48);
      const unsigned long long hi = static_cast<unsigned long long>(src.x >> 16) | (static_cast<unsigned long long>(src.y >> 16) << 16) |
                                    (static_cast<unsigned long long>(src.z >> 16) << 32) | (static_cast<unsigned long long>(src.w >> 16) << 48);
      *reinterpret_cast<unsigned long long*>(smem + r * kStride + piece * 4) = lo;
      *reinterpret_cast<unsigned long long*>(smem + r * kStride + HD / 2 + piece * 4) = hi;
    }
  };
  const auto load_qk = [&](uint16_t* smem, const uint16_t* base, int first, int n, int limit) {
    if (a.pairs) {
      load_pairs(smem, base, first, n, limit);
    } else {
      load_rows(smem, base, first, n, limit);
    }
  };
  // S[this warp's 16 rows, the tile's 32 keys] = Q K^T
  const auto scores = [&](float (&s)[kNTiles][4], const uint16_t* k_smem) {
#pragma unroll
    for (int n = 0; n < kNTiles; ++n)
#pragma unroll
      for (int i = 0; i < 4; ++i) s[n][i] = 0.0f;
    const uint16_t* a_base = q_smem + (warp * 16 + (lane & 15)) * kStride + (lane >> 4) * 8;
    const uint16_t* b_base = k_smem + ((lane & 7) + ((lane >> 4) << 3)) * kStride + ((lane >> 3) & 1) * 8;
#pragma unroll
    for (int kk = 0; kk < kDSteps; ++kk) {
      uint32_t af[4], bf[kNTiles / 2][4];
      ldmatrix_x4(af, a_base + kk * 16);
#pragma unroll
      for (int n2 = 0; n2 < kNTiles / 2; ++n2) ldmatrix_x4(bf[n2], b_base + n2 * 16 * kStride + kk * 16);
#pragma unroll
      for (int n2 = 0; n2 < kNTiles / 2; ++n2) {
        mma_bf16(s[2 * n2], af, bf[n2][0], bf[n2][1]);
        mma_bf16(s[2 * n2 + 1], af, bf[n2][2], bf[n2][3]);
      }
    }
  };

  load_qk(q_smem, qb, row0, kRows, a.rows);
  load_qk(k_stage, kb, 0, kKeys, count);
  cp_async_commit();

  // ---- the first walk: M per row ----
  float m[2] = {kLowest, kLowest};  // the lane's rows: warp * 16 + g and + 8
  float s[kNTiles][4];
  for (int j = 0; j < tiles; ++j) {
    const int stage = j & 1, key0 = j * kKeys;
    cp_async_wait_all();
    __syncthreads();
    if (j + 1 < tiles) {
      load_qk(k_stage + (stage ^ 1) * kTile, kb, key0 + kKeys, kKeys, count);
      cp_async_commit();
    }
    scores(s, k_stage + stage * kTile);
#pragma unroll
    for (int n = 0; n < kNTiles; ++n)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int key = key0 + n * 8 + 2 * t + (i & 1);
        const float v = round_int(mul_rn(s[n][i], a.c));
        if (key < count) m[i >> 1] = fmaxf(m[i >> 1], v);
      }
  }
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    m[h] = fmaxf(m[h], __shfl_xor_sync(0xffffffffu, m[h], 1));
    m[h] = fmaxf(m[h], __shfl_xor_sync(0xffffffffu, m[h], 2));
  }

  // ---- the second walk: the weights, their sum and the products with the values ----
  float o[kDTiles][4];
#pragma unroll
  for (int n = 0; n < kDTiles; ++n)
#pragma unroll
    for (int i = 0; i < 4; ++i) o[n][i] = 0.0f;
  float l[2] = {0.0f, 0.0f};
  const int r_lo = row0 + warp * 16 + g, r_hi = r_lo + 8;
  __syncthreads();  // the first walk's last tile is done everywhere before stage 0 is refilled
  load_qk(k_stage, kb, 0, kKeys, count);
  load_rows(v_stage, vb, 0, kKeys, count);
  cp_async_commit();
  const int v_row0 = (lane & 7) + ((lane >> 3) & 1) * 8, v_col0 = (lane >> 4) * 8;
  for (int j = 0; j < tiles; ++j) {
    const int stage = j & 1, key0 = j * kKeys;
    cp_async_wait_all();
    __syncthreads();
    if (j + 1 < tiles) {
      load_qk(k_stage + (stage ^ 1) * kTile, kb, key0 + kKeys, kKeys, count);
      load_rows(v_stage + (stage ^ 1) * kTile, vb, key0 + kKeys, kKeys, count);
      cp_async_commit();
    }
    scores(s, k_stage + stage * kTile);
    // the lane's keys of the tile, in key order: n * 8 + 2 t + {0, 1}
    float part[2] = {0.0f, 0.0f};
    uint16_t w[kNTiles][4];
#pragma unroll
    for (int n = 0; n < kNTiles; ++n)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int key = key0 + n * 8 + 2 * t + (i & 1), h = i >> 1;
        const float scaled = mul_rn(s[n][i], a.c);
        if constexpr (kWriteW) {
          const int r = h == 0 ? r_lo : r_hi;
          if (a.t_out && r < a.rows && key < a.w_pitch) {
            a.t_out[((static_cast<size_t>(group) * a.minor + head) * a.rows + r) * a.w_pitch + key] = scaled;
          }
        }
        const float e = key < count ? attention_weight(scaled, m[h]) : 0.0f;
        s[n][i] = e;
        w[n][i] = bf16_round(e);
      }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int n = 0; n < kNTiles; ++n) {
        part[h] = add_rn(part[h], s[n][2 * h]);
        part[h] = add_rn(part[h], s[n][2 * h + 1]);
      }
      part[h] = add_rn(part[h], __shfl_xor_sync(0xffffffffu, part[h], 1));  // a0 + a1, a2 + a3
      part[h] = add_rn(part[h], __shfl_xor_sync(0xffffffffu, part[h], 2));  // (a0 + a1) + (a2 + a3)
      l[h] = add_rn(l[h], part[h]);
    }
    if constexpr (kWriteW) {
      const size_t base = (static_cast<size_t>(group) * a.minor + head) * a.rows;
#pragma unroll
      for (int n = 0; n < kNTiles; ++n) {
        const int key = key0 + n * 8 + 2 * t;
        if (key >= a.w_pitch) continue;
        if (r_lo < a.rows) *reinterpret_cast<uint32_t*>(a.w_out + (base + r_lo) * a.w_pitch + key) = pack2(w[n][0], w[n][1]);
        if (r_hi < a.rows) *reinterpret_cast<uint32_t*>(a.w_out + (base + r_hi) * a.w_pitch + key) = pack2(w[n][2], w[n][3]);
      }
    }
    // the weights as the A fragments of the products with V: n8-tiles 2 kk and 2 kk + 1 are the keys of step kk
    uint32_t p[kKSteps][4];
#pragma unroll
    for (int kk = 0; kk < kKSteps; ++kk) {
      p[kk][0] = pack2(w[2 * kk][0], w[2 * kk][1]);
      p[kk][1] = pack2(w[2 * kk][2], w[2 * kk][3]);
      p[kk][2] = pack2(w[2 * kk + 1][0], w[2 * kk + 1][1]);
      p[kk][3] = pack2(w[2 * kk + 1][2], w[2 * kk + 1][3]);
    }
    const uint16_t* v_smem = v_stage + stage * kTile + v_row0 * kStride + v_col0;
#pragma unroll
    for (int kk = 0; kk < kKSteps; ++kk)
#pragma unroll
      for (int n2 = 0; n2 < kDSteps; ++n2) {
        uint32_t vf[4];
        ldmatrix_x4_trans(vf, v_smem + kk * 16 * kStride + n2 * 16);
        mma_bf16(o[2 * n2], p[kk], vf[0], vf[1]);
        mma_bf16(o[2 * n2 + 1], p[kk], vf[2], vf[3]);
      }
  }

  // ---- O = bf16(A / l) ----
  uint16_t* ob = a.out + static_cast<size_t>(group) * a.q_group + static_cast<size_t>(head) * a.head_dim;
#pragma unroll
  for (int n = 0; n < kDTiles; ++n) {
    const int d = n * 8 + 2 * t;
    if (d >= a.head_dim) continue;
    if (r_lo < a.rows) {
      *reinterpret_cast<uint32_t*>(ob + static_cast<size_t>(r_lo) * row_pitch + d) = pack2(bf16_round(div_rn(o[n][0], l[0])), bf16_round(div_rn(o[n][1], l[0])));
    }
    if (r_hi < a.rows) {
      *reinterpret_cast<uint32_t*>(ob + static_cast<size_t>(r_hi) * row_pitch + d) = pack2(bf16_round(div_rn(o[n][2], l[1])), bf16_round(div_rn(o[n][3], l[1])));
    }
  }
  if constexpr (kWriteW) {
    if (t == 0) {
      const size_t base = (static_cast<size_t>(group) * a.minor + head) * a.rows;
      if (r_lo < a.rows) a.l_out[base + r_lo] = l[0];
      if (r_hi < a.rows) a.l_out[base + r_hi] = l[1];
    }
  }
}

template <int HD>
constexpr size_t attention_smem_bytes() {
  return static_cast<size_t>(attention_detail::kRows + 2 * attention_detail::kStages * attention_detail::kKeys) * (HD + 8) * 2;
}

// Launches the attention for the padded head dimension HD (a multiple of 16, at least head_dim). Returns
// cudaErrorInvalidValue for a shape it does not take (nothing is launched) and the launch's error code otherwise.
// Every group needs at least one valid key.
template <int HD>
inline cudaError_t attention(const AttentionArgs& a, cudaStream_t stream) {
  if (a.groups <= 0 || a.rows <= 0) return cudaSuccess;
  if (a.minor <= 0 || a.head_dim <= 0 || a.head_dim > HD || (a.head_dim & 7) || (a.pairs && a.head_dim != HD) || (!a.counts && a.count <= 0) || !a.q || !a.k || !a.v || !a.out ||
      static_cast<long long>(a.groups) * a.minor > 65535 || (a.w_out && (!a.l_out || (a.w_pitch & 1) || a.w_pitch <= 0))) {
    return cudaErrorInvalidValue;
  }
  const size_t smem = attention_smem_bytes<HD>();
  const dim3 grid(static_cast<unsigned>((a.rows + attention_detail::kRows - 1) / attention_detail::kRows), static_cast<unsigned>(a.groups * a.minor));
  if (a.w_out) {
    static bool reserved = false;
    if (!reserved) {
      const cudaError_t err = cudaFuncSetAttribute(k_attention<HD, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
      if (err != cudaSuccess) return err;
      reserved = true;
    }
    k_attention<HD, true><<<grid, attention_detail::kThreads, smem, stream>>>(a);
  } else {
    static bool reserved = false;
    if (!reserved) {
      const cudaError_t err = cudaFuncSetAttribute(k_attention<HD, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
      if (err != cudaSuccess) return err;
      reserved = true;
    }
    k_attention<HD, false><<<grid, attention_detail::kThreads, smem, stream>>>(a);
  }
  return cudaGetLastError();
}

}  // namespace shared_arith
