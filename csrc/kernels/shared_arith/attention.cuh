// Softmax attention of stated arithmetic: a query row's result depends on that row, on its sample's first `count` keys
// and values, and on nothing else (not on the batch, the launch grid, the block a row falls in, the blocks its keys are
// spread over, or what lies behind the valid keys). A training engine and an inference pipeline that compile this file
// compute the same bits. The file is self-contained (CUDA headers and ops.cuh) and is kept byte for byte the same
// wherever it is used.
//
// A sample's keys are compact: the valid ones in their order, key index 0 .. count - 1. They fall into segments of
// G = 128 keys (kSegmentKeys, a constant of the definition): segment j holds the keys j G .. min(j G + G, count) - 1,
// j = 0 .. J - 1 with J = ceil(count / G). Per query row q:
//   s[k]   the fp32 dot product of q and key k over the head dimension: tensor-core products (bf16 x bf16 into an fp32
//          accumulator), 16 columns a step in ascending order from +0; columns past the head dimension are zeros.
//          The columns are the model's: where q and k are stored with their rotary pairs adjacent (`pairs`: stored
//          column 2 i is column i, stored column 2 i + 1 is column head_dim / 2 + i) the kernel reads them back in
//          the model's order, so the products of a step are the same sixteen whichever way the rows are stored.
//   t[k]   = s[k] * c, rounded once (c = scale * log2 e, an fp32 constant: see scale_log2e).
//   n[k]   = t[k] rounded to the nearest integer (ties to even);  f[k] = t[k] - n[k]  (exact).
//   M      = the maximum of n[k] over the valid keys of every segment.
//   e[k]   = 2^f[k] * 2^(n[k] - M): 2^f is the chain g = fma(f, g, c_i) over i = 6 .. 1 from g = c_7, then
//          fma(f, g, 1), with c_i = (ln 2)^i / i!; the power of two scales it exactly. 0 when M - n[k] > 64.
//   l_j    = the sum of e[k] over segment j in a structure fixed by the key index: the segment's chunks of 32 keys in
//          ascending order, l_j = l_j + chunk from +0; a chunk's sum is (a0 + a1) + (a2 + a3), where a_i adds the
//          chunk's keys with (k mod 8) in {2 i, 2 i + 1} in ascending order from +0.
//   l      = the l_j added in ascending order of j: l = (..((+0 + l_0) + l_1) + ..) + l_(J-1).
//   w[k]   = bf16(e[k]), nearest even; 0 for k >= count.
//   A_j[d] = the sum over segment j of w[k] * v[k, d]: tensor-core products into an fp32 accumulator, 16 keys a step
//          in ascending order from +0.
//   A[d]   = the A_j[d] added in ascending order of j, as l: (..((+0 + A_0[d]) + A_1[d]) + ..) + A_(J-1)[d].
//   O[d]   = bf16(A[d] / l), the quotient rounded to nearest, then to bf16.
// Every fp32 operation other than the tensor-core products is an IEEE instruction (ops.cuh), so a host evaluates
// t .. w, the l_j and l from the device's s, and O from the device's A_j, bit for bit; the tensor-core products
// themselves a host bounds.
//
// The maximum is exact (a maximum of integers), so the maximum of the segments' maxima is M; it needs every score
// before any weight. The weights are not divided by l before the products with the values: one division per output
// element instead of one per key.
//
// How the kernel evaluates it (none of this changes a bit): a block takes a tile of query rows and one segment at a
// time. The blocks a tile's segments are spread over form a cluster (1 .. 8 blocks: the launch's choice). With no more
// segments than blocks, each block takes the scores of its segment once, keeps them in registers, and the cluster's
// blocks exchange their segments' maxima through distributed shared memory (M); each block then forms its weights, l_j
// and A_j and leaves them in its shared memory, and the cluster's blocks add the segments' partial results in the
// stated order, each block a share of the tile's output elements. With more segments than blocks, a walk over the scores
// gives M first and the blocks take the segments in passes, each block keeping its share's running sums between passes
// (the order of the additions is the same); a cluster of one block is the sequential walk. Block shapes: for a launch
// of few blocks 32 rows a block, two warps a row group sharing a segment staged whole; for more, 64 rows, a warp a row
// group, the keys and values streamed in tiles of 32; when 64-row tiles fill half the device, no cluster: a block
// walks its tile's segments, the scores once for M (eight warps of 32 rows by a chunk), then each segment's l_j and
// A_j onto running sums in registers (sixteen warps: the weights four parts of a segment's chunks times four groups of
// 16 rows, the products with the values 32 rows by 32 columns a warp), the scaled scores of the first walk kept in
// device memory for the second where it can (else taken again). q and k stored with their rotary pairs adjacent land as
// stored and are put in the model's order in shared memory.
//
// With `w_out` the kernel also writes w (the keys of the segments it walks, below the row pitch) and l per row, for a
// backward that wants the probabilities p = w / l, and optionally t, M, the l_j and the A_j (a test's view); the
// output's bits are the same with and without.
//
// Layouts (bf16 row-major). q and out: [groups, rows, minor, head_dim], a block of `q_group` elements per group; k and
// v: [groups, keys, minor, head_dim], `kv_group` elements per group. `minor` interleaved heads share the rows (each
// head attends over its own keys and values); a model whose heads share one key / value head passes rows = tokens *
// heads and minor = 1. count: one int per group (`counts`), or the same for every group. head_dim a multiple of 8, at
// most HD (the padded head dimension the kernel is instantiated for, a multiple of 16).
#pragma once

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <mutex>

#include "ops.cuh"

namespace shared_arith {

// G of the definition: the keys of a segment.
constexpr int kSegmentKeys = 128;

// c of the definition for a model's attention scale.
inline float scale_log2e(float scale) { return static_cast<float>(static_cast<double>(scale) * 1.4426950408889634); }

// The details are this translation unit's own (an unnamed namespace): a library that compiles this header keeps its
// own state (which kernels it has given their shared memory, the walk's stash), not one shared through a symbol the
// dynamic linker would make one across every library of a process that has it (another library with this header).
namespace attention_detail {
namespace {

constexpr int kChunk = 32;      // keys of a chunk of l_j's structure
constexpr int kMaxSpread = 8;   // blocks of a cluster
constexpr float kLowest = -3.0e38f;
constexpr size_t kSmemLimit = 227 * 1024;

__device__ __forceinline__ uint32_t smem_addr(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
// 16 bytes from global to shared memory; zeros without a read when not valid.
__device__ __forceinline__ void cp_async_16(void* smem, const void* gmem, bool valid) {
  const int size = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr(smem)), "l"(gmem), "r"(size));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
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
// bf16(lo) | bf16(hi) << 16, each rounded to nearest even: the bits of bf16_round for finite values (the weights are)
__device__ __forceinline__ uint32_t bf16x2_rn(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

// The blocks of a cluster: every thread of every block arrives, then waits; the shared-memory writes before it are
// visible to the cluster's reads after it. Before SM90 there are no clusters: the launch gives a row tile one block,
// and the cluster is the block.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
__device__ __forceinline__ void cluster_sync() { __syncthreads(); }
__device__ __forceinline__ uint32_t cluster_addr(uint32_t addr, int) { return addr; }
__device__ __forceinline__ uint32_t cluster_addr(const void* p, int rank) { return cluster_addr(smem_addr(p), rank); }
__device__ __forceinline__ float cluster_load(uint32_t addr) {
  float v;
  asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(v) : "r"(addr) : "memory");
  return v;
}
__device__ __forceinline__ float4 cluster_load4(uint32_t addr) {
  float4 v;
  asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr) : "memory");
  return v;
}
#else
__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
// A shared-memory address of this block as the same location in block `rank` of the cluster.
__device__ __forceinline__ uint32_t cluster_addr(uint32_t addr, int rank) {
  uint32_t r;
  asm("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
__device__ __forceinline__ uint32_t cluster_addr(const void* p, int rank) { return cluster_addr(smem_addr(p), rank); }
__device__ __forceinline__ float cluster_load(uint32_t addr) {
  float v;
  asm volatile("ld.shared::cluster.f32 %0, [%1];\n" : "=f"(v) : "r"(addr) : "memory");
  return v;
}
__device__ __forceinline__ float4 cluster_load4(uint32_t addr) {
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr) : "memory");
  return v;
}
#endif

// Whether the current device has thread-block clusters (SM90 and later), per device.
inline bool device_has_clusters() {
  static int known[64] = {};  // 0 unknown, 1 no, 2 yes
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= 64) return false;
  if (known[device] == 0) {
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess) return false;
    known[device] = major >= 9 ? 2 : 1;
  }
  return known[device] == 2;
}

// The shared memory a block of this device may take (the opt-in limit), asked once a device.
inline size_t device_block_smem() {
  static int known[64] = {};
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= 64) return 0;
  if (known[device] == 0) {
    int bytes = 0;
    if (cudaDeviceGetAttribute(&bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) != cudaSuccess) return 0;
    known[device] = bytes > 0 ? bytes : -1;
  }
  return known[device] > 0 ? static_cast<size_t>(known[device]) : 0;
}

}  // namespace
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
  uint16_t* w_out = nullptr;    // optional: w [groups, minor, rows, w_pitch] bf16 (the keys of the segments walked)
  float* l_out = nullptr;       // with w_out: l [groups, minor, rows]
  float* t_out = nullptr;       // with w_out, optional: t [groups, minor, rows, w_pitch] fp32 (a test's view of the scores)
  float* m_out = nullptr;       // with w_out, optional: M [groups, minor, rows] (a test's view)
  float* ls_out = nullptr;      // with w_out, optional: l_j [groups, minor, rows, seg_pitch] (a test's view)
  float* a_out = nullptr;       // with w_out, optional: A_j [groups, minor, rows, seg_pitch, head_dim] (a test's view)
  long long q_group = 0, kv_group = 0;  // elements per group of q / out and of k / v
  int groups = 0, minor = 1, rows = 0, head_dim = 0, count = 0, w_pitch = 0, seg_pitch = 0;
  float c = 0.0f;               // scale * log2 e (scale_log2e)
  int pairs = 0;                // 1: q and k are stored with their rotary pairs adjacent (head_dim must be HD)
  // The launch's choices (0: the launch picks); none changes a bit. spread: the blocks a row tile's segments are spread
  // over, 1 .. 8; block_rows: query rows a block, 32 or 64; form: 1 the walk, 2 the split, 3 the streamed walk (a
  // device without clusters; block_rows 32 or 64 its rows a block).
  int spread = 0, block_rows = 0, form = 0;
};

namespace attention_detail {
namespace {

// A block: WR warps of 16 query rows times W2 warps that share a segment (the scores: W2 parts of its keys; the products
// with the values: W2 parts of the output columns). NS = 0: the segment's keys and values are staged whole. NS > 0
// (W2 = 1): they stream through NS buffers of 32 keys, and a warp's rows are its own throughout.
template <int HD, int SEG, int WR, int W2, int NS>
struct Plan {
  static constexpr int kRows = 16 * WR, kWarps = WR * W2, kThreads = 32 * kWarps;
  static constexpr int kStride = HD + 8;    // bf16 a staged row of q, k, v: rows start in distinct bank groups
  static constexpr int kPStride = HD + 8;   // fp32 a row of a staged partial result
  static constexpr int kKeys = SEG / W2;    // a warp's keys of the scores
  static constexpr int kCols = HD / W2;     // a warp's output columns
  static constexpr int kNT = kKeys / 8;     // n8 tiles of a warp's scores
  static constexpr int kOT = kCols / 8;     // n8 tiles of a warp's output columns
  static constexpr int kChunks = SEG / kChunk;
  static constexpr int kSteps = SEG / 16;   // k16 steps of the products with the values
  static constexpr int kTiles = 2 * kChunks;  // streamed: the keys' tiles, then the values'
  static constexpr int kItems = kRows * HD / 4;  // 4-column items of the tile's output
  static constexpr bool kStaged = NS == 0;
  static_assert(SEG % kChunk == 0 && kKeys % kChunk == 0 && kCols % 16 == 0 && HD % 16 == 0, "whole chunks and steps a warp");
  static_assert(kStaged || W2 == 1, "streamed tiles: a warp takes every key and column of its rows");
  static constexpr size_t kQBytes = static_cast<size_t>(kRows) * kStride * 2;
  static constexpr size_t kTileBytes = static_cast<size_t>(kChunk) * kStride * 2;
  static constexpr size_t kOffK = kQBytes;  // staged: k [SEG], v [SEG], the weights' fragments [WR][kSteps][4][32] u32
  static constexpr size_t kOffV = kOffK + static_cast<size_t>(SEG) * kStride * 2;
  static constexpr size_t kOffP = kOffV + static_cast<size_t>(SEG) * kStride * 2;
  static constexpr size_t kOffTiles = kQBytes;  // streamed: NS tiles, then the weights' fragments
  static constexpr size_t kOffPStream = kOffTiles + static_cast<size_t>(NS) * kTileBytes;
  static constexpr size_t kOffStat = (kStaged ? kOffP : kOffPStream) + static_cast<size_t>(WR) * kSteps * 128 * 4;
  // the staged partial result: over k and v (staged), over q and the tiles (streamed)
  static constexpr size_t kOffPart = kStaged ? kOffK : 0;
  static_assert(static_cast<size_t>(kRows) * kPStride * 4 <= (kStaged ? kOffP - kOffK : kOffPStream), "the partial result fits");
  static constexpr size_t kStatFloats = static_cast<size_t>(W2) * kRows + static_cast<size_t>(kRows) * kChunks + 4 * kRows;
  static constexpr size_t kOffTot = (kOffStat + kStatFloats * 4 + 15) / 16 * 16;
  // a block's share of the items and the running sums it keeps for them between passes
  __host__ __device__ static int share(int spread) { return (kItems + spread - 1) / spread; }
  __host__ __device__ static int slots(int spread) { return (share(spread) + kThreads - 1) / kThreads; }
  static size_t smem_bytes(int spread) { return kOffTot + static_cast<size_t>(slots(spread)) * kThreads * 16; }
};

// cp.async.wait_group with an operand the unrolled loops know
__device__ __forceinline__ void cp_async_wait_n(int n) {
  switch (n) {
    case 0: cp_async_wait<0>(); break;
    case 1: cp_async_wait<1>(); break;
    case 2: cp_async_wait<2>(); break;
    case 3: cp_async_wait<3>(); break;
    case 4: cp_async_wait<4>(); break;
    case 5: cp_async_wait<5>(); break;
    case 6: cp_async_wait<6>(); break;
    default: cp_async_wait<7>(); break;
  }
}

template <int HD, int SEG, int WR, int W2, int NS, bool kWriteW>
__global__ void __launch_bounds__(Plan<HD, SEG, WR, W2, NS>::kThreads, NS == 0 ? 1 : 2) k_attention(AttentionArgs a, int spread) {
  using P = Plan<HD, SEG, WR, W2, NS>;
  constexpr int kRows = P::kRows, kThreads = P::kThreads, kStride = P::kStride, kPStride = P::kPStride;
  constexpr int kKeys = P::kKeys, kCols = P::kCols, kNT = P::kNT, kOT = P::kOT, kChunks = P::kChunks, kSteps = P::kSteps, kTiles = P::kTiles;
  extern __shared__ __align__(128) uint8_t smem_raw[];
  uint16_t* const q_smem = reinterpret_cast<uint16_t*>(smem_raw);
  uint16_t* const k_smem = reinterpret_cast<uint16_t*>(smem_raw + P::kOffK);
  uint16_t* const v_smem = reinterpret_cast<uint16_t*>(smem_raw + P::kOffV);
  uint32_t* const p_smem = reinterpret_cast<uint32_t*>(smem_raw + (P::kStaged ? P::kOffP : P::kOffPStream));
  uint16_t* const tiles = reinterpret_cast<uint16_t*>(smem_raw + P::kOffTiles);
  float* const part = reinterpret_cast<float*>(smem_raw + P::kOffPart);   // [kRows][kPStride]: A_j
  float* const m_warp = reinterpret_cast<float*>(smem_raw + P::kOffStat);  // [W2][kRows]
  float* const chunk_sum = m_warp + W2 * kRows;                             // [kRows][kChunks]
  float* const m_seg = chunk_sum + kRows * kChunks;                          // the block's segment maxima
  float* const l_seg = m_seg + kRows;                                        // the block's l_j
  float* const m_row = l_seg + kRows;                                        // M
  float* const l_row = m_row + kRows;                                        // l (running over the passes)
  float4* const totals = reinterpret_cast<float4*>(smem_raw + P::kOffTot);  // [slots][kThreads]

  const int rank = static_cast<int>(blockIdx.y);  // the block in the cluster (the cluster spans gridDim.y)
  const int group = blockIdx.z / a.minor, head = blockIdx.z % a.minor;
  const int row0 = blockIdx.x * kRows;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wr = warp % WR, wk = warp / WR;  // the warp's 16 rows; its part of the segment
  const int count = a.counts ? a.counts[group] : a.count;
  const int segments = count > 0 ? (count + SEG - 1) / SEG : 0;
  const bool walk_first = segments > spread;
  const int passes = walk_first ? (segments + spread - 1) / spread : 1;
  const size_t row_pitch = static_cast<size_t>(a.minor) * a.head_dim;
  const uint16_t* qb = a.q + static_cast<size_t>(group) * a.q_group + static_cast<size_t>(head) * a.head_dim;
  const uint16_t* kb = a.k + static_cast<size_t>(group) * a.kv_group + static_cast<size_t>(head) * a.head_dim;
  const uint16_t* vb = a.v + static_cast<size_t>(group) * a.kv_group + static_cast<size_t>(head) * a.head_dim;
  const int pieces = a.head_dim / 8;  // 16-byte pieces of a row
  const size_t out_rows = (static_cast<size_t>(group) * a.minor + head) * a.rows;  // the first row of the w / l / t layouts

  // rows [first, first + n) of a [.., head_dim] matrix into a shared-memory tile; zeros past `limit` and past head_dim
  const auto load_rows = [&](uint16_t* smem, const uint16_t* base, int first, int n, int limit) {
    for (int c = threadIdx.x; c < n * (HD / 8); c += kThreads) {
      const int r = c / (HD / 8), piece = c % (HD / 8);
      const bool valid = first + r < limit && piece < pieces;
      const uint16_t* src = valid ? base + static_cast<size_t>(first + r) * row_pitch + piece * 8 : base;
      cp_async_16(smem + r * kStride + piece * 8, src, valid);
    }
  };
  // rows stored with their rotary pairs adjacent, landed as stored (load_rows): each warp puts rows of its own in the
  // model's column order in place, a lane four pairs (their first elements at columns 4 piece .., their second ones
  // half a row further); q once, each tile of keys as it lands
  const auto order_pairs = [&](uint16_t* smem, int n) {
    for (int r = warp; r < n; r += P::kWarps) {
      uint4 src = make_uint4(0u, 0u, 0u, 0u);
      if (lane < HD / 8) src = *reinterpret_cast<const uint4*>(smem + r * kStride + lane * 8);
      __syncwarp();
      if (lane < HD / 8) {
        const unsigned long long lo = static_cast<unsigned long long>(src.x & 0xffffu) | (static_cast<unsigned long long>(src.y & 0xffffu) << 16) |
                                      (static_cast<unsigned long long>(src.z & 0xffffu) << 32) | (static_cast<unsigned long long>(src.w & 0xffffu) << 48);
        const unsigned long long hi = static_cast<unsigned long long>(src.x >> 16) | (static_cast<unsigned long long>(src.y >> 16) << 16) |
                                      (static_cast<unsigned long long>(src.z >> 16) << 32) | (static_cast<unsigned long long>(src.w >> 16) << 48);
        *reinterpret_cast<unsigned long long*>(smem + r * kStride + lane * 4) = lo;
        *reinterpret_cast<unsigned long long*>(smem + r * kStride + HD / 2 + lane * 4) = hi;
      }
      __syncwarp();
    }
  };
  bool q_ordered = !a.pairs;
  // after q and keys have landed (and a barrier): with pairs, the keys of `smem` (and q, the first time) in the
  // model's order, then a barrier
  const auto order_keys = [&](uint16_t* smem, int n) {
    if (!a.pairs) return;
    if (!q_ordered) order_pairs(q_smem, kRows), q_ordered = true;
    order_pairs(smem, n);
    __syncthreads();
  };
  // S[this warp's 16 rows, `nt` n8 tiles of keys from `keys`] = Q K^T, into s[n0 ..]
  float s[kNT][4];
  const auto scores = [&](const uint16_t* keys, int n0, int nt) {
    const uint16_t* a_base = q_smem + (wr * 16 + (lane & 15)) * kStride + (lane >> 4) * 8;
    const uint16_t* b_base = keys + ((lane & 7) + ((lane >> 4) << 3)) * kStride + ((lane >> 3) & 1) * 8;
#pragma unroll
    for (int n = 0; n < kNT; ++n)
      if (n >= n0 && n < n0 + nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) s[n][i] = 0.0f;
#pragma unroll
    for (int kk = 0; kk < HD / 16; ++kk) {
      uint32_t af[4], bf[kNT / 2][4];
      ldmatrix_x4(af, a_base + kk * 16);
#pragma unroll
      for (int n2 = 0; n2 < kNT / 2; ++n2)
        if (2 * n2 >= n0 && 2 * n2 < n0 + nt) ldmatrix_x4(bf[n2], b_base + (2 * n2 - n0) * 8 * kStride + kk * 16);
#pragma unroll
      for (int n2 = 0; n2 < kNT / 2; ++n2)
        if (2 * n2 >= n0 && 2 * n2 < n0 + nt) {
          mma_bf16(s[2 * n2], af, bf[n2][0], bf[n2][1]);
          mma_bf16(s[2 * n2 + 1], af, bf[n2][2], bf[n2][3]);
        }
    }
  };
  // the lane's keys of the warp's part, in key order: key0 + n * 8 + 2 t + {0, 1}; its rows: r_lo, r_hi of the tile
  const int r_lo = wr * 16 + g, r_hi = r_lo + 8;
  const auto key_max = [&](float (&m)[2], int key0) {
#pragma unroll
    for (int n = 0; n < kNT; ++n)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int key = key0 + n * 8 + 2 * t + (i & 1);
        const float v = round_int(mul_rn(s[n][i], a.c));
        if (key < count) m[i >> 1] = fmaxf(m[i >> 1], v);
      }
  };
  // the block's maxima per row (the warps of a row group, then the parts), then M over the cluster's blocks
  const auto cluster_maximum = [&](float (&m)[2]) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      m[h] = fmaxf(m[h], __shfl_xor_sync(0xffffffffu, m[h], 1));
      m[h] = fmaxf(m[h], __shfl_xor_sync(0xffffffffu, m[h], 2));
    }
    if (W2 == 1) {
      if (t == 0) m_seg[r_lo] = m[0], m_seg[r_hi] = m[1];
    } else {
      if (t == 0) m_warp[wk * kRows + r_lo] = m[0], m_warp[wk * kRows + r_hi] = m[1];
      __syncthreads();
      if (threadIdx.x < kRows) {
        float v = m_warp[threadIdx.x];
#pragma unroll
        for (int w = 1; w < W2; ++w) v = fmaxf(v, m_warp[w * kRows + threadIdx.x]);
        m_seg[threadIdx.x] = v;
      }
    }
    cluster_sync();
    if (threadIdx.x < kRows) {
      const int blocks = segments < spread ? segments : spread;
      float v[kMaxSpread];
#pragma unroll
      for (int r = 0; r < kMaxSpread; ++r) v[r] = r < blocks ? cluster_load(cluster_addr(m_seg + threadIdx.x, r)) : kLowest;
      float mx = kLowest;
#pragma unroll
      for (int r = 0; r < kMaxSpread; ++r) mx = fmaxf(mx, v[r]);
      m_row[threadIdx.x] = mx;
    }
    __syncthreads();
  };
  // streamed: tile i of the segment from seg0 (the keys' tiles, then the values') into its buffer
  const auto load_tile = [&](int i, int seg0) {
    uint16_t* dst = tiles + (i % (NS > 0 ? NS : 1)) * (kChunk * kStride);
    if (i < kChunks) {
      load_rows(dst, kb, seg0 + i * kChunk, kChunk, count);
    } else {
      load_rows(dst, vb, seg0 + (i - kChunks) * kChunk, kChunk, count);
    }
    cp_async_commit();
  };

  load_rows(q_smem, qb, row0, kRows, a.rows);
  cp_async_commit();

  // ---- M first when a pass does not cover the segments: the blocks walk the scores of their segments ----
  if (walk_first) {
    float m[2] = {kLowest, kLowest};
    for (int j = rank; j < segments; j += spread) {
      if constexpr (P::kStaged) {
        __syncthreads();  // k is read everywhere
        load_rows(k_smem, kb, j * SEG, SEG, count);
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();
        order_keys(k_smem, SEG);
        scores(k_smem + wk * kKeys * kStride, 0, kNT);
      } else {
#pragma unroll
        for (int c = 0; c < kChunks; ++c) {
          __syncthreads();  // the buffer is read everywhere
          load_tile(c, j * SEG);
          cp_async_wait<0>();
          __syncthreads();
          order_keys(tiles + (c % NS) * (kChunk * kStride), kChunk);
          scores(tiles + (c % NS) * (kChunk * kStride), 4 * c, 4);
        }
      }
      key_max(m, j * SEG + wk * kKeys);
    }
    cluster_maximum(m);
  }

  // ---- the passes: a segment a block, its weights, l_j and A_j; then the cluster adds them in the stated order ----
  const int v_row0 = (lane & 7) + ((lane >> 3) & 1) * 8, v_col0 = (lane >> 4) * 8;
  for (int pass = 0; pass < passes; ++pass) {
    const int j = pass * spread + rank, seg0 = j * SEG;
    const bool mine = j < segments;
    if (mine) {
      __syncthreads();  // the buffers are free (the previous pass's partial is read everywhere: the cluster's last barrier)
      if constexpr (P::kStaged) {
        load_rows(k_smem, kb, seg0, SEG, count);
        cp_async_commit();
        load_rows(v_smem, vb, seg0, SEG, count);
        cp_async_commit();
        cp_async_wait<1>();  // q and k
        __syncthreads();
        order_keys(k_smem, SEG);
        scores(k_smem + wk * kKeys * kStride, 0, kNT);
      } else {
        if (pass > 0) {  // the previous partial lay over q
          load_rows(q_smem, qb, row0, kRows, a.rows);
          cp_async_commit();
          q_ordered = !a.pairs;
        }
#pragma unroll
        for (int i = 0; i < NS && i < kTiles; ++i) load_tile(i, seg0);
#pragma unroll
        for (int i = 0; i < kChunks; ++i) {
          cp_async_wait_n(NS - 1 < kTiles - 1 - i ? NS - 1 : kTiles - 1 - i);  // tile i (and q)
          __syncthreads();
          order_keys(tiles + (i % NS) * (kChunk * kStride), kChunk);
          scores(tiles + (i % NS) * (kChunk * kStride), 4 * i, 4);
          if (i + NS < kTiles) {
            __syncthreads();
            load_tile(i + NS, seg0);
          }
        }
      }
    }
    if (!walk_first) {
      float m[2] = {kLowest, kLowest};
      if (mine) key_max(m, seg0 + wk * kKeys);
      cluster_maximum(m);
    }
    if (mine) {
      const float m_lo = m_row[r_lo], m_hi = m_row[r_hi];
      const int key0 = seg0 + wk * kKeys;
      // a chunk at a time: the weights, their sum (lane t adds the keys with (k mod 8) in {2 t, 2 t + 1}, then
      // (a0 + a1) + (a2 + a3)), and their bf16 roundings as the A fragments of the products with V (n8 tiles 2 kk and
      // 2 kk + 1 are the keys of step kk), into shared memory. With one warp a row group (W2 = 1) l_j follows in the
      // lane; else from shared memory.
      float l_lane[2] = {0.0f, 0.0f};
#pragma unroll
      for (int c = 0; c < kKeys / kChunk; ++c) {
#pragma unroll
        for (int n = 4 * c; n < 4 * c + 4; ++n)
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int key = key0 + n * 8 + 2 * t + (i & 1), h = i >> 1;
            const float scaled = mul_rn(s[n][i], a.c);
            if constexpr (kWriteW) {
              const int r = row0 + (h == 0 ? r_lo : r_hi);
              if (a.t_out && r < a.rows && key < a.w_pitch) a.t_out[(out_rows + r) * a.w_pitch + key] = scaled;
            }
            s[n][i] = key < count ? attention_weight(scaled, h == 0 ? m_lo : m_hi) : 0.0f;
          }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          float sum = 0.0f;
#pragma unroll
          for (int n = 4 * c; n < 4 * c + 4; ++n) {
            sum = add_rn(sum, s[n][2 * h]);
            sum = add_rn(sum, s[n][2 * h + 1]);
          }
          sum = add_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 1));  // a0 + a1, a2 + a3
          sum = add_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 2));  // (a0 + a1) + (a2 + a3)
          if (W2 == 1) {
            l_lane[h] = add_rn(l_lane[h], sum);  // l_j: the chunks in ascending order from +0
          } else if (t == 0) {
            chunk_sum[(h == 0 ? r_lo : r_hi) * kChunks + wk * (kKeys / kChunk) + c] = sum;
          }
        }
#pragma unroll
        for (int kk = 2 * c; kk < 2 * c + 2; ++kk) {
          const uint32_t f[4] = {bf16x2_rn(s[2 * kk][0], s[2 * kk][1]), bf16x2_rn(s[2 * kk][2], s[2 * kk][3]), bf16x2_rn(s[2 * kk + 1][0], s[2 * kk + 1][1]),
                                 bf16x2_rn(s[2 * kk + 1][2], s[2 * kk + 1][3])};
          if constexpr (kWriteW) {
            const int key = key0 + kk * 16 + 2 * t;
            uint16_t* lo = a.w_out + (out_rows + row0 + r_lo) * a.w_pitch, *hi = a.w_out + (out_rows + row0 + r_hi) * a.w_pitch;
            if (row0 + r_lo < a.rows && key < a.w_pitch) *reinterpret_cast<uint32_t*>(lo + key) = f[0];
            if (row0 + r_hi < a.rows && key < a.w_pitch) *reinterpret_cast<uint32_t*>(hi + key) = f[1];
            if (row0 + r_lo < a.rows && key + 8 < a.w_pitch) *reinterpret_cast<uint32_t*>(lo + key + 8) = f[2];
            if (row0 + r_hi < a.rows && key + 8 < a.w_pitch) *reinterpret_cast<uint32_t*>(hi + key + 8) = f[3];
          }
          uint32_t* dst = p_smem + (wr * kSteps + wk * (kKeys / 16) + kk) * 128 + lane;
          dst[0] = f[0], dst[32] = f[1], dst[64] = f[2], dst[96] = f[3];
        }
      }
      if (W2 == 1 && t == 0) l_seg[r_lo] = l_lane[0], l_seg[r_hi] = l_lane[1];
      float o[kOT][4];
#pragma unroll
      for (int n = 0; n < kOT; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) o[n][i] = 0.0f;
      // A_j: the segment's steps of 16 keys in ascending order from +0; this warp's columns
      if constexpr (P::kStaged) {
        cp_async_wait<0>();  // v
        __syncthreads();
        if (W2 > 1 && threadIdx.x < kRows) {  // l_j: the chunks in ascending order from +0
          float l = 0.0f;
#pragma unroll
          for (int c = 0; c < kChunks; ++c) l = add_rn(l, chunk_sum[threadIdx.x * kChunks + c]);
          l_seg[threadIdx.x] = l;
        }
        const uint16_t* v_base = v_smem + v_row0 * kStride + wk * kCols + v_col0;
#pragma unroll 2
        for (int kk = 0; kk < kSteps; ++kk) {
          const uint32_t* src = p_smem + (wr * kSteps + kk) * 128 + lane;
          const uint32_t f[4] = {src[0], src[32], src[64], src[96]};
#pragma unroll
          for (int n2 = 0; n2 < kOT / 2; ++n2) {
            uint32_t vf[4];
            ldmatrix_x4_trans(vf, v_base + kk * 16 * kStride + n2 * 16);
            mma_bf16(o[2 * n2], f, vf[0], vf[1]);
            mma_bf16(o[2 * n2 + 1], f, vf[2], vf[3]);
          }
        }
      } else {
#pragma unroll
        for (int i = kChunks; i < kTiles; ++i) {
          cp_async_wait_n(NS - 1 < kTiles - 1 - i ? NS - 1 : kTiles - 1 - i);  // tile i
          __syncthreads();
          const uint16_t* v_base = tiles + (i % NS) * (kChunk * kStride) + v_row0 * kStride + v_col0;
#pragma unroll
          for (int kk = 0; kk < 2; ++kk) {
            const uint32_t* src = p_smem + (wr * kSteps + 2 * (i - kChunks) + kk) * 128 + lane;  // this warp's own rows
            const uint32_t f[4] = {src[0], src[32], src[64], src[96]};
#pragma unroll
            for (int n2 = 0; n2 < kOT / 2; ++n2) {
              uint32_t vf[4];
              ldmatrix_x4_trans(vf, v_base + kk * 16 * kStride + n2 * 16);
              mma_bf16(o[2 * n2], f, vf[0], vf[1]);
              mma_bf16(o[2 * n2 + 1], f, vf[2], vf[3]);
            }
          }
          if (i + NS < kTiles) {
            __syncthreads();
            load_tile(i + NS, seg0);
          }
        }
      }
      __syncthreads();  // the buffers are read everywhere: the partial goes over them
      if constexpr (kWriteW) {
        if (a.ls_out && threadIdx.x < kRows && row0 + static_cast<int>(threadIdx.x) < a.rows && j < a.seg_pitch) {
          a.ls_out[(out_rows + row0 + threadIdx.x) * a.seg_pitch + j] = l_seg[threadIdx.x];
        }
      }
#pragma unroll
      for (int n = 0; n < kOT; ++n) {
        const int d = wk * kCols + n * 8 + 2 * t;
        *reinterpret_cast<float2*>(part + r_lo * kPStride + d) = make_float2(o[n][0], o[n][1]);
        *reinterpret_cast<float2*>(part + r_hi * kPStride + d) = make_float2(o[n][2], o[n][3]);
        if constexpr (kWriteW) {
          if (a.a_out && j < a.seg_pitch && d < a.head_dim) {
            const size_t hd = static_cast<size_t>(a.head_dim);
            if (row0 + r_lo < a.rows) *reinterpret_cast<float2*>(a.a_out + ((out_rows + row0 + r_lo) * a.seg_pitch + j) * hd + d) = make_float2(o[n][0], o[n][1]);
            if (row0 + r_hi < a.rows) *reinterpret_cast<float2*>(a.a_out + ((out_rows + row0 + r_hi) * a.seg_pitch + j) * hd + d) = make_float2(o[n][2], o[n][3]);
          }
        }
      }
    }
    cluster_sync();  // the pass's partial results are in the blocks' shared memory

    // ---- l, then this block's share of A: the pass's segments in ascending order onto the running sums ----
    const int blocks = segments - pass * spread < spread ? segments - pass * spread : spread;
    if (threadIdx.x < kRows) {
      float v[kMaxSpread];
#pragma unroll
      for (int r = 0; r < kMaxSpread; ++r) v[r] = r < blocks ? cluster_load(cluster_addr(l_seg + threadIdx.x, r)) : 0.0f;
      float l = pass == 0 ? 0.0f : l_row[threadIdx.x];
#pragma unroll
      for (int r = 0; r < kMaxSpread; ++r)
        if (r < blocks) l = add_rn(l, v[r]);
      l_row[threadIdx.x] = l;
    }
    __syncthreads();
    const bool last = pass == passes - 1;
    const int share = P::share(spread), first = rank * share, end = first + share < P::kItems ? first + share : P::kItems;
    int slot = 0;
    for (int item = first + static_cast<int>(threadIdx.x); item < end; item += kThreads, ++slot) {
      const int r = item / (HD / 4), d = (item % (HD / 4)) * 4;
      const uint32_t src = smem_addr(part + r * kPStride + d);
      float4 v[kMaxSpread];  // every block's partial first, then the additions in order
#pragma unroll
      for (int x = 0; x < kMaxSpread; ++x)
        if (x < blocks) v[x] = cluster_load4(cluster_addr(src, x));
      float4 sum = pass == 0 ? make_float4(0.0f, 0.0f, 0.0f, 0.0f) : totals[slot * kThreads + threadIdx.x];
#pragma unroll
      for (int x = 0; x < kMaxSpread; ++x)
        if (x < blocks) sum.x = add_rn(sum.x, v[x].x), sum.y = add_rn(sum.y, v[x].y), sum.z = add_rn(sum.z, v[x].z), sum.w = add_rn(sum.w, v[x].w);
      if (!last) {
        totals[slot * kThreads + threadIdx.x] = sum;
        continue;
      }
      // O = bf16(A / l)
      if (d < a.head_dim && row0 + r < a.rows) {
        const float l = l_row[r];
        uint16_t* dst = a.out + static_cast<size_t>(group) * a.q_group + static_cast<size_t>(head) * a.head_dim + static_cast<size_t>(row0 + r) * row_pitch + d;
        *reinterpret_cast<uint2*>(dst) = make_uint2(pack2(bf16_round(div_rn(sum.x, l)), bf16_round(div_rn(sum.y, l))),
                                                    pack2(bf16_round(div_rn(sum.z, l)), bf16_round(div_rn(sum.w, l))));
      }
    }
    if constexpr (kWriteW) {
      if (last && rank == 0 && threadIdx.x < kRows && row0 + static_cast<int>(threadIdx.x) < a.rows) {
        a.l_out[out_rows + row0 + threadIdx.x] = l_row[threadIdx.x];
        if (a.m_out) a.m_out[out_rows + row0 + threadIdx.x] = m_row[threadIdx.x];
      }
    }
    cluster_sync();  // the partial results are read everywhere: the next pass's loads, or the exit, may follow
  }
  cp_async_wait<0>();
}

// ---- the split: a block a (row tile, segment), no cluster, three launches ----
// The cluster's two exchanges through device memory. The first launch leaves each segment's row maxima and its scaled
// scores; the second takes M from the maxima, then from the scores and the values its segment's weights, l_j and A_j as
// a cluster's block does, and leaves l_j and A_j; the third adds them in the stated order, a thread four output
// elements, and writes O. No block waits for another, so the
// blocks need not be resident together. Staged segments, 32 rows a block (Plan<HD, SEG, 2, W2, 0>); without w_out.
template <int HD, int SEG, int WR, int W2, int kPhase>
__global__ void __launch_bounds__(Plan<HD, SEG, WR, W2, 0>::kThreads, 1) k_attention_split(AttentionArgs a, float* scratch) {
  using P = Plan<HD, SEG, WR, W2, 0>;
  constexpr int kRows = P::kRows, kThreads = P::kThreads, kStride = P::kStride;
  constexpr int kKeys = P::kKeys, kCols = P::kCols, kNT = P::kNT, kOT = P::kOT, kChunks = P::kChunks, kSteps = P::kSteps;
  extern __shared__ __align__(128) uint8_t smem_raw[];
  uint16_t* const q_smem = reinterpret_cast<uint16_t*>(smem_raw);
  uint16_t* const k_smem = reinterpret_cast<uint16_t*>(smem_raw + P::kOffK);
  uint16_t* const v_smem = reinterpret_cast<uint16_t*>(smem_raw + P::kOffV);
  uint32_t* const p_smem = reinterpret_cast<uint32_t*>(smem_raw + P::kOffP);
  float* const m_warp = reinterpret_cast<float*>(smem_raw + P::kOffStat);  // [W2][kRows]
  float* const chunk_sum = m_warp + W2 * kRows;                             // [kRows][kChunks]
  float* const m_row = chunk_sum + kRows * kChunks;                          // M
  float* const l_row = m_row + kRows;                                        // l_j

  const int j = static_cast<int>(blockIdx.y), J = static_cast<int>(gridDim.y);
  const int group = blockIdx.z / a.minor, head = blockIdx.z % a.minor;
  const int row0 = blockIdx.x * kRows;
  const size_t tile = static_cast<size_t>(blockIdx.z) * gridDim.x + blockIdx.x, tiles = static_cast<size_t>(gridDim.z) * gridDim.x;
  float* const seg_max = scratch;                                    // [tiles][J][kRows]
  float* const l_part = seg_max + tiles * J * kRows;                 // [tiles][J][kRows]
  float* const a_part = l_part + tiles * J * kRows;                  // [tiles][J][kRows][HD]
  float* const t_part = a_part + tiles * J * kRows * HD;             // [tiles][J][thread][kNT * 4]: the scaled scores
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wr = warp % WR, wk = warp / WR;
  const int count = a.counts ? a.counts[group] : a.count;
  const int segments = count > 0 ? (count + SEG - 1) / SEG : 0;
  const bool mine = j < segments;
  const size_t row_pitch = static_cast<size_t>(a.minor) * a.head_dim;
  const uint16_t* qb = a.q + static_cast<size_t>(group) * a.q_group + static_cast<size_t>(head) * a.head_dim;
  const uint16_t* kb = a.k + static_cast<size_t>(group) * a.kv_group + static_cast<size_t>(head) * a.head_dim;
  const uint16_t* vb = a.v + static_cast<size_t>(group) * a.kv_group + static_cast<size_t>(head) * a.head_dim;
  const int pieces = a.head_dim / 8;
  const int seg0 = j * SEG, key0 = seg0 + wk * kKeys;
  const int r_lo = wr * 16 + g, r_hi = r_lo + 8;

  const auto load_rows = [&](uint16_t* smem, const uint16_t* base, int first, int n, int limit) {
    for (int c = threadIdx.x; c < n * (HD / 8); c += kThreads) {
      const int r = c / (HD / 8), piece = c % (HD / 8);
      const bool valid = first + r < limit && piece < pieces;
      const uint16_t* src = valid ? base + static_cast<size_t>(first + r) * row_pitch + piece * 8 : base;
      cp_async_16(smem + r * kStride + piece * 8, src, valid);
    }
  };
  const auto order_pairs = [&](uint16_t* smem, int n) {
    for (int r = warp; r < n; r += P::kWarps) {
      uint4 src = make_uint4(0u, 0u, 0u, 0u);
      if (lane < HD / 8) src = *reinterpret_cast<const uint4*>(smem + r * kStride + lane * 8);
      __syncwarp();
      if (lane < HD / 8) {
        const unsigned long long lo = static_cast<unsigned long long>(src.x & 0xffffu) | (static_cast<unsigned long long>(src.y & 0xffffu) << 16) |
                                      (static_cast<unsigned long long>(src.z & 0xffffu) << 32) | (static_cast<unsigned long long>(src.w & 0xffffu) << 48);
        const unsigned long long hi = static_cast<unsigned long long>(src.x >> 16) | (static_cast<unsigned long long>(src.y >> 16) << 16) |
                                      (static_cast<unsigned long long>(src.z >> 16) << 32) | (static_cast<unsigned long long>(src.w >> 16) << 48);
        *reinterpret_cast<unsigned long long*>(smem + r * kStride + lane * 4) = lo;
        *reinterpret_cast<unsigned long long*>(smem + r * kStride + HD / 2 + lane * 4) = hi;
      }
      __syncwarp();
    }
  };
  // S[this warp's 16 rows, the warp's keys of the segment] = Q K^T
  float s[kNT][4];
  const auto scores = [&]() {
    const uint16_t* a_base = q_smem + (wr * 16 + (lane & 15)) * kStride + (lane >> 4) * 8;
    const uint16_t* b_base = k_smem + wk * kKeys * kStride + ((lane & 7) + ((lane >> 4) << 3)) * kStride + ((lane >> 3) & 1) * 8;
#pragma unroll
    for (int n = 0; n < kNT; ++n)
#pragma unroll
      for (int i = 0; i < 4; ++i) s[n][i] = 0.0f;
#pragma unroll
    for (int kk = 0; kk < HD / 16; ++kk) {
      uint32_t af[4], bf[kNT / 2][4];
      ldmatrix_x4(af, a_base + kk * 16);
#pragma unroll
      for (int n2 = 0; n2 < kNT / 2; ++n2) ldmatrix_x4(bf[n2], b_base + 2 * n2 * 8 * kStride + kk * 16);
#pragma unroll
      for (int n2 = 0; n2 < kNT / 2; ++n2) {
        mma_bf16(s[2 * n2], af, bf[n2][0], bf[n2][1]);
        mma_bf16(s[2 * n2 + 1], af, bf[n2][2], bf[n2][3]);
      }
    }
  };

  // the first launch's scaled scores of this thread, kept for the second
  float* const t_mine = t_part + ((tile * J + j) * kThreads + threadIdx.x) * (kNT * 4);
  if (mine) {
    if constexpr (kPhase == 0) {
      load_rows(q_smem, qb, row0, kRows, a.rows);
      load_rows(k_smem, kb, seg0, SEG, count);
      cp_async_commit();
      cp_async_wait<0>();
      __syncthreads();
      if (a.pairs) {
        order_pairs(q_smem, kRows);
        order_pairs(k_smem, SEG);
        __syncthreads();
      }
      scores();
#pragma unroll
      for (int n = 0; n < kNT; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) s[n][i] = mul_rn(s[n][i], a.c);
#pragma unroll
      for (int n = 0; n < kNT; ++n) __stcg(reinterpret_cast<float4*>(t_mine) + n, make_float4(s[n][0], s[n][1], s[n][2], s[n][3]));
    } else {
      load_rows(v_smem, vb, seg0, SEG, count);  // the values: the scores are the first launch's
      cp_async_commit();
#pragma unroll
      for (int n = 0; n < kNT; ++n) {
        const float4 v = __ldcg(reinterpret_cast<const float4*>(t_mine) + n);
        s[n][0] = v.x, s[n][1] = v.y, s[n][2] = v.z, s[n][3] = v.w;
      }
    }
  }

  if constexpr (kPhase == 0) {
    // the segment's row maxima of n
    if (!mine) return;
    float m[2] = {kLowest, kLowest};
#pragma unroll
    for (int n = 0; n < kNT; ++n)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int key = key0 + n * 8 + 2 * t + (i & 1);
        const float v = round_int(s[n][i]);  // s holds the scaled scores
        if (key < count) m[i >> 1] = fmaxf(m[i >> 1], v);
      }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      m[h] = fmaxf(m[h], __shfl_xor_sync(0xffffffffu, m[h], 1));
      m[h] = fmaxf(m[h], __shfl_xor_sync(0xffffffffu, m[h], 2));
    }
    if (t == 0) m_warp[wk * kRows + r_lo] = m[0], m_warp[wk * kRows + r_hi] = m[1];
    __syncthreads();
    if (threadIdx.x < kRows) {
      float v = m_warp[threadIdx.x];
#pragma unroll
      for (int w = 1; w < W2; ++w) v = fmaxf(v, m_warp[w * kRows + threadIdx.x]);
      seg_max[(tile * J + j) * kRows + threadIdx.x] = v;
    }
    return;
  } else {
    if (mine) {
      // M: the maximum of the segments' maxima
      if (threadIdx.x < kRows) {
        float mx = kLowest;
        for (int x = 0; x < segments; ++x) mx = fmaxf(mx, __ldcg(seg_max + (tile * J + x) * kRows + threadIdx.x));
        m_row[threadIdx.x] = mx;
      }
      __syncthreads();
      const float m_lo = m_row[r_lo], m_hi = m_row[r_hi];
      // a chunk at a time: the weights, their sum ((a0 + a1) + (a2 + a3) over the lanes), their bf16 roundings as the
      // A fragments of the products with V
      float l_lane[2] = {0.0f, 0.0f};
#pragma unroll
      for (int c = 0; c < kKeys / kChunk; ++c) {
#pragma unroll
        for (int n = 4 * c; n < 4 * c + 4; ++n)
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int key = key0 + n * 8 + 2 * t + (i & 1), h = i >> 1;
            s[n][i] = key < count ? attention_weight(s[n][i], h == 0 ? m_lo : m_hi) : 0.0f;  // s: the scaled scores
          }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          float sum = 0.0f;
#pragma unroll
          for (int n = 4 * c; n < 4 * c + 4; ++n) {
            sum = add_rn(sum, s[n][2 * h]);
            sum = add_rn(sum, s[n][2 * h + 1]);
          }
          sum = add_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 1));
          sum = add_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 2));
          if (W2 == 1) {
            l_lane[h] = add_rn(l_lane[h], sum);
          } else if (t == 0) {
            chunk_sum[(h == 0 ? r_lo : r_hi) * kChunks + wk * (kKeys / kChunk) + c] = sum;
          }
        }
#pragma unroll
        for (int kk = 2 * c; kk < 2 * c + 2; ++kk) {
          const uint32_t f[4] = {bf16x2_rn(s[2 * kk][0], s[2 * kk][1]), bf16x2_rn(s[2 * kk][2], s[2 * kk][3]), bf16x2_rn(s[2 * kk + 1][0], s[2 * kk + 1][1]),
                                 bf16x2_rn(s[2 * kk + 1][2], s[2 * kk + 1][3])};
          uint32_t* dst = p_smem + (wr * kSteps + wk * (kKeys / 16) + kk) * 128 + lane;
          dst[0] = f[0], dst[32] = f[1], dst[64] = f[2], dst[96] = f[3];
        }
      }
      if (W2 == 1 && t == 0) l_row[r_lo] = l_lane[0], l_row[r_hi] = l_lane[1];
      cp_async_wait<0>();  // v
      __syncthreads();
      if (W2 > 1 && threadIdx.x < kRows) {  // l_j: the chunks in ascending order from +0
        float l = 0.0f;
#pragma unroll
        for (int c = 0; c < kChunks; ++c) l = add_rn(l, chunk_sum[threadIdx.x * kChunks + c]);
        l_row[threadIdx.x] = l;
      }
      // A_j: the segment's steps of 16 keys in ascending order from +0; this warp's columns
      float o[kOT][4];
#pragma unroll
      for (int n = 0; n < kOT; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) o[n][i] = 0.0f;
      const int v_row0 = (lane & 7) + ((lane >> 3) & 1) * 8, v_col0 = (lane >> 4) * 8;
      const uint16_t* v_base = v_smem + v_row0 * kStride + wk * kCols + v_col0;
#pragma unroll 2
      for (int kk = 0; kk < kSteps; ++kk) {
        const uint32_t* src = p_smem + (wr * kSteps + kk) * 128 + lane;
        const uint32_t f[4] = {src[0], src[32], src[64], src[96]};
#pragma unroll
        for (int n2 = 0; n2 < kOT / 2; ++n2) {
          uint32_t vf[4];
          ldmatrix_x4_trans(vf, v_base + kk * 16 * kStride + n2 * 16);
          mma_bf16(o[2 * n2], f, vf[0], vf[1]);
          mma_bf16(o[2 * n2 + 1], f, vf[2], vf[3]);
        }
      }
      float* const a_mine = a_part + (tile * J + j) * kRows * HD;
#pragma unroll
      for (int n = 0; n < kOT; ++n) {
        const int d = wk * kCols + n * 8 + 2 * t;
        __stcg(reinterpret_cast<float2*>(a_mine + r_lo * HD + d), make_float2(o[n][0], o[n][1]));
        __stcg(reinterpret_cast<float2*>(a_mine + r_hi * HD + d), make_float2(o[n][2], o[n][3]));
      }
      __syncthreads();  // l_j
      if (threadIdx.x < kRows) __stcg(l_part + (tile * J + j) * kRows + threadIdx.x, l_row[threadIdx.x]);
    }
  }
}

// The split's third launch: a thread four output elements of a row of a tile, the segments' l_j and A_j added in
// ascending order from +0 (each segment's values loaded first, then the additions), O = bf16(A / l).
template <int HD, int ROWS>
__global__ void __launch_bounds__(256) k_attention_split_combine(AttentionArgs a, const float* scratch, int J, int tiles_x) {
  constexpr int kItems = ROWS * HD / 4, kBatch = 8;
  const size_t tiles = static_cast<size_t>(tiles_x) * gridDim.y;
  const size_t tile = static_cast<size_t>(blockIdx.y) * tiles_x + blockIdx.x / ((kItems + 255) / 256);
  const int item = (blockIdx.x % ((kItems + 255) / 256)) * 256 + threadIdx.x;
  if (item >= kItems) return;
  const int r = item / (HD / 4), d = (item % (HD / 4)) * 4;
  const int row0 = static_cast<int>(tile % tiles_x) * ROWS, z = static_cast<int>(tile / tiles_x);
  const int group = z / a.minor, head = z % a.minor;
  if (d >= a.head_dim || row0 + r >= a.rows) return;
  const int count = a.counts ? a.counts[group] : a.count;
  const int segments = count > 0 ? (count + kSegmentKeys - 1) / kSegmentKeys : 0;
  const float* l_part = scratch + tiles * J * ROWS;
  const float* a_part = l_part + tiles * J * ROWS;
  float l = 0.0f;
  float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  for (int x0 = 0; x0 < segments; x0 += kBatch) {
    float lv[kBatch];
    float4 av[kBatch];
#pragma unroll
    for (int i = 0; i < kBatch; ++i)
      if (x0 + i < segments) {
        lv[i] = __ldg(l_part + (tile * J + x0 + i) * ROWS + r);
        av[i] = __ldg(reinterpret_cast<const float4*>(a_part + ((tile * J + x0 + i) * ROWS + r) * HD + d));
      }
#pragma unroll
    for (int i = 0; i < kBatch; ++i)
      if (x0 + i < segments) {
        l = add_rn(l, lv[i]);
        sum.x = add_rn(sum.x, av[i].x), sum.y = add_rn(sum.y, av[i].y), sum.z = add_rn(sum.z, av[i].z), sum.w = add_rn(sum.w, av[i].w);
      }
  }
  const size_t row_pitch = static_cast<size_t>(a.minor) * a.head_dim;
  uint16_t* dst = a.out + static_cast<size_t>(group) * a.q_group + static_cast<size_t>(head) * a.head_dim + static_cast<size_t>(row0 + r) * row_pitch + d;
  *reinterpret_cast<uint2*>(dst) = make_uint2(pack2(bf16_round(div_rn(sum.x, l)), bf16_round(div_rn(sum.y, l))),
                                              pack2(bf16_round(div_rn(sum.z, l)), bf16_round(div_rn(sum.w, l))));
}

// The split's device memory, a buffer a (device, stream), grown (never freed: a captured graph keeps the addresses)
// only outside a capture. Null when it cannot be had: the launch then takes another form.
inline float* split_scratch(size_t floats, cudaStream_t stream) {
  struct Entry {
    int device;
    cudaStream_t stream;
    float* floats;
    size_t room;
  };
  static Entry entries[32] = {};
  static int used = 0;
  static std::mutex lock;
  std::lock_guard<std::mutex> guard(lock);
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess) return nullptr;
  Entry* e = nullptr;
  for (int i = 0; i < used; ++i)
    if (entries[i].device == device && entries[i].stream == stream) e = &entries[i];
  if (e && e->room >= floats) return e->floats;
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &status) != cudaSuccess || status != cudaStreamCaptureStatusNone) {
    cudaGetLastError();
    return nullptr;
  }
  if (!e) {
    if (used == 32) return nullptr;
    e = &entries[used++];
    *e = Entry{device, stream, nullptr, 0};
  }
  const size_t room = floats > 2 * e->room ? floats : 2 * e->room;
  float* f = nullptr;
  if (cudaMalloc(&f, room * sizeof(float)) != cudaSuccess) {
    cudaGetLastError();
    return nullptr;
  }
  e->floats = f, e->room = room;  // the old buffer stays (a graph may hold it)
  return f;
}

// Launches the split: three launches, a block a (row tile, segment, group and head), then a thread four output
// elements. cudaErrorNotReady when its memory cannot be had (nothing is launched).
template <int HD, int SEG, int WR, int W2>
inline cudaError_t launch_split(const AttentionArgs& a, long long segments, cudaStream_t stream) {
  using P = Plan<HD, SEG, WR, W2, 0>;
  const size_t smem = P::kOffTot;
  if (smem > kSmemLimit || smem > device_block_smem() || segments < 1 || segments > 65535) return cudaErrorInvalidValue;
  const dim3 grid(static_cast<unsigned>((a.rows + P::kRows - 1) / P::kRows), static_cast<unsigned>(segments), static_cast<unsigned>(a.groups * a.minor));
  const size_t tiles = static_cast<size_t>(grid.x) * grid.z;
  float* const scratch = split_scratch(tiles * segments * (P::kRows * (2 + HD) + static_cast<size_t>(P::kThreads) * P::kNT * 4), stream);
  if (!scratch) return cudaErrorNotReady;
  void (*first)(AttentionArgs, float*) = k_attention_split<HD, SEG, WR, W2, 0>;
  void (*second)(AttentionArgs, float*) = k_attention_split<HD, SEG, WR, W2, 1>;
  static bool reserved = false;
  if (!reserved) {
    cudaError_t err = cudaFuncSetAttribute(first, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
    if (err == cudaSuccess) err = cudaFuncSetAttribute(second, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
    if (err != cudaSuccess) return err;
    reserved = true;
  }
  first<<<grid, P::kThreads, smem, stream>>>(a, scratch);
  second<<<grid, P::kThreads, smem, stream>>>(a, scratch);
  constexpr int kBlocksATile = (P::kRows * HD / 4 + 255) / 256;
  k_attention_split_combine<HD, P::kRows><<<dim3(grid.x * kBlocksATile, grid.z), 256, 0, stream>>>(a, scratch, static_cast<int>(segments), static_cast<int>(grid.x));
  return cudaGetLastError();
}

constexpr int kStashSegments = 8;  // the segments of a row the walk keeps the scores of

// The multiprocessors of the current device, per device.
inline int device_multiprocessors() {
  static int known[64] = {};
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= 64) return 1;
  if (known[device] == 0 && cudaDeviceGetAttribute(&known[device], cudaDevAttrMultiProcessorCount, device) != cudaSuccess) known[device] = 0;
  return known[device] > 0 ? known[device] : 1;
}

// The walk's fallback from its kept scores, counted: launches that took the products again because the scores could not
// be kept (the walk's kernel could share a multiprocessor with another walk block, no device memory for them, or a
// capture in progress before the memory exists). Each cause is also printed once a device on stderr.
inline std::atomic<long long>& walk_recomputed_counter() {
  static std::atomic<long long> launches{0};
  return launches;
}
inline void walk_recomputed(int device, int cause, const char* why) {
  static std::atomic<bool> told[64][3] = {};
  walk_recomputed_counter().fetch_add(1);
  if (device >= 0 && device < 64 && cause >= 0 && cause < 3 && !told[device][cause].exchange(true)) {
    std::fprintf(stderr, "stated attention: the walk takes its scores' products again on device %d: %s\n", device, why);
  }
}

// Whether a walk kernel may keep its scores in a slot of its multiprocessor: only when no two blocks of any walk kernel
// can be resident on one multiprocessor, by construction: this kernel's occupancy is one block, and one block takes more
// than half a multiprocessor's shared memory (so neither another block of it nor of another walk kernel that keeps its
// scores fits beside it). Asked once a device and kernel.
inline bool walk_alone_on_multiprocessor(const void* kernel, int threads, size_t smem, int device) {
  int blocks = 0, per_sm = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, threads, smem) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  if (cudaDeviceGetAttribute(&per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, device) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return blocks == 1 && 2 * (smem + 1024) > static_cast<size_t>(per_sm);  // (1 KB a block the system reserves)
}

// Device memory for the walk's kept scores, a slot of `slot_floats` a multiprocessor, and a flag a slot (`flags`, zero:
// free), allocated once a device and never freed (a captured graph keeps their addresses). A block takes a free slot
// when it starts and gives it back when it ends: at most one walk block a multiprocessor is resident, so there are as
// many as there can be blocks at once, also when a block resumes on another multiprocessor after a preemption (the
// device shared in time with another context), where a slot named by the multiprocessor would be another block's too.
// Null when the kernel is not alone on its multiprocessor (`alone`), when the memory cannot be had, and while a capture
// is in progress before it exists: the walk then takes the products again (the same bits), and the launch is counted.
// kPool: a walk kernel's own pool (its slots are of its own size).
template <int kPool = 0>
inline float* walk_stash(size_t slot_floats, bool alone, int* slots, int** flags, cudaStream_t stream) {
  static float* stash[64] = {};
  static int* taken[64] = {};
  static size_t room[64] = {};
  static bool failed[64] = {};
  int device = 0;
  *slots = 0;
  *flags = nullptr;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= 64) {
    walk_recomputed(-1, 1, "no device");
    return nullptr;
  }
  if (!alone) {
    walk_recomputed(device, 0, "its kernel could share a multiprocessor with another walk block");
    return nullptr;
  }
  if (failed[device]) {
    walk_recomputed(device, 1, "no device memory for its scores");
    return nullptr;
  }
  if (!stash[device]) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &status) != cudaSuccess || status != cudaStreamCaptureStatusNone) {
      cudaGetLastError();
      walk_recomputed(device, 2, "a capture in progress before the memory for its scores exists");
      return nullptr;
    }
    const int sms = device_multiprocessors();
    const size_t floats = slot_floats * static_cast<size_t>(sms);
    if (cudaMalloc(&stash[device], floats * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&taken[device], static_cast<size_t>(sms) * sizeof(int)) != cudaSuccess ||
        cudaMemset(taken[device], 0, static_cast<size_t>(sms) * sizeof(int)) != cudaSuccess) {
      cudaGetLastError();
      if (stash[device]) cudaFree(stash[device]);
      if (taken[device]) cudaFree(taken[device]);
      stash[device] = nullptr, taken[device] = nullptr, failed[device] = true;
      walk_recomputed(device, 1, "no device memory for its scores");
      return nullptr;
    }
    room[device] = floats;
  }
  *slots = static_cast<int>(room[device] / slot_floats);
  *flags = taken[device];
  return stash[device];
}

// A block that walks every segment of its row tile (no cluster): the scores once for M, then a segment at a time its
// weights, l_j and A_j, added onto the running sums l and A in registers. WR row groups of MR x 16 query rows times
// PARTS warps that share a row group: a warp takes the chunks c = part, part + PARTS, .. of each segment's keys for the
// scores and HD / PARTS of the output columns, for each of its MR tiles of 16 rows (a key's fragments serve them all).
template <int HD, int SEG, int WR, int PARTS, int MR>
struct WalkPlan {
  static constexpr int kParts = PARTS, kChunks = SEG / kChunk, kMine = kChunks / PARTS, kGroups = WR * MR, kRows = 16 * kGroups;
  static constexpr int kWarps = WR * kParts, kThreads = 32 * kWarps, kStride = HD + 8, kCols = HD / kParts, kOT = kCols / 8, kSteps = SEG / 16;
  static_assert(SEG % kChunk == 0 && kChunks % PARTS == 0 && kCols % 16 == 0, "whole chunks and column steps a warp");
  static constexpr size_t kOffK = static_cast<size_t>(kRows) * kStride * 2;        // the segment's keys
  static constexpr size_t kOffV = kOffK + static_cast<size_t>(SEG) * kStride * 2;  // its values (the scores' walk: keys)
  static constexpr size_t kOffP = kOffV + static_cast<size_t>(SEG) * kStride * 2;  // the weights' fragments [kGroups][kSteps][4][32]
  static constexpr size_t kOffStat = kOffP + static_cast<size_t>(kGroups) * kSteps * 128 * 4;
  static constexpr size_t kBytes = kOffStat + (static_cast<size_t>(kRows) * (kChunks + kParts) + 2 * kRows) * 4;
  // the scaled scores a block keeps from the scores' walk for the second (a slot a multiprocessor, kStashSegments
  // segments): [segment][warp][value][lane]
  static constexpr int kValues = kMine * MR * 16;
  static constexpr size_t kSlotFloats = static_cast<size_t>(kStashSegments) * kWarps * kValues * 32;
};

template <int HD, int SEG, int WR, int PARTS, int MR, bool kWriteW>
__global__ void __launch_bounds__(WalkPlan<HD, SEG, WR, PARTS, MR>::kThreads, 1) k_attention_walk(AttentionArgs a, float* stash, int* flags, int slots) {
  using P = WalkPlan<HD, SEG, WR, PARTS, MR>;
  constexpr int kRows = P::kRows, kThreads = P::kThreads, kWarps = P::kWarps, kStride = P::kStride, kParts = P::kParts;
  constexpr int kCols = P::kCols, kOT = P::kOT, kSteps = P::kSteps, kChunks = P::kChunks, kMine = P::kMine;
  extern __shared__ __align__(128) uint8_t smem_raw[];
  uint16_t* const q_smem = reinterpret_cast<uint16_t*>(smem_raw);
  uint16_t* const k_smem = reinterpret_cast<uint16_t*>(smem_raw + P::kOffK);
  uint16_t* const v_smem = reinterpret_cast<uint16_t*>(smem_raw + P::kOffV);
  uint32_t* const p_smem = reinterpret_cast<uint32_t*>(smem_raw + P::kOffP);
  float* const chunk_sum = reinterpret_cast<float*>(smem_raw + P::kOffStat);  // [kRows][kChunks]
  float* const m_part = chunk_sum + kRows * kChunks;                           // [kParts][kRows]
  float* const m_row = m_part + kParts * kRows;
  float* const l_row = m_row + kRows;

  const int group = blockIdx.z / a.minor, head = blockIdx.z % a.minor;
  const int row0 = blockIdx.x * kRows;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wr = warp % WR, wk = warp / WR;  // the warp's row group; its chunks of each segment, its columns
  const int count = a.counts ? a.counts[group] : a.count;
  const int segments = count > 0 ? (count + SEG - 1) / SEG : 0;
  const size_t row_pitch = static_cast<size_t>(a.minor) * a.head_dim;
  const uint16_t* qb = a.q + static_cast<size_t>(group) * a.q_group + static_cast<size_t>(head) * a.head_dim;
  const uint16_t* kb = a.k + static_cast<size_t>(group) * a.kv_group + static_cast<size_t>(head) * a.head_dim;
  const uint16_t* vb = a.v + static_cast<size_t>(group) * a.kv_group + static_cast<size_t>(head) * a.head_dim;
  const int pieces = a.head_dim / 8;
  const size_t out_rows = (static_cast<size_t>(group) * a.minor + head) * a.rows;
  // the scores' walk keeps the scaled scores in a slot the block takes (the one its multiprocessor names if free, else
  // the next free one; walk_stash), and the second walk reads them instead of taking the products again; with no slot
  // it takes them again
  __shared__ int taken_slot;
  if (threadIdx.x == 0) {
    int mine = -1;
    if (stash != nullptr && flags != nullptr && slots > 0 && segments <= kStashSegments) {
      uint32_t smid;
      asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
      for (int k = 0; k < slots && mine < 0; ++k) {
        const int c = static_cast<int>((smid + static_cast<uint32_t>(k)) % static_cast<uint32_t>(slots));
        if (atomicCAS(flags + c, 0, 1) == 0) mine = c;
      }
      __threadfence();
    }
    taken_slot = mine;
  }
  __syncthreads();
  const int slot_index = taken_slot;
  const bool stashed = slot_index >= 0;
  float* const slot = stashed ? stash + static_cast<size_t>(slot_index) * P::kSlotFloats + static_cast<size_t>(warp) * P::kValues * 32 + lane : nullptr;
  const auto stashed_at = [&](int j, int x, int mt, int n, int i) -> size_t {
    return (static_cast<size_t>(j) * kWarps * P::kValues + ((x * MR + mt) * 4 + n) * 4 + i) * 32;
  };
  // the lane's rows: tile mt of the warp's row group, rows g and g + 8 of it
  const auto row_of = [&](int mt, int h) { return (wr * MR + mt) * 16 + g + 8 * h; };

  const auto load_rows = [&](uint16_t* smem, const uint16_t* base, int first, int n, int limit) {
    for (int c = threadIdx.x; c < n * (HD / 8); c += kThreads) {
      const int r = c / (HD / 8), piece = c % (HD / 8);
      const bool valid = first + r < limit && piece < pieces;
      const uint16_t* src = valid ? base + static_cast<size_t>(first + r) * row_pitch + piece * 8 : base;
      cp_async_16(smem + r * kStride + piece * 8, src, valid);
    }
    cp_async_commit();
  };
  // rows stored with their rotary pairs adjacent: as in k_attention, in place into the model's column order
  const auto order_pairs = [&](uint16_t* smem, int n) {
    for (int r = warp; r < n; r += kWarps) {
      uint4 src = make_uint4(0u, 0u, 0u, 0u);
      if (lane < HD / 8) src = *reinterpret_cast<const uint4*>(smem + r * kStride + lane * 8);
      __syncwarp();
      if (lane < HD / 8) {
        const unsigned long long lo = static_cast<unsigned long long>(src.x & 0xffffu) | (static_cast<unsigned long long>(src.y & 0xffffu) << 16) |
                                      (static_cast<unsigned long long>(src.z & 0xffffu) << 32) | (static_cast<unsigned long long>(src.w & 0xffffu) << 48);
        const unsigned long long hi = static_cast<unsigned long long>(src.x >> 16) | (static_cast<unsigned long long>(src.y >> 16) << 16) |
                                      (static_cast<unsigned long long>(src.z >> 16) << 32) | (static_cast<unsigned long long>(src.w >> 16) << 48);
        *reinterpret_cast<unsigned long long*>(smem + r * kStride + lane * 4) = lo;
        *reinterpret_cast<unsigned long long*>(smem + r * kStride + HD / 2 + lane * 4) = hi;
      }
      __syncwarp();
    }
  };
  // S[the warp's MR tiles of 16 rows, its chunks of the segment in `keys`] = Q K^T; s[x][mt] is chunk wk + x PARTS
  float s[kMine][MR][4][4];
  const auto scores = [&](const uint16_t* keys) {
    const uint16_t* a_base = q_smem + (wr * MR * 16 + (lane & 15)) * kStride + (lane >> 4) * 8;
    const uint16_t* b_base = keys + (wk * kChunk + (lane & 7) + ((lane >> 4) << 3)) * kStride + ((lane >> 3) & 1) * 8;
#pragma unroll
    for (int x = 0; x < kMine; ++x)
#pragma unroll
      for (int mt = 0; mt < MR; ++mt)
#pragma unroll
        for (int n = 0; n < 4; ++n)
#pragma unroll
          for (int i = 0; i < 4; ++i) s[x][mt][n][i] = 0.0f;
#pragma unroll
    for (int kk = 0; kk < HD / 16; ++kk) {
      uint32_t af[MR][4];
#pragma unroll
      for (int mt = 0; mt < MR; ++mt) ldmatrix_x4(af[mt], a_base + mt * 16 * kStride + kk * 16);
#pragma unroll
      for (int x = 0; x < kMine; ++x) {
        uint32_t bf[2][4];
        ldmatrix_x4(bf[0], b_base + x * kParts * kChunk * kStride + kk * 16);
        ldmatrix_x4(bf[1], b_base + (x * kParts * kChunk + 16) * kStride + kk * 16);
#pragma unroll
        for (int mt = 0; mt < MR; ++mt)
#pragma unroll
          for (int n2 = 0; n2 < 2; ++n2) {
            mma_bf16(s[x][mt][2 * n2], af[mt], bf[n2][0], bf[n2][1]);
            mma_bf16(s[x][mt][2 * n2 + 1], af[mt], bf[n2][2], bf[n2][3]);
          }
      }
    }
  };

  load_rows(q_smem, qb, row0, kRows, a.rows);

  // ---- the scores' walk: M ----
  // Sixteen warps of 16 rows x one chunk take 3 fragment loads per 4 products; the scores' walk needs no running sums,
  // so (kWide) half the warps take 32 rows x one chunk each (4 loads per 8 products) and the others only load: warp
  // w < 8 has rows 32 (w % 2) .., chunk w / 2, the scores of the second walk's warps (2 (w % 2) + mt, chunk w / 2).
  constexpr bool kWide = WR == 4 && PARTS == 4 && MR == 1 && kMine == 1 && HD == 256;
  constexpr int kTiles1 = kWide ? 2 : MR;  // the 16-row tiles of a warp in the scores' walk
  const bool scoring = !kWide || warp < 8;
  const int wr1 = kWide ? (warp & 1) : wr, wk1 = kWide ? (warp >> 1) : wk;  // the walk's row group (of kTiles1 tiles), chunk
  float m[kTiles1][2];
#pragma unroll
  for (int mt = 0; mt < kTiles1; ++mt) m[mt][0] = m[mt][1] = kLowest;
  float* slot1[kTiles1];  // where a tile's scores go: the slot part of the second walk's warp that reads them
#pragma unroll
  for (int mt = 0; mt < kTiles1; ++mt) {
    const int w2 = kWide ? wk1 * WR + 2 * wr1 + mt : warp;
    slot1[mt] = stashed ? stash + static_cast<size_t>(slot_index) * P::kSlotFloats + static_cast<size_t>(w2) * P::kValues * 32 + lane : nullptr;
  }
  if (segments > 0) load_rows(k_smem, kb, 0, SEG, count);
  for (int j = 0; j < segments; ++j) {
    uint16_t* const keys = (j & 1) ? v_smem : k_smem;
    cp_async_wait<0>();
    __syncthreads();  // the segment has landed; the other buffer is read everywhere
    if (j + 1 < segments) load_rows((j & 1) ? k_smem : v_smem, kb, (j + 1) * SEG, SEG, count);
    if (a.pairs) {
      if (j == 0) order_pairs(q_smem, kRows);
      order_pairs(keys, SEG);
      __syncthreads();
    }
    if constexpr (kWide) {
      if (scoring) {
        float s1[2][4][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
          for (int n = 0; n < 4; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) s1[mt][n][i] = 0.0f;
        const uint16_t* a_base = q_smem + (wr1 * 32 + (lane & 15)) * kStride + (lane >> 4) * 8;
        const uint16_t* b_base = keys + (wk1 * kChunk + (lane & 7) + ((lane >> 4) << 3)) * kStride + ((lane >> 3) & 1) * 8;
#pragma unroll
        for (int kk = 0; kk < HD / 16; ++kk) {
          uint32_t af[2][4], bf[2][4];
          ldmatrix_x4(af[0], a_base + kk * 16);
          ldmatrix_x4(af[1], a_base + 16 * kStride + kk * 16);
          ldmatrix_x4(bf[0], b_base + kk * 16);
          ldmatrix_x4(bf[1], b_base + 16 * kStride + kk * 16);
#pragma unroll
          for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int n2 = 0; n2 < 2; ++n2) {
              mma_bf16(s1[mt][2 * n2], af[mt], bf[n2][0], bf[n2][1]);
              mma_bf16(s1[mt][2 * n2 + 1], af[mt], bf[n2][2], bf[n2][3]);
            }
        }
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
          for (int n = 0; n < 4; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const int key = j * SEG + wk1 * kChunk + n * 8 + 2 * t + (i & 1);
              const float scaled = mul_rn(s1[mt][n][i], a.c);
              if (stashed) slot1[mt][stashed_at(j, 0, 0, n, i)] = scaled;
              if (key < count) m[mt][i >> 1] = fmaxf(m[mt][i >> 1], round_int(scaled));
            }
      }
    } else {
      scores(keys);
#pragma unroll
      for (int x = 0; x < kMine; ++x)
#pragma unroll
        for (int mt = 0; mt < MR; ++mt)
#pragma unroll
          for (int n = 0; n < 4; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const int key = j * SEG + (wk + x * kParts) * kChunk + n * 8 + 2 * t + (i & 1);
              const float scaled = mul_rn(s[x][mt][n][i], a.c);
              if (stashed) slot[stashed_at(j, x, mt, n, i)] = scaled;
              if (key < count) m[mt][i >> 1] = fmaxf(m[mt][i >> 1], round_int(scaled));
            }
    }
  }
  if (scoring) {
#pragma unroll
    for (int mt = 0; mt < kTiles1; ++mt)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float v = m[mt][h];
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
        if (t == 0) m_part[wk1 * kRows + (wr1 * kTiles1 + mt) * 16 + g + 8 * h] = v;
      }
  }
  __syncthreads();  // also: the walk's buffers are read everywhere
  if (threadIdx.x < kRows) {
    float v = m_part[threadIdx.x];
#pragma unroll
    for (int w = 1; w < kParts; ++w) v = fmaxf(v, m_part[w * kRows + threadIdx.x]);
    m_row[threadIdx.x] = v;
    l_row[threadIdx.x] = 0.0f;
  }
  if (segments > 0) {
    if (stashed) {  // the values only, the two buffers in turn
      load_rows(k_smem, vb, 0, SEG, count);
    } else {
      load_rows(k_smem, kb, 0, SEG, count);
      load_rows(v_smem, vb, 0, SEG, count);
    }
  }
  __syncthreads();
  float mrow[MR][2];
#pragma unroll
  for (int mt = 0; mt < MR; ++mt) mrow[mt][0] = m_row[row_of(mt, 0)], mrow[mt][1] = m_row[row_of(mt, 1)];

  // ---- the segments in ascending order: weights, l_j, A_j; l and A from +0 ----
  // The products with the values (kWide): a warp 32 rows (two row groups) x 32 columns, 4 fragment loads per 8
  // products instead of 5 for 16 rows x 64 columns; else the warp's row group x its columns.
  constexpr int kPT = kWide ? 2 : MR, kPN = kWide ? 4 : kOT;
  const int pv_group0 = kWide ? 2 * (warp & 1) : wr * MR, pv_col0 = kWide ? (warp >> 1) * 32 : wk * kCols;
  float acc[kPT][kPN][4];
#pragma unroll
  for (int mt = 0; mt < kPT; ++mt)
#pragma unroll
    for (int n = 0; n < kPN; ++n)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[mt][n][i] = 0.0f;
  const int v_row0 = (lane & 7) + ((lane >> 3) & 1) * 8, v_col0 = (lane >> 4) * 8;
  for (int j = 0; j < segments; ++j) {
    const bool more = j + 1 < segments;
    uint16_t* const vals = stashed ? ((j & 1) ? v_smem : k_smem) : v_smem;
    if (stashed) {
#pragma unroll
      for (int x = 0; x < kMine; ++x)
#pragma unroll
        for (int mt = 0; mt < MR; ++mt)
#pragma unroll
          for (int n = 0; n < 4; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) s[x][mt][n][i] = slot[stashed_at(j, x, mt, n, i)];
      cp_async_wait<0>();  // the values
      __syncthreads();     // and the previous segment's buffers and fragments are read everywhere
      if (more) load_rows((j & 1) ? k_smem : v_smem, vb, (j + 1) * SEG, SEG, count);
    } else {
      cp_async_wait<1>();  // the keys (the values may be in flight)
      __syncthreads();
      if (a.pairs) {
        order_pairs(k_smem, SEG);
        __syncthreads();
      }
      scores(k_smem);
    }
#pragma unroll
    for (int x = 0; x < kMine; ++x)
#pragma unroll
      for (int mt = 0; mt < MR; ++mt) {
        const int c = wk + x * kParts, key0 = j * SEG + c * kChunk;
        const int r_lo = row_of(mt, 0), r_hi = row_of(mt, 1);
        // the chunk's weights, their sum ((a0 + a1) + (a2 + a3), lane t over (k mod 8) in {2 t, 2 t + 1}), the fragments
#pragma unroll
        for (int n = 0; n < 4; ++n)
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int key = key0 + n * 8 + 2 * t + (i & 1), h = i >> 1;
            const float scaled = stashed ? s[x][mt][n][i] : mul_rn(s[x][mt][n][i], a.c);
            if constexpr (kWriteW) {
              const int r = row0 + (h == 0 ? r_lo : r_hi);
              if (a.t_out && r < a.rows && key < a.w_pitch) a.t_out[(out_rows + r) * a.w_pitch + key] = scaled;
            }
            s[x][mt][n][i] = key < count ? attention_weight(scaled, mrow[mt][h]) : 0.0f;
          }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          float sum = 0.0f;
#pragma unroll
          for (int n = 0; n < 4; ++n) {
            sum = add_rn(sum, s[x][mt][n][2 * h]);
            sum = add_rn(sum, s[x][mt][n][2 * h + 1]);
          }
          sum = add_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 1));
          sum = add_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 2));
          if (t == 0) chunk_sum[(h == 0 ? r_lo : r_hi) * kChunks + c] = sum;
        }
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          const uint32_t f[4] = {bf16x2_rn(s[x][mt][2 * kk][0], s[x][mt][2 * kk][1]), bf16x2_rn(s[x][mt][2 * kk][2], s[x][mt][2 * kk][3]),
                                 bf16x2_rn(s[x][mt][2 * kk + 1][0], s[x][mt][2 * kk + 1][1]), bf16x2_rn(s[x][mt][2 * kk + 1][2], s[x][mt][2 * kk + 1][3])};
          if constexpr (kWriteW) {
            const int key = key0 + kk * 16 + 2 * t;
            uint16_t* lo = a.w_out + (out_rows + row0 + r_lo) * a.w_pitch, *hi = a.w_out + (out_rows + row0 + r_hi) * a.w_pitch;
            if (row0 + r_lo < a.rows && key < a.w_pitch) *reinterpret_cast<uint32_t*>(lo + key) = f[0];
            if (row0 + r_hi < a.rows && key < a.w_pitch) *reinterpret_cast<uint32_t*>(hi + key) = f[1];
            if (row0 + r_lo < a.rows && key + 8 < a.w_pitch) *reinterpret_cast<uint32_t*>(lo + key + 8) = f[2];
            if (row0 + r_hi < a.rows && key + 8 < a.w_pitch) *reinterpret_cast<uint32_t*>(hi + key + 8) = f[3];
          }
          uint32_t* dst = p_smem + ((wr * MR + mt) * kSteps + 2 * c + kk) * 128 + lane;
          dst[0] = f[0], dst[32] = f[1], dst[64] = f[2], dst[96] = f[3];
        }
      }
    __syncthreads();  // the keys are read everywhere; the fragments and the chunks' sums are in place
    if (more && !stashed) load_rows(k_smem, kb, (j + 1) * SEG, SEG, count);
    if (threadIdx.x < kRows) {  // l_j: the chunks in ascending order from +0; l = l + l_j
      float l = 0.0f;
#pragma unroll
      for (int c = 0; c < kChunks; ++c) l = add_rn(l, chunk_sum[threadIdx.x * kChunks + c]);
      if constexpr (kWriteW) {
        if (a.ls_out && row0 + static_cast<int>(threadIdx.x) < a.rows && j < a.seg_pitch) a.ls_out[(out_rows + row0 + threadIdx.x) * a.seg_pitch + j] = l;
      }
      l_row[threadIdx.x] = add_rn(l_row[threadIdx.x], l);
    }
    if (!stashed) {
      if (more) {
        cp_async_wait<1>();  // the values
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();
    }
    // A_j over the segment's steps of 16 keys from +0, this warp's columns; A = A + A_j
    float o[kPT][kPN][4];
#pragma unroll
    for (int mt = 0; mt < kPT; ++mt)
#pragma unroll
      for (int n = 0; n < kPN; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) o[mt][n][i] = 0.0f;
    const uint16_t* v_base = vals + v_row0 * kStride + pv_col0 + v_col0;
#pragma unroll 2
    for (int kk = 0; kk < kSteps; ++kk) {
      uint32_t f[kPT][4];
#pragma unroll
      for (int mt = 0; mt < kPT; ++mt) {
        const uint32_t* src = p_smem + ((pv_group0 + mt) * kSteps + kk) * 128 + lane;
        f[mt][0] = src[0], f[mt][1] = src[32], f[mt][2] = src[64], f[mt][3] = src[96];
      }
#pragma unroll
      for (int n2 = 0; n2 < kPN / 2; ++n2) {
        uint32_t vf[4];
        ldmatrix_x4_trans(vf, v_base + kk * 16 * kStride + n2 * 16);
#pragma unroll
        for (int mt = 0; mt < kPT; ++mt) {
          mma_bf16(o[mt][2 * n2], f[mt], vf[0], vf[1]);
          mma_bf16(o[mt][2 * n2 + 1], f[mt], vf[2], vf[3]);
        }
      }
    }
#pragma unroll
    for (int mt = 0; mt < kPT; ++mt)
#pragma unroll
      for (int n = 0; n < kPN; ++n) {
        if constexpr (kWriteW) {
          const int d = pv_col0 + n * 8 + 2 * t, r_lo = (pv_group0 + mt) * 16 + g, r_hi = r_lo + 8;
          if (a.a_out && j < a.seg_pitch && d < a.head_dim) {
            const size_t hd = static_cast<size_t>(a.head_dim);
            if (row0 + r_lo < a.rows) *reinterpret_cast<float2*>(a.a_out + ((out_rows + row0 + r_lo) * a.seg_pitch + j) * hd + d) = make_float2(o[mt][n][0], o[mt][n][1]);
            if (row0 + r_hi < a.rows) *reinterpret_cast<float2*>(a.a_out + ((out_rows + row0 + r_hi) * a.seg_pitch + j) * hd + d) = make_float2(o[mt][n][2], o[mt][n][3]);
          }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[mt][n][i] = add_rn(acc[mt][n][i], o[mt][n][i]);
      }
    if (!stashed) {
      __syncthreads();  // the values and the fragments are read everywhere
      if (more) load_rows(v_smem, vb, (j + 1) * SEG, SEG, count);
    }
  }
  __syncthreads();  // l (with no segment: from the walk's start)

  // ---- O = bf16(A / l) ----
  uint16_t* ob = a.out + static_cast<size_t>(group) * a.q_group + static_cast<size_t>(head) * a.head_dim;
#pragma unroll
  for (int mt = 0; mt < kPT; ++mt) {
    const int r_lo = (pv_group0 + mt) * 16 + g, r_hi = r_lo + 8;
    const float l_lo = l_row[r_lo], l_hi = l_row[r_hi];
#pragma unroll
    for (int n = 0; n < kPN; ++n) {
      const int d = pv_col0 + n * 8 + 2 * t;
      if (d >= a.head_dim) continue;
      if (row0 + r_lo < a.rows) {
        *reinterpret_cast<uint32_t*>(ob + static_cast<size_t>(row0 + r_lo) * row_pitch + d) =
            pack2(bf16_round(div_rn(acc[mt][n][0], l_lo)), bf16_round(div_rn(acc[mt][n][1], l_lo)));
      }
      if (row0 + r_hi < a.rows) {
        *reinterpret_cast<uint32_t*>(ob + static_cast<size_t>(row0 + r_hi) * row_pitch + d) =
            pack2(bf16_round(div_rn(acc[mt][n][2], l_hi)), bf16_round(div_rn(acc[mt][n][3], l_hi)));
      }
    }
  }
  if constexpr (kWriteW) {
    if (threadIdx.x < kRows && row0 + static_cast<int>(threadIdx.x) < a.rows) {
      a.l_out[out_rows + row0 + threadIdx.x] = l_row[threadIdx.x];
      if (a.m_out) a.m_out[out_rows + row0 + threadIdx.x] = m_row[threadIdx.x];
    }
  }
  cp_async_wait<0>();
  // the slot back, once every warp has read its scores
  if (stashed) {
    __syncthreads();
    if (threadIdx.x == 0) {
      __threadfence();
      atomicExch(flags + slot_index, 0);
    }
  }
}

// Launches the walk: a block a row tile, every group and head.
template <int HD, int SEG, int WR, int PARTS, int MR>
inline cudaError_t launch_walk(const AttentionArgs& a, cudaStream_t stream) {
  using P = WalkPlan<HD, SEG, WR, PARTS, MR>;
  if (P::kBytes > kSmemLimit || P::kBytes > device_block_smem()) return cudaErrorInvalidValue;
  void (*kernel)(AttentionArgs, float*, int*, int) = a.w_out ? k_attention_walk<HD, SEG, WR, PARTS, MR, true> : k_attention_walk<HD, SEG, WR, PARTS, MR, false>;
  static bool reserved[2] = {false, false};
  if (!reserved[a.w_out ? 1 : 0]) {
    const cudaError_t err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(P::kBytes));
    if (err != cudaSuccess) return err;
    reserved[a.w_out ? 1 : 0] = true;
  }
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= 64) device = 0;
  static signed char alone[64][2] = {};  // 0 not asked, 1 alone, -1 not
  signed char& verdict = alone[device][a.w_out ? 1 : 0];
  if (verdict == 0) verdict = walk_alone_on_multiprocessor(reinterpret_cast<const void*>(kernel), P::kThreads, P::kBytes, device) ? 1 : -1;
  int slots = 0;
  int* flags = nullptr;
  float* const stash = walk_stash(P::kSlotFloats, verdict == 1, &slots, &flags, stream);
  const dim3 grid(static_cast<unsigned>((a.rows + P::kRows - 1) / P::kRows), 1, static_cast<unsigned>(a.groups * a.minor));
  kernel<<<grid, P::kThreads, P::kBytes, stream>>>(a, stash, flags, slots);
  return cudaGetLastError();
}


// A walk with each segment staged in pieces of PARTS chunks (a warp a chunk of its row group's piece), double
// buffered: a block needs less shared memory than with whole segments, so it takes more rows where a block's shared
// memory is small (64 rows on an A100-class device, half the keys and values read a row of the 32-row walk). The scores
// once for M (the scaled scores kept in device memory for the second walk where a slot can be had, else taken again),
// then a segment at a time, a piece at a time, its weights, l_j (the segment's chunks in ascending order) and A_j (its
// steps of 16 keys in ascending order from +0, over the pieces) onto the running sums l and A. The definition's
// arithmetic, so the walk's bits. Without w_out.
template <int HD, int SEG, int WR, int PARTS>
struct StreamPlan {
  static constexpr int kSub = PARTS * kChunk, kPieces = SEG / kSub, kChunks = SEG / kChunk;
  static constexpr int kRows = 16 * WR, kWarps = WR * PARTS, kThreads = 32 * kWarps, kStride = HD + 8;
  static constexpr int kCols = HD / PARTS, kOT = kCols / 8, kSteps = kSub / 16;  // a warp's columns; a piece's steps
  static_assert(SEG % kSub == 0 && kCols % 16 == 0, "whole pieces a segment and column steps a warp");
  static constexpr size_t kOffB0 = static_cast<size_t>(kRows) * kStride * 2;  // q, then two buffers of a piece
  static constexpr size_t kOffB1 = kOffB0 + static_cast<size_t>(kSub) * kStride * 2;
  static constexpr size_t kOffP = kOffB1 + static_cast<size_t>(kSub) * kStride * 2;  // the piece's weight fragments
  static constexpr size_t kOffStat = kOffP + static_cast<size_t>(WR) * kSteps * 128 * 4;
  static constexpr size_t kBytes = kOffStat + (static_cast<size_t>(kRows) * (kChunks + PARTS) + 2 * kRows) * 4;
  // the kept scaled scores of a block: [piece of the walk][warp][n * 4 + i][lane]
  static constexpr size_t kSlotFloats = static_cast<size_t>(kStashSegments) * kPieces * kWarps * 16 * 32;
};

template <int HD, int SEG, int WR, int PARTS>
__global__ void __launch_bounds__(StreamPlan<HD, SEG, WR, PARTS>::kThreads, 1) k_attention_stream(AttentionArgs a, float* stash, int* flags, int slots) {
  using P = StreamPlan<HD, SEG, WR, PARTS>;
  constexpr int kRows = P::kRows, kThreads = P::kThreads, kWarps = P::kWarps, kStride = P::kStride, kSub = P::kSub, kPieces = P::kPieces;
  constexpr int kChunks = P::kChunks, kCols = P::kCols, kOT = P::kOT, kSteps = P::kSteps;
  extern __shared__ __align__(128) uint8_t smem_raw[];
  uint16_t* const q_smem = reinterpret_cast<uint16_t*>(smem_raw);
  uint16_t* const buf[2] = {reinterpret_cast<uint16_t*>(smem_raw + P::kOffB0), reinterpret_cast<uint16_t*>(smem_raw + P::kOffB1)};
  uint32_t* const p_smem = reinterpret_cast<uint32_t*>(smem_raw + P::kOffP);
  float* const chunk_sum = reinterpret_cast<float*>(smem_raw + P::kOffStat);  // [kRows][kChunks]
  float* const m_part = chunk_sum + kRows * kChunks;                           // [PARTS][kRows]
  float* const m_row = m_part + PARTS * kRows;
  float* const l_row = m_row + kRows;

  const int group = blockIdx.z / a.minor, head = blockIdx.z % a.minor;
  const int row0 = blockIdx.x * kRows;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wr = warp % WR, wk = warp / WR;  // the warp's row group; its chunk of a piece and its columns
  const int count = a.counts ? a.counts[group] : a.count;
  const int segments = count > 0 ? (count + SEG - 1) / SEG : 0;
  const int pieces = segments * kPieces;
  const size_t row_pitch = static_cast<size_t>(a.minor) * a.head_dim;
  const uint16_t* qb = a.q + static_cast<size_t>(group) * a.q_group + static_cast<size_t>(head) * a.head_dim;
  const uint16_t* kb = a.k + static_cast<size_t>(group) * a.kv_group + static_cast<size_t>(head) * a.head_dim;
  const uint16_t* vb = a.v + static_cast<size_t>(group) * a.kv_group + static_cast<size_t>(head) * a.head_dim;
  const int columns = a.head_dim / 8;
  const int r_lo = wr * 16 + g, r_hi = r_lo + 8;
  // the kept scores: a slot the block takes (as the walk's), and gives back at its end
  __shared__ int taken_slot;
  if (threadIdx.x == 0) {
    int mine = -1;
    if (stash != nullptr && flags != nullptr && slots > 0 && segments <= kStashSegments) {
      uint32_t smid;
      asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
      for (int k = 0; k < slots && mine < 0; ++k) {
        const int c = static_cast<int>((smid + static_cast<uint32_t>(k)) % static_cast<uint32_t>(slots));
        if (atomicCAS(flags + c, 0, 1) == 0) mine = c;
      }
      __threadfence();
    }
    taken_slot = mine;
  }
  __syncthreads();
  const int slot_index = taken_slot;
  const bool stashed = slot_index >= 0;
  float* const slot = stashed ? stash + static_cast<size_t>(slot_index) * P::kSlotFloats + static_cast<size_t>(warp) * 16 * 32 + lane : nullptr;
  const auto stashed_at = [&](int piece, int n, int i) -> size_t { return (static_cast<size_t>(piece) * kWarps * 16 + n * 4 + i) * 32; };

  const auto load_rows = [&](uint16_t* smem, const uint16_t* base, int first, int n, int limit) {
    for (int c = threadIdx.x; c < n * (HD / 8); c += kThreads) {
      const int r = c / (HD / 8), piece = c % (HD / 8);
      const bool valid = first + r < limit && piece < columns;
      const uint16_t* src = valid ? base + static_cast<size_t>(first + r) * row_pitch + piece * 8 : base;
      cp_async_16(smem + r * kStride + piece * 8, src, valid);
    }
    cp_async_commit();
  };
  const auto order_pairs = [&](uint16_t* smem, int n) {
    for (int r = warp; r < n; r += kWarps) {
      uint4 src = make_uint4(0u, 0u, 0u, 0u);
      if (lane < HD / 8) src = *reinterpret_cast<const uint4*>(smem + r * kStride + lane * 8);
      __syncwarp();
      if (lane < HD / 8) {
        const unsigned long long lo = static_cast<unsigned long long>(src.x & 0xffffu) | (static_cast<unsigned long long>(src.y & 0xffffu) << 16) |
                                      (static_cast<unsigned long long>(src.z & 0xffffu) << 32) | (static_cast<unsigned long long>(src.w & 0xffffu) << 48);
        const unsigned long long hi = static_cast<unsigned long long>(src.x >> 16) | (static_cast<unsigned long long>(src.y >> 16) << 16) |
                                      (static_cast<unsigned long long>(src.z >> 16) << 32) | (static_cast<unsigned long long>(src.w >> 16) << 48);
        *reinterpret_cast<unsigned long long*>(smem + r * kStride + lane * 4) = lo;
        *reinterpret_cast<unsigned long long*>(smem + r * kStride + HD / 2 + lane * 4) = hi;
      }
      __syncwarp();
    }
  };
  // S[the warp's 16 rows, its chunk of the piece in `keys`] = Q K^T
  float s[4][4];
  const auto scores = [&](const uint16_t* keys) {
    const uint16_t* a_base = q_smem + (wr * 16 + (lane & 15)) * kStride + (lane >> 4) * 8;
    const uint16_t* b_base = keys + (wk * kChunk + (lane & 7) + ((lane >> 4) << 3)) * kStride + ((lane >> 3) & 1) * 8;
#pragma unroll
    for (int n = 0; n < 4; ++n)
#pragma unroll
      for (int i = 0; i < 4; ++i) s[n][i] = 0.0f;
#pragma unroll
    for (int kk = 0; kk < HD / 16; ++kk) {
      uint32_t af[4], bf[2][4];
      ldmatrix_x4(af, a_base + kk * 16);
      ldmatrix_x4(bf[0], b_base + kk * 16);
      ldmatrix_x4(bf[1], b_base + 16 * kStride + kk * 16);
#pragma unroll
      for (int n2 = 0; n2 < 2; ++n2) {
        mma_bf16(s[2 * n2], af, bf[n2][0], bf[n2][1]);
        mma_bf16(s[2 * n2 + 1], af, bf[n2][2], bf[n2][3]);
      }
    }
  };

  load_rows(q_smem, qb, row0, kRows, a.rows);

  // ---- the scores' walk: M (q's fragments held in registers through it) ----
  uint32_t qf[HD / 16][4];
  float m[2] = {kLowest, kLowest};
  if (pieces > 0) load_rows(buf[0], kb, 0, kSub, count);
  for (int x = 0; x < pieces; ++x) {
    uint16_t* const keys = buf[x & 1];
    cp_async_wait<0>();
    __syncthreads();  // the piece has landed; the other buffer is read everywhere
    if (x + 1 < pieces) load_rows(buf[(x + 1) & 1], kb, (x + 1) * kSub, kSub, count);
    if (a.pairs) {
      if (x == 0) order_pairs(q_smem, kRows);
      order_pairs(keys, kSub);
      __syncthreads();
    }
    if (x == 0) {
      const uint16_t* a_base = q_smem + (wr * 16 + (lane & 15)) * kStride + (lane >> 4) * 8;
#pragma unroll
      for (int kk = 0; kk < HD / 16; ++kk) ldmatrix_x4(qf[kk], a_base + kk * 16);
    }
    {
      const uint16_t* b_base = keys + (wk * kChunk + (lane & 7) + ((lane >> 4) << 3)) * kStride + ((lane >> 3) & 1) * 8;
#pragma unroll
      for (int n = 0; n < 4; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) s[n][i] = 0.0f;
#pragma unroll
      for (int kk = 0; kk < HD / 16; ++kk) {
        uint32_t bf[2][4];
        ldmatrix_x4(bf[0], b_base + kk * 16);
        ldmatrix_x4(bf[1], b_base + 16 * kStride + kk * 16);
#pragma unroll
        for (int n2 = 0; n2 < 2; ++n2) {
          mma_bf16(s[2 * n2], qf[kk], bf[n2][0], bf[n2][1]);
          mma_bf16(s[2 * n2 + 1], qf[kk], bf[n2][2], bf[n2][3]);
        }
      }
    }
#pragma unroll
    for (int n = 0; n < 4; ++n)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int key = x * kSub + wk * kChunk + n * 8 + 2 * t + (i & 1);
        const float scaled = mul_rn(s[n][i], a.c);
        if (stashed) slot[stashed_at(x, n, i)] = scaled;
        if (key < count) m[i >> 1] = fmaxf(m[i >> 1], round_int(scaled));
      }
  }
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    float v = m[h];
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    if (t == 0) m_part[wk * kRows + r_lo + 8 * h] = v;
  }
  __syncthreads();  // also: the walk's buffers are read everywhere
  if (threadIdx.x < kRows) {
    float v = m_part[threadIdx.x];
#pragma unroll
    for (int w = 1; w < PARTS; ++w) v = fmaxf(v, m_part[w * kRows + threadIdx.x]);
    m_row[threadIdx.x] = v;
    l_row[threadIdx.x] = 0.0f;
  }
  if (pieces > 0) {
    if (stashed) {  // the values only, the two buffers in turn
      load_rows(buf[0], vb, 0, kSub, count);
    } else {        // the keys and the values of a piece
      load_rows(buf[0], kb, 0, kSub, count);
      load_rows(buf[1], vb, 0, kSub, count);
    }
  }
  __syncthreads();
  const float m_lo = m_row[r_lo], m_hi = m_row[r_hi];

  // ---- the segments in ascending order, a piece at a time: weights, l_j, A_j; l and A from +0 ----
  float acc[kOT][4], o[kOT][4];
#pragma unroll
  for (int n = 0; n < kOT; ++n)
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[n][i] = 0.0f;
  const int v_row0 = (lane & 7) + ((lane >> 3) & 1) * 8, v_col0 = (lane >> 4) * 8;
  // the kept scores of a piece are loaded during the previous piece's products with the values
  float kept[4][4];
  if (stashed && pieces > 0) {
#pragma unroll
    for (int n = 0; n < 4; ++n)
#pragma unroll
      for (int i = 0; i < 4; ++i) kept[n][i] = slot[stashed_at(0, n, i)];
  }
  for (int x = 0; x < pieces; ++x) {
    const int j = x / kPieces, p = x % kPieces;
    const bool more = x + 1 < pieces;
    const uint16_t* vals;
    if (stashed) {
#pragma unroll
      for (int n = 0; n < 4; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) s[n][i] = kept[n][i];
      cp_async_wait<0>();  // the values
      __syncthreads();     // and the previous piece's buffer and fragments are read everywhere
      if (more) load_rows(buf[(x + 1) & 1], vb, (x + 1) * kSub, kSub, count);
      vals = buf[x & 1];
    } else {
      cp_async_wait<0>();  // the keys and the values
      __syncthreads();
      if (a.pairs) {
        order_pairs(buf[0], kSub);
        __syncthreads();
      }
      scores(buf[0]);
      vals = buf[1];
    }
    if (p == 0) {
#pragma unroll
      for (int n = 0; n < kOT; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) o[n][i] = 0.0f;
    }
    // the warp's chunk: its weights, their sum ((a0 + a1) + (a2 + a3), lane t over (k mod 8) in {2 t, 2 t + 1}), the
    // fragments of the products with the values
    const int c = p * PARTS + wk, key0 = j * SEG + c * kChunk;
#pragma unroll
    for (int n = 0; n < 4; ++n)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int key = key0 + n * 8 + 2 * t + (i & 1), h = i >> 1;
        const float scaled = stashed ? s[n][i] : mul_rn(s[n][i], a.c);
        s[n][i] = key < count ? attention_weight(scaled, h == 0 ? m_lo : m_hi) : 0.0f;
      }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float sum = 0.0f;
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        sum = add_rn(sum, s[n][2 * h]);
        sum = add_rn(sum, s[n][2 * h + 1]);
      }
      sum = add_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 1));
      sum = add_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 2));
      if (t == 0) chunk_sum[(h == 0 ? r_lo : r_hi) * kChunks + c] = sum;
    }
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const uint32_t f[4] = {bf16x2_rn(s[2 * kk][0], s[2 * kk][1]), bf16x2_rn(s[2 * kk][2], s[2 * kk][3]), bf16x2_rn(s[2 * kk + 1][0], s[2 * kk + 1][1]),
                             bf16x2_rn(s[2 * kk + 1][2], s[2 * kk + 1][3])};
      uint32_t* dst = p_smem + (wr * kSteps + 2 * wk + kk) * 128 + lane;
      dst[0] = f[0], dst[32] = f[1], dst[64] = f[2], dst[96] = f[3];
    }
    __syncthreads();  // the fragments and the chunks' sums are in place
    if (p == kPieces - 1 && threadIdx.x < kRows) {  // l_j: the segment's chunks in ascending order from +0; l = l + l_j
      float l = 0.0f;
#pragma unroll
      for (int cc = 0; cc < kChunks; ++cc) l = add_rn(l, chunk_sum[threadIdx.x * kChunks + cc]);
      l_row[threadIdx.x] = add_rn(l_row[threadIdx.x], l);
    }
    if (stashed && more) {
#pragma unroll
      for (int n = 0; n < 4; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) kept[n][i] = slot[stashed_at(x + 1, n, i)];
    }
    // A_j: the piece's steps of 16 keys, after the segment's earlier pieces, onto o; this warp's columns
    const uint16_t* v_base = vals + v_row0 * kStride + wk * kCols + v_col0;
#pragma unroll
    for (int kk = 0; kk < kSteps; ++kk) {
      const uint32_t* src = p_smem + (wr * kSteps + kk) * 128 + lane;
      const uint32_t f[4] = {src[0], src[32], src[64], src[96]};
#pragma unroll
      for (int n2 = 0; n2 < kOT / 2; ++n2) {
        uint32_t vf[4];
        ldmatrix_x4_trans(vf, v_base + kk * 16 * kStride + n2 * 16);
        mma_bf16(o[2 * n2], f, vf[0], vf[1]);
        mma_bf16(o[2 * n2 + 1], f, vf[2], vf[3]);
      }
    }
    if (p == kPieces - 1) {
#pragma unroll
      for (int n = 0; n < kOT; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[n][i] = add_rn(acc[n][i], o[n][i]);
    }
    if (!stashed) {
      __syncthreads();  // the keys, the values and the fragments are read everywhere
      if (more) {
        load_rows(buf[0], kb, (x + 1) * kSub, kSub, count);
        load_rows(buf[1], vb, (x + 1) * kSub, kSub, count);
      }
    }
  }
  __syncthreads();  // l

  // ---- O = bf16(A / l) ----
  uint16_t* ob = a.out + static_cast<size_t>(group) * a.q_group + static_cast<size_t>(head) * a.head_dim;
  const float l_lo = l_row[r_lo], l_hi = l_row[r_hi];
#pragma unroll
  for (int n = 0; n < kOT; ++n) {
    const int d = wk * kCols + n * 8 + 2 * t;
    if (d >= a.head_dim) continue;
    if (row0 + r_lo < a.rows) {
      *reinterpret_cast<uint32_t*>(ob + static_cast<size_t>(row0 + r_lo) * row_pitch + d) =
          pack2(bf16_round(div_rn(acc[n][0], l_lo)), bf16_round(div_rn(acc[n][1], l_lo)));
    }
    if (row0 + r_hi < a.rows) {
      *reinterpret_cast<uint32_t*>(ob + static_cast<size_t>(row0 + r_hi) * row_pitch + d) =
          pack2(bf16_round(div_rn(acc[n][2], l_hi)), bf16_round(div_rn(acc[n][3], l_hi)));
    }
  }
  cp_async_wait<0>();
  if (stashed) {
    __syncthreads();
    if (threadIdx.x == 0) {
      __threadfence();
      atomicExch(flags + slot_index, 0);
    }
  }
}

// Launches the streamed walk: a block a row tile of 16 WR rows, every group and head.
template <int HD, int SEG, int WR, int PARTS>
inline cudaError_t launch_stream(const AttentionArgs& a, cudaStream_t stream) {
  using P = StreamPlan<HD, SEG, WR, PARTS>;
  if (P::kBytes > kSmemLimit || P::kBytes > device_block_smem()) return cudaErrorInvalidValue;
  void (*kernel)(AttentionArgs, float*, int*, int) = k_attention_stream<HD, SEG, WR, PARTS>;
  static bool reserved = false;
  if (!reserved) {
    const cudaError_t err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(P::kBytes));
    if (err != cudaSuccess) return err;
    reserved = true;
  }
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= 64) device = 0;
  static signed char alone[64] = {};
  if (alone[device] == 0) alone[device] = walk_alone_on_multiprocessor(reinterpret_cast<const void*>(kernel), P::kThreads, P::kBytes, device) ? 1 : -1;
  int slots = 0;
  int* flags = nullptr;
  float* const stash = walk_stash<1>(P::kSlotFloats, alone[device] == 1, &slots, &flags, stream);
  const dim3 grid(static_cast<unsigned>((a.rows + P::kRows - 1) / P::kRows), 1, static_cast<unsigned>(a.groups * a.minor));
  kernel<<<grid, P::kThreads, P::kBytes, stream>>>(a, stash, flags, slots);
  return cudaGetLastError();
}

// Launches the kernel of one block shape: spread blocks a row tile (a cluster), every group and head.
template <int HD, int SEG, int WR, int W2, int NS>
inline cudaError_t launch_plan(const AttentionArgs& a, int spread, cudaStream_t stream) {
  using P = Plan<HD, SEG, WR, W2, NS>;
  const size_t smem = P::smem_bytes(spread);
  if (smem > kSmemLimit || smem > device_block_smem() || spread < 1 || spread > kMaxSpread || (spread > 1 && !device_has_clusters())) {
    return cudaErrorInvalidValue;
  }
  void (*kernel)(AttentionArgs, int) = a.w_out ? k_attention<HD, SEG, WR, W2, NS, true> : k_attention<HD, SEG, WR, W2, NS, false>;
  static size_t reserved[2] = {0, 0};
  size_t& have = reserved[a.w_out ? 1 : 0];
  if (smem > have) {
    const cudaError_t err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
    if (err != cudaSuccess) return err;
    have = smem;
  }
  cudaLaunchAttribute attribute[1];
  attribute[0].id = cudaLaunchAttributeClusterDimension;
  attribute[0].val.clusterDim.x = 1;
  attribute[0].val.clusterDim.y = static_cast<unsigned>(spread);
  attribute[0].val.clusterDim.z = 1;
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(static_cast<unsigned>((a.rows + P::kRows - 1) / P::kRows), static_cast<unsigned>(spread), static_cast<unsigned>(a.groups * a.minor));
  config.blockDim = dim3(P::kThreads, 1, 1);
  config.dynamicSmemBytes = smem;
  config.stream = stream;
  config.attrs = attribute;
  config.numAttrs = spread > 1 ? 1 : 0;
  return cudaLaunchKernelEx(&config, kernel, a, spread);
}

}  // namespace
}  // namespace attention_detail

// Launches the attention for the padded head dimension HD (a multiple of 16, at least head_dim). Returns
// cudaErrorInvalidValue for a shape it does not take (nothing is launched) and the launch's error code otherwise.
// Every group needs at least one valid key. The blocks a row tile's segments are spread over follow `count`, else the
// room of a group's keys (kv_group / (minor * head_dim)); a group with more segments than that takes passes.
template <int HD>
inline cudaError_t attention(const AttentionArgs& a, cudaStream_t stream) {
  using namespace attention_detail;
  if (a.groups <= 0 || a.rows <= 0) return cudaSuccess;
  if (a.minor <= 0 || a.head_dim <= 0 || a.head_dim > HD || (a.head_dim & 7) || (a.pairs && a.head_dim != HD) || (!a.counts && a.count <= 0) || !a.q || !a.k || !a.v || !a.out ||
      static_cast<long long>(a.groups) * a.minor > 65535 || (a.w_out && (!a.l_out || (a.w_pitch & 1) || a.w_pitch <= 0)) ||
      (a.w_out && (a.ls_out || a.a_out) && a.seg_pitch <= 0) || a.spread < 0 || a.spread > kMaxSpread ||
      (a.block_rows != 0 && a.block_rows != 32 && a.block_rows != 64) || a.form < 0 || a.form > 3 ||
      (a.form != 0 && (a.spread != 0 || (a.block_rows != 0 && a.form != 3))) || (a.form >= 2 && (a.w_out || device_has_clusters()))) {
    return cudaErrorInvalidValue;
  }
  // the keys a group may hold: the count, else the room of a group's keys; the blocks a row tile's segments go to
  long long keys = a.count > 0 ? a.count : a.kv_group / (static_cast<long long>(a.minor) * a.head_dim);
  if (keys <= 0) keys = static_cast<long long>(kMaxSpread) * kSegmentKeys;
  const long long segments = (keys + kSegmentKeys - 1) / kSegmentKeys;
  int spread = a.spread != 0 ? a.spread : static_cast<int>(segments < kMaxSpread ? segments : kMaxSpread);
  if (a.spread == 0 && !device_has_clusters()) spread = 1;
  // the block shapes, by the launch's size: few blocks, 32 rows, the segment staged whole and shared by two warps a row
  // group; more, 64 rows streamed; when 64-row tiles fill half the device (or there are no clusters), the walk: a
  // block a tile, sixteen warps, no cluster
  constexpr int W2 = (HD / 2) % 16 == 0 ? 2 : 1;  // the warps that share a staged segment
  constexpr bool kWalk = (HD / 4) % 16 == 0;
  const int sms = device_multiprocessors();
  // without clusters, a launch whose walk would take few blocks (fewer than a quarter of the multiprocessors, each
  // walking every segment of its tile): the split, a block a segment of a 32-row tile, where its memory can be had. A
  // block for every segment a group may hold: with counts on the device, every segment of the room of a group's keys
  const long long walk_blocks = (a.rows + 31) / 32 * static_cast<long long>(a.groups) * a.minor;
  if (a.form == 2 || (a.form == 0 && a.spread == 0 && a.block_rows == 0 && !a.w_out && !device_has_clusters() && 4 * walk_blocks < sms)) {
    const long long room = a.counts ? a.kv_group / (static_cast<long long>(a.minor) * a.head_dim) : a.count;
    constexpr int kSplitW2 = (HD / 4) % 16 == 0 ? 4 : W2;  // eight warps a block where a quarter of the columns is whole steps
    const cudaError_t err = room > 0 ? launch_split<HD, kSegmentKeys, 2, kSplitW2>(a, (room + kSegmentKeys - 1) / kSegmentKeys, stream)
                                     : cudaErrorInvalidValue;
    if (err != cudaErrorNotReady) return err;
  }
  // without clusters and without w_out, a launch whose walk would fill the multiprocessors: the walk streamed in
  // pieces, 64 rows a block (half the keys and values read a row of the 32-row walk, half the blocks)
  if constexpr ((HD / 2) % 16 == 0) {
    if (a.form == 3 || (a.form == 0 && a.spread == 0 && a.block_rows == 0 && !a.w_out && !device_has_clusters() && walk_blocks >= sms)) {
      const cudaError_t err = a.block_rows == 32 ? launch_stream<HD, kSegmentKeys, 2, 2>(a, stream) : launch_stream<HD, kSegmentKeys, 4, 2>(a, stream);
      if (err != cudaErrorInvalidValue || a.form == 3) return err;
    }
  }
  const long long tiles64 = (a.rows + 63) / 64 * static_cast<long long>(a.groups) * a.minor;
  const long long staged_blocks = (a.rows + 31) / 32 * static_cast<long long>(spread) * a.groups * a.minor;
  bool walk = kWalk && a.spread == 0 && a.block_rows == 0 && (2 * tiles64 >= sms || !device_has_clusters() || a.form == 1);
  if (kWalk && a.spread == 1 && a.block_rows == 64) walk = true;  // the launch's choice spelled out
  if constexpr (kWalk) {
    // a block a tile of 64 rows, or of 32 where a block's shared memory is smaller (an A100-class device): the same bits
    if (walk && a.spread == 1 && a.block_rows == 64) return launch_walk<HD, kSegmentKeys, 4, 4, 1>(a, stream);
    if (walk && WalkPlan<HD, kSegmentKeys, 4, 4, 1>::kBytes <= device_block_smem()) return launch_walk<HD, kSegmentKeys, 4, 4, 1>(a, stream);
    if (walk) return launch_walk<HD, kSegmentKeys, 2, 4, 1>(a, stream);
  }
  const int rows = a.block_rows != 0 ? a.block_rows : (staged_blocks <= sms ? 32 : 64);
  if (rows == 32) return launch_plan<HD, kSegmentKeys, 2, W2, 0>(a, spread, stream);
  return launch_plan<HD, kSegmentKeys, 4, 1, 3>(a, spread, stream);
}

// Whether this device runs a launch choice of attention<HD> (AttentionArgs::spread, block_rows; 0 the launch's own
// choice): the blocks of a cluster need SM90 or newer, and each block shape its shared memory. A device that runs the
// launch's own choice for HD = 256 runs every pi0.5 attention.
template <int HD>
inline bool attention_launch_available(int spread, int block_rows) {
  using namespace attention_detail;
  constexpr int W2 = (HD / 2) % 16 == 0 ? 2 : 1;
  constexpr bool kWalk = (HD / 4) % 16 == 0;
  const size_t room = device_block_smem();
  if (spread > 1 && !device_has_clusters()) return false;
  if (spread == 0 && block_rows == 0) {
    if constexpr (kWalk) {
      if (!device_has_clusters()) return WalkPlan<HD, kSegmentKeys, 2, 4, 1>::kBytes <= room;
    }
    return Plan<HD, kSegmentKeys, 2, W2, 0>::smem_bytes(1) <= room;
  }
  if constexpr (kWalk) {
    if (spread == 1 && block_rows == 64) return WalkPlan<HD, kSegmentKeys, 4, 4, 1>::kBytes <= room;
  }
  const int spread_used = spread > 0 ? spread : 1;
  if (block_rows == 32) return Plan<HD, kSegmentKeys, 2, W2, 0>::smem_bytes(spread_used) <= room;
  return Plan<HD, kSegmentKeys, 4, 1, 3>::smem_bytes(spread_used) <= room;
}

// Launches of the walk that took their scores' products again because the scores could not be kept (see
// attention_detail::walk_stash), since the process started.
inline long long attention_walk_recomputed_launches() { return attention_detail::walk_recomputed_counter().load(); }

}  // namespace shared_arith
