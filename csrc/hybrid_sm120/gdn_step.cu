// SPDX-License-Identifier: Apache-2.0
//
// The state step of a gated DeltaNet layer for R <= 16 rows of one sequence in one launch: what frt_hy_gdn_conv (or
// frt_hy_gdn_conv1), frt_hy_gdn_recur and frt_hy_gated_norm do one after another between the input projection and the
// output projection, with the same bytes in every buffer those three write (the arithmetic and its order per value are
// theirs: gdn.cu, rows_ops.cu). Optionally the gated rows also leave as the next product's operand: MXFP8
// (frt_hy_quant_mx8's bytes) or NVFP4 on a static scale (frt_hy_quant_rows_fp4_static's). SM 9.0 and later (block
// clusters).
//
//   int frt_hy_gdn_step(const frt_hy_gdn_step_args* a, cudaStream_t s)      (the struct below)
//
// How the work lies: a cluster holds one key head, or one value head where the rows are only peeked: 4 blocks per value
// head, 32 state columns each (at 16 / 32 heads 128 blocks, one per SM of a B200), 256 threads: a thread keeps 16 of a
// column's 128 state entries in registers for the whole call.
//   - before the wait for the kernel in front: the convolution weights and, when the caller says that kernel does not
//     write it (state_early), the recurrent state;
//   - every block makes the q and k of its key head for itself (convolution, SiLU, l2 norm: 256 channels a row) and the
//     v, SiLU(z) and gates of its own columns, all rows at once, into shared memory;
//   - the recurrence then reads shared memory only and has no barrier between rows. What the next row waits for is kept
//     short: k^T S, its three-step sum over the column's 8 threads, delta, the state update. The output S^T q is not on
//     that path: a thread leaves its part of the sum in shared memory and the sums are finished after the last row;
//   - the gated norm needs the sum of squares over the whole head: the head's 4 blocks write their lane sums into each
//     other's shared memory, one cluster barrier, and every block finishes its own columns. The convolution state
//     (COMMIT) is written after that barrier too: every block of the key head has read it by then.
#include <cstdlib>
#include <mutex>
#include <vector>

#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/hybrid_sm120.h"
#include "hybrid_sm120/launch.cuh"

// frt_hy_gdn_step's arguments. Rows are BF16 unless said otherwise.
typedef struct {
  const void* x;          // [R][ldx]: the input projection's q | k | v channels, C = (2 kh + vh) * 128 of them
  const void* z;          // [R][ldx]: its gate columns, vh * 128
  const void* ab;         // [R][ldab]: a (vh), b (vh)
  int ldx, ldab;
  int ab_lo;              // > 0: a and b are sums of two parts, the second at ab + ab_lo
  int R, kh, vh;
  int mode;               // FRT_HY_COMMIT: both states advance by the R rows; FRT_HY_PEEK: they are only read
  int state_early;        // 1: the kernel launched before this one does not write rec_state (it is read before the wait)
  const void* conv_w;     // [C][4]
  void* conv_state;       // [3][C]
  float* rec_state;       // FP32 [vh][128][128]
  const float* neg_exp_a; // FP32 [vh]
  const float* dt_bias;   // FP32 [vh]
  const void* norm_w;     // [128]
  float eps;
  float* qk;              // FP32 [R][2 kh][128], or null: not written
  void* v;                // [R][ldv], or null
  int ldv;
  void* mix;              // [R][vh * 128]: the recurrence's output, or null
  void* gated;            // [R][vh * 128], or null
  int operand;            // the gated rows as an operand of op_rows rows, this call's from row op_row on. 0: none.
                          // 1: MXFP8, xq [16][vh * 128] E4M3, xsf UE8M0 per 32 in 128 x 4 tiles (the unit scales of
                          // the rows past op_rows come from the call with op_row 0). 2: NVFP4, xq [16][vh * 64] E2M1,
                          // xsf [16][vh * 8] E4M3, xgs [16] = *gs
  int op_row, op_rows;
  const float* gs;        // FP32 [1]: the static global scale (operand 2)
  void* xq;
  void* xsf;
  float* xgs;             // FP32 (operand 2)
  int pdl;
#ifdef FRT_HY_GDN_STEP_PROBE
  void* probe;            // [blocks][64] u64, see PROBE
#endif
} frt_hy_gdn_step_args;

namespace frt_hybrid {
namespace {

constexpr int kDk = 128, kRowsMax = 16, kColsB = 32, kSegs = 8, kThr = 256;
constexpr int kSegLd = 20;    // 16 floats per k-segment + 4 pad: the 8 segments' 16-byte reads hit distinct banks
constexpr int kPartLd = 36;   // 4 columns x 8 segments + 4 pad: 8 column groups' 16-byte reads hit distinct banks

struct StepSmem {
  float kn[kRowsMax + 1][kSegs * kSegLd];   // (one row more: the row loop reads a row ahead)
  float qn[kRowsMax][kSegs * kSegLd];
  float part[kRowsMax][8 * kPartLd];        // S^T q by thread: [row][column / 4][column % 4][segment]
  float vv[kRowsMax + 1][kColsB];
  float zs[kRowsMax][kColsB];               // silu(z)
  float ss[4][kRowsMax][8];                 // the head's sums of squares over 4 columns: [block][row][lane]
  float gg[kRowsMax + 1], bb[kRowsMax + 1];
};

#ifdef FRT_HY_GDN_STEP_PROBE
__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ unsigned long long sm_id() {
  unsigned t;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(t));
  return t;
}
// [blocks][64]: 0 / 1 globaltimer at entry / exit, 2 .. 10 clock64 at the phase boundaries, 16 + r the start of row r,
// 48 globaltimer after the wait, 49 the SM
#define PROBE(i) \
  if (tid == 0) p.probe[((size_t)blockIdx.y * gridDim.x + blockIdx.x) * 64 + (i)] = \
      (i) == 49 ? sm_id() : (i) < 2 || (i) == 48 ? gtimer() : (unsigned long long)clock64()
#else
#define PROBE(i)
#endif
#ifdef FRT_HY_GDN_STEP_JITTER   // random pauses around the barriers: a race shows as different bytes
__device__ __forceinline__ void jitter(int salt) {
  unsigned x = (unsigned)clock64() * 2654435761u ^ (blockIdx.x * 7919u + blockIdx.y * 104729u + threadIdx.x / 32 * 31u + salt);
  x ^= x >> 15;
  const long long until = clock64() + ((x & 7u) == 0 ? (x >> 8) % 20000u : (x >> 8) % 400u);
  while (clock64() < until) {}
}
#define JITTER(i) jitter(i)
#else
#define JITTER(i)
#endif

// ---- block clusters
__device__ __forceinline__ void cluster_arrive_relaxed() {
#if __CUDA_ARCH__ >= 900
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
#endif
}
__device__ __forceinline__ void cluster_wait() {
#if __CUDA_ARCH__ >= 900
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#endif
}
__device__ __forceinline__ void cluster_sync() {
#if __CUDA_ARCH__ >= 900
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#endif
}
// *(the same variable in the block of cluster rank `rank`) = v
__device__ __forceinline__ void st_cluster(float* smem, unsigned rank, float v) {
#if __CUDA_ARCH__ >= 900
  const uint64_t a = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  uint64_t d;
  asm volatile("mapa.shared::cluster.u64 %0, %1, %2;" : "=l"(d) : "l"(a), "r"(rank));
  asm volatile("st.shared::cluster.f32 [%0], %1;" ::"l"(d), "f"(v) : "memory");
#endif
}

// frt_hy_quant_mx8's block exponent: the smallest e with bm <= 448 * 2^e, in [-127, 127]. bm = m 2^E with m in [1, 2):
// 448 = 1.75 * 2^8, so e = E - 8, one more where m > 1.75; a subnormal bm ends at the lower clamp, an infinite one at
// the upper
__device__ __forceinline__ int mx8_exp(float bm) {
  const uint32_t b = __float_as_uint(bm);
  const int E = (int)(b >> 23) - 127;
  const int e = E - 8 + ((b & 0x7FFFFFu) > 0x600000u ? 1 : 0);
  return E == 128 ? 127 : max(-127, e);
}
__device__ __forceinline__ float mx8_inv(int e) {   // 2^-e (e = 127: subnormal)
  return e < 127 ? __uint_as_float((uint32_t)(127 - e) << 23) : __uint_as_float(0x00400000u);
}

// frt_hy_quant_rows_fp4_static's conversions
__device__ __forceinline__ uint16_t e2m1x4(const float* v) {   // element 0 in the low nibble
  uint32_t r = 0;
#if FRT_HY_HAS_E2M1
  asm volatile(
      "{\n.reg .b8 b0, b1;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
      "mov.b32 %0, {b0, b1, b0, b1};\n}"
      : "=r"(r) : "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]));
#endif
  return (uint16_t)(r & 0xFFFFu);
}

struct GdnStep {
  const __nv_bfloat16 *x, *z, *ab;
  int ldx, ldab, ab_lo, R, C, kh, vh, commit, state_early;
  const __nv_bfloat16* conv_w;
  __nv_bfloat16* conv_state;
  float* state;
  const float *nea, *dtb;
  const __nv_bfloat16* nw;
  float eps;
  float* qk;
  __nv_bfloat16* v;
  int ldv;
  __nv_bfloat16 *mix, *gated;
  int operand, op_row, op_rows;
  const float* gs;
  uint8_t *xq, *xsf;
  float* xgs;
#ifdef FRT_HY_GDN_STEP_PROBE
  unsigned long long* probe;
#endif
};

__device__ __forceinline__ void ld16(const float* p, float (&d)[16]) {
  const float4* s = reinterpret_cast<const float4*>(p);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float4 v = s[i];
    d[4 * i] = v.x; d[4 * i + 1] = v.y; d[4 * i + 2] = v.z; d[4 * i + 3] = v.w;
  }
}

// The SiLUs and divisions below are the expressions of gdn_conv_kernel, gdn_recur_kernel and gated_norm_kernel without
// their branches: an IEEE division compiles to a fast path, a check and a jump to a slow path, which keeps a thread's
// independent divisions one after another. frt_hy_gdn_step_math_mismatches compares them on every BF16 input.
// round_bf16(g / (1.f + expf(-g))) of a BF16 g: the approximations' few-ulp errors never straddle a BF16 rounding
// boundary, and subnormal quotients of very negative g survive.
__device__ __forceinline__ float silu_to_bf16(float g) {
  float e, r;
  asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(-g * 1.4426950408889634f));
  asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(1.f + e));
  return round_bf16(g * r);
}
// a / b, correctly rounded: the fast path of the IEEE division, for |a| in [2^-60, 2^60], b in [1, 2^60]
__device__ __forceinline__ float div_in_range(float a, float b) {
  float r;
  asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(b));
  r = fmaf(r, fmaf(-b, r, 1.f), r);
  float q = a * r;
  q = fmaf(fmaf(-b, q, a), r, q);
  return fmaf(fmaf(-b, q, a), r, q);
}
__device__ __forceinline__ bool silu_in_range(float z) { return fabsf(z) >= 0x1p-60f && fabsf(z) <= 40.f; }
__device__ __forceinline__ float silu_exact(float z) { return z / (1.f + expf(-z)); }                 // FP32
__device__ __forceinline__ float silu_f32(float z) { return div_in_range(z, 1.f + expf(-z)); }        // in range: its value

// one channel's causal convolution over 4 inputs and its SiLU, as gdn_conv_kernel
__device__ __forceinline__ float conv_silu(float w0, float w1, float w2, float w3, float s0, float s1, float s2, float s3) {
  float acc = w0 * s0;
  acc = fmaf(w1, s1, acc);
  acc = fmaf(w2, s2, acc);
  acc = fmaf(w3, s3, acc);
  return silu_to_bf16(round_bf16(acc));
}

// QR: consecutive rows a warp convolves for one of q / k (4 warps each: QR 1, 2, 4 for up to 4, 8, 16 rows)
template <int QR>
__global__ void __launch_bounds__(kThr) gdn_step_kernel(const __grid_constant__ GdnStep p) {
  __shared__ __align__(16) StepSmem sm;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  PROBE(0); PROBE(2);
  cluster_arrive_relaxed();
  const int nb = gridDim.x, R = p.R;
  const int cb = blockIdx.x & 3, sub = blockIdx.x >> 2, khead = blockIdx.y, h = khead * (nb >> 2) + sub;
  // ---- static data: this thread's convolution weights and state segment
  const int isk = warp & 1, r0 = (warp >> 1) * QR;                    // q / k: rows r0 .. r0 + QR - 1 of one head
  const int ca = ((isk ? p.kh : 0) + khead) * kDk + lane * 2;         // channels ca, ca + 1, ca + 64, ca + 65
  const int rv = 15 - (tid >> 4), pair = tid & 15;                    // v and z: row rv, two columns
  const int rg = tid - 160;                                           // gates: row rg
  const int vcol = h * kDk + cb * kColsB + pair * 2;
  const uint4 wa = *reinterpret_cast<const uint4*>(p.conv_w + (size_t)ca * 4);
  const uint4 wb = *reinterpret_cast<const uint4*>(p.conv_w + (size_t)(ca + 64) * 4);
  const uint4 wv = *reinterpret_cast<const uint4*>(p.conv_w + (size_t)(2 * p.kh * kDk + vcol) * 4);
  const uint2 nwu = *reinterpret_cast<const uint2*>(p.nw + cb * kColsB + (tid & 7) * 4);
  const float nea = p.nea[h], dtb = p.dtb[h];
  const int col = tid >> 3, seg = tid & 7;
  float4* st = reinterpret_cast<float4*>(p.state + ((size_t)h * kDk + cb * kColsB + col) * kDk + seg * 16);
  float S[16];
  if (p.state_early) ld16(reinterpret_cast<const float*>(st), S);
  JITTER(3);
  cluster_wait();   // every block of the cluster runs: its shared memory exists
  pdl_wait();
  PROBE(3); PROBE(48); PROBE(49);
  if (!p.state_early) ld16(reinterpret_cast<const float*>(st), S);

  // ---- all rows' q, k, v, SiLU(z) and gates into shared memory
  uint32_t csa[3], csb[3], csv[3];   // the convolution state after the R rows (channels ca.., ca + 64.., the v pair)
  const bool last_qk = r0 < R && r0 + QR >= R, last_v = rv == R - 1;
  {
    // Every thread issues all its loads before it uses one (rows past R are read as row R - 1 and not used).
    auto row = [&](int r) {   // [state (3), x (R)] from r = -3
      return r < 0 ? (const __nv_bfloat16*)p.conv_state + (size_t)(3 + r) * p.C : p.x + (size_t)min(r, R - 1) * p.ldx;
    };
    uint32_t a[QR + 3], b[QR + 3], c[4];
    const uint32_t zz = *reinterpret_cast<const uint32_t*>(p.z + (size_t)min(rv, R - 1) * p.ldx + vcol);
#pragma unroll
    for (int i = 0; i < QR + 3; ++i) {
      const __nv_bfloat16* x = row(r0 - 3 + i) + ca;
      a[i] = *reinterpret_cast<const uint32_t*>(x);
      b[i] = *reinterpret_cast<const uint32_t*>(x + 64);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) c[i] = *reinterpret_cast<const uint32_t*>(row(rv - 3 + i) + 2 * p.kh * kDk + vcol);
    // the last three inputs: rows R - 3 .. R - 1 of [state, x]
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      csa[j] = a[1 + j]; csb[j] = b[1 + j]; csv[j] = c[1 + j];
#pragma unroll
      for (int e = 2; e <= QR; ++e)
        if (R - r0 == e) { csa[j] = a[e + j]; csb[j] = b[e + j]; }
    }
    if (rg >= 0 && rg < R) {
      const __nv_bfloat16* abr = p.ab + (size_t)rg * p.ldab;
      float ga = bf2f(abr[h]), gb = bf2f(abr[p.vh + h]);
      if (p.ab_lo) { ga += bf2f(abr[p.ab_lo + h]); gb += bf2f(abr[p.ab_lo + p.vh + h]); }
      const float xa = ga + dtb;
      const float sp = xa > 20.f ? xa : log1pf(expf(xa));
      sm.gg[rg] = expf(nea * sp);
      sm.bb[rg] = round_bf16(1.f / (1.f + expf(-gb)));
    }
    if (rv < R) {
      const float v0 = conv_silu(bf16lo(wv.x), bf16hi(wv.x), bf16lo(wv.y), bf16hi(wv.y), bf16lo(c[0]), bf16lo(c[1]),
                                 bf16lo(c[2]), bf16lo(c[3]));
      const float v1 = conv_silu(bf16lo(wv.z), bf16hi(wv.z), bf16lo(wv.w), bf16hi(wv.w), bf16hi(c[0]), bf16hi(c[1]),
                                 bf16hi(c[2]), bf16hi(c[3]));
      *reinterpret_cast<float2*>(&sm.vv[rv][pair * 2]) = make_float2(v0, v1);
      if (p.v) *reinterpret_cast<uint32_t*>(p.v + (size_t)rv * p.ldv + vcol) = pack_bf16x2(v0, v1);
      const float z0 = bf16lo(zz), z1 = bf16hi(zz);
      float2 sz = make_float2(silu_f32(z0), silu_f32(z1));
      if (!(silu_in_range(z0) && silu_in_range(z1))) sz = make_float2(silu_exact(z0), silu_exact(z1));
      *reinterpret_cast<float2*>(&sm.zs[rv][pair * 2]) = sz;
    }
    if (r0 < R) {
      const uint32_t wu[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
      float o[QR][4], hs[QR][2];
#pragma unroll
      for (int i = 0; i < QR; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t* q = j < 2 ? a : b;
          float s[4];
#pragma unroll
          for (int t = 0; t < 4; ++t) s[t] = (j & 1) ? bf16hi(q[i + t]) : bf16lo(q[i + t]);
          o[i][j] = conv_silu(bf16lo(wu[2 * j]), bf16hi(wu[2 * j]), bf16lo(wu[2 * j + 1]), bf16hi(wu[2 * j + 1]), s[0],
                              s[1], s[2], s[3]);
        }
        hs[i][0] = o[i][0] * o[i][0] + o[i][1] * o[i][1];
        hs[i][1] = o[i][2] * o[i][2] + o[i][3] * o[i][3];
      }
#pragma unroll
      for (int d = 16; d > 0; d >>= 1)
#pragma unroll
        for (int i = 0; i < QR; ++i)
#pragma unroll
          for (int t = 0; t < 2; ++t) hs[i][t] += __shfl_xor_sync(0xffffffffu, hs[i][t], d);
      const int oa = (lane >> 3) * kSegLd + (lane & 7) * 2, ob = oa + 4 * kSegLd;
      // the q / k rows for the caller: the key head's 256 channels split over the cluster's blocks
      const bool wa_ = ((isk * 64 + lane) * nb) >> 7 == (int)blockIdx.x;
      const bool wb_ = ((isk * 64 + 32 + lane) * nb) >> 7 == (int)blockIdx.x;
#pragma unroll
      for (int i = 0; i < QR; ++i) {
        const int r = r0 + i;
        if (r >= R) break;
        const float inv = rsqrtf(hs[i][0] + hs[i][1] + 1e-6f) * (isk ? 1.f : rsqrtf(128.f));
        const float2 fa = make_float2(o[i][0] * inv, o[i][1] * inv), fb = make_float2(o[i][2] * inv, o[i][3] * inv);
        float* dst = isk ? sm.kn[r] : sm.qn[r];
        *reinterpret_cast<float2*>(dst + oa) = fa;
        *reinterpret_cast<float2*>(dst + ob) = fb;
        if (p.qk) {
          float* g = p.qk + (size_t)r * 2 * p.kh * kDk + ca;
          if (wa_) *reinterpret_cast<float2*>(g) = fa;
          if (wb_) *reinterpret_cast<float2*>(g + 64) = fb;
        }
      }
    }
  }
  PROBE(4);
  JITTER(1);
  __syncthreads();
  PROBE(5);

  // ---- the recurrence: no barrier, the next row's operands loaded a row ahead
  {
    float kk[16], v_ = sm.vv[0][col], g_ = sm.gg[0], b_ = sm.bb[0];
    ld16(&sm.kn[0][seg * kSegLd], kk);
    float* part = &sm.part[0][(col >> 2) * kPartLd + (col & 3) * kSegs + seg];
    for (int j = 0; j < R; ++j) {
#ifdef FRT_HY_GDN_STEP_PROBE
      PROBE(16 + j);
#endif
      float kn[16], qq[16];
      const float vn = sm.vv[j + 1][col], gn = sm.gg[j + 1], bn = sm.bb[j + 1];
      ld16(&sm.kn[j + 1][seg * kSegLd], kn);
      ld16(&sm.qn[j][seg * kSegLd], qq);
      float k0 = 0.f, k1 = 0.f, k2 = 0.f, k3 = 0.f;
#pragma unroll
      for (int i = 0; i < 16; i += 4) {
        S[i] *= g_; S[i + 1] *= g_; S[i + 2] *= g_; S[i + 3] *= g_;
        k0 = fmaf(S[i], kk[i], k0);
        k1 = fmaf(S[i + 1], kk[i + 1], k1);
        k2 = fmaf(S[i + 2], kk[i + 2], k2);
        k3 = fmaf(S[i + 3], kk[i + 3], k3);
      }
      float kv = (k0 + k1) + (k2 + k3);
      kv += __shfl_xor_sync(0xffffffffu, kv, 1);
      kv += __shfl_xor_sync(0xffffffffu, kv, 2);
      kv += __shfl_xor_sync(0xffffffffu, kv, 4);
      const float delta = (v_ - kv) * b_;
      float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
#pragma unroll
      for (int i = 0; i < 16; i += 4) {
        S[i] = fmaf(kk[i], delta, S[i]);
        S[i + 1] = fmaf(kk[i + 1], delta, S[i + 1]);
        S[i + 2] = fmaf(kk[i + 2], delta, S[i + 2]);
        S[i + 3] = fmaf(kk[i + 3], delta, S[i + 3]);
        o0 = fmaf(S[i], qq[i], o0);
        o1 = fmaf(S[i + 1], qq[i + 1], o1);
        o2 = fmaf(S[i + 2], qq[i + 2], o2);
        o3 = fmaf(S[i + 3], qq[i + 3], o3);
      }
      *part = (o0 + o1) + (o2 + o3);
      part += 8 * kPartLd;
#pragma unroll
      for (int i = 0; i < 16; ++i) kk[i] = kn[i];
      v_ = vn; g_ = gn; b_ = bn;
    }
    if (p.commit)
#pragma unroll
      for (int i = 0; i < 4; ++i) st[i] = make_float4(S[4 * i], S[4 * i + 1], S[4 * i + 2], S[4 * i + 3]);
  }
  PROBE(6);
  JITTER(2);
  __syncthreads();
  PROBE(7);

  // ---- output sums, the head's sum of squares, the gated norm: thread per (row, 4 columns)
  const int ro = tid >> 3, g4 = tid & 7;
  const bool on = ro < R;
  float v[4] = {0.f, 0.f, 0.f, 0.f}, sq4 = 0.f;
  if (on) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const float4* q = reinterpret_cast<const float4*>(&sm.part[ro][g4 * kPartLd + c * kSegs]);
      const float4 a = q[0], b = q[1];
      v[c] = round_bf16(((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w)));
      sq4 = fmaf(v[c], v[c], sq4);
    }
    if (p.mix)
      *reinterpret_cast<uint2*>(p.mix + ((size_t)ro * p.vh + h) * kDk + cb * kColsB + g4 * 4) =
          make_uint2(pack_bf16x2(v[0], v[1]), pack_bf16x2(v[2], v[3]));
  }
  if (on)
#pragma unroll
    for (int t = 0; t < 4; ++t) st_cluster(&sm.ss[cb][ro][g4], p.commit ? sub * 4 + t : t, sq4);
  PROBE(8);
  JITTER(4);
  cluster_sync();
  PROBE(9);
  if (p.commit) {   // the convolution state: q / k channels split over the cluster's blocks, v channels their own
    __nv_bfloat16* cs = p.conv_state;
    const bool wa_ = ((isk * 64 + lane) * nb) >> 7 == (int)blockIdx.x;
    const bool wb_ = ((isk * 64 + 32 + lane) * nb) >> 7 == (int)blockIdx.x;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      if (last_qk && wa_) *reinterpret_cast<uint32_t*>(cs + (size_t)j * p.C + ca) = csa[j];
      if (last_qk && wb_) *reinterpret_cast<uint32_t*>(cs + (size_t)j * p.C + ca + 64) = csb[j];
      if (last_v) *reinterpret_cast<uint32_t*>(cs + (size_t)j * p.C + 2 * p.kh * kDk + vcol) = csv[j];
    }
  }
  if (tid < 128 && ((tid >> 5) << 2) < R) {   // (whole warps: the sums below shuffle)
    // lanes g4, g4 + 8, g4 + 16, g4 + 24, in the order of warp_sum: lanes 16 apart, 8, 4, 2, 1
    float ss = (sm.ss[0][ro][g4] + sm.ss[2][ro][g4]) + (sm.ss[1][ro][g4] + sm.ss[3][ro][g4]);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    const float inv = rsqrtf(ss / kDk + p.eps);
    const float4 zs = *reinterpret_cast<const float4*>(&sm.zs[ro][g4 * 4]);
    const float zz[4] = {zs.x, zs.y, zs.z, zs.w};
    const float w[4] = {bf16lo(nwu.x), bf16hi(nwu.x), bf16lo(nwu.y), bf16hi(nwu.y)};
    float y[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const float nrm = round_bf16(v[c] * inv);
      y[c] = round_bf16(round_bf16(w[c] * nrm) * zz[c]);
    }
    const size_t c0 = (size_t)h * kDk + cb * kColsB + g4 * 4;
    if (on && p.gated)
      *reinterpret_cast<uint2*>(p.gated + (size_t)ro * p.vh * kDk + c0) = make_uint2(pack_bf16x2(y[0], y[1]), pack_bf16x2(y[2], y[3]));
    const int rq = p.op_row + ro, K = p.vh * kDk;
    float bm = fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3])));
    if (p.operand == 1) {   // a scale per 32 columns: this block's
#pragma unroll
      for (int d = 1; d < 8; d <<= 1) bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, d));
      const int e = mx8_exp(bm);
      const float iv = mx8_inv(e);
      if (on) {
        *reinterpret_cast<uint32_t*>(p.xq + (size_t)rq * K + c0) =
            cvt_e4m3(y[0] * iv) | ((uint32_t)cvt_e4m3(y[1] * iv) << 8) | ((uint32_t)cvt_e4m3(y[2] * iv) << 16) |
            ((uint32_t)cvt_e4m3(y[3] * iv) << 24);
        if (g4 == 0) p.xsf[sf_offset(rq, c0 / 32, (K / 32 + 3) / 4)] = (uint8_t)(e + 127);
      }
    } else if (p.operand == 2) {   // a scale per 16 columns: 4 neighbouring threads
      const float gs = *p.gs;
#pragma unroll
      for (int d = 1; d < 4; d <<= 1) bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, d));
      const uint8_t sq = cvt_e4m3(bm / 6.f / gs);
      const float sd = e4m3_to_f32(sq) * gs;
      const float iv = sd > 0.f ? 1.f / sd : 0.f;
#pragma unroll
      for (int c = 0; c < 4; ++c) y[c] *= iv;
      const uint16_t code = e2m1x4(y);
      if (on) {
        *reinterpret_cast<uint16_t*>(p.xq + (size_t)rq * (K / 2) + c0 / 2) = code;
        if ((g4 & 3) == 0) p.xsf[(size_t)rq * (K / 16) + c0 / 16] = sq;
        if (c0 == 0) p.xgs[rq] = gs;
      }
    }
  }
  if (p.operand == 1 && p.op_row == 0 && tid >= p.op_rows && tid < 128)
    p.xsf[sf_offset(tid, h * 4 + cb, (p.vh * 4 + 3) / 4)] = 127;
  PROBE(10); PROBE(1);
}

// BF16 inputs on which silu_to_bf16 / silu_f32 (inside silu_in_range) / mx8_exp and mx8_inv (magnitudes) differ from
// the expressions they stand for
__global__ void math_check_kernel(int* out) {
  const uint32_t u = blockIdx.x * 256 + threadIdx.x;
  const float g = bf16lo(u);
  if (g != g) return;
  if (__float_as_uint(silu_to_bf16(g)) != __float_as_uint(round_bf16(silu_exact(g)))) atomicAdd(out, 1);
  if (silu_in_range(g) && __float_as_uint(silu_f32(g)) != __float_as_uint(silu_exact(g))) atomicAdd(out + 1, 1);
  const float bm = fabsf(g);
  int e = bm > 0.f ? (int)ceilf(log2f(bm / 448.f)) : -127;
  if (bm > 0.f && ldexpf(448.f, e - 1) >= bm) e -= 1;
  if (bm > 0.f && ldexpf(448.f, e) < bm) e += 1;
  e = max(-127, min(127, e));
  if (e != mx8_exp(bm) || __float_as_uint(ldexpf(1.f, -e)) != __float_as_uint(mx8_inv(e))) atomicAdd(out + 2, 1);
}

template <typename Arg>
cudaError_t launch_cluster(void (*kern)(Arg), dim3 grid, dim3 block, dim3 cluster, size_t smem, cudaStream_t stream,
                           int pdl, const Arg& arg) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  attr[1].id = cudaLaunchAttributeClusterDimension;
  attr[1].val.clusterDim.x = cluster.x;
  attr[1].val.clusterDim.y = cluster.y;
  attr[1].val.clusterDim.z = cluster.z;
  cfg.attrs = attr;
  cfg.numAttrs = 2;
  return frt_hybrid::launch_ex(cfg, kern, arg);   // (the argument's padding cleared: launch.cuh)
}

// Shared memory a block asks for beyond its own, so that an SM holds one block at a time where the device has room for
// all of them that way: launched behind a kernel that still holds the SMs, the blocks otherwise go in pairs to the SMs
// it leaves first (170 SMs, 128 blocks: 58 SMs with two of them, 100 with none), and a row takes 1.4 times as long
// where two share an SM. A block then starts only once an SM is empty, its static loads no longer beside the kernel in
// front, which costs a short call more than it gains: from FRT_HY_GDN_STEP_SPREAD_ROWS rows on (default 5; 17: never).
template <typename Arg>
size_t one_block_per_sm(void (*kern)(Arg), dim3 grid, dim3 cluster, int R) {
  static const int from = getenv("FRT_HY_GDN_STEP_SPREAD_ROWS") ? atoi(getenv("FRT_HY_GDN_STEP_SPREAD_ROWS")) : 5;
  if (R < from) return 0;
  struct Known { void* kern; unsigned clusters, size; size_t smem; };
  static std::mutex mu;
  static std::vector<Known> known;
  std::lock_guard<std::mutex> lock(mu);
  const unsigned clusters = grid.x * grid.y * grid.z / cluster.x;
  for (const Known& k : known)
    if (k.kern == (void*)kern && k.clusters == clusters && k.size == cluster.x) return k.smem;
  int d = 0, most = 0, fit = 0;
  cudaGetDevice(&d);
  cudaDeviceGetAttribute(&most, cudaDevAttrMaxSharedMemoryPerBlockOptin, d);   // an SM's shared memory less 1 KB
  size_t smem = 0;
  const long long pad = most / 2 + 1024 - (long long)sizeof(StepSmem);         // two blocks: more than an SM has
  if (pad > 0) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(kThr);
    cfg.dynamicSmemBytes = (size_t)pad;
    cudaLaunchAttribute attr;
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim.x = cluster.x;
    attr.val.clusterDim.y = attr.val.clusterDim.z = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)pad) == cudaSuccess &&
        cudaOccupancyMaxActiveClusters(&fit, kern, &cfg) == cudaSuccess && fit >= (int)clusters)
      smem = (size_t)pad;
  }
  known.push_back({(void*)kern, clusters, cluster.x, smem});
  return smem;
}

int sm_major() {
  static const int major = [] {
    int d = 0, m = 0;
    cudaGetDevice(&d);
    cudaDeviceGetAttribute(&m, cudaDevAttrComputeCapabilityMajor, d);
    return m;
  }();
  return major;
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

// 1: arguments outside the kernel, 2: a device without block clusters (or without the FP4 conversions the operand needs)
extern "C" int frt_hy_gdn_step(const frt_hy_gdn_step_args* a, cudaStream_t s) {
  if (sm_major() < 9 || (a->operand == 2 && sm_major() < 10)) return 2;
  const int ratio = a->kh > 0 ? a->vh / a->kh : 0;
  if (a->R < 1 || a->R > kRowsMax || ratio < 1 || ratio > 2 || a->vh != ratio * a->kh || a->ldx % 2) return 1;
  if (a->mode != FRT_HY_COMMIT && a->mode != FRT_HY_PEEK) return 1;
  if (a->operand < 0 || a->operand > 2) return 1;
  if (a->operand && (!a->xq || !a->xsf || a->op_row < 0 || a->op_row + a->R > a->op_rows || a->op_rows > kRowsMax)) return 1;
  if (a->operand == 2 && !(a->gs && a->xgs)) return 1;
  GdnStep p;
  memset(&p, 0, sizeof p);   // the padding too: a captured graph's parameters are compared byte by byte
  p.x = (const __nv_bfloat16*)a->x; p.z = (const __nv_bfloat16*)a->z; p.ab = (const __nv_bfloat16*)a->ab;
  p.ldx = a->ldx; p.ldab = a->ldab; p.ab_lo = a->ab_lo; p.R = a->R; p.C = (2 * a->kh + a->vh) * kDk;
  p.kh = a->kh; p.vh = a->vh; p.commit = a->mode == FRT_HY_COMMIT; p.state_early = a->state_early;
  p.conv_w = (const __nv_bfloat16*)a->conv_w; p.conv_state = (__nv_bfloat16*)a->conv_state; p.state = a->rec_state;
  p.nea = a->neg_exp_a; p.dtb = a->dt_bias; p.nw = (const __nv_bfloat16*)a->norm_w; p.eps = a->eps;
  p.qk = a->qk; p.v = (__nv_bfloat16*)a->v; p.ldv = a->ldv;
  p.mix = (__nv_bfloat16*)a->mix; p.gated = (__nv_bfloat16*)a->gated;
  p.operand = a->operand; p.op_row = a->op_row; p.op_rows = a->op_rows; p.gs = a->gs;
  p.xq = (uint8_t*)a->xq; p.xsf = (uint8_t*)a->xsf; p.xgs = a->xgs;
#ifdef FRT_HY_GDN_STEP_PROBE
  p.probe = (unsigned long long*)a->probe;
#endif
  // A cluster is a key head's blocks where the convolution state is written (they all read it first), else a value head's:
  // the smaller ones find room at one block per SM where the larger do not (a B200: 33 of 4, 15 of 8; 32 and 16 needed)
  const dim3 grid(4 * ratio, a->kh), cluster(p.commit ? 4 * ratio : 4, 1, 1);
  auto* kern = a->R <= 4 ? gdn_step_kernel<1> : a->R <= 8 ? gdn_step_kernel<2> : gdn_step_kernel<4>;
  const size_t smem = one_block_per_sm(kern, grid, cluster, a->R);
  return rc_of(launch_cluster<GdnStep>(kern, grid, dim3(kThr), cluster, smem, s, a->pdl, p));
}

// Exhaustive comparison of the kernel's branch-free forms with the expressions they stand for: mismatches (device) [3]
extern "C" int frt_hy_gdn_step_math_mismatches(int* mismatches, cudaStream_t s) {
  cudaMemsetAsync(mismatches, 0, 12, s);
  return rc_of(launch_k(math_check_kernel, dim3(256), dim3(256), 0, s, 0, mismatches));
}
