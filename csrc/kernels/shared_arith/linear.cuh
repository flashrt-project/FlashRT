// Kernels whose arithmetic is stated instruction by instruction, so that a training engine and an inference pipeline
// that both compile this file compute the same bits. The file is self-contained (CUDA headers only) and is meant to be
// kept byte for byte the same wherever it is used.
//
// Every fp32 operation below is the IEEE round-to-nearest-even instruction, written as the instruction it is: the
// translation unit's math flags (flush-to-zero, fast division, contraction of a product and a sum) do not change it.
// expf is the device library's and follows those flags, so a translation unit that includes this file is compiled
// with the compiler's default math flags.
//
//   linear_ordered   out[r, o] = the sum over the inner index k of x[r, k] * w[o, k], in 1 lane or in 32. A lane is the
//                    chain p = fma(x[r, k], w[o, k], p) from +0 over its columns in ascending order: every column
//                    (one lane), or k = c, c + 32, c + 64, ... (lane c of 32). The 32 lanes are added pairwise in
//                    index order: p[c] + p[c + 1] for even c, then those sums pairwise, five levels. Then the bias
//                    is added, when there is one. One such sum per output element: a row's result depends on that
//                    row alone, and a host evaluates it bit for bit with fmaf. (A thread that walks 1024 columns
//                    waits for a memory load at almost every step; 32 lanes load 32 columns each at once.)
//   silu             out = x / (1 + expf(-x)), the sum and the quotient rounded to nearest.
//   euler_step       out = x + dt * v, the product rounded, then the sum; optionally the result rounded to bf16 too.
//   affine_step      out = (a x + b v) + sigma eps: the two products rounded, their sum rounded, then sigma eps rounded
//                    and the sum rounded (no fused multiply-add); a, b and sigma read from the device; optionally the
//                    result rounded to bf16 too.
//   widen_bf16       out = the bf16 values as fp32 (exact).
#pragma once

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "ops.cuh"

namespace shared_arith {

// ---- linear_ordered ---------------------------------------------------------------------------------------------
// x [rows, in] (fp32, or bf16 bits widened exactly), w [out, in] (the same choice), bias [out] fp32 or null,
// out [rows, out] fp32.
constexpr int kLanes = 32;         // the lanes of the laned sum: a warp
constexpr int kLaneColumns = 64;   // columns a lane at most (in <= kLanes * kLaneColumns)

// The laned sum: a warp owns one output feature for R consecutive rows; thread c is lane c. A lane loads its columns
// of the weight row and of the rows first (the loads overlap), then runs its chains; the warp adds the lanes pairwise.
// R is the launch's choice and changes no bit.
template <typename XT, typename WT, int R>
__global__ void k_linear_lanes(const XT* __restrict__ x, const WT* __restrict__ w, const float* __restrict__ bias, float* __restrict__ out,
                               int rows, int in_features, int out_features) {
  const long long thread = (static_cast<long long>(blockIdx.y) * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
  const long long unit = thread / kLanes;
  const int lane = static_cast<int>(thread % kLanes);
  const long long group = unit / out_features;
  const int o = static_cast<int>(unit % out_features);
  const long long first = group * R;
  if (first >= rows) return;
  const int count = static_cast<int>(rows - first < R ? rows - first : R);
  const int columns = (in_features - lane + kLanes - 1) / kLanes;  // the lane's columns: lane, lane + 32, ...
  const WT* wr = w + static_cast<size_t>(o) * in_features + lane;
  float acc[R];
#pragma unroll
  for (int j = 0; j < R; ++j) acc[j] = 0.0f;
  for (int c0 = 0; c0 < columns; c0 += 16) {  // 16 columns a round: their loads are issued before their chains
    float wv[16], xv[R][16];
#pragma unroll
    for (int c = 0; c < 16; ++c) wv[c] = c0 + c < columns ? operand(wr[static_cast<size_t>(c0 + c) * kLanes]) : 0.0f;
#pragma unroll
    for (int j = 0; j < R; ++j) {
      const XT* xr = x + static_cast<size_t>(first + (j < count ? j : 0)) * in_features + lane;
#pragma unroll
      for (int c = 0; c < 16; ++c) xv[j][c] = c0 + c < columns ? operand(xr[static_cast<size_t>(c0 + c) * kLanes]) : 0.0f;
    }
#pragma unroll
    for (int c = 0; c < 16; ++c)
#pragma unroll
      for (int j = 0; j < R; ++j) {
        if (c0 + c < columns) acc[j] = fma_rn(xv[j][c], wv[c], acc[j]);
      }
  }
  const float b = bias ? bias[o] : 0.0f;
#pragma unroll
  for (int j = 0; j < R; ++j) {
    float sum = acc[j];
#pragma unroll
    for (int step = 1; step < kLanes; step <<= 1) sum = add_rn(sum, __shfl_xor_sync(0xffffffffu, sum, step));
    if (bias) sum = add_rn(sum, b);
    if (lane == 0 && j < count) out[static_cast<size_t>(first + j) * out_features + o] = sum;
  }
}

// One chain over every column: a thread owns one output feature for two rows.
template <typename XT, typename WT>
__global__ void k_linear_chain(const XT* __restrict__ x, const WT* __restrict__ w, const float* __restrict__ bias, float* __restrict__ out,
                               int rows, int in_features, int out_features) {
  constexpr int R = 2;
  const long long i = (static_cast<long long>(blockIdx.y) * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
  const long long group = i / out_features;
  const int o = static_cast<int>(i % out_features);
  const long long first = group * R;
  if (first >= rows) return;
  const int count = static_cast<int>(rows - first < R ? rows - first : R);
  const WT* wr = w + static_cast<size_t>(o) * in_features;
  const XT* xr[R];
#pragma unroll
  for (int j = 0; j < R; ++j) xr[j] = x + static_cast<size_t>(first + (j < count ? j : 0)) * in_features;
  float acc[R] = {0.0f, 0.0f};
  for (int k = 0; k < in_features; ++k) {
    const float wv = operand(wr[k]);
#pragma unroll
    for (int j = 0; j < R; ++j) acc[j] = fma_rn(operand(xr[j][k]), wv, acc[j]);
  }
#pragma unroll
  for (int j = 0; j < R; ++j) {
    if (j < count) out[static_cast<size_t>(first + j) * out_features + o] = bias ? add_rn(acc[j], bias[o]) : acc[j];
  }
}

// lanes: 1 (one chain over every column) or 32. Launches nothing for an empty shape; cudaErrorInvalidValue for another
// lane count or a laned row wider than 32 * 64 columns; otherwise the launch's error code.
template <typename XT, typename WT>
inline cudaError_t linear_ordered(const XT* x, const WT* w, const float* bias, float* out, long long rows, int in_features, int out_features,
                                  int lanes, cudaStream_t stream) {
  if (rows <= 0 || in_features <= 0 || out_features <= 0) return cudaSuccess;
  if (rows > 0x7fffffffLL || (lanes != 1 && lanes != kLanes) || (lanes == kLanes && in_features > kLanes * kLaneColumns)) return cudaErrorInvalidValue;
  const int n = static_cast<int>(rows);
  if (lanes == 1) {
    k_linear_chain<XT, WT><<<grid_for((rows + 1) / 2 * out_features, 256), 256, 0, stream>>>(x, w, bias, out, n, in_features, out_features);
    return cudaGetLastError();
  }
  // a weight of megabytes is read once for four rows; a small one once a row, over more warps
  const bool large = static_cast<long long>(in_features) * out_features >= (1LL << 19);
  const long long groups = (rows + (large ? 4 : 1) - 1) / (large ? 4 : 1);
  const dim3 grid = grid_for(groups * out_features * kLanes, 256);
  if (large) {
    k_linear_lanes<XT, WT, 4><<<grid, 256, 0, stream>>>(x, w, bias, out, n, in_features, out_features);
  } else {
    k_linear_lanes<XT, WT, 1><<<grid, 256, 0, stream>>>(x, w, bias, out, n, in_features, out_features);
  }
  return cudaGetLastError();
}

// ---- silu, euler_step, affine_step, widen_bf16 --------------------------------------------------------------------
static __global__ void k_silu(const float* in, float* out, long long n) {
  const long long i = (static_cast<long long>(blockIdx.y) * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float v = in[i];
  out[i] = div_rn(v, add_rn(1.0f, expf(-v)));
}

// out may be in.
inline cudaError_t silu(const float* in, float* out, long long n, cudaStream_t stream) {
  if (n <= 0) return cudaSuccess;
  k_silu<<<grid_for(n, 256), 256, 0, stream>>>(in, out, n);
  return cudaGetLastError();
}

static __global__ void k_euler_step(const float* x, const float* v, float dt, float* out, uint16_t* out_bf16, long long n) {
  const long long i = (static_cast<long long>(blockIdx.y) * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float next = add_rn(x[i], mul_rn(dt, v[i]));
  out[i] = next;
  if (out_bf16) out_bf16[i] = bf16_round(next);
}

// out may be x. out_bf16 (optional) receives bf16(out).
inline cudaError_t euler_step(const float* x, const float* v, float dt, float* out, uint16_t* out_bf16, long long n, cudaStream_t stream) {
  if (n <= 0) return cudaSuccess;
  k_euler_step<<<grid_for(n, 256), 256, 0, stream>>>(x, v, dt, out, out_bf16, n);
  return cudaGetLastError();
}

// A sampler's step whose mean is affine in the state and the velocity (the flow-SDE transitions of on-policy methods).
// a, b and sigma are one fp32 value each on the device, so a captured graph reads the values of its replay.
static __global__ void k_affine_step(const float* x, const float* v, const float* eps, const float* a, const float* b, const float* sigma,
                                     float* out, uint16_t* out_bf16, long long n) {
  const long long i = (static_cast<long long>(blockIdx.y) * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float mean = add_rn(mul_rn(*a, x[i]), mul_rn(*b, v[i]));
  const float next = eps ? add_rn(mean, mul_rn(*sigma, eps[i])) : mean;
  out[i] = next;
  if (out_bf16) out_bf16[i] = bf16_round(next);
}

// out may be x. eps null: the mean alone (sigma is not read). out_bf16 (optional) receives bf16(out).
inline cudaError_t affine_step(const float* x, const float* v, const float* eps, const float* a, const float* b, const float* sigma, float* out,
                               uint16_t* out_bf16, long long n, cudaStream_t stream) {
  if (n <= 0) return cudaSuccess;
  k_affine_step<<<grid_for(n, 256), 256, 0, stream>>>(x, v, eps, a, b, sigma, out, out_bf16, n);
  return cudaGetLastError();
}

static __global__ void k_widen_bf16(const uint16_t* in, float* out, long long n) {
  const long long i = (static_cast<long long>(blockIdx.y) * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out[i] = bf16_value(in[i]);
}

inline cudaError_t widen_bf16(const uint16_t* in, float* out, long long n, cudaStream_t stream) {
  if (n <= 0) return cudaSuccess;
  k_widen_bf16<<<grid_for(n, 256), 256, 0, stream>>>(in, out, n);
  return cudaGetLastError();
}

}  // namespace shared_arith
