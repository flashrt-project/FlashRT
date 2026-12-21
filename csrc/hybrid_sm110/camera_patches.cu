// SPDX-License-Identifier: Apache-2.0
//
// One camera frame -> vision-tower patches in one kernel (Thor): the arithmetic of flash_rt/models/ora/image_rtx.py
// CameraPrep.run, which runs as ~10 PyTorch kernels per camera.
//   resize (torch CPU uint8 antialias bicubic, PIL-style fixed point): horizontal pass over the source rows ->
//     uint8 (sum of int16 taps, + 2^(pw-1), arithmetic >> pw, clamp 0..255), then the vertical pass over those
//     values (same, prec ph); an output pixel recomputes the horizontal values of its th source rows (integers:
//     the same values as the two-pass form);
//   normalise: the 256-entry BF16 table;
//   patchify: row ((bh * W/2 + bw) * 2 + mh) * 2 + mw, column ((c * 2 + t) * 16 + py) * 16 + px, t = 0, 1 (the frame
//     duplicated to the temporal patch).
// A frame whose width (height) already is the target skips that pass (idx / weights null), as CameraPrep does.
#include <cstdint>

#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/launch.cuh"

namespace frt_hybrid {
namespace {

struct CamArgs {
  const uint8_t* frame;   // [H][W][3]
  int H, W, h, w;         // source and target sizes
  const int* ix_w;        // [w][tw] source columns (null: no horizontal pass, w == W)
  const int* wt_w;        // [w][tw]
  int tw, pw;
  const int* ix_h;        // [h][th] source rows (null: no vertical pass, h == H)
  const int* wt_h;
  int th, ph;
  const __nv_bfloat16* lut;   // [256]
  __nv_bfloat16* out;         // patches, this camera's first row
  int patch, merge;           // 16, 2
};

__device__ __forceinline__ int horiz(const CamArgs& a, int sy, int x, int c) {
  if (!a.ix_w) return a.frame[((size_t)sy * a.W + x) * 3 + c];
  int tot = 0;
  for (int k = 0; k < a.tw; ++k)
    tot += (int)a.frame[((size_t)sy * a.W + a.ix_w[x * a.tw + k]) * 3 + c] * a.wt_w[x * a.tw + k];
  const int v = (tot + (1 << (a.pw - 1))) >> a.pw;
  return v < 0 ? 0 : (v > 255 ? 255 : v);
}

__global__ void __launch_bounds__(256) camera_patches_kernel(const __grid_constant__ CamArgs a) {
  pdl_wait();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= a.h * a.w) return;
  const int y = i / a.w, x = i % a.w;
  const int P = a.patch, m = a.merge;
  const int gy = y / P, py = y % P, gx = x / P, px = x % P;
  const int bh = gy / m, mh = gy % m, bw = gx / m, mw = gx % m;
  const int row = ((bh * (a.w / P / m) + bw) * m + mh) * m + mw;
  const int cols = 3 * 2 * P * P;
  __nv_bfloat16* o = a.out + (size_t)row * cols;
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    int v;
    if (!a.ix_h) {
      v = horiz(a, y, x, c);
    } else {
      int tot = 0;
      for (int k = 0; k < a.th; ++k) tot += horiz(a, a.ix_h[y * a.th + k], x, c) * a.wt_h[y * a.th + k];
      v = (tot + (1 << (a.ph - 1))) >> a.ph;
      v = v < 0 ? 0 : (v > 255 ? 255 : v);
    }
    const __nv_bfloat16 b = a.lut[v];
    o[((c * 2 + 0) * P + py) * P + px] = b;
    o[((c * 2 + 1) * P + py) * P + px] = b;
  }
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

extern "C" int frt_hy_camera_patches(const void* frame, int H, int W, int h, int w, const int* ix_w, const int* wt_w,
                                     int tw, int pw, const int* ix_h, const int* wt_h, int th, int ph,
                                     const void* lut, void* out, int patch, int merge, cudaStream_t s, int pdl) {
  if (h % (patch * merge) || w % (patch * merge) || (!ix_w && w != W) || (!ix_h && h != H)) return 1;
  CamArgs a{(const uint8_t*)frame, H, W, h, w, ix_w, wt_w, tw, pw, ix_h, wt_h, th, ph, (const __nv_bfloat16*)lut,
            (__nv_bfloat16*)out, patch, merge};
  return rc_of(launch_k(camera_patches_kernel, dim3((h * w + 255) / 256), dim3(256), 0, s, pdl, a));
}
