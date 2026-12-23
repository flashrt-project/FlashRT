// SPDX-License-Identifier: Apache-2.0
//
// C ABI of the JPEG decode whose pixels are libjpeg's (csrc/hybrid_sm100/jpeg_rgb.cu).
#pragma once

#include <cuda_runtime_api.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  int width, height;
  int hs, vs;          // luma sampling factors: 1 x 1, 2 x 1 or 2 x 2 (chroma 1 x 1)
  int bw[3], bh[3];    // 8 x 8 blocks per row / column of each component (whole MCUs)
  int off[3];          // a component's first coefficient in the buffer
  int ncoef;           // coefficients in all
  uint16_t q[3][64];   // quantization tables in natural order
} frt_hy_jpeg_info;

// Host. The quantized DCT coefficients of a baseline YCbCr JPEG, per component [bh][bw][64] in natural order.
// 0: done; 1: a stream this decoder does not take (decode it with the reference decoder); 2: cap (coefficients) is
// too small; 3: out of memory. Thread-safe.
int frt_hy_jpeg_coefficients(const void* data, size_t len, frt_hy_jpeg_info* info, int16_t* coef, size_t cap);
// Host, for the entropy decode on the device: the scan without its stuffed bytes as big-endian 32-bit words (words,
// cap_words of room; *nbits of data, zeros after it) and its six code tables (tables: 6 x 1424 bytes). Returns as
// frt_hy_jpeg_coefficients, and 4 for a scan with restart markers (frt_hy_jpeg_coefficients decodes those).
int frt_hy_jpeg_stream(const void* data, size_t len, frt_hy_jpeg_info* info, uint32_t* words, size_t cap_words, int* nbits,
                       void* tables);
// bytes of the scratch planes frt_hy_jpeg_rgb needs for this image
size_t frt_hy_jpeg_plane_bytes(const frt_hy_jpeg_info* info);

// Device entropy decode of up to 4 images at once. An image's scan is at word0 of the words buffer, its tables are
// the i-th six of the tables buffer, its coefficients go to coef (zeroed by the caller), its DC differences to the
// batch's array at dc0[c] (component c, scan order).
typedef struct {
  const frt_hy_jpeg_info* info;
  void* coef;
  int word0, nbits;
  int dc0[3];
} frt_hy_jpeg_job;
int frt_hy_jpeg_pieces(const frt_hy_jpeg_job* jobs, int n);
int frt_hy_jpeg_scan(const frt_hy_jpeg_job* jobs, int n, const void* words, const void* tables, const void* in, void* out,
                     int* nblk, int fresh, int* changed, cudaStream_t s);
int frt_hy_jpeg_write(const frt_hy_jpeg_job* jobs, int n, const void* words, const void* tables, const void* st,
                      const int* nblk, const int* first, int* dcdiff, int* flags, cudaStream_t s);

// Device. coef: the coefficients, planes: scratch, rgb: uint8 [height][width][3]. dcs (null after the host entropy
// decode, where coefficient 0 is the DC): the prefix sums of the batch's DC differences, this image's components at
// dc0[3]; *flag is then set if the image is outside the bounds within which the pixels are libjpeg's.
int frt_hy_jpeg_rgb(const frt_hy_jpeg_info* info, const void* coef, void* planes, void* rgb, const int* dcs, const int* dc0,
                    int* flag, cudaStream_t s);

#ifdef __cplusplus
}
#endif
