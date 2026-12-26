// SPDX-License-Identifier: Apache-2.0
//
// Baseline JPEG -> RGB on the device with the pixels of libjpeg's default decode (what PIL returns), bit for bit.
//
// The entropy decode has one result (the quantized DCT coefficients): any correct decoder gives the same integers. It
// runs on the device too, a thread per 1024 bits of the scan: a Huffman decoder started at a wrong place falls into
// step with the right one after a few symbols, so each thread decodes its piece from where the piece before it was
// left, a few times over until nothing changes (frt_hy_jpeg_scan), then once more writing the coefficients
// (frt_hy_jpeg_write, which also checks that the pieces agree). The host only removes the stuffed bytes and builds the
// code tables (frt_hy_jpeg_stream). A scan with restart markers, or one the pieces did not agree on, is decoded on the
// host (frt_hy_jpeg_coefficients), same coefficients. Everything after is integer arithmetic with one defined result:
//   dequantization and the 8 x 8 inverse DCT of jidctint.c (JDCT_ISLOW, libjpeg's default);
//   chroma upsampling of jdsample.c with do_fancy_upsampling (the default): the triangle filters h2v1 / h2v2, the
//     row above the first and below the last real row being that row again, columns past the edges not read;
//   YCbCr -> RGB of jdcolor.c (16-bit fixed point).
// libjpeg-turbo's SIMD forms of the three are written to give the C code's values; they do except where a 16-bit
// intermediate saturates, which no encoder's output reaches. The host side checks the bound that excludes it (per
// 8-coefficient column, the sum of the dequantized magnitudes) and refuses the image instead: a refused image, like any
// stream outside the plain case (progressive, arithmetic, 12-bit, more than one scan, another color space or sampling),
// is the caller's to decode with the reference decoder.
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "hybrid_sm100/jpeg_rgb.h"
#include "hybrid_sm120/launch.cuh"

namespace frt_hybrid {
namespace {

// ------------------------------------------------------------------------------------------------ host: entropy decode
const uint8_t kZigzag[64] = {0,  1,  8,  16, 9,  2,  3,  10, 17, 24, 32, 25, 18, 11, 4,  5,  12, 19, 26, 33, 40, 48,
                             41, 34, 27, 20, 13, 6,  7,  14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23,
                             30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63};

struct Huff {
  bool set = false;
  uint8_t fast[1 << 9];     // index of the code a 9-bit prefix holds whole, 255: a longer code
  uint8_t size[257], value[256];
  uint32_t maxcode[18];     // per length, the first code of the next length, left-aligned to 16 bits
  int delta[17];            // index of a code of a length = code + delta
  bool build(const uint8_t* counts, const uint8_t* values, int n) {
    int k = 0;
    for (int i = 0; i < 16; ++i)
      for (int j = 0; j < counts[i]; ++j) size[k++] = (uint8_t)(i + 1);
    if (k != n || k > 256) return false;
    size[k] = 0;
    uint16_t codes[256];
    uint32_t code = 0;
    k = 0;
    for (int j = 1; j <= 16; ++j) {
      delta[j] = k - (int)code;
      if (size[k] == j) {
        while (size[k] == j) codes[k++] = (uint16_t)code++;
        if (code - 1 >= (1u << j)) return false;
      }
      maxcode[j] = code << (16 - j);
      code <<= 1;
    }
    maxcode[17] = 0xffffffffu;
    memset(fast, 255, sizeof fast);
    for (int i = 0; i < k; ++i) {
      const int s = size[i];
      if (s <= 9) {
        const int c = codes[i] << (9 - s), m = 1 << (9 - s);
        for (int j = 0; j < m; ++j) fast[c + j] = (uint8_t)i;
      }
    }
    memcpy(value, values, n);
    set = true;
    return true;
  }
};

// the entropy-coded bytes: 0xFF 0x00 is a data byte 0xFF, any other 0xFF starts a marker and ends the data
struct Bits {
  const uint8_t* p;
  const uint8_t* end;
  uint64_t acc = 0;
  int n = 0;          // bits in acc (from the top)
  int padded = 0;     // of them, zeros supplied past the end of the data
  bool stopped = false;
  inline void fill() {
    while (n <= 56) {
      uint64_t b = 0;
      if (!stopped && p < end) {
        b = *p;
        if (b != 0xFF) ++p;
        else if (p + 1 < end && p[1] == 0) p += 2;
        else { stopped = true; b = 0; }
      } else {
        stopped = true;
      }
      if (stopped) padded += 8;
      acc |= b << (56 - n);
      n += 8;
    }
  }
  inline uint32_t peek(int k) const { return (uint32_t)(acc >> (64 - k)); }
  inline void skip(int k) { acc <<= k; n -= k; }
  inline bool overrun() const { return n < padded; }   // bits the stream did not hold were used
};

inline int symbol(Bits& b, const Huff& h) {
  if (b.n < 16) b.fill();
  const int k = h.fast[b.peek(9)];
  if (k < 255) {
    b.skip(h.size[k]);
    return h.value[k];
  }
  const uint32_t t = b.peek(16);
  int s = 10;
  while (t >= h.maxcode[s]) ++s;
  if (s > 16) return -1;
  const int c = (int)b.peek(s) + h.delta[s];
  if (c < 0 || c > 255) return -1;
  b.skip(s);
  return h.value[c];
}

inline int receive(Bits& b, int s) {   // s bits as a signed difference (HUFF_EXTEND)
  if (b.n < s) b.fill();
  const int v = (int)b.peek(s);
  b.skip(s);
  return v < (1 << (s - 1)) ? v - (1 << s) + 1 : v;
}

inline int be16(const uint8_t* p) { return (p[0] << 8) | p[1]; }

// Per column of a block, the dequantized magnitudes may sum to this: a column pass output is then below 2^15, where
// the SIMD inverse DCT and the C one agree (4 * 1.3871 * sum). An 8-bit encoder's blocks stay under 4000.
const int kColumnBound = 5600;

// the tables and the frame of a baseline, interleaved, YCbCr scan this decoder takes
struct Parsed {
  Huff* h = nullptr;        // DC 0..3, AC 4..7
  int restart = 0;
  int hs[3], vs[3], td[3], ta[3];
  int mx = 0, my = 0;
  const uint8_t* scan = nullptr;
  ~Parsed() { free(h); }
};

int parse(const uint8_t* d, size_t len, frt_hy_jpeg_info* info, Parsed* ps) {
  if (len < 4 || d[0] != 0xFF || d[1] != 0xD8) return 1;
  uint16_t qt[4][64];
  bool qset[4] = {false, false, false, false};
  Huff* hdc = ps->h = static_cast<Huff*>(calloc(8, sizeof(Huff)));
  if (!hdc) return 3;
  Huff* hac = hdc + 4;
  int ncomp = 0, W = 0, H = 0;
  int cid[3], tq[3];
  int* hs = ps->hs; int* vs = ps->vs; int* td = ps->td; int* ta = ps->ta;
  bool jfif = false, adobe = false, sof = false;
  int adobe_transform = 0;
  size_t i = 2;
  const uint8_t* scan = nullptr;
  while (i + 4 <= len) {
    if (d[i] != 0xFF) return 1;
    int m = d[i + 1];
    if (m == 0xFF) { ++i; continue; }   // fill bytes
    i += 2;
    if (m == 0xD9) return 1;            // EOI before a scan
    if (m >= 0xD0 && m <= 0xD7) continue;
    if (i + 2 > len) return 1;
    const int L = be16(d + i);
    if (L < 2 || i + L > len) return 1;
    const uint8_t* s = d + i + 2;
    const int n = L - 2;
    if (m == 0xE0) {
      if (n >= 5 && !memcmp(s, "JFIF\0", 5)) jfif = true;
    } else if (m == 0xEE) {
      if (n >= 12 && !memcmp(s, "Adobe", 5)) { adobe = true; adobe_transform = s[11]; }
    } else if (m == 0xDB) {
      for (int k = 0; k < n;) {
        const int pq = s[k] >> 4, t = s[k] & 15;
        if (t > 3 || pq > 1 || k + 1 + 64 * (pq + 1) > n) return 1;
        ++k;
        for (int j = 0; j < 64; ++j, k += pq + 1) qt[t][kZigzag[j]] = (uint16_t)(pq ? be16(s + k) : s[k]);
        qset[t] = true;
      }
    } else if (m == 0xC4) {
      for (int k = 0; k < n;) {
        if (k + 17 > n) return 1;
        const int tc = s[k] >> 4, th = s[k] & 15;
        if (tc > 1 || th > 3) return 1;
        int cnt = 0;
        for (int j = 0; j < 16; ++j) cnt += s[k + 1 + j];
        if (cnt > 256 || k + 17 + cnt > n) return 1;
        if (!(tc ? hac : hdc)[th].build(s + k + 1, s + k + 17, cnt)) return 1;
        k += 17 + cnt;
      }
    } else if (m == 0xC0) {             // baseline; every other SOFn is another process
      if (sof || n < 6 || s[0] != 8) return 1;
      H = be16(s + 1); W = be16(s + 3); ncomp = s[5];
      if (ncomp != 3 || n < 6 + 3 * 3 || W < 1 || H < 1) return 1;
      for (int c = 0; c < 3; ++c) {
        cid[c] = s[6 + 3 * c]; hs[c] = s[7 + 3 * c] >> 4; vs[c] = s[7 + 3 * c] & 15; tq[c] = s[8 + 3 * c];
        if (tq[c] > 3) return 1;
      }
      sof = true;
    } else if (m >= 0xC1 && m <= 0xCF && m != 0xC8) {
      return 1;
    } else if (m == 0xDD) {
      if (n < 2) return 1;
      ps->restart = be16(s);
    } else if (m == 0xDA) {
      if (!sof || n < 1 + 2 * 3 + 3 || s[0] != 3) return 1;
      for (int c = 0; c < 3; ++c) {
        if (s[1 + 2 * c] != cid[c]) return 1;
        td[c] = s[2 + 2 * c] >> 4; ta[c] = s[2 + 2 * c] & 15;
        if (td[c] > 3 || ta[c] > 3 || !hdc[td[c]].set || !hac[ta[c]].set || !qset[tq[c]]) return 1;
      }
      if (s[7] != 0 || s[8] != 63 || s[9] != 0) return 1;
      scan = d + i + L;
      break;
    }
    i += L;
  }
  if (!scan) return 1;
  // YCbCr as libjpeg decides it: JFIF, or Adobe with transform 1, or neither with components not named R G B
  if (adobe ? adobe_transform != 1 : (!jfif && cid[0] == 'R' && cid[1] == 'G' && cid[2] == 'B')) return 1;
  if (hs[1] != 1 || vs[1] != 1 || hs[2] != 1 || vs[2] != 1) return 1;
  if (!((hs[0] == 1 && vs[0] == 1) || (hs[0] == 2 && vs[0] == 1) || (hs[0] == 2 && vs[0] == 2))) return 1;
  const int mx = ps->mx = (W + 8 * hs[0] - 1) / (8 * hs[0]), my = ps->my = (H + 8 * vs[0] - 1) / (8 * vs[0]);
  if (hs[0] == 2 && (W + 1) / 2 <= 2) return 1;   // the plain upsampler takes such widths
  info->width = W; info->height = H; info->hs = hs[0]; info->vs = vs[0];
  size_t total = 0;
  for (int c = 0; c < 3; ++c) {
    info->bw[c] = mx * hs[c]; info->bh[c] = my * vs[c];
    info->off[c] = (int)total;
    total += (size_t)info->bw[c] * info->bh[c] * 64;
    memcpy(info->q[c], qt[tq[c]], sizeof qt[0]);
  }
  info->ncoef = (int)total;
  ps->scan = scan;
  return 0;
}

// the device's form of a code table
struct Tab {
  uint16_t fast[512];       // (length << 8) | symbol of the code a 9-bit prefix holds whole, 0: a longer code
  uint32_t maxcode[18];
  int32_t delta[17];
  uint8_t value[256];
  uint8_t pad[4];
};

// Host. The scan with the stuffed bytes removed, as big-endian 32-bit words (zeros after the data), and the six code
// tables (DC then AC of each component). 0: done; 1: not this decoder's stream; 2: cap too small; 3: out of memory;
// 4: restart markers (frt_hy_jpeg_coefficients takes those).
int stream(const uint8_t* d, size_t len, frt_hy_jpeg_info* info, uint32_t* words, size_t cap_words, int* nbits, Tab* tabs) {
  Parsed ps;
  if (int rc = parse(d, len, info, &ps)) return rc;
  if (ps.restart) return 4;
  const uint8_t* p = ps.scan;
  const uint8_t* end = d + len;
  uint8_t* out = reinterpret_cast<uint8_t*>(words);
  const size_t cap = cap_words * 4;
  size_t n = 0;
  for (;;) {
    const uint8_t* q = static_cast<const uint8_t*>(memchr(p, 0xFF, end - p));
    const size_t run = (q ? q : end) - p;
    if (n + run + 16 > cap) return 2;
    memcpy(out + n, p, run);
    n += run;
    if (!q || q + 1 >= end || q[1] != 0) break;   // a marker, or the end
    out[n++] = 0xFF;
    p = q + 2;
  }
  *nbits = (int)(n * 8);
  const size_t nw = (n + 3) / 4 + 2;              // a decoder reads at most two words past its bit
  memset(out + n, 0, nw * 4 - n);
  for (size_t i = 0; i < nw; ++i) words[i] = __builtin_bswap32(words[i]);
  for (int c = 0; c < 3; ++c) {
    for (int a = 0; a < 2; ++a) {
      const Huff& h = ps.h[a ? 4 + ps.ta[c] : ps.td[c]];
      Tab& t = tabs[a * 3 + c];
      memset(&t, 0, sizeof t);
      int k = 0;
      while (h.size[k]) ++k;
      // the codes again, in the order build() gave them
      uint32_t code = 0;
      int i = 0;
      for (int j = 1; j <= 16; ++j) {
        t.delta[j] = h.delta[j];
        t.maxcode[j] = h.maxcode[j];
        while (i < k && h.size[i] == j) {
          if (j <= 9) {
            const int c0 = (int)(code << (9 - j)), m = 1 << (9 - j);
            for (int u = 0; u < m; ++u) t.fast[c0 + u] = (uint16_t)((j << 8) | h.value[i]);
          }
          ++code; ++i;
        }
        code <<= 1;
      }
      t.maxcode[17] = 0xffffffffu;
      memcpy(t.value, h.value, 256);
    }
  }
  return 0;
}

int coefficients(const uint8_t* d, size_t len, frt_hy_jpeg_info* info, int16_t* coef, size_t cap) {
  Parsed ps;
  if (int rc = parse(d, len, info, &ps)) return rc;
  const Huff* hdc = ps.h;
  const Huff* hac = ps.h + 4;
  const int* hs = ps.hs; const int* vs = ps.vs; const int* td = ps.td; const int* ta = ps.ta;
  const int restart = ps.restart, mx = ps.mx, my = ps.my;
  const uint8_t* scan = ps.scan;
  const size_t total = (size_t)info->ncoef;
  if (total > cap) return 2;
  memset(coef, 0, total * sizeof(int16_t));

  Bits b{scan, d + len};
  int pred[3] = {0, 0, 0};
  int left = restart;
  for (int y = 0; y < my; ++y) {
    for (int x = 0; x < mx; ++x) {
      if (restart && left == 0) {       // RSTn on a byte boundary, the predictions start again
        if (b.overrun()) return 1;
        const uint8_t* p = b.p;
        if (p + 2 > d + len || p[0] != 0xFF || p[1] < 0xD0 || p[1] > 0xD7) return 1;
        b = Bits{p + 2, d + len};
        pred[0] = pred[1] = pred[2] = 0;
        left = restart;
      }
      for (int c = 0; c < 3; ++c) {
        const Huff& dc = hdc[td[c]];
        const Huff& ac = hac[ta[c]];
        const uint16_t* q = info->q[c];
        for (int v = 0; v < vs[c]; ++v) {
          for (int h = 0; h < hs[c]; ++h) {
            int16_t* blk = coef + info->off[c] + ((size_t)(y * vs[c] + v) * info->bw[c] + x * hs[c] + h) * 64;
            int col[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            const int t = symbol(b, dc);
            if (t < 0 || t > 11) return 1;
            if (t) pred[c] += receive(b, t);
            if (pred[c] < -2048 || pred[c] > 2047) return 1;
            blk[0] = (int16_t)pred[c];
            col[0] = abs(pred[c]) * q[0];
            for (int k = 1; k < 64;) {
              const int rs = symbol(b, ac);
              if (rs < 0) return 1;
              const int r = rs >> 4, sz = rs & 15;
              if (sz == 0) {
                if (rs != 0xF0) break;
                k += 16;
                continue;
              }
              k += r;
              if (k > 63 || sz > 10) return 1;
              const int val = receive(b, sz), z = kZigzag[k++];
              blk[z] = (int16_t)val;
              col[z & 7] += abs(val) * q[z];
            }
            for (int j = 0; j < 8; ++j)
              if (col[j] > kColumnBound) return 1;
          }
        }
      }
      if (restart) --left;
    }
  }
  return b.overrun() ? 1 : 0;   // a truncated scan: the reference decoder's handling, not this one's
}

// ------------------------------------------------------------------------------------------------ device: entropy
const int kPiece = 1024;     // bits of the scan a thread decodes

// one image of a batch
struct Job {
  int16_t* coef;            // its coefficient buffer
  int word0, nbits;         // its scan in the words buffer
  int sub0, nsub;           // its pieces among the batch's
  int tab;                  // its six tables in the tables buffer
  int nY, mx, hs;           // luma blocks of an MCU (blocks of an MCU: nY + 2), MCUs per row, luma blocks across an MCU
  int total;                // blocks in all
  int bw0;                  // luma blocks per row
  int off[3];               // a component's first coefficient
  int dc0[3];               // a component's first DC difference in the batch's array (scan order)
};
struct Jobs {
  int n;
  Job job[4];
};

__device__ const uint8_t kZigzagDev[64] = {0,  1,  8,  16, 9,  2,  3,  10, 17, 24, 32, 25, 18, 11, 4,  5,
                                           12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6,  7,  14, 21, 28,
                                           35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
                                           58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63};

// 32 bits of the scan from bit p
__device__ __forceinline__ uint32_t window(const uint32_t* w, uint32_t p) {
  const uint32_t i = p >> 5, r = p & 31;
  const uint32_t a = w[i], b = w[i + 1];
  return r ? (a << r) | (b >> (32 - r)) : a;
}
// the symbol the window starts with and its code's length (0: no code)
__device__ __forceinline__ int lookup(const Tab* t, uint32_t win, int* len) {
  const uint32_t f = t->fast[win >> 23];
  if (f) {
    *len = (int)(f >> 8);
    return (int)(f & 255);
  }
  const uint32_t x = win >> 16;
  int s = 10;
  while (s <= 16 && x >= t->maxcode[s]) ++s;
  if (s > 16) { *len = 0; return 0; }
  const int c = (int)(win >> (32 - s)) + t->delta[s];
  if (c < 0 || c > 255) { *len = 0; return 0; }
  *len = s;
  return t->value[c];
}
__device__ __forceinline__ int extend(uint32_t win, int len, int s) {   // the s bits after the code, as a difference
  const int v = (int)((win << len) >> (32 - s));
  return v < (1 << (s - 1)) ? v - (1 << s) + 1 : v;
}

// A decoder's place: the bit, the block of the MCU, the coefficient of the block. Packed p | c << 32 | k << 40;
// kMoved marks a piece's end that the pass which wrote it found different from the pass before.
__device__ __forceinline__ unsigned long long pack(uint32_t p, int c, int k) {
  return (unsigned long long)p | ((unsigned long long)c << 32) | ((unsigned long long)k << 40);
}
const unsigned long long kMoved = 1ull << 48, kPlace = kMoved - 1;

// Decode piece `t` of the batch from where the piece before it was left (`in`; the first pass: from the piece's first
// bit as a block's start), to the first symbol past the piece. WRITE: the coefficients and DC differences go out, the
// block numbers from `first` (the blocks the pieces before completed); else only where it ends (`out`) and the blocks
// it completed (`nblk`) are kept.
template <bool WRITE>
__device__ __forceinline__ void piece(const Jobs& jobs, int t, const uint32_t* words, const Tab* tabs,
                                      const unsigned long long* in, unsigned long long* out, int* nblk, bool fresh,
                                      const int* first, int* dcdiff, int* flags) {
  int im = 0;
  while (im + 1 < jobs.n && t >= jobs.job[im + 1].sub0) ++im;
  const Job& J = jobs.job[im];
  const int s = t - J.sub0;
  const uint32_t* w = words + J.word0;
  const Tab* T = tabs + J.tab;
  const int B = J.nY + 2;
  uint32_t p = (uint32_t)s * kPiece;
  int c = 0, k = 0;
  if (s > 0 && !fresh) {
    const unsigned long long st = in[t - 1];
    if constexpr (!WRITE) {
      if (!(st & kMoved)) {   // the piece before ended where it had: this one ends where it had, too
        out[t] = in[t] & kPlace;
        return;
      }
    }
    p = (uint32_t)st; c = (int)((st >> 32) & 255); k = (int)((st >> 40) & 255);
  }
  const uint32_t end = min((uint32_t)(s + 1) * kPiece, (uint32_t)J.nbits);
  int g = 0, done = 0;
  bool bad = false;
  if constexpr (WRITE) g = s == 0 ? 0 : first[t - 1] - (J.sub0 ? first[J.sub0 - 1] : 0);
  int16_t* blk = nullptr;
  int dci = 0, comp = 0;
  auto place = [&]() {   // block g of the scan: its component, coefficients and DC slot
    if constexpr (WRITE) {
      const int m = g / B, j = g - m * B;
      comp = j < J.nY ? 0 : j - J.nY + 1;
      if (comp == 0) {
        const int v = j / J.hs, h = j - v * J.hs, mr = m / J.mx, mc = m - mr * J.mx;
        blk = J.coef + J.off[0] + ((size_t)(mr * (J.nY / J.hs) + v) * J.bw0 + mc * J.hs + h) * 64;
        dci = J.dc0[0] + m * J.nY + j;
      } else {
        blk = J.coef + J.off[comp] + (size_t)m * 64;
        dci = J.dc0[comp] + m;
      }
    }
  };
  place();
  while (p < end && (!WRITE || g < J.total)) {
    if constexpr (!WRITE) comp = c < J.nY ? 0 : c - J.nY + 1;
    const uint32_t win = window(w, p);
    int len;
    if (k == 0) {
      int sym = lookup(T + comp, win, &len);
      if (len == 0 || sym > 11) { bad = true; len = len ? len : 16; sym = 0; }
      if constexpr (WRITE) dcdiff[dci] = sym ? extend(win, len, sym) : 0;
      p += len + sym;
      k = 1;
    } else {
      const int sym = lookup(T + 3 + comp, win, &len);
      if (len == 0) { bad = true; len = 16; }
      const int r = sym >> 4, sz = sym & 15;
      p += len;
      if (sz == 0) {
        k = sym == 0xF0 ? k + 16 : 64;
      } else {
        k += r;
        if (k > 63 || sz > 10) {
          bad = true;
        } else if constexpr (WRITE) {
          blk[kZigzagDev[k]] = (int16_t)extend(win, len, sz);
        }
        p += sz;
        ++k;
      }
    }
    if (k >= 64) {
      k = 0;
      if (++c == B) c = 0;
      ++done;
      if constexpr (WRITE) {
        ++g;
        place();
      }
    }
  }
  if constexpr (WRITE) {
    // the pieces agree (each started where the one before ended and ends where the next started), nothing was
    // undecodable, and the scan held every block
    const bool last = g >= J.total;
    if (bad || (!last && (pack(p, c, k) != (in[t] & kPlace) || done != nblk[t])) || (s == J.nsub - 1 && !last) ||
        c != g % B)
      flags[im] = 1;
  } else {
    const unsigned long long e = pack(p, c, k);
    out[t] = e | (fresh || e != (in[t] & kPlace) ? kMoved : 0);
    nblk[t] = done;
  }
}

__global__ void __launch_bounds__(128) jpeg_scan_kernel(const __grid_constant__ Jobs jobs, const uint32_t* __restrict__ words,
                                                        const Tab* __restrict__ tabs, const unsigned long long* __restrict__ in,
                                                        unsigned long long* __restrict__ out, int* __restrict__ nblk,
                                                        int fresh, int* __restrict__ changed) {
  const int t = blockIdx.x * 128 + threadIdx.x;
  const Job& L = jobs.job[jobs.n - 1];
  if (t >= L.sub0 + L.nsub) return;
  piece<false>(jobs, t, words, tabs, in, out, nblk, fresh != 0, nullptr, nullptr, nullptr);
  if (changed && !fresh && (out[t] & kMoved)) atomicAdd(changed, 1);
}

__global__ void __launch_bounds__(128) jpeg_write_kernel(const __grid_constant__ Jobs jobs, const uint32_t* __restrict__ words,
                                                         const Tab* __restrict__ tabs, const unsigned long long* __restrict__ st,
                                                         const int* __restrict__ nblk, const int* __restrict__ first,
                                                         int* __restrict__ dcdiff, int* __restrict__ flags) {
  const int t = blockIdx.x * 128 + threadIdx.x;
  const Job& L = jobs.job[jobs.n - 1];
  if (t >= L.sub0 + L.nsub) return;
  piece<true>(jobs, t, words, tabs, st, nullptr, const_cast<int*>(nblk), false, first, dcdiff, flags);
}

// ------------------------------------------------------------------------------------------------ device
struct Geo {
  int W, H, hs, vs;
  int bw[3], bh[3];
  int coef[3];        // first coefficient of a component
  int plane[3];       // first byte of a component's plane [bh * 8][bw * 8]
  int nblk[3];        // blocks of the components before it
  int dc[3];          // device entropy decode: a component's first DC in the prefix-summed differences
  uint16_t q[3][64];
};

__device__ __forceinline__ int descale(int x, int n) { return (x + (1 << (n - 1))) >> n; }

// jidctint.c: one 1-D pass of the 8-point inverse DCT on v[0..7] (13-bit constants); the caller descales
__device__ __forceinline__ void idct8(const int* v, int* o) {
  int z2 = v[2], z3 = v[6];
  int z1 = (z2 + z3) * 4433;
  int tmp2 = z1 + z3 * -15137;
  int tmp3 = z1 + z2 * 6270;
  z2 = v[0]; z3 = v[4];
  int tmp0 = (z2 + z3) << 13;
  int tmp1 = (z2 - z3) << 13;
  const int tmp10 = tmp0 + tmp3, tmp13 = tmp0 - tmp3, tmp11 = tmp1 + tmp2, tmp12 = tmp1 - tmp2;
  tmp0 = v[7]; tmp1 = v[5]; tmp2 = v[3]; tmp3 = v[1];
  z1 = tmp0 + tmp3; z2 = tmp1 + tmp2; z3 = tmp0 + tmp2;
  int z4 = tmp1 + tmp3;
  const int z5 = (z3 + z4) * 9633;
  tmp0 *= 2446; tmp1 *= 16819; tmp2 *= 25172; tmp3 *= 12299;
  z1 *= -7373; z2 *= -20995; z3 *= -16069; z4 *= -3196;
  z3 += z5; z4 += z5;
  tmp0 += z1 + z3; tmp1 += z2 + z4; tmp2 += z2 + z3; tmp3 += z1 + z4;
  o[0] = tmp10 + tmp3; o[7] = tmp10 - tmp3;
  o[1] = tmp11 + tmp2; o[6] = tmp11 - tmp2;
  o[2] = tmp12 + tmp1; o[5] = tmp12 - tmp1;
  o[3] = tmp13 + tmp0; o[4] = tmp13 - tmp0;
}

// one block per thread: dequantize, columns then rows, samples = clamp(x + 128) to the component's plane
// (dcs: the DC differences' prefix sums in scan order when the entropy decode ran on the device -- the DC is then a
// difference of two of them, and the bounds the host decode checks are checked here: `flag` is set where they fail)
__global__ void __launch_bounds__(256) jpeg_idct_kernel(const int16_t* __restrict__ coef, uint8_t* __restrict__ planes,
                                                        const __grid_constant__ Geo g, const int* __restrict__ dcs,
                                                        int* __restrict__ flag) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= g.nblk[2] + g.bw[2] * g.bh[2]) return;
  const int c = i >= g.nblk[2] ? 2 : i >= g.nblk[1] ? 1 : 0;
  const int b = i - g.nblk[c];
  const int16_t* in = coef + g.coef[c] + (size_t)b * 64;
  const int br = b / g.bw[c], bc = b - br * g.bw[c];
  int dc = in[0];
  if (dcs) {
    int scan = b;   // chroma: MCU order is block order
    if (c == 0) scan = ((br / g.vs) * g.bw[1] + bc / g.hs) * (g.hs * g.vs) + (br % g.vs) * g.hs + bc % g.hs;
    dc = dcs[g.dc[c] + scan] - (g.dc[c] ? dcs[g.dc[c] - 1] : 0);
    if (dc < -2048 || dc > 2047) *flag = 1;
  }
  int ws[64];
#pragma unroll
  for (int col = 0; col < 8; ++col) {
    int v[8], o[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) v[r] = (int)in[r * 8 + col] * (int)g.q[c][r * 8 + col];
    if (col == 0) v[0] = dc * (int)g.q[c][0];
    if (dcs) {
      int sum = 0;
#pragma unroll
      for (int r = 0; r < 8; ++r) sum += abs(v[r]);
      if (sum > kColumnBound) *flag = 1;
    }
    idct8(v, o);
#pragma unroll
    for (int r = 0; r < 8; ++r) ws[r * 8 + col] = descale(o[r], 13 - 2);
  }
  uint8_t* out = planes + g.plane[c] + ((size_t)br * 8) * (g.bw[c] * 8) + bc * 8;
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    int o[8];
    idct8(ws + r * 8, o);
    uint32_t lo = 0, hi = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      lo |= (uint32_t)(min(max(descale(o[k], 13 + 2 + 3), -128), 127) + 128) << (8 * k);
      hi |= (uint32_t)(min(max(descale(o[k + 4], 13 + 2 + 3), -128), 127) + 128) << (8 * k);
    }
    *reinterpret_cast<uint2*>(out + (size_t)r * (g.bw[c] * 8)) = make_uint2(lo, hi);
  }
}

// a chroma sample at output (X, Y): jdsample.c's fancy upsampling of the plane p (cw x ch real samples, pitch ld)
__device__ __forceinline__ int chroma(const uint8_t* p, int ld, int cw, int ch, int hs, int vs, int X, int Y) {
  if (hs == 1) return p[(size_t)Y * ld + X];
  const int c = X >> 1;
  if (vs == 1) {   // h2v1: 3/4 nearer, 1/4 further; the edge columns as they are
    const uint8_t* row = p + (size_t)Y * ld;
    const int v = row[c];
    if (X & 1) return c == cw - 1 ? v : (v * 3 + row[c + 1] + 2) >> 2;
    return c == 0 ? v : (v * 3 + row[c - 1] + 1) >> 2;
  }
  // h2v2: 9/16, 3/16, 3/16, 1/16; the further row of an edge row is that row
  const int v = Y >> 1;
  const int v1 = (Y & 1) ? min(v + 1, ch - 1) : max(v - 1, 0);
  const uint8_t* r0 = p + (size_t)v * ld;
  const uint8_t* r1 = p + (size_t)v1 * ld;
  const int t = r0[c] * 3 + r1[c];
  if (X & 1) return c == cw - 1 ? (t * 4 + 7) >> 4 : (t * 3 + r0[c + 1] * 3 + r1[c + 1] + 7) >> 4;
  return c == 0 ? (t * 4 + 8) >> 4 : (t * 3 + r0[c - 1] * 3 + r1[c - 1] + 8) >> 4;
}

// one pixel per thread: upsampled chroma, jdcolor.c's YCbCr -> RGB, [H][W][3]
__global__ void __launch_bounds__(256) jpeg_rgb_kernel(const uint8_t* __restrict__ planes, uint8_t* __restrict__ rgb,
                                                       const __grid_constant__ Geo g) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= g.W * g.H) return;
  const int Y = i / g.W, X = i - Y * g.W;
  const int cw = (g.W + g.hs - 1) / g.hs, ch = (g.H + g.vs - 1) / g.vs;
  const int y = planes[g.plane[0] + (size_t)Y * (g.bw[0] * 8) + X];
  const int cb = chroma(planes + g.plane[1], g.bw[1] * 8, cw, ch, g.hs, g.vs, X, Y) - 128;
  const int cr = chroma(planes + g.plane[2], g.bw[2] * 8, cw, ch, g.hs, g.vs, X, Y) - 128;
  const int r = y + ((91881 * cr + 32768) >> 16);
  const int gg = y + ((-22554 * cb + 32768 - 46802 * cr) >> 16);
  const int bl = y + ((116130 * cb + 32768) >> 16);
  uint8_t* o = rgb + (size_t)i * 3;
  o[0] = (uint8_t)min(max(r, 0), 255);
  o[1] = (uint8_t)min(max(gg, 0), 255);
  o[2] = (uint8_t)min(max(bl, 0), 255);
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

extern "C" int frt_hy_jpeg_coefficients(const void* data, size_t len, frt_hy_jpeg_info* info, int16_t* coef, size_t cap) {
  return coefficients(static_cast<const uint8_t*>(data), len, info, coef, cap);
}

extern "C" size_t frt_hy_jpeg_plane_bytes(const frt_hy_jpeg_info* info) {
  size_t n = 0;
  for (int c = 0; c < 3; ++c) n += (size_t)info->bw[c] * info->bh[c] * 64;
  return n;
}

extern "C" int frt_hy_jpeg_stream(const void* data, size_t len, frt_hy_jpeg_info* info, uint32_t* words, size_t cap_words,
                                  int* nbits, void* tables) {
  return stream(static_cast<const uint8_t*>(data), len, info, words, cap_words, nbits, static_cast<Tab*>(tables));
}

namespace {
Jobs jobs_of(const frt_hy_jpeg_job* j, int n) {
  Jobs o = {};
  o.n = n;
  int sub = 0;
  for (int i = 0; i < n; ++i) {
    const frt_hy_jpeg_info& f = *j[i].info;
    Job& J = o.job[i];
    J.coef = static_cast<int16_t*>(j[i].coef);
    J.word0 = j[i].word0; J.nbits = j[i].nbits;
    J.sub0 = sub; J.nsub = (j[i].nbits + kPiece - 1) / kPiece;
    sub += J.nsub;
    J.tab = 6 * i;
    J.nY = f.hs * f.vs; J.mx = f.bw[1]; J.hs = f.hs;
    J.total = f.bw[1] * f.bh[1] * (J.nY + 2);
    J.bw0 = f.bw[0];
    for (int c = 0; c < 3; ++c) { J.off[c] = f.off[c]; J.dc0[c] = j[i].dc0[c]; }
  }
  return o;
}
}  // namespace

// pieces of the batch (the state and block-count arrays hold that many)
extern "C" int frt_hy_jpeg_pieces(const frt_hy_jpeg_job* j, int n) {
  if (n < 1 || n > 4) return -1;
  const Jobs o = jobs_of(j, n);
  return o.job[n - 1].sub0 + o.job[n - 1].nsub;
}

// One pass over the pieces: each from where `in` says the piece before it ended (fresh: from its own first bit), its
// end to `out`, the blocks it completed to nblk; a piece whose predecessor's end did not move in the pass before is
// not decoded again. `in` is the pass before's `out` and `out` the one before that's (two buffers, alternating).
// changed (may be null): the count of pieces whose end moved is added.
extern "C" int frt_hy_jpeg_scan(const frt_hy_jpeg_job* j, int n, const void* words, const void* tables, const void* in,
                                void* out, int* nblk, int fresh, int* changed, cudaStream_t s) {
  if (n < 1 || n > 4) return 1;
  const Jobs o = jobs_of(j, n);
  const int pieces = o.job[n - 1].sub0 + o.job[n - 1].nsub;
  return rc_of(launch_k(jpeg_scan_kernel, dim3((pieces + 127) / 128), dim3(128), 0, s, 0, o, (const uint32_t*)words,
                        (const Tab*)tables, (const unsigned long long*)in, (unsigned long long*)out, nblk, fresh, changed));
}

// The pass that writes: st / nblk the last scan's, first = the running sum of nblk over the batch's pieces. Each
// image's coefficients (zeroed before) and DC differences (scan order, at its dc0) are written; flags[i] is set when
// image i's pieces did not agree or its scan is not decodable.
extern "C" int frt_hy_jpeg_write(const frt_hy_jpeg_job* j, int n, const void* words, const void* tables, const void* st,
                                 const int* nblk, const int* first, int* dcdiff, int* flags, cudaStream_t s) {
  if (n < 1 || n > 4) return 1;
  const Jobs o = jobs_of(j, n);
  const int pieces = o.job[n - 1].sub0 + o.job[n - 1].nsub;
  return rc_of(launch_k(jpeg_write_kernel, dim3((pieces + 127) / 128), dim3(128), 0, s, 0, o, (const uint32_t*)words,
                        (const Tab*)tables, (const unsigned long long*)st, nblk, first, dcdiff, flags));
}

extern "C" int frt_hy_jpeg_rgb(const frt_hy_jpeg_info* info, const void* coef, void* planes, void* rgb, const int* dcs,
                               const int* dc0, int* flag, cudaStream_t s) {
  Geo g = {};
  g.W = info->width; g.H = info->height; g.hs = info->hs; g.vs = info->vs;
  int blocks = 0, bytes = 0;
  for (int c = 0; c < 3; ++c) {
    g.bw[c] = info->bw[c]; g.bh[c] = info->bh[c];
    g.coef[c] = info->off[c];
    g.plane[c] = bytes;
    g.nblk[c] = blocks;
    blocks += g.bw[c] * g.bh[c];
    bytes += g.bw[c] * g.bh[c] * 64;
    memcpy(g.q[c], info->q[c], sizeof g.q[0]);
    g.dc[c] = dcs ? dc0[c] : 0;
  }
  cudaError_t e = launch_k(jpeg_idct_kernel, dim3((blocks + 255) / 256), dim3(256), 0, s, 0, (const int16_t*)coef,
                           (uint8_t*)planes, g, dcs, flag);
  if (e != cudaSuccess) return rc_of(e);
  return rc_of(launch_k(jpeg_rgb_kernel, dim3((g.W * g.H + 255) / 256), dim3(256), 0, s, 0, (const uint8_t*)planes,
                        (uint8_t*)rgb, g));
}
