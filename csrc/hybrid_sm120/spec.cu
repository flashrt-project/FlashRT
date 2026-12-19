// SPDX-License-Identifier: Apache-2.0
//
// Acceptance of one greedy speculative cycle (verification rows [anchor, d1 .. d_{B-1}]) in one launch: the counters
// and buffers the cycle hands to the drafter and to the host, which the PyTorch form updated in some 30 small ops.
//   n        leading drafts equal to the target's argmax of their row; a stop token among the accepted drafts ends
//            the acceptance after it (it is committed, nothing past it)
//   emitted  drafts[0 .. n-1], then the bonus argmax[n] (B entries, the tail repeats the bonus)
//   out[count + i] = emitted[i] (index clamped to the buffer), count += n + 1, done |= a stop among emitted[0 .. n]
//   n_commit = n + 1; old_len = kv_len; kv_len += n + 1; pos += n + 1; anchor = bonus; anchor_pos = kv_len
//   stat = [n + 1, done, emitted]
#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/hybrid_sm120.h"
#include "hybrid_sm120/launch.cuh"

namespace frt_hybrid {
namespace {

struct SpecAccept {
  const int* argmax;          // [B]
  const long long* drafts;    // [B - 1]
  const long long* stop;      // [nstop]
  int nstop;
  long long* out;
  long long out_len;
  long long* count;
  bool* done;
  int* n_commit;
  long long* old_len;
  int* kv_len;
  int* pos;
  long long* anchor;
  long long* anchor_pos;
  long long* stat;            // [2 + B]
  int B;
};

__device__ __forceinline__ bool is_stop(const SpecAccept& p, long long t) {
  for (int j = 0; j < p.nstop; ++j)
    if (p.stop[j] == t) return true;
  return false;
}

__global__ void __launch_bounds__(32) spec_accept_kernel(const __grid_constant__ SpecAccept p) {
  pdl_wait();
  if (threadIdx.x != 0) return;
  const int B = p.B;
  int n = 0;
  for (int i = 0; i < B - 1; ++i) {
    if (i > 0 && is_stop(p, p.drafts[i - 1])) break;
    if (p.drafts[i] != (long long)p.argmax[i]) break;
    ++n;
  }
  const long long bonus = p.argmax[n];
  const long long count = *p.count;
  bool hit = false;
  for (int i = 0; i < B; ++i) {
    const long long e = i < n ? p.drafts[i] : bonus;
    const long long idx = count + i < p.out_len - 1 ? count + i : p.out_len - 1;
    p.out[idx] = e;
    p.stat[2 + i] = e;
    if (i <= n && is_stop(p, e)) hit = true;
  }
  const bool done = *p.done || hit;
  *p.done = done;
  *p.count = count + n + 1;
  *p.n_commit = n + 1;
  const int len = *p.kv_len;
  *p.old_len = len;
  *p.kv_len = len + n + 1;
  *p.pos = *p.pos + n + 1;
  *p.anchor = bonus;
  *p.anchor_pos = len + n + 1;
  p.stat[0] = n + 1;
  p.stat[1] = done ? 1 : 0;
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

extern "C" {

int frt_hy_spec_accept(const int* argmax, const long long* drafts, const long long* stop, int nstop, long long* out,
                       long long out_len, long long* count, void* done, int* n_commit, long long* old_len,
                       int* kv_len, int* pos, long long* anchor, long long* anchor_pos, long long* stat, int B,
                       cudaStream_t s, int pdl) {
  if (B < 2 || B > 64 || nstop < 1 || out_len < 1) return 1;
  SpecAccept p{argmax, drafts, stop, nstop, out, out_len, count, (bool*)done, n_commit, old_len, kv_len, pos,
               anchor, anchor_pos, stat, B};
  return rc_of(launch_k(spec_accept_kernel, dim3(1), dim3(32), 0, s, pdl, p));
}

}  // extern "C"
