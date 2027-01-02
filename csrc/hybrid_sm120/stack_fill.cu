// SPDX-License-Identifier: Apache-2.0
//
// frt_hy_stack_fill: a tests' helper. Writes one 8-byte word over the next `kilobytes` of the host stack below the
// caller and returns, so that whatever a later call of this library leaves unset in a local -- the padding of a
// kernel's parameter structure -- holds that word. tests/test_ora_obs_batch.py fills it with the address of a device
// buffer before every launch of two captures (another buffer for each): a launch whose parameters carry host stack
// then differs between the captures in what looks like a device address, and GraphRebind.check reports it.
#include <alloca.h>
#include <cstddef>

extern "C" int frt_hy_stack_fill(unsigned long long word, int kilobytes) {
  if (kilobytes < 1 || kilobytes > 1024) return 1;
  const size_t n = (size_t)kilobytes * 128;
  volatile unsigned long long* p = (volatile unsigned long long*)alloca(n * 8);
  for (size_t i = 0; i < n; ++i) p[i] = word;
  return 0;
}
