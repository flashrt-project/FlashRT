#!/bin/bash
# Standalone build of libflashrt_hybrid_sm80.so (the csrc/hybrid_sm120 sources and these, for sm_80). The CMake target
# flashrt_hybrid_sm80 (-DGPU_ARCH=80 -DFLASHRT_ENABLE_HYBRID_SM80=ON) builds the same sources with the same flags.
# JOBS=n compilers at a time (default: all cores).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-$here/../../flash_rt/libflashrt_hybrid_sm80.so}
objdir=${OBJDIR:-$here/../../build-hybrid-sm80}
nvcc=${NVCC:-$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)}
jobs=${JOBS:-$(nproc)}
mkdir -p $objdir
hdrs=$(ls $here/../hybrid_sm120/*.h $here/../hybrid_sm120/*.cuh $here/*.h)
objs=() n=0
for s in $here/../hybrid_sm120/*.cu $here/*.cu; do
  o=$objdir/$(basename $(dirname $s))_$(basename $s .cu).o
  objs+=($o)
  stale=0
  for h in $s $hdrs; do [[ $h -nt $o ]] && stale=1; done
  if [[ ! -f $o || $stale == 1 ]]; then
    $nvcc -std=c++17 -O3 ${NVCC_EXTRA:-} -gencode arch=compute_80,code=sm_80 -Xcompiler -fPIC -I$here/.. -lineinfo \
      --expt-relaxed-constexpr -c $s -o $o &
    n=$((n + 1))
    if (( n % jobs == 0 )); then wait; fi
  fi
done
wait
$nvcc -shared -gencode arch=compute_80,code=sm_80 -o $out "${objs[@]}" -lcudart -lcublasLt
echo "built $out"
