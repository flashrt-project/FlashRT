#!/bin/bash
# Standalone build of libflashrt_hybrid_sm120.so (development; the CMake target builds the same sources).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-$here/../../flash_rt/libflashrt_hybrid_sm120.so}
srcs=$(ls $here/*.cu)
objdir=${OBJDIR:-$here/../../build-hybrid}
mkdir -p $objdir
objs=()
for s in $srcs; do
  o=$objdir/$(basename $s .cu).o
  if [[ ! -f $o || $s -nt $o || $here/common.cuh -nt $o || $here/hybrid_sm120.h -nt $o ]]; then
    /usr/local/cuda/bin/nvcc -std=c++17 -O3 ${NVCC_EXTRA:-} -gencode arch=compute_120a,code=sm_120a -Xcompiler -fPIC -I$here/.. -lineinfo \
      --expt-relaxed-constexpr -c $s -o $o &
  fi
  objs+=($o)
done
wait
/usr/local/cuda/bin/nvcc -shared -gencode arch=compute_120a,code=sm_120a -o $out "${objs[@]}" -lcudart -lcublasLt
echo "built $out"
