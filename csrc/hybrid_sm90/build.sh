#!/bin/bash
# Standalone build of libflashrt_hybrid_sm90.so (the csrc/hybrid_sm120 and csrc/hybrid_sm80 sources and these, for
# sm_90a). The CMake target flashrt_hybrid_sm90 (-DGPU_ARCH=90 -DFLASHRT_ENABLE_HYBRID_SM90=ON) builds the same sources
# with the same flags. JOBS=n compilers at a time (default: all cores).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-$here/../../flash_rt/libflashrt_hybrid_sm90.so}
objdir=${OBJDIR:-$here/../../build-hybrid-sm90}
nvcc=${NVCC:-$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)}
jobs=${JOBS:-$(nproc)}
mkdir -p $objdir
shopt -s nullglob
hdrs=$(ls $here/../hybrid_sm120/*.h $here/../hybrid_sm120/*.cuh $here/../hybrid_sm80/*.h $here/*.h $here/*.cuh 2>/dev/null)
objs=() n=0
for s in $here/../hybrid_sm120/*.cu $here/../hybrid_sm80/*.cu $here/*.cu; do
  o=$objdir/$(basename $(dirname $s))_$(basename $s .cu).o
  objs+=($o)
  stale=0
  for h in $s $hdrs; do [[ $h -nt $o ]] && stale=1; done
  if [[ ! -f $o || $stale == 1 ]]; then
    $nvcc -std=c++17 -O3 ${NVCC_EXTRA:-} -gencode arch=compute_90a,code=sm_90a -Xcompiler -fPIC -I$here/.. -lineinfo \
      --expt-relaxed-constexpr -c $s -o $o &
    n=$((n + 1))
    if (( n % jobs == 0 )); then wait; fi
  fi
done
wait
$nvcc -shared -gencode arch=compute_90a,code=sm_90a -o $out "${objs[@]}" -lcudart -lcublasLt
echo "built $out"
