#!/bin/bash
# Standalone build of libflashrt_hybrid_sm120.so for kernel development. The CMake target flashrt_hybrid_sm120
# (-DGPU_ARCH=120 -DFLASHRT_ENABLE_HYBRID_SM120=ON) builds the same sources with the same flags.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-$here/../../flash_rt/libflashrt_hybrid_sm120.so}
srcs=$(ls $here/*.cu)
objdir=${OBJDIR:-$here/../../build-hybrid}
nvcc=${NVCC:-$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)}
mkdir -p $objdir
# optional cuBLAS from a pip wheel (nvidia-cublas-cu12) when the toolkit has no cuBLAS headers
inc=() lnk=(-lcublasLt)
if [[ -n ${CUBLAS_ROOT:-} ]]; then inc=(-I$CUBLAS_ROOT/include); lnk=(-L$CUBLAS_ROOT/lib -l:libcublasLt.so.12 -Xlinker -rpath=$CUBLAS_ROOT/lib); fi
objs=()
for s in $srcs; do
  o=$objdir/$(basename $s .cu).o
  if [[ ! -f $o || $s -nt $o || $here/common.cuh -nt $o || $here/hybrid_sm120.h -nt $o ]]; then
    $nvcc -std=c++17 -O3 ${NVCC_EXTRA:-} -gencode arch=compute_120a,code=sm_120a -Xcompiler -fPIC -I$here/.. "${inc[@]}" -lineinfo \
      --expt-relaxed-constexpr -c $s -o $o &
  fi
  objs+=($o)
done
wait
$nvcc -shared -gencode arch=compute_120a,code=sm_120a -o $out "${objs[@]}" -lcudart "${lnk[@]}"
echo "built $out"
