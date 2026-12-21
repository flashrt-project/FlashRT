#!/bin/bash
# Standalone build of libflashrt_hybrid_sm110.so (the csrc/hybrid_sm120 sources and these, for sm_110a: Jetson AGX
# Thor). The CMake target flashrt_hybrid_sm110 (-DGPU_ARCH=110 -DFLASHRT_ENABLE_HYBRID_SM110=ON) builds the same sources
# with the same flags.
#   CUTLASS_DIR   a CUTLASS v4.4.2 checkout (headers only; the fused-epilogue GEMMs), default third_party/cutlass
#   CUBLAS_ROOT   cuBLAS from a pip wheel (<site-packages>/nvidia/cu13) instead of the toolkit's
#   JOBS          compilers at a time (default: all cores)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-$here/../../flash_rt/libflashrt_hybrid_sm110.so}
objdir=${OBJDIR:-$here/../../build-hybrid-sm110}
nvcc=${NVCC:-$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)}
cutlass=${CUTLASS_DIR:-$here/../../third_party/cutlass}
jobs=${JOBS:-$(nproc)}
[ -f "$cutlass/include/cutlass/cutlass.h" ] || { echo "CUTLASS not found in $cutlass (git clone --branch v4.4.2 --depth 1 https://github.com/NVIDIA/cutlass, or CUTLASS_DIR)" >&2; exit 1; }
mkdir -p $objdir
shopt -s nullglob
inc=() lnk=(-lcublasLt)
if [[ -n ${CUBLAS_ROOT:-} ]]; then inc=(-I$CUBLAS_ROOT/include); lnk=(-L$CUBLAS_ROOT/lib -l:libcublasLt.so.13 -Xlinker -rpath=$CUBLAS_ROOT/lib); fi
hdrs=$(ls $here/../hybrid_sm120/*.h $here/../hybrid_sm120/*.cuh $here/*.h $here/*.cuh 2>/dev/null)
objs=() pids=()
for s in $here/../hybrid_sm120/*.cu $here/*.cu; do
  o=$objdir/$(basename $(dirname $s))_$(basename $s .cu).o
  objs+=($o)
  stale=0
  for h in $s $hdrs; do [[ $h -nt $o ]] && stale=1; done
  if [[ ! -f $o || $stale == 1 ]]; then
    # a CUTLASS source takes the toolkit's own headers (not a wheel's) next to CUTLASS's
    if grep -q '#include "cutlass/' $s; then finc=(-I$cutlass/include -I$cutlass/tools/util/include); else finc=("${inc[@]}"); fi
    $nvcc -std=c++17 -O3 ${NVCC_EXTRA:-} -gencode arch=compute_110a,code=sm_110a -Xcompiler -fPIC -I$here/.. "${finc[@]}" \
      -lineinfo --expt-relaxed-constexpr -c $s -o $o &
    pids+=($!)
    if (( ${#pids[@]} % jobs == 0 )); then for p in "${pids[@]}"; do wait $p; done; pids=(); fi
  fi
done
for p in "${pids[@]}"; do wait $p; done
$nvcc -shared -gencode arch=compute_110a,code=sm_110a -o $out "${objs[@]}" -lcudart "${lnk[@]}"
echo "built $out"
