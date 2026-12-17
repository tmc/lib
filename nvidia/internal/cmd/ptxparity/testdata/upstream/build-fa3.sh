#!/bin/bash
# build-fa3.sh ROW SIDE COMMIT TU [CUDA]
# Compile-only: one FA3 translation unit at COMMIT to PTX for sm_90a.
# Row 15: build-fa3.sh 15 bug fc6bed978518 instantiations/flash_fwd_hdim128_bf16_sm90.cu
#         build-fa3.sh 15 fix aae6770da7df instantiations/flash_fwd_hdim128_bf16_sm90.cu
# U is the work root (required); SRC holds clones: fa (flash-attention) and cutlass-71275920 (CUTLASS at 71275920).
# The TU argument is a path under hopper/ or "driver:<file>" for a file in drivers/.
set -euo pipefail
row=$1 side=$2 commit=$3 src=$4 cuda=${5:-/usr/local/cuda-13.2}
U=${U:?set U to the work root; its ptx directory is the PTXPARITY_UPSTREAM root}
SRC=${SRC:-$U/src}
here=$(cd "$(dirname "$0")" && pwd)
W=$SRC/trees/fa-$commit
if [ ! -d "$W" ]; then
  git -C $SRC/fa worktree add -q --detach "$W" "$commit"
fi
out=$U/ptx/fa3/$row/$side; mkdir -p "$out"
case $src in
driver:*) in=$here/drivers/${src#driver:} ;;
*) in=$W/hopper/$src ;;
esac
log=$out/build.log
{
echo "commit $(git -C $W rev-parse HEAD)"; echo "src $src"; echo "nvcc $($cuda/bin/nvcc --version | tail -2 | head -1)"
} > $log
start=$(date +%s)
/usr/bin/time -v $cuda/bin/nvcc --ptx -o $out/sm90a.ptx \
  -gencode arch=compute_90a,code=sm_90a \
  -O3 -std=c++17 --use_fast_math -lineinfo --expt-relaxed-constexpr \
  -DCUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED -DCUTLASS_ENABLE_GDC_FOR_SM90 -DCUTLASS_DEBUG_TRACE_LEVEL=0 -DNDEBUG \
  -I$W/hopper -I$SRC/cutlass-71275920/include -I$SRC/cutlass-71275920/tools/util/include \
  "$in" >>$log 2>&1
echo "seconds $(( $(date +%s) - start ))" >> $log
sha256sum $out/sm90a.ptx >> $log
