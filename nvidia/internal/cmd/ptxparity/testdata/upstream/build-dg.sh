#!/bin/bash
# build-dg.sh ROW SIDE COMMIT DRIVER ARCH [CUDA]
# Compile-only: a DeepGEMM JIT-style driver at COMMIT to PTX for ARCH (90a or 100a).
# Row 51: build-dg.sh 51 {bug 09e7d8e7edfb,fix 566bf2931fb6} dg_hc_sm{90a,100a}.cu {90a,100a}
# U is the work root (required); SRC holds clones: deepgemm (DeepGEMM) and cutlass-f3fde583 (CUTLASS at f3fde583).
set -euo pipefail
row=$1 side=$2 commit=$3 drv=$4 arch=$5 cuda=${6:-/usr/local/cuda-13.2}
U=${U:?set U to the work root; its ptx directory is the PTXPARITY_UPSTREAM root}
SRC=${SRC:-$U/src}
here=$(cd "$(dirname "$0")" && pwd)
W=$SRC/trees/dg-$commit
if [ ! -d "$W" ]; then
  git -C $SRC/deepgemm worktree add -q --detach "$W" "$commit"
fi
out=$U/ptx/deepgemm/$row/$side; mkdir -p "$out"
log=$out/build-sm$arch.log
{ echo "commit $(git -C $W rev-parse HEAD)"; echo "driver $drv"; echo "nvcc $($cuda/bin/nvcc --version | tail -2 | head -1)"; } > $log
start=$(date +%s)
/usr/bin/time -v $cuda/bin/nvcc --ptx -o $out/sm$arch.ptx \
  -gencode arch=compute_$arch,code=sm_$arch \
  -O3 -std=c++20 --expt-relaxed-constexpr --expt-extended-lambda \
  -I$W/deep_gemm/include -I$SRC/cutlass-f3fde583/include \
  $here/drivers/$drv >>$log 2>&1
echo "seconds $(( $(date +%s) - start ))" >> $log
sha256sum $out/sm$arch.ptx >> $log
