#!/bin/bash
# build-fa4.sh COMMIT CASE
#
# Compile-only: the FlashAttention-4 kernels of CASE (see fa4_compile.py) at
# COMMIT to PTX for sm_100a. Nothing is launched.
#
# Environment:
#	U     work root (required); $U/ptx is the PTXPARITY_UPSTREAM root
#	FA    flash-attention clone (default $U/src/fa)
#	PY    python of a venv with nvidia-cutlass-dsl[cu13]==4.9.0,
#	      quack-kernels==0.6.5, apache-tvm-ffi==0.1.16 and torch 2.15.0
#	      (default $U/venv/fa4/bin/python)
#
# Output: $U/ptx/fa4/<commit[:10]>/<case>/*.ptx and build.log.
set -euo pipefail
commit=$1 case=$2
U=${U:?set U to the work root; its ptx directory is the PTXPARITY_UPSTREAM root}
FA=${FA:-$U/src/fa}
PY=${PY:-$U/venv/fa4/bin/python}
here=$(cd "$(dirname "$0")" && pwd)
full=$(git -C "$FA" rev-parse "$commit^{commit}")
tree=$U/src/fa4-${full:0:10}
if [ ! -d "$tree/flash_attn/cute" ]; then
	mkdir -p "$tree"
	git -C "$FA" archive "$full" flash_attn/cute | tar -x -C "$tree"
	: >"$tree/flash_attn/__init__.py"
fi
out=$U/ptx/fa4/${full:0:10}/$case
rm -rf "$out"
mkdir -p "$out"
log=$out/build.log
{
	echo "commit $full"
	echo "case $case"
	"$PY" -c 'import importlib.metadata as m; print(" ".join(p+"=="+m.version(p) for p in ("nvidia-cutlass-dsl","quack-kernels","apache-tvm-ffi","torch")))'
} >"$log"
start=$(date +%s)
cd "$out"
PYTHONPATH=$tree "$PY" "$here/fa4_compile.py" "$case" "$out" >>"$log" 2>&1 || {
	echo "exit $?" >>"$log"
	exit 1
}
echo "seconds $(($(date +%s) - start))" >>"$log"
sha256sum ./*.ptx >>"$log"
