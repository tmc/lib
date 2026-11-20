#!/bin/sh
# gen.sh rebuilds ds4_v41_ops.sm_121a.cubin.hex from the ds4-min kernel
# source, on a host with CUDA 13.5. The cubin holds ds4_v41_quantize, whose
# long arithmetic chains made the parameter slice of alignChecks exponential.
set -eu
cd "$(dirname "$0")"
SRC=../../../../../../examples/ds4-min/cuda_v41_ops.cu
BIN=${CUDA_HOME:-/usr/local/cuda-13.5}/bin
BUILD=$(mktemp -d)
trap 'rm -rf "$BUILD"' EXIT
"$BIN/nvcc" -cubin -arch=sm_121a -O3 -std=c++17 -I"$(dirname "$SRC")" "$SRC" -o "$BUILD/ops.cubin"
xxd -p -c 32 "$BUILD/ops.cubin" > ds4_v41_ops.sm_121a.cubin.hex
"$BIN/nvcc" --version | tail -2 > ds4_v41_ops.tool-version.txt
