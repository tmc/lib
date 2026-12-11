#!/bin/sh
# gen.sh regenerates elementwise.ptx from elementwise.cu.
# The fixture was produced by nvcc from CUDA 13.0 (V13.0.88) for sm_121;
# the PTX is our own kernels' compiler output.
set -e
cd "$(dirname "$0")"
: "${ARCH:=sm_121}"
"${NVCC:-nvcc}" -ptx -arch="$ARCH" -o elementwise.ptx elementwise.cu
