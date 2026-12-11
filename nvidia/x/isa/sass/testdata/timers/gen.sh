#!/bin/sh
# Records the timer-placement witnesses for CheckTimers: hoist.cu compiled
# at -O3 for sm_121a with nvcc 13.0.88 and disassembled with encodings, so
# the control codes can be read. Nothing is launched. The .sass file is
# byte-exact nvdisasm output; do not edit it.
set -e
cd "$(dirname "$0")"
: "${ARCH:=sm_121a}"
NVCC=${NVCC:-${CUDA_HOME:-/usr/local/cuda}/bin/nvcc}
NVDISASM=${NVDISASM:-${CUDA_HOME:-/usr/local/cuda}/bin/nvdisasm}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
"$NVCC" -O3 -arch="$ARCH" -cubin -lineinfo -o "$tmp/hoist.cubin" hoist.cu
"$NVDISASM" -hex -c "$tmp/hoist.cubin" > "hoist.${ARCH}.sass"
