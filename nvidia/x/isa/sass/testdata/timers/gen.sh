#!/bin/sh
# Records the timer-placement witnesses for CheckTimers: hoist.cu compiled
# at -O3 for sm_121a with nvcc 13.0.88 and disassembled with encodings, so
# the control codes can be read. Nothing is launched. The .sass file is
# byte-exact nvdisasm output; do not edit it.
set -e
cd "$(dirname "$0")"
NVCC=${NVCC:-/usr/local/cuda-13.0/bin/nvcc}
NVDISASM=${NVDISASM:-/usr/local/cuda-13.0/bin/nvdisasm}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
"$NVCC" -O3 -arch=sm_121a -cubin -lineinfo -o "$tmp/hoist.cubin" hoist.cu
"$NVDISASM" -hex -c "$tmp/hoist.cubin" > hoist.sm_121a.sass
