#!/bin/sh
# Builds align.cubin.hex and align.sass from align.cu with CUDA 13.5.
# Run where nvcc and nvdisasm are on PATH, such as the GB10 host.
set -eu
cd "$(dirname "$0")"
: "${ARCH:=sm_121a}"
: "${NVCC:=nvcc}"
: "${NVDISASM:=nvdisasm}"
"$NVCC" -cubin -arch="$ARCH" -O3 -o align.cubin align.cu
xxd -p align.cubin | tr -d '\n' > align.cubin.hex
"$NVDISASM" -hex align.cubin > align.sass
rm align.cubin
echo "nvcc: $("$NVCC" --version | tail -2 | head -1)" > VERSIONS
