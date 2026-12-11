#!/bin/sh
# Builds div64.cubin.hex and div64.sass from div64.cu with CUDA 13.5.
# Run where nvcc and nvdisasm are on PATH, such as the GB10 host.
set -eu
cd "$(dirname "$0")"
: "${ARCH:=sm_121a}"
: "${NVCC:=nvcc}"
: "${NVDISASM:=nvdisasm}"
"$NVCC" -cubin -arch="$ARCH" -O3 -o div64.cubin div64.cu
xxd -p div64.cubin | tr -d '\n' > div64.cubin.hex
"$NVDISASM" -hex div64.cubin > div64.sass
rm div64.cubin
echo "nvcc: $("$NVCC" --version | tail -2 | head -1)" > VERSIONS
