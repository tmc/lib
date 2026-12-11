#!/bin/sh
# Builds fault.cubin.hex and fault.sass from fault.cu with CUDA 13.5.
# Run where nvcc and nvdisasm are on PATH, such as the GB10 host.
set -eu
cd "$(dirname "$0")"
: "${ARCH:=sm_121a}"
: "${NVCC:=nvcc}"
: "${NVDISASM:=nvdisasm}"
"$NVCC" -cubin -arch="$ARCH" -O3 -o fault.cubin fault.cu
xxd -p fault.cubin | tr -d '\n' > fault.cubin.hex
"$NVDISASM" -hex fault.cubin > fault.sass
rm fault.cubin
echo "nvcc: $("$NVCC" --version | tail -2 | head -1)" > VERSIONS
