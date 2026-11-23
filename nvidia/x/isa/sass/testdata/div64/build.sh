#!/bin/sh
# Builds div64.cubin.hex and div64.sass from div64.cu with CUDA 13.5.
# Run where nvcc and nvdisasm are on PATH, such as the GB10 host.
set -eu
cd "$(dirname "$0")"
nvcc -cubin -arch=sm_121a -O3 -o div64.cubin div64.cu
xxd -p div64.cubin | tr -d '\n' > div64.cubin.hex
nvdisasm -hex div64.cubin > div64.sass
rm div64.cubin
echo "nvcc: $(nvcc --version | tail -2 | head -1)" > VERSIONS
