#!/bin/sh
# Builds align.cubin.hex and align.sass from align.cu with CUDA 13.5.
# Run where nvcc and nvdisasm are on PATH, such as the GB10 host.
set -eu
cd "$(dirname "$0")"
nvcc -cubin -arch=sm_121a -O3 -o align.cubin align.cu
xxd -p align.cubin | tr -d '\n' > align.cubin.hex
nvdisasm -hex align.cubin > align.sass
rm align.cubin
echo "nvcc: $(nvcc --version | tail -2 | head -1)" > VERSIONS
