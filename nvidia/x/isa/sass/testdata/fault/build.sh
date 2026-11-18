#!/bin/sh
# Builds fault.cubin.hex and fault.sass from fault.cu with CUDA 13.5.
# Run where nvcc and nvdisasm are on PATH, such as the GB10 host.
set -eu
cd "$(dirname "$0")"
nvcc -cubin -arch=sm_121a -O3 -o fault.cubin fault.cu
xxd -p fault.cubin | tr -d '\n' > fault.cubin.hex
nvdisasm -hex fault.cubin > fault.sass
rm fault.cubin
echo "nvcc: $(nvcc --version | tail -2 | head -1)" > VERSIONS
