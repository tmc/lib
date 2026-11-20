#!/bin/sh
# Regenerates plant.sm_121a.cubin.hex and plant.sm_121a.sass from plant.cu.
# Run on a host with a CUDA 13 toolkit; set CUDA to its prefix:
#
#	CUDA=/usr/local/cuda-13.5 ./gen.sh
#
# The generated files are byte-exact toolchain output; do not edit them.
set -e
: "${CUDA:=/usr/local/cuda}"
BIN="$CUDA/bin"
SRC=$(cd "$(dirname "$0")" && pwd)

BUILD=$(mktemp -d "${TMPDIR:-/tmp}/cudavet-plant.XXXXXX")
trap 'rm -rf "$BUILD"' EXIT HUP INT TERM

# plant.cu also contains the three publication ordering controls.
"$BIN/nvcc" -cubin -arch=sm_121a -O3 "$SRC/plant.cu" -o "$BUILD/plant.cubin"
od -An -v -tx1 "$BUILD/plant.cubin" | tr -d ' \n' | fold -w 128 > "$SRC/plant.sm_121a.cubin.hex"
echo >> "$SRC/plant.sm_121a.cubin.hex"
"$BIN/nvdisasm" -hex -c "$BUILD/plant.cubin" > "$SRC/plant.sm_121a.sass"
"$BIN/nvcc" --version | tail -2 > "$SRC/plant.tool-version.txt"
