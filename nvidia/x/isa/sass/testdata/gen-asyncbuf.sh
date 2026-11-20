#!/bin/sh
# Regenerates asyncbuf.sm121a.cubin.hex and asyncbuf.sm121a.sass from
# asyncbuf.cu. Run on a host with a CUDA 13 toolkit; set CUDA to its prefix:
#
#	CUDA=/usr/local/cuda-13.5 ./gen-asyncbuf.sh
#
# The generated files are byte-exact toolchain output; do not edit them.
set -e
: "${CUDA:=/usr/local/cuda}"
BIN="$CUDA/bin"
SRC=$(cd "$(dirname "$0")" && pwd)

mkdir -p "$HOME/tmp"
BUILD=$(mktemp -d "$HOME/tmp/cudalowering-asyncbuf.XXXXXX")
trap 'rm -rf "$BUILD"' EXIT HUP INT TERM

"$BIN/nvcc" -cubin -arch=sm_121a -O3 "$SRC/asyncbuf.cu" -o "$BUILD/asyncbuf.cubin"
od -An -v -tx1 "$BUILD/asyncbuf.cubin" | tr -d ' \n' | fold -w 128 > "$SRC/asyncbuf.sm121a.cubin.hex"
echo >> "$SRC/asyncbuf.sm121a.cubin.hex"
"$BIN/nvdisasm" -c "$BUILD/asyncbuf.cubin" > "$SRC/asyncbuf.sm121a.sass"
"$BIN/nvcc" --version | tail -2 > "$SRC/asyncbuf.tool-version.txt"
