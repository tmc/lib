#!/bin/sh
# Records the hot/cold harness: hotcold.cu built at -O3 for sm_121a with
# nvcc 13.0.88, as the cubin the device test patches and loads, and its
# nvdisasm -hex listing, from which the host finds each kernel's
# instruction under test and checks its timer placement. Nothing is
# launched.
set -e
cd "$(dirname "$0")"
NVCC=${NVCC:-/usr/local/cuda-13.0/bin/nvcc}
NVDISASM=${NVDISASM:-/usr/local/cuda-13.0/bin/nvdisasm}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
"$NVCC" -O3 -arch=sm_121a -cubin -lineinfo -o "$tmp/hotcold.cubin" hotcold.cu
od -An -v -tx1 "$tmp/hotcold.cubin" | tr -d ' \n' | fold -w 128 > hotcold.sm_121a.cubin.hex
echo >> hotcold.sm_121a.cubin.hex
"$NVDISASM" -hex -c "$tmp/hotcold.cubin" > hotcold.sm_121a.sass
"$NVCC" --version | tail -1 > tool-versions.txt
