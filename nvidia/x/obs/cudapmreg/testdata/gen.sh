#!/bin/sh
# gen.sh rebuilds pmprobe.cubin.hex from pmprobe.ptx with ptxas from CUDA 13.0,
# the toolkit matching the GB10 host's 580 driver. Run from the package
# directory: go generate. PTXAS overrides the ptxas path.
set -e
ptxas=${PTXAS:-/usr/local/cuda-13.0/bin/ptxas}
tmp=$(mktemp -d "${TMPDIR:-.}/pmprobe.XXXX")
trap 'rm -rf "$tmp"' EXIT
"$ptxas" -arch=sm_121a -o "$tmp/pmprobe.cubin" testdata/pmprobe.ptx
od -An -v -tx1 "$tmp/pmprobe.cubin" | tr -d ' \n' | fold -w 64 > testdata/pmprobe.cubin.hex
echo >> testdata/pmprobe.cubin.hex
"$ptxas" --version | tail -1 > testdata/pmprobe.cubin.toolkit
