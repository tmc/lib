#!/bin/sh
# Records the mnemonic table's controls: probe.cu compiled for each
# architecture, disassembled by nvdisasm. Compiling needs CUDA on Linux,
# not a GPU. Set CUDA to the toolkit prefix:
#
#	CUDA=/usr/local/cuda-13.5 ./gen.sh
#
# The .sass files are byte-exact nvdisasm output; do not edit them. After
# recording, add each architecture's spellings, as the listing shows them,
# to the mnemonics table in ../../gridwait.go, add testdata/mnemonics/*.sass
# to sassSeeds and tool-versions.txt to the exclusions in
# ../../parse_fuzz_test.go, and run go test -run 'TestMnemonic|Seed'.
set -e
: "${CUDA:=/usr/local/cuda}"
: "${ARCHS:=sm_90 sm_100a sm_120a sm_121a}"
SRC=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$HOME/tmp"
BUILD=$(mktemp -d "$HOME/tmp/cudasass-mnemonics.XXXXXX")
trap 'rm -rf "$BUILD"' EXIT HUP INT TERM
for arch in $ARCHS; do
	"$CUDA/bin/nvcc" -cubin -arch="$arch" -o "$BUILD/probe.$arch.cubin" "$SRC/probe.cu"
	"$CUDA/bin/nvdisasm" -c "$BUILD/probe.$arch.cubin" > "$SRC/probe.$arch.sass"
done
{
	"$CUDA/bin/nvcc" --version | tail -2
	"$CUDA/bin/nvdisasm" --version | tail -1
} > "$SRC/tool-versions.txt"
