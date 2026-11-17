#!/bin/sh
# Regenerates the tcgen05.*.ptx and tcgen05.*.sass fixtures from tcgen05.cu.
# Run on a host with a CUDA 13 toolkit; set CUDA to its prefix:
#
#	CUDA=/usr/local/cuda-13.4 ./gen-tcgen05.sh
#
# The generated files are byte-exact toolchain output; do not edit them. The
# variants are:
#
#	tcgen05.cta1.sm100a	cta_group::1 f16 MMAs, A in shared and in tensor memory
#	tcgen05.cta2.sm100a	the same under cta_group::2 in a 2-CTA cluster
#	tcgen05.cta2.mxf4.sm100a	plus a scale copy and a scale_vec::2X NVFP4 MMA
#	tcgen05.cta2.mxf4.sm103a	plus a scale copy and a scale_vec::4X NVFP4 MMA
set -e
: "${CUDA:=/usr/local/cuda}"
BIN="$CUDA/bin"
SRC=$(cd "$(dirname "$0")" && pwd)

mkdir -p "$HOME/tmp"
BUILD=$(mktemp -d "$HOME/tmp/cudalowering-tcgen05.XXXXXX")
trap 'rm -rf "$BUILD"' EXIT HUP INT TERM

gen() {
	name=$1 arch=$2
	shift 2
	"$BIN/nvcc" -ptx -arch="$arch" "$@" "$SRC/tcgen05.cu" -o "$SRC/tcgen05.$name.$arch.ptx"
	"$BIN/ptxas" -arch="$arch" "$SRC/tcgen05.$name.$arch.ptx" -o "$BUILD/$name.$arch.cubin"
	"$BIN/nvdisasm" -c "$BUILD/$name.$arch.cubin" > "$SRC/tcgen05.$name.$arch.sass"
}
gen cta1 sm_100a -DCTA_GROUP=1
gen cta2 sm_100a -DCTA_GROUP=2
gen cta2.mxf4 sm_100a -DCTA_GROUP=2 -DBLOCK_SCALE=2
gen cta2.mxf4 sm_103a -DCTA_GROUP=2 -DBLOCK_SCALE=4

"$BIN/nvcc" --version | tail -2 > "$SRC/tcgen05.tool-version.txt"
