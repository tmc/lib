#!/bin/sh
# Regenerates the .ptx and .sass fixtures in this directory from the .cu
# sources. Run on a host with CUDA installed; set CUDA to its prefix:
#
#	CUDA=/usr/local/cuda-13.0 ./gen.sh
#
# The generated files are byte-exact toolchain output. Do not edit them by hand:
# a fixture edited to agree with the comparison proves nothing about what ptxas
# actually did. Each variant exists to expose one lowering decision:
#
#	lowering.sm90.sass		 default ptxas; the PTX and the SASS agree
#	lowering.sm90.rr24.sass	 register budget cut until ptxas spills
#	lowering.sm90.rr24.life.sass	 the same build with live register counts
#	lowering.sm90.demangled.sass	 the same SASS with C++ names decoded
#	lowering.sm121a.sass	 the same kernels for Blackwell, where ptxas
#				 pads the double-precision pipe with NOPs
#	other.sm90.sass		 a different module, matching no kernel here
#
# gen-life.sh records lowering.sm121a.rr24.life.sass, the rr24 life-range
# build for sm_121a, in a pinned CUDA 13.5 container.
set -e
: "${CUDA:=${CUDA_HOME:-/usr/local/cuda}}"
: "${ARCH:=sm_121a}"
ARCH_STEM=$(printf '%s' "$ARCH" | tr -d '_')
BIN="$CUDA/bin"
LLVM_BIN="${LLVM_BIN:-/usr/bin}"
SRC=$(cd "$(dirname "$0")" && pwd)

BUILD=$(mktemp -d "${TMPDIR:-/tmp}/cudalowering-fixtures.XXXXXX")
trap 'rm -rf "$BUILD"' EXIT HUP INT TERM
mkdir -p "$BUILD"
cp "$SRC"/*.cu "$BUILD"
cd "$BUILD"

"$BIN/nvcc" -lineinfo -ptx -arch=sm_90 lowering.cu -o "$SRC/lowering.sm90.ptx"
"$BIN/ptxas" -arch=sm_90 -lineinfo "$SRC/lowering.sm90.ptx" -o lowering.cubin
"$BIN/nvdisasm" -c lowering.cubin > "$SRC/lowering.sm90.sass"
"$BIN/cu++filt" < "$SRC/lowering.sm90.sass" > "$SRC/lowering.sm90.demangled.sass"

"$BIN/ptxas" -arch=sm_90 -lineinfo --maxrregcount=24 "$SRC/lowering.sm90.ptx" -o rr24.cubin
"$BIN/nvdisasm" -c rr24.cubin > "$SRC/lowering.sm90.rr24.sass"
"$BIN/nvdisasm" -c --print-life-ranges --life-range-mode count rr24.cubin \
	> "$SRC/lowering.sm90.rr24.life.sass"

"$BIN/nvcc" -lineinfo -ptx -arch="$ARCH" lowering.cu -o "$SRC/lowering.${ARCH_STEM}.ptx"
"$BIN/ptxas" -arch="$ARCH" -lineinfo "$SRC/lowering.${ARCH_STEM}.ptx" -o "lowering.${ARCH_STEM}.cubin"
"$BIN/nvdisasm" -c "lowering.${ARCH_STEM}.cubin" > "$SRC/lowering.${ARCH_STEM}.sass"

"$BIN/nvcc" -lineinfo -ptx -arch=sm_90 other.cu -o "$SRC/other.sm90.ptx"
"$BIN/ptxas" -arch=sm_90 -lineinfo "$SRC/other.sm90.ptx" -o other.cubin
"$BIN/nvdisasm" -c other.cubin > "$SRC/other.sm90.sass"

"$BIN/nvcc" --version | tail -2

# Address-space inference pair. llc lowers the before/after LLVM IR to PTX;
# ptxas and nvdisasm produce the matching machine-code evidence. Keep the
# compiler versions with the generated pair so SASS spellings are attributable.
{
	"$LLVM_BIN/llc" --version | head -1
	"$BIN/ptxas" --version | head -1
	"$BIN/nvdisasm" --version | head -1
} > "$SRC/addrspace.tool-versions.txt"
for variant in addrspace_shared addrspace_shared_inferred; do
	"$LLVM_BIN/llc" -march=nvptx64 -mcpu=sm_90 "$SRC/$variant.ll" -o "$SRC/$variant.sm90.ptx"
	"$BIN/ptxas" -arch=sm_90 -lineinfo "$SRC/$variant.sm90.ptx" -o "$BUILD/$variant.sm90.cubin"
	"$BIN/nvdisasm" -c "$BUILD/$variant.sm90.cubin" > "$SRC/$variant.sm90.sass"
done
