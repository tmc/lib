#!/bin/sh
# Records the life-range witnesses for DefsUses: each .cu here compiled for
# each architecture and disassembled by nvdisasm with its live register
# counts, inside the CUDA image the mnemonic controls use (see
# ../mnemonics/gen.sh). defsuses.cu is recorded in wide mode instead, which
# marks each register an instruction reads or writes, with nvdisasm's
# basic-block control flow graph of its sm_121a build. mma.cu and bytes.cu are recorded
# in wide mode for sm_121a only. convert.cu is
# recorded in wide mode too, its sm_121a build again with -ftz=true, and so
# are f2i64.cu and tcgen05.cta1.sm_100a.ptx from ..,
# assembled for sm_100a. Nothing is launched. The .sass files are
# byte-exact nvdisasm output; do not edit them.
set -e
IMAGE=nvidia/cuda:13.5.0-devel-ubuntu24.04@sha256:d3fa71793540a2b76ab227ee00016e754da2758b7a51b49bc8a72543af5a8bc2
: "${PLATFORM:=linux/arm64}"
: "${ARCHS:=sm_90 sm_121a}"
SRC=$(cd "$(dirname "$0")" && pwd)
LOWERING=$(cd "$SRC/.." && pwd)
docker run --rm --platform "$PLATFORM" --network none --user "$(id -u):$(id -g)" \
	-v "$SRC:/m" -v "$LOWERING:/lowering:ro" -w /m -e ARCHS="$ARCHS" "$IMAGE" sh -ec '
for cu in *.cu; do
	for arch in $ARCHS; do
		# mma.cu uses block-scaled FP4 mma.sync, which sm_90 lacks.
		case "$cu" in mma.cu|bytes.cu) [ "$arch" = sm_121a ] || continue ;; esac
		nvcc -cubin -arch="$arch" -o "/tmp/k.cubin" "$cu"
		case $cu in
		convert.cu|f2i64.cu)
			nvdisasm -c --print-life-ranges --life-range-mode wide /tmp/k.cubin > "${cu%.cu}.$arch.wide.sass"
			if [ "$cu" = convert.cu ] && [ "$arch" = sm_121a ]; then
				nvcc -cubin -arch="$arch" -ftz=true -o /tmp/k.cubin "$cu"
				nvdisasm -c --print-life-ranges --life-range-mode wide /tmp/k.cubin > "${cu%.cu}.$arch.ftz.wide.sass"
			fi ;;
		mma.cu|bytes.cu)
			nvdisasm -c --print-life-ranges --life-range-mode wide /tmp/k.cubin > "${cu%.cu}.$arch.wide.sass" ;;
		defsuses.cu)
			nvdisasm -c --print-life-ranges --life-range-mode wide /tmp/k.cubin > "${cu%.cu}.$arch.wide.sass"
			if [ "$arch" = sm_121a ]; then
				nvdisasm -bbcfg -poff /tmp/k.cubin > "${cu%.cu}.$arch.bbcfg.dot"
			fi ;;
		*)
			nvdisasm -c --print-life-ranges --life-range-mode count /tmp/k.cubin > "${cu%.cu}.$arch.life.sass" ;;
		esac
	done
done
ptxas -arch=sm_100a -o /tmp/t.cubin /lowering/tcgen05.cta1.sm_100a.ptx
nvdisasm -c --print-life-ranges --life-range-mode wide /tmp/t.cubin > tcgen05.cta1.sm_100a.wide.sass
{
	echo "nvcc: $(nvcc --version | grep release)"
	echo "ptxas: $(ptxas --version | grep release)"
	echo "nvdisasm: $(nvdisasm --version | grep release)"
} > tool-versions.txt
'
echo "image $IMAGE $PLATFORM" >> "$SRC/tool-versions.txt"
