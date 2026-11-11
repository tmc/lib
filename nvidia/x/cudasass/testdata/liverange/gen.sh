#!/bin/sh
# Records the life-range witnesses for DefsUses: each .cu here compiled for
# each architecture and disassembled by nvdisasm with its live register
# counts, inside the CUDA image the mnemonic controls use (see
# ../mnemonics/gen.sh). Nothing is launched. The .sass files are byte-exact
# nvdisasm output; do not edit them.
set -e
IMAGE=nvidia/cuda:13.5.0-devel-ubuntu24.04@sha256:d3fa71793540a2b76ab227ee00016e754da2758b7a51b49bc8a72543af5a8bc2
: "${PLATFORM:=linux/arm64}"
: "${ARCHS:=sm_90 sm_121a}"
SRC=$(cd "$(dirname "$0")" && pwd)
docker run --rm --platform "$PLATFORM" --network none --user "$(id -u):$(id -g)" \
	-v "$SRC:/m" -w /m -e ARCHS="$ARCHS" "$IMAGE" sh -ec '
for cu in *.cu; do
	for arch in $ARCHS; do
		nvcc -cubin -arch="$arch" -o "/tmp/k.cubin" "$cu"
		nvdisasm -c --print-life-ranges --life-range-mode count /tmp/k.cubin > "${cu%.cu}.$arch.life.sass"
	done
done
{
	echo "nvcc: $(nvcc --version | grep release)"
	echo "nvdisasm: $(nvdisasm --version | grep release)"
} > tool-versions.txt
'
echo "image $IMAGE $PLATFORM" >> "$SRC/tool-versions.txt"
