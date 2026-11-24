#!/bin/sh
# Records the mnemonic table's controls: probe.cu compiled to PTX by nvcc,
# assembled by ptxas and disassembled by nvdisasm, for each architecture,
# inside the pinned CUDA image below. Nothing is launched, so no GPU is
# needed; only docker.
#
#	go generate ./x/cudasass	# from nvidia/, or run this script directly
#
# The .ptx and .sass files are byte-exact toolkit output; do not edit them.
# tool-versions.txt records the image and the toolkit. After recording an
# architecture for the first time, add its spellings, as its .sass shows
# them, to the mnemonics table in ../../gridwait.go.
set -e
IMAGE=nvidia/cuda:13.5.0-devel-ubuntu24.04@sha256:d3fa71793540a2b76ab227ee00016e754da2758b7a51b49bc8a72543af5a8bc2
: "${PLATFORM:=linux/arm64}"
: "${ARCHS:=sm_90 sm_100a sm_103a sm_120a sm_121a}"
SRC=$(cd "$(dirname "$0")" && pwd)
docker run --rm --platform "$PLATFORM" --network none --user "$(id -u):$(id -g)" \
	-v "$SRC:/m" -w /m -e ARCHS="$ARCHS" "$IMAGE" sh -ec '
for arch in $ARCHS; do
	nvcc -ptx -arch="$arch" -o "$arch.ptx" probe.cu
	ptxas -arch="$arch" -o "/tmp/$arch.cubin" "$arch.ptx"
	nvdisasm -c "/tmp/$arch.cubin" > "$arch.sass"
done
{
	echo "nvcc: $(nvcc --version | grep release)"
	echo "ptxas: $(ptxas --version | grep release)"
	echo "nvdisasm: $(nvdisasm --version | grep release)"
} > tool-versions.txt
'
echo "image $IMAGE $PLATFORM" >> "$SRC/tool-versions.txt"
