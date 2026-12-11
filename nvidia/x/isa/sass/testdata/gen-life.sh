#!/bin/sh
# Records lowering.sm121a.rr24.life.sass: the build gen.sh makes for
# lowering.sm90.rr24.life.sass (ptxas at --maxrregcount=24, nvdisasm with
# live register counts), for sm_121a, inside the pinned CUDA image the
# cudasass mnemonic controls use. Nothing is launched; only docker is needed.
# The listing is byte-exact nvdisasm output; do not edit it.
set -e
IMAGE=nvidia/cuda:13.5.0-devel-ubuntu24.04@sha256:d3fa71793540a2b76ab227ee00016e754da2758b7a51b49bc8a72543af5a8bc2
case "$(uname -m)" in
	x86_64|amd64) default_platform=linux/amd64 ;;
	*) default_platform=linux/arm64 ;;
esac
: "${PLATFORM:=$default_platform}"
: "${ARCH:=sm_121a}"
ARCH_STEM=$(printf '%s' "$ARCH" | tr -d '_')
SRC=$(cd "$(dirname "$0")" && pwd)
docker run --rm --platform "$PLATFORM" --network none --user "$(id -u):$(id -g)" \
	-e ARCH="$ARCH" -e ARCH_STEM="$ARCH_STEM" -v "$SRC:/m" -w /m "$IMAGE" sh -ec '
nvcc -lineinfo -ptx -arch="$ARCH" -o /tmp/lowering.ptx lowering.cu
ptxas -arch="$ARCH" -lineinfo --maxrregcount=24 -o /tmp/rr24.cubin /tmp/lowering.ptx
nvdisasm -c --print-life-ranges --life-range-mode count /tmp/rr24.cubin > "lowering.${ARCH_STEM}.rr24.life.sass"
{
	echo "nvcc: $(nvcc --version | grep release)"
	echo "ptxas: $(ptxas --version | grep release)"
	echo "nvdisasm: $(nvdisasm --version | grep release)"
} > "lowering.${ARCH_STEM}.rr24.life.tool-version.txt"
'
echo "image $IMAGE $PLATFORM" >> "$SRC/lowering.${ARCH_STEM}.rr24.life.tool-version.txt"
