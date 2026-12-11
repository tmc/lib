#!/bin/sh
# Records the hierarchy controls: control.cu compiled for sm_121a and
# sm_100a by nvcc inside the pinned CUDA image below, as a CUBIN (hex) and
# its SASS. Nothing is launched, so no GPU is needed; only docker.
#
#	sh x/cudaoccupancy/testdata/hierarchy/gen.sh	# from nvidia/
#
# The outputs are toolkit output; do not edit them.
set -e
IMAGE=nvidia/cuda:13.5.0-devel-ubuntu24.04@sha256:d3fa71793540a2b76ab227ee00016e754da2758b7a51b49bc8a72543af5a8bc2
case "$(uname -m)" in
	x86_64|amd64) default_platform=linux/amd64 ;;
	*) default_platform=linux/arm64 ;;
esac
: "${PLATFORM:=$default_platform}"
: "${ARCHS:=sm_121a sm_100a}"
DIR=$(cd "$(dirname "$0")" && pwd)
docker run --rm --platform "$PLATFORM" --network none --user "$(id -u):$(id -g)" \
	-e PATH=/usr/local/cuda/bin:/usr/bin:/bin -e HOME=/tmp -e TMPDIR=/tmp -e ARCHS="$ARCHS" \
	-v "$DIR:/m" -w /m "$IMAGE" sh -ec '
for arch in $ARCHS; do
	nvcc -cubin -O3 -arch="$arch" -o "/tmp/control.$arch.cubin" control.cu
	od -An -v -tx1 "/tmp/control.$arch.cubin" | tr -d " \n" > "control.$arch.cubin.hex"
	cuobjdump -sass "/tmp/control.$arch.cubin" > "control.$arch.sass"
done
nvcc --version | grep release > toolkit.txt'
echo "image $IMAGE $PLATFORM" >> "$DIR/toolkit.txt"
