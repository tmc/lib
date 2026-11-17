#!/bin/sh
# Records testdata/census: the kernels of compile_test.go compiled by a real
# nvcc, ptxas and nvdisasm through cudacompilecheck's Toolchain, inside the
# pinned CUDA image below, whose nvcc (13.0.88) is a GB300 host's. It then
# compiles them with the image's NVRTC for sm_103a (TestNVRTC). Nothing is
# launched, so no GPU is needed; only docker and Go.
#
#	sh x/nn/moe/mxfp8gemm/testdata/gen.sh	# from nvidia/
#
# Rerun it after changing mxfp8gemm.cu or the configurations. The census
# entries are byte-exact toolkit output; do not edit them.
set -e
IMAGE=nvidia/cuda:13.0.1-devel-ubuntu24.04@sha256:7d2f6a8c2071d911524f95061a0db363e24d27aa51ec831fcccf9e76eb72bc92
: "${PLATFORM:=linux/arm64}"
PKG=$(cd "$(dirname "$0")/.." && pwd)
BIN=$(mktemp -d "$PKG/testdata/.bin.XXXX") # under $PKG, which docker can mount
trap 'rm -rf "$BIN"' EXIT
GOOS=linux GOARCH="${PLATFORM#linux/}" CGO_ENABLED=0 go test -C "$PKG" -c -o "$BIN/mxfp8gemm.test" .
docker run --rm --platform "$PLATFORM" --network none --user "$(id -u):$(id -g)" \
	-e PATH=/usr/local/cuda/bin:/usr/bin:/bin -e HOME=/tmp -e TMPDIR=/tmp \
	-v "$PKG:/m" -v "$BIN:/t:ro" -w /m "$IMAGE" \
	/t/mxfp8gemm.test -test.run '^(TestRecordCensus|TestNVRTC)$' -test.v -record
echo "image $IMAGE $PLATFORM" > "$PKG/testdata/census/image.txt"
