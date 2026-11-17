#!/bin/sh
# Records testdata/mtp_census.json: the MTP attention budget TUs of
# attention_mtp_budget_test.go compiled by a real nvcc, ptxas and
# nvdisasm, through cudacompilecheck's Toolchain, inside the pinned CUDA
# image below. Nothing is launched, so no GPU is needed; only docker and
# Go. Rerun it when the emitted MTP source changes.
#
#	sh x/egraph/cudalower/testdata/mtp_census_gen.sh	# from nvidia/
#
# The census keeps each kernel's ptxas -v report and a digest of its SASS.
# Set SASS_DIR to a directory to also write the SASS text there.
# Do not edit the census by hand.
set -e
IMAGE=nvidia/cuda:13.5.0-devel-ubuntu24.04@sha256:d3fa71793540a2b76ab227ee00016e754da2758b7a51b49bc8a72543af5a8bc2
: "${PLATFORM:=linux/arm64}"
PKG=$(cd "$(dirname "$0")/.." && pwd)
BIN=$(mktemp -d "$PKG/testdata/.bin.XXXX") # under $PKG, which docker can mount
trap 'rm -rf "$BIN"' EXIT
MOUNT= DUMP=
if [ -n "$SASS_DIR" ]; then
	mkdir -p "$SASS_DIR"
	MOUNT="-v $(cd "$SASS_DIR" && pwd):/sass" DUMP=-mtp-sass-dir=/sass
fi
GOOS=linux GOARCH="${PLATFORM#linux/}" CGO_ENABLED=0 go test -C "$PKG" -c -o "$BIN/cudalower.test" .
docker run --rm --platform "$PLATFORM" --network none --user "$(id -u):$(id -g)" \
	-e PATH=/usr/local/cuda/bin:/usr/bin:/bin -e HOME=/tmp -e TMPDIR=/tmp \
	-v "$PKG:/m" -v "$BIN:/t:ro" $MOUNT -w /m "$IMAGE" \
	/t/cudalower.test -test.run '^TestRecordMTPCensus$' -test.v \
	-record-mtp-census="$IMAGE $PLATFORM" $DUMP
