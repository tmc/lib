#!/bin/sh
# Records testdata/guards.txt: every Guard condition, and whether nvcc's
# preprocessor finds it true, for every target in the table, compiled to
# PTX inside the pinned CUDA image below. Nothing is launched, so no GPU is
# needed; only docker and Go.
#
#	sh x/cudadevicetable/testdata/gen-guards.sh	# from nvidia/
#
# Rerun after changing Guard or adding a target or feature to the table.
set -e
IMAGE=nvidia/cuda:13.5.0-devel-ubuntu24.04@sha256:d3fa71793540a2b76ab227ee00016e754da2758b7a51b49bc8a72543af5a8bc2
: "${PLATFORM:=linux/arm64}"
PKG=$(cd "$(dirname "$0")/.." && pwd)
BIN=$(mktemp -d "$PKG/testdata/.bin.XXXX") # under $PKG, which docker can mount
trap 'rm -rf "$BIN"' EXIT
GOOS=linux GOARCH="${PLATFORM#linux/}" CGO_ENABLED=0 go test -C "$PKG" -c -o "$BIN/cudadevicetable.test" .
docker run --rm --platform "$PLATFORM" --network none --user "$(id -u):$(id -g)" \
	-e PATH=/usr/local/cuda/bin:/usr/bin:/bin -e HOME=/tmp -e TMPDIR=/tmp \
	-v "$PKG:/m" -v "$BIN:/t:ro" -w /m "$IMAGE" \
	/t/cudadevicetable.test -test.run '^TestRecordGuards$' -test.v -record-guards
echo "# image $IMAGE $PLATFORM" >> "$PKG/testdata/guards.txt"
