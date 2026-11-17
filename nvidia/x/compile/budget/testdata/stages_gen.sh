#!/bin/sh
# Records testdata/stages.json: the stage rows x/cmd/stagetext derives
# from line info for the kernels testdata/stagecuts.json cuts, inside the
# pinned CUDA image census_gen.sh uses. Nothing is launched. Rerun it after
# census_gen.sh when a cut kernel's source changes; the rows of a kernel
# must add up to its census text bytes.
#
#	sh x/compile/budget/testdata/stages_gen.sh	# from nvidia/
#
# Set LISTING_DIR to a directory to also keep each unit's listing.
set -e
IMAGE=nvidia/cuda:13.5.0-devel-ubuntu24.04@sha256:d3fa71793540a2b76ab227ee00016e754da2758b7a51b49bc8a72543af5a8bc2
: "${PLATFORM:=linux/arm64}"
PKG=$(cd "$(dirname "$0")/.." && pwd)
ROOT=$(cd "$PKG/../../../.." && pwd)
BIN=$(mktemp -d "$PKG/testdata/.bin.XXXX")
trap 'rm -rf "$BIN"' EXIT
MOUNT= KEEP=
if [ -n "$LISTING_DIR" ]; then
	mkdir -p "$LISTING_DIR"
	MOUNT="-v $(cd "$LISTING_DIR" && pwd):/listings" KEEP=-listing-dir=/listings
fi
UNITS=$(sed -n 's/^.*"unit": "\(.*\)",$/\1/p' "$PKG/testdata/stagecuts.json" | sort -u | paste -sd'|' -)
GOOS=linux GOARCH="${PLATFORM#linux/}" CGO_ENABLED=0 go test -C "$PKG" -c -o "$BIN/kernelbudget.test" .
GOOS=linux GOARCH="${PLATFORM#linux/}" CGO_ENABLED=0 go build -C "$PKG/../../cmd" -o "$BIN/cudabin" ./cudabin
docker run --rm --platform "$PLATFORM" --network none --user "$(id -u):$(id -g)" \
	-e PATH=/usr/local/cuda/bin:/usr/bin:/bin -e HOME=/tmp -e TMPDIR=/tmp \
	-v "$ROOT:/r" -v "$BIN:/t" $MOUNT -w /r/nvidia/x/compile/budget "$IMAGE" \
	sh -c "mkdir -p /tmp/src && /t/kernelbudget.test -test.run '^TestDumpUnitSources\$' -dump-dir=/tmp/src -dump-units='^($UNITS)\$' &&
		nvcc --version | tail -1 &&
		/t/cudabin stagetext -spec testdata/stagecuts.json -src /tmp/src -census testdata/census.jsonl -o testdata/stages.json $KEEP"
