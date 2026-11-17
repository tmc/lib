#!/bin/sh
# Records testdata/census.jsonl: every unit of the kernelbudget inventory
# compiled by a real nvcc, ptxas and nvdisasm, through cudacompilecheck's
# Toolchain, or for an NVRTC unit by the image's libnvrtc through nvrtcx
# and then ptxas and nvdisasm, inside the pinned CUDA image below. Nothing is launched, so
# no GPU is needed; only docker and Go. Rerun it when a kernel's source,
# flags or launch changes.
#
#	sh x/compile/budget/testdata/census_gen.sh [regexp]	# from nvidia/
#
# With a regexp, only the units whose names match are compiled and merged
# into the census. The census keeps each unit's ptxas -v report and a
# digest of its SASS; set SASS_DIR to a directory to also write the SASS
# text there, and an NVRTC unit's cubin, for nvdisasm -g. JOBS sets how many compilations run at once. Do not edit
# the census by hand.
#
# A unit nvcc cannot compile in the VM docker runs in is recorded natively
# with native_gen.sh, on a host with the same toolkit. A full run here
# records the nvcc failure for it instead; rerun native_gen.sh after one.
set -e
# NVRTC_LIB_PATH is the image's libnvrtc, the toolkit's release: nvrtc.Load
# tries it before anything else, and the census refuses an NVRTC of
# another release.
NVRTC_LIB=/usr/local/cuda/lib64/libnvrtc.so.13.5.37
IMAGE=nvidia/cuda:13.5.0-devel-ubuntu24.04@sha256:d3fa71793540a2b76ab227ee00016e754da2758b7a51b49bc8a72543af5a8bc2
: "${PLATFORM:=linux/arm64}" "${JOBS:=2}" "${OUT:=testdata/census.jsonl}"
PKG=$(cd "$(dirname "$0")/.." && pwd)
ROOT=$(cd "$PKG/../../../.." && pwd) # the repository, which the inventory reads
BIN=$(mktemp -d "$PKG/testdata/.bin.XXXX") # under $ROOT, which docker can mount
trap 'rm -rf "$BIN"' EXIT
MOUNT= DUMP=
if [ -n "$SASS_DIR" ]; then
	mkdir -p "$SASS_DIR"
	MOUNT="-v $(cd "$SASS_DIR" && pwd):/sass" DUMP=-sass-dir=/sass
fi
GOOS=linux GOARCH="${PLATFORM#linux/}" CGO_ENABLED=0 go test -C "$PKG" -c -o "$BIN/kernelbudget.test" .
docker run --rm --platform "$PLATFORM" --network none --user "$(id -u):$(id -g)" \
	-e PATH=/usr/local/cuda/bin:/usr/bin:/bin -e HOME=/tmp -e TMPDIR=/tmp -e NVRTC_LIB_PATH="$NVRTC_LIB" \
	-v "$ROOT:/r" -v "$BIN:/t:ro" $MOUNT -w /r/nvidia/x/compile/budget "$IMAGE" \
	/t/kernelbudget.test -test.run '^TestRecordKernelCensus$' -test.v -test.timeout 0 \
	-record="$IMAGE $PLATFORM" -record-units="$1" -record-jobs="$JOBS" -record-out="$OUT" $DUMP
