#!/bin/sh
# Records units of testdata/census.jsonl natively, on a Linux host with the
# census toolkit installed, for a unit nvcc cannot compile in census_gen.sh's
# VM: ex-llama-infer/serve-megakernel's 16 row-count instantiations are
# killed for memory there. Run census_gen.sh for everything else.
#
#	sh x/compile/budget/testdata/native_gen.sh HOST REGEXP	# from nvidia/
#
# HOST names the kind of machine, such as gb10 or h100, not its hostname. The
# environment is cleared and the toolkit named by CUDA (default
# $CUDA_HOME or /usr/local/cuda) is the only one on PATH, CUDA_HOME and
# NVRTC_LIB_PATH, so a login environment or /usr/local/cuda pointing at
# another release cannot leak in. Its nvcc --version release line must be
# the census header's, or the recorder refuses. Each record compiled gets
# "image": "native HOST CUDA"; the header keeps the image's.
#
# Go need not be on the host: set TEST to a kernelbudget test binary built
# elsewhere, such as
#
#	GOOS=linux GOARCH=arm64 CGO_ENABLED=0 go test -c -o kernelbudget.test ./x/compile/budget
#
# with the repository checked out at the same commit, and run this from
# that checkout's nvidia/. OUT is the census to merge into, JOBS how many
# compilations run at once, and SASS_DIR, if set, where the SASS goes.
set -e
[ $# -eq 2 ] || { echo "usage: native_gen.sh HOST REGEXP" >&2; exit 2; }
: "${CUDA:=${CUDA_HOME:-/usr/local/cuda}}" "${JOBS:=2}" "${OUT:=testdata/census.jsonl}"
PKG=$(cd "$(dirname "$0")/.." && pwd)
NVRTC_LIB=$(ls "$CUDA"/lib64/libnvrtc.so.*.*.*)
TMP=$(mktemp -d "$PKG/testdata/.native.XXXX")
trap 'rm -rf "$TMP"' EXIT
if [ -z "$TEST" ]; then
	TEST=$TMP/kernelbudget.test
	CGO_ENABLED=0 go test -C "$PKG" -c -o "$TEST" .
fi
DUMP=
[ -n "$SASS_DIR" ] && DUMP=-sass-dir=$(mkdir -p "$SASS_DIR" && cd "$SASS_DIR" && pwd)
cd "$PKG"
env -i PATH="$CUDA/bin:/usr/bin:/bin" CUDA_HOME="$CUDA" NVRTC_LIB_PATH="$NVRTC_LIB" \
	HOME="$TMP" TMPDIR="$TMP" \
	"$TEST" -test.run '^TestRecordKernelCensus$' -test.v -test.timeout 0 \
	-record="native $1 $CUDA" -record-units="$2" -record-jobs="$JOBS" -record-out="$OUT" $DUMP
