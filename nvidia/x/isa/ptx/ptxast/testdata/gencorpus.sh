#!/bin/sh
# Writes the PTX of the kernel inventory (nvidia/x/compile/budget) to DIR,
# as a corpus for TestRoundTripCorpus. Run it from this directory on a
# Linux host with the CUDA toolkit; nothing is launched, so no GPU is
# needed. The PTX is not committed.
#
#	sh testdata/gencorpus.sh DIR [REGEXP]
#	PTXAST_CORPUS=DIR go test -run RoundTrip .
#
# REGEXP selects inventory units by name; the default is ds4-min and
# llama-infer. CUDA names the toolkit (default /usr/local/cuda): units
# whose NVRTC include path the inventory derives, such as ds4-min/math,
# compile only with the toolkit at /usr/local/cuda.
set -e
[ $# -ge 1 ] || { echo "usage: gencorpus.sh DIR [REGEXP]" >&2; exit 2; }
: "${CUDA:=/usr/local/cuda}" "${JOBS:=4}"
DIR=$(mkdir -p "$1" && cd "$1" && pwd)
UNITS=${2:-'ds4-min|llama-infer'}
BUDGET=$(cd ../../../compile/budget && pwd)
NVRTC_LIB=$(ls "$(readlink -f "$CUDA")"/lib64/libnvrtc.so.*.*.*)
CGO_ENABLED=0 go test -C "$BUDGET" -c -o "$DIR/kernelbudget.test" .
trap 'rm -f "$DIR/kernelbudget.test"' EXIT
cd "$BUDGET"
env -i PATH="$CUDA/bin:/usr/bin:/bin" CUDA_HOME="$CUDA" NVRTC_LIB_PATH="$NVRTC_LIB" \
	HOME="$DIR" TMPDIR="${TMPDIR:-/tmp}" \
	"$DIR/kernelbudget.test" -test.run '^TestRecordKernelCensus$' -test.timeout 0 \
	-record=corpus -record-units="$UNITS" -record-jobs="$JOBS" \
	-record-out="$DIR/census.jsonl" -ptx-dir="$DIR"
ls "$DIR"/*.ptx | wc -l
