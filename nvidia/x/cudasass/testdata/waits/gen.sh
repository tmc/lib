#!/bin/sh
# Records spin.sm_121a.sass: spin.cu compiled for sm_121a and disassembled
# by nvdisasm, inside the CUDA image the mnemonic controls use (see
# ../mnemonics/gen.sh). Nothing is launched. The listing is byte-exact
# nvdisasm output; do not edit it.
set -e
IMAGE=nvidia/cuda:13.5.0-devel-ubuntu24.04@sha256:d3fa71793540a2b76ab227ee00016e754da2758b7a51b49bc8a72543af5a8bc2
: "${PLATFORM:=linux/arm64}"
SRC=$(cd "$(dirname "$0")" && pwd)
docker run --rm --platform "$PLATFORM" --network none --user "$(id -u):$(id -g)" \
	-v "$SRC:/m" -w /m "$IMAGE" sh -ec '
nvcc -cubin -arch=sm_121a -o /tmp/spin.cubin spin.cu
nvdisasm -c /tmp/spin.cubin > spin.sm_121a.sass
'
