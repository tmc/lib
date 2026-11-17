#!/bin/sh
# Records spin.sm_121a.sass, call.sm_121a.sass, bounded.sm_121a.sass,
# abortpoll.sm_121a.sass and jumptable.sm_121a.sass: spin.cu, call.cu,
# bounded.cu, abortpoll.cu and jumptable.cu compiled for sm_121a and
# disassembled by nvdisasm, inside the CUDA image the mnemonic controls
# use (see ../mnemonics/gen.sh), and nvdisasm's basic-block control flow
# graph of call.cu. bounded.mutant.sm_121a.sass is the listing of
# bounded.cubin as mutate.py rewrites it, which needs python3 on the host,
# and the two cubins are kept hex-encoded (xxd -p) for TestContractWaits.
# Nothing is launched. The listings are byte-exact nvdisasm output; do not
# edit them.
set -e
IMAGE=nvidia/cuda:13.5.0-devel-ubuntu24.04@sha256:d3fa71793540a2b76ab227ee00016e754da2758b7a51b49bc8a72543af5a8bc2
: "${PLATFORM:=linux/arm64}"
SRC=$(cd "$(dirname "$0")" && pwd)
docker run --rm --platform "$PLATFORM" --network none --user "$(id -u):$(id -g)" \
	-v "$SRC:/m" -w /m "$IMAGE" sh -ec '
nvcc -cubin -arch=sm_121a -o /tmp/spin.cubin spin.cu
nvdisasm -c /tmp/spin.cubin > spin.sm_121a.sass
nvcc -cubin -arch=sm_121a -o /tmp/call.cubin call.cu
nvdisasm -c /tmp/call.cubin > call.sm_121a.sass
nvdisasm -bbcfg -poff /tmp/call.cubin > call.sm_121a.bbcfg.dot
nvcc -cubin -arch=sm_121a -O3 -o bounded.cubin bounded.cu
nvdisasm -c bounded.cubin > bounded.sm_121a.sass
nvcc -cubin -arch=sm_121a -O3 -o /tmp/abortpoll.cubin abortpoll.cu
nvdisasm -c /tmp/abortpoll.cubin > abortpoll.sm_121a.sass
nvcc -cubin -arch=sm_121a -O3 -o /tmp/jumptable.cubin jumptable.cu
nvdisasm -c /tmp/jumptable.cubin > jumptable.sm_121a.sass
'
python3 -I "$SRC/mutate.py" "$SRC/bounded.cubin" "$SRC/bounded.mutant.cubin"
docker run --rm --platform "$PLATFORM" --network none --user "$(id -u):$(id -g)" \
	-v "$SRC:/m" -w /m "$IMAGE" nvdisasm -c bounded.mutant.cubin > "$SRC/bounded.mutant.sm_121a.sass"
xxd -p "$SRC/bounded.cubin" > "$SRC/bounded.sm_121a.cubin.hex"
xxd -p "$SRC/bounded.mutant.cubin" > "$SRC/bounded.mutant.sm_121a.cubin.hex"
rm -f "$SRC/bounded.cubin" "$SRC/bounded.mutant.cubin"
