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
case "$(uname -m)" in
	x86_64|amd64) default_platform=linux/amd64 ;;
	*) default_platform=linux/arm64 ;;
esac
: "${PLATFORM:=$default_platform}"
: "${ARCH:=sm_121a}"
SRC=$(cd "$(dirname "$0")" && pwd)
docker run --rm --platform "$PLATFORM" --network none --user "$(id -u):$(id -g)" \
	-e ARCH="$ARCH" -v "$SRC:/m" -w /m "$IMAGE" sh -ec '
nvcc -cubin -arch="$ARCH" -o /tmp/spin.cubin spin.cu
nvdisasm -c /tmp/spin.cubin > "spin.${ARCH}.sass"
nvcc -cubin -arch="$ARCH" -o /tmp/call.cubin call.cu
nvdisasm -c /tmp/call.cubin > "call.${ARCH}.sass"
nvdisasm -bbcfg -poff /tmp/call.cubin > "call.${ARCH}.bbcfg.dot"
nvcc -cubin -arch="$ARCH" -O3 -o bounded.cubin bounded.cu
nvdisasm -c bounded.cubin > "bounded.${ARCH}.sass"
nvcc -cubin -arch="$ARCH" -O3 -o /tmp/abortpoll.cubin abortpoll.cu
nvdisasm -c /tmp/abortpoll.cubin > "abortpoll.${ARCH}.sass"
nvcc -cubin -arch="$ARCH" -O3 -o /tmp/jumptable.cubin jumptable.cu
nvdisasm -c /tmp/jumptable.cubin > "jumptable.${ARCH}.sass"
'
python3 -I "$SRC/mutate.py" "$SRC/bounded.cubin" "$SRC/bounded.mutant.cubin"
docker run --rm --platform "$PLATFORM" --network none --user "$(id -u):$(id -g)" \
	-v "$SRC:/m" -w /m "$IMAGE" nvdisasm -c bounded.mutant.cubin > "$SRC/bounded.mutant.${ARCH}.sass"
xxd -p "$SRC/bounded.cubin" > "$SRC/bounded.${ARCH}.cubin.hex"
xxd -p "$SRC/bounded.mutant.cubin" > "$SRC/bounded.mutant.${ARCH}.cubin.hex"
rm -f "$SRC/bounded.cubin" "$SRC/bounded.mutant.cubin"
