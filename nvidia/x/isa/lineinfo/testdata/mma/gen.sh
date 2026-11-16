#!/bin/sh
# Regenerates the .sass files from the .ptx probes. Each .ptx file holds one
# entry per tensor instruction; the file name's last field is its target.
# Run with the CUDA 13.4 ptxas and cuobjdump on PATH. Nothing runs on a GPU.
set -e
cd "$(dirname "$0")"
for ptx in *.ptx; do
	base=${ptx%.ptx}
	arch=${base##*.}
	ptxas -arch="$arch" "$ptx" -o "$base.cubin"
	cuobjdump -sass "$base.cubin" > "$base.sass"
	rm "$base.cubin"
done
