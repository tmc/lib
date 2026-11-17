#!/bin/sh
# Runs inside nvidia/cuda:13.5.0-devel-ubuntu24.04 with /w mounted.
set -eu
cd /w
out=out
rm -rf $out; mkdir $out
for sm in 90a 100a 121a; do
	nvcc -cubin -arch=sm_$sm -o $out/kernels_sm$sm.cubin kernels.cu
	sed "s/sm_90a/sm_$sm/" reqntid.ptx > $out/reqntid_sm$sm.ptx
	ptxas -arch=sm_$sm -o $out/reqntid_sm$sm.cubin $out/reqntid_sm$sm.ptx
	rm $out/reqntid_sm$sm.ptx
done
nvcc -cubin -arch=sm_121a -o $out/frame_sm121a.cubin frame.cu
for c in $out/*.cubin; do
	cuobjdump -elf $c > ${c%.cubin}.elf.txt
done
{
	echo "image: nvidia/cuda:13.5.0-devel-ubuntu24.04@sha256:d3fa71793540a2b76ab227ee00016e754da2758b7a51b49bc8a72543af5a8bc2 (linux/arm64)"
	echo "nvcc: $(nvcc --version | tail -2 | head -1)"
	echo "ptxas: $(ptxas --version | tail -2 | head -1)"
	echo "cuobjdump: $(cuobjdump --version | tail -2 | head -1)"
} > $out/VERSIONS
