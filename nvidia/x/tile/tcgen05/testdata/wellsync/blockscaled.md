# SM100a block-scaled UMMA fixtures

The FP8 generator uses an E4M3 UMMA tile with UE8M0 unit scales in
TMEM. After four K=32 steps it applies the original FP32 product of
A's per-row scale and B's 128×128 scale, then proceeds to the next
K block. This preserves FP32 scales that UE8M0 cannot represent.

The NVFP4 entries instantiate the existing staged UMMA lowering for
E2M1 operands and UE4M3 or UE8M0 scales for every 16 K elements. Three K tiles
exercise a wrap of the two-stage ring. The tests compare the emitted
kernels against separate scalar GEMMs under EG_EMU_LAG_LANE=1.

Generate the CUDA from the package test using
`go test -run '^TestBlockScaledUMMACheckSync$' -args -emit-block-scaled-umma DIR`
from the tcgen05 directory, with DIR an existing absolute directory.
Compile each source there with CUDA 13.5.37 using
`nvcc -std=c++17 -O3 -arch=sm_100a -ptx -lineinfo NAME.cu -o NAME.ptx`.
Run `ptxas -v -arch=sm_100a NAME.ptx -o NAME.cubin` on the result.
The test pins the emitted CUDA SHA-256 and checks the retained PTX
against the same launch dimensions. It also requires rejection when
the compiled kernel omits its commits.

CheckSync checks mbarrier phase assignment and synchronization within
a CTA. The assumptions-free result applies to these compiled launch
fixtures. The host emulator checks execution and lagged wait behavior
on those inputs. Neither is a device execution measurement.

The `*_multimem.ptx` fixtures (`blockfp8_multimem.ptx`, `nvfp4_multimem.ptx`,
`nvfp4e8_multimem.ptx`) add the `Multimem: true` epilogue
(`multimem.red.relaxed.sys.global.add.f32`) for multi-GPU TP/EP reduction on
SM100a NVSwitch fabrics. Regenerate their CUDA sources with
`go test -run '^TestBlockScaledMultimemCheckSync$' -args -emit-multimem-umma DIR`
and compile with the same CUDA 13.5.37 `nvcc`/`ptxas -v -arch=sm_100a` commands.
