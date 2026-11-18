# cudavet

## Host-Only Cubin ABI Check (D03)

`cubinabi` (`CheckLaunchABI` and the `cubinABIAnalyzer` `go/analysis` pass) decodes real ELF64 cubin `.nv.info` / `.nv.info.<kernel>` records (`EIATTR_KPARAM_INFO`, `EIATTR_CBANK_PARAM_SIZE`, `EIATTR_REGCOUNT`, `EIATTR_REQNTID`) and `.nv.shared.<kernel>` section sizes via `elfinspect.Kernels` and flags mismatches against host-declared parameter sizes, shared-memory budgets, and register limits. The analyzer relies on explicit `//cuda:cubin ...` directives (or `HostLaunchSpec` inputs) rather than whole-program runtime control-flow reconstruction, and does not execute kernels on a GPU.

## Launch alignment against SASS (cubinalign)

`cubinalign` follows `cuda.RawKernel(k.F).Launch(args...)` into the cubin that a
`//cuda:cubin` directive on the kernel struct names. It reports a `cuda.Slice`
argument whose constant offset breaks the alignment that an unguarded global
access in the kernel's SASS needs (`cudasass.AlignedAccesses`):

	in.Slice(1, n) starts 4 bytes into its allocation, but scale4 needs param 0
	16-byte aligned: LDG.E.128.CONSTANT at scale4+0xd0 in align.cubin.hex

It reads the SASS from the `.sass` file beside the cubin and checks that file
against the cubin's code; with no such file it decodes the cubin natively in
pure Go (falling back to `nvdisasm` only on pre-SM90 targets). Offsets it cannot
compute are not checked.

On a GB10, `TestCubinAlignNative` (`-tags native`) runs the fixture's launches.
The aligned launch and the two launches cubinalign passes (scalar, and
alignment-guarded) compute correct results. The launch it reports fails with
CUDA_ERROR_MISALIGNED_ADDRESS. Under compute-sanitizer, all 1,023 errors are
16-byte reads at scale4+0xd0.

## Language-neutral standalone mode (`cudavet cubin`)

Python and C++ callers can check a compiled `.cubin`, `.cubin.hex`, or
uncompressed `.fatbin` (with `-arch` for multi-SM containers) directly without
Go source files:

	cudavet cubin -json -params 8,8,8,4,8,8 -offsets 4,0,0 -block 128 kernel.cubin

`cudavet cubin` checks `.nv.info` launch ABI declarations (`-params`,
`-param-bytes`, `-smem`, `-regs`, `-block`) and pointer byte `-offsets` against
the kernel's SASS alignment contract, exiting `0` when clean, `1` when a
mismatch or misalignment is detected, and `2` when an input or flag is invalid.
See [../README.md](../README.md) for the end-to-end third-party Triton and
CuTeDSL workflow.
