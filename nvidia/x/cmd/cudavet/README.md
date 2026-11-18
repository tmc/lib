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
