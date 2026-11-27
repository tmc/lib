# cudavet

cudavet checks CUDA code from both ends: go/analysis passes over the Go host
code that launches kernels, and checks of compiled cubins against their
launch facts and their own SASS.

	cudavet ./...                          # every package check
	cudavet -checks cargalign,leak ./...   # only these
	cudavet cubin k.cubin                  # every cubin check
	cudavet cubin -checks asyncwait -json k.cubin
	cudavet gate -json -block 128 -arg iters=4 k.ptx  # CheckSync PTX gate

## Checks and findings

`cudavet cubin -h` lists the cubin checks:

| check | reports |
|---|---|
| abi | `-params`, `-param-bytes`, `-smem`, `-regs` and `-block` against `.nv.info` |
| align | a `-offsets` pointer offset the kernel's SASS cannot load aligned |
| target | a cubin that cannot run on the `-device` compute capability |
| headroom | static plus `-dyn-smem` shared memory over the target's opt-in limit, or registers per block over the register file |
| resources | instructions that name a register past `EIATTR_REGCOUNT` |
| asyncwait | a shared read that can run before the asynchronous copy (`cp.async`) it reads completes |
| smembounds | a shared memory access past the kernel's static plus `-dyn-smem` shared memory |
| barrier | a `__syncthreads()` some threads of the block run and others skip, or a named barrier that waits for more threads than the block can have |
| equiv | a kernel that bounded SASS equivalence proves different from the `-base` listing or cubin |

Each finding has a position (`file:kernel+0xPC`, `file:kernel` or
`file`), a check name, a severity and a message. In text form it reads

	asyncbuf.sm121a.cubin.hex:double_buffer_same+0x270: asyncwait: double_buffer_same: shared read at 0x270 can run before the asynchronous copy at 0x250 completes

and `-json` writes the same fields in the report's `findings` array. A
finding is an `error` only when the check proves the defect, and then the
exit status is 1. A question the check cannot decide is reported as
`unknown`, such as an asynchronous copy and a read whose addresses it can
show neither apart nor overlapping, or a kernel whose SASS cannot be
decoded (no generated ISA tables and no nvdisasm); unknowns do not change
the exit status.

`headroom` is the static form of `cuda.CheckSharedPlan`: it needs no GPU,
so it compares against the target's datasheet or probed limits
(`sass.LookupDevice`) rather than a loaded function's attributes, and it
counts the dynamic shared memory only when `-dyn-smem` gives it.

`smembounds` and `barrier` decide what they can from the SASS alone and
need the launch for the rest. `smembounds` reports an access out of
bounds only for a thread every launch has: threadIdx.x = 0, or all of
blockDim.x when `EIATTR_REQNTID` or `-block` fixes it. Without
`-dyn-smem` the limit includes the target's whole opt-in dynamic shared
memory, so only a wild access is reported. `barrier` needs the block
shape to show that two threads take different sides of a branch:

	cudavet cubin -checks smembounds,barrier -block 256 -dyn-smem 0 plant.sm_121a.cubin.hex

reports the three planted defects in
[testdata/kernels/plant.cu](testdata/kernels/plant.cu) and nothing in the
correct versions beside them.

In package mode the `cubinkernel` pass runs the checks that need no launch
facts (`headroom`, `resources`, `asyncwait`, `smembounds`, `barrier`) on every cubin a
`//cuda:cubin` directive names, and reports each error at the directive,
with the check name as the diagnostic category. `-checks` accepts those
names too: `cudavet -checks asyncwait ./...` runs only that.

## Suggested fixes

`cargalign` attaches a fix to each mechanical finding: it writes the
offset and `TotalParamBytes` that `cudakernel.Schema` computes, adds the
missing `Offset` to a raw `Schema` parameter, and pads a short
`//cuda:kernelparams` struct with a trailing `_ [N]byte` (a blank field is
padding, not a parameter). Apply them with either of

	cudavet -checks cargalign -fix ./...
	go fix -fixtool=$(which cudavet) ./...

gopls runs only the analyzers built into it and has no way to load
cudavet's, so the fixes do not appear as editor quick fixes.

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

## Programmatic Dependent Launch Safety (`pdl` and `cudavet cubin -pdl`)

`pdl` checks all four launch-side PDL spellings in Go packages:
`WithProgrammaticStreamSerialization(true)`, `WithAttrs(ProgrammaticStreamSerializationAttr(true))`,
raw `driver.LaunchAttributeProgrammaticStreamSerialization` attributes, and
graph programmatic edges (`AddProgrammaticDependency`, `AddDependencies(..., ProgrammaticEdgeData())`)
plus owner-declared `HasWait`/`HasLaunchDependents` struct literals.
In an `AddDependencies` call with an unkeyed destination slice literal,
only the destination at the same index as each recognized programmatic edge
is checked. Edge metadata can be passed as separate arguments or as an
unkeyed slice literal expanded with `...`.

When the target CUDA/PTX kernel source is statically resolvable in the package (Go string
constants/variables, `//go:embed` `.cu`/`.ptx` files, or sibling `.cu`/`.ptx`
files), it verifies that dependent kernels contain `griddepcontrol.wait` or
`cudaGridDependencySynchronize`. The exemption for primary kernels emitting
`griddepcontrol.launch_dependents` applies to stream launches. Known graph
destinations must wait even when they trigger successors. It also checks
resolved kernels for inline `asm` `griddepcontrol.wait` missing a `"memory"` clobber and PTX
`st.global` before `griddepcontrol.wait`.

In standalone mode, `cudavet cubin -pdl` wires `cudasass.CFG.LoadsBeforeWait`
to verify on real SASS CFGs that every global memory read is dominated by the
architecture's `griddepcontrol.wait` instruction (`ACQBULK`), catching
branch-reordered reads before the wait.

## Legacy-stream writes (legacywrite)

`legacywrite` reports a synchronous driver `DevicePtr` memset or host-to-device
copy (including `cuda.Slice.CopyFromHost`) followed by a launch using that
buffer on a visibly non-blocking stream. It follows `cuda.Launcher.On` chains,
raw `LaunchKernel`/`LaunchKernelEx` calls, `cuda.Kernel.LaunchEx`, and library
handles with a single visible `SetStream` binding.
A context or legacy-stream synchronization must separate the write from the
launch on every control-flow path; deferred calls do not count. Use the
asynchronous write on the launch stream, or synchronize the legacy stream
before launching.

The check is intraprocedural: stream creation must be visible in the function.
It does not follow fields, cross-function buffer aliases, event dependencies,
or indirect argument packing. Default-flag streams are left alone.

`cudavet -checks kernellink ./...` prints a count for each package with
launcher declarations linked to a successful census row. Each unit and
entry is counted once across targets. The count measures inventory
coverage at the function level.

`launchsmem` checks constant requests at inline launches with one
unambiguous inventoried kernel and a recorded dynamic shared memory
declaration. `launchargs` checks counts and packed widths when a typed launch
resolves to a cubin with a usable parameter table or exact fixed PTX with a
recorded, validated schema. The NVL72 peer reduction is checked against its
versioned schema and the SHA-256 of its loaded PTX. This validates the
arguments against the PTX declaration. Driver JIT output is outside that
check.

ABI coverage counts all recognized launch sites and distinguishes matched,
mismatched, partially checked, and unvalidated sites. Dynamic targets, stale
schema identities, variadic forwarding, and value-dependent partition
expansion stay unvalidated. Raw launches expose widths for explicit addresses
of Go storage in a literal argument slice. A local slice bound once to that
literal is supported when the launch and `runtime.KeepAlive` are its only uses.

A separate tally counts inline launcher chains without `WithSignature` or
`WithCheck`. That tally excludes indirect chains and variadic forwarding.

The package checks also report elapsed-time queries on timing-disabled
events (`eventtiming`), discarded graph update results
(`graphexecupdate`), and deferred CUPTI finalization bypassed by a
process exit (`cuptifinalize`). `nvrtcoutput` checks cubin retrieval
after compilation for a virtual architecture. `blocklimit` checks
constant zero dimensions and the block Z limit.

`graphctx` checks direct graph construction and launch chains for
primary-context nodes launched on a green stream. `inflight` checks
adjacent launches and updates of the same graph executable.
`clusterdim` compares a constant launch cluster shape to the PTX
entry named by a function's `//cuda:ptx <file> <entry>` directive.

The landing review measured 407 launch sites in the NVIDIA module and found
no usable recorded ELF layouts for them. All 407 remained unvalidated.
The kernel census link count and the launch ABI validation count measure
different things.

## Host candidate gate and PTX litmus corpus

`cudavet candidate-gate -ptx candidate.ptx -json` checks a single PTX entry. Use
`-kernel` when the input has multiple entries. To check a Tile IR launch
contract, supply `-ir`, `-contract`, and `-launch` together. Add `-lean`
to require an audited Lean certificate, and `-baseline-sass` and `-sass`
to compare local-memory instructions in the named entry.

`cudavet candidate-gate -request candidate.json -json` accepts the same inputs through
a JSON manifest. The keys are `kernel`, `arch`, `ir`, `contract`, `launch`,
`ptx`, `sass`, `baseline_sass`, `cubin`, `lean`, `waive_spills`,
`expect_clc`, `cheat_controls`, `device_sms`, `threads`, and `ctas_per_sm`.
Relative paths resolve from the request file. The gate exits 0 on pass, 1
on rejection, and 2 on usage or input errors.

`cudavet litmus -family all -count 2 -out corpus -json` generates a
deterministic PTX corpus and a manifest. Use `-seed` for corpus sampling
and `-arch` to set the PTX target. The command audits the emitted PTX on
the host. Keep cases marked `protocol_valid: false` as checker controls.

## Candidate evaluation ledger

`cudavet evaluate -ledger candidates.jsonl -request candidate.json -json`
runs the same host gate and appends a candidate attempt. A candidate that
passes the host gate without a GPU receipt is recorded as `pending_gpu`.

Rerun with `-gpu-receipt receipt.json` after an external A/B/B/A benchmark.
The receipt uses `baseline_median_ns`, `candidate_median_ns`, and
`abba_consistent`. The evaluator accepts an improvement only after the host
gate passes and both medians are positive. Use `-best` with `-ledger` to
read the accepted entry with the lowest candidate median.

Use `-cudaprof-compare` in place of `-gpu-receipt` to import either
`cudaprof compare -json -ops default` or a benchfmt version 1 JSON run. A two-capture
compare report supplies operation medians only, so it cannot qualify an
acceptance. For benchfmt, retain samples in A/B/B/A order with A for baseline
and B for candidate. Each sample's `provenance` supplies `arm`, `device_name`,
`driver_version`, and `cuda_version`. Use one workload and scope with
`device-elapsed` measurements. Both pairs in each quartet must agree with
the median direction. `-cudaprof-advise` optionally attaches the first five
distinct rule findings from `cudaprof advise -json`.

Pass `-optimizer` to require the kernel profiler to show that the bottleneck
moved before promoting a candidate. Supply the ordered benchfmt JSON via
`-cudaprof-compare` and one original `cudaprof kernel -json` report for each
sample via repeated `-baseline-kernel-report` and
`-candidate-kernel-report` flags, in the corresponding arm's trial order.
Record the SHA-256 digest of each report as `limiter_report_sha256` in its
sample's provenance. Each candidate sample must also record the checked
cubin digest as `cubin_sha256`, or the checked PTX digest as `ptx_sha256`
when no cubin is supplied. Each baseline sample must carry the same
baseline artifact digest under that key.

Promotion requires the host gate and A/B/B/A timing checks plus agreement
within each profiler arm, a changed limiter, and reductions in duration and
the original limiter score beyond the profiler repeats' noise. The ledger
records consumed report digests, the comparison, and baseline actions. Use
`-best -optimizer` to select only entries that passed this promotion check.

### Planned selection across processes

A planned acceptance requires independent site window verification during
evaluation. A later process can select planned acceptances from a ledger
that an independent promotion reviewer has checked and sealed. The reviewer
signs the entire finalized ledger, including its site evidence and attempt
order, using the namespace `cudavet-planned-optimizer-ledger-v1`:

```sh
ssh-keygen -Y sign -f reviewer-key -n cudavet-planned-optimizer-ledger-v1 candidates.jsonl
```

The operator provisions an allowed-signers file and principal from a trusted
source independent of the ledger's producer. Pass both alongside the detached
signature:

```sh
cudavet evaluate -best -optimizer -ledger candidates.jsonl \
  -ledger-signature candidates.jsonl.sig \
  -ledger-allowed-signers /path/to/trusted-promotion-signers \
  -ledger-signer promotion-reviewer -json
```

This selects only planned acceptances with recorded site evidence. An append
changes the signed bytes and requires a new seal. Keep the detached signature
with the exact reviewed snapshot.

### Optimizer deployment authorization

The deployment reviewer can bind the selected attempt in a sealed optimizer
ledger to a separately reviewed `kernelreceipt/v0`:

```sh
cudavet evaluate deployment-authorization -ledger candidates.jsonl \
  -ledger-signature candidates.jsonl.sig \
  -ledger-allowed-signers /path/to/trusted-promotion-signers \
  -ledger-signer promotion-reviewer -kernel-receipt kernel.json > deployment.json
ssh-keygen -Y sign -f deployment-reviewer-key -n cuda-optimizer-deployment-v1 deployment.json
```

The producer requires a CUBIN-qualified attempt and matches both artifact
digests, entry, and CUDA target against the kernel receipt. The deployment
reviewer signs the exact generated bytes after reviewing the binding. The
runtime independently verifies that signature and checks the authorization
against the serving GPU and kernel receipt. Its normal parity, timing, launch
and static checks still apply.

### Source-bound register steering

`cudavet evaluate propose` can select a register budget for the uniquely hot
source line of an eager kernel. Pass `-steering binding.json` with `-stall-map`
and `-baseline-cubin`. The binding names the exact PTX, CUBIN, limiter report
and stall-map bytes. Write it from the retained compiler and capture
provenance for the experiment, with an explicitly approved cap per source
site:

```json
{
  "baseline_ptx_sha256": "<64 lowercase hex digits>",
  "baseline_cubin_sha256": "<64 lowercase hex digits>",
  "kernel_report_sha256": "<64 lowercase hex digits>",
  "stall_map_sha256": "<64 lowercase hex digits>",
  "register_budgets": [
    {"file": "gemv.cu", "line": 17, "max_registers": 48}
  ]
}
```

The limiter must recommend raising occupancy. The selected site's stall
samples exclude issued work and must agree with the retained map's PC records and resolve to a PTX
entry instruction through its `.file` and `.loc` records. The authorized cap
must lower the compiled allocation. Missing budgets, tied or obscured
hotspots and mismatched inputs stop the proposal. The file attests how the
PTX, CUBIN and source attribution were produced. The proposal checks the
retained bytes, image geometry and source references. Compile and audit
the generated candidate CUBIN before measuring it. The selected cap is
a proposal for measurement, since the assembler can introduce spills.
Use `-max-registers` for an explicitly selected entry-wide cap.
