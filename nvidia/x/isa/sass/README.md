# Real-tool checks

`TestInstalledTools` requires a real CUBIN in `CUDASASS_TEST_CUBIN`. It exercises
text, JSON, graph and register-life output and a known `cu++filt` symbol. Set
`NVDISASM` and `CUFILT` to choose executables explicitly.

On Linux, `TestInstalledCancellation` uses an exec launcher to record the child
PID, waits until `/proc/PID/exe` identifies the selected `nvdisasm`, then cancels
the context. It requires `context.Canceled`, a reaped process, and empty scratch
storage. If the tool finishes before it can be observed, the test fails as
inconclusive. It does not suspend the process or substitute a fake disassembler.

From the `nvidia` module directory:

```sh
TMPDIR="$HOME/tmp" GOWORK=off \
  CUDASASS_TEST_CUBIN="$HOME/tmp/cuobjdump-fixture/addone.cubin" \
  NVDISASM=/usr/local/cuda/bin/nvdisasm \
  go test -count=1 -v -run '^TestInstalledCancellation$' ./x/isa/sass
```

The fixture recipe in `x/cudaobjdump/README.md` creates a real CUBIN without
executing GPU code. These tests inspect binaries and do not require a GPU.
Cancellation evidence covers an observed live executable; it does not establish
that a particular instruction or output record had already been processed.

`TestInstalledKnownJSON` separately checks the retained `sass.cubin` from the
native JSON fixture, using nvdisasm 13.0.85. Set `CUDASASS_TEST_KNOWN_CUBIN` to
that file and `NVDISASM` to the pinned executable. The required CUBIN SHA-256 is
`cc5746145dc7f00f91c458925f3513a4e4c91ff5a252be744272501055d41027`.
This fixture uses the source in `testdata/README.md`, not the broader-indexing
cuobjdump example. The test compares metadata and complete function records,
including instruction operands, padding and control-flow attributes. Host
negative controls alter valid JSON and require these changes to be detected.
Neither test executes the kernel.

`TestSASS_DOTExport_GraphvizStructure` compares `(*CFG).DOT` with the
committed nvdisasm basic-block graph in `testdata/roundtrip`, and, when
`nvdisasm` is in `PATH`, with the output of `DisassembleCFG` for the same
cubin. Without the tool the second comparison skips; that is a skip, not a
pass.

## Host-Only SASS Demos (D01, D04, D10, D14, D15, D17)

- **D01 (`Function.WaterfallTrace`):** Real 4-bit stall counts, barrier indices, and wait masks are decoded from the 128-bit instruction control word via `DecodeControl` for the function's target architecture and emitted as Chrome Trace Event JSON with one track per warp slot and scoreboard flow arrows. Event timestamps and durations use **stall-field order** as a heuristic display unit rather than true hardware latency (hardware latency measurements exist only for `sm_121a` via `MeasuredLatencies` and `RecomputeSwap`, which returns `cuda.ErrUnsupported` for other architectures).
- **D04 (`CompareWithWitness` & `Scramble`):** `CompareWithWitness` builds the real `sassequiv` value-graph bisimulation over `Function` CFGs and emits the matched (or differing) root `WitnessPair` expressions and equivalence classes, while `Scramble` performs bijective GPR renaming of internal temporaries and dependency-checked reordering of adjacent independent instructions via `DefsUses`. `Scramble` operates at the disassembled instruction-listing level (without re-encoding 128-bit control words) and `CompareWithWitness` inherits `sassequiv`'s static value-graph scope, returning `Unknown` when integer expression forms or control-flow graphs differ.
- **D10 (`ScoreboardBlame`):** Real control-word `WriteBarrier`/`ReadBarrier`/`WaitMask` bits and `DefsUses` register overlap link waiting instructions back to the barrier-arming producer in straight-line program order. Any arc that crosses a basic-block or branch boundary is explicitly marked `Uncertain: true` because static straight-line analysis does not prove which predecessor path executed.
- **D14 (`DiagnoseFaultPC`):** Real `DefsUses` backward def-use slicing from a recorded fault PC's `[...]` memory operand traces address registers back to `c[0x0][offset]` parameter loads and maps them through `elf.Param` ordinals to Go `FieldLayout` entries. It operates purely on a recorded PC and assumes intra-procedural straight-line register flow without live GPU fault state.
- **D15 (`AuditDeterminism`):** Real `DefsUses` forward taint propagation tracks `SR_NCTAID` (grid-size) reads into floating-point accumulation/reduction instructions and flags non-associative `RED`/`REDG`/`ATOM`/`ATOMG` float atomics while leaving `SR_CTAID` (block-index) row indexing untainted. It is a conservative static over-approximation over program order and does not prove runtime value invariance for complex predicated loops.
- **D17 (`CompareOpTables`):** Real `ObservedLatencies()` (derived from `ptxas` separations in committed `sm_121a` fixtures) and `DecodeControl` barrier/stall observations are compared against caller-supplied `OpTableClaim` entries. The silicon column is explicitly left `unmeasured (host-only)` with `cuda.ErrHardwarePending`; no hardware numbers are invented.

## Native SASS Decoding and `sm_121a` Hardware Latencies

`Decode`, `DecodeFunction`, `DecodeCUBIN`, and `Native` (`NativeSource`) decode
128-bit SM90 (`sm_90`/`sm_90a`), SM100 (`sm_100`/`sm_100a`), and SM120
(`sm_120`/`sm_121`/`sm_121a`) SASS instruction words directly in pure Go using
generated numeric tables (`isa_sm90.gen.go`, `isa_sm100.gen.go`,
`isa_sm120.gen.go`), with `NvdisasmSource` providing the `nvdisasm -hex`
differential oracle.

The `isa_sm*.gen.go` files are not part of public trees or release module
archives; `TestReleaseExcludesISATables` and `TestReleaseReadinessAndProxyConsumer`
check that. When they are absent, `Decode` and `DecodeCUBIN` return `ErrNoISATables`
(wrapping `cuda.ErrUnsupported`), and CLI tools (`cudavet`, `cudabin`,
`cudaprof`) automatically fall back to `.sass` sidecars or `DisassembleCUBIN`
(`nvdisasm`). To generate the tables locally from a `sassgen` descriptor cache
extracted from an installed CUDA `nvdisasm` binary, run from the `nvidia`
module directory:

```sh
SASSGEN_CACHE=/path/to/sassgen/cache/13.5 go generate -run gensasstables ./x/isa/sass
```

(If `SASSGEN_CACHE` is unset, `gensasstables` defaults to
`$HOME/go/src/github.com/tmc/sassgen/cache/13.5`.)

`TestSM121aLatencyProbeNative` (gated on `CUDASASS_LATENCY_NATIVE=1` under an
inherited `gpu-lock` lease on `NVIDIA GB10`, `sm_121a`) measures dependent
chains, independent issue rates, and binary-patched hot/cold NOP differentials
that populate `MeasuredSM121aLatencyRecords()`, `SM121aLatencies()`,
`MeasuredLatencies`, and `RecomputeSwap`.
