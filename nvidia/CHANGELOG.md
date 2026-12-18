# Changelog

All notable changes to `github.com/tmc/lib/nvidia` are documented in this file.
Versioning and compatibility rules are defined in [VERSIONING.md](VERSIONING.md)
and [doc.go](doc.go).

## v0.1.5

- The NVIDIA module now includes the commands under `x/cmd`, including
  `cudaprof`, `cudabin`, and `nvtelemetry`. Their import paths are unchanged.
  [Remove the old module requirement](README.md#cuda-commands) if your
  `go.mod` lists it. Drop any separate `./nvidia/x/cmd` entry from your
  workspace. The three MCP tools retain their own modules.
- Profiler reports link sampled PCs to Go, Tile IR, PTX, and SASS when
  source information is available. Offline reports retain the selected
  sample across navigation and show host stacks, raw PC evidence, and
  capture limits.
- `cudaprof compare -summary` compares groups of repeated captures in text,
  JSON, and HTML. It reports kernel time changes and distinguishes measured
  bandwidth from estimates. Submillisecond times use three significant
  digits. When device provenance is missing, the report can identify a
  single GPU from telemetry.
- Capture retains memory events. Profiler accounting includes graph replays
  that lack usable node timings and avoids counting timed nodes twice.
  Telemetry rejects mismatched field and port replies.
- `cudavet` reports discarded launch errors and flags grid dimensions
  that may be zero or exceed the Y or Z limit.
- The experimental `x/isa/ptx/ptxdrf` checker looks for shared-memory
  races within a thread block. It reports unknown when it cannot decide
  within its bounds. `x/obs/racedet` now traces `st.bulk.shared::cta`.
  `x/tile/tilesync` models per-tile synchronization between kernels.
- Paged decode and causal attention reject sequences longer than their
  block tables cover, including lengths near the signed 32-bit limit.
- Tile IR assembly uses the toolkit containing `tileiras` and `ptxas`
  even if `CUDA_HOME` points to an older toolkit without `tileiras`.
  An explicit `WithAssemblerEnv` still takes precedence.
- Removed the experimental `x/swepretrain` packages and commands. Projects
  that import them can stay on `nvidia/v0.1.4`.
- If the driver rejects NVRTC's PTX version, `x/ir/lower` retries compilation
  once with `nvcc` from the toolkit matching the driver's CUDA version.
- The experimental `x/` packages include FP8 rounding, NaN, and partial-warp
  fixes, changes to CUDA kernel source constants, and a Tile IR conversion
  from f32 to tf32. Graph extraction accounts for shared nodes once.
- Roofline reports identify each phase's precision. Ceiling records require
  the stated units and a maximum SM clock for tensor peaks. Phase analysis
  rejects nonfinite work or timings and traffic below the declared minimum.

## v0.1.4

Host-verified correctness, locking, CI hardening, and new profiling/hotswap/training
capabilities for `github.com/tmc/lib/nvidia` (zero public API changes across the
36 generated binding packages; `gdrcopy` regenerated for 0 alloc/op copies).

### Correctness, locking & memory safety

- Hardened `x/obs/diag` (`cmp_cudacmp`) and `x/host/timing` (`trial`) to require
  non-empty equal output digests across all measured and control rounds in exact
  mode, run custom validators on controls, and keep drift-floor checks distinct
  from statistical validity.
- Coordinated host-exclusive and per-device leases in `x/cuda/lock` via a shared
  host-scope lock so `WithHostExclusive()` and `WithDevices`/`CUDA_VISIBLE_DEVICES`
  mutually exclude across processes, and updated `x/cuda/cudatest.CheckDeviceIdle`
  to resolve devices by CUDA UUID or validated PCI bus ID (returning
  `IdleUnverified` on lookup failure).
- Fixed `x/cuda` `registerHost` and `x/cuda/mmap.MappedFile` to retain cleanup
  ownership (exposing a retryable `io.Closer` via `errors.As`) when post-register
  context restoration or rollback fails, and invalidated closed slice aliases.
- Hardened `x/cuda/vmmarena` DMA-BUF exports to validate full contiguous mapped
  coverage, exclude concurrent `Free`, and track per-stage teardown for safe
  retries.
- Updated `x/fabric/weightxfer` to validate requested checksum tensor names
  before posting and join unregister/cleanup errors into `Transfer`.

### Profiling, hotswap, fuzztape & training stack

- Added `x/obs/cudaprof/sasslint` (static PTX/SASS linter + 0-spill gate),
  `x/obs/cudaprof/limiter` (`l2_miss_proxy` cross-check and occupancy/grid
  facts), `x/obs/diag/obsmodel` ceilings/8-phase SOL/BW roofline + SVG compare,
  and `x/cmd/cudaprof` `ceiling`/`roofline` commands.
- Added `x/compile/hotswap` `PushPTX`, `PushCubin`, fail-closed `VetCubinForSwap`,
  and `DeriveContract` + `SASSLintTextAdmission` in `Module.Push`.
- Added experimental `x/swepretrain` Go CUDA training stack (`qwen3`, `ptxlib`,
  `score`, `data`, `ckpt`, `harness`, `tokenizer`, `cmd/{swepretrain,swescore,optloop}`).
- Added `x/cmd/internal/kernelfuzz` `fuzztape` harnesses for `x/isa/devicetable`
  and `x/isa/sass` (`DEVICETABLE_PTXAS_ORACLE=1`, `SASS_NVDISASM_ORACLE=1`).

### Bindings, CI & packaging

- Regenerated `gdrcopy` via `libgen` so both copy directions achieve 0 alloc/op
  on Linux `amd64` and `arm64` (all 14 provenance hashes verified).
- Fixed Linux CI setup and test failures across `.github/workflows/nvidia.yml`
  (full tag history for `tag-immutability`, independent e-graph job), `hostgate`
  (cgo-off cross-vet, worktree git-common-dir banlist resolution, expanded
  `race/nvidia` set including `handoff`/`vmmarena`/`nvtx`, per-shard deadlines),
  `hotswap`, `nn/{moe/ep,quant,spec/paralleldraft}`, `obs/internal/obsprofcore`,
  `fabric/nvl72`, `cmd/cudaprof`, and `cmd/internal/emuconf`.
- Updated `nvidia/x/cmd/go.mod` to require `github.com/tmc/lib/nvidia v0.1.3`
  with Go-generated checksums for standalone `GOWORK=off -mod=readonly` builds
  and pinned `nvidia/v0.1.3` in `scripts/tags.txt`.

## v0.1.3

Host-verified portability, GPU locking, and concurrency/FFI release for
`github.com/tmc/lib/nvidia` (zero public API changes across the 36 generated
binding packages).

### Accelerator-agnostic CUDA & device targets

- Added `x/cuda` foundation primitives: `SM` (`ParseSM`, `ArchAccelerated`,
  `AtLeast`, `Family`, `MinPTXVersion`, `Device.SM`), 3-tier `MemoryModel`
  (`MemoryDiscrete`, `MemoryCoherentC2C`, `MemoryIntegrated`), `DeviceCaps`
  (`Device.Caps`, `HasHMM`, `ConcurrentManaged`), and `PeerLink`/`PeerTopology`.
- Added `x/host/sys.LookCUDATool` / `sys.ErrToolNotFound` (searching
  versioned `/usr/local/cuda-*` installs newest-first) and
  `x/isa/devicetable` one-table lint (`onetable_lint_test.go`),
  `cvt_f16x2_e2m1x2` feature probe, and probed GB10 `clusterSizeOptin=12`.
- Generalized SM/capability gates, ELF `EFlagsFor` (`internal/nvdisasmoracle`),
  CUPTI unified-memory counters (`cupti_memory.h`), and replay custody checks
  (`internal/replayartifact`) across `x/{compile,ir,isa,nn,tile,obs}` and
  `nvjitlink`.

### Portable GPU lock & test admission

- Updated `x/cuda/lock` with portable lock directories (`$GPU_LOCKDIR`,
  `$XDG_RUNTIME_DIR/cuda-gpu-lock/lock`, or uid-owned `0700`
  `$TMPDIR/cuda-gpu-lock-<uid>/lock`), `<dir>.lease` `flock(2)` crash
  reclamation, `WithDevices`, `WithHostExclusive`, `Handle.Dirs`, `Disabled`,
  `Ensure`, and host-wide `Inherited` authorization across
  `CUDA_VISIBLE_DEVICES` children without self-deadlock.
- Updated `x/cuda/cudatest` with two-tier admission helpers: Tier-1
  (`RequireOwned`, `EnsureLock`, `IsolateCache`, `DeviceArchFor`,
  `ExactCompute`, `RequireFeature`, `RequireMemoryModel`) and Tier-2
  (`RequireBenchmarkOwned`, NVML `CheckDeviceIdle`).

### Sentinels, FFI/concurrency fixes & release gates

- Exported typed sentinel errors (`hotswap.ErrNoCheckConfigured`,
  `hostemu.ErrCompile`, `hostemu.ErrDeviceFault`), adopted `cuda.ErrUnsupported`
  in `x/obs` (`cudas2r`, `cudapmreg`, `cudapmpred`, `diag/mioprobe`) and
  `x/isa/sass` (`ControlDecodeError.Unwrap`), and switched
  `autonomous_pipeline`, `flight_bucket`, `hostemu_stage`, and
  `hotreload.IsContextPoisonError` to `errors.Is` and runtime
  SASS/observability admission.
- Fixed `x/cuda` `registerHost` GC retention of host `[]byte` across
  `cuMemHostRegister` lifetime, added a `-race` regression test for
  concurrent `Upgrader.snapshotForHandoff` and `MappedSlab.Close` in
  `x/cuda/handoff` (extending the `vmmarena`, `handoff`, and `nvtx` fixes
  landed in `v0.1.1`), and ensured deferred closes/finalizers run before
  `os.Exit`.
- Added `internal/cmd/hostgate` zero-GPU portability ratchet
  (`portability_allowlist.txt` with hard-banned rule enforcement and stale-entry
  checks), `race/nvidia` tier, and `scripts/modules.txt` / `scripts/gowork.sh`
  release plumbing.

### Packaging & scope notes

- `nvidia/x/cmd` remains untagged (`v0.1.3` covers `github.com/tmc/lib/nvidia`;
  `x/cmd` tagging awaits `v0.2.0`).
- `x/ir/lower.TestGoldenCensus` (`*.census.json`) and
  `x/compile/budget.TestKernelBudgets` (`testdata/census.jsonl`) remain
  `nvcc`/Docker CUDA 13.5-gated for fixture regeneration.

## v0.1.2

CI, dependency, and cross-architecture test-fix release for
`github.com/tmc/lib/nvidia`.

- Updated `github.com/ebitengine/purego` from `v0.11.0` to `v0.11.3` (includes
  the `v0.11.2` `fakecgo` `pthread_sigmask` fix and `v0.11.3` `linux/386` stack
  alignment fix).
- Decoupled `examples/` from `internal/cmd/hostgate`'s default workspace behind
  an opt-in `-include-examples` flag, aligned `hostgate`'s default workspace
  with `.github/workflows/nvidia.yml` (adding `cudaeval` and `cudalspmcp`), and
  updated CI accordingly.
- Fixed three Linux CI test failures: added `TestGeneratorLiteralsUniform` for
  `peakMMA`/`litmusTCGen05` in `internal/tmemaddr`, migrated 6 CUBIN readers
  from raw `debug/elf.NewFile` to `elfinspect.OpenCubin` for
  `x/host/elf.TestNoRawNewFile`, and eliminated arm64/amd64 FMA drift in
  `x/host/receipt.TestGateVectors`.

## v0.1.1

Bug-fix and packaging release for `github.com/tmc/lib/nvidia` (host-gated;
GB10 `sm_121a` native smoke qualification pending).

### FFI, bindings & library teardown

- Fixed arm64/amd64 darwin errno reads, `runtime.Pinner` pinning in `Open`/`Sym`,
  and thread-pinned `dlclose`/`dlerror` checking in `internal/ffi`.
- Reordered `Close()` across all 36 generated `*/init.gen.go` packages to clear
  `ready` and function pointers before unloading the shared library.
- Fixed GC pinning in `nvshmem.InitWithUniqueID`, TOCTOU unmap locking in
  `gdrcopy`, integer overflow bounds checking in `nvjpeg2k`, negative-error
  and `errno` reporting in `cufile` `Readv`/`Writev`, `Close()` reload safety
  in `driver/profiler.go` and `cudss/params.gen.go`, and callback-slot leaks in
  `cudss.SetLogFunc`.

### Silicon, compiler, native CUPTI & profiling

- Fixed `bar.sync` memory clobber in `x/tile/mega`, escaped `%%smid`/`%%globaltimer`
  in `x/tile/mega/worksteal`, added `"memory"` clobbers to `cp.async`/`ldmatrix`/
  `griddepcontrol.launch_dependents` inline PTX, tightened `tcgen05` and
  `blackwell_bwd` `__CUDA_ARCH__ < 1200` guards and `mbarrier`/`cvt.rs` PTX,
  fixed MLA FP8/FP4 quantization & Hadamard transforms, fixed FP8 NaN/subnormal
  quantization and `GenerateFP8CUDA` kernel naming, and guarded cross-split
  `-Inf` softmax merges and trailing Q8_1 lanes.
- Fixed `cupti_plan.h` `snprintf` stack overflow, post-`fork()` child `atexit`
  crash and multi-GPU primary-context draining in `cupti_agent.c`, `KIND_FINALIZED`
  payload overflow fallback, journal boundary EOF detection in `wire`, stale
  `SIGTERM` watcher guards in `x/obs/cudaprof`, and `l2MissReadWrite`
  `overCeiling` checks in `x/obs/cudaprof/limiter`.
- Hardened `x/fabric/weightdist` HTTP body/duration/lease limits, `tcpboot`
  error/close cleanup, and `x/compile/hotswap/stage` compiler flag validation.

### Higher-level `x/cuda` wrapper

- Fixed `Stream.Synchronize` locking with monotonic cleanup epochs (preventing
  premature unpinning of concurrent `AddCleanup` registrations), `Slice.FreeAsync`
  `ErrInUse`/device/release checks, `lock.Run` process-group isolation and
  release error propagation, `vmmarena` context/close/export safety, `graph`
  `Capture`/`CaptureTo`/`BucketManager` panic/Goexit safety, `Pool` guards,
  retryable `cuda.Init()`, `Kernel` shared-memory caching, `handoff.Upgrader`
  early-exit deadlock, `nvtx` `tableCUDA` callbacks and string pinning,
  `weightipc` context/lifecycle races, `mmap.MappedFile.Close` unregister
  failure handling, and `MappedAllocation.Close` context binding.

### Documentation & packaging

- Updated [README.md](README.md) with a tagged `go get` quick start and moved
  multi-module workspace instructions to `Developing locally`.
- Removed stale pre-release scratch notes from [VERSIONING.md](VERSIONING.md).
- Replaced inaccurate `"cgo-free dynamic loading"` wording in 9 binding
  `doc.gen.go` files and fixed `cublas` `[Handle.Close]` doc link.
- Aligned stale `x/*/doc.go` package comments/links and regenerated
  [x/README.md](x/README.md).
- Removed committed relative `replace` directives from nested `x/cmd` modules,
  repaired `x/cmd`, `x/cmd/cudaeval`, and `x/cmd/cudalspmcp` `go.sum` files,
  added a `nested-gomod` check to `hostgate`, switched workspace replaces to
  versionless paths, added `release/**` and `nvidia/v*` CI triggers, and added
  a standalone `GOWORK=off CGO_ENABLED=0 go build ./...` step to CI.

## v0.1.0

Initial release of `github.com/tmc/lib/nvidia` (requires Go 1.27.0 and sibling
modules `ebpfhost`, `egraphcore`, and `gguf` at `v0.1.0`).

### Binding packages (36)

Dynamic purego-based Go bindings for 36 NVIDIA libraries (recorded in
[upstream.json](upstream.json) and indexed in [README.md](README.md)):

- Core driver, runtime compilation, and management: `driver`, `nvrtc`, `nvvm`,
  `nvjitlink`, `nvfatbin`, `nvml`
- Math, deep learning, and quantum: `cublas`, `cublaslt`, `cublasmp`, `cudnn`,
  `cufft`, `curand`, `cusolver`, `cusolvermp`, `cusparse`, `cutensor`, `cudss`,
  `custatevec`, `cutensornet`, `cudensitymat`
- Profiling, sanitization, and telemetry: `cupti`, `sanitizer`, `dcgm`
- Collectives, fabric, and direct I/O: `nccl`, `ncclep`, `ncclll`, `ncclm2n`,
  `nvshmem`, `gdrcopy`, `cufile`, `fabricmanager`, `nscq`
- Compression and media: `nvcomp`, `nvjpeg2k`, `nvdec`, `nvenc`

### Higher-level packages (`x/`, outside the compatibility promise)

Hand-written packages under `nvidia/x/` are organized into 10 top-level
subtrees (`cmd`, `compile`, `cuda`, `fabric`, `host`, `ir`, `isa`, `nn`, `obs`,
`tile`), indexing 157 importable packages in [x/README.md](x/README.md) plus
CLI/MCP companion modules under `x/cmd` (`x/cmd`, `x/cmd/cudaeval`,
`x/cmd/cudahotswapmcp`, `x/cmd/cudalspmcp`).

Packages under `x/` are explicitly exempt from the `v0.1.0` compatibility
promise and may change or be removed in patch releases.

### API availability and versioning

- Adopted the single-API multi-version span policy ([VERSIONING.md](VERSIONING.md)):
  generated packages span a floor (CUDA 12.2 / driver r535 for toolkit
  libraries) to a ceiling (CUDA 13.5) on one `nvidia/v0.1.x` tag line, keeping
  plain Go names bound to their floor C symbols and adding newer suffixed
  versions as `V2`/`V3` symbols with `Has` predicates.
- Added per-package `api.gen.txt` records (36 packages) and the generated
  [CUDA-API.md](CUDA-API.md) availability table spanning CUDA 12.2 through
  CUDA 13.5, plus per-package `frozennames.txt` guards.

### Known v0.1.0 scope and limitations

- **Host-verified release:** Automated CI (`hostgate` and `./all.bash nvidia`)
  verifies formatting, cross-platform `go vet` (`darwin/arm64`, `linux/amd64`,
  `linux/arm64`), `CGO_ENABLED=0` builds, `x/README.md` inventory parity,
  upstream output provenance, and host unit tests. Native GPU and CUDA toolkit
  test suites are env-gated manual checks and are not run in host CI.
- **Native loading requires cgo:** `CGO_ENABLED=0` compiles and passes host
  tests cleanly, while inline FFI (`internal/ffi`) returns `ErrCgoDisabled`
  under `CGO_ENABLED=0` and requires `CGO_ENABLED=1` for native runtime library
  loading.
- **Provenance note (`nvml`):** In [upstream.json](upstream.json), 35 of 36
  binding packages have status `generation-reproduced`; `nvml` is recorded as
  `generation-partially-reproduced` (generated by `nvml-survey` with 12.2 floor
  and 12.3–13.5 history; see its `upstream.json` entry for full details).
- **SASS binary decoder tables:** `x/isa/sass/isa_sm*.gen.go` tables are
  omitted from release trees and generated locally on demand; when absent,
  `sass.Decode` returns `sass.ErrNoISATables`.
