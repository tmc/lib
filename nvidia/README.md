# NVIDIA bindings for Go

This module contains Go bindings for NVIDIA libraries, loaded dynamically with
[purego](https://github.com/ebitengine/purego), and higher-level packages under
[x/](x/README.md). The module requires Go 1.27 or later.

Building the bindings does not require NVIDIA headers. Running a native
operation requires the library and any devices, drivers or services that the
operation uses. Platform availability and build constraints vary by package;
cuFile, for example, is a Linux-only package.

## Packages

| Package | Binds | Use it for |
|---|---|---|
| [driver](driver/) | CUDA driver API (cuda.h) | contexts, memory, module loading, kernel launch, streams, events, graphs |
| [nvrtc](nvrtc/) | NVRTC | compiling CUDA C++ to PTX, cubin, LTOIR, or TileIR at runtime |
| [nvvm](nvvm/) | NVVM | compiling NVVM IR and libdevice to PTX or LTOIR |
| [nvjitlink](nvjitlink/) | nvJitLink | linking device code to cubin or PTX |
| [nvfatbin](nvfatbin/) | nvFatbin | packaging alternative CUDA device images into fatbinaries |
| [nvml](nvml/) | NVML | device enumeration, telemetry, and management |
| [cublas](cublas/) | cuBLAS | dense BLAS on device buffers |
| [cublaslt](cublaslt/) | cuBLASLt | lightweight matmul with algorithm selection |
| [cudnn](cudnn/) | cuDNN | deep-learning primitives |
| [cufft](cufft/) | cuFFT | fast Fourier transforms |
| [curand](curand/) | cuRAND | host APIs for random number generation |
| [cusolver](cusolver/) | cuSOLVER (dense) | factorizations and eigensolvers |
| [cusparse](cusparse/) | cuSPARSE (generic API) | sparse matrices and SpMV/SpMM |
| [cutensor](cutensor/) | cuTENSOR | tensor contractions, reductions, permutations |
| [cudss](cudss/) | cuDSS | direct sparse linear solves: analysis, factorization, solve |
| [cublasmp](cublasmp/) | cuBLASMp | multi-process, multi-GPU dense linear algebra over an NCCL process grid |
| [cusolvermp](cusolvermp/) | cuSOLVERMp | multi-process, multi-GPU dense factorization and solve |
| [custatevec](custatevec/) | cuStateVec (cuQuantum) | state-vector quantum circuit simulation |
| [cutensornet](cutensornet/) | cuTensorNet (cuQuantum) | tensor-network path finding and contraction |
| [cudensitymat](cudensitymat/) | cuDensityMat (cuQuantum) | many-body operator action and expectation values |
| [cupti](cupti/) | CUPTI | profiling and activity tracing |
| [sanitizer](sanitizer/) | Compute Sanitizer public API | host callbacks, instrumentation patch management, and callback-safe memory operations |
| [dcgm](dcgm/) | DCGM client library (libdcgm) | host-engine telemetry, entity and field discovery, health and diagnostics |
| [nccl](nccl/) | NCCL | multi-GPU collectives |
| [ncclep](ncclep/) | NCCL EP (`libnccl_ep`) | expert-parallel dispatch and combine |
| [ncclll](ncclll/) | NCCL LL buffer (`ll_buffer.h`) | low-latency buffer sizing and poisoning host API (fork extension; gate on `Has` predicates) |
| [ncclm2n](ncclm2n/) | NCCL M2N (`libnccl_m2n`) | mesh-to-mesh tensor resharding |
| [nvshmem](nvshmem/) | NVSHMEM host API (`libnvshmem_host`) | symmetric heap allocation and PE-to-PE communication; host calls only |
| [gdrcopy](gdrcopy/) | GDRCopy (`libgdrapi`) | mapping GPU memory into a process's address space |
| [cufile](cufile/) | cuFile (GPUDirect Storage) | direct file↔GPU I/O; Linux only |
| [nvcomp](nvcomp/) | nvCOMP (batched LZ4) | compressing and decompressing independent chunks on device |
| [nvjpeg2k](nvjpeg2k/) | nvJPEG2000 | JPEG 2000 decoding on device |
| [nvdec](nvdec/) | NVDEC (nv-codec-headers) | hardware video decoding: parser, decoder, surface mapping |
| [nvenc](nvenc/) | NVENC (nv-codec-headers) | hardware video encoding through the driver's function table |
| [fabricmanager](fabricmanager/) | NVIDIA Fabric Manager | NVSwitch fabric partitions |
| [nscq](nscq/) | NSCQ (`libnvidia-nscq`) | NVSwitch state, temperatures, NVLink port status and counters |
| x/... | — | idiomatic layer over the raw bindings; see the [generated package inventory](x/README.md) |

## Quick start

```sh
go get github.com/tmc/lib/nvidia@v0.1.5
```

```go
if err := nvml.Init(); err != nil {
	log.Fatal(err)
}
defer nvml.Shutdown()
count, err := nvml.DeviceGetCount()
```

## Loading libraries

The direct binding packages expose `Load(path)`, `Loaded()`, `Path()` and
`Close()`. A native call can trigger lazy loading. Use an explicit load when
you want to handle availability before starting a workflow. Consult each
package's loader documentation for its environment variable, search list and
supported platforms. Loading a library does not establish that every symbol,
device or operation is available.

`Has` and generated capability predicates check for individual symbols.
Functions with an error result report loading, missing-symbol or native-status
errors through that result. Wrappers without an error result can panic when a
library or symbol is unavailable. Inspect the function's signature and comment;
do not assume every operation follows one error convention.

`Close` is for controlled teardown. Release native resources first, and do not
close a library while other goroutines or callbacks may still use it.

Building and running host tests with `CGO_ENABLED=0` succeeds, but native
library loading requires `CGO_ENABLED=1`. The module's inline FFI loader
(`internal/ffi`) vendors purego's syscall trampoline and `dlfcn` loader without
`fakecgo`, so under `CGO_ENABLED=0` its `Open`, `Sym`, `Close`, and
`RegisterFunc` operations return `ErrCgoDisabled` instead of panicking at
package init.

## Native resources and errors

The raw bindings closely follow the C APIs. A returned handle usually needs an
explicit release operation; Go garbage collection does not release native
resources. Buffers, offsets, pointer lifetimes and synchronization remain the
caller's responsibility unless a particular helper documents otherwise.

Status-returning APIs translate failures to Go errors. Many packages expose a
`Result` type and named error constants; cuFile instead reports its structured
native status and also has byte-count-returning I/O methods. Use the package's
actual error types and codes with `errors.Is` or `errors.As` as appropriate.

The CUDA driver associates a current context with an OS thread. Raw context
workflows must keep related calls on that thread with `runtime.LockOSThread`.
The [cuda wrapper](x/cuda/) provides `Device.WithContext` for scoped operations.

## Examples and validation

Direct binding packages include `example_test.go` files. Examples requiring
NVIDIA libraries or devices illustrate native workflows; those without an
`Output:` directive are compiled but are not executed by `go test`. They do
not establish that the workflow has run successfully on a GPU. Read each
example's prerequisites before adapting it.

Examples with an `Output:` directive are executed and checked by:

```sh
go test ./... -run '^Example' -count=1
```

This command covers packages available on the current platform. It does not
exercise Linux-only cuFile on macOS, or opt-in hardware tests behind build
tags. Compilation, an unavailable-library return path and a successful native
workflow are different checks.

The [PTX/SASS trace example](../examples/nvidia/ptx-sass-trace/) demonstrates a
larger compile-and-launch workflow. The [x package inventory](x/README.md)
lists higher-level memory, compilation, graph and tracing helpers.

## Regeneration

[generate.go](generate.go) names every generated package as a `go:generate`
directive; `go generate` regenerates all of them. The recipe -- which generator
runs with which arguments -- lives in `nvgen`, in the generator repository
`tmc/libgen` (formerly `tmc/codegen`), because several packages use dedicated
survey commands rather than one generator. `nvgen -list` prints the recipes and
`nvgen -diff -output .` reports what a regeneration would change without
writing.

[upstream.json](upstream.json) records package inputs, and each package's
`provenance.json` records the arguments and input hashes its committed output
was actually generated from. Those are the two different questions: what a
package is supposed to be generated from, and what it was.

Generated API fixes belong in libgen; editing generated output alone loses the
fix on the next run. Preserve historical provenance and record which new
outputs were actually regenerated.

Use `-allow-api-removal` only for an intended, reviewed removal. An unexpected
removal can indicate a wrong header pin or generator command.

Native binary SASS decoder tables (`x/isa/sass/isa_sm*.gen.go`) are omitted from
public trees and release module archives, and generated locally on demand via
`go generate -run gensasstables ./x/isa/sass` from an `nvdisasm`-backed
`SASSGEN_CACHE`; see [x/isa/sass/README.md](x/isa/sass/README.md).
When absent, `sass.Decode` returns `sass.ErrNoISATables` and callers fall back
to `.sass` listings or `nvdisasm`.

## CUDA commands

Starting with v0.1.5, the CUDA commands use the library's version. The MCP
tools `cudaeval`, `cudahotswapmcp`, and `cudalspmcp` keep their own modules.
After the release, run this command to install the profiler.

```sh
go install github.com/tmc/lib/nvidia/x/cmd/cudaprof@v0.1.5
```

If your `go.mod` requires `github.com/tmc/lib/nvidia/x/cmd`, remove that
requirement when you upgrade. Otherwise Go can find the same command in
both modules and report an ambiguous import. Keep the existing package
paths in your `tool` directives.

```sh
go get github.com/tmc/lib/nvidia/x/cmd@none github.com/tmc/lib/nvidia@v0.1.5
go mod tidy
```

## Developing locally

To develop against a local checkout alongside the sibling repository modules
(`ebpfhost`, `egraphcore`, `gguf`, `treesitter`), initialize a workspace from
the repository root with
`go work init ./ebpfhost ./egraphcore ./gguf ./treesitter ./nvidia`.
The workspace includes the [CUDA commands](x/cmd/). If an older workspace
lists `./nvidia/x/cmd` separately, run `go work edit -dropuse ./nvidia/x/cmd`
at the repository root.

To build the profiler from this checkout, run `go install ./x/cmd/cudaprof`
from `nvidia`. To work on an MCP tool, add its directory to the workspace.
