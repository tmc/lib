# lib

Purego bindings and tooling for GPU compute: NVIDIA CUDA, Apple Metal, and the
OpenXLA/PJRT runtimes that sit on top of them. No cgo, no vendor SDK headers at
build time.

## Repository layout

There is no root module. Each directory below is an independent Go module.
The public repository has release tags for `nvidia` (`v0.1.0` through `v0.1.4`),
`nvidia/x/cmd/cudahotswapmcp` (`v0.1.0` and `v0.1.2`), `ebpfhost`, `egraphcore`,
`gguf`, and `treesitter`. Each tag starts with the module directory, as in
`nvidia/v0.1.4`. See the [tag ledger](scripts/tags.txt) for the commit of each tag.

| Module | Import path | Description |
|---|---|---|
| `nvidia` | `github.com/tmc/lib/nvidia` | Purego bindings for the CUDA driver, runtime, math libraries, NCCL, CUPTI, and Compute Sanitizer |
| `ebpfhost` | `github.com/tmc/lib/ebpfhost` | Linux tracefs uprobes and scheduler events |
| `rocm` | `github.com/tmc/lib/rocm` | Purego HIP runtime bindings |
| `apple` | `github.com/tmc/lib/apple` | Purego bindings for Metal, plus Metal capture and profiling |
| `openxla` | `github.com/tmc/lib/openxla` | Purego bindings for the PJRT C API |
| `hf/hftokenizer` | `github.com/tmc/lib/hf/hftokenizer` | HuggingFace tokenizer.json loading and encoding |
| `tpu` | `github.com/tmc/lib/tpu` | PJRT TPU plugin discovery and loading |
| `lm` | `github.com/tmc/lib/lm` | Language model loading and sampling helpers |
| `hf/hfsync` | `github.com/tmc/lib/hf/hfsync` | HuggingFace repository mirroring |
| `hf/hfcache` | `github.com/tmc/lib/hf/hfcache` | Model file lookup in the local HuggingFace hub cache |
| `lldb` | `github.com/tmc/lib/lldb` | Purego LLDB C API bindings |
| `treesitter` | `github.com/tmc/lib/treesitter` | Purego tree-sitter parsing bindings |
| `gguf` | `github.com/tmc/lib/gguf` | GGUF model container reading |
| `egraphcore` | `github.com/tmc/lib/egraphcore` | Backend-neutral e-graph storage, matching, scheduling, and extraction |
| `kernelsearch` | `github.com/tmc/lib/kernelsearch` | Beam and MCTS search over CUDA kernel schedule edits |
| `nvidia/x/cmd` | `github.com/tmc/lib/nvidia/x/cmd` | Command-line tools for CUDA profiling, binary inspection, vetting, binding generation, hot-swap, telemetry, and e-graph compilation |
| `nvidia/x/cmd/cudahotswapmcp` | `github.com/tmc/lib/nvidia/x/cmd/cudahotswapmcp` | MCP proxy for the CUDA hot-swap HTTP service |
| `examples` | `github.com/tmc/lib/examples` | Programs that span modules; not released |

Packages under a module's `x/` directory, such as `nvidia/x`, have an API that
is still moving. They will change without a major version bump.
`hf/hftokenizer` carries the same notice in its package documentation.

For host BPF and GPU observations, see [BPF support](nvidia/x/BPF.md).

## Usage

`go get` the specific module. `go get github.com/tmc/lib` fails by design,
because there is no root module.

```bash
go get github.com/tmc/lib/nvidia@latest
```

## Quick Demo (Bring Your Own Cubin)

Load a public-source Triton `sm_121a` cubin, verify its `.nv.info` launch ABI
and 6-clause SASS contract (including catching a 4-byte misaligned slice into a
128-bit `LDG.E.128` vector load), and run bounded SASS equivalence on any host
with no GPU or CUDA toolkit required:

```bash
cd examples && GOWORK=off go run ./nvidia/vet-triton-cubin
```

## Development

`go.work` is not checked in. Create one that uses the NVIDIA workspace modules
(adding workspace `replace` entries when developing against local changes across modules):

```bash
go work init ./ebpfhost ./egraphcore ./gguf ./nvidia ./nvidia/x/cmd ./nvidia/x/cmd/cudahotswapmcp
go work edit \
  -replace=github.com/tmc/lib/ebpfhost@v0.1.0=./ebpfhost \
  -replace=github.com/tmc/lib/egraphcore@v0.1.0=./egraphcore \
  -replace=github.com/tmc/lib/gguf@v0.1.0=./gguf \
  -replace=github.com/tmc/lib/nvidia@v0.1.0=./nvidia
```

Build and test a module from its directory:

```bash
cd nvidia && go build ./... && go test ./...
```

Native binary SASS decoder tables (`nvidia/x/isa/sass/isa_sm*.gen.go`) are not
part of public trees or release module archives; everything builds without them
(`sass.Decode` returns `sass.ErrNoISATables` and CLI tools fall back to `.sass`
sidecars or `nvdisasm`). To generate them locally from an `nvdisasm`-extracted
cache, run `go generate -run gensasstables ./x/isa/sass` inside `nvidia` (see
`nvidia/x/isa/sass/README.md`).

`nvidia`, `nvidia/x/cmd`, and `nvidia/x/cmd/cudahotswapmcp` carry no committed
relative `replace` directives; `nvidia` (`v0.1.0`..`v0.1.2`) and its sibling leaf
modules (`ebpfhost`, `egraphcore`, `gguf`) have published tags, while local
cross-module development resolves sibling modules through `go.work`. Leaf modules can also be checked without workspace
dependency selection:

```bash
cd ebpfhost && GOWORK=off go build ./... && GOWORK=off go test ./...
```

To vet every module, run `./all.bash` from the repository root. Leaf modules are
vetted standalone (`GOWORK=off`), while in-repo dependent modules use a
hermetic workspace over the tracked modules; modules whose local `replace`
targets are missing are reported as skipped, not passed.
