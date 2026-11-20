# Route C: Combined Go + C++ libFuzzer with ASan, UBSan, and L2 Coverage

This package builds a single libFuzzer binary that combines three 8-bit counter
modules in one process:

1. **Go harness & runtime** built with `-tags=libfuzzer -gcflags=all=-d=libfuzzer -buildmode=c-archive`.
2. **C++ kernel & detsched L1 branches** compiled with LLVM `clang++ -fsanitize=fuzzer-no-link,address,undefined`.
3. **detsched L2 conflict-pair counters** registered via `#define EG_DET_LIBFUZZER 1`
   using `__sanitizer_cov_8bit_counters_init` and `__sanitizer_cov_pcs_init`.

Because `harness.go` decodes inputs with `fuzztape` and `kernelfuzz`
(`DecodeShape`, `DecodeFloat32s`, `RefTiledScaleFP64`, `RefRMSNormGridFP64`,
`CompareFP64`), Route C uses the exact same tape layout as Route E so crash
artifacts replay deterministically in Go.

All cgo/libFuzzer code is behind `//go:build libfuzzer && cgo` (and `target.cc`
carries `//go:build ignore`), so ordinary `go test ./...`, `CGO_ENABLED=0`,
cross-GOOS `go vet`, and `./all.bash` stay green without LLVM libFuzzer.

## Prerequisites

- Homebrew LLVM `clang++` (Apple Xcode clang does not ship `libclang_rt.fuzzer_osx.a`):
  `$(brew --prefix llvm)/bin/clang++` (or set `CLANGXX`).
- Optional `GOWORK` pointing at a workspace `go.work` when building against an
  unreleased sibling `github.com/tmc/lib/nvidia` checkout (left unset unless
  supplied by the caller).

## Building in Scratch

Keep all build outputs, corpora, and `crash-*` artifacts outside the git worktree.
If `OUT_DIR` is omitted, `build.sh` creates a temporary directory via `mktemp -d`:

```bash
OUT=/path/to/scratch/route-c

# K3 ragged-tile scale (buggy / fixed)
GOWORK=/path/to/go.work ./build.sh "$OUT" k3 0 "$OUT/fuzz-k3-buggy"
GOWORK=/path/to/go.work ./build.sh "$OUT" k3 1 "$OUT/fuzz-k3-fixed"

# K1 grid-reset race on detsched fibers + ASan + UBSan + L2 (buggy / fixed)
GOWORK=/path/to/go.work ./build.sh "$OUT" k1 0 "$OUT/fuzz-k1-buggy"
GOWORK=/path/to/go.work ./build.sh "$OUT" k1 1 "$OUT/fuzz-k1-fixed"
```

## Running and Replaying

Verify all three coverage modules register at startup:

```bash
"$OUT/fuzz-k3-buggy" -runs=0
# Expect: INFO: Loaded 3 modules (...)
```

Run K3 (buggy catches `heap-buffer-overflow` under ASan; fixed passes 50,000 runs):

```bash
"$OUT/fuzz-k3-buggy" -max_total_time=30 -artifact_prefix="$OUT/k3-"
"$OUT/fuzz-k3-buggy" "$OUT"/k3-crash-*   # deterministic ASan replay
"$OUT/fuzz-k3-fixed" -runs=50000
```

Run K1 (buggy catches FP64 mismatch on detsched fibers under ASan+UBSan+L2;
fixed passes 10,000 runs). Pass `-len_control=0 -max_len=128` so libFuzzer
immediately explores tapes past K1's ~48-decision Phase 1 prefix:

```bash
"$OUT/fuzz-k1-buggy" -len_control=0 -max_len=128 -max_total_time=30 -artifact_prefix="$OUT/k1-"
"$OUT/fuzz-k1-fixed" -len_control=0 -max_len=128 -runs=10000
```

Cross-engine replay of saved Route C crash artifacts in Go (`100/100` exact
`ScheduleHash` and FP64 mismatch match for K1, ragged shape + fixed FP64 check
for K3):

```bash
cd nvidia/x/cmd
GOWORK=/path/to/go.work \
  KERNELFUZZ_K3_CRASH="$OUT/k3-crash-<hash>" \
  KERNELFUZZ_K1_CRASH="$OUT/k1-crash-<hash>" \
  go test -count=1 -v ./internal/kernelfuzz/libfuzzer
```
