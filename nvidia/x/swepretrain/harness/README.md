# swepretrain/harness

Reproducible benchmark, 8-phase roofline, and Tier 2 correctness-gate harness for the GB10 Qwen3-130M speedrun (`PROTOCOL.md`).

All Go code in this package is pure Go (`CGO_ENABLED=0`, stdlib only) and completely disjoint from `qwen3/`.

## GB10 Unified-Memory Safety Guard

On NVIDIA GB10 (`sm_121a`, 128 GB unified memory), CUDA allocations escape `systemd` `MemoryMax=48G`. Every GPU invocation **must**:
1. Run under `systemd-run --user --scope -p MemoryMax=48G ~/ml-explore/bin/gpu-lock --`.
2. Enforce `torch.cuda.set_per_process_memory_fraction(0.35)` (~44 GB) in Python arms and `DefaultMaxVRAMBytes` (`36 GiB`) in Go arms.

## 1. Tier 2 + 2-RED-Mutation Correctness Gate

Build the `linux/arm64` native test binary on host and execute under `gpu-lock` on `dgx`:

```sh
# Host pre-flight (gofmt, cross-GOOS vet, race tests)
CGO_ENABLED=0 go vet ./nvidia/x/swepretrain/...
GOOS=linux GOARCH=arm64 CGO_ENABLED=0 go vet ./nvidia/x/swepretrain/...
go test -race ./nvidia/x/swepretrain/...

# Build native test binary
GOOS=linux GOARCH=arm64 CGO_ENABLED=0 go test -c -o /tmp/qwen3.test ./nvidia/x/swepretrain/qwen3

# Execute on dgx (runs unmutated GREEN + DisableDocBoundaryReset RED + NewtonSchulzSteps=4 RED)
ssh dgx 'systemd-run --user --scope -p MemoryMax=48G ~/ml-explore/bin/gpu-lock -- \
  env SWE_PRETRAIN_NATIVE=1 SWE_PRETRAIN_BF16_FIXTURE_DIR=~/swe-pretrain-gb10/fixture_bf16_prod_32k \
  ~/swe-pretrain-gb10/step7/qwen3.test -test.v -test.run "^TestBF16NativeLossMatch$" -test.timeout 15m'
```

## 2. Full 8-Phase `cudaprof roofline` Roll-Up

`BuildRoofline8Phase` turns a `cmd/swepretrain --profile` JSONL log into the 7-device-phase + explicit host-gap residual (`< 20 ms`) JSON consumed by `cudaprof roofline`:

```sh
cudaprof roofline -in phases_full8.json -gpu "NVIDIA GB10" \
  -json roofline_full8.json -svg roofline_full8.svg -html roofline_full8.html
```

## 3. 5-Block ABBA Interleaved Benchmark (`scripts/run_abba.py`)

Runs `5 x (A_py, B_go, B_go, A_py)` (`10 + 10` samples, `2` untimed warmup + `3` timed steps/sample) in one `gpu-lock` session and emits `abba_samples.jsonl` + `abba_summary.json` (which can also be independently audited with `harness.EvaluateABBA`):

```sh
ssh dgx 'systemd-run --user --scope -p MemoryMax=48G ~/ml-explore/bin/gpu-lock -- \
  ~/swe-pretrain-gb10/.venv/bin/python3 run_abba.py \
  --blocks 5 --steps 3 --go-commit <commit> --out-dir ~/swe-pretrain-gb10/runs/abba_<commit>'
```
