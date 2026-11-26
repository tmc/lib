# Cross-module tools

This unreleased module contains programs that span the repository’s modules,
including inference examples and benchmark tools. Local replace directives
resolve adjacent module checkouts. Run commands from this directory; commands
live under `x/cmd`.

```
go run ./x/cmd/profile2trace -spans host.spans.jsonl > host.pftrace
go run ./x/cmd/hostqualify -max-load 4
go run ./x/cmd/inferbenchhash model-directory
go run ./x/cmd/inferbenchcheck campaign.json raw-directory
```

`profile2trace` converts supplied host, Metal and Nsight traces to Perfetto.
Combining clocks requires explicit offsets; see its [README](x/cmd/profile2trace/README.md).
`hostqualify` checks observed host load and optional reference throughput.
It does not qualify a GPU, kernel, or the interval between observations.
`inferbenchcheck` validates matched benchmark receipts and their retained raw
set; declarations in a receipt do not independently prove physical execution.

`internal/inferbench` supplies matched campaign, provenance and lease helpers.
The package does not implement a model backend or acquire hardware.

## Retained GPUVis in llama-infer

Pass `-gpuvis-retained-bundle /path/to/capture.tar` when enabling HTTP serving.
Set `LLAMA_GPUVIS_TOKEN` and use `Authorization: Bearer <token>` on
`GET /debug/gpuvis`. The route is disabled by default.

The archive is an IKET TAR bundle containing `flight_ring.json` and
`gpuvis_capture.json`. The capture producer must write the decoded ring
timestamps and both window bounds in calibrated host monotonic nanoseconds.
The capture manifest has this shape:

```json
{"capture_id":"capture-1","device":"gpu-0","clock":"host_monotonic_ns","start_ns":1000,"end_ns":2000}
```

Use a bundle from a trusted capture producer. The route reads the retained
archive at startup and exports that capture's GPU timeline.
