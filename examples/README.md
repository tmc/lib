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

On Linux CUDA serving with tensor parallelism set to two, pass
`-tp-gpuvis-window 30s` to record a finite live capture. Use the same bearer
token and select `GET /debug/gpuvis?rank=0` or `?rank=1`. Each rank reports
its CUDA device UUID, calibrated TP step spans, and host launch intervals
observed by the rank group. The route retains the capture after the window
ends. The ring keeps the newest 1,024 complete step pairs per rank and
reports overwritten records. The NCCL observer retains up to 8,192 host
launch intervals per rank and reports later in-window submissions as dropped.

For a rank-0 eager embedding profile on separate rank devices, optionally
pass `-tp-gpuvis-profile-dir` pointing at the injection worker directory.
The serving process uses its `CUDAPROF_SESSION` and adds an external CUPTI
correlation marker to those launches. The reader uses the worker's
`capture.journal` and `modules/` image store. An acquisition owner must
atomically publish `acquisition.json` with the same capture scope, launch
correlation and module record sequence, the loaded image's source/PTX/SASS,
and a sealed, loss-free serialized CUPTI PC batch and reason inventory.
The stock injection agent writes aggregate PC rows, so this feature requires
a separate serialized acquisition producer for those per-launch records.
The journal must end in a successful finalization record with zero losses.
To finalize while serving continues, configure the injector with
`CUDAPROF_FINALIZE_REQUEST` and create that request file after the acquisition
has drained. A clean journal frame boundary alone does not establish closure.

Prepare the publisher configuration offline from a retained `cudaprof`
capture and a JSON-encoded `cuptix.ReasonInventory` from the target CUDA
device. The capture must contain the loaded `ServeEmbed` module generation
with its CUDA source, PTX, CUBIN and SASS. Select the module by its recorded
ID. Use the injector session of the planned serving run.

```sh
llama-infer prepare-tp-gpuvis-publisher \
  -capture embedding.pprof -module "$MODULE_ID" -inventory inventory.json \
  -session "$CUDAPROF_SESSION" -device "$RANK0_CUDA_ID" -ordinal "$RANK0_ORDINAL" \
  -out-dir "$CONFIG_DIR"
```

`RANK0_CUDA_ID` uses `cuda:` followed by the 32 lowercase hexadecimal
digits of the CUDA UUID. The output binds the configuration to that identity,
the injector session and the retained module. The command uses no GPU and
refuses to replace an existing `publisher.json`. If the serving image or
native reason inventory has never been retained, collect those exact inputs
before preparing the publisher. A source rebuild alone cannot establish
which image the driver loaded.

Pass `-tp-gpuvis-publish -tp-gpuvis-publisher-config "$CONFIG_DIR/publisher.json"`
to let serving collect and publish the acquisition. When the configuration
path is omitted, serving reads `publisher.json` from the profile directory.
Keep stock PC sampling, PM sampling and graph lifecycle callbacks disabled.
The app makes one serialized sampling attempt around the first eligible
rank-0 embedding launch under matching CUPTI 13.x. The authorized route
publishes `acquisition.json` when the journal has finalized and the native
launch, CUBIN, reason inventory and samples agree. A native refusal,
unattributed samples or loss leaves the profile unavailable.
