# Repeated campaign runner

Run `cudaprof campaign` inside one existing `gpu-lock` hold. The runner refuses
an unset `GPU_LOCK_HELD` and does not acquire a nested lock. This declaration
cannot exclude GPU users that ignore the shared lock.

```sh
cudaprof campaign -o "$HOME/tmp/gemma-campaign" -manifest manifest.json \
  -base './reference input.bin' -target './candidate input.bin' \
  -blocks 6 -timeout 10m -expected-output expected.stdout \
  -stamp-file source=source.tar -stamp-file input=input.bin \
  -stamp-file model=model.manifest \
  -iteration-marker 'arg_reduce' \
  -base-expect-markers 33 -target-expect-markers 33 -skip-iterations 2 \
  -- --inject /path/to/agent.so
```

The capture flags after `--` apply to every profiled run.
`-base-capture-flags` and `-target-capture-flags` add an arm's own, for a
comparison whose change is the profiler configuration: with the same
command for both arms, `-target-capture-flags '--args'` measures args-on
against args-off. Do not set an agent switch in a command (`env
CUDAPROF_ARGS=1 ...`): capture exports its own value, and a capture whose
agent reports another fails its run.

The example describes a future run, not a collected experiment. Supply exact
expected stdout and stamps for the actual source, input and optional model.
A model manifest stamp verifies its bytes; it does not recursively hash the
files named by a manifest. Command strings are split without shell expansion.
Wrapper commands such as `env` stamp that wrapper executable; stamp scripts
and downstream executable files explicitly when using wrappers.

Each independent block runs reference, target, target, reference. Every arm
runs once profiled and once as an ordinary process, with ordinary/profiled
then profiled/ordinary order balanced within each arm. Each launch has its own
timeout. There are 3–100 blocks, 6 by default, and a maximum one-hour
per-launch timeout. Fewer than 6 qualified blocks leave the effect and the
overheads UNMEASURED.
`-domain` selects the submission record the shape gate links each kernel
through. `launch`, the default, links each kernel to the launch record it
has: in a PyTorch capture the framework's kernels have only a runtime
record (cudaLaunchKernel) and cuBLAS's only a driver one (cuLaunchKernel),
so `-domain=driver` or `-domain=runtime` alone leaves part of every step
unlinked. Should both domains hold a kernel's ID, the runtime call is the
link. The runner records the selected domain and never falls back to
another to make a missing relationship match.

Source, input, command binary, additional stamps and expected output are hashed
before the campaign and checked before and after every launch. The manifest
preflight, inherited-switch refusal, postflight and verdict are the harness
rules in the [README](README.md#harness-rules); a refused preflight writes
`campaign.json` with `refused` and runs nothing. The inherited
environment is recorded as a digest; capture files also retain the collector's
actual target environment receipt. Environment values are not published.

The shape gate (`-shape-gate=nvtx`, the default) matches each block's
kernels by their NVTX application metadata (see the shape package). When
no kernel in either steady window of the first block whose runs all pass
carries any, the gate has nothing to match on: the campaign stops after
that block, records why in `stopped`, and its verdict is UNQUALIFIED, not
FAIL, since no shape differed. `-shape-gate=none` runs every block with
the gate declared off and measures the effect; its verdict is UNQUALIFIED
at best, never COMPLETE. A workload whose kernels carry the metadata is
gated kernel by kernel. A kernel seen once per identity matches one to one;
an identity repeated within one range, like the nine identical FFT launches
of one cuDNN backward call, matches as a multiset, equal counts per raw
symbol in both arms. A count that differs, or an identity only one arm
has, is a shape difference and fails the block. A kernel unmatched for want
of evidence (no launch record or NVTX range, or a repeat whose raw symbols
differ) is not one: when every unmatched kernel is of that kind and both
arms leave the same such kernels, the block is measured, its
`shape_unevaluable` gives the counts per reason, and the verdict is
UNQUALIFIED at best. Unequal sets of such kernels fail. `nvtx_injection` records, per arm, whether capture could
arm NVTX injection (see the README); an arm that could not is named in
`stopped`, the usual reason no kernel carries metadata.

The iteration gate checks that every steady iteration launched the same
number of kernels. When the workload's NVTX step ranges carry a token
(`cudaprof:v1 {"token":N,...}`), one step per marker and on every kernel
in the steady window, each kernel counts in the step its launch call was
made in; otherwise it counts in the iteration its device start falls in.
Each profiled run's `iteration.boundaries` says which (`nvtx-step` or
`device-start`), and `step_fallback` why steps were not used.

Device timestamps are also checked against each stream's submission order
(`iteration.stream_order`): no kernel may start before one submitted ahead
of it on its stream, submission order being the correlation ID order.
CUPTI's delivery order is not submission order: in three of step 7's
campaign B captures it went back in correlation ID 6 times on the busiest
stream, while correlation order had no inversion in 23 of the 24. Kernels of one
graph launch share an ID and are not ordered among themselves. An
inversion whose two starts enclose a boundary the gate uses (a steady
iteration's marker under `device-start`, an edge of the steady window
under `nvtx-step`) would move a kernel between iterations, so the gate
cannot be judged: the run errors with "device timestamps violate stream
order" and the counts, the verdict says so, and it is INCOMPLETE, never a
kernel-count FAIL and never COMPLETE. Inversions that cross no boundary
move nothing between iterations; the receipt counts them and their worst
magnitude, whatever their size, and the verdict is unchanged. Kernels that
start before their predecessor ends but not before it starts are not
inversions: programmatic dependent launch allows that overlap.

Individual stdout, stderr, collector warnings and captures are retained, as
`block-NNN-POS-MODE.stdout`, `.stderr`, `.pprof` and `.collector.log`
beside `campaign.json` (see "Files each command writes" in README.md). Any
process error, output mismatch, artifact change, incomplete capture, failed
iteration count/stationarity gate, or unqualified shape comparison excludes
the whole block. Both paired shape comparisons use only kernels inside the
retained steady iteration window. Work crossing either selected window edge
is refused rather than clipped or silently omitted. Failed blocks and reasons remain in
`campaign.json`. Each run's `outcome` is passed, failed (a check failed on
evidence) or errored (it did not finish); the verdict counts them per arm,
`base/ordinary`, `base/profiled`, `target/ordinary` and `target/profiled`,
each planned for two runs a block. An interval needs a measured effect.
`campaign.json` goes to stdout; the summary lines, ending in the verdict,
go to stderr. The exit status is zero only for VERDICT COMPLETE with a
measured effect.

The device-window effect compares the block's two target steady device windows
with its two reference windows. It is separate from summed kernel duration.
The deterministic percentile bootstrap resamples whole independent block
effects, not launches, and reports a conditional 95% interval. Its unverified
assumption is independent exchangeable blocks; ABBA removes linear within-block
drift but does not prove that assumption. Ordinary/process control ratios
measure end-to-end launch, injection and collection overhead. They do not
isolate kernel overhead or establish a slowdown cause.

CPU-only orchestration and refusal tests:

```sh
cd nvidia
go test ./x/cmd/cudaprof -run '^TestCampaign' -count=1
```

For the checked-in Go/Python control wrappers, build the Go wrapper with a
dynamic loader so preload injection can observe its parent generation:

```sh
cd nvidia
CGO_ENABLED=1 GOWORK=off go build -ldflags=-linkmode=external \
  -o "$HOME/tmp/spin-go-dynamic" ./x/cmd/cudaprof/testdata/spin-go
readelf -l "$HOME/tmp/spin-go-dynamic"
```

The ELF must contain an `INTERP` segment. An ordinary static Go wrapper can
launch a finalized native child while leaving no matching parent injection
handshake; that capture stays refused. Dynamic linking permits the parent
bootstrap and does not relax handshake/finalization requirements. Instrument
application ranges in the native submitting thread, and stamp the native child
binary as an additional artifact. A successful CPU wrapper build is not a GPU
capture validation.

Excluded blocks omit delivery and overhead effects rather than report zero.
A qualified block's unavailable overhead arm is null, never a measured zero.

## Optimizer proposals

Build `cudaprof` and `cudavet` from compatible revisions. Materialize the
proposal's candidate PTX and use `campaign_args` in the optimizer plan to
specify the ordinary campaign flags. Supply `-stamp-file base_ptx=PATH` and
`-stamp-file target_ptx=PATH`. Pass each PTX path as a separate argument in
that arm's workload command. Both arms use identical workload and capture
arguments apart from the artifact path. For preassembled workloads, retain both PTXs,
add `base_cubin` and `target_cubin` stamps, and pass the corresponding
cubin as a workload argument. The baseline cubin must match the plan.
When the plan predates candidate assembly, the campaign freezes the
candidate cubin digest before any launch. Use a preassembled cubin when
the capture cannot identify the exact PTX bytes as the loaded image.

Use equal expected marker counts, at least six blocks, and the NVTX shape
gate. Use `--metrics off` for timing and leave PC and PM sampling disabled.
A profiled run must retain GPU identity and enough module data to
identify the loaded image of the planned kernel in its steady window.
Start the campaign from an existing GPU lock with exactly one
CUDA-visible GPU. The optimizer verifies the inherited owner before and
after each launch.

```sh
cudaprof optimizer-campaign -native -plan plan.json
```

Export is host-only. For each profiled timing trial retain a distinct,
isolated diagnostic capture of the same command, device, launch geometry,
and loaded image with single-pass counters. The diagnostic workload must
write a fresh SHA-256 of its deterministic output through the capture's
`--output-digest-file`, matching the timing workload's stdout oracle.
Use `--stamp-device` to retain device identity. The diagnostic capture
requires a bound isolation receipt with known completion and device UUID.
Produce the matched report with `cudaprof kernel trial`:

```sh
cudaprof kernel trial -kernel KERNEL -arch TARGET -module-sha256 MODULE_SHA \
    diagnostic.pprof > limiter.json
```

List captures and reports in original A/B/B/A order. Use the timing
capture digest from `campaign.json` and SHA-256 of the exact report file.
Relative paths resolve beside the attachment manifest.
The manifest has this shape, with one entry per profiled trial.

```json
{
  "campaign_sha256": "<SHA-256 of campaign.json>",
  "device_name": "<GPU model from the captures>",
  "driver_version": "<driver version from the captures>",
  "cuda_version": "<CUDA runtime version, or CUDA driver API version>",
  "trials": [
    {
      "capture_sha256": "<SHA-256 of the matching timing capture>",
      "diagnostic_capture": "<path to the corresponding counter capture>",
      "report": "<path to the matching kernel report>",
      "report_sha256": "<SHA-256 of the exact report bytes>"
    }
  ]
}
```

```sh
cudaprof campaign-evidence -plan plan.json -campaign runs/campaign.json \
    -reports reports.json > bench.json
```

Keep the plan's paths and executables accessible at export, including the
output oracle and artifact stamps. The exporter reopens each capture to
recover its timing and verify the measured image. It rebuilds each
limiter report from its retained diagnostic capture and compares the
command, executable, output digest, device and launch geometry against
the timing run. Pass `bench.json` and the original limiter report files
to the optimizer evaluator, with reports in per-arm trial order.
