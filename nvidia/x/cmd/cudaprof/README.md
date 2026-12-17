# cudaprof

Cudaprof records a CUDA program's device timeline with CUPTI and reads
the result: kernel totals and source through upstream pprof, idle gaps,
per-op duration comparisons, the
verdict of an ABBA timing campaign, and a Perfetto trace.

```sh
cd nvidia
go install ./x/cmd/cudaprof
go generate ./x/cmd/cudaprof   # Linux with CUDA only: builds cupti_agent.so into GOBIN or GOPATH/bin
```

| Command | Needs |
| --- | --- |
| `capture`, `ab`, `campaign` | Linux, an NVIDIA driver, and `cupti_agent.so` built against the CUDA toolkit's CUPTI (CUDA 13.4 validated; CUDA 12 build limits are recorded below; the agent refuses a runtime of another major version). Tested on an NVIDIA GB10 (arm64, SM 12.1) with CUPTI 13.0. Follow-up native controls used CUPTI 13.4 and driver 580.173.02; see [validation limits](evidence-validation.md). |
| `gaps`, `compare`, `compare-nsys`, `fleet`, `whatif`, `outliers`, `repro-kernel`, `processes`, `launches`, `graphs`, `graph-lint`, `overhead`, `shape-compare`, `comparison-summary`, `counter-receipt`, `correlate`, `overview`, `dependency`, `memory`, `iterations`, `qualify`, `export`, `export-compare`, `view`, `-top`, `-http`, `version`, `help` | Any OS. No GPU, no CUDA. |

Where the capture runs there may be no Go toolchain and no checkout; see
[Building the agent without Go](#building-the-agent-without-go). To find
which command reports a figure, see [Time by kernel](#time-by-kernel).

`finalize` runs beside a `capture` in progress, on the same host. `probe`
additionally needs native CUDA/CUPTI for its controlled workload. Run
`probe` and `campaign` inside an existing shared GPU lock.

A capture is one `.pprof` file: a pprof profile of device time that also
embeds `capture-status.json`, the per-record journals, the module images
and `capture-provenance.json`. `cudaprof -extract newdir run.pprof` writes
them out. A module image is kept up to `--capture-file-bytes` (64 MB by
default); when the total budget runs out, module images are dropped
before any journal.

## Capture

```sh
cudaprof capture -o run.pprof -- ./app -n 100
```

The agent is found beside the cudaprof binary or in GOBIN; otherwise pass
`--inject path/to/cupti_agent.so` or set `CUDAPROF_INJECT`. Exit status is
the target's own when it fails, 128 when a signal killed it, and 2 when the
target succeeded but the capture is incomplete. An existing `-o` file is
kept and the capture refused unless it holds no activity records.

### Building the agent without Go

The cudaprof binary carries the agent's C sources. On a machine with a C11
compiler and a CUDA toolkit with CUPTI, and neither Go nor git:

```sh
cudaprof agent -build -cuda-home /usr/local/cuda -o agent    # compiles agent/cupti_agent.so
cudaprof capture --inject agent/cupti_agent.so -o run.pprof -- ./app
```

Without `-build`, `cudaprof agent -o agent` only writes the sources and
`agent/build.sh` and prints the compiler command, so the build can run
later or elsewhere:

```sh
CUDA_HOME=/usr/local/cuda sh agent/build.sh
```

`build.sh` is POSIX sh and also needs `sha256sum` or `shasum`. It reads
`CC`, `CUDA_HOME`, `TARGET` (`x86_64-linux` or `sbsa-linux`, this machine's
by default) and, for a CUPTI installed outside the toolkit, `CUPTI_INCLUDE`
with `CUPTI_LIB`. Both paths refuse, before running the compiler, when the
compiler or `cupti.h` is missing. Neither sets a runtime search path:
`libcupti.so` must be on the loader path when the capture runs, for example
`LD_LIBRARY_PATH=$CUDA_HOME/targets/$TARGET/lib`.

An agent built this way is stamped `sources-` and a SHA-256 of the
sources it was compiled from, where `build_agent.sh` stamps a git commit.
`cudaprof agent -revision` prints the stamp of the sources a cudaprof
carries, and capture accepts a `sources-` agent only with that stamp: the
agent and the cudaprof then hold the same agent sources, whatever commit
each was built at. `build.sh` computes the stamp from the files beside it,
so an agent built from edited sources is refused. `ab` and `campaign`
check the agent against a manifest's git revision and do not accept a
`sources-` agent.

Established on an NVIDIA GB10 (arm64) with the CUDA 13.5 toolkit and gcc:
both paths built the agent and a capture with it recorded the stamp. On
x86_64 the command is the same with `targets/x86_64-linux`; that build has
not been run.

### Capturing part of a run

By default collection runs from the first CUDA call to exit. To collect a
region, bracket it in the target with the profiler API:

```sh
cudaprof capture --capture-range=cudaProfilerApi -o region.pprof -- ./app
```

Collection opens when `cudaProfilerStart` (or `cuProfilerStart`) returns
and closes when `cudaProfilerStop` (or `cuProfilerStop`) is entered.
Synchronize before the stop: the range closes at the call, not when queued
work finishes. Start and stop may repeat; each pair becomes one phase.
Name the phases and select one with `kernels -window` or `compare -window`;
see Capture windows under Kernels.

`--finalize=profiler-stop` publishes the capture at the first stop instead
of at exit. A Go program leaves through `exit_group`, which runs neither the
agent's atexit handler nor its destructor, so a Go target needs it:

```sh
cudaprof capture --capture-range=cudaProfilerApi --finalize=profiler-stop \
	-o step.pprof -- ./gomodel -steps 8
```

```go
import "github.com/tmc/lib/nvidia/driver"

warmup()
if err := driver.ProfilerStart(); err != nil {
	return err
}
step()
if err := driver.CtxSynchronize(); err != nil {
	return err
}
if err := driver.ProfilerStop(); err != nil {
	return err
}
```

`--finalize=profiler-stop` ends the capture at the first stop, so do not
use it with a target that stops and starts again.

On linux, `--finalize=exit-group` finalizes a Go target without changing
it: a seccomp filter holds the target's `exit_group` until the capture is
published, then lets the process exit with its own status. The filter sets
`no_new_privs` and is inherited by children, and a child that outlives the
target has its `exit_group` fail with ENOSYS.

A target that dies of a fault ends the capture before any finalization.
`--crash-trace=N` has the agent keep the target's last CUDA API calls and,
on SIGSEGV, SIGBUS, SIGILL, SIGFPE or SIGABRT, write the last N of them to
the target's standard error before the process dies with the same signal:

	cudaprof: signal 11 at 0x8 on thread 4121; last 3 of 9 CUDA API callbacks, oldest first:
	cudaprof:   15us before, tid 4121 driver cbid 307 enter correlation 4 cuLaunchKernel

Every API call then passes through an agent callback, and a Go target that
faults in C code dies without its own traceback. The capability record's
`crash_trace` says whether the handler was armed.

From C, include `<cuda_profiler_api.h>`, link `-lcudart`, and call
`cudaProfilerStart()` / `cudaDeviceSynchronize()` / `cudaProfilerStop()`.
From Python, call the driver entry points through
`ctypes.CDLL("libcuda.so.1")` on a thread with a current context, and check
the return: a nonzero result means the edge was recorded but the driver
refused the call.

### Capturing a target that starts other processes

Every process that loads the agent writes its own journal; the capture is
all of them. A process is one *generation* (a pid, and a number that
changes if the pid execs again). `cudaprof processes run.pprof` lists them:

	process completeness: NOT complete: pid 45 killed-with-records (2 record(s) flushed, no finalized record)
	run_completeness partial, outcome not-finalized, selection all
	finalized 1, killed-after-finalize 0, killed-with-records 1, empty 2, failed 0, unselected 0
	ROLE    PID  STATE                SELECTED  TRIGGER     RECORDS  ACTIVITY  END             COMMAND
	target  41   empty                yes       controller  6        0         signal SIGKILL  -
	child   42   finalized            yes       controller  7        3         -               -
	child   44   empty                yes       -           2        0         -               -
	child   45   killed-with-records  yes       -           5        2         -               -

COMMAND is filled on linux, and elsewhere under `--processes=cmd:`.

| State | Journal | Qualifies |
|---|---|---|
| `finalized` | ends in a finalized record and holds device work | yes |
| `killed-after-finalize` | finalized, and the target then died by SIGKILL | yes |
| `empty` | no device work: finalized without a kernel, copy or set record, or no finalized record and the process ran no CUDA | yes |
| `killed-with-records` | no finalized record (or cut mid-record), and the process had device work | no |
| `failed` | the agent failed to load, reported a failure, or the journal is not this capture's | no |

One selected generation that does not qualify makes `run_completeness`
`partial`: the records of the generations that finalized stay in the
capture and its totals, and the one that did not is named. That holds
whichever process it was, the target included. When no generation with
device work finalized there are no records to keep: the run is `partial`
or `failed` with `activity_records` 0. `compare`, `gaps`, `iterations`, `qualify`,
`correlate`, `dependency`, `memory`, `advise`, `campaign` and the export
comparisons refuse the capture, naming the pid and its state. Only
`compare -allow-partial` reads it, and then only as a labelled partial
comparison (see Compare): the lost records are the ones CUPTI held when
the process died, and nothing says how many there were.

`empty` is proved, not assumed, and there are two proofs. A generation
that finalized says what it held: with no kernel, copy or set record it
initialized CUDA, or did not, and launched nothing (`no_device_work` in
`worker_generations`; its disposition is still `finalized`). A generation
that did not finalize is empty only by the agent's `device_active` note,
written the first time CUPTI asks for a buffer: a journal with no such
note, from an agent whose capability record says it writes one, ran no
CUDA. A launcher, a tokenizer or a shell killed with SIGKILL is `empty`
and costs nothing, however many there are, and so is a process that
finalized with nothing to show. Neither is ever a failure of the capture.

A process that initialized CUDA and was killed without finalizing is
`killed-with-records` even when its journal holds no activity record:
CUPTI delivers records when it flushes, so nothing flushed is not nothing
recorded. On GB10 two workers killed this way had 0 records in their
journals and had each launched about 3000 kernels.

Under the default preload injection every process the target starts is a
generation, a shell's `dirname` and `sleep` included. One that exits
normally or is killed is `empty`.

The status carries the same account as `process_completeness` (schema 1:
the six counts, `complete`, `reason`, `target_end_monotonic_nanos`, and
`generations` with `process`, `generation`, `role`, `command`, `state`,
`selected`, `disposition`, `finalize_trigger`,
`finalize_monotonic_nanos`, `records`, `activity_records`,
`device_active`, `end`, `failure`). The two times are on one clock,
CLOCK_MONOTONIC: the stamp of each generation's finalized record, taken
after CUPTI was flushed, and the moment the controller's wait for the
target returned, which is an upper bound on when the target ended. `cudaprof processes -json` prints it, and derives it from
`worker_generations` for a capture written before the block existed.

Three flags decide which processes are in the capture:

- `--inject-mode=cuda-injection` loads the agent only in a process that
  calls `cuInit`. A process that never does has no generation at all.
- `--processes=target` or `--processes=cmd:REGEXP` selects generations.
  The target is always selected; `cmd:` adds each child whose command line
  matches. An unselected generation is listed with `selected: false` and
  its journal stays attached, but its records are in no total, `compare`,
  `gaps` and `iterations` skip its journal, and how it ended costs nothing.
  The controller reads the command line while the process runs, so a child
  that exits within 20 ms of starting matches no pattern. On linux it reads
  it again about once a second while the process runs and keeps the last,
  so a process that renames itself (setproctitle) is reported by its new
  name. A pattern selects a generation when either its first or its last
  command line matches. A pid that another process has taken since is not
  read again.
- `--follow-children=false` leaves children's records out of the totals
  but still requires each of them to qualify.

A child that forks without exec is not profiled and has no generation: the
agent disowns itself in the fork child.

### Finalizing before a kill

A process finalizes its journal on its own when it exits through libc,
receives a SIGTERM it has not rehandled, or reaches the trigger
`--finalize` names. A framework that ends its workers with SIGKILL gives
it none of those, and SIGKILL cannot be handled. `--finalize-request`
makes the finalize the controller's:

```sh
cudaprof capture --finalize-request=/run/bench/finalize \
	--summary=/run/bench/summary.json -o serve.pprof -- ./launch_server &

run_benchmark                              # the measured work
cudaprof finalize /run/bench/finalize      # every process finalizes; exits 0 or 2
kill -KILL -- -"$server_pgid"              # now costs nothing
wait
```

1. `cudaprof finalize PATH` creates PATH. Sending the controller SIGUSR1
   does the same, and so does `--finalize-after=DURATION`, by itself,
   that long after the target starts.
2. Every agent of the capture sees the request within 20 ms, flushes CUPTI
   and closes its journal with finalize trigger `controller`. The processes
   keep running.
3. The controller waits, up to `--drain-timeout`, until every running
   process has acknowledged, then writes its receipt to `PATH.done`:
   `{"schema":1,"source":"file","finalized":[...],"pending":[...],"ended_unfinalized":[...],"complete":true}`.
   `cudaprof finalize` waits for the receipt, prints it, and exits 2 when
   `pending` is not empty or no controller answered within `-timeout`.

The three triggers are one mechanism with three sources, named in the
receipt: `file`, `signal`, `timer`. None of them can be pre-empted by the
target, because none passes through it. `--finalize-after` needs no path
and no caller: `cudaprof capture --finalize-after=60s -o serve.pprof --
./launch_server` captures the server's first minute and is whole when the
server is killed an hour later. Its receipt is in the status as
`finalize_request`, and in `PATH.done` as well when `--finalize-request`
is also given.

A capture whose receipt is complete is whole whatever happens to its
processes afterwards: the target's SIGKILL is reported, `capture_success`
stays true, the target is `killed-after-finalize`, and `capture` exits 0.
Without the request the same kill leaves each process with device work
`killed-with-records` and the capture refused: `capture` exits 2 (128 when
the target itself was killed) on a line naming the pids.

What it does not do:

- Collection ends at the request. Work after it is not in the capture, and
  a process that starts after it finalizes at once and records nothing. To
  keep collecting and bound the loss instead, use `--flush-interval` with
  `--recover-unfinalized`.
- A process in `pending` did not answer: it is stopped, its agent predates
  the request (capability `finalize_request` absent), or it is inside a
  CUPTI call longer than the timeout. Do not kill yet; ask again or raise
  `--drain-timeout`.
- A process that died before the request is in `ended_unfinalized`, and
  what that cost is in `process_completeness`.
- PATH must not exist when the capture starts; `capture` refuses rather
  than finalize at the first CUDA call.

The rule for how a target ended is per process. A capture is refused
when a generation that had device work ended without finalizing. The end
of a process that held none of the capture, and of any process after every
generation finalized, is recorded and refuses nothing:

| The target | Its own generation | Capture | `capture` exits |
|---|---|---|---|
| exited 0 | any | whole | 0 |
| died by SIGKILL after every selected generation finalized | finalized or empty | whole | 0 |
| ended any way after a complete controller receipt | finalized or empty | whole | 0 |
| died by SIGTERM, which finalized it | finalized | whole | 0 |
| crashed or exited nonzero | none, or empty | whole | the target's status |
| crashed or exited nonzero | finalized with records | refused: `target-failed` | the target's status |
| ended any way | killed-with-records, or any selected generation is | refused, naming the pid | 128 or 2 |

SIGKILL cannot be caught, so a finalized record beside it was written
first, whichever trigger wrote it. A crash is different: under
`--finalize=exit-group` the crash is what reached the finalizer, so a
target that held records and crashed covers its run only until then. A
launcher that held nothing and crashed lost nothing; it is still a failed
command, so `capture` exits as it did and the capture stays `collected`.

`compare` says which of these it accepted beside the side it read, as
`target_end` in its JSON:

	target died by SIGKILL after all generations finalized (the last finalized 1.058s before the target's end was observed)

The interval is `target_end_monotonic_nanos` less the latest
`finalize_monotonic_nanos` of a selected generation. It is evidence, not
the rule: a process that finalizes on its way out of a crash also
finalizes before it ends.

### Tensor-parallel servers

A multi-rank inference server (for example SGLang or vLLM with TP workers)
spawns per-rank worker processes and its supervisor often shuts them down
with SIGTERM followed by SIGKILL. Capture every rank cleanly by loading the
agent only in CUDA processes, opening the profiler range across all ranks,
and finalizing through the controller before stopping the supervisor:

```sh
cudaprof capture \
	--inject-mode=cuda-injection \
	--capture-range=cudaProfilerApi:global \
	--finalize-request=/run/tp/finalize \
	-o tp.pprof -- ./launch_tp_server &
server_pid=$!

# 1. Start profiling and drive steady-state load.
curl -sf -X POST http://127.0.0.1:30000/start_profile
run_benchmark
curl -sf -X POST http://127.0.0.1:30000/stop_profile

# 2. Finalize every rank's journal before supervisor SIGTERM/SIGKILL.
cudaprof finalize /run/tp/finalize
kill -TERM "$server_pid"
wait "$server_pid"

# 3. Verify every rank finalized and contributed kernel samples.
cudaprof processes tp.pprof
cudaprof coverage -expect-process PID0 -expect-process PID1 tp.pprof

# 4. Inspect cross-rank skew, wait inside kernels, and host launch cadence.
cudaprof advise -per-process tp.pprof
```

`--inject-mode=cuda-injection` avoids profiling non-CUDA launchers and
helper processes. `--capture-range=cudaProfilerApi:global` propagates the
profiler range across worker ranks, and `cudaprof finalize PATH` flushes
CUPTI in every worker before the supervisor tears them down. With CUDA
Graphs enabled, capture with `--graph-trace=node` so graph-captured
collectives and compute nodes are recorded even though NVTX ranges inside a
graph do not fire on replay.

### The controller summary

stdout belongs to the target. `capture` adds its status to it only under
`--json`, and its one-line headline only when stdout is a terminal; a pipe
or a file receives the target's bytes and nothing else, so a target whose
stdout is parsed can be captured in place.

The controller's account goes to a file instead. With `-o OUT` it is
written to `OUT.status.json` when the capture ends, and the controller's
warnings stay on stderr. `--summary=PATH` names the file and also takes the
controller off stderr: while the target runs, both streams carry only the
target's bytes. Either way the file holds one JSON document:

| Field | Meaning |
|---|---|
| `schema`, `version` | `cudaprof.capture-summary`, 1. Fields are added without a version change; a field removed or redefined changes it |
| `exit_code`, `error` | the status `capture` exits with and the message it exits on |
| `ran` | false when the target was never started; `target` is then absent |
| `outcome`, `capture_success`, `run_completeness`, `capture_error` | as in the status |
| `target` | `pid`, `exit_code`, `signal` |
| `activity_records`, `dropped_records`, `finalize_trigger` | as in the status |
| `finalize_request` | the receipt, when a request was raised |
| `process_completeness` | as above |
| `messages` | each message the controller wrote, or would have written, to stderr, in order, without the `cudaprof: ` prefix; a message of several lines is one string |
| `status` | the whole capture status: the object `capture-status.json` holds under `status` |
| `output` | the `-o` path |

A `--summary` file is created empty before the target starts, so an
unwritable path is refused then, and replaced atomically at the end: a
reader sees either nothing or the whole document. The one line still
written to stderr is the error `capture` exits on. `OUT.status.json` is
written only by a capture that wrote OUT, so a capture that was refused
or failed before publishing leaves the summary of an earlier OUT alone.

### capture-status.json

- `phase_receipt`: one entry per range edge (`edges`), and for a single
  start/stop pair the measured window: `duration_nanos`, `kernel_count`,
  `device_busy_nanos`, `device_idle_nanos`. Its `status` is `UNREAD` with a
  `reason` unless every check passed: `edge_pair_invalid` means the target
  never completed a pair; `multiple_phases` means several, each in `phases`.
- Each edge's `gpu`: SM and memory clocks, temperature and power, read
  through NVML by cudaprof after it sees the edge, with `lag_nanos` saying
  how long after. The driver refreshes these on its own schedule (hundreds
  of ms on GB10), so a short range can read the same value at both edges.
- `wall_clock`: a paired CLOCK_MONOTONIC and Unix time reading, which maps
  the edges to wall time.
- `cudaprof`: the build that wrote the status (module, revision, time,
  modified, go_version), the same fields `cudaprof version` prints.
- `target_environment`: command, environment digest, and the SHA-256 of
  the executable and of the agent.

Other flags worth knowing: `--api-activity=false` cuts journal volume by
about 10x when you only need the kernel timeline; `--pcsampling` adds
per-line samples at 25-27 us of host cost per launch; `--stamp-env` records
named environment variables. See `cudaprof help capture`.

## Sample cuTile-Go kernels

Apply `cuda.WithLineInfo` to each positioned kernel before graph creation.
For semantic lowering in this module, enable `tileir.LowerOptions.LineInfo`
or `tileir.AttentionOptions.LineInfo` and supply source locations on the
graph. For offline assembly, pass `--lineinfo` to tileiras.

Capture module loads and sample the device PCs on a machine with nvdisasm.
To limit collection, start the profiler before building the graph and stop
it after the last synchronized replay. For a target that calls the CUDA
profiler start and stop APIs, run

```sh
cudaprof capture --graph-trace node --pcsampling-period 14 --metrics=off \
  --capture-range=cudaProfilerApi --finalize=profiler-stop \
  --require-complete -o run.pprof -- ./app
cudaprof lines MatMul run.pprof
cudaprof lines -format tileir MatMul run.pprof
```

The first report groups PC samples by program line. The second shows
the recorded Tile IR operation, its source coordinates and the PTX line
when available. PC samples are counts. The reports do not assign a
kernel's elapsed time to its individual instructions.

PTX ISA 9.4 uses `.loc_intermediate` and
`.nv_intermediate_source_section` for the intermediate source.
The cubin carries a separate `.nv.tileir.debug_line` program. Its file
name can be a hash. The profiler stores the matching text in the
`tileir_source` sample label so the report works offline. An instruction
without a Tile IR location contributes to the unresolved count even
when the compiler mapped it to a Go line. Captures made without PC
sampling cannot supply per-line counts.

## Hardware counters

A capture samples hardware counters for a few whole launches of each
kernel while it runs, with no replay: no kernel runs twice.

```sh
cudaprof capture -o run.pprof -- ./app      # default: the icache set within 1% of the run
cudaprof capture --metrics=on -o run.pprof -- ./app
cudaprof icache run.pprof
```

`--metrics` takes named sets (`icache`, `icache-l2`), counter names, `on`
or `off`. Without the flag the agent collects `icache` and spends at most
1% of the time since the first launch on it, after a one-time profiler
start. A run of under a second therefore gets no counters and starts no
profiler; its status says so and names `--metrics=on`, which samples three
sets of every kernel, starting with each kernel's second launch.
`--metrics-exclude RE` never samples a kernel whose name matches. Sampling
never fails a capture: a counter the chip lacks, a profiler that will not
start, or a run too short is recorded under `metrics` in the status with
its reason.

Counters are a fixed cost, not a share of the run. On a GB10 on 2026-11-12
the default added 0.64-0.77 s to a 16 s capture of 180,000 launches and
sampled three of them: 0.12 s before the target starts, configuring the
counters for every chip the loaded CUPTI lists (the controller starts no
CUDA to ask which chip it has; the agent reads that at its first sample),
0.46 s holding the target at the first sample while the profiler is set
up, and about 0.05 s after it. Kernel medians and the target's output did
not move. Device busy time rose by about 0.1%, with the same sign in three
runs but at the size of the run-to-run difference between captures without
counters, so it is not resolved from zero. The capture prints what it
paid, and `metrics` in the status carries the parts as `prepare_ns`,
`first_ns` and `spent_ns`.

In a decode loop the fixed cost lands on one step. On the same GB10 and
day, 1,500 steps of the x/cudalayer Llama-3.2-1B decode megakernel (commit
0473f68cc, one launch of about 12 ms per step, 24 paired captures) ran
with one step of about 0.48 s under the default and none over 19 ms under
`--metrics=off`; the median step did not move, and the device span grew by
0.50 s. That happens once per capture. A run with under about a second of
launches gets no counters and pays only the 0.12 s of configuring. Use
`--metrics=off` for a capture taken for its wall time or for the latency
of every step.

`cudaprof icache` prints one row per kernel:

```
KERNEL  LAUNCHES  SETS  TIME%  CODE KB  CONST KB  NO-INST% cold  warm  IDC MPKI cold  warm  GCC MPKI cold  warm  NOTE
```

CODE KB is the size of the kernel's `.text` section in the module it ran
from. NO-INST% is the share of active warp time with no instruction
available. MPKI is misses per thousand instructions executed, for the
instruction-descriptor cache (IDC) and the code cache behind it (GCC).
Cold is the kernel's earliest sample and warm the median of the rest. Cold
includes whatever the profiler's own first start disturbs when the sample
is the capture's first; the two were not separated.

On a GB10 on 2026-11-12, a kernel alternating two 100 KB blocks ran 2.07
times as long as the same module running one block, 19.22 ms against 9.30
ms a launch over six captures each. Code size was the same 201.2 KB.
Warm NO-INST% was 51.6-52.4 against 3.2, and GCC MPKI 15.4-15.5 against 0.
The IDC miss ratio was 0.918 in both and separated nothing.

What the counters are not:

  - They are whole-kernel rollups, a sum, average, minimum or maximum over
    the device. They do not say which SM, or which group of SMs, missed.
  - `dram__bytes_read.sum` is refused by name on a GB10
    (`CUPTI_ERROR_INVALID_PARAMETER`) and reported as unavailable.
  - A set that needs two passes (`icache-l2`) is assembled from two
    launches of the same kernel and abandoned if another kernel's launches
    come between; a kernel's `abandoned` count in the status says how often.
  - Kernels launched by a CUDA graph replay are not sampled. The status
    counts them as `graph_records` and says so in `graph_note`.

A sampled launch is not a timing of the workload. Around it the profiler
spends about 8 ms of host time and runs a kernel of its own, `WaitNs`,
about 81 us on another stream, under the sampled launch's correlation id.
The capture removes every record with a sampled correlation id, and the
kernel launch before and after, from its profile, and lists them under
`metrics.set_aside` with the device intervals removed. The profiler's
setup falls inside the first of those intervals: over twelve captures the
idle time counters added to the device window was 445.4 ms and the
intervals covered 445.2 ms. The journals keep the records, as they do for
`--exclude`.

A CUPTI callback subscriber with the resource domain enabled before the
module loads, which leaves PC sampling with no attributed samples, did
not change range-profiler counters. On a GB10 with CUPTI 13.5, a test
calling the range profiler directly read the same values with the
subscriber as without: 45,552 and 12,246,384 instructions a launch for
its two kernel sizes, and 240 IDC requests. That was not repeated through
the injected agent.

## Gaps

```sh
cudaprof gaps --warmup-until=rms_norm run.pprof
cudaprof gaps --diff_base=base.pprof --warmup-until=rms_norm new.pprof
```

Reports, per device, timeline span, device active and idle time, duty
cycle, the idle-gap distribution, host concurrency at each gap, and idle
attribution (host behind, driver submission, hardware queue). The warmup
is cut at the first kernel matching `--warmup-until`, or after
`--warmup-ms` (default 200). With `--diff_base` every figure is a delta,
followed by a per-kernel census: launch count moved, same count but moved
in the run, or untouched. Use `--json` for machine output.

```sh
cudaprof gaps --by partition run.pprof
```

`--by partition` (or `--by stream`) also splits each device's activity
by CUPTI stream, and `--by context` by context. Each partition reports
its busy time (the union of its kernel, memcpy and memset intervals),
its idle time over the device's window, and the part of its busy time
another partition was busy too; the device reports the time two or more
partitions were busy. The union of partition busy time is the device
active time, and set-aside intervals are left out as for the device.
A partition is only what the journal records: a stream within its
context and process generation. Green-context identity and SM counts
are not recorded, so a green-context split shows as the streams or
contexts its work ran on. Telling green contexts apart would need the
agent to record, at cuGreenCtxCreate, cuCtxFromGreenCtx and
cuGreenCtxStreamCreate, the green context, its SM count
(cuGreenCtxGetDevResource), and the context and stream ids CUPTI reports
for it (cuCtxGetId, cuStreamGetId). `--by` is not supported with
`--diff_base`.

## Compare

Use `cudaprof compare -summary runs.json` to compare groups of repeated
captures. Add `-html summary.html` to write a self-contained report, or
`-json` to print the data as JSON. The flags work together. For example,
`runs.json` can describe two runs of each implementation.

```json
{
  "title": "Decode",
  "columns": ["Candidate", "Baseline"],
  "sections": [{
    "name": "64 tokens",
    "ops": "decode.ops",
    "captures": [["new1.pprof", "new2.pprof"], ["old1.pprof", "old2.pprof"]],
    "links": ["timeline.html"]
  }]
}
```

Give each column the same number of complete captures. Each file or
capture directory can appear once per section, even through a different
path. The last two columns are the target and base. Put earlier builds on
the left. The table shows mean exclusive kernel time in milliseconds,
sorted by target minus base. A missing operation in a complete capture
contributes zero to the mean. Launch counts are also means. The top
kernels and time shares refer to the target.

Use the field names as shown. Each manifest may be up to 64 MiB.
Duplicate keys, including keys that differ only in case, are rejected.

Capture and ops paths are relative to the manifest. The optional ops
file accepts regular and `@launch` rules. Without it, the report groups
kernels by name. Optional links name HTML files beside the output. A
top-level `note` or `commit` identifies the run.

The report rejects incomplete windows, sampled passes, edge straddlers
and conflicting device identities. Check the warnings for missing
measurements, unverified isolation and unused rules. An unknown memset
time means that idle time may include memsets. Check workload equivalence
and output parity separately.

With more than two columns, the report also shows changes in target
time from left to right, keeping the rightmost column as the base. To
name previous builds explicitly, add a top-level list in chronological
order, for example
`"history": [{"label": "previous", "manifest": "previous.json"}]`.
Each earlier manifest supplies its own target and base for the same
sections. List each file once and keep the list in the current manifest.
The change in milliseconds describes the observed means. It does not
establish statistical significance.

For a bandwidth estimate, give the section a byte count per capture.
Use an operation name or `*` for the whole section. The report divides
the same declared byte count by the target and base exclusive kernel
times. A top-level `peak_gbps` and `peak_note` can identify a reference
peak. Supply external target measurements with their source separately.

```json
{
  "bandwidth": {
    "estimated_bytes": {"*": 500000000, "Projection": 400000000},
    "measured": {"Projection": {"gbps": 180.5, "source": "counter report, run 1"}}
  }
}
```

Only the named operation has a measurement in this example. The section
as a whole remains unmeasured. Exclusive copy times omit overlaps, so
the report does not infer a transfer rate from them.

For detailed timelines and attribution, compare a single pair.

```sh
cudaprof compare -warmup-until=rms_norm -ops ops.txt -stages stages.txt base.pprof new.pprof
```

Decomposes the window of each capture in exact nanoseconds and checks the
identity before printing:

	Δwindow = ΣΔop + Δunmatched + Δmemcpy + Δmemset + Δidle + Δunresolved

`-ops` maps kernel names to ops. One `regex op` per line; the first match
wins, the pattern ends at the first space unless it is quoted as a Go
string (`"a b"` or `` `a\s+b` ``), and `#` starts a comment. Kernels no rule matches are `(unmatched)`.

	# regex op
	rms_norm            rmsnorm
	mul_mat_q|gemm      matmul
	flash_attn|fattn    attention

To split launches of a reused kernel, prefix a line with
`@launch grid block`. Both shapes are comma-separated triples.

	@launch 8,1,6 256,1,1 ^quantize_q8_1$ routed_mid_pack
	^quantize_q8_1$                      other_quantize

The first matching line still wins. A shape rule requires both recorded
triples. A record with missing geometry can match a later name-only rule.
`compare`, the comparison in `ab`, and `advise -base` accept shape
rules. Advice uses the comparison window with shape rules. Kernel
findings that span multiple mapped operations get no operation gap bound.

`-ops=default` uses the built-in groups in [defaultops.txt](defaultops.txt):
optimizer, attention, softmax, gemm, rope, layernorm, loss, mask,
activation, copy, reduce, gather, elementwise and other, for the kernel
names of MLX, cuBLAS and cuBLASLt (nvjet), CUTLASS, MAGMA and cuDNN.

A line `name = op[:glob,...] ...` combines: it adds a row, outside the
identity, that sums op `name` and the kernels each term takes, so work
fused into one kernel on one side reads against the kernels it replaced
on the other. A term takes all of its op, or with globs the kernels whose
PyTorch elementwise functor (`MulFunctor`, `GeluCUDAKernelImpl`) or match
key a glob matches, ignoring case. No kernel may be taken twice. See
`go doc` for the format, and `testdata/ops/laya-torch.txt` for laya
against its PyTorch reference.

	geglu = elementwise:gelu*

`-allow-partial` compares a capture whose records are incomplete (a
generation that never finalized, dropped records, or records offered and
not retained) instead of refusing it. The text opens with `PARTIAL
COMPARISON:` and each side's reasons, the JSON sets `partial` and each
side's `partial` reasons, and the command exits 3, so a script cannot take
the result for a whole comparison. A failed `-ops-check` takes precedence and
exits 1, with the message naming the partial comparison. `-html` is refused
for a partial comparison, before its file is created. Missing records can
inflate apparent idle time and skew deltas. A capture with no status, a
failed target, or an omitted journal is refused with or without the flag.

`-ops-check` lists, per rule, the kernels and launches it won on each
side and the kernels it matched that an earlier rule won, plus the
launches each combine term took, and exits nonzero when a rule wins
nothing in either capture or a term takes nothing. Without it, rules that
matched nothing appear only in the JSON `unused_rules`.

`-stages` names positions in a repeating sequence, such as the stages of a
model layer. Same line format; the boundaries are matched in file order,
cyclically, and each kernel is charged to the stage whose boundary it last
passed. Kernels before the first boundary are `(before first boundary)`.

	# regex stage
	rms_norm            norm
	flash_attn|fattn    attention
	mul_mat.*ffn|moe    ffn

`-stage-entries` (needs `-stages`) also prints each entry of each stage (entry i of a
one-cycle-per-layer file is layer i), and is refused when a stage began a
different number of times in the two captures. With `-ops`, `-stages` and
`-json`, each stage row is broken down by op.

`-by phase` groups kernels by the NVTX ranges open on the host thread
when each was launched: `forward` (a range name holding `:fwd` or
`forward`), `backward` (`:bwd`, `backward`, as in autograd's
`MulBackward0`), `optimizer` (`optim`), `(other range)`, `(no range)`, or
`(no launch record)` when the launch has no host API record. The
outermost range that names a phase decides. A thread with no ranges of
its own is placed by every thread's ranges, and the table header counts
how many launches that was. `-by range` groups by the innermost range
name instead, and `-by module` by that name with its numeric path
elements folded, so `encoder.layers.3:bwd` and `encoder.layers.17:bwd`
share the row `encoder.layers.*:bwd`. Rows sum to kernel exclusive and
carry each op's cells.

The capture needs NVTX ranges. To compare a Go trainer with a PyTorch
one module by module, name the ranges on both sides by PyTorch module
path, `PATH:fwd` and `PATH:bwd`. In Go, push them with
`nvtx.RangePush`; in PyTorch, [torchnvtx.py](torchnvtx.py) adds them
with module hooks, including under non-reentrant gradient checkpointing,
whose backward hooks do not fire:

	import torchnvtx
	torchnvtx.install(model, r"^(encoder\.layers\.\d+|head)$",
	                  checkpointed=r"^encoder\.layers\.\d+$")
	loss.backward()
	torchnvtx.close_backward()
	with torchnvtx.range("optimizer"):
	    opt.step()

	cudaprof compare -ops ops.txt -by module go.pprof torch.pprof

NVTX calls are no-ops until `NVTX_INJECTION64_PATH` names a library that
implements them. `capture`, `record` and `stream` set it to the agent,
which hands NVTX to the libcupti it loaded, wherever the dynamic loader
found it: the CUDA toolkit or a pip wheel's `nvidia/cu13/lib`. The
variable is pinned like a native switch: an inherited value never reaches
the target, and the receipt records it as `inherited`. The capture
status, `native-knobs.json` (record) and the stream knob line carry
`nvtx_injection`, `armed` with the path or `unavailable` with a reason
(an agent that exports no `InitializeInjectionNvtx2`), and the launcher
warns when it is unavailable. Once the capture has the agent's capability
record, the agent's own comparison of the variable it started with
against itself and its libcupti (`nvtx_injection` there: `armed`,
`unset` or `other`) replaces the launcher's, and `source` says `agent`.
A capture never reports NVTX ranges as collectable when they are not;
`nvtx_markers` alone says only that marker activity was enabled.

`-phase i` picks the capture-range phase when a capture has several.
`-warmup-until` and `-warmup-ms` cut a prologue as gaps does. `-templates`
keeps template arguments, so each instantiation is its own op.

`-iteration-marker=RE` instead narrows each window to whole iterations,
as `cudaprof iterations` cuts them: from the marker launch that begins
iteration `-skip-iterations` (default 1) to the one that ends the last
steady iteration. Two captures holding different numbers of steady
iterations are refused unless `-iteration-count=N` names how many to
compare; a note gives the window, busy and idle time per iteration.

The header gives each side's window and `gpu at range edges`: the SM and
memory clocks, temperature and power at each edge, or why they were not
recorded. Two sides at different clocks differ by that ratio before any
code does. The per-op table has launches, exclusive ns, the exclusive
delta split in two, mean and median launch duration, the summed delta and
a config column. The split is exact: `count` is the launches gained or
lost priced at the base's exclusive ns per launch, `per-launch` the rest.
A fused pair shows as a count drop on one row and a per-launch change on
another. After it:

- `launch configuration`: ops whose grid, block and dynamic shared memory
  sets are `SAME`, `CHANGED` (both sets printed with launch counts),
  `UNREAD` (not recorded) or `ONE_SIDED`.
- `launch count changes`: every op whose count moved, largest Δ from
  count first; `*` marks a ratio of 1.5x or more, or an op that ran on
  one side only (JSON `launch_count_changed`).
- `per-launch exclusive ns`: p10, p50 and p90 for the ops of largest
  |Δ|. A p50 that moved with a tight spread is a slower kernel; a p90 that
  moved alone is a few slow launches.
- `kernels replaced`: kernels that ran on one side only, paired when
  they ran equally often and share an op (with `-ops`) or, without one, a
  five-byte name prefix. Paired kernels form one row, so a fusion of two
  kernels into one is a 2:1 row, and `per launch` is each side's summed
  ns over the launches per kernel: `LayerNormBackward +
  LayerNormParamPartial -> LayerNormBackwardParam` at 424812 -> 374825.
  With `-ops`, an op's other one-sided kernels form one more row.
- `registers`: for the ops both captures ran, registers per thread,
  threads per block, their product and the resident blocks per SM, base
  and target. Only ops that differ are listed: `EXCEEDS_SM` when one
  block holds more registers than an SM has, which the driver refuses to
  launch; `BLOCKS_DROPPED` and `BLOCKS_ROSE` when the resident blocks
  moved; `CHANGED` when only the registers or the block size did. The
  line above the table counts the ops left out as unchanged or as not
  recording their registers. `blk/SM` and `EXCEEDS_SM` need a device
  table a real device has confirmed, as in `cudaprof kernels`; `-arch`
  names the device when the captures do not record it, and for any other
  architecture both are unknown (JSON `registers`).
- with `-stages`, the per-stage table, whose `entries` columns say how
  often each stage began; counts that differ mean the boundaries did not
  align.

`-json` carries all of it, plus the edge readings (`clocks`) and each
edge's SM clock ratio (`clock_ratios`).

## Iterations

```sh
cudaprof iterations -iteration-marker='^Embed$' -expect-markers=11 -ops ops.txt run.pprof
cudaprof iterations -iteration-marker='^mlx::core::cu::gather<float, int, 1, 2' train.pprof
cudaprof iterations -nvtx -iteration-marker='^step$' train.pprof
```

Cuts the timeline at each launch of the marker kernel, matched against its
demangled name with template arguments and without parameters, or with
`-nvtx` at each NVTX range or marker of that name. Iteration i runs from
marker i to marker i+1; the time after the last marker is not an
iteration. The first `-skip-iterations` (default 1) are warm-up, and the
rest are the steady state, reported per iteration: window, busy and idle,
exclusive kernel, memcpy and memset time, launches, the ops of `-ops`
(the file compare reads; the built-in groups by default, and each kernel
its own op with `-ops=`), the top kernels, and every host API call made.
A record overlapping a marker is split between the iterations it
overlaps; it is launched in the one it starts in.
A capture made with `--memsets=false` has no memset records, so their
device time is idle; iterations says so and counts the memset calls each
iteration made, a lower bound when CUDA graphs replay captured memsets.

The gate fails, and the command exits 2, when the marker fired other than
`-expect-markers` times, left no steady iteration, or the steady
iterations launched different numbers of kernels. A capture that is not
complete is refused, as compare refuses it.

`-gaps=1ms` lists the device idle gaps of at least that length in the
steady iterations, the host API calls begun in them, and the longest.
`-perf=host.txt` labels each gap with the host stacks sampled during it,
from perf recorded on the capture's clock, CLOCK_MONOTONIC:

```sh
perf record -k CLOCK_MONOTONIC --call-graph fp -e cpu-clock --all-user -o perf.data -- \
	cudaprof capture -o run.pprof -- ./train
perf script -i perf.data --ns -F comm,tid,time,ip,sym > host.txt
cudaprof iterations -iteration-marker=RE -perf=host.txt run.pprof
```

A gap with no samples is one the host spent off the CPU: blocked,
sleeping or waiting on a lock.

The advice ranks four costs repeated in most steady iterations, by time
per iteration: device allocation and free, CUDA graph capture and
instantiation, host synchronization the device sits idle across, and an
idle share of 10% or more.
`cudaprof advise -iteration-marker=RE` takes the same flags and adds
these findings to its report, after the findings to read first. The
whole-capture idle findings, which count warm-up with the loop, drop to
context beneath them. Without the marker too, a rule that fires once
per kernel or kernel pair (IMAD.WIDE, occupancy, fusion pairs) keeps
its three largest findings and folds the rest into one.

Given several captures, one per rank of a job, `cudaprof advise
rank0.pprof rank1.pprof ...` analyzes them together: how far apart the
ranks enter each collective, which rank the others wait on, and each
rank's exposed communication (collective time with no compute on any
stream). `-align=collective` (the default) puts the ranks on one clock
by the ends of matched collectives, which complete together on every
rank; `-align=clock` takes the timestamps as they are, which is right
for ranks captured on one host.

The workers of a tensor-parallel server are separate processes in one
capture. `-per-process` analyzes each process generation that recorded
device work as a rank, with `-align=clock` by default, and leaves out
processes that ran none, such as a launcher or a tokenizer:

```sh
cudaprof advise -per-process -rank-pattern 'TP\d+' serve.pprof
```

	rank TP0: pid 4121 generation 1 devices [0] command "sglang::scheduler_TP0"
	...

Ranks are named `pidP` (`pidP.G` after a process's first generation), or
with `-rank-pattern` by the pattern's first submatch in the generation's
command line, or its whole match. A worker whose command does not match,
or two named alike, is an error: a rank named by guess would put a
finding on the wrong worker. The mapping of ranks to processes, devices
and commands goes to standard error.

`-window` (with `-window-file` or `-name-windows`) analyzes only the
device records inside one named window, resolved once from every
process, so each rank is measured over the same interval. It clips a
whole-run capture to the measured requests when a framework starts the
CUDA profiler in one process only, as SGLang does in its first rank:

```sh
cudaprof window-mark -o windows.txt waves start
run_load
cudaprof window-mark -o windows.txt waves stop
cudaprof advise -per-process -rank-pattern 'TP\d+' -window waves -window-file windows.txt serve.pprof
```

Single-capture and selected-window advice screens timed kernels with
retained ELF text against 64 KiB on recognized Ampere, Ada and Hopper
targets, and 128 KiB on recognized `sm_100` through `sm_121` targets. Check instruction-fetch stalls to
determine whether a large text section creates instruction-cache pressure.
Use `-code-size-bytes N` to choose a different threshold or
`-code-size-bytes 0` to disable the screening. Unrecognized architectures
require an explicit threshold.

### Cross-checking against Nsight Systems (`compare-nsys`)

`cudaprof compare-nsys` cross-checks a `cudaprof` capture against an exported
Nsight Systems SQLite database (`nsys export --type sqlite`) in one command,
reporting per-rank deltas (`% delta`) for graph replays, graphed vs eager
kernels, GPU busy time (union and sum), all-reduce counts and total ms, and the
dominant last-arriving straggler rank:

```sh
cudaprof compare-nsys -rank-pattern 'TP\d+' -window waves -window-file windows.txt serve.pprof report.sqlite
cudaprof compare-nsys -rank-pattern 'TP\d+' -window 2000000:4000000 -json serve.pprof report.sqlite
```

It adapts to Nsight Systems 2025/2026 SQLite schema variations (`graphId`,
`graphNodeId`, `CUPTI_ACTIVITY_KIND_RUNTIME`/`DRIVER`, `PROCESSES`,
`TARGET_INFO_CUDA_DEVICE`, and `NVTX_EVENTS`) using the `sqlite3` CLI in
read-only mode (falling back to `python3`'s stdlib `sqlite3` module when
`sqlite3` is absent) without cgo.

### Launch breakdown (graphed vs eager)

`cudaprof launches` breaks down host launch API calls and GPU kernels inside vs
outside CUDA graphs per rank within a named window (from `-window-file`, NVTX,
or profiler ranges) or an explicit `start:end` nanosecond interval:

```sh
cudaprof launches -per-process -rank-pattern 'TP\d+' -window waves -window-file windows.txt -top 15 serve.pprof
cudaprof launches -rank TP0 -window 2000000:4000000 -json serve.pprof
```

Each rank reports launch API calls by name (`cuGraphLaunch`, `cuLaunchKernel`,
`cuLaunchKernelEx`, `cudaLaunchKernel`, ...), total launch calls/sec, graph
replay count and fraction of launch calls, graphed vs eager kernel counts and
total GPU time, and the top eager (non-graphed) kernels by launch count.
Without `-rank-pattern`, ranks use refreshed `setproctitle` names when unique
and fall back to `pidP`.

### CUDA Graph interior attribution

`cudaprof graphs` attributes each CUDA graph's interior kernels back to their
capture-time NVTX/Python op stack (from `cuStreamBeginCapture`..`cuStreamEndCapture`
/ `cudaStreamBeginCapture`..`cudaStreamEndCapture`, explicit graph node additions,
and lifecycle receipts), falling back to replay-time NVTX context when a graph was
captured prior to the profiling window:

```sh
cudaprof graphs -per-process -rank-pattern 'TP\d+' -window waves -window-file windows.txt -top 15 serve.pprof
cudaprof graphs -rank TP0 -window 2000000:4000000 -json serve.pprof
```

Each rank reports per-`GraphID` replay counts, total and mean GPU time per replay,
attribution coverage (`captured-in-window` vs `capture-outside-window` / `replay-only`),
top attributed NVTX/op groups, and top interior kernels with their NVTX path.

For looped models captured with `--graph-trace=node` (where NVTX markers do not
fire during CUDA graph replay), pass `-visit-anchor` and `-loop-range` to slice
each replay's ordered graph nodes into layer visits and compare per-pass cost
(for example, measuring L2 residency speedup across Pass 1 vs Pass 2 vs Pass 3):

```sh
cudaprof graphs -rank TP0 -visit-anchor 'fused_add_rmsnorm' -loop-range 5:15:3 serve.pprof
cudaprof graphs -per-process -visit-anchor '^rmsnorm_layer$' -loop-range 5:15:3 -json serve.pprof
```

`-visit-anchor` matches the first kernel of each layer visit (`0, 1, ..., V-1`).
`-loop-range START:END:PASSES` (such as `5:15:3` for layers `[5, 15)` repeated
3 times across 40 total visits) groups visits into `Prefix`, `Pass 1..N`, and
`Suffix`, reporting total GPU time, mean per-replay time, kernel launch counts,
per-layer breakdowns, and pass-over-pass speedups (`Pass 2 vs Pass 1`,
`Pass 3 vs Pass 1`).

To label PyTorch modules inside captured graphs automatically without steady-state
Python hook overhead, `cudaprof capture --annotate-graphs=auto|on|off` (default `auto`:
on for SGLang targets, off otherwise) installs global `nn.Module` forward hooks only
between `torch.cuda.CUDAGraph.capture_begin` and `capture_end` and removes them
immediately on exit or exception. Repeated module visits within one capture carry a
per-capture visit index (`model.layers.7`, `model.layers.7#2`, `model.layers.7#3`),
reset on every `capture_begin`, and `capture-status.json` records `annotate_graphs`
(`mode` and `active`) so comparability gates can distinguish annotated from unannotated
runs. Limit: only graphs captured after injection get labels — the server must start
under `cudaprof`.

## Fleet

`cudaprof fleet` aggregates multi-process TP captures across multiple trays so
tray-to-tray noise is separated from real regressions or optimizations.

In replica mode (one configuration across N trays), it computes per-metric
median, mean, min/max, stddev, IQR, half-range, noise floor, CV%, and the
dominant straggler rank distribution across trays:

```sh
cudaprof fleet -rank-pattern 'TP\d+' tray0.pprof tray1.pprof tray2.pprof tray3.pprof tray4.pprof
```

In A/B mode (`-a` and `-b`, repeatable or comma-separated), it scores each
metric's median delta (`B - A`, `% delta`) against the pooled replica noise
floor and classifies each metric as `SIGNAL`, `NOISE`, or
`INSUFFICIENT_REPLICAS`:

```sh
cudaprof fleet -rank-pattern 'TP\d+' -window waves -window-file windows.txt \
	-a a0.pprof,a1.pprof,a2.pprof,a3.pprof,a4.pprof \
	-b b0.pprof,b1.pprof,b2.pprof,b3.pprof,b4.pprof
```

Inputs to `-a`, `-b`, and positional arguments may be `.pprof` captures,
`capture --summary-dir` directories (which auto-resolve `fleet-sample.json`), or
direct `fleet-sample.json` files. `capture --summary-dir DIR` writes
`processes.json`, `kernels.json`, `advise.json`, `launches.json` (per-rank
graphed vs eager launch breakdown), `fleet-sample.json` (schema
`cudaprof.fleet-sample` v1, including named window samples when present), and
`overhead.json` (per-rank and aggregate profiler overhead report), so
`cudaprof fleet` can aggregate trays in milliseconds without re-decoding full
`.pprof` captures.

Pass `--diagnose-hardware` (in text or `-json` mode) to classify outlier trays
and ranks directly from `--summary-dir` (`fleet-sample.json`) or `.pprof`
captures into `workload-split-batch` (collective/step count mismatch excluded
from the hardware baseline), `clock-cap` (slower `gemm`/`attention` corroborated
by `phase_receipt` SM/memory clock drop), `nvlink-lane-suspect` (elevated
collective or IKET transfer time, distinct from IKET spin wait),
`host-or-other-slowdown` (slow tray/rank with normal compute classes and
clocks), or `healthy`:

```sh
cudaprof fleet --diagnose-hardware sum-tray0 sum-tray1 sum-tray2 sum-tray3 sum-tray4
```

## Overhead

```sh
cudaprof overhead [-rank-pattern 'TP\d+'] [-json] run.pprof
```

Reports per-rank and aggregate profiler overhead from the capture's journals
and `capture-status.json` (including lossy or partial captures that dropped
records): graph trace mode (`node`, `graph`, `none`), total CUPTI records,
capture duration, records/sec, dropped records and drop rate %, agent flush
count and total/mean/max flush latency, activity buffer pool high-water fill
and exhaustion counts, and profiler tax recommendations (for example,
recommending `--graph-trace=graph` when per-rank record rates exceed 100k/s in
`node` mode). `capture --summary-dir DIR` also writes this report to
`overhead.json`.

`cudaprof advise -target gb300 run.pprof` models the captured step on
another device from cudadevicetable's profiles: compute scaled by the
memory bandwidth ratio, launch gaps and communication carried over. It
says whether the gaps on the target can hide behind running kernels
(programmatic dependent launch) or need a persistent kernel. The
finding is labelled modeled. Use the product name when products sharing
a PTX target have different memory bandwidths.

`cudaprof advise kernels.sass kernels.ptxas.txt` (or a `.cubin` or `.ptx`)
reads compiled code with no capture and no device: registers, shared
memory, spills, occupancy and the tensor-core instruction family each
GEMM-like kernel uses against its target, for a kernel compiled for
hardware that is not here.

`cudaprof capture -o run.pprof --iteration-marker=RE` runs the gate on the
capture it wrote, prints a one-line summary, and exits 2 when the gate
fails, so a scripted capture cannot silently record the wrong window.

## GEMMs

```sh
cudaprof capture --gemms -o run.pprof -- python train.py
cudaprof gemms -warmup-until=rms_norm run.pprof
cudaprof compare -gemms -warmup-until=rms_norm base.pprof new.pprof
```

`capture --gemms` installs a cuBLASLt logger callback in the target and
records one line per matmul, including cuBLAS's internal Lt calls (PyTorch's
`a @ w.t()` arrives as `cublasLtTSTMatmul`). It works whether the target
links libcublasLt or opens it with dlopen. The logger's file output is off,
so the target's own output is unchanged. Each call is joined to the kernels
it launched: a launch whose stack passes through libcublasLt belongs to the
last call on that thread.

`gemms` groups the calls in the window by shape, op, types, compute type,
epilogue, beta and algorithm, then lists the kernel of each group:

	calls: 2 in window, 2 joined to kernels, 0 unparsed; kernel time 0.087 ms

	  calls  total ms  us/call   shape MxNxK  op                  types  compute  epilogue  beta                               algo
	      1     0.063     62.6  768x512x1024  TN  R_16BF,R_16BF->R_16BF      32F      BIAS     0                      21 16x16/32x1
	      1     0.024     23.9  768x512x1024  TN  R_16BF,R_16BF->R_16BF      32F   DEFAULT     0  67 64x184/64xAUTO customOption=29

	kernels:
	  1  768x512x1024       cublasLtMatmul  cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_32x1_tn_align8>
	  2  768x512x1024       cublasLtTSTMatmul  nvjet_sm121_tst_mma_64x184x64_3_16x184x64_tmaAB_bz_TNNN

M, N and K are cuBLAS's column-major view: M×N is D's rows×cols. Fields the
logger leaves out take their defaults (op N, epilogue DEFAULT). alpha is
not logged, and beta is `?` where the logger prints it so, as it does for
out-of-place calls whose beta it did not read. `compare -gemms` joins two
captures by shape, op and types and sorts the shapes by |Δ total|, then
shows the algorithm and kernel each side chose for them. The join is
exact, so two training runs whose batches hold different token counts
share few shapes.

A call is unjoined when its kernels were recorded into a CUDA graph, or
when the frame-pointer walk cannot reach libcublasLt (libraries built
without frame pointers, as on some x86_64 systems). A capture made without
`--gemms` is refused.

## A/B

```sh
gpu-lock -- cudaprof ab -o ab -control -manifest manifest.json \
	-base 'env DATA=long-train ./train-main' -target 'env DATA=long-train ./train-new' \
	-quiet 'wait_quiet.sh quiet.log 120' \
	-compare '-warmup-until=rms_norm -ops ops.txt' \
	-- --inject cupti_agent.so --metrics=off --capture-range=cudaProfilerApi --finalize=profiler-stop
```

Captures the base and the target back to back with the same capture flags
(everything after `--`), and with `-control` the base again, then compares
base with target and base with control. `--metrics=off` keeps the counter
sampler out of a capture taken for its timing: sampling holds the target
for about half a second at its first sample (see
[Hardware counters](#hardware-counters)). `-order` sets the run order
(default `base,target,control`). The directory gets each arm's capture and
log, `base-target.txt` and `base-control.txt` (compare's text, with `.json`
beside them), and the summary in `ab.txt` and `ab.json`:

	      arm  window ms  busy ms  kernel ms  idle ms     sm MHz  mem MHz  temp C  power W  capture s
	     base     81.096   78.375     78.375    2.721  1488/1488      -/-   55/55      8/8        1.1
	   target     61.443   58.801     58.801    2.642    253/253      -/-   55/55      6/6        1.1
	  control     83.177   80.381     80.381    2.795    838/838      -/-   56/56      8/8        1.3

	single-run differences; Δwindow UNMEASURED (n=1, need 6), a delta needs 6 runs per arm
	                   Δwindow ms  Δbusy ms  Δkernel ms  Δidle ms
	   base -> target     -19.653   -19.574     -19.574    -0.079
	  base -> control      +2.080    +2.006      +2.006    +0.074  noise floor
	arm base: expected 1 got 1 (failed 0, errored 0, missing 0)
	arm target: expected 1 got 1 (failed 0, errored 0, missing 0)
	arm control: expected 1 got 1 (failed 0, errored 0, missing 0)
	VERDICT COMPLETE

Each arm is one run, so a delta is a single-run difference and its summary
is UNMEASURED: no delta of an A/B is a result. For a measured effect, run a
campaign of at least 6 blocks. ab applies the same harness rules as
campaign, below: the manifest preflight, the inherited-switch refusal, the
postflight and the verdict. A failed capture stops the A/B, and the arms
after it are missing.

The commands are split into words, with quotes, and run without a shell:
capture reads the range edges from its target process's journal, so a
shell wrapper would leave the captures without a range. Use `env` for
variables. `-compare` takes compare's flags; compare reads each capture
under the limits it records, so capture's `--max-records` and byte limits
need no repeating there. Each run's GPU
columns are NVML's readings at the start and stop edges, and a warning
names any edge whose SM clock differs from the base's by more than
`-clock-tolerance` percent (default 2) or whose temperature differs by more
than `-temp-tolerance` degrees (default 5). NVML refreshes these values
every few hundred milliseconds, so a short range can read a stale clock.

Why a control: a delta between two runs is the change plus whatever the
runs did differently on their own. The control is the same program twice,
so its delta is that drift with no change in it, measured by the same
arithmetic over the same range; read base→target only against it. In the
laya long-train captures the control moved 49 ms against a 528 ms gain.
Running the control last puts the target between the two base runs, so the
control also carries drift across the whole run.

Why one hold: captures in separate lock holds are separated by other
work and by the GPU's thermal history. ab takes no lock; run it inside
one, `gpu-lock -- cudaprof ab ...`, so nothing runs between its captures.
A lock keeps out only processes that take it, so `-quiet` runs a command
through `sh -c` before each capture and stops on a nonzero exit; a script
that waits until `nvidia-smi --query-compute-apps` is empty is the usual
check. For a verdict with a pre-registered noise gate over several blocks,
use qualify.

## Harness rules

campaign and ab take `-manifest FILE`, JSON naming the source revision and
the sha256 of every binary the run executes: the agent, this cudaprof and
each command's executable. Relative paths are relative to the manifest:

```json
{"source_revision": "5c338c245...", "sha256": {"bin/cupti_agent.so": "82c3...", "bin/cudaprof": "580e...", "/usr/bin/python3.12": "..."}}
```

`cudaprof manifest -revision REV FILE...` writes one, with each file at
its resolved absolute path.

Before any GPU work, the preflight refuses the run when a binary is not in
the manifest or hashes differently, when the agent's embedded revision
(the exported `cudaprof_agent_revision` symbol, read from the file without
loading it) is not the manifest's revision or an abbreviation of it, when
`ldd -r` (Linux) reports an undefined symbol or missing library for any of
them, or when an agent switch is inherited (see native_knobs.go: six are
pinned by every launcher, the other twelve are refused unless a flag sets
them or they hold the agent's default). The receipt holds the hashes, the
linkage of each file and every knob's effective value, source and policy.
Each binary is hashed again after every run and at postflight; a change
fails the run. Each capture's capability record must name the same agent
revision, and the agent must report every budget it was given and every
switch as exported: a capture whose agent collected arguments while the
launcher exported `CUDAPROF_ARGS=0` fails, naming the switch, however the
value reached the target (an `env` prefix, a wrapper script, the program
itself). Each switch's capability field is listed in native_knobs.go.

Profiler configuration is an arm's own when it is the change being
measured: `-base-capture-flags` and `-target-capture-flags` (campaign and
ab; ab's control takes the base's) follow the shared capture flags after
`--` in that arm's captures alone. For an args-off against args-on
comparison:

```sh
cudaprof campaign ... -base 'python3 train.py' -target 'python3 train.py' \
  -target-capture-flags '--args' -- --inject /path/to/agent.so
```

Each arm's native knob receipt is built from its own flags, and each
profiled run records the flags it was captured with.

A run ends with the expected and got run counts per arm and one verdict,
also in the receipt with its rules:

- COMPLETE: every planned run happened and passed every check.
- INCOMPLETE: a run is missing or did not finish (exit status, timeout,
  unreadable or unsuccessful capture, contaminated isolation, an iteration
  gate the device timestamps cannot decide because they violate a stream's
  submission order across one of its boundaries), and no check failed.
- FAIL: a check failed on evidence: wrong output, the iteration or shape
  gate, a changed artifact or binary, another agent revision, a budget the
  agent did not run with or a switch it did not take as exported, or a
  record of runs that contradicts the plan.
- UNQUALIFIED: every run happened and passed every check that could be
  evaluated, and a check the result needs could not be evaluated for this
  workload. A check that cannot be evaluated is not a pass, so this is
  never COMPLETE, and it is not a failure either. campaign's shape gate is
  the case: it matches kernels by NVTX application metadata, so a workload
  with none (a training loop with no markers) gives it nothing to match,
  and one whose remaining kernels lack evidence identically in both arms
  (no launch record, say) cannot be matched in full.

FAIL outranks INCOMPLETE, which outranks UNQUALIFIED.

An arm run in a diagnostic configuration, `--api-callbacks all`
(`CUDAPROF_API_CALLBACKS=all`), is labelled: the receipt has
`"diagnostic": true` and `diagnostic_arms` names the switch per arm, both as
the arm's knobs export it and as its captures' agent reports it, and each
such run lists it in `diagnostic`. Its effect and overheads are computed and
reported like any other, and the verdict is UNQUALIFIED at best, so a
diagnostic arm never qualifies as a normal one; a check that fails still
makes it FAIL, and a missing run INCOMPLETE. To report the all-API
diagnostic's overhead on a workload:

```sh
cudaprof campaign ... -base 'python3 train.py' -target 'python3 train.py' \
  -target-capture-flags '--api-callbacks all' -- --inject /path/to/agent.so
```

A summary over runs (a campaign's device-window effect and each arm's
profile overhead, an A/B's delta) from fewer than 6 values is UNMEASURED
and carries no number.

### Files each command writes

A checker that scans an output directory can allowlist these by name.

| command | directory | files |
| --- | --- | --- |
| `capture` | beside `-o` | the `-o` profile only; its status, journals and images are inside it |
| `record` | `-dir` | `native-knobs.json`, the knob receipt (every knob the agent reads, with its value, source and policy), the only file cudaprof writes there; the rest is the agent's: `handshake.json`, `capture.journal`, `modules/` (with `-modules=on`) and a `process-PID-GEN/` directory of the same per followed generation |
| `ab` | `-o` | `ARM.pprof` and `ARM.log` per arm (`base`, `target`, `control`), `quiet.log` (with `-quiet`), `base-target.txt`, `base-target.json`, `base-control.txt`, `base-control.json` (with `-control`), `ab.txt`, `ab.json` |
| `campaign` | `-o` | `campaign.json`, and per run `block-NNN-POS-MODE.stdout` and `.stderr`, where POS is `C1`, `G1`, `G2` or `C2` and MODE is `ordinary` or `profiled`; a profiled run adds `.pprof` and `.collector.log` |

campaign and ab parse their capture flags against a `preflight.pprof` path
in the directory but write no such file.

## Time by kernel

| Question | Command |
| --- | --- |
| Each kernel's launch count, and mean, median, p90, min and max device time per launch, in one capture | `cudaprof kernels capture.pprof` |
| The same over one named window, and per workload step | `cudaprof kernels -window decode -per-step replays capture.pprof` |
| How each kernel's device time changed between two captures, how much of the change is launch count and how much is time per launch, and the target/base ratio of time per launch | `cudaprof compare base.pprof target.pprof` |
| The same per workload step | `cudaprof compare -per-step N base.pprof target.pprof` |
| Whether the code of a kernel changed | `cudaprof diff base.pprof target.pprof` |

`-top` gives each kernel's total only, and `diff` compares SASS, not time.
`compare` with no `-ops` file makes every kernel its own row, joined by
name; its columns are described under [Compare](#compare). All times are
device nanoseconds from CUPTI activity records. `mean` is a kernel's
summed launch durations over its launches and `median` is the nearest-rank
median of the same durations, so medians do not add up to a total. When a
kernel's launch count differs between the captures, `compare` prices the
launches gained or lost in the `count` column and lists the kernel under
`launch count changes`; only the `per-launch` column and the mean and
median then compare like with like. The reports for two small captures are
in `testdata/kerneltime`.

A second table, `time per launch, target over base`, gives each kernel's
mean and median on both sides and their ratio: 0.900 is a launch that
takes nine tenths as long. The ratio is of time per launch, so running a
kernel more or fewer times does not move it. A kernel that ran in one
capture only has no ratio and is marked `base` or `target` in the `only`
column (`presence` in JSON: `both`, `base_only`, `target_only`). A kernel
that was renamed is two such rows; an `-ops` rule that maps both names to
one op joins them. `-per-step` takes the values `kernels -per-step` does,
resolves a step count for each capture, and adds launches and summed ns
per step with their ratio, which does move when the launch count per step
does. Rows keep the order of the per-op table, largest |Δ exclusive|
first and then by name, so two runs print the same bytes; see
`testdata/kernels/compare-ratio.txt`.

## Kernels

```sh
cudaprof kernels -grep 'LayerNorm' -phase 0 capture.pprof
cudaprof kernels -window decode -per-step nvtx:decode capture.pprof
```

Lists the kernels of one capture's window whose match key (the name
compare joins by) matches `-grep`. Each row is one kernel:

- `launches`, and `summed` and `exclusive` ns: summed adds up the launch
  durations; exclusive charges each busy instant once, as compare does.
- `mean`, `median`, `p90`, `min`, `max`: the duration of one launch. The
  mean is summed/launches rounded toward zero. The median and p90 are
  nearest-rank, so each is a duration some launch had; the median of an
  even count is the lower middle value. Read the median for a fast kernel:
  one preempted launch moves the mean more than most effects.
- `regs`, `smem`, `blk/SM`: registers per thread, static+dynamic shared
  memory in bytes, and the resident blocks per SM cudaoccupancy computes
  from them (see Resources below).
- `configs`: the launch configurations. In JSON, each configuration has its
  launch count, summed duration and exclusive time. For launches whose
  configuration is unavailable, `unrecorded_configs` counts them and
  `unrecorded_config_summed_ns` and `unrecorded_config_exclusive_ns` report their
  time. Configuration times plus the corresponding unrecorded time add up to
  the kernel totals.

Rows are ordered by summed time; `-sort launches` orders by launch count,
and a note names the most launched kernel when it is not the first by time.
A kernel launched thousands of times for microseconds each ranks low by
time and is still where per-launch overhead is.

It takes compare's window flags (`-phase`, `-warmup-until`, `-warmup-ms`)
and the named windows below.

### Capture windows

Startup, compilation, graph capture and warm-up are in a capture unless
something cuts them out, and they are not the same in two programs. A
window is a named interval of the capture; `kernels` and `compare` measure
only the device records that lie entirely inside it.

```sh
cudaprof kernels -windows capture.pprof            # list them
cudaprof kernels -window decode capture.pprof
cudaprof compare -window decode base.pprof target.pprof
```

A capture's windows come from three places:

| Source | Made by | Named |
|---|---|---|
| `profiler` | each `cudaProfilerStart`/`Stop` pair of a capture made with `--capture-range=cudaProfilerApi` | `phase0`, `phase1`, ... in the order opened, or by `-name-windows startup,decode` |
| `nvtx` | each NVTX range the target pushes (see NVTX under Compare) | the range's own name |
| `supplied` | a controller, as lines of `-window-file` | in the file |

`-window [source:]name[#i]` selects by exact name. A name that occurs more
than once, such as an NVTX range pushed on every decode step, selects
every occurrence, and the window is their union; `#i` picks occurrence i,
counting from 0. Qualify the name with its source when two sources share
it. A name that matches nothing is an error that lists the names the
capture has. `-window` excludes `-phase`, the warmup flags and the
iteration flags.

A supplied window is for a target that cannot be instrumented. The file
holds `name start_ns end_ns` lines, or the event form a controller appends
to while the target runs:

```sh
cudaprof window-mark -o windows.txt decode start
curl -s localhost:8000/generate -d @prompt.json >/dev/null
cudaprof window-mark -o windows.txt decode stop
cudaprof kernels -window decode -window-file windows.txt capture.pprof
```

`window-mark` stamps the monotonic clock. That is the clock the agent
stamps device records with only when the capture's capability says
`clocks_unified`; a supplied window is refused otherwise. The stamp is
taken when `window-mark` runs, some milliseconds after the controller
decided to mark, so use it for phases much longer than a process start.
`compare` refuses `-window-file`: its timestamps belong to one capture.

Rules that hold for every source:

- A record is in the window when `start >= window start` and
  `end <= window end`. A record that crosses an edge is in no window; the
  report counts these as edge straddlers.
- A window is a host statement. An NVTX range, a profiler stop and a
  `window-mark` all close when the host says so, not when queued device
  work finishes. Synchronize the stream before closing a window, or its
  last kernels straddle the edge or land in the next one.
- With `--capture-range=cudaProfilerApi` nothing outside a profiler range
  is collected, so an NVTX or supplied window must lie inside one.
- An NVTX range still open when the capture ended has no end and is not a
  window; the report counts unpaired markers.

### Step normalization

`-per-step` divides each kernel's launches and summed ns by the number of
workload steps in the window, and adds the columns `launches/step` and
`ns/step`. The count comes from the workload:

| Value | Steps counted |
|---|---|
| `N` | a count you supply, such as the tokens the run generated |
| `replays` | CUDA graph replays inside the window, when one graph is replayed |
| `replays:ID` | the replays of graph ID, when the window replays several |
| `nvtx:NAME` | the NVTX ranges named NAME inside the window |
| `kernel:RE` | the launches of a marker kernel that runs once a step |

A window with no such step is an error, not a division by one. A kernel
whose launch count is not a multiple of the step count is marked `*`: it
did not run the same number of times in every step, and its per-step
figures describe no step that ran. `iterations` measures each step on its
own when that is what you need.

### Graph replays

When the window holds graph replays, a second table measures each graph's
replays two ways. They are different quantities and the table labels both:

- `span`: the device span of one replay, first node start to last node
  end, or the envelope record when the capture has one.
- `kernel sum`: the node durations added up. Nodes that overlap on the
  device count once each, and idle between nodes is not counted, so the
  sum is over the span when dependent launches overlap and under it when
  the device waits between nodes.
- `busy`: the time at least one node ran.
- `overlap`: kernel sum - busy, the time the sum counts more than once.
- `idle`: span - busy, the time inside a replay with no node running.

Over the replays whose nodes were recorded,

	kernel sum = span + overlap - idle

so a sum over the span is overlap and a sum under it is idle, and a replay
can have both. Three nodes at [0,10), [8,20) and [20,25) us sum to 27 us
over a span of 25 us with 2 us of overlap. A kernel sum that differs from
a wall-clock time per step measured outside the capture is not by itself
either one: only this table separates them.

Node kernels are grouped into replays by the correlation id of the graph
launch.

When the node records carry the id of their node, a second table gives
the overlap per edge. An edge is two nodes that started one after the
other in a replay: adjacency in time, which the records give, and not a
dependency edge of the graph, which they do not. `overlap` is the earlier
node's end less the later node's start when that is positive, as when the
later node is launched with programmatic dependent launch; `overlapped`
counts the replays in which the edge overlapped, and `gap median` is the
time between the two when they did not. The table lists the 20 edges of
largest median overlap; JSON `graph_edges` holds every edge. Records
without node ids give the per-replay overlap only, and a note says so.

### Code bytes

```
  launches  ...     code    const  reuse median  reuse max  configs  kernel
         2  ...     4096      256        >=1536     >=1536        -  attention
         4  ...     1024        0         >=512     >=4096        -  gemv

window: 4 distinct kernels, >=5632 bytes of text, 1 of unknown size
  steps  kernels median  footprint median  footprint max  steps with unknown  step
      2               3              5632           5632                   0  graph 5
```

- `code`: the size in bytes of the section `.text.<kernel>` of the module
  image the kernel ran from. That is the one definition of code bytes
  here. The section holds what the compiler emitted into it, a callee it
  did not inline included; code the kernel reaches in another section is
  not counted, because the image is not walked as a call graph.
- `const`: the kernel's `.nv.constant*` sections, never added to `code`.
- `reuse median`, `reuse max`: over the launches of a kernel after its
  first, the text bytes of the distinct other kernels launched since its
  previous launch, each counted once. A kernel launched back to back has
  a reuse of 0.
- footprint: the text bytes of the distinct kernels one step ran, each
  counted once however often it ran. A step is a replay of a graph and,
  with `-per-step nvtx:NAME`, a range of that name. The `window` line is
  the same over every launch of the window.

`>=` marks a figure that leaves out a kernel of unknown size, and a row
that joins several kernels, as the instantiations of a template, has no
size of its own: `-templates` gives each its row. A capture holding no
module image prints one line saying so in place of the columns. The
report prints bytes; it does not compare them with a cache size.

### Coverage

The report says what its table does not show:

- A capture made with `--graph-trace=graph` records each replay as one
  envelope "without giving visibility about the execution of its nodes"
  (cupti_activity.h). Those replays have a span and no kernels: every
  kernel inside them is missing from the table and from every total. The
  note gives the count and the ns. Capture with `--graph-trace=node`.
- Records crossing a window edge, and records outside a named window.
- Launches sampled for hardware counters. A sampled launch runs with
  the profiler armed: the profiler launches a kernel of its own under the
  same correlation id and holds the host for milliseconds around it. The
  capture's status lists the intervals this touched
  (`metrics.set_aside.windows`), from the launch before a sampled one to
  the launch after. `kernels` and `compare` drop every device record that
  overlaps one, whatever its name, and take the intervals out of the
  window's time, so the profiler's kernel is no row and its wait is no
  idle time; a note gives the records, their kernel ns and the ns set
  aside (JSON `set_aside`). The intervals are taken as time on the
  capture's one timeline, so in a capture of several processes an
  interval of one sets aside the records of all. A capture that sampled
  launches and lists no intervals is refused. `compare` adds a note when
  one capture sampled and the other did not.

  `gaps` sets the same records aside and reports the intervals as
  `set aside`, outside its span, so that span is still active plus idle;
  the idle before an interval has no launch after it and is classed
  unmatched. `iterations` measures an iteration that overlaps an interval
  and does not count it as steady, and a note lists those iterations. The
  coverage line every command prints gives the time set aside as its own
  term beside busy and idle. `export-compare`, `memory` and `dependency`
  read every journal record and print `SAMPLED LAUNCHES MAY REMAIN IN THE
  FIGURES` on standard error for a sampled capture.

  `-include-sampled`, on `kernels`, `compare`, `gaps` and `iterations`,
  sets nothing aside: the sampled launches, the profiler's kernels and the
  host time around each sample count as workload, a note says so (JSON
  `set_aside.included`), and a capture that lists no intervals is read
  rather than refused. The coverage line takes no such flag.
- Memsets, when the agent did not collect them: a memset reads as idle.

### Resources

`regs` and `smem` are what the kernel's launch records carry, over all of
its launches: `varies (max N)` when launches disagree and `unknown` when
any record lacks the value. `-census FILE` reads a kernelbudget census
(`kernelbudget/testdata/census.jsonl`) for the register count and source
hash of a kernel the capture does not have them for; a launch record wins
over the census.

The architecture `blk/SM` is computed for is the one the capture's
provenance records. A capture that records none is read as the
architecture of the device its GPU readings name at the capture-range
edges (`--capture-range`), when every reading names one product of
cudadevicetable and the products share an architecture. Failing that it
is read as the architecture its module images were built for, which the
report says in a note, because a later device of the same family runs the
same images; `-arch` names the device instead, and is refused when it
contradicts what the capture records. The report prints the architecture
and where it came from.

Images that were built for different architectures stand in for no
device, and without a device name `blk/SM` is `unknown` for every kernel
until `-arch` names one. A process that JIT-compiles a kernel for its
device and also loads a library built for an earlier architecture of the
family produces such a capture. The note and each kernel's
`blocks_per_sm_unknown` list the architectures found.

`blk/SM` is `unknown` unless every input is known: the
architecture, a device table a real device has confirmed
(`cudaoccupancy.LookupProbedDevice`), one block size and one dynamic
shared memory size over all launches, and the register count. A kernel
that uses shared memory also needs its module image in the capture,
because an SM is charged the image's `.nv.shared` size, which includes a
reservation the launch record does not. On an architecture with Tensor
Memory the value is an upper bound, printed `<=N`. JSON gives the reason
for each unknown (`blocks_per_sm_unknown`). Nothing falls back to a
default.

### Ledger

```sh
cudaprof kernels -window decode -per-step nvtx:decode -ledger capture.pprof
```

`-ledger` writes one line for the capture, one line per kernel, and
nothing else:

```
cudaprof-ledger-capture window=decode window_ns=3600 busy_ns=660 coverage=0.1833 kernel_exclusive_ns=660 kernel_launches=19 unresolved_ns=0 capture_sha256=... cudaprof_revision=... agent_revision=... report_revision=...
cudaprof-ledger window=decode launches=4 sum_ns=526 exclusive_ns=526 mean_ns=131 median_ns=42 min_ns=40 max_ns=400 steps=4 launches_per_step=1 ns_per_step=131.5 regs=40 smem_static=0 smem_dynamic=0 threads=256 blocks_per_sm=6 code_bytes=4096 const_bytes=256 reuse_median_bytes=1536 reuse_max_bytes=1536 capture_sha256=... cudaprof_revision=... agent_revision=... module_sha256=... source_sha256=... kernel="attn"
```

Every field is `key=value` with no spaces; the kernel name is quoted and
last. `capture_sha256` is the SHA-256 of the capture file (`unknown` for a
directory capture), `module_sha256` that of the module image the kernel
ran from, and `source_sha256` that of its source, from the capture or the
census. A hash the capture cannot establish, such as for a kernel symbol
two modules define, is `unknown`. `cudaprof_revision` and `agent_revision`
are the cudaprof and the agent that made the capture, from its capability
record, and `report_revision` the cudaprof that wrote the line. On the
capture line `coverage` is busy_ns/window_ns and the totals are the
window's, whatever `-grep` keeps. The lines depend only on the capture and
the flags: two runs write the same bytes, and `grep '^cudaprof-ledger '`
keeps the kernels.

### Library

The statistics are in packages other tools can use, over the records
`timeline.Decode` returns:

- `cudaprof/window`: `FromRanges`, `FromPairs`, `Parse`, `Set.Select`,
  `Selection.Activities`.
- `cudaprof/kernelstat`: `Kernels` (per-launch statistics),
  `Stat.PerStep`, `Count`, `Replays` and `Graphs` (span, kernel sum,
  busy, overlap and idle per replay and per graph), `CodeFootprint`,
  `ReuseDistances`, `Nodes` and `Edges`.

## Qualify

Scores an ABBA campaign: blocks of four captures, run in the order C1, G1,
G2, C2, where C is the reference and G the arm under test. The manifest
has one `block arm path` per line; relative paths resolve against the
manifest's directory.

	# block arm path
	1 C1 base-1a.pprof
	1 G1 new-1a.pprof
	1 G2 new-1b.pprof
	1 C2 base-1b.pprof
	2 C1 base-2a.pprof
	...

```sh
cudaprof qualify -warmup-until=rms_norm -violations load.log manifest.txt
```

A warmup option is required. Each capture is measured by its steady-state
span, the window gaps reports. Every capture of an arm must record the same
executable SHA-256, and each block's ranges must have started in C1, G1,
G2, C2 order, or the campaign is refused. Per block the pairs are G1-C1
and G2-C2:

- effect: median over blocks of the pair mean (positive: G is slower);
- noise floor: max(`-noise-floor-ms`, MAD(C2-C1), MAD(G2-G1));
- noise gate: passes when |effect| > `-noise-multiplier` x noise floor
  (defaults 1 ms and 3);
- sign gate: passes when every pair has the same nonzero sign.

`-ops` and `-stages` take the files compare reads and add a breakdown by
op or stage: medians of C, G and G - C exclusive time, the least and
greatest G - C, and the range of launch counts. It is not gated.

`-violations` checks each arm's wall-clock window (first to last range
edge, widened by `-violation-margin`, default 2s) against a log kept by a
host watcher. One violation or heartbeat per line, fields separated by
spaces or tabs:

	# time pid comm cpu gpu holder
	2026-09-24T03:12:07Z heartbeat qualify
	2026-09-24T03:12:07.5Z 41822 python3 327.0 0 qualify
	2026-09-24T03:12:08Z heartbeat qualify

`time` is RFC 3339, `cpu` percent of one core, `gpu` device memory in
MiB, `holder` the lock holder's label or `-`. An arm is covered when a
heartbeat lies at or before its widened window, one at or after it, and no
two consecutive heartbeats between are further apart than the margin. An
arm with a violation, no wall clock, no closed range, or no heartbeat
coverage is excluded, and its whole block is dropped. `-min-blocks` is the
fewest blocks that may remain (default: all).

Exit status: 0 when both gates pass, 2 when either fails, 1 when the
verdict is `REFUSED` or could not be computed.

## Export

```sh
cudaprof export -o run.pftrace run.pprof
cudaprof export -open run.pprof                # export, serve on 127.0.0.1, and open ui.perfetto.dev
cudaprof perfetto run.pftrace                  # serve an existing .pftrace directly
```

Writes the device timeline as a Perfetto trace for https://ui.perfetto.dev:
one track per device and stream for kernels and memcpys, one per thread for
API calls. A capture whose journal dropped records is refused.

With `-open` (or `cudaprof perfetto` / `cudaprof timeline`), cudaprof starts a
loopback HTTP server (`-http=127.0.0.1:0` by default) serving `/trace.pftrace`
with the CORS and Range headers `ui.perfetto.dev` needs (`-perfetto-origin`
overrides the origin), serves a landing page at `/`, prints the deep-link URL,
and opens it in the default browser unless `-no-browser` is set. Passing an
existing `.pftrace` file serves it directly without re-exporting.

## Viewing

Save a local report with the command that matches the question.

| Question | Command |
| --- | --- |
| Where did the recorded work run? | `cudaprof overview -html timeline.html run.pprof` |
| Which observations are available? | `cudaprof trace summary -html evidence.html run.pprof` |
| How did the instructions change? | `cudaprof view -diff next.pprof -html diff.html run.pprof` |
| Which operations changed? | `cudaprof compare -html ops.html run.pprof next.pprof` |

These files open offline. In the overview and comparison timelines,
focus the chart and use + or − to zoom, the arrow keys to pan or Home
to reset. Press Enter or Space on a sortable comparison or fleet column.
In the source viewer, press Enter in search or the line/address field
to reveal the matching tier. Select an instruction and copy **Link to line**
to return to that module, kernel and line in the same report.
The diff header summarizes both captures.
The panes show the selected kernel.

Open **Sample evidence** to filter captured frames, correlation labels,
module IDs and metrics. **Same PC** filters by module, kernel and byte
offset. A kernel can run many times. Its PC counts do not identify a
particular launch or measure its duration. Raw CUPTI reasons overlap the
profile buckets. For example, sleeping can contribute to stall_other.

In the source viewer, choose a sampled instruction and follow the Tile IR,
PTX or SASS line links. For single-function modules, the viewer can recover
these listings from a matching cubin and retained instruction table.
It checks the SASS ordinal against the recorded offset. When a line maps to
several instructions the link selects the first and reports the count.

Each evidence panel covers its input capture, even when the report
summarizes a smaller window. The list retains up to 16,384 records and
16 MiB of record text per input. Totals include omitted rows. Review
exports before sharing them. They can contain file paths, labels, stack
frames and source text.

Below the overview timeline, choose Diagnostics, Tokens, Hierarchy or
Raw records. Search the hierarchy by name or provenance. A source link
opens its retained row. Select a timed row to zoom the timeline. The
device activity count includes copies. Subtype counts appear only for
identified activities. JSON retains records omitted by the HTML limits.

Trace summary shows the collector state and limits alongside the evidence.
Open **Full evidence and raw references** to inspect the underlying records.
Use `-json` for scripts. Missing intervals cannot be recovered from
aggregate samples.

```sh
cudaprof -top run.pprof                        # kernel totals
cudaprof -http=127.0.0.1:8087 run.pprof        # upstream pprof web UI
cudaprof view -html report.html run.pprof      # source, PTX and SASS side by side
```

For a single capture with PC samples, the web UI opens on `pc_samples`.
Choose `kernel_time` in Sample to rank launches by duration. Source can
show host callers when recorded. Launch duration alone cannot identify
a hot instruction. Empty metrics are hidden unless explicitly selected.
Numeric `-sample_index` values still refer to the original capture.

Device source views use the captured instruction table and the CUBIN's
embedded PTX and Tile IR debug text when available. For host source outside
the capture, point pprof at the matching checkout with `-source_path` and
strip any import prefix with `-trim_path`.

When the capture retains exact CUPTI counts for every sampled PC, the web
menu also lists individual reasons under `raw_`. These subdivide the same
samples as the grouped counters. For example, `raw_sleeping` can be part
of `stall_other`. The `inst_executed` column counts selected samples.
Both the web view and the following commands leave the capture unchanged.

```sh
cudaprof -top -sample_index=raw_sleeping run.pprof
cudaprof lines -sample raw_sleeping MatMul run.pprof
```

`-top` first prints a coverage line:

```
cudaprof: coverage: the profile measures 600ms of device time across a 1s span (60.0%); device records are busy 600ms of their 1s span, idle between launches 300ms (host API in flight), 100ms with no host activity
```

The second half splits the time from the first device record to the last:
busy while any record ran, and otherwise idle between launches, which no
ranking shows. Idle is split by whether a recorded host API call was in
flight; idle with none is the host outside CUDA, or a call the capture
did not record. When the capture recorded no host API call the idle is
given whole and unattributed. A capture that dropped records says how
many and gives no idle: a gap between its records may hold a dropped
launch. `cudaprof gaps` attributes each gap.

The pprof label flags work here too. `-tags` lists the labels samples
carry (`graph_id`, `graph_node_id`, `nvtx`, `correlation`, `block`,
`registers`, ...), and `-tagfocus` keeps the samples whose label matches a
regexp. Anchor it: `-tagfocus=graph_id=^17$`. A bare number is read as a
numeric range, not as a name, so `-tagfocus=graph_id=17` matches no
sample. To bound a report to a named window rather than a label, use
`cudaprof kernels -window`.

`cudaprof help` lists the rest: `diff`, `lines`, `advise`, `cfg`,
`pressure`, `inspect`, `explain`.

## Version and help

```sh
cudaprof version            # module, revision, time, modified, go
cudaprof help               # every command
cudaprof help compare       # one command's flags
```

## Traps

- A Go target without `--finalize=profiler-stop` or `--finalize=exit-group`
  is never finalized and its journal is empty: the agent's exit handler
  never runs.
- A process killed with SIGKILL before it finalized loses what CUPTI still
  held, and the capture is refused. Finalize first with
  `--finalize-request`, or leave the process out with `--processes`.
- CPython installs its own SIGTERM handler, which replaces the agent's: a
  Python worker finalizes when it exits normally, and not when it is
  terminated and then killed.
- `capture_success` and a status line reading "complete" are true of a
  capture with zero records. Read `outcome` and `activity_records`.
- Ops join by kernel name. When the two sides split the same work into
  different kernels, a fused kernel on one side and three on the other are
  separate rows that each read as a regression or a win. Group them with
  `-ops`, or compare by position with `-stages`.
- An exported trace's timestamps are CUPTI's, rebased on its earliest record,
  with no clock sync packet. Two exports do not share a time axis, and
  neither lines up with a host trace from another clock.
- A GPU test that calls `t.Skip` when it finds no device reports `ok`.
  Run it with `-v` and check for `SKIP` before trusting a capture of it.
- The summed column counts overlapping launches more than once; exclusive
  charges each busy instant to one record. Only exclusive adds up to the
  window.
- Medians in the qualify breakdown are each of their own column, so the
  rows' medians do not sum to the total's median.
- `advise` reads the launch sequence as a workload's. A benchmark driver
  that calls one operation back to back is reported as a host loop to
  batch (`host-loop`), and its consecutive launches as a pair to fuse
  (`round-trip`). Both are true of the driver and say nothing about a
  model that calls the operation once per step. No flag marks a capture
  as a microbenchmark: read those two rules as findings about the driver,
  or capture the kernel inside the workload that uses it.

## Workload evidence

`shape-compare` joins instrumented work by explicit application metadata and
launch geometry. `correlate` exposes retained submission and NVTX links.
`memory` reports transfer and allocation-call evidence with residency limits.

- [Existing Gemma4 diagnostic demonstration](evidence-demo.md)
- [Controlled follow-up validation](evidence-validation.md)
- [Token and hierarchy overview](overview.md)
- [Comparison summary](comparison_summary.md)
- [Dependency evidence](dependency.md)
- [Repeated campaign runner](campaign.md)
- [Native capability probe](probe.md)
- [Counter receipt qualification](counter_receipt.md)
- [Application marker convention](../../obs/internal/obsprofcore/marker_marker.go)
- [Shape comparison](shape_compare.md)
- [Submission links](correlation.md)
- [Go submission stacks and host profiles](../../obs/cudaprof/go_stacks.md)
- [Python submission stacks and wall samples](python_stacks.md)
- [Memory evidence](memory.md)
- [Gap accounting limits](../../obs/cudaprof/gaps_README.md)
- [Campaign sample counts and spread](qualify-campaign.md)
- [Targeted counter receipts](../../obs/cudaprof/counters_counters.go)
- [Capture-edge telemetry](telemetry.md)

These facilities preserve missing observations and separate collector
completeness, workload invariants, stationarity, and shape qualification.
Counter collection and managed-memory observation need separate controlled
experiments; no causal interpretation follows from matched timing alone.

Append raw-record diagnostic findings to an export:

```sh
cudaprof export -findings -o capture.pftrace capture.pprof
```

Findings distinguish kernel records retained in the artifact from a complete
collector capture population. Missing or contradictory counts and unknown
loss withhold the second finding. Ambiguous JSON keys withhold both counts.
These counts do not establish total workload
launches, clock synchronization, or a causal diagnosis. Without `-findings`,
export retains its raw trace behavior.

### Worker and step coverage

Run `cudaprof coverage -expect-process 123 -expect-process 124 run.pprof` to
check which processes contributed kernel samples. When the capture includes
process completeness receipts, the report includes each generation's recorded
selection and finalization disposition. CUDA Graph nodes count as kernel
samples. Replay envelopes do not contribute to the count.
For a capture with oversized embedded files, pass the read-side bounds
`--capture-file-bytes=N` and `--capture-total-bytes=N` as indicated by the read error.

Use `-scopes scopes.json` to count kernel samples by process and exact NVTX
range name. A scope file is a JSON array with entries such as
`{"process":"123","range":"decode/7"}`. Choose unique NVTX names for
individual steps. Repeated names identify all occurrences of the same scope.
A count of zero means there were no matching samples in this capture.

For an SGLang span export, add `-sglang-spans steps.jsonl`. Include the
span's `trace_id` and `step_id` in each scope entry to explicitly map the
step to a capture range. The report counts observed steps, mapped steps,
and steps with matching kernel samples separately from token-to-step
coverage. It rejects a scope shared by two different steps.

Run coverage alongside advice on the same capture.

```bash
cudaprof advise run.pprof
cudaprof coverage -scopes scopes.json -sglang-spans steps.jsonl run.pprof
```

Advice reports performance findings. Coverage reports the evidence available
for attribution. Coverage counts profile samples across the capture, so an
advice window or warmup filter does not restrict those counts. To inspect
specific steps, list their exact NVTX scopes in the coverage input. Keep the
whole-capture worker report when investigating whether a missing worker
explains a gap in the selected steps.

## What-If Counterfactuals

`cudaprof whatif` builds a cross-rank happens-before DAG across ranks through
matched collective barriers, feeds per-arrival host straggler cause attribution
(`eager-launch`, `python-gc`, `ipc-wait`, `python-scheduler`, `os-sched-wait`,
`sync-api`, `nvtx-range`, `unattributed`) into pre-collective host edges, and
replays counterfactual scenarios:

```sh
cudaprof whatif -rank-pattern 'TP\d+' -remove-cause eager-launch tp.pprof
cudaprof whatif -rank-pattern 'TP\d+' -remove-cause python-gc -cause-rank TP2 -speedup fa4_attention=30 tp.pprof
cudaprof whatif -zero-skew -remove-launch-gaps 50us -json rank0.pprof rank1.pprof
```

Output reports honest `[min, max]` bounds for predicted span, speedup, and
throughput gain rather than a single point estimate: the optimistic bound
assumes full critical-path compression, while the conservative bound derates
savings for residual overlap, dispatch overhead, memory-bandwidth contention,
and SM clock interference.

## Step Outlier Autopsy

`cudaprof outliers` groups multi-rank decode steps by `GraphID` (falling back
to step signature or `ungraphed` when `GraphID == 0`), computes each group's
median, p95, and p99 step duration, selects the top-K slowest outlier steps,
diffs each outlier against the median step of the same `GraphID` (excess
duration, ratio, straggler rank, and per-rank compute/collective-wait/idle
deltas), and joins with per-arrival host straggler cause attribution
(`eager-launch`, `python-gc`, `ipc-wait`, `python-scheduler`, `os-sched-wait`,
`sync-api`, `nvtx-range`, `unattributed-host-stall`):

```sh
cudaprof outliers -rank-pattern 'TP\d+' -top 10 tp.pprof
cudaprof outliers -rank-pattern 'TP\d+' -auto-warmup -json tp.pprof
cudaprof outliers -window steady -align collective rank0.pprof rank1.pprof
```

## Graphs

`cudaprof graphs` attributes CUDA graph interior kernels to capture-time NVTX
scopes (or replay-time NVTX fallback), slices looped graphs across passes with
`-visit-anchor` and `-loop-range`, and optionally joins hardware `--pm-sampling`
records onto graph nodes and looped passes with `-roofline`:

```sh
cudaprof graphs -per-process -rank-pattern 'TP\d+' -roofline tp.pprof
cudaprof graphs -visit-anchor 'fused_add_rmsnorm' -loop-range 5:15:3 -roofline -json looped.pprof
```

With `-roofline`, each graph node's kernel execution intervals across all
replays are statistically joined against `PMSample` intervals by `DeviceID`
(including across journals when another rank collected PM samples for that GPU,
weighted by overlap fraction or point-in-interval containment), reporting sample
hit count, coverage, confidence, weighted mean/p50 SM active %, tensor pipe %,
NVLink GB/s, optional DRAM/L2 metrics, and a bottleneck tag (`tensor-bound`,
`sm-active`, `nvlink-bound`, `memory-or-latency-bound`, or `undersampled` when
zero samples hit a short node). When looped passes are active, `PassRoofline`
reports per-pass PM roofline sections and `Pass k vs Pass 1` SM/tensor/DRAM
deltas to distinguish L2-resident passes from DRAM-bound passes.

Note on `sm_103` single-pass PM sampling: `lts__t_sector_hit_rate.pct` requires
multi-pass collection on `sm_103` and is rejected by single-pass CUPTI PM
sampling. Use single-pass DRAM, SM, tensor, and NVLink counters instead
(`sm__cycles_active.avg.pct_of_peak_sustained_elapsed`,
`sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`,
`dram__throughput.avg.pct_of_peak_sustained_elapsed`,
`nvlrx__bytes.sum.per_second`, `nvltx__bytes.sum.per_second`), and set
`CUDAPROF_PM_BUFFER_MB` (default 128 MiB) if a custom metric set requires a
larger counter-data buffer.

## Standalone Kernel Repro Harness

`cudaprof repro-kernel` extracts a matching kernel's measured CUPTI launch
geometry (grid, block, dynamic shared memory, registers, device architecture)
and its embedded CUBIN (when present in the capture) into a self-contained
directory ready for standalone Nsight Compute (`ncu`) profiling or autotuning:

```sh
cudaprof repro-kernel -kernel 'moe_gemm' -window steady -rank TP0 -out /tmp/repro-moe tp.pprof
```

The output directory contains:

- `kernel.cubin` — extracted embedded CUBIN bytes (omitted when absent from the
  capture, in which case `launch_config.json` sets `"cubin_missing": true` with
  `--cubin <path>` instructions).
- `launch_config.json` — measured CUPTI/ELF launch geometry, resource metadata,
  and source capture provenance (scalar kernel arguments are never fabricated).
- `repro.py` — zero-dependency Python 3 Driver API (`ctypes` + `libcuda.so`)
  replay script using synthetic zero-initialized device buffers.
- `run_ncu.sh` — ready-to-run `ncu --set full --kernel-name ...` wrapper
  forwarding extra arguments (such as `--cubin <path>`) to `repro.py`.
