# Native CUDA injection bootstrap and CUPTI producer

This directory contains two related native components. `agent.c` and
`buffer.c` provide the header-only C11 bootstrap and bounded callback queue
used by native unit tests. `cupti_agent.c` is the loadable Linux CUPTI
activity producer used by `cudaprof capture`; it is compiled separately
against a qualified CUDA toolkit and records versioned bootstrap, capability,
kernel, memcpy, API, failure, and finalized records. Each exec-created
process owns `CUDAPROF_TRANSPORT/process-PID-generation/` with its handshake
and journal; the controller reports these streams separately and never merges
them by PID alone.

Neither component is a Go shared library or embeds a Go runtime. The CUPTI
producer uses its constructor only to open the controller-provided transport,
register CUPTI callbacks, and start a bounded native drain worker. Callback
paths do not perform blocking transport I/O or unbounded allocation. The Go
controller validates session/process identity, record ordering, checksums and
terminal state before declaring a capture collected.

## Drain and admission

CUPTI hands the buffer-completed callback a whole 8 MiB activity buffer in one
burst. The drain answers a burst with one gathered `writev` per `DRAIN_BATCH`
records rather than one `write` per record, and it serializes those records
outside the admission mutex: the single consumer owns the slots between tail
and head until it publishes a new tail, so producers keep admitting while a
batch is in flight. When the ring is nevertheless full, admission waits with an
absolute deadline instead of refusing, which spends callback latency rather
than losing a record; the wait is abandoned once callbacks are closed, so it
cannot delay finalization. The finalized record reports offered, retained and
dropped-by-category counts that reconcile exactly, alongside drain batch and
callback latency totals.

The ring holds `PENDING_RECORDS` entries and that bound is deliberate: the
throughput fix is the batched drain, not a larger queue.

Kernel argument records do not use the ring. They are written on the
target's launching thread, and through the ring they waited out admission
whenever a buffer completion had filled it: on GB10 one 4 MiB buffer is about
16k records into 2048 slots, and the launch, and the training step, waited
with it. They have an args queue of their own, which only launches write and
the same drain empties, one batch from each per pass, and admission to it
never waits. See "Kernel arguments" below.

## Termination

Finalization runs from the ELF destructor, from `atexit`, from a terminator
thread woken by `SIGTERM`, from a `cudaProfilerStop` or `cuProfilerStop`
callback under `CUDAPROF_FINALIZE=profiler-stop`, or from a host program
calling the exported `cudaprof_finalize`. The `SIGTERM` handler does nothing
but an atomic store and a one-byte self-pipe write; every CUPTI call,
allocation, lock and journal write happens in the terminator's normal
execution context. Exactly one context runs the ordered sequence and the
others wait for it, so the process cannot exit over a half-written journal.
The producer preserves the target's termination semantics: it chains to a
handler the target installed before load, and otherwise restores the default
disposition and re-raises once the journal is closed.

The first three triggers are libc's, and a Go target reaches none of them: the
Go runtime leaves through `exit_group`, which runs no ELF destructor and no
`atexit` handler, and nothing sends the process a `SIGTERM`. CUPTI hands a
buffer to `buffer_completed` only when that buffer fills or when something
flushes it, so such a run ends with its records still inside CUPTI -- measured
on one workload, 0 activity records where the same work built as a C program
collected 51. The other two triggers exist for that target, and both are
points the target itself reaches.

`CUDAPROF_FINALIZE=profiler-stop` finalizes the capture when the target calls
`cudaProfilerStop` or `cuProfilerStop`, from inside that callback, before the
runtime can leave. It is off by default because a stop is not by itself the
end of a capture: a target may stop collecting and start again, and finalizing
on every stop would end the journal at the first one. The mode asks less of
the profiler-API subscription than gating does -- it opens no range, so a
surviving stop trigger is its whole requirement -- and it is a separate
request: a target that calls only `cudaProfilerStop`, to hand the agent the
flush its exit path will never run, has no range to gate.

`cudaprof_finalize` is exported for a target that reaches neither the profiler
API nor a libc exit path. It flushes CUPTI and closes the journal, returns
only once the finalized record is on disk -- whether this call ran the
sequence or found another trigger already running it -- and reports 0 when the
capture is finalized and -1 when this process has no initialized agent to
finalize, which is an unconfigured run or a forked child. A caller that
returns from it and then calls `exit_group` loses nothing.

`CUDAPROF_FINALIZE_REQUEST=<path>` is the one trigger the target does not
reach itself. A detached thread calls `access(2)` on the path every 20 ms and,
when the file exists and the journal is open, runs the same ordered sequence
with trigger `controller`, then creates `finalize.done` in the process's
transport directory. The process keeps running; its later CUDA work is not
recorded. The thread makes no CUPTI call until the request arrives, so an
armed and unasked run costs one failed `access` per 20 ms. `0` or unset is
off, and the capability record's `finalize_request` says whether the thread
started. `cudaprof capture --finalize-request` sets the variable to a file
in the capture's transport directory and creates that file when asked, so
one request reaches every process of the capture; see
[the cudaprof README](../../../x/cmd/cudaprof/README.md#finalizing-before-a-kill).
A forked child inherits no threads and so no watcher: it stays inert.

Two cases remain unfinalized by construction. `SIGKILL` cannot be handled at
all, so a process must be finalized before it arrives: by the request above,
or by any other trigger. A target that installs its own `SIGTERM` handler after load -- CPython
does -- replaces the producer's handler; such a target still finalizes through
`atexit` when it winds down normally, but not if it is then force-killed. A
target that runs no libc exit path and asks for neither of the other two
triggers is a third: its journal holds whatever was published before it left,
with no finalized record after it.

## Fork

`fork(2)` copies only the calling thread, so a child inherits the producer's
initialized state, its descriptors and its signal disposition, but none of its
threads. Every remaining entry point is harmful there: finalizing joins a
`pthread_t` that names no thread in the child and hangs; a record it wrote
would interleave with the parent's into one journal and break the decoder's
per-stream sequence; and the inherited `SIGTERM` handler writes the *parent's*
self-pipe, so the parent's terminator wakes with its own flag clear, returns,
and the parent loses its termination service for the rest of its life. A
`pthread_atfork` child handler therefore disowns the agent outright: it shuts
every entry point, restores the disposition the target had before load, and
closes the inherited journal descriptor and both ends of the termination pipe
rather than merely forgetting their numbers. The disposition is restored only
while the producer's own handler is still the installed one: a target that
replaced it after load owns that handler, and overwriting it in the child would
change how the child terminates. If that handler cannot be
registered, the producer says so -- a failure record and `atfork_guard` in the
capability record -- rather than leave a reader assuming a guard that is not
there.

This is inertness, not capture. A fork-without-exec child is not profiled. A
child that execs runs the constructor again and gets a real agent of its own,
which is why a forked-and-exec'd worker is captured and a forked-only one is
not; the journal descriptor is `O_CLOEXEC`, so nothing leaks across that exec.

## Per-kind accounting

`queue_pending` is the single admission path for every record kind, and the
aggregate `dropped`, `queue_dropped` and `queue_capacity_dropped` counters say
nothing about which kind was lost. Dividing a retained activity count by an
all-kind drop count compares two different populations; a receipt that did so
overstated activity loss by an order of magnitude. The finalized record
therefore carries `by_kind`, an offered/retained/dropped triple per kind,
counted with the record's own kind at admission and at drain:

    "by_kind":{"activity":{"offered":N,"retained":N,"dropped":N},"api":{...},
               "external":{...},"failure":{...}}

The identity that holds for each kind is `retained + dropped == offered`, and
summing the kinds returns the aggregate `offered`, `retained` and the sum of
the queue-drop categories. `native_dropped` is CUPTI's own loss and never
reaches admission, so it is outside this identity. `activity.retained` is also
counted independently on the drain side and must equal `activity`. Records the
producer writes outside the ring -- bootstrap, capability, finalized, a
capture-range edge, and a constructor-time failure -- are in no kind's
counters.

## Configuration

`CUDAPROF_TRANSPORT` and `CUDAPROF_SESSION` are required; without them the
producer does not initialize.

NVTX ranges reach the agent when `NVTX_INJECTION64_PATH` names the agent:
it exports `InitializeInjectionNvtx2` and `InitializeInjectionNvtx`, which
pass NVTX to `cuptiNvtxInitialize2` and `cuptiNvtxInitialize` of the
libcupti the agent loaded, as CUPTI's guide ("Initialization to Receive
NVTX Callbacks or Activity Records") has a CUPTI-based profiling library
do. The launchers set it. NVTX loads the library at the target's first
NVTX call, so under `CUDA_INJECTION64_PATH` a process that calls NVTX
loads the agent then, before `cuInit`. The capability record's
`nvtx_injection` compares the variable at startup against the agent and
its `library`: `armed` when it names either, `unset`, or `other`;
`nvtx_markers` says only that marker activity was enabled.

`CUDAPROF_API_RECORDS` chooses which runtime and driver API records reach the
journal. API records dominate journal volume: a GB10 torch training run wrote
1.77M of them, 761 MB. The default, `referenced`, keeps only the records an
activity record names by correlation id -- kernel, cooperative and graph
launches, copies, memsets, and the synchronization calls -- and counts every
other call by cbid. `all` keeps every record; `off` enables neither API kind.
The older `CUDAPROF_API_ACTIVITY=0` means `off` when `CUDAPROF_API_RECORDS` is
unset; any other value of it leaves the default. The capability record states
the mode as `api_record_mode`, and the number of cbids the default keeps as
`api_referenced_cbids`.

The kept cbids are listed in `api_referenced.h`, generated by
`gen_api_referenced.sh` from the `cupti_runtime_cbid.h` and
`cupti_driver_cbid.h` of every toolkit the agent supports; the script states
the rule. The decision is made by cbid as each API record is decoded, because
CUPTI delivers an API record before the activity record that names it.

In `referenced` mode the counts are written as `api_calls` records (kind 13):

    {"kind":"api_calls","window":W,"final":false,"domain":"runtime","part":0,
     "calls":{"<cbid>":N,...},"last":true}

one set per domain with each window and a final set once callbacks have
closed, whether or not windows are on. The counts are cumulative, so a reader
keeps the newest set and merges its parts; the final set sums to the finalized
record's `"api_calls":{"mode":"referenced","runtime":N,"driver":N}`, and each
window carries the running totals as `api_unreferenced`.

Kernel arguments are copied only when `CUDAPROF_ARGS` is set to something
other than empty, `0` or `off`; otherwise the agent arms no launch callback for
them, asks the driver for no layout, and the journal holds no argument byte.
The capability record says `"arg_capture":"collected"`, `"off"`, or
`"requested_unavailable"` (a launch callback could not be enabled), with
`arg_launch_bytes` and `arg_total_bytes`. The copy is made in the API-enter
callback of `cuLaunchKernel`, `cuLaunchKernelEx`, `cuLaunchCooperativeKernel`
and their `_ptsz` forms, and of `cudaLaunchKernel`, `cudaLaunchKernelExC` and
`cudaLaunchCooperativeKernel` and theirs. A driver launch made inside a runtime
launch is the same launch, counted as `nested` and not copied twice.

With `kernelParams` (path `params`) each parameter's offset and size come from
`cuFuncGetParamInfo` or, for a `CUkernel`, `cuKernelGetParamInfo` (CUDA
12.4+), asked once per handle and domain and cached. A runtime launch names
either a host stub, which is first resolved with `cudaGetFuncBySymbol`, or a
`CUkernel`, which nvcc 13 passes for `<<<>>>`; an address inside a loaded
object is a stub, and any other handle is a `CUkernel` only if
`cuKernelGetLibrary` accepts it. With `extra` (path `extra`) the buffer named by
`CU_LAUNCH_PARAM_BUFFER_POINTER` and `CU_LAUNCH_PARAM_BUFFER_SIZE` is copied
as passed. Either way the bytes are the device-side image, padding zero; a
pointer argument is its own value and is never followed. A size the agent
cannot learn is never written as 0: the launch or parameter is marked
`absent` with one of `no_param_info`, `unresolved` (a stub no runtime
resolved), `param_info_error`, `null_param`, `launch_bound`, `param_limit`,
`no_args`, `extra_malformed` or `unclassified` (no handle, or a runtime
launch's handle that is neither a stub nor a `CUkernel`).

A runtime launch whose handle is `unresolved` or `unclassified` -- cuBLASLt's
`cudaLaunchKernelExC` of a statically linked runtime's stub is one -- is
recorded instead by the driver launch the runtime makes inside it, whose
`CUfunction` `cuFuncGetParamInfo` can describe. The record has that driver
launch's domain, cbid, path and bytes, with `"runtime_cbid"` and
`"runtime_absent"` naming the runtime launch and why its own handle gave no
layout. It carries the runtime launch's correlation id, which is the one its
kernel activity carries (CUPTI emits no activity record for the nested driver
call), and `"nested_correlation"` if the nested callback's id differs. Only
the first nested launch is used, so each launch has one record. If the driver
cannot describe the `CUfunction` either, the launch is recorded at the
runtime level as absent for its own reason, with `"nested_absent"` and the
driver's `"nested_result"`; no size is guessed. With no nested driver launch
it is recorded absent at the runtime launch's exit.

Each launch's record says whether its stream was being captured into a
graph, asked of `cuStreamIsCapturing` in the same API-enter callback:
`"capture":"active"` for a capturing stream, `"invalidated"` for one whose
capture was invalidated, or `"unknown"` with the driver's `"capture_result"`
when the query failed (no result when the driver has no
`cuStreamIsCapturing`); a stream that is not capturing adds nothing. A launch
into a capturing stream adds a node to the graph and runs nothing, and one
into an invalidated capture fails, so no kernel record will carry either's
correlation id; a reader counts such records as `capture_only` rather than
unjoined. The kernels later replays of the captured graph run carry graph
node ids, and join, if at all, through graph node snapshots. A NULL stream is the per-thread default
stream for a `_ptsz` launch and is asked as `CU_STREAM_PER_THREAD`; otherwise
it is the legacy stream, which cannot be captured and is not asked, since
asking it while another stream captures returns
`CUDA_ERROR_STREAM_CAPTURE_IMPLICIT`. A deferred runtime launch is asked once,
at the runtime launch. The query is one driver call per launch, made only
when `CUDAPROF_ARGS` is on. Under `CUDAPROF_API_RECORDS=all` it has API
records of its own; under the default, `referenced`, none are kept, but each
is counted in `api_calls` (driver cbid 499).
A `queue_full` record carries the field too.

Each launch costs at most `CUDAPROF_ARGS_LAUNCH_BYTES` (default 4096, at most
32764): a `params` parameter that does not fit is absent as `launch_bound`, an
`extra` buffer is cut, and both count as `truncated`. The capture's budget is
`CUDAPROF_ARGS_TOTAL_BYTES` (default 64 MiB); a launch past it gets no record
and counts as `capture_bound`.

The records go to the args queue, `CUDAPROF_ARGS_QUEUE` records of 4 KiB
(default 2048, from 1 to 65536). The default is the ring's own size and
footprint, 8 MiB, fixed before any measurement; it is not tuned to a
workload. A launch reserves as many slots as its record could take parts, one
more than the bytes need at the fewest a part holds, and publishes the record
only once every part is in, so a record is in the journal whole or not at
all. A launch that finds too few free slots does not wait: it carries no
bytes, is counted as absent `queue_full` with the bytes it would have carried,
and gets a record that says so,

    {"kind":"args","correlation":C,"domain":"driver","cbid":N,"path":"params",
     "size":0,"full_size":F,"params":null,"absent":"queue_full","part":0,
     "offset":0,"hex":"","last":true}

written by the drain from a drop list as long as the queue. A launch refused
while that list is full too has no record and counts as `queue_full_unlisted`;
a reader sees its kernel as having none. The queue is checked before the
budget, so a launch refused for room is not charged to it. The capability
record says `arg_queue` when capture was asked for.

The records are kind 14, hex split across parts of one correlation id:

    {"kind":"args","correlation":C,"domain":"driver","cbid":N,"path":"params",
     "size":S,"full_size":F,"params":[{"index":0,"offset":0,"size":4},...],
     "params_beyond":false,"part":0,"offset":0,"hex":"...","last":false}
    {"kind":"args","correlation":C,"part":1,"offset":O,"hex":"...","last":true}

The finalized record carries `"args":{"launches","recorded","params","extra",
"nested","nested_captured","nested_absent","bytes","truncated","capture_bound",
"records","uncached","queue","queue_high_water","queue_full_bytes",
"queue_full_unlisted","absent":{...}}`, null when capture is off; `recorded`
plus `capture_bound` plus `absent.queue_full` is `launches`, and `records` is
every kind 14 record, drop records included. With windows on, each window
carries the running `args_queue_full`, `args_queue_full_bytes` and
`args_queue_full_unlisted`. `nested` counts every driver launch made
inside a runtime launch, `nested_captured` the runtime launches recorded by
one, and `nested_absent` those whose driver launch had no layout either.

A graph's kernels launch with no launch call: every kernel of one replay
carries the correlation id of its `cuGraphLaunch` (CUPTI: "identical to the
correlation ID in the driver or runtime API activity record that launched the
kernel"), its `graphId`, and as `graphNodeId` the CUPTI id of the executable
graph's node. Under `CUDAPROF_ARGS` the agent therefore copies a node's
parameters where the host sets them, as a graph node snapshot, and the reader
gives each replayed kernel the latest snapshot of its node whose call has a
lower correlation id than the replay's, since CUDA numbers API calls in the
order they are made. With capture off none of these callbacks is armed and
no snapshot is taken.

- Instantiation (`cuGraphInstantiate*`, `cudaGraphInstantiate*`): each
  `GRAPHNODE_CLONED` callback inside it names an executable kernel node and
  the template node it was cloned from. The pair goes into a table of
  `GRAPH_NODES` entries (8192, a build-time bound), keyed by executable graph
  and template node, and at the instantiation's exit the agent reads the
  template node with `cuGraphKernelNodeGetParams` and
  `cuGraphKernelNodeGetAttribute(CU_LAUNCH_ATTRIBUTE_DEVICE_UPDATABLE_KERNEL_NODE)`
  and records its function, module, geometry and argument bytes, under the
  instantiation's correlation id. The node id is `cuptiGetGraphNodeId` of the
  executable node, the one its kernel records carry; `tools_id` is
  `cuGraphNodeGetToolsId` where the driver has it (CUDA 13.1+). A node the
  table has no room for is recorded without bytes, `table_full`.
- `cuGraphExecKernelNodeSetParams` (and `_v2`), `cuGraphExecNodeSetParams`
  of a kernel node and `cudaGraphExecKernelNodeSetParams` take the template
  node; the agent finds the executable node by the table and records the new
  parameters under the call's correlation id, `set_params` or
  `node_set_params`. A runtime update is recorded once, by its nested driver
  call when there is one, under the runtime call's id. An update of a node the
  table does not hold is `unmapped`; `cudaGraphExecNodeSetParams` with no
  nested driver call is `runtime_node_params`, its struct unread.
- `cuGraphExecUpdate` pairs the new graph's nodes with the executable's by a
  rule the API does not document, so it is one snapshot for the executable
  graph, `exec_update`, and every node of it is unknown until its next
  snapshot. A failed update is recorded too.
- A device-updatable node can change with no host call, and a graph
  instantiated with `CUDA_GRAPH_INSTANTIATE_FLAG_DEVICE_LAUNCH` can be
  replayed by a kernel, with no correlation to order the replay by. The
  snapshot says `device_updatable` or `device_launch`, the reader holds such
  replays unknown, and in a CUDA 13 build each kernel record says
  `"device_launched"` as CUPTI's `isDeviceLaunched` does.

Snapshots are kind 14 records of payload kind `graph_args`, numbered from 1,
written through the args queue under the same bounds as a launch's, parts
stitched by snapshot number:

    {"kind":"graph_args","snapshot":S,"event":"set_params","correlation":C,
     "domain":"driver","cbid":538,"exec_id":E,"node_id":N,"template_node_id":T,
     "function":F,"module_id":M,"grid":[x,y,z],"block":[x,y,z],
     "shared_memory":B,"device_updatable":false,"device_launch":false,
     "path":"params","size":S,"full_size":F,"params":[...],"part":0,
     "offset":0,"hex":"...","last":true}
    {"kind":"graph_args","snapshot":S,"part":1,"offset":O,"hex":"...","last":true}

A snapshot the queue had no room for is written by the drain as `queue_full`,
and one past the capture's budget without bytes as `capture_bound`; either
way the reader knows the node is unknown from then on. The finalized args
object carries `"graph":{"instantiates","kernel_nodes","snapshots",
"recorded","updates","unmapped","exec_updates","table","table_high_water",
"table_full","device_updatable","device_launch","params_error",
"runtime_unread","capture_bound","queue_full","queue_full_unlisted",
"absent":{...}}`, null when the graph callbacks could not all be armed, which
the capability record's `graph_arg_capture` and `graph_nodes` also say.
Snapshots do not count as launches. A reader that finds fewer snapshots than
`snapshots` cannot tell which node the missing one updated, and joins no
replay.

The cudaprof launchers (capture, record and stream) export every budget
above and below -- `CUDAPROF_BUFFER_POOL`, `CUDAPROF_ARGS_QUEUE`,
`CUDAPROF_ARGS_LAUNCH_BYTES`, `CUDAPROF_ARGS_TOTAL_BYTES`, the module and PC
sampling limits, `CUDAPROF_STREAM_TIMEOUT_MS`, `CUDAPROF_FLUSH_INTERVAL_MS`
and `CUDAPROF_WINDOW_MS` -- at a flag's value (`--args-queue`,
`--args-launch-bytes`, `--args-total-bytes`, `--buffer-pool`,
`--flush-interval`, `--pcsampling-period`, `--window-ms`) or the default, so a
value inherited from the caller's environment cannot change the run; record
and stream honour an inherited `CUDAPROF_WINDOW_MS` without `--window-ms`, as
their help says. Capture's status, record's `native-knobs.json` beside the
journals and stream's standard error list every `CUDAPROF_` variable the
agent reads with the value the target got and its source, and capture checks
the budgets against the capability record. A test diffs the list against
this source.

`CUDAPROF_API_CALLBACKS=all` (capture `--api-callbacks all`, record/stream
`-api-callbacks all`) is a diagnostic. `CUDAPROF_API_RECORDS=all` keeps every
API record CUPTI's runtime and driver activity kinds deliver; this mode also
enables the callback API for every runtime and driver cbid
(`cuptiEnableDomain`) and writes one kind 16 record per call at its exit:

    {"kind":"api_callback","domain":"driver","cbid":304,"name":"cuCtxGetCurrent",
     "correlation":C,"tid":T,"start":ENTER_NS,"end":EXIT_NS,"result":R}

`start` is the enter callback's CLOCK_MONOTONIC time, carried to the exit in
CUPTI's `correlationData`; `result` is the call's return value, `null` where
CUPTI gives none. A call the activity kinds do not report, or one the
default referenced mode only counts, is then in the journal with its
correlation id, and cudaprof's status puts each cbid's callbacks beside its
activity records (`api_callbacks`, `callback_only`). The agent's own runtime
and driver calls -- module and parameter lookups and `cuStreamIsCapturing` --
are made with the agent's `resolving` flag set, so their records carry
`"agent":true` and are never counted as the target's. Records go through the
ring; one it has no room for is dropped and counted under
`by_kind.api_callback`, and the finalized record's
`"api_callbacks":{"mode":"all","app":{...},"agent":{...},"no_enter":N}`
counts every call recorded. The capability record states
`api_callback_mode` (`all`, `requested_unavailable` or `off`). Off, the
default, enables no extra callback and writes no record; another value is
refused in a failure record. Every call the target makes takes a ring
admission, so its overhead is not the default configuration's: a capture
with it is labelled diagnostic, and a campaign or A/B arm that uses it is
UNQUALIFIED at best.

`CUDAPROF_DIAG_TIMING=1` (capture `--diag-timing`, record/stream
`--diag-timing=on`) times the agent's own work on the target's time, to say
whether slow steps line up with it. It is off by default and exported either
way; off, no span is taken and the journal holds no diag record. On, each of
these is noted with its start and end in CLOCK_MONOTONIC nanoseconds, its
bytes, its record count and the id of the thread whose time it took
(`gettid(2)` on Linux, as `diag_tid` in the capability record says):

- `write`: one drain batch, from taking the journal lock until the `writev`
  (a `sendmsg` under `CUDAPROF_STREAM`) returns;
- `write_record`: one record written outside the ring;
- `cupti_flush`: one `cuptiActivityFlushAll`, which includes any buffer
  completion it caused;
- `buffer_complete`: one buffer-completed callback, with the buffer's valid
  bytes and the records decoded from it;
- `admit_wait`: one record waiting for room in the ring, on the thread that
  offered it: the buffer completion's, or one of the agent's own writers,
  never a launch's argument record;
- `module_file`: one module image written beside the journal.

The agent issues no `fsync` while the target runs; its one `fsync`, at close,
follows the finalized record. Spans go to one of two fixed buffers of 8192
(`DIAG_EVENTS`) and are written every 100 ms as kind 15 records:

    {"kind":"diag","type":"io","seq":S,"final":false,"part":0,"output":"file",
     "overflow":O,"events":[["write",START,END,BYTES,RECORDS,TID],...],"last":true}

A span that finds its buffer full is counted, never dropped silently:
`overflow` is the running total, and the finalized record's
`"diag":{"period_ms","events_capacity","records","kinds":{...},"args_copy":{...}}`
gives each kind `noted`, `emitted`, `overflow` and `unemitted` (noted after
the last diag record), which sum to `noted`. Every journal write holds the
journal lock across its span, so the `write` and `write_record` spans never
overlap and their bytes, summed, end on a frame boundary of the journal.

With argument capture on, each launch's copy -- from the callback's entry to
its return, layout query included -- is folded per period into one record:

    {"kind":"diag","type":"args_copy","seq":S,"final":false,"start":T0,"end":T1,
     "count":N,"sum_ns":X,"max_ns":M,"queried":Q,"hist":[...40 buckets...],
     "slowest":[[ENTER,EXIT,CORRELATION,QUERIED,TID],...]}

`hist[i]` counts copies of 2^i to 2^(i+1) ns, `queried` those that asked the
driver for a layout, and `slowest` the 16 slowest, slowest first, each with
the launching thread's id.
`cudaprof diag [-steps FILE] JOURNAL|DIR` prints all of it as JSON and, given
the workload's step boundaries in the same clock (Python's
`time.monotonic_ns` reads CLOCK_MONOTONIC on Linux), the spans that overlap
each step and a comparison of the p99 steps with the rest. It also totals the
spans and slowest copies by thread, and splits each step's admission waits by
the thread that waited, so the waits can be told apart from the launches. CLOCK_MONOTONIC is
host-wide, so the join holds across a container boundary unless the
container runs in its own time namespace.

CUPTI records into activity buffers the agent lends it from a fixed pool of
4 MiB buffers, 32 by default; `CUDAPROF_BUFFER_POOL` sets the count, from 1 to
128. The pool hands out its lowest free buffer, so its resident cost is the
most buffers CUPTI ever held at once, `touched` x 4 MiB, at most 128 MiB at the
default. A request the pool cannot meet is answered at once with no buffer, and
CUPTI drops records until one comes back; those drops are in `native_dropped`,
and the requests are counted as `exhausted`. The capability record states
`buffer_bytes` and `buffer_count`; the finalized record carries
`"buffer_pool":{"buffers","buffer_bytes","granted","exhausted","high_water","touched"}`,
and each window `buffers_exhausted` and `buffers_high_water` so far.

Memset activity is off unless `CUDAPROF_MEMSETS=1`. With it on, CUDA 13
`cuGraphLaunch` has faulted inside libcuda, called from CUPTI, for an MLX
workload that relaunches cached graph execs updated with captured memset
nodes. The capability record's `memsets_requested` says which was asked for.

`CUDAPROF_CAPTURE_RANGE=cudaProfilerApi` collects only between the target's
profiler-API start and stop, and `CUDAPROF_FINALIZE=profiler-stop` ends the
capture at a stop. Each is answered on its own: one subscription serves both,
because CUPTI allows one subscriber per process, and either request can be met
while the other is not.

`CUDAPROF_FLUSH_INTERVAL_MS` asks for a `cuptiActivityFlushAll` every so many
milliseconds. The default, 0, is off, because a flush a run does not need
spends CUPTI callback latency on the target's own threads for nothing. It
bounds how much of a run is held inside CUPTI for a target that neither fills
a buffer nor reaches any trigger. The flush runs on its own thread rather than
in the drain: `cuptiActivityFlushAll` delivers the buffer on the thread that
calls it, so a drain thread that flushed would be inside `buffer_completed`
offering a whole buffer to a ring only it can empty, and every record past
`PENDING_RECORDS` would wait out the admission deadline and then be dropped
for capacity. Records published this way reach the journal with no finalized
record after them, which is what they are -- a partial capture -- and the
consumer reads them as one.

The capability record states both policies the way it states
`sigterm_finalize` and `atfork_guard`: `"finalize"` is `exit`,
`profiler-stop`, or `requested_unavailable` where the mode was asked for and
no stop trigger could be armed, and `"flush_interval_ms"` is the interval this
process is actually running, which is 0 if the flush thread could not be
started. Both say what this process will do rather than what was requested.

`CUDAPROF_WINDOW_MS` asks for a window record every so many milliseconds,
written while the target runs. Each carries cumulative counts taken at
admission -- activity, API and external records offered and dropped, CUPTI's
own loss, and the launch-slot counters below -- and `idle` when no activity
was offered during the window, so a quiet stretch reads as such rather than
as a gap. A reader can therefore see loss before the finalized record exists,
or when it never will. The final window is written once callbacks have left,
so its totals equal the finalized record's; retained counts are not in it,
because the drain may still hold records it has counted. The default, 0, is
off, and the capability record's `window_ms` is the period in force.

The launch-slot table maps a launch's correlation id to the module of the
function it launched, so a kernel record can name its module. It has
`LAUNCH_SLOTS` entries (131,072 by default, one MiB of table storage per
producer), keyed by correlation id modulo that size. Each entry is one
64-bit word holding both ids, written only
over an older correlation, so concurrent launching threads can neither tear
an entry nor leave an older launch in it. The finalized record's
`launch_slots` counts launches seen, records that found their launch (`hits`),
records that found a later launch in their slot because the table wrapped
before they were decoded (`overwritten`), records that found none
(`unfilled`), and the misses among records decoded once shutdown began
(`exit_misses`). Misses are counted only while module capture
(`CUDAPROF_MODULES=1`) arms the launch callbacks.

The finalized `graph_modules` object counts replay kernel lookups with a
known module (`matched`), a node entry without a module (`unbound`), or no
node entry (`missing`). Clone bookkeeping does not contribute to these
counts. `table_full` counts binding insertions refused at capacity, and
counts insertions independently of the number of replays. This object is
absent when module capture is off. The capture status retains it under
`module_join.graph_modules`.

Under lazy loading (`CUDA_MODULE_LOADING=LAZY`, the default) a module loads
inside the first launch of any of its kernels, so only that kernel's handle
is bound by the load; the runtime's own lookups raise no callback at all.
A launch whose handle is not in the function table is therefore resolved
once, at its exit callback, through documented calls: `cuKernelGetLibrary`
(and `cuLibraryGetModule`) for a CUkernel, `cuFuncGetModule` for a
CUfunction, and, for a runtime host stub, `cudaGetFuncBySymbol` from the
runtime that registered the stub -- found with `dlsym` in the stub's object
and its dependencies, or in that object's static symbol table when the
runtime is linked statically. A runtime launch's handle is a stub when it lies
inside a loaded object and otherwise a `CUkernel`, as nvcc 13 passes for
`<<<>>>`. The image handle the driver names is looked up among those the load
chain bound, and a launch that loaded a module binds its image the same way
(a seed). The answer is cached per handle and a failure per handle and
domain. The finalized record's `module_resolution` counts the `attempts`,
partitions them into `resolved`, `no_driver`, `no_runtime`, `runtime_error`,
`driver_error`, `unknown_module` (a module loaded outside any launch, as
under eager loading), `table_full` and `unclassified` (a runtime handle that
is neither a stub nor a `CUkernel`), and counts `seeded` and `seed_failed`
loads. These calls appear in CUPTI's API records like any other; the agent
ignores the callbacks they raise.

`CUDAPROF_CRASH_TRACE=N` (1 to 4096) enables the driver and runtime API
callback domains on the same subscription and keeps every callback in a
4096-entry ring: time, thread, domain, cbid, site, correlation id and CUPTI's
function name, claimed with one fetch-add and published by a sequence number,
so a callback never locks or allocates. Handlers for SIGSEGV, SIGBUS, SIGILL,
SIGFPE and SIGABRT, installed with `SA_ONSTACK` so a Go runtime forwards
faults in C code to them, write the last N entries to standard error with
write(2), restore the previous disposition, and let the signal end the
process: a fault recurs when the handler returns, and a sent signal is raised
again. The ring is not written to the journal, which a fault leaves
unfinalized. `"crash_trace"` in the capability record is `armed`, `off`, or
`requested_unavailable` where the domains could not be enabled or no handler
installed.

The identity in every event includes protocol and ABI versions, compiled
architecture, process generation, PID, nonzero session nonce, and a CUPTI
version field (zero until a real CUPTI loader records one). The queue
uses caller-owned fixed storage. `cudaprof_native_agent_emit` copies a bounded
payload and never waits; queue exhaustion changes the state to
`BUFFER_EXHAUSTED` and increments a loss counter. Callback admission is
rejected after shutdown begins. Finalization is allowed only after callbacks
have left and the controller has drained the queue; otherwise the state is
`SHUTDOWN_UNRESOLVED`.

Build and run the native-only tests without writing a repository binary:

```sh
mkdir -p "$HOME/tmp/cudaprof-native"
cc -std=c11 -Wall -Wextra -Werror -pedantic -I. \
  agent.c buffer.c agent_test.c \
  -o "$HOME/tmp/cudaprof-native/agent-test"
"$HOME/tmp/cudaprof-native/agent-test"
```

This test proves protocol validation, bootstrap/ready transitions, callback
shutdown ownership, bounded payload copying, queue overflow accounting, and
architecture rejection. It is not a CUDA hardware witness.

The CUPTI producer has its own controls in `../nativecontrol`. They compile
`cupti_agent.c` against the stub CUPTI in `testcupti/` and drive it through
`cupti_agent_control.c`, so the sustained, burst, termination-race,
forced-kill, fork, capture-range, finalization and configuration scenarios run
on any host with a C toolchain:

```sh
go test ./internal/cudainject/nativecontrol/
```

Those controls decode the journal the producer actually wrote and reconcile
offered against retained and dropped. They are not a CUDA hardware witness
either: the stub delivers synthetic buffers through the producer's registered
callbacks, and a real CUPTI run remains the only evidence about CUPTI. A CUPTI build
must record the exact CUDA toolkit, CUPTI version, compiler, target
architecture, loader path, and collector capability result before claiming
activity capture. The producer currently qualifies kernel, memcpy, and API
activity only; deeper counters, code images, PC sampling and child-process
aggregation remain separate dispositions. Queue loss is reported by origin
(oversize, contention, or capacity) in the finalized record.

`CUDAPROF_METRICS` names a directory holding a hardware-counter request, or
is unset, empty, `0` or `off` for none. `cudaprof capture` fills the directory
before the target starts, without asking the device what it is: `request.txt`
(lines of `key value`: `sets`, `skip`, `budget_ppm`, `gap`, `exclude`; an
unknown key refuses the request) and, for each chip the loaded CUPTI can
configure the counters for, a directory named for the chip holding
`config.bin` (a range-profiler configuration image), `names.txt` (the counter
names, one a line) and a `request.txt` of its own with `passes`. At the first
launch worth sampling the agent asks CUPTI for the chip of that launch's
context, takes that chip's directory, and names the chip in its report. It
then enables CUPTI's range profiler on the context and starts it around single
launches, at most `sets`
complete sets of values per kernel symbol and `budget_ppm` of the time since
the first launch. Under `CUDAPROF_CAPTURE_RANGE=cudaProfilerApi`, only
launches that enter while collection is active count toward sampling. See
the comment at the top of `cupti_metrics.h` for sample costs and multi-pass sets.
At finalization it writes `metrics-PID-GENERATION.json` and one counter image
per set, `metrics-PID-GENERATION-N.cdi`, into the same directory. A `.cdi`
file is a 56-byte header and then the image: the bytes `CUDAPCDI`, a header
version (1), the CUPTI version, the chip name in 32 NUL-padded bytes and the
image length, integers little-endian. CUPTI's evaluator does not check an
image and has faulted on one another CUPTI wrote, so cudaprof evaluates only
an image whose header names its own CUPTI version and the capture's chip, and
records any other as that set's error. Nothing is
written to the journal and the capability record does not mention it. A
kernel the profiler refuses is marked failed in the report and not tried
again; any other failure is the report's `reason`. Neither changes what the
agent journals. Launches inside a CUDA graph are not sampled: the sampler
sees driver launch calls. The test harness emulates the range profiler
(`testcupti/cupti_range_profiler.h`), and its `metrics` scenario launches
kernels by symbol.

`CUDAPROF_PLAN=1` writes `plan.jsonl` into the worker's transport
directory, beside the journal: one JSON line per driver call a launch plan
is built from (allocations, frees, copies, fills, launches, function
attributes, synchronization, profiler start and stop, and calls a plan
cannot replay), in call order. It needs `CUDAPROF_ARGS`, whose records carry
the parameter bytes, and refuses with a failure record without it. The lines
are written on the calling thread, so a run with the plan on is never timed.
`CUDAPROF_PLAN_COPY_BYTES` (default 1 MiB) bounds the host bytes kept for a
host-to-device copy inside the profiler range. `CUDAPROF_PLAN_SKEW=N` makes
the agent allocate 1 to 15 seeded 2 MiB pads before each `cuMemAlloc`, so a
second capture places the target's buffers at other distances; see the
comment at the top of `cupti_plan.h` for the line format and
`../../../x/obs/diag/kernelcheck/launchplan` for the reader.

## Building the CUPTI Producer Shared Library (.so)

`build_agent.sh` is this recipe as a script, and `go generate
./x/cmd/cudaprof` runs it. With no argument it installs `cupti_agent.so`
where `go install` puts binaries, which is one of the places `cudaprof
capture` looks, so a capture then needs no `--inject`:

```sh
go generate ./x/cmd/cudaprof
cudaprof capture -o cap.pprof -- ./target
```

Where there is no Go toolchain, no git, or no checkout, `cudaprof agent`
writes these sources from the cudaprof binary with a `build.sh` that needs
only a C compiler and the toolkit, and `cudaprof agent -build` compiles
them. That agent's revision is `sources-` and a hash of its sources rather
than a commit; see the cudaprof README.

The recipe itself, to build elsewhere or by hand:

```sh
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
CUDA_TARGET="$(uname -m)-linux"
[ "$CUDA_TARGET" = "aarch64-linux" ] && CUDA_TARGET="sbsa-linux"

# The revision this agent was built from, stamped into its capability record.
# Omit it and the record simply carries no agent_revision, which is honest but
# means a reader cannot tell this agent from one built before the capability it
# reports on existed.
REV="$(git rev-parse --short HEAD)$(git diff --quiet || echo -dirty)"

cc -std=c11 -O2 -fPIC -shared \
  -DCUDAPROF_AGENT_REVISION="\"${REV}\"" \
  -I"${CUDA_HOME}/targets/${CUDA_TARGET}/include" -I"${CUDA_HOME}/include" -I. \
  cupti_agent.c -o "$HOME/tmp/libcupti_agent.so" \
  -L"${CUDA_HOME}/targets/${CUDA_TARGET}/lib" -L"${CUDA_HOME}/lib64" -lcupti -lpthread
```

The capability record carries two identities and needs both: `agent_revision`
names the source this `.so` was built from, and `producer` names the `cudaprof`
that read it. They are separate artifacts resolved separately -- the `.so` is
found next to the executable -- so either can be older than the other, and a
record naming only one still cannot say what it describes. An identity the
build did not supply is written as an absent field rather than as `"unknown"`,
because a reader will treat any present value as an answer.

A capture that spans processes loads one agent per process and merges their
activity records into one set, but publishes one capability record, taken from
the target's journal. When the processes ran different agents that record
describes part of the capture in the same words it would use for all of it, so
`cudaprof` adds a `producer_scope` block naming the agent the record describes,
the processes it does not, and how many records they contributed. The block is
absent when every contributing process ran the same agent: a caveat present on
every capture is one a reader learns to skip.

The library exports `cudaprof_push_external`, `cudaprof_pop_external` and
`cudaprof_finalize` for a target that drives them itself. A target that does
not link against the library resolves them with `dlsym(RTLD_DEFAULT, ...)`
once it is loaded; a resolution that fails means no agent is present, which is
how an uninjected run of the same binary behaves.

**Version compatibility and layout gating**:
The agent enforces major version compatibility between compile-time headers and the target's active runtime (e.g. CUDA 12 `Kernel9` vs CUDA 13 `Kernel10`). Within CUDA 13 (13.0 through 13.4+), activity record structures grow append-only; the agent dynamically verifies via `cuptiActivityGetStructSize` (on runtimes exporting it) that the active runtime's record sizes satisfy the compiled layout requirements (`sizeof(Kernel10) == 216` and `sizeof(Memcpy6) == 96`), allowing minor- and update-version skews to collect cleanly while safely rejecting genuine layout incompatibilities. Both `compile_cupti` and `runtime_cupti` versions are recorded in the capability record.

