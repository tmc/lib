# Retained submission links

`cudaprof correlate [-domain driver|runtime] capture.pprof` writes a versioned
JSON report with device activities, retained host calls, NVTX ranges, and links
indexing those arrays. The driver domain is the default. Links match exact
correlation IDs within the process-generation journal; they do not match by
kernel name, timestamp proximity, thread scheduling, or stream order.

Each link carries separate API and range resolution states:

- `matched`: one retained API call, or one innermost enclosing NVTX range.
- `missing`: the capture does not retain a usable identity or matching record.
- `ambiguous`: more than one candidate shares the identity, or enclosing ranges
  cross or have identical boundaries.
- `unsupported`: the retained fields cannot resolve the relationship, including
  graph nodes, or a range whose API link is unresolved and ambiguous.

An NVTX range must enclose the whole host API interval on the same process and
thread. GPU execution may finish after that range closes. Cross-thread work
needs instrumentation on the submitting thread. Multiple streams may link to
the same API; summing API time once per linked kernel double counts that call.
Repeated IDs remain ambiguous even when timestamps suggest a likely candidate.
Runtime links for transfers are unsupported because the timeline projection
retains only one transfer correlation field.

Graph provenance and host stacks are unsupported. Existing graph IDs identify
membership, but cannot distinguish graph construction from replay submission.
The command refuses incomplete or omitted journals through the same journal
qualification checks used by timeline analysis. Unpaired NVTX markers are
reported separately. A submission link establishes retained host provenance;
it alone does not explain a slow kernel or qualify a performance comparison.

CPU regression tests cover asynchronous execution, process generations,
threads, nesting, overlapping ranges, repeated IDs and graph limitations. No
GPU capture or marker-overhead measurement accompanies this change.

## The correlation contract

These rules hold for every journal the capture agent writes and every artifact
cudaprof derives from one. A consumer outside this repository can rely on them.

- A correlation is scoped by the stream it came from: session, process and
  process generation in each record header. A CUPTI correlation ID or an
  external ID means nothing without that scope, so two processes, or one
  process before and after exec, never share an ID space.
- Parentage is by exact ID only: the CUDA correlation ID between an API call
  and its device activity, and the external ID a producer pushed through
  `cuptiActivityPushExternalCorrelationId` between a framework scope and the
  CUDA calls made inside it. Nothing is joined by time overlap, name, thread or
  stream order. A record without an exact link has no parent; it is not given
  the nearest one.
- IDs are unsigned 64-bit integers. The journal writes them as JSON numbers and
  cudaprof decodes them into uint64; every artifact meant for other readers
  (pprof labels, Perfetto annotations) carries them as decimal strings, because
  a float64 reader rounds every ID above 2^53 to another valid ID.
- Loss and delivery are reported separately. `dropped` and `by_kind` in the
  finalized record count records the agent was offered and did not retain;
  CUPTI's own loss is `native_dropped`. A journal with no finalized record was
  not delivered whole, whatever its counts say, and is read as partial.

- A graph replay's kernel records carry the correlation ID of the
  `cuGraphLaunch` that replayed the graph, all of them the same one, and a
  graph node id. Their arguments come from the snapshot of that node taken at
  the latest host call that set it, an instantiation or an update, whose own
  correlation ID is lower than the replay's. A snapshot never applies to a
  replay launched before its call, and a whole-graph `cuGraphExecUpdate`, a
  device-side update or a lost snapshot makes the node unknown rather than
  leaving it the parameters it had; see `internal/cudainject/native`.

The frame header those records travel in is defined in
`internal/cudainject/wire`, and `TestHeaderBytes` there pins it byte for byte.

### Mapping from the graphsignal-go correlation ABI (v3)

graphsignal-go's `gstrace_abi.h` states the same model for its own recorder.
A consumer of both can translate field by field:

| gstrace v3 | cudaprof journal |
|---|---|
| producer generation (16 random bytes per process, new on fork) | session nonce + process + generation in every record header; a forked child without exec writes nothing |
| correlation = (generation, kind, id) | (session, process, generation, `external_kind`, `external_id`) |
| kind k pushed as `CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0+k` | `external_kind` is the CUPTI kind as recorded; no offset is applied |
| `gstrace_next_id`: ids from 1, never reused, 0 means none | ids are whatever the producer pushed; a record with correlation 0 is dropped as unjoinable |
| push not returning `GSTRACE_OK` binds nothing | only external-correlation activity CUPTI emitted is recorded; a failed push leaves no record |
| `gst_link.flags` SLOT / EXT_VERIFIED / EXT_MISMATCH | no equivalent yet |
| STATS `SLOT_OVERWRITTEN` | `launch_slots.overwritten` in the finalized and window records |
| STATS `SLOT_MISSES` | `launch_slots.overwritten + launch_slots.unfilled` |
| STATS `SLOT_MISSES_EXIT` | `launch_slots.exit_misses` |
| STATS `SLOT_NESTED`, `LAG_FLUSHES` | no equivalent yet |
| WINDOW records (aggregates per window, `IDLE` flag) | window records (cumulative loss and slot counters, `idle` flag), with `CUDAPROF_WINDOW_MS` |
