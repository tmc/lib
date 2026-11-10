# Serving Settings Inventory

All `llama-infer` serving settings, CLI flags, and bootstrap environment inputs are registered in `examples/internal/servesettings`. Every `LLAMA_SERVE_*` runtime environment variable read has been removed from production code and replaced with a typed setting and CLI flag. Serving bootstrap reads process environment through `servesettings.BootstrapEnvironment`, which consults only aliases declared by `Specs`; serving files do not inject an opaque environment lookup function.

## Live Re-Warm and Step-Lock Behavior

Non-graph live transitions (`live_next_step` with `graph_impact = none`, or `live_next_request`) validate and stage host resources (including step-log and trace output files) before acquiring `serveBackend.stepMu`, then swap the active snapshot pointer at the step boundary without capturing any CUDA graphs.

With default settings (`serve.pre_capture_graphs = false`), `warmSettings` captures no bf16 CUDA graphs at startup or during live transitions; for fp8 it keeps the 9 decode graphs built at startup on the initial attach and re-captures those 9 shapes on a live transition. Other missing shapes are captured on first use via `s.graph(sh)` (matching the `b9ede6838` baseline). When opt-in `serve.pre_capture_graphs = true` is enabled, `warmSettings` pre-captures the conservative shape set under `serveBackend.stepMu` because `serveStep` shares one device arena and CUDA stream; the resulting step-path stall duration is measured and recorded in `serveGraphWarmStats.DurationMS` and `Snapshot.WarmDurationMS`.

When flight recording starts, it snapshots `trace.tail_keep_on_error`, `trace.tail_ttft_threshold_ms`, `trace.tail_itl_threshold_ms`, and `trace.continuous_events_per_minute`. Changing those values while flight recording is active is NACKed and requires restart; their registry mutability remains live for other modes. Zero TTFT and ITL thresholds disable their respective flight triggers. A zero continuous-event target sets no configured continuous target, while flight recording retains its hard limit of 30,000 spans plus events per minute.

Opt-in `-spec-ngram=1..3` prepares the singleton verification graph widths up to `K+1` at startup and after graph-affecting transitions, independently of `serve.pre_capture_graphs`. It speculates only for one active, untraced request with no pending prefill; other steps use ordinary decode. Step logs record drafted and accepted proposal counts, acceptance rate, and emitted tokens per speculative step. Descriptor execution/logging rejects this flag until its replay format can distinguish accepted outputs from speculative candidates. Metal rejects this flag because verification requires CUDA serving on Linux. Verification uses the same `runWith` step path, so explicit `trace.sample=every:N` counts actual step calls, not emitted tokens. Scheduler TPOT samples amortize each decode step over its emitted tokens; timing qualification reports mean TPOT per request, not intra-block delivery gaps. Native token parity and speedup require qualification.

## Registered Settings

| Key | Resource.Field | Flag | Env | Type | Default | Range | Mutability | Graph Impact | Notes / Replaced Env |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `serve.spec_ngram` | `model.SpecNgram` | `-spec-ngram` | — | `int` | `0` | `0 off; 1..3 draft tokens` | `restart_only` | `startup` | Prepares causal verification graphs |
| `serve.slots` | `model.ServeSlots` | `-serve-slots` | — | `int` | `0` | `0 auto; 1..64` | `restart_only` | `startup` | Sizes startup KV slot pool |
| `serve.batch_wait_ms` | `scheduler.BatchWaitMS` | `-serve-batch-wait-ms` | — | `float64` | `0` | `0..500` | `live_next_step` | `none` | Scheduler gather window (ms) |
| `serve.burst_coalesce_ms` | `scheduler.BurstCoalesceMS` | `-serve-burst-coalesce-ms` | — | `float64` | `0` | `0..500` | `live_next_step` | `none` | Replaces `LLAMA_SERVE_BURST_COALESCE_MS` |
| `serve.step_budget_ms` | `scheduler.StepBudgetMS` | `-serve-step-budget-ms` | — | `float64` | `0` | `0..500` | `live_next_step` | `none` | Replaces `LLAMA_SERVE_STEP_BUDGET_MS` |
| `serve.step_budget_mult` | `scheduler.StepBudgetMult` | `-serve-step-budget-mult` | — | `float64` | `0` | `0 or 1.05..10` | `live_next_step` | `none` | Replaces `LLAMA_SERVE_STEP_BUDGET_MULT` |
| `serve.cost_decode_base_ms` | `scheduler.DecodeBaseMS` | `-serve-decode-base-ms` | — | `float64` | `0` | `0..500; positive when budget enabled` | `live_next_step` | `none` | Replaces `LLAMA_SERVE_DECODE_BASE_MS` |
| `serve.cost_decode_row_ms` | `scheduler.DecodeRowMS` | `-serve-decode-row-ms` | — | `float64` | `0` | `0..50` | `live_next_step` | `none` | Replaces `LLAMA_SERVE_DECODE_ROW_MS` |
| `serve.cost_prompt_row_ms` | `scheduler.PromptRowMS` | `-serve-prompt-row-ms` | — | `float64` | `0` | `0..50; positive when budget enabled` | `live_next_step` | `none` | Replaces `LLAMA_SERVE_PROMPT_ROW_MS` |
| `serve.admission_log` | `scheduler.AdmissionLog` | `-serve-admission-log` | — | `bool` | `false` | `false\|true` | `live_next_step` | `none` | Replaces `LLAMA_SERVE_ADMISSION_LOG` |
| `serve.green_decode_sms` | `scheduler.GreenDecodeSMs` | `-serve-green-decode-sms` | — | `string` | `""` | `empty\|off\|1..256 SMs\|percent such as 25%` | `restart_only` | `startup` | Splits the SMs into a decode and a prefill green context; prefill steps run beside decode steps. Off by default; needs bf16, one rank, no speculation, descriptors or prefix cache |
| `serve.green_ignore_coscheduling` | `scheduler.GreenIgnoreCoscheduling` | `-serve-green-ignore-coscheduling` | — | `bool` | `false` | `false\|true` | `restart_only` | `startup` | Splits with `CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING` so the partitions cover more SMs (GB10: 48 of 48, not 32) |
| `serve.step_log_path` | `tracing.StepLogPath` | `-serve-step-log` | — | `string` | `""` | `path` | `live_next_step` | `none` | Replaces `LLAMA_SERVE_STEP_LOG` |
| `serve.prompt_rows_per_step` | `prefill.PromptRowsPerStep` | `-serve-prompt-rows-per-step` | — | `int` | `512` | `1..512; prompt rows within serveMixedRows total capacity` | `live_next_step` | `warm_before_activation` | Mixed-step prompt row cap |
| `serve.prefill_rows` | `prefill.ChunkRows` | `-serve-prefill-rows` | — | `int` | `512` | `64..4096` | `live_next_step` | `warm_before_activation` | Replaces `LLAMA_SERVE_PREFILL_ROWS` |
| `serve.burst_prefill_tokens` | `prefill.BurstPrefillTokens` | `-serve-burst-prefill-tokens` | — | `int` | `512` | `512..4096` | `live_next_step` | `warm_before_activation` | Replaces `LLAMA_SERVE_BURST_PREFILL_TOKENS` |
| `serve.untiled_prefill_attn` | `prefill.UntiledAttention` | `-serve-untiled` | — | `bool` | `false` | `false\|true` | `live_next_step` | `warm_before_activation` | Replaces `LLAMA_SERVE_UNTILED` |
| `serve.eager` | `prefill.Eager` | `-serve-eager` | — | `bool` | `false` | `false\|true` | `live_next_step` | `warm_before_activation` | Replaces `LLAMA_SERVE_EAGER` |
| `serve.pre_capture_graphs` | `prefill.PreCaptureGraphs` | `-serve-pre-capture-graphs` | — | `bool` | `false` | `false\|true` | `live_next_step` | `warm_before_activation` | Opt-in startup/transition graph pre-capture |
| `serve.prefix_cache` | `prefill.PrefixCache` | `-serve-prefix-cache` | — | `bool` | `false` | `false\|true` | `live_next_step` | `none` | Content-addressed 16-token block KV prefix cache |
| `serve.pageable_io` | `prefill.PageableIO` | `-serve-pageable-io` | — | `bool` | `false` | `false\|true` | `restart_only` | `startup` | Replaces `LLAMA_SERVE_PAGEABLE_IO`, `LLAMA_SERVE_PAGEABLE` |
| `serve.sync_detokenize` | `prefill.SyncDetokenize` | `-serve-sync-detokenize` | — | `bool` | `false` | `false\|true` | `restart_only` | `startup` | Replaces `LLAMA_SERVE_SYNC_DETOKENIZE`, `LLAMA_SERVE_SYNC_DETOK` |
| `serve.host_timing` | `tracing.HostTiming` | `-serve-host-timing` | — | `bool` | `false` | `false\|true` | `live_next_step` | `none` | Replaces `LLAMA_SERVE_HOST_TIMING` |
| `serve.max_active` | `admission.MaxActive` | `-serve-max-active` | — | `int` | `64` | `1..64; logical cap within preallocated slots` | `live_next_request` | `none` | Logical active request limit |
| `serve.default_max_tokens` | `admission.DefaultMaxTokens` | `-gen-tokens` | — | `int` | `64` | `1..model.max_seq_len` | `live_next_request` | `none` | Default max generated tokens (HTTP default 64; CLI one-shot `-gen-tokens` default 10) |
| `trace.mode` | `tracing.Mode` | `-trace-mode` | — | `string` | `""` | `empty\|off\|telemetry\|step\|host\|kernel-timestamps\|iket-kernel\|iket-stage\|iket-warps` | `restart_only` | `startup` | Selects tracing mechanism; empty preserves existing switches |
| `trace.sample` | `tracing.Sample` | `-trace-sample` | — | `string` | `""` | `all\|every:N\|request\|tail:duration` | `restart_only` | `startup` | Selects continuous, request or flight acquisition |
| `trace.out` | `tracing.Out` | `-trace-out` | — | `string` | `""` | `path` | `restart_only` | `startup` | Step log, continuous OTLP file, or request output directory according to mode |
| `trace.telemetry` | `tracing.Telemetry` | `-telemetry` | — | `bool` | `false` | `false\|true` | `restart_only` | `startup` | Starts the serving GPU monitor; explicit non-off modes also enable telemetry |
| `trace.requests_enabled` | `tracing.RequestsEnabled` | `-trace-requests` | — | `bool` | `false` | `false\|true` | `live_next_request` | `requires_compiled_tracing` | Per-request tracing gate |
| `trace.requests_token` | `tracing.RequestsToken` | `-trace-requests-token` | — | `string` | `""` | `any` | `live_next_request` | `none` | Secret request-tracing token |
| `trace.requests_dir` | `tracing.RequestsDir` | `-trace-requests-dir` | — | `string` | `"llama-traces"` | `path` | `live_next_request` | `none` | Request trace output directory |
| `trace.requests_max_concurrent` | `tracing.RequestsMaxConcurrent` | `-trace-requests-max` | — | `int` | `1` | `1..64` | `live_next_request` | `none` | Max concurrent traced requests |
| `trace.requests_max_steps_per_sec` | `tracing.RequestsMaxStepsPerSec` | `-trace-requests-steps-per-sec` | — | `int` | `20` | `1..1000` | `live_next_step` | `none` | Max traced steps per second |
| `trace.request_phases_out` | `tracing.RequestPhasesOut` | `-trace-request-phases-out` | — | `string` | `""` | `path; empty off` | `restart_only` | `startup` | Phase-only request trace file: every request's request and phase spans, no kernel instrumentation |
| `trace.request_phases_queue` | `tracing.RequestPhasesQueue` | `-trace-request-phases-queue` | — | `int` | `4096` | `1..1048576` | `restart_only` | `startup` | Finished requests buffered for the phase trace exporter; a full queue drops and counts |
| `trace.iket_all_warps` | `tracing.IKETAllWarps` | `-iket-all-warps` | — | `bool` | `false` | `false\|true` | `live_next_step` | `requires_compiled_tracing` | Replaces `LLAMA_SERVE_IKET_ALL_WARPS` |
| `trace.iket_options` | `tracing.IKETOptions` | `-iket-options` | — | `string` | `""` | `trace options` | `live_next_step` | `requires_compiled_tracing` | Replaces `LLAMA_SERVE_IKET_OPTIONS` |
| `trace.iket_enabled` | `tracing.IKETEnabled` | `-serve-iket` | — | `bool` | `false` | `false\|true` | `live_next_step` | `requires_compiled_tracing` | Replaces `LLAMA_SERVE_IKET` |
| `trace.iket_substages` | `tracing.IKETSubStages` | `-serve-iket-substages` | — | `bool` | `false` | `false\|true` | `live_next_step` | `requires_compiled_tracing` | Replaces `LLAMA_SERVE_IKET_SUBSTAGES` |
| `trace.iket_gemm_timestamps` | `tracing.IKETGEMMTimestamps` | `-serve-iket-gemm-timestamps` | — | `bool` | `true` | `false\|true` | `live_next_step` | `requires_compiled_tracing` | Replaces `LLAMA_SERVE_IKET_GEMM_TIMESTAMPS` |
| `trace.iket_otlp_out` | `tracing.IKETOTLPOut` | `-serve-iket-otlp-out` | — | `string` | `""` | `path` | `live_next_step` | `requires_compiled_tracing` | Replaces `LLAMA_SERVE_IKET_OTLP_OUT`, `LLAMA_SERVE_OTLP_OUT` |
| `trace.iket_perfetto_out` | `tracing.IKETPerfettoOut` | `-serve-iket-perfetto-out` | — | `string` | `""` | `path` | `live_next_step` | `requires_compiled_tracing` | Replaces `LLAMA_SERVE_PERFETTO_OUT`, `LLAMA_SERVE_IKET_PERFETTO_OUT` |
| `trace.tail_keep_on_error` | `tracing.TailKeepOnError` | `-trace-tail-keep-on-error` | — | `bool` | `true` | `false\|true` | `live_next_step` | `none` | Force trace retention on device error; requires restart while flight recording is active |
| `trace.tail_ttft_threshold_ms` | `tracing.TailTTFTThresholdMS` | `-trace-tail-ttft-threshold-ms` | — | `float64` | `0` | `0..1e9` | `live_next_step` | `none` | Tail TTFT threshold (ms); requires restart while flight recording is active |
| `trace.tail_itl_threshold_ms` | `tracing.TailITLThresholdMS` | `-trace-tail-itl-threshold-ms` | — | `float64` | `0` | `0..1e9` | `live_next_step` | `none` | Tail ITL threshold (ms); requires restart while flight recording is active |
| `trace.baseline_sample_one_in_n` | `tracing.BaselineSampleOneInN` | `-trace-baseline-sample-one-in-n` | — | `int` | `1` | `1..1e9` | `live_next_request` | `none` | Deterministic 1-in-N step sampling for trace export; not read by the flight recorder |
| `trace.continuous_events_per_minute` | `tracing.ContinuousEventsPerMinute` | `-trace-continuous-events-per-minute` | — | `int` | `0` | `0..1e9` | `live_next_step` | `none` | Target continuous trace event rate; requires restart while flight recording is active |
| `sampling.default_temperature` | `sampling.DefaultTemperature` | `-sampling-default-temperature` | — | `float64` | `0` | `0..100` | `live_next_request` | `none` | Default sampling temperature |
| `sampling.default_top_k` | `sampling.DefaultTopK` | `-sampling-default-top-k` | — | `int` | `0` | `0..1e9` | `live_next_request` | `none` | Default top-k sampling limit |
| `sampling.default_seed` | `sampling.DefaultSeed` | `-sampling-default-seed` | — | `int64` | `0` | `integer` | `live_next_request` | `none` | Default RNG seed |
| `model.preset` | `model.Preset` | `-model` | — | `string` | `"llama3.2-1b"` | `preset` | `restart_only` | `startup` | Model preset |
| `model.path` | `model.Path` | `-path` | — | `string` | `""` | `path` | `restart_only` | `startup` | Checkpoint path |
| `model.precision` | `model.Precision` | `-precision` | — | `string` | `""` | `empty\|f32\|f16\|bf16\|fp8` | `restart_only` | `startup` | Model precision |
| `model.dtype` | `model.DType` | `-dtype` | — | `string` | `""` | `empty\|f32\|f16\|bf16\|fp8` | `restart_only` | `startup` | Precision alias |
| `model.max_seq_len` | `model.MaxSeqLen` | `-max-seq-len` | — | `int` | `2048` | `32..131072` | `restart_only` | `startup` | Max sequence length |
| `kv.fp8_enabled` | `model.FP8KV` | — | `LLAMA_INFER_FP8_KV` | `bool` | `false` | `false\|true` | `restart_only` | `startup` | CLI FP8 KV cache |
| `kv.fp8_scale` | `model.FP8KVScale` | — | `LLAMA_INFER_FP8_KV_SCALE` | `float64` | `1` | `>0` | `restart_only` | `startup` | CLI FP8 KV scale |
| `kv.paged_enabled` | `model.PagedKV` | — | `LLAMA_INFER_PAGED_KV` | `bool` | `false` | `false\|true` | `restart_only` | `startup` | CLI paged KV cache |
| `kv.paged_max_seqs` | `model.PagedMaxSeqs` | — | `LLAMA_INFER_PAGED_KV_SEQS` | `int` | `4` | `1..256` | `restart_only` | `startup` | CLI paged KV sequence count |
| `model.memory_plan` | `model.MemoryPlan` | — | `LLAMA_INFER_MEMPLAN` | `bool` | `false` | `false\|true` | `restart_only` | `startup` | refuse a serving start whose memory plan does not fit |
| `kv.paged_prefix_cache` | `model.PagedPrefix` | — | `LLAMA_INFER_PAGED_PREFIX` | `bool` | `false` | `false\|true` | `restart_only` | `startup` | CLI paged prefix cache |
| `cli.mxfp4_enabled` | `model.MXFP4` | — | `LLAMA_INFER_MXFP4` | `bool` | `false` | `false\|true` | `restart_only` | `startup` | CLI MXFP4 weights |
| `server.http_addr` | `server.HTTPAddr` | `-http` | — | `string` | `""` | `listen address` | `restart_only` | `startup` | HTTP listen address |
| `server.admin_token` | `server.AdminToken` | `-admin-token` | — | `string` | `""` | `any` | `restart_only` | `none` | Secret control-plane token |
| `server.settings_file` | `server.SettingsFile` | `-settings-file` | — | `string` | `""` | `path` | `restart_only` | `startup` | Polled JSON settings file |
| `server.serve_mode` | `server.ServeMode` | `-serve` | — | `bool` | `false` | `false\|true` | `restart_only` | `startup` | Continuous serving mode |
| `mesh.peer_addr` | `server.PeerAddr` | `-peer` | — | `string` | `""` | `address` | `restart_only` | `startup` | Mesh peer address |
| `mesh.node_key_path` | `server.NodeKeyPath` | `-node-key` | — | `string` | `""` | `path` | `restart_only` | `startup` | Mesh node key path |
| `mesh.peer_state_path` | `server.PeerStatePath` | `-peer-state` | — | `string` | `""` | `path` | `restart_only` | `startup` | Mesh peer state path |
| `cli.prompt` | `server.Prompt` | `-prompt` | — | `string` | `"The key to scalable AI architectures is"` | `any` | `restart_only` | `startup` | One-shot CLI prompt |
| `cli.bench_mode` | `server.BenchMode` | `-bench` | — | `bool` | `false` | `false\|true` | `restart_only` | `startup` | One-shot benchmark mode |
| `cli.bench_count` | `server.BenchCount` | `-bench-count` | — | `int` | `10` | `1..10000` | `restart_only` | `startup` | Benchmark iteration count |
| `cli.inferbench_spec` | `server.InferbenchSpec` | `-inferbench-spec` | — | `string` | `""` | `path` | `restart_only` | `startup` | Inferbench spec path |
| `cli.replay_descriptors` | `server.ReplayDescriptors` | `-replay-descriptors` | — | `string` | `""` | `path` | `restart_only` | `startup` | Replays a step descriptor log and exits |
| `cli.replay_reproducer` | `server.ReplayReproducer` | `-replay-reproducer` | — | `string` | `""` | `path` | `restart_only` | `startup` | Replays a step reproducer bundle, prints its step times as JSON and exits |
| `cli.replay_runs` | `server.ReplayRuns` | `-replay-runs` | — | `int` | `20` | `1..100000` | `restart_only` | `startup` | Timed runs in each of the two replay blocks |
| `cli.replay_test_delay_ns` | `server.ReplayTestDelayNS` | `-replay-test-delay` | — | `int64` | `0` | `0..1000000000 ns` | `restart_only` | `startup` | Stores nanoseconds; CLI accepts Go duration syntax; adds the flight delay kernel to every replayed step |
| `serve.descriptors` | `server.ServeDescriptors` | `-serve-descriptors` | — | `bool` | `false` | `false\|true` | `restart_only` | `startup` | Drives each serve step through a step descriptor |
| `serve.descriptor_log_path` | `server.ServeDescriptorLog` | `-serve-descriptor-log` | — | `string` | `""` | `path` | `restart_only` | `startup` | Rotating step descriptor log, with `-serve-descriptors` |
| `serve.descriptor_log_max_bytes` | `server.ServeDescriptorLogMaxBytes` | `-serve-descriptor-log-max-bytes` | — | `int` | `268435456` | `>=1` | `restart_only` | `startup` | Descriptor log file size before rotation |
| `serve.descriptor_log_keep` | `server.ServeDescriptorLogKeep` | `-serve-descriptor-log-keep` | — | `int` | `4` | `>=0` | `restart_only` | `startup` | Rotated descriptor log files kept |
| `sys.home_dir` | `server.HomeDir` | — | `HOME` | `string` | `""` | `path` | `restart_only` | `startup` | Default checkpoint lookup root |
| `compiler.fuse_egraph` | `compiler.FuseEGraph` | `-fuse-egraph` | — | `bool` | `false` | `false\|true` | `restart_only` | `startup` | E-graph fusion toggle |
| `compiler.search_graphs` | `compiler.SearchGraphs` | `-search-graphs` | — | `int` | `100` | `0..10000` | `restart_only` | `startup` | E-graph search breadth |
| `compiler.search_depths` | `compiler.SearchDepths` | `-search-depths` | — | `string` | `""` | `CSV integers` | `restart_only` | `startup` | E-graph search depth sweep |
| `compiler.kernel_report_path` | `compiler.KernelReportPath` | `-kernel-report` | — | `string` | `""` | `path or -` | `restart_only` | `startup` | Kernel compilation report |
| `trace.cuda_perfetto_path` | `compiler.CUDATracePath` | `-cuda-trace` | — | `string` | `""` | `path` | `restart_only` | `startup` | Engine-lifetime CUDA trace |
| `cli.cuda_graph` | `compiler.CUDAGraph` | — | `LLAMA_INFER_CUDA_GRAPH` | `bool` | `false` | `false\|true` | `restart_only` | `startup` | CLI CUDA graph toggle |
| `cli.cudalayer` | `compiler.CUDALayer` | — | `LLAMA_INFER_CUDALAYER` | `bool` | `false` | `false\|true` | `restart_only` | `startup` | CLI cudalayer toggle |
| `compiler.modelir_check` | `compiler.ModelIRCheck` | — | `LLAMA_INFER_MODELIR` | `bool` | `false` | `false\|true` | `restart_only` | `startup` | ModelIR validation check |
| `compiler.serve_physical_lines` | `compiler.ServePhysicalLines` | — | `LLAMA_INFER_SERVE_PHYSICAL_LINES` | `bool` | `false` | `false\|true` | `restart_only` | `startup` | serve.cu without `#line`, for PC sample line attribution |
| `serve.weight_dtype` | `model.WeightDType` | `-serve-weight-dtype` | — | `string` | `"bf16"` | `bf16\|fp8` | `restart_only` | `startup` | Replaces `LLAMA_SERVE_DTYPE` |
| `trace.flight_dir` | `compiler.FlightDir` | `-flight-dir` | — | `string` | `""` | `path; empty disables` | `restart_only` | `startup` | Binds recorder workers and capture writer at startup |
| `trace.flight_ring_slots` | `compiler.FlightRingSlots` | `-flight-ring` | — | `int` | `4` | `2..64` | `restart_only` | `startup` | Sizes device buffers and bounded export queues at startup |
| `trace.flight_test_delay_step` | `compiler.FlightTestDelayStep` | `-flight-test-delay-step` | — | `int64` | `0` | `0 disabled; 1..9223372036854775807` | `restart_only` | `startup` | Selects one-step spin-kernel control; requires a flight directory and positive delay |
| `trace.flight_test_delay_ns` | `compiler.FlightTestDelayNS` | `-flight-test-delay` | — | `int64` | `0` | `0..1000000000 ns` | `restart_only` | `startup` | Stores nanoseconds; CLI accepts Go duration syntax; nonzero delay requires a positive control step |
| `trace.flight_reproducers` | `compiler.FlightReproducers` | `-flight-reproducers` | — | `bool` | `false` | `false\|true` | `restart_only` | `startup` | Keeps a reproducer bundle of each slow step under the flight directory's reproducers/; requires a flight directory |
| `trace.flight_reproducer_kv` | `compiler.FlightReproducerKV` | `-flight-reproducer-kv` | — | `string` | `"prefill"` | `prefill\|pages` | `restart_only` | `startup` | prefill records prefix tokens and rebuilds the KV on replay; pages copies the KV into the bundle |
| `serve.tensor_parallel` | `model.TensorParallel` | `-serve-tp` | — | `int` | `1` | `1\|2` | `restart_only` | `startup` | Shards model weights across tensor-parallel ranks at startup |
| `trace.iket_ring_slots` | `compiler.IKETRingSlots` | `-serve-iket-ring` | — | `int` | `1` | `1..16` | `restart_only` | `startup` | Replaces `LLAMA_SERVE_IKET_RING` |
| `serve.pdl` | `compiler.PDL` | `-serve-pdl` | — | `bool` | `false` | `false\|true` | `restart_only` | `startup` | Compiles serve.cu with `SERVE_ENABLE_PDL` and launches its synchronizing kernels with programmatic stream serialization; needs sm_90 or later and no IKET |
| `serve.megakernel` | `compiler.Megakernel` | `-serve-megakernel` | — | `bool` | `false` | `false\|true` | `restart_only` | `startup` | Compiles and binds the persistent cooperative decode megakernel (`x/cudamega`) for BF16 TP=1 `M<=4` decode steps |
| `serve.cublaslt_autotune` | `compiler.CUBLASLtAutotune` | `-serve-autotune` | — | `bool` | `true` | `false\|true` | `restart_only` | `startup` | Replaces `LLAMA_SERVE_AUTOTUNE`, `LLAMA_CUBLASLT_AUTOTUNE` |
| `serve.tune_cache_dir` | `compiler.TuneCacheDir` | `-serve-tune-cache-dir` | — | `string` | `""` | `path` | `restart_only` | `startup` | Replaces `LLAMA_SERVE_TUNE_CACHE_DIR` |
| `serve.continual_autotune` | `compiler.ContinualAutotune` | `-serve-continual-autotune` | — | `bool` | `false` | `false\|true` | `restart_only` | `startup` | Starts one background round of gated attention-split autotuning against the live bfloat16 step: static check, greedy parity, 12 interleaved ABBA blocks of IKET sessions with a sign test, then a swap between steps. Not `LLAMA_SERVE_AUTOTUNE`, which is `serve.cublaslt_autotune` |
| `serve.continual_autotune_out` | `compiler.ContinualAutotuneOut` | `-serve-continual-autotune-out` | — | `string` | `""` | `path; empty disables` | `restart_only` | `startup` | Appends one candidate lineage span per evaluated candidate as JSONL |
| `serve.step_plan` | `compiler.StepPlan` | `-serve-step-plan` | — | `bool` | `false` | `false\|true` | `restart_only` | `startup` | Lowers the generated step plan (`stepplan.LowerPlan`) of the startup snapshot's shape set at startup, with the startup-captured shapes as its warm set, and stamps `step.plan_hash` and `step.plan_bucket` on step spans. Launches stay serve.cu's; off leaves spans unchanged |
| `serve.max_alloc_rows` | `model.MaxAllocRows` | `-serve-max-alloc-rows` | — | `int` | `512` | `512..4096` | `restart_only` | `startup` | Sizes step activation & IO buffers and GEMM plan widths |

The flight recorder takes no healthy baseline captures by default; `trace.baseline_sample_one_in_n` does not select them. A caller that sets `serveFlightOptions.SampleEvery` opts in. Healthy and incident captures then have separate snapshot-rate, cooldown, hysteresis and hourly counters: healthy captures may use at most half of the hourly allowance and half of the flight spans-plus-events allowance, and incidents keep the full hourly allowance. Both share the concurrency, resource, per-bundle byte and duration limits.

The mode, sample, mode output, and telemetry fields are restart-only. Kernel-only tracing compiles sub-stage probes out; a live option change requiring those probes is refused when the startup module lacks them.

Only explicit `trace.sample=every:N` with N greater than 1 parks probes before unsampled steps. Baseline and continuous-target selection remain after the drain: without that explicit early gate (including `all` and `every:1`), the selector keeps the existing `traceStepID` phase, and slow or failed tail-forced steps export at SampleRate 1 even when baseline sampling would omit them. With an explicit early gate, only captured steps reach that selector; a tail decision cannot recover a parked step. In that new mode, downstream selection uses the ordinal among early-selected steps to avoid correlated modulo starvation. For ordinary selected exports, SampleRate is the early interval multiplied by the downstream selection interval. Each interval is bounded by 1,000,000,000, so their product is at most 1,000,000,000,000,000,000 and fits a signed 64-bit integer.
