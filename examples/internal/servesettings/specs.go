package servesettings

// Spec describes one typed resource field and its bootstrap inputs.
// Mutability states the earliest safe activation boundary. RestartReason is
// required when Mutability is restart_only.
type Spec struct {
	Key           string   `json:"key"`
	Resource      string   `json:"resource"`
	Field         string   `json:"field"`
	Flag          string   `json:"flag,omitempty"`
	Env           []string `json:"env,omitempty"`
	Default       any      `json:"default"`
	Type          string   `json:"type"`
	Range         string   `json:"range"`
	Unit          string   `json:"unit,omitempty"`
	Mutability    string   `json:"mutability"`
	GraphImpact   string   `json:"graph_impact"`
	RestartReason string   `json:"restart_reason,omitempty"`
	Secret        bool     `json:"secret,omitempty"`
	// TestEnv lists the environment names, first one present winning,
	// that llama-infer's native tests translate into this setting. No
	// serving build reads them.
	TestEnv []string `json:"-"`
}

// Specs returns the field registry. Callers may modify the returned slices.
func Specs() []Spec {
	specs := make([]Spec, len(settingSpecs))
	copy(specs, settingSpecs)
	for i := range specs {
		specs[i].Env = append([]string(nil), specs[i].Env...)
		specs[i].TestEnv = append([]string(nil), specs[i].TestEnv...)
	}
	return specs
}

func live(key, resource, field, flag, typ string, value any, bounds, unit, boundary, graph string, env ...string) Spec {
	return Spec{Key: key, Resource: resource, Field: field, Flag: flag, Env: env, Type: typ, Default: value, Range: bounds, Unit: unit, Mutability: boundary, GraphImpact: graph}
}

// testEnv returns s with the native tests' environment names for it.
func (s Spec) testEnv(names ...string) Spec {
	s.TestEnv = names
	return s
}

func restart(key, resource, field, flag, typ string, value any, bounds, reason string, env ...string) Spec {
	s := live(key, resource, field, flag, typ, value, bounds, "", "restart_only", "startup", env...)
	s.RestartReason = reason
	return s
}

var settingSpecs = []Spec{
	restart("server.gpuvis_retained_bundle", "server", "GPUVisRetainedBundle", "gpuvis-retained-bundle", "string", "", "path", "Mount /debug/gpuvis from a calibrated IKET bundle with gpuvis_capture.json (requires LLAMA_GPUVIS_TOKEN)"),
	restart("server.serve_batch_argmax_manifest", "server", "ServeBatchArgmaxManifest", "serve-batch-argmax-manifest", "string", "", "path", "local reviewed width-one CUDA BatchArgmax deployment manifest"),
	restart("server.serve_batch_argmax_manifest_sha256", "server", "ServeBatchArgmaxManifestSHA256", "serve-batch-argmax-manifest-sha256", "string", "", "SHA-256", "trusted SHA-256 pin for the complete BatchArgmax manifest"),
	restart("server.serve_batch_argmax_optimizer_allowed_signers", "server", "ServeBatchArgmaxOptimizerAllowedSigners", "serve-batch-argmax-optimizer-allowed-signers", "string", "", "path", "administrator-owned SSH allowed signers for optimizer deployment"),
	restart("server.serve_batch_argmax_optimizer_authorization", "server", "ServeBatchArgmaxOptimizerAuthorization", "serve-batch-argmax-optimizer-authorization", "string", "", "path", "signed optimizer deployment authorization JSON"),
	restart("server.serve_batch_argmax_optimizer_principal", "server", "ServeBatchArgmaxOptimizerPrincipal", "serve-batch-argmax-optimizer-principal", "string", "", "principal", "administrator-selected SSH principal for optimizer deployment"),
	restart("server.serve_batch_argmax_optimizer_signature", "server", "ServeBatchArgmaxOptimizerSignature", "serve-batch-argmax-optimizer-signature", "string", "", "path", "detached SSH signature for the optimizer deployment authorization"),
	restart("server.tp_gpuvis_profile_dir", "server", "TPGPUVisProfileDir", "tp-gpuvis-profile-dir", "string", "", "path", "Read rank-0 eager CUPTI acquisition and journal from a producer-owned directory"),
	restart("server.tp_gpuvis_publish", "server", "TPGPUVisPublish", "tp-gpuvis-publish", "bool", false, "false|true", "Publish the configured rank-0 PC or counter acquisition after the CUPTI journal finalizes"),
	restart("server.tp_gpuvis_publisher_config", "server", "TPGPUVisPublisherConfig", "tp-gpuvis-publisher-config", "string", "", "path", "Prepared publisher.json path, defaults to the profile directory"),
	restart("server.tp_gpuvis_window", "server", "TPGPUVisWindow", "tp-gpuvis-window", "int64", int64(0), "0 off or positive ns; duration flag", "Capture calibrated CUDA TP=2 GPUVis steps for this duration (requires LLAMA_GPUVIS_TOKEN)"),
	restart("server.cudaprof_finalize", "server", "CUDAProfFinalize", "", "string", "", "process environment", "sets the process CUDAPROF_FINALIZE input at startup", "CUDAPROF_FINALIZE"),
	restart("server.cudaprof_graph_lifecycle", "server", "CUDAProfGraphLifecycle", "", "string", "", "process environment", "sets the process CUDAPROF_GRAPH_LIFECYCLE input at startup", "CUDAPROF_GRAPH_LIFECYCLE"),
	restart("server.cudaprof_metrics", "server", "CUDAProfMetrics", "", "string", "", "process environment", "sets the process CUDAPROF_METRICS input at startup", "CUDAPROF_METRICS"),
	restart("server.cudaprof_pcsampling", "server", "CUDAProfPcsampling", "", "string", "", "process environment", "sets the process CUDAPROF_PCSAMPLING input at startup", "CUDAPROF_PCSAMPLING"),
	restart("server.cudaprof_pm_sampling", "server", "CUDAProfPmSampling", "", "string", "", "process environment", "sets the process CUDAPROF_PM_SAMPLING input at startup", "CUDAPROF_PM_SAMPLING"),
	restart("server.cudaprof_session", "server", "CUDAProfSession", "", "string", "", "process environment", "sets the process CUDAPROF_SESSION input at startup", "CUDAPROF_SESSION"),
	restart("server.cuda_visible_devices", "server", "CUDAVisibleDevices", "", "string", "", "process environment", "sets the process CUDA_VISIBLE_DEVICES input at startup", "CUDA_VISIBLE_DEVICES"),
	{Key: "server.llama_gpuvis_token", Resource: "server", Field: "LlamaGPUVisToken", Env: []string{"LLAMA_GPUVIS_TOKEN"}, Type: "string", Default: "", Range: "any", Mutability: "restart_only", GraphImpact: "startup", RestartReason: "sets GPUVis authentication at startup", Secret: true},
	restart("serve.spec_ngram", "model", "SpecNgram", "spec-ngram", "int", 0, "0 off; 1..3 draft tokens", "prepares causal verification graphs at startup"),
	restart("serve.spec_draft_path", "model", "SpecDraftPath", "spec-draft-path", "string", "", "path", "loads draft model weights for lossless greedy speculative decoding at startup"),
	restart("serve.spec_draft_k", "model", "SpecDraftK", "spec-draft-k", "int", 4, "1..15", "sets draft tokens per speculative step at startup"),
	restart("serve.slots", "model", "ServeSlots", "serve-slots", "int", 0, "0 auto; 1..64", "sizes the startup KV slot pool"),
	live("serve.batch_wait_ms", "scheduler", "BatchWaitMS", "serve-batch-wait-ms", "float64", float64(0), "0..500", "ms", "live_next_step", "none"),
	live("serve.burst_coalesce_ms", "scheduler", "BurstCoalesceMS", "serve-burst-coalesce-ms", "float64", float64(0), "0..500", "ms", "live_next_step", "none"),
	live("serve.step_budget_ms", "scheduler", "StepBudgetMS", "serve-step-budget-ms", "float64", float64(0), "0..500", "ms", "live_next_step", "none"),
	live("serve.step_budget_mult", "scheduler", "StepBudgetMult", "serve-step-budget-mult", "float64", float64(0), "0 or 1.05..10", "ratio", "live_next_step", "none"),
	live("serve.cost_decode_base_ms", "scheduler", "DecodeBaseMS", "serve-decode-base-ms", "float64", float64(0), "0..500; positive when budget enabled", "ms", "live_next_step", "none"),
	live("serve.cost_decode_row_ms", "scheduler", "DecodeRowMS", "serve-decode-row-ms", "float64", float64(0), "0..50", "ms/row", "live_next_step", "none"),
	live("serve.cost_prompt_row_ms", "scheduler", "PromptRowMS", "serve-prompt-row-ms", "float64", float64(0), "0..50; positive when budget enabled", "ms/row", "live_next_step", "none"),
	restart("serve.green_decode_sms", "scheduler", "GreenDecodeSMs", "serve-green-decode-sms", "string", "", "empty|off|1..256 SMs|percent such as 25%", "partitions the device's SMs into decode and prefill green contexts at startup").testEnv("LLAMA_SERVE_GREEN_DECODE_SMS"),
	restart("serve.green_ignore_coscheduling", "scheduler", "GreenIgnoreCoscheduling", "serve-green-ignore-coscheduling", "bool", false, "false|true", "selects the green-context split flags at startup").testEnv("LLAMA_SERVE_GREEN_IGNORE_COSCHEDULING"),
	live("serve.admission_log", "scheduler", "AdmissionLog", "serve-admission-log", "bool", false, "false|true", "", "live_next_step", "none"),
	live("serve.step_log_path", "tracing", "StepLogPath", "serve-step-log", "string", "", "path", "", "live_next_step", "none").testEnv("LLAMA_SERVE_STEP_LOG"),
	live("serve.prompt_rows_per_step", "prefill", "PromptRowsPerStep", "serve-prompt-rows-per-step", "int", 512, "1..512; prompt rows within serveMixedRows total capacity", "rows", "live_next_step", "warm_before_activation"),
	live("serve.prefill_rows", "prefill", "ChunkRows", "serve-prefill-rows", "int", 512, "64..4096", "rows", "live_next_step", "warm_before_activation").testEnv("LLAMA_SERVE_PREFILL_ROWS"),
	restart("serve.prefill_chunk", "prefill", "PrefillChunk", "serve-prefill-chunk", "int", 0, "0 off; >=1", "caps prompt tokens per prefill step to interleave with active decode slots"),
	live("serve.burst_prefill_tokens", "prefill", "BurstPrefillTokens", "serve-burst-prefill-tokens", "int", 512, "512..4096", "tokens", "live_next_step", "warm_before_activation").testEnv("LLAMA_SERVE_BURST_PREFILL_TOKENS"),
	live("serve.untiled_prefill_attn", "prefill", "UntiledAttention", "serve-untiled", "bool", false, "false|true", "", "live_next_step", "warm_before_activation").testEnv("LLAMA_SERVE_UNTILED"),
	live("serve.eager", "prefill", "Eager", "serve-eager", "bool", false, "false|true", "", "live_next_step", "warm_before_activation").testEnv("LLAMA_SERVE_EAGER"),
	live("serve.pre_capture_graphs", "prefill", "PreCaptureGraphs", "serve-pre-capture-graphs", "bool", false, "false|true", "", "live_next_step", "warm_before_activation"),
	live("serve.prefix_cache", "prefill", "PrefixCache", "serve-prefix-cache", "bool", false, "false|true", "", "live_next_step", "none"),
	restart("serve.pageable_io", "prefill", "PageableIO", "serve-pageable-io", "bool", false, "false|true", "selects host staging allocations at startup").testEnv("LLAMA_SERVE_PAGEABLE_IO", "LLAMA_SERVE_PAGEABLE"),
	restart("serve.sync_detokenize", "prefill", "SyncDetokenize", "serve-sync-detokenize", "bool", false, "false|true", "selects the scheduler detokenizer worker for its lifetime").testEnv("LLAMA_SERVE_SYNC_DETOKENIZE", "LLAMA_SERVE_SYNC_DETOK"),
	live("serve.host_timing", "tracing", "HostTiming", "serve-host-timing", "bool", false, "false|true", "", "live_next_step", "none").testEnv("LLAMA_SERVE_HOST_TIMING"),
	live("serve.max_active", "admission", "MaxActive", "serve-max-active", "int", 64, "1..64; logical cap within preallocated slots", "requests", "live_next_request", "none"),
	live("serve.default_max_tokens", "admission", "DefaultMaxTokens", "gen-tokens", "int", 64, "1..model.max_seq_len", "tokens", "live_next_request", "none"),
	restart("trace.mode", "tracing", "Mode", "trace-mode", "string", "", "empty|off|telemetry|step|host|kernel-timestamps|iket-kernel|iket-stage|iket-warps", "selects tracing kernel defines and startup outputs"),
	restart("trace.sample", "tracing", "Sample", "trace-sample", "string", "", "all|every:N|request|tail:duration", "selects tracing acquisition and request or flight recorder resources"),
	restart("trace.out", "tracing", "Out", "trace-out", "string", "", "path", "binds mode-selected trace output at startup"),
	restart("trace.telemetry", "tracing", "Telemetry", "telemetry", "bool", false, "false|true", "starts the serving GPU telemetry monitor"),
	live("trace.requests_enabled", "tracing", "RequestsEnabled", "trace-requests", "bool", false, "false|true", "", "live_next_request", "requires_compiled_tracing"),
	{Key: "trace.requests_token", Resource: "tracing", Field: "RequestsToken", Flag: "trace-requests-token", Type: "string", Default: "", Range: "any", Mutability: "live_next_request", GraphImpact: "none", Secret: true},
	live("trace.requests_dir", "tracing", "RequestsDir", "trace-requests-dir", "string", "llama-traces", "path", "", "live_next_request", "none"),
	live("trace.requests_max_concurrent", "tracing", "RequestsMaxConcurrent", "trace-requests-max", "int", 1, "1..64", "requests", "live_next_request", "none"),
	live("trace.requests_max_steps_per_sec", "tracing", "RequestsMaxStepsPerSec", "trace-requests-steps-per-sec", "int", 20, "1..1000", "steps/s", "live_next_step", "none"),
	restart("trace.request_phases_out", "tracing", "RequestPhasesOut", "trace-request-phases-out", "string", "", "path; empty off", "opens the phase-only request trace file and starts its exporter"),
	restart("trace.request_phases_queue", "tracing", "RequestPhasesQueue", "trace-request-phases-queue", "int", 4096, "1..1048576", "sizes the phase-only request trace export queue"),
	live("trace.iket_all_warps", "tracing", "IKETAllWarps", "iket-all-warps", "bool", false, "false|true", "", "live_next_step", "requires_compiled_tracing").testEnv("LLAMA_SERVE_IKET_ALL_WARPS"),
	live("trace.iket_options", "tracing", "IKETOptions", "iket-options", "string", "", "trace options", "", "live_next_step", "requires_compiled_tracing").testEnv("LLAMA_SERVE_IKET_OPTIONS"),
	live("trace.iket_enabled", "tracing", "IKETEnabled", "serve-iket", "bool", false, "false|true", "", "live_next_step", "requires_compiled_tracing").testEnv("LLAMA_SERVE_IKET"),
	live("trace.iket_substages", "tracing", "IKETSubStages", "serve-iket-substages", "bool", false, "false|true", "", "live_next_step", "requires_compiled_tracing").testEnv("LLAMA_SERVE_IKET_SUBSTAGES"),
	live("trace.iket_gemm_timestamps", "tracing", "IKETGEMMTimestamps", "serve-iket-gemm-timestamps", "bool", true, "false|true", "", "live_next_step", "requires_compiled_tracing").testEnv("LLAMA_SERVE_IKET_GEMM_TIMESTAMPS"),
	live("trace.iket_otlp_out", "tracing", "IKETOTLPOut", "serve-iket-otlp-out", "string", "", "path", "", "live_next_step", "requires_compiled_tracing").testEnv("LLAMA_SERVE_IKET_OTLP_OUT", "LLAMA_SERVE_OTLP_OUT"),
	live("trace.iket_perfetto_out", "tracing", "IKETPerfettoOut", "serve-iket-perfetto-out", "string", "", "path", "", "live_next_step", "requires_compiled_tracing").testEnv("LLAMA_SERVE_PERFETTO_OUT", "LLAMA_SERVE_IKET_PERFETTO_OUT"),
	live("trace.tail_keep_on_error", "tracing", "TailKeepOnError", "trace-tail-keep-on-error", "bool", true, "false|true", "", "live_next_step", "none"),
	live("trace.tail_ttft_threshold_ms", "tracing", "TailTTFTThresholdMS", "trace-tail-ttft-threshold-ms", "float64", float64(0), "0..1e9", "ms", "live_next_step", "none"),
	live("trace.tail_itl_threshold_ms", "tracing", "TailITLThresholdMS", "trace-tail-itl-threshold-ms", "float64", float64(0), "0..1e9", "ms", "live_next_step", "none"),
	live("trace.baseline_sample_one_in_n", "tracing", "BaselineSampleOneInN", "trace-baseline-sample-one-in-n", "int", 1, "1..1e9", "requests", "live_next_request", "none"),
	live("trace.continuous_events_per_minute", "tracing", "ContinuousEventsPerMinute", "trace-continuous-events-per-minute", "int", 0, "0..1e9", "events/minute", "live_next_step", "none"),
	live("sampling.default_temperature", "sampling", "DefaultTemperature", "sampling-default-temperature", "float64", float64(0), "0..100", "", "live_next_request", "none"),
	live("sampling.default_top_k", "sampling", "DefaultTopK", "sampling-default-top-k", "int", 0, "0..1e9", "tokens", "live_next_request", "none"),
	live("sampling.default_seed", "sampling", "DefaultSeed", "sampling-default-seed", "int64", int64(0), "integer", "", "live_next_request", "none"),
	restart("model.preset", "model", "Preset", "model", "string", "llama3.2-1b", "preset", "selects model architecture and weight tensors"),
	restart("model.path", "model", "Path", "path", "string", "", "path", "selects checkpoint uploaded to device"),
	restart("model.precision", "model", "Precision", "precision", "string", "", "empty|f32|f16|bf16|fp8", "selects weight storage and kernels"),
	restart("model.dtype", "model", "DType", "dtype", "string", "", "empty|f32|f16|bf16|fp8", "precision alias selects weight storage and kernels"),
	restart("model.max_seq_len", "model", "MaxSeqLen", "max-seq-len", "int", 2048, "32..131072", "sizes device KV cache"),
	restart("model.mmap_weights", "model", "MMapWeights", "mmap-weights", "bool", false, "false|true", "maps checkpoint weights into the device address space at startup"),
	restart("kv.fp8_enabled", "model", "FP8KV", "", "bool", false, "false|true", "allocates FP8 KV cache", "LLAMA_INFER_FP8_KV"),
	restart("kv.fp8_scale", "model", "FP8KVScale", "", "float64", float64(1), ">0", "sets KV cache quantization scale", "LLAMA_INFER_FP8_KV_SCALE"),
	restart("kv.nvfp4_enabled", "model", "NVFP4KV", "serve-nvfp4-kv", "bool", false, "false|true", "allocates NVFP4 KV cache and binds NVFP4 attention kernels", "LLAMA_INFER_NVFP4_KV"),
	restart("kv.paged_enabled", "model", "PagedKV", "", "bool", false, "false|true", "allocates paged KV pool", "LLAMA_INFER_PAGED_KV"),
	restart("kv.paged_max_seqs", "model", "PagedMaxSeqs", "", "int", 4, "1..256", "sizes paged KV pool", "LLAMA_INFER_PAGED_KV_SEQS"),
	restart("kv.paged_prefix_cache", "model", "PagedPrefix", "", "bool", false, "false|true", "initializes prefix cache block table", "LLAMA_INFER_PAGED_PREFIX"),
	restart("kv.prefix_eviction", "model", "PrefixEviction", "", "string", "lru", "lru|branch-lru|predicted-return", "selects the serving prefix cache's eviction order", "LLAMA_INFER_PREFIX_EVICTION"),
	restart("model.memory_plan", "model", "MemoryPlan", "", "bool", false, "false|true", "refuses a start whose memory plan does not fit before allocating", "LLAMA_INFER_MEMPLAN"),
	restart("cli.mxfp4_enabled", "model", "MXFP4", "", "bool", false, "false|true", "selects MXFP4 weight storage and kernels", "LLAMA_INFER_MXFP4"),
	restart("server.http_addr", "server", "HTTPAddr", "http", "string", "", "listen address", "binds TCP listener"),
	{Key: "server.admin_token", Resource: "server", Field: "AdminToken", Flag: "admin-token", Type: "string", Default: "", Range: "any", Mutability: "restart_only", GraphImpact: "none", RestartReason: "sets control-plane authentication boundary", Secret: true},
	restart("server.settings_file", "server", "SettingsFile", "settings-file", "string", "", "path", "selects settings source watcher"),
	restart("server.serve_mode", "server", "ServeMode", "serve", "bool", false, "false|true", "selects server versus CLI mode"),
	restart("mesh.peer_addr", "server", "PeerAddr", "peer", "string", "", "address", "initializes peer registration loop"),
	restart("mesh.node_key_path", "server", "NodeKeyPath", "node-key", "string", "", "path", "initializes persistent node identity"),
	restart("mesh.peer_state_path", "server", "PeerStatePath", "peer-state", "string", "", "path", "initializes persisted mesh state"),
	restart("cli.prompt", "server", "Prompt", "prompt", "string", "The key to scalable AI architectures is", "any", "one-shot CLI input; HTTP requests provide their own prompts"),
	restart("cli.bench_mode", "server", "BenchMode", "bench", "bool", false, "false|true", "selects one-shot benchmark mode"),
	restart("cli.bench_count", "server", "BenchCount", "bench-count", "int", 10, "1..10000", "sets one-shot benchmark iterations"),
	restart("cli.inferbench_spec", "server", "InferbenchSpec", "inferbench-spec", "string", "", "path", "selects one-shot benchmark specification"),
	restart("cli.replay_descriptors", "server", "ReplayDescriptors", "replay-descriptors", "string", "", "path", "selects one-shot descriptor log replay"),
	restart("cli.replay_reproducer", "server", "ReplayReproducer", "replay-reproducer", "string", "", "path", "selects one-shot step reproducer replay"),
	restart("cli.replay_runs", "server", "ReplayRuns", "replay-runs", "int", 20, "1..100000", "sets timed runs in each replay block"),
	restart("cli.replay_test_delay_ns", "server", "ReplayTestDelayNS", "replay-test-delay", "int64", int64(0), "0..1000000000 ns; duration flag", "adds a spin-kernel delay to each replayed step"),
	restart("cli.mmap_pack", "server", "MMapPack", "mmap-pack", "string", "", "path", "selects one-shot checkpoint repack for model.mmap_weights"),
	restart("server.serve_cert", "server", "ServeCert", "serve-cert", "string", "", "path", "admits the modules loaded at startup"),
	restart("server.serve_cert_id", "server", "ServeCertID", "serve-cert-id", "string", "", "hex SHA-256", "pins the certificate checked at startup"),
	restart("serve.descriptors", "server", "ServeDescriptors", "serve-descriptors", "bool", false, "false|true", "selects the descriptor-driven step path for the process lifetime"),
	restart("serve.descriptor_log_path", "server", "ServeDescriptorLog", "serve-descriptor-log", "string", "", "path", "opens the rotating descriptor log at startup"),
	restart("serve.descriptor_log_max_bytes", "server", "ServeDescriptorLogMaxBytes", "serve-descriptor-log-max-bytes", "int", 256<<20, ">=1", "sizes descriptor log rotation at startup"),
	restart("serve.descriptor_log_keep", "server", "ServeDescriptorLogKeep", "serve-descriptor-log-keep", "int", 4, ">=0", "sizes descriptor log rotation at startup"),
	restart("serve.prefill_split_path", "server", "ServePrefillSplit", "serve-prefill-split", "string", "", "path", "ends named prompts' prefill chunks at fixed positions for the process lifetime"),
	restart("sys.home_dir", "server", "HomeDir", "", "string", "", "path", "expands default checkpoint search paths", "HOME"),
	restart("compiler.fuse_egraph", "compiler", "FuseEGraph", "fuse-egraph", "bool", false, "false|true", "selects compiled kernel module"),
	restart("compiler.search_graphs", "compiler", "SearchGraphs", "search-graphs", "int", 100, "0..10000", "sets compiler search breadth"),
	restart("compiler.search_depths", "compiler", "SearchDepths", "search-depths", "string", "", "CSV integers", "sets one-shot compiler sweep"),
	restart("compiler.kernel_report_path", "compiler", "KernelReportPath", "kernel-report", "string", "", "path or -", "writes compilation report during startup"),
	restart("trace.cuda_perfetto_path", "compiler", "CUDATracePath", "cuda-trace", "string", "", "path", "opens engine-lifetime CUDA trace writer"),
	restart("compiler.startup_log_path", "compiler", "StartupLogPath", "", "string", "", "path", "appends startup phase marks from process start", "LLAMA_INFER_STARTUP_LOG"),
	restart("cli.cuda_graph", "compiler", "CUDAGraph", "", "bool", false, "false|true", "selects CLI compiled execution engine", "LLAMA_INFER_CUDA_GRAPH"),
	restart("cli.cudalayer", "compiler", "CUDALayer", "", "bool", false, "false|true", "selects CLI per-layer execution engine", "LLAMA_INFER_CUDALAYER"),
	restart("compiler.modelir_check", "compiler", "ModelIRCheck", "", "bool", false, "false|true", "validates architecture during model load", "LLAMA_INFER_MODELIR"),
	restart("compiler.serve_physical_lines", "compiler", "ServePhysicalLines", "", "bool", false, "false|true", "compiles serve.cu without #line so PC samples resolve to unambiguous lines", "LLAMA_INFER_SERVE_PHYSICAL_LINES"),
	restart("compiler.serve_source_path", "compiler", "ServeSourcePath", "", "string", "", "path", "compiles serve.cu from this file instead of the embedded copy", "LLAMA_INFER_SERVE_SOURCE"),
	restart("serve.weight_dtype", "model", "WeightDType", "serve-weight-dtype", "string", "bf16", "bf16|fp8", "selects device weight storage and kernel bindings").testEnv("LLAMA_SERVE_DTYPE", "LLAMA_SERVE_WEIGHTS"),
	restart("trace.flight_dir", "compiler", "FlightDir", "flight-dir", "string", "", "path; empty disables", "binds the flight recorder and capture writer at startup"),
	restart("trace.flight_ring_slots", "compiler", "FlightRingSlots", "flight-ring", "int", 4, "2..64", "sizes flight device buffers and bounded export queues at startup"),
	restart("trace.flight_test_delay_step", "compiler", "FlightTestDelayStep", "flight-test-delay-step", "int64", int64(0), "0 disabled; 1..9223372036854775807", "selects the one-step spin-kernel positive control at startup"),
	restart("trace.flight_test_delay_ns", "compiler", "FlightTestDelayNS", "flight-test-delay", "int64", int64(0), "0..1000000000 ns; duration flag", "compiles and configures the spin-kernel positive control at startup"),
	restart("trace.flight_reproducers", "compiler", "FlightReproducers", "flight-reproducers", "bool", false, "false|true", "keeps a standalone reproducer of each slow step under the flight directory"),
	restart("trace.flight_reproducer_kv", "compiler", "FlightReproducerKV", "flight-reproducer-kv", "string", "prefill", "prefill|pages", "selects how reproducers keep the KV state at startup"),
	{Key: "serve.tensor_parallel", Resource: "model", Field: "TensorParallel", Flag: "serve-tp", Default: 1, Type: "int", Range: "1|2", Unit: "ranks", Mutability: "restart_only", GraphImpact: "startup", RestartReason: "shards model weights across tensor-parallel ranks at startup"},
	restart("serve.pd_roles", "model", "PDRoles", "serve-pd", "string", "off", "off|mixed2|split|dynamic", "builds an engine on each of two GPUs and routes requests between them at startup; off by default: on 2xL4, split lowered ITL p99 but raised TTFT p99 and lowered throughput (see llama-infer serve_pd.go)"),
	restart("trace.iket_ring_slots", "compiler", "IKETRingSlots", "serve-iket-ring", "int", 1, "1..16", "sizes device tracing ring allocation").testEnv("LLAMA_SERVE_IKET_RING"),
	restart("serve.pdl", "compiler", "PDL", "serve-pdl", "bool", false, "false|true", "compiles the serve kernels with programmatic dependent launch and selects their launch attributes").testEnv("LLAMA_SERVE_PDL"),
	restart("serve.megakernel", "compiler", "Megakernel", "serve-megakernel", "bool", false, "false|true", "compiles and binds the persistent cooperative decode megakernel at startup").testEnv("LLAMA_SERVE_MEGAKERNEL"),
	restart("serve.megakernel_head", "compiler", "MegakernelHead", "serve-megakernel-head", "bool", false, "false|true", "binds the megakernel's in-kernel LM head and greedy argmax at startup").testEnv("LLAMA_SERVE_MEGAKERNEL_HEAD"),
	restart("serve.fp8_exact", "compiler", "FP8Exact", "serve-fp8-exact", "bool", false, "false|true", "use fixed-width M8 greedy FP8 serving for batch-independent arithmetic. Strict exact prefill is unusable for production: cold uncached C8 dropped from 82.62 to 0.93 tok/s (about 89x slower) on GB10"),
	restart("serve.cublaslt_autotune", "compiler", "CUBLASLtAutotune", "serve-autotune", "bool", true, "false|true", "runs algorithm search during matrix-plan construction").testEnv("LLAMA_SERVE_AUTOTUNE", "LLAMA_CUBLASLT_AUTOTUNE"),
	restart("serve.cublaslt_autotune_tolerance", "compiler", "CUBLASLtAutotuneTolerance", "serve-autotune-tolerance", "bool", false, "false|true", "makes matrix-plan algorithm search accept candidates within a tolerance of the default instead of only bit-exact ones").testEnv("LLAMA_SERVE_AUTOTUNE_TOLERANCE"),
	restart("serve.tune_cache_dir", "compiler", "TuneCacheDir", "serve-tune-cache-dir", "string", "", "path", "initializes matrix-plan cache").testEnv("LLAMA_SERVE_TUNE_CACHE_DIR"),
	restart("serve.continual_autotune", "compiler", "ContinualAutotune", "serve-continual-autotune", "bool", false, "false|true", "starts one background round of gated attention-split autotuning against the live step"),
	restart("serve.continual_autotune_out", "compiler", "ContinualAutotuneOut", "serve-continual-autotune-out", "string", "", "path; empty disables", "appends the autotune round's candidate lineage spans as JSONL"),
	restart("serve.step_plan", "compiler", "StepPlan", "serve-step-plan", "bool", false, "false|true", "lowers the generated step plan of the startup shape set and stamps its hash on step spans"),
	restart("serve.regime_reextract", "compiler", "RegimeReextract", "serve-regime-reextract", "bool", false, "false|true", "watches the request load and runs a gated autotune round when it leaves the calibrated regimes"),
	restart("compiler.spec_draft_megakernel", "compiler", "SpecDraftMegakernel", "", "bool", true, "false|true", "selects megakernel execution for the speculative draft model at startup", "LLAMA_SPEC_DRAFT_MEGAKERNEL"),
	restart("compiler.fp8_spec_exact", "compiler", "FP8SpecExact", "", "string", "algo", "algo|off|serial", "selects cuBLASLt FP8 speculative verification alignment mode at startup", "LLAMA_FP8_SPEC_EXACT"),
	restart("serve.max_alloc_rows", "model", "MaxAllocRows", "serve-max-alloc-rows", "int", 512, "512..4096", "sizes step activation and IO allocation"),
	restart("serve.logprobs", "server", "ServeLogprobs", "serve-logprobs", "string", "", "empty|raw|processed", "digests the checkpoint and allocates each serve step's logprob recorder at startup"),
	restart("serve.logprob_log_path", "server", "ServeLogprobLog", "serve-logprob-log", "string", "", "path; empty off", "opens the per-step logprob log at startup"),
	restart("serve.logprob_record_path", "server", "ServeLogprobRecord", "serve-logprob-record", "string", "", "path; empty off", "names the logprob evidence record file for the process lifetime"),
	restart("cli.logprob_rescore", "server", "LogprobRescore", "logprob-rescore", "string", "", "path", "selects one-shot logprob record rescoring"),
	restart("cli.logprob_out", "server", "LogprobOut", "logprob-out", "string", "", "path", "names the one-shot rescoring output"),
	restart("cli.logprob_rescore_workers", "server", "LogprobRescoreWorkers", "logprob-rescore-workers", "int", 1, "integer; below 1 means 1", "sets one-shot rescoring concurrency"),
	restart("cli.logprob_plant", "server", "LogprobPlant", "logprob-plant", "string", "", "empty|weight_row_scale:LAYER:ROW:E", "test-mutant control, never a serving setting: plants a known error in the one-shot rescoring reference"),
}
