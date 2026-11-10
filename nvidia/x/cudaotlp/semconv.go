package cudaotlp

import (
	"encoding/json"
	"fmt"
	"sort"
	"strings"
)

// SchemaVersion identifies the cudaotlp profiling attribute vocabulary.
const SchemaVersion = "1.21.0"

// SpanKinds returns the registered profiling span kinds in sorted order.
func SpanKinds() []string {
	return strings.Fields("abba_jitter_comparison abba_region_jitter candidate capture collective delta_arm delta_comparison delta_gemm_shape delta_op gpu host host.cuda_api host.cuda_capture host.cuda_step iket_diff iket_overhead_abba iket_stage kernel layer nvtx prefill rank_operation rank_step request step transfer")
}

// KernelRoles returns the registered kernel.role values in sorted order.
// A role names the transformer operation a kernel span performs the same
// way for every engine, so one query can group engines by it. A fused
// kernel's role is its primary operation, the projection of a GEMM with an
// epilogue; cast is a dtype conversion, quantization included; megakernel
// is a persistent kernel that runs several roles as stages, each of whose
// stage spans carries its own role.
func KernelRoles() []string {
	return strings.Fields("argmax attention attn_combine cast down embed gate_up lm_head megakernel norm o_proj qkv rope swiglu")
}

// AttributeKeys returns a copy of the registered literal attribute keys.
// Legacy unprefixed names are retained for existing profiling consumers.
// Dynamic op_<name>_ms, stall_<reason>_pct, pcsamp.stall_<reason>_pct, and
// iket.<stage> percentile families are described by ValidAttributeKey.
func AttributeKeys() []string { return append([]string(nil), registeredAttributeKeys...) }

const attributeKeys = `
CUDARuntimeVersion
CUDAToolkitVersion
CuBLASLtVersion
DriverVersion
GPUName
Host
NVRTCVersion
SMArch
SMCount
SampleRate
aa_noise_pct
abba_delta_pct
achieved_gbps
achieved_occupancy_pct
achieved_tflops
arith_intensity
arm
arm_count
baseline_arm
batch
batch.row
batch_rows
block
block_dim_x
block_dim_y
block_dim_z
block_id
bound
build_binary_sha256
build_commit
build_sha256
busy_ms
busy_ms_per_step
bytes
bytes_source
cache_control
calls_per_step
candidate_id
capture.start_unix_ns
capture_complete
capture_id
capture_method
category
ceiling_bf16_tflops
ceiling_dram_gbps
chunk_index
chunk_size
chunk_status
clock.calibrated
clock.calibration
clock.device_base_ns
clock.domain
clock.host_base_ns
clock.min_rtt_ns
clock.offset_ns
clock.rank
clock.samples
clock.scale
clock.target_domain
clock.timer_tick_ns
clock.uncertainty_ns
clock.wall_offset_ns
clock_control
clocks_event_reasons
clocks_event_reasons_mask
cluster_id
collective.communicator
collective.complete
collective.epoch
collective.hostname
collective.job
collective.last_rank
collective.last_rank_unresolved
collective.mechanism
collective.observation_capture
collective.operation
collective.pid
collective.sequence
collective.timing_source
collective.wait_for_last_rank_ns
collective.wait_for_last_rank_unresolved
collective.wait_uncertainty_ns
concurrency
contended
control_pairs
control_sign_p_value
correlation_id
count_a
count_b
counters_join
counters_joined
counters_joined_spans
cpu_end_ns
cpu_start_ns
critical_path_share
cta_barrier_slack_ns
cta_id
cta_start_delay_ns
cta_x
cta_y
cta_z
cublaslt_version
cuda.achieved_dram_gbps
cuda.hierarchy_level
cuda.roofline_bw_pct
cuda_api.args
cuda_api.class
cuda_api.layer
cuda_api.name
cuda_api.return_code
cuda_api.return_known
cuda_runtime
cuda_runtime_version
cuda_toolkit_version
cudaotlp.schema_version
cudaotlp.span_counts
cudaotlp.spans_emitted
cupti.external_id
dag.consumer_starved
dag.critical_path_ns
dag.handoff_latency_ns
dag.ordering_valid
dag.producer_span_id
dag.producer_stage
dag.producer_warp_id
dag.starved_handoffs
dag.violations
decode_rows
decode_steps
device
device_to_host_gap_ns
device_to_host_gap_uncertainty_ns
device_to_host_gap_unresolved
diff.a_dur_ns
diff.a_gap_ns
diff.a_max_ns
diff.a_p99_ns
diff.a_span_name
diff.a_straggler_sm_id
diff.a_straggler_warp_id
diff.a_tflops
diff.a_warp_skew_ns
diff.a_warps
diff.arm_a
diff.arm_b
diff.b_dur_ns
diff.b_gap_ns
diff.b_max_ns
diff.b_p99_ns
diff.b_span_name
diff.b_straggler_sm_id
diff.b_straggler_warp_id
diff.b_tflops
diff.b_warp_skew_ns
diff.b_warps
diff.delta_ns
diff.delta_pct
diff.max_delta_ns
diff.path
diff.regression
diff.skew_delta_ns
diff.speedup_x
diff.status
diff.tflops_ratio
dram_bytes_counted
dram_read_bytes
dram_throughput_pct
dram_write_bytes
drift_slope_ns_per_trial
driver
driver_version
dropped_records
duration_ns
duration_us
dynamic_shared_bytes
eclass_id
egraph.fused_count
egraph.fused_members
egraph.plan_name
egraph.plan_signature
egraph.predicted_ns
egraph.rewrite_count
egraph.rewrites
emission_stage
end_tick
engine
engine.path
engine_version
enode
error
event_id
event_kind
exec_mode
external_correlation_coverage
external_id
flight.batch_request_ids
flight.clock_domain
flight.incomplete
flight.kernel_attribution
flight.reason
flight.request_context
flight.request_id
flight.test_control
flight.timing_source
flight.unknown_requests
flops
forward_mode
gate_status
gemm.achieved_dram_gbps
gemm.achieved_tflops
gemm.bytes
gemm.dtype
gemm.duration_ns
gemm.flops
gemm.k
gemm.m
gemm.n
gemm.timing_source
gemm_sum_ms_per_step
gen_ai.request.id
gen_ai.usage.input_tokens
gen_ai.usage.output_tokens
generation
gpu
gpu.arch
gpu.clocks_event_reasons
gpu.clocks_event_reasons_mask
gpu.driver_version
gpu.measured_ceiling_dram_gbps
gpu.name
gpu.peak_dram_gbps
gpu.sm_clock_mhz.max
gpu.sm_clock_mhz.mean
gpu.sm_clock_mhz.min
gpu.spec_peak_dram_gbps
gpu.telemetry.coverage
gpu.telemetry.period_ms
gpu.telemetry.samples
gpu.telemetry.steps
gpu.telemetry.unavailable
gpu.telemetry.unavailable_fields
gpu.temperature_c.max
gpu.temperature_c.mean
gpu.temperature_c.min
gpu_arch
gpu_clock
gpu_duration_ms
gpu_end_ns
gpu_name
gpu_origin_host_ns
gpu_start_ns
gpu_timing_status
gpu_util_pct
graph.eager_fallback
graph_bs_bucket
graph_bucket_status
graph_id
graph_node_id
graph_replay
graph_trace_mode
grid
grid_dim_x
grid_dim_y
grid_dim_z
grid_id
grid_x
host
host.backend
host.blind_interval_ns
host.boot_id
host.bytes
host.calibrated_clock
host.calls
host.calls_outside_steps
host.duration_ns
host.end_ns
host.future_threads
host.includes
host.launch_end_ns
host.loss_status
host.name
host.ring_delivered
host.ring_dropped
host.ring_status
host.ring_submitted
host.ring_undelivered
host.start_ns
host.step
host.step.api_ns
host.step.calls
host.step.copy_count
host.step.copy_ns
host.step.dominant
host.step.gap_ns
host.step.inter_step_gap_ns
host.step.launch_count
host.step.launch_ns
host.step.poll_count
host.step.sync_count
host.step.sync_wait_ns
host.step.window_ns
host.stop_reason
host.thread_coverage
host.thread_ids
host.thread_scope
host.thread_selection
host.threads_excluded
host.threads_observed
host.threads_total
host.wall_duration_ns
host_result_ms
host_scheduler_ms
host_to_device_gap_ns
host_to_device_gap_uncertainty_ns
host_to_device_gap_unresolved
http.request.method
idle_ms
idle_ms_per_step
iket.active_sms
iket.all_warps
iket.all_warps_enabled
iket.argmax.vocab_scan.max_ns
iket.argmax.vocab_scan.min_ns
iket.argmax.vocab_scan.p50_ns
iket.argmax.vocab_scan.p99_ns
iket.argmax.warp_block_reduce.max_ns
iket.argmax.warp_block_reduce.min_ns
iket.argmax.warp_block_reduce.p50_ns
iket.argmax.warp_block_reduce.p99_ns
iket.argmax_reduce.max_ns
iket.argmax_reduce.min_ns
iket.argmax_reduce.p50_ns
iket.argmax_reduce.p99_ns
iket.below_tick
iket.compute.max_ns
iket.compute.min_ns
iket.compute.p50_ns
iket.compute.p99_ns
iket.ctas_per_sm_max
iket.ctas_per_sm_min
iket.cycles_max
iket.cycles_p50
iket.decode_attention.max_ns
iket.decode_attention.min_ns
iket.decode_attention.p50_ns
iket.decode_attention.p99_ns
iket.decode_attn.kv_loop_softmax.max_ns
iket.decode_attn.kv_loop_softmax.min_ns
iket.decode_attn.kv_loop_softmax.p50_ns
iket.decode_attn.kv_loop_softmax.p99_ns
iket.decode_attn.merge_write.max_ns
iket.decode_attn.merge_write.min_ns
iket.decode_attn.merge_write.p50_ns
iket.decode_attn.merge_write.p99_ns
iket.decode_attn.q_setup.max_ns
iket.decode_attn.q_setup.min_ns
iket.decode_attn.q_setup.p50_ns
iket.decode_attn.q_setup.p99_ns
iket.decode_attn_combine.max_ns
iket.decode_attn_combine.min_ns
iket.decode_attn_combine.p50_ns
iket.decode_attn_combine.p99_ns
iket.duration_ticks
iket.effective_sm_clock_ghz
iket.embed_lookup.max_ns
iket.embed_lookup.min_ns
iket.embed_lookup.p50_ns
iket.embed_lookup.p99_ns
iket.emitted_warps
iket.events_omitted
iket.exemplar
iket.gemm_node_coverage
iket.gemm_nodes_seen
iket.gemm_nodes_timed
iket.gemm_timing_source
iket.graph_attribution_completeness
iket.graph_launch_coverage
iket.graph_launches_seen
iket.graph_launches_timed
iket.kernel_total.max_ns
iket.kernel_total.min_ns
iket.kernel_total.p50_ns
iket.kernel_total.p99_ns
iket.layer_filter
iket.load_gather.max_ns
iket.load_gather.min_ns
iket.load_gather.p50_ns
iket.load_gather.p99_ns
iket.locations
iket.max_events_per_warp
iket.max_spans_limit
iket.max_warp_skew_ns
iket.payload_type
iket.payload_val
iket.perfetto_trace
iket.prefill_attention.max_ns
iket.prefill_attention.min_ns
iket.prefill_attention.p50_ns
iket.prefill_attention.p99_ns
iket.prefill_attn.epilogue_store.max_ns
iket.prefill_attn.epilogue_store.min_ns
iket.prefill_attn.epilogue_store.p50_ns
iket.prefill_attn.epilogue_store.p99_ns
iket.prefill_attn.kv_cp_async_mma.max_ns
iket.prefill_attn.kv_cp_async_mma.min_ns
iket.prefill_attn.kv_cp_async_mma.p50_ns
iket.prefill_attn.kv_cp_async_mma.p99_ns
iket.prefill_attn.q_frag_setup.max_ns
iket.prefill_attn.q_frag_setup.min_ns
iket.prefill_attn.q_frag_setup.p50_ns
iket.prefill_attn.q_frag_setup.p99_ns
iket.quant_bf16_to_fp8.max_ns
iket.quant_bf16_to_fp8.min_ns
iket.quant_bf16_to_fp8.p50_ns
iket.quant_bf16_to_fp8.p99_ns
iket.quant_fp8.amax_reduce.max_ns
iket.quant_fp8.amax_reduce.min_ns
iket.quant_fp8.amax_reduce.p50_ns
iket.quant_fp8.amax_reduce.p99_ns
iket.quant_fp8.pack_store.max_ns
iket.quant_fp8.pack_store.min_ns
iket.quant_fp8.pack_store.p50_ns
iket.quant_fp8.pack_store.p99_ns
iket.recorded_grid
iket.reduce_sync.max_ns
iket.reduce_sync.min_ns
iket.reduce_sync.p50_ns
iket.reduce_sync.p99_ns
iket.rmsnorm.block_reduce.max_ns
iket.rmsnorm.block_reduce.min_ns
iket.rmsnorm.block_reduce.p50_ns
iket.rmsnorm.block_reduce.p99_ns
iket.rmsnorm.load_sum_sq.max_ns
iket.rmsnorm.load_sum_sq.min_ns
iket.rmsnorm.load_sum_sq.p50_ns
iket.rmsnorm.load_sum_sq.p99_ns
iket.rmsnorm.max_ns
iket.rmsnorm.min_ns
iket.rmsnorm.p50_ns
iket.rmsnorm.p99_ns
iket.rmsnorm.scale_pack_store.max_ns
iket.rmsnorm.scale_pack_store.min_ns
iket.rmsnorm.scale_pack_store.p50_ns
iket.rmsnorm.scale_pack_store.p99_ns
iket.rope.qk_rotate_store.max_ns
iket.rope.qk_rotate_store.min_ns
iket.rope.qk_rotate_store.p50_ns
iket.rope.qk_rotate_store.p99_ns
iket.rope.v_cache_store.max_ns
iket.rope.v_cache_store.min_ns
iket.rope.v_cache_store.p50_ns
iket.rope.v_cache_store.p99_ns
iket.rope_kv_store.max_ns
iket.rope_kv_store.min_ns
iket.rope_kv_store.p50_ns
iket.rope_kv_store.p99_ns
iket.scale_logits_fp8.max_ns
iket.scale_logits_fp8.min_ns
iket.scale_logits_fp8.p50_ns
iket.scale_logits_fp8.p99_ns
iket.sm_busy_imbalance_pct
iket.source_header
iket.stage.count
iket.stage.max_ns
iket.stage.min_ns
iket.stage.name
iket.stage.p50_ns
iket.stage.p99_ns
iket.stage.skew_ns
iket.stage.straggler_block
iket.stage.straggler_sm
iket.stage.straggler_warp
iket.stage.total_ns
iket.sub_stages_compiled
iket.sub_stages_enabled
iket.swiglu.max_ns
iket.swiglu.min_ns
iket.swiglu.p50_ns
iket.swiglu.p99_ns
iket.swiglu.pack_store.max_ns
iket.swiglu.pack_store.min_ns
iket.swiglu.pack_store.p50_ns
iket.swiglu.pack_store.p99_ns
iket.swiglu.silu_compute.max_ns
iket.swiglu.silu_compute.min_ns
iket.swiglu.silu_compute.p50_ns
iket.swiglu.silu_compute.p99_ns
iket.tail_wave_ns
iket.tick_ns
iket.total_barrier_wait_ns
iket.total_ctas
iket.total_warps_traced
iket.trace_level
iket.warp_count
iket.warp_ranges
iket.wave_count
iket.writeback.max_ns
iket.writeback.min_ns
iket.writeback.p50_ns
iket.writeback.p99_ns
iket_depth
in_window
injected_sleep_ms
ipc_status
ipc_wait_ms
iqr_a_ns
iqr_b_ns
iqr_ratio
is_straggler_warp
itl_ms
kernel.category
kernel.coarse_stage
kernel.name
kernel.op
kernel.role
kernel.timing_source
kernel_name
kernel_spans
kernels
kernels_per_step
kernels_per_step_mean
kernels_per_step_min
kernels_sampled
kernels_total
l2_hit_rate_pct
label_a
label_b
launch_mode
layer.achieved_tflops
layer.attn_ns
layer.custom_kernel_ns
layer.custom_kernel_share
layer.duration_ns
layer.gemm_bytes
layer.gemm_flops
layer.gemm_ns
layer.gemm_share
layer.index
layer.max_warp_skew_ns
layer.mlp_ns
layer.section
layer.type
llama.model.params_b
llama.model.weight_bytes
lm_head
marker_name
median_a_ns
median_b_ns
median_delta_ns
median_traced_ns
median_untraced_ns
mem_clock_mhz
mem_util_pct
model.family
model.head_dim
model.hidden_size
model.intermediate_size
model.layers
model.max_seq_len
model.num_attention_heads
model.num_kv_heads
model.vocab_size
ms_per_step
name_mangled
ncu_duration_us
ncu_id
noise_floor_delta_ns
noise_floor_pct
nvrtc_version
nvtx_domain
occupancy.available
occupancy.dynamic_smem_bytes
occupancy.evidence
occupancy.registers_per_thread
occupancy.static_smem_bytes
occupancy.theoretical_pct
occupancy.theoretical_warps_per_sm
offset_ns
op
op_gemm_ms
op_memcpy/memset_ms
ops_sum_check_pct
ops_sum_ms
ops_sum_over_busy
output_rows
overhead_pct
padded_rows
pairs
parent_candidate_id
parent_stage
pass
payload_type
payload_val
payload_value
pc_offset
pc_sampling
pc_sampling_source
pcsamp.stall_barrier_pct
pcsamp.stall_long_scoreboard_pct
pcsamp.stall_math_pipe_throttle_pct
pcsamp.stall_mio_throttle_pct
pcsamp.top_source_line
pcsamp.top_stall_pct
pcsamp.top_stall_reason
pcsamp.total_samples
pcsamp.unstaged_samples
pct_compute_ceiling
pct_mem_ceiling
phase
power_w
power_w_mean
precision
prefill_rows
prefill_steps
prefill_tokens
prefill_us_per_tok
prev_stage
prev_stage_gap_ns
process.pid
prologue_ns
promoted
rank
rank.lead_growth_operation
rank.lead_ns
rank.next
rank.straggler
rank.straggler_unresolved
region_id
region_name
regions_count
registers_per_thread
request.batch_caveat
request.export_errors
request.first_error
request.id
request.phase
request.queue_end
request.rows
request.steps
request.suppressed_steps.export_queue
request.suppressed_steps.flight_export_queue
request.suppressed_steps.perfetto_budget
request.suppressed_steps.phase_budget
request.suppressed_steps.ring_full
request.suppressed_steps.span_budget
request.suppressed_steps.step_filter
request.suppressed_steps.step_rate
request.trace_mode
request.traced_steps
request_id
roofline.achieved_dram_gbps
roofline.arithmetic_intensity
roofline.bound
roofline.bytes
roofline.compute_ceiling_provenance
roofline.compute_utilization_available
roofline.compute_utilization_pct
roofline.dram_bw_utilization_pct
roofline.enrichment_errors
roofline.flops
roofline.memory_ceiling_provenance
roofline.memory_residency
roofline.model
running_queue_size
sample_period_ms
sample_share_pct
samples
sass
sass_available
schema_version
seq.pos
serve.context_tokens
serve.decode_rows
serve.host_overhead_ms
serve.prompt_rows
serve.prompts
serve.request.decode_ms
serve.request.e2e_ms
serve.request.prefill_ms
serve.request.queue_ms
serve.request.rejected
serve.request.sources
serve.request.ttft_ms
serve.request.ttft_other_ms
serve.trace_decode_ns
serve.trace_export_lag_ns
serve.traced_requests
servebench_tpot_p50_ms
service.name
session.child_coverage
session.child_coverage_pct
session.gpu_step_coverage
session.gpu_step_ns
session.host_interstep_ns
session.host_wall_ns
session.is_request_latency
session.kind
session.max_spans_truncated
session.steps
session.uncovered_ns
settings.activation_generation
settings.generation
settings.prefill_version
settings.scheduler_version
settings.tracing_version
settings.warm_duration_ms
sign_p_value
sign_test_p_value
sign_ties
sign_wins_a
sign_wins_b
single_rows
slot_id
sm_arch
sm_clock_mhz
sm_clock_mhz_mean
sm_clock_mhz_min
sm_count
sm_id
sm_throughput_pct
span_kind
stage
stage_max_ns
stage_min_ns
stage_name
stage_p50_ns
stage_p50_us
stage_p99_ns
stage_p99_us
stage_ranges
stall_reason
start_tick
static_shared_bytes
statistically_significant
steady_decode_steps
step.achieved_dram_gbps
step.achieved_tflops
step.custom_kernel_count
step.custom_kernel_ns
step.custom_kernel_share
step.device_to_host_gap
step.device_to_host_gap_ns
step.device_to_host_gap_uncertainty_ns
step.device_to_host_gap_unresolved
step.dram_bw_utilization_pct
step.dram_bytes
step.dram_bytes_model
step.duration_ns
step.external_correlation_coverage
step.gemm_bytes
step.gemm_count
step.gemm_flops
step.gemm_ns
step.gemm_share
step.host_to_device_gap
step.host_to_device_gap_ns
step.host_to_device_gap_uncertainty_ns
step.host_to_device_gap_unresolved
step.index
step.max_warp_skew_ns
step_busy_ms_mean
step_id
step_idle_ms_mean
step_index
step_wall_ms_mean
steps_total
stream
subsystem
synthetic_timeline
tail
temperature_c
tensor_pipe_pct
thread.id
threads
throttled_pct
tick_resolution_ns
ties
tiled_prefill
timestamp_tick
timing_status
token_count
token_id
token_index
tokens
total_delta_ns
total_median_a_ns
total_median_b_ns
trace.level
trace.mode
trace.sample
trace.selection_reason
traced_faster
traced_slower
transfer.backend
transfer.clock
transfer.commit_group
transfer.destination_device
transfer.endpoint
transfer.host_gbps
transfer.operation
transfer.report
transfer.source_device
transfer.status
trials
trusted
ttft_ms
uncaptured_ms_per_step
uncertainty_ns
unmatched_kernels
unmatched_pct
unresolved
url.path
valid
waiting_queue_size
wall_check_pct
wall_ms
wall_ms_per_step
warp_id
warp_skew_from_min_ns
warp_skew_ns
warps_active_avg
wave.id
wave.request_ids
wave_index
`

var registeredAttributeKeys = strings.Fields(attributeKeys)

const floatAttributeKeys = `
SampleRate
aa_noise_pct
abba_delta_pct
achieved_gbps
achieved_occupancy_pct
achieved_tflops
arith_intensity
busy_ms
busy_ms_per_step
calls_per_step
ceiling_bf16_tflops
ceiling_dram_gbps
clock.scale
control_sign_p_value
critical_path_share
cuda.achieved_dram_gbps
cuda.roofline_bw_pct
diff.a_tflops
diff.b_tflops
diff.delta_pct
diff.speedup_x
diff.tflops_ratio
dram_throughput_pct
drift_slope_ns_per_trial
duration_us
external_correlation_coverage
gemm.achieved_dram_gbps
gemm.achieved_tflops
gemm_sum_ms_per_step
gpu.measured_ceiling_dram_gbps
gpu.peak_dram_gbps
gpu.sm_clock_mhz.mean
gpu.spec_peak_dram_gbps
gpu.telemetry.coverage
gpu.telemetry.period_ms
gpu.temperature_c.mean
gpu_util_pct
idle_ms
idle_ms_per_step
iket.effective_sm_clock_ghz
iket.gemm_node_coverage
iket.graph_launch_coverage
iket.sm_busy_imbalance_pct
iqr_ratio
itl_ms
kernels_per_step
kernels_per_step_mean
l2_hit_rate_pct
layer.achieved_tflops
layer.custom_kernel_share
layer.gemm_share
llama.model.params_b
mem_util_pct
ms_per_step
ncu_duration_us
noise_floor_pct
occupancy.theoretical_pct
op_gemm_ms
op_memcpy/memset_ms
ops_sum_check_pct
ops_sum_ms
ops_sum_over_busy
overhead_pct
payload_value
pcsamp.stall_barrier_pct
pcsamp.stall_long_scoreboard_pct
pcsamp.stall_math_pipe_throttle_pct
pcsamp.stall_mio_throttle_pct
pcsamp.top_stall_pct
pct_compute_ceiling
pct_mem_ceiling
power_w
power_w_mean
prefill_us_per_tok
roofline.achieved_dram_gbps
roofline.arithmetic_intensity
roofline.compute_utilization_pct
roofline.dram_bw_utilization_pct
sample_period_ms
sample_share_pct
serve.host_overhead_ms
serve.request.decode_ms
serve.request.e2e_ms
serve.request.prefill_ms
serve.request.queue_ms
serve.request.ttft_ms
serve.request.ttft_other_ms
servebench_tpot_p50_ms
session.child_coverage
session.child_coverage_pct
session.gpu_step_coverage
sign_p_value
sign_test_p_value
sm_clock_mhz_mean
sm_throughput_pct
stage_p50_us
stage_p99_us
step.achieved_dram_gbps
step.achieved_tflops
step.custom_kernel_share
step.dram_bw_utilization_pct
step.external_correlation_coverage
step.gemm_share
step_busy_ms_mean
step_idle_ms_mean
step_wall_ms_mean
tensor_pipe_pct
throttled_pct
ttft_ms
uncaptured_ms_per_step
unmatched_pct
wall_check_pct
wall_ms
wall_ms_per_step
warps_active_avg
`

var registeredFloatAttributeKeys = strings.Fields(floatAttributeKeys)

// isFloatAttrKey reports whether key is registered as a float64 attribute in
// the versioned schema (including dynamic op_<name>_ms, stall_<reason>_pct and
// pcsamp.stall_<reason>_pct families) so whole-valued JSON numbers preserve
// OTLP doubleValue encoding.
func isFloatAttrKey(key string) bool {
	keys := registeredFloatAttributeKeys
	i := sort.SearchStrings(keys, key)
	if i < len(keys) && keys[i] == key {
		return true
	}
	for _, family := range [][2]string{{"op_", "_ms"}, {"stall_", "_pct"}, {"pcsamp.stall_", "_pct"}} {
		if strings.HasPrefix(key, family[0]) && strings.HasSuffix(key, family[1]) {
			if middle := strings.TrimSuffix(strings.TrimPrefix(key, family[0]), family[1]); middle != "" {
				return true
			}
		}
	}
	return isStagePayloadKey(key)
}

// isStagePayloadKey reports whether key is iket.<stage>.payload_min,
// payload_p50, or payload_max, where <stage> is one or more dot-separated
// ASCII identifiers such as rmsnorm.block_reduce.
func isStagePayloadKey(key string) bool {
	stage, ok := strings.CutPrefix(key, "iket.")
	if !ok {
		return false
	}
	i := strings.LastIndexByte(stage, '.')
	if i < 0 {
		return false
	}
	switch stage[i+1:] {
	case "payload_min", "payload_p50", "payload_max":
	default:
		return false
	}
	for _, seg := range strings.Split(stage[:i], ".") {
		if seg == "" || strings.Trim(seg, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_") != "" {
			return false
		}
	}
	return true
}

// ValidAttributeKey reports whether key belongs to the versioned vocabulary.
// Dynamic names must contain a nonempty ASCII identifier, or for the
// iket.<stage>.payload_{min,p50,max} family a dotted stage name; arbitrary
// iket.* keys are not accepted.
func ValidAttributeKey(key string) bool {
	keys := registeredAttributeKeys
	i := sort.SearchStrings(keys, key)
	if i < len(keys) && keys[i] == key {
		return true
	}
	identifier := func(s string) bool {
		if s == "" {
			return false
		}
		for _, c := range s {
			if !(c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' || c == '_') {
				return false
			}
		}
		return true
	}
	for _, family := range [][2]string{{"op_", "_ms"}, {"stall_", "_pct"}, {"pcsamp.stall_", "_pct"}, {"iket.", ".p50_ns"}, {"iket.", ".p99_ns"}, {"iket.", ".max_ns"}} {
		if strings.HasPrefix(key, family[0]) && strings.HasSuffix(key, family[1]) {
			middle := strings.TrimSuffix(strings.TrimPrefix(key, family[0]), family[1])
			if identifier(middle) {
				return true
			}
		}
	}
	return isStagePayloadKey(key)
}

// ExportStats describes spans and distinct attribute values in one export.
// Event attributes are included in Cardinality. Counts never stand for drops.
type ExportStats struct {
	Spans       int
	Events      int
	ByKind      map[string]int
	Cardinality map[string]int
}

// InspectExport inventories spans and validates the registered vocabulary.
// It rejects missing or unknown span kinds and unregistered span/event keys.
// Custom attributes can still be encoded by the general OTLP writers.
func InspectExport(spans []Span) (ExportStats, error) {
	stats := ExportStats{Spans: len(spans), ByKind: make(map[string]int), Cardinality: make(map[string]int)}
	values := make(map[string]map[string]bool)
	visit := func(attrs map[string]any) error {
		if err := checkAttrs(attrs); err != nil {
			return err
		}
		for key, value := range attrs {
			if !ValidAttributeKey(key) {
				return fmt.Errorf("cudaotlp: unregistered attribute %q", key)
			}
			data, err := json.Marshal(value)
			if err != nil {
				return fmt.Errorf("cudaotlp: attribute %q: %w", key, err)
			}
			if values[key] == nil {
				values[key] = make(map[string]bool)
			}
			values[key][string(data)] = true
		}
		return nil
	}
	kinds := SpanKinds()
	for _, span := range spans {
		if _, err := decodeID(span.TraceID, 16); err != nil {
			return stats, fmt.Errorf("cudaotlp: span %q trace_id: %w", span.Name, err)
		}
		if _, err := decodeID(span.SpanID, 8); err != nil {
			return stats, fmt.Errorf("cudaotlp: span %q span_id: %w", span.Name, err)
		}
		if span.ParentID != "" {
			if _, err := decodeID(span.ParentID, 8); err != nil {
				return stats, fmt.Errorf("cudaotlp: span %q parent_id: %w", span.Name, err)
			}
		}
		kind, _ := span.Attrs["span_kind"].(string)
		i := sort.SearchStrings(kinds, kind)
		if i == len(kinds) || kinds[i] != kind {
			return stats, fmt.Errorf("cudaotlp: unregistered span kind %q", kind)
		}
		if span.End < span.Start {
			return stats, ErrInvertedStageSpan
		}
		stats.ByKind[kind]++
		if err := visit(span.Attrs); err != nil {
			return stats, err
		}
		if err := validateLinks(span.Links); err != nil {
			return stats, err
		}
		for _, link := range span.Links {
			if err := visit(link.Attrs); err != nil {
				return stats, err
			}
		}
		for _, event := range span.Events {
			stats.Events++
			if err := visit(event.Attrs); err != nil {
				return stats, err
			}
		}
	}
	for key, distinct := range values {
		stats.Cardinality[key] = len(distinct)
	}
	return stats, nil
}

// General writers also accept spans from other producers.
func exportMetadata(spans []Span) map[string]any {
	counts := make(map[string]int)
	for _, span := range spans {
		kind, _ := span.Attrs["span_kind"].(string)
		if kind == "" {
			kind = "<missing>"
		}
		counts[kind]++
	}
	data, _ := json.Marshal(counts)
	return map[string]any{"cudaotlp.schema_version": SchemaVersion, "cudaotlp.spans_emitted": len(spans), "cudaotlp.span_counts": string(data)}
}
