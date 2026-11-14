package pdsim

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"time"

	"github.com/tmc/lib/examples/internal/pdcost"
)

// ActuatorLevel identifies the hardware granularity at which prefill and decode
// resources are partitioned.
type ActuatorLevel int

const (
	// LevelGPU partitions SMs within a single GPU using CUDA 12.9 green contexts
	// (cuGreenCtxCreate / cuDevSmResourceSplitByCount). Reconfiguration switches
	// between pre-instantiated green-context stream pairs at step boundaries
	// (~10 ms) with zero KV cache bytes moved.
	LevelGPU ActuatorLevel = iota

	// LevelNode assigns per-GPU roles (prefill, decode, or mixed) across GPUs
	// within one node (e.g., 2xL4 over PCIe Gen4 x16 or NVLink). Reconfiguration
	// requires draining or migrating active decode sequences (~seconds) and
	// transferring prefilled KV caches across the intra-node interconnect.
	LevelNode

	// LevelFleet sizes dedicated prefill and decode GPU pools across a cluster.
	// Reconfiguration operates on tens-of-seconds timescales and moves KV caches
	// over the datacenter network (e.g., 100-400 GbE RoCE/TCP).
	LevelFleet
)

// String returns the short lowercase name of the actuator level.
func (l ActuatorLevel) String() string {
	switch l {
	case LevelGPU:
		return "gpu"
	case LevelNode:
		return "node"
	case LevelFleet:
		return "fleet"
	default:
		return fmt.Sprintf("level(%d)", int(l))
	}
}

// ParseActuatorLevel parses "gpu", "node", or "fleet".
func ParseActuatorLevel(s string) (ActuatorLevel, error) {
	switch s {
	case "gpu":
		return LevelGPU, nil
	case "node":
		return LevelNode, nil
	case "fleet":
		return LevelFleet, nil
	default:
		return 0, fmt.Errorf("unknown actuator level %q", s)
	}
}

// CostProvenance records the hardware, software, and campaign logs from which
// a CostModel was calibrated.
type CostProvenance struct {
	// StepFit records replacement step costs only; actuator/transfer fields
	// retain the enclosing provenance. Context is fixed for the simulation.
	StepFit              *pdcost.Provenance `json:"step_fit,omitempty"`
	StepFitContextTokens *int               `json:"step_fit_context_tokens,omitempty"`
	Commit               string             `json:"commit"`
	GPU                  string             `json:"gpu"`
	SMs                  int                `json:"sms"`
	Driver               string             `json:"driver"`
	CUDAToolkit          string             `json:"cuda_toolkit"`
	Model                string             `json:"model"`
	DType                string             `json:"dtype"`
	SourceFiles          []string           `json:"source_files"`
	Notes                string             `json:"notes"`
}

// DecodeLatencyPoint maps a decode batch size D to its median pure-decode step
// time in milliseconds.
type DecodeLatencyPoint struct {
	Batch int     `json:"batch"`
	MS    float64 `json:"ms"`
}

// PrefillSlopeEntry gives the per-prompt-row marginal latency (ms/row) as a
// function of maximum active decode rows and maximum padded step width m.
type PrefillSlopeEntry struct {
	MaxDecodeRows int     `json:"max_decode_rows"`
	MaxPaddedRows int     `json:"max_padded_rows"`
	MSPerRow      float64 `json:"ms_per_row"`
}

// An Envelope is the region of steps a CostModel's step costs were
// measured on. A step outside it is priced by extrapolation. Source names
// the recorded measurements the bounds come from.
type Envelope struct {
	// MaxDecodeRows is the largest measured decode batch.
	MaxDecodeRows int `json:"max_decode_rows"`
	// MaxStepRows is the largest measured count of decode plus prompt
	// rows in one step.
	MaxStepRows int `json:"max_step_rows"`
	// Context is the measured range of mean decode context length. It is
	// nil when no recorded measurement states one; context is then owed
	// and not checked.
	Context *ContextRange `json:"context,omitempty"`
	Source  string        `json:"source"`
	// GreenSplitSource names the recorded fit of the green-context split
	// coefficients (GreenDecodeMinEffSMs, GreenSharedDRAMContention,
	// GreenPrefillComputeExponent and the split's fixed terms). Empty
	// means no fit is recorded: every split step is outside the envelope.
	GreenSplitSource string `json:"green_split_source,omitempty"`
	// TransferBytes is the measured range of node KV handoff sizes. It
	// is nil when the handoff cost is not fitted to measurements; handoffs
	// are then not checked.
	TransferBytes *ByteRange `json:"transfer_bytes,omitempty"`
}

// A ByteRange is an inclusive range of sizes in bytes.
type ByteRange struct {
	Min int64 `json:"min"`
	Max int64 `json:"max"`
}

// A ContextRange is an inclusive range of mean context lengths in tokens.
type ContextRange struct {
	Min int `json:"min"`
	Max int `json:"max"`
}

// Contains reports whether a step of decodeRows decode rows and promptRows
// prompt rows lies inside e. contextTokens is the mean context length of
// the decode rows; it is checked only when e records a context range and
// the step has decode rows.
func (e *Envelope) Contains(decodeRows, promptRows, contextTokens int) bool {
	if decodeRows > e.MaxDecodeRows || decodeRows+promptRows > e.MaxStepRows {
		return false
	}
	if e.Context != nil && decodeRows > 0 && (contextTokens < e.Context.Min || contextTokens > e.Context.Max) {
		return false
	}
	return true
}

// CostModel parameterizes step execution, SM-partitioned execution, KV cache
// footprint, and cross-device transfer costs.
type CostModel struct {
	Provenance CostProvenance `json:"provenance"`

	// Envelope is the measured region of the step costs. It is nil when
	// no recorded measurement bounds them: the envelope is then owed, and
	// a simulation reports every step as unchecked rather than in range.
	// MaxStepRows is a scheduling limit, not a measurement, so raising it
	// does not widen the envelope.
	Envelope *Envelope `json:"envelope,omitempty"`

	// TensorParallel, if set, prices every step on a tensor-parallel
	// replica; see WithTensorParallel. Nil prices one GPU.
	TensorParallel *TensorParallelCost `json:"tensor_parallel,omitempty"`

	// TotalSMs is the total streaming multiprocessor count on one GPU
	// (58 on NVIDIA L4 sm_89).
	TotalSMs int `json:"total_sms"`

	// SMGranularity is the SM alignment quantum required by
	// cuDevSmResourceSplitByCount (8 SMs on sm_89).
	SMGranularity int `json:"sm_granularity"`

	// MaxStepRows is the maximum combined decode+prefill rows per step
	// (servePrefillRows = 512 in serve_cuda.go).
	MaxStepRows int `json:"max_step_rows"`

	// DecodeCurve holds empirically measured pure-decode step durations (P=0)
	// sorted by ascending Batch.
	DecodeCurve []DecodeLatencyPoint `json:"decode_curve"`

	// PrefillSlopes holds empirically calibrated per-prompt-row slopes (ms/row)
	// ordered by (MaxDecodeRows, MaxPaddedRows).
	PrefillSlopes []PrefillSlopeEntry `json:"prefill_slopes"`

	// ConsecutivePrefillSlopes models the NVIDIA L4 72W TGP clock ramp across
	// back-to-back mixed prefill steps at low decode batch (D <= 4), where an
	// isolated prefill step runs at 2040 MHz boost (index 0: 0.0205 ms/row) while
	// consecutive prefill steps in a synchronized wave train throttle SM clocks
	// under the 72W power cap (indices 1..3: 0.0265, 0.0375, 0.0465 ms/row).
	ConsecutivePrefillSlopes []float64 `json:"consecutive_prefill_slopes"`

	// IsolatedPrefillBaseMS is the fixed per-step launch/graph overhead for an
	// isolated prefill-only step (D=0) on full GPU SMs.
	IsolatedPrefillBaseMS float64 `json:"isolated_prefill_base_ms"`

	// IsolatedPrefillMSPerRow is the per-row compute cost for a pure prefill
	// step (D=0) when running on 100% of GPU SMs.
	IsolatedPrefillMSPerRow float64 `json:"isolated_prefill_ms_per_row"`

	// GreenDecodeMinEffSMs is the SM count at which memory-bound decode
	// saturates ~85% of L4 GDDR6 bandwidth (16 SMs on L4).
	GreenDecodeMinEffSMs int `json:"green_decode_min_eff_sms"`

	// GreenSharedDRAMContention is the fractional decode latency increase when
	// a concurrent prefill green context is hammering shared L2 and GDDR6 DRAM
	// (~0.14 on L4 for 1B bf16).
	GreenSharedDRAMContention float64 `json:"green_shared_dram_contention"`

	// GreenDecodeContentionFactor, if positive, is a measured decode
	// slowdown under a saturating prefill on the other partition. It
	// replaces GreenSharedDRAMContention: every split decode step beside
	// prompt rows is scaled by it, whatever the prompt rows.
	GreenDecodeContentionFactor float64 `json:"green_decode_contention_factor,omitempty"`

	// GreenPrefillComputeExponent controls how prefill duration scales with SM
	// fraction (totalSMs / prefillSMs)^exponent. Compute-bound GEMM+attention
	// scales with exponent ~0.82 due to shared L2/DRAM tail.
	GreenPrefillComputeExponent float64 `json:"green_prefill_compute_exponent"`

	// GreenSwitchCostMS is the step-boundary overhead of switching between
	// pre-instantiated green-context stream pairs (~0.05 ms).
	GreenSwitchCostMS float64 `json:"green_switch_cost_ms"`

	// GreenMinReconfigMS is the minimum interval between LevelGPU SM split
	// changes (~10 ms, one decode step).
	GreenMinReconfigMS float64 `json:"green_min_reconfig_ms"`

	// KVBytesPerToken is the KV cache footprint per token across all layers
	// (16 layers * 8 KV heads * 64 head_dim * 2 K/V * 2 bytes bf16 = 32,768 B).
	KVBytesPerToken int `json:"kv_bytes_per_token"`

	// NodeKVBandwidthGBps is the intra-node KV transfer bandwidth in GB/s
	// (~24.0 GB/s effective over PCIe Gen4 x16 on 2xL4; ~400 GB/s on NVLink).
	NodeKVBandwidthGBps float64 `json:"node_kv_bandwidth_gbps"`

	// NodeKVOverheadMS is the per-request synchronization/IPC overhead for
	// handing off a prefilled KV slot between GPUs in a node (~0.15 ms).
	NodeKVOverheadMS float64 `json:"node_kv_overhead_ms"`

	// NodeMinReconfigMS is the minimum interval between LevelNode role changes
	// (~2000 ms).
	NodeMinReconfigMS float64 `json:"node_min_reconfig_ms"`

	// FleetKVBandwidthGBps is the inter-node network KV transfer bandwidth in
	// GB/s (~12.5 GB/s for 100 GbE RoCE/TCP).
	FleetKVBandwidthGBps float64 `json:"fleet_kv_bandwidth_gbps"`

	// FleetKVOverheadMS is the per-request RPC + routing overhead for cross-node
	// prefill-to-decode KV transfer (~1.20 ms).
	FleetKVOverheadMS float64 `json:"fleet_kv_overhead_ms"`

	// FleetMinReconfigMS is the minimum interval between LevelFleet pool
	// reconfigurations (~15000 ms).
	FleetMinReconfigMS float64 `json:"fleet_min_reconfig_ms"`

	// WorkerDispatchStaggerMS models the initial HTTP client worker launch stagger
	// observed in servebench closed-loop runs (~0.15 ms/worker).
	WorkerDispatchStaggerMS float64 `json:"worker_dispatch_stagger_ms"`

	// ClientTurnaroundMS models the HTTP SSE EOF + next request POST turnaround
	// observed in servebench closed-loop runs (~0.12 ms).
	ClientTurnaroundMS float64 `json:"client_turnaround_ms"`
}

// DefaultL4Llama1BCostModel returns the cost model calibrated from the measured
// NVIDIA L4 (sm_89, 58 SMs) Llama-3.2-1B-Instruct bf16 campaign at commit
// 30701de16 (recorded in commit 33c9d1944 and 20261106-campaign logs).
//
// Parameter provenance:
//   - DecodeCurve: medians of steptrace prompt=0 entries in
//     patches/m6/wait/m6-wait-s.server.log (D=1: 10.364 ms n=182, D=2: 10.659 ms
//     n=96, D=3: 10.802 ms n=288, D=4: 10.877 ms n=4454, D=8: 11.117 ms,
//     D=16: 11.769 ms n=809) and results/bl-logs/bl-{var,fixed}-25e4-1.server.log
//     (D=32: 13.19 ms, D=64: 15.50 ms).
//   - PrefillSlopes & ConsecutivePrefillSlopes: calibrated from logs/optimes3.log
//     (16 decode rows = 12.22 ms, 300 prefill rows = 22.73 ms -> 0.0350 ms/row at
//     D=16, m=384), results/sweep.log (m=256..512 cuBLASLt tile transitions), and
//     per-request ITL traces in results/m6-{var,fixed}-s-1.json showing the L4
//     72W TGP clock ramp (2040 -> 1845 MHz) across consecutive prefill steps.
//   - KVBytesPerToken: Llama-3.2-1B config.json (16 layers, 8 kv_heads, 64 head_dim,
//     bf16 -> 16 * 8 * 64 * 2 * 2 = 32,768 bytes/token).
//   - Envelope: the largest measured decode batch is the last DecodeCurve
//     point (D=64, bl-logs), and the widest measured step is 512 rows
//     (the sweep.log m=256..512 transitions at the servePrefillRows=512
//     limit). No log records the context lengths, so the context range is
//     owed, and no log records a green-context split run, so the split
//     coefficients are owed too.
func DefaultL4Llama1BCostModel() *CostModel {
	return &CostModel{
		Provenance: CostProvenance{
			Commit:      "30701de16",
			GPU:         "NVIDIA L4 (sm_89)",
			SMs:         58,
			Driver:      "580.178.04",
			CUDAToolkit: "12.9 (cublaslt 12.9.0.13)",
			Model:       "Llama-3.2-1B-Instruct",
			DType:       "bf16",
			SourceFiles: []string{
				"external:not-in-repo lib-wt-beat-vllm/20261106-campaign/results/m6-var-s-1.json sha256=502f4bdb8d591527865fbc99547df5e5815e3be59b9eae0d88e5f3899ba168ab",
				"external:not-in-repo lib-wt-beat-vllm/20261106-campaign/results/m6-var-s-2.json sha256=b38812283727fa9db325c7b98f76dc5a98f11fddbe45f0af6034ca1faf1821e9",
				"external:not-in-repo lib-wt-beat-vllm/20261106-campaign/results/m6-fixed-s-1.json sha256=ede6213bf23ce7ea15d355d5ab7d6f02ff676fef6d5c44ada67ed09df4524de5",
				"external:not-in-repo lib-wt-beat-vllm/20261106-campaign/results/m6-fixed-s-2.json sha256=a9f62228cf159c7ff95065bf4f362ccfa976f957e2e7d7241cb7a0af05ff73e2",
				"20261106-campaign/patches/m6/wait/m6-wait-s.server.log",
				"20261106-campaign/results/bl-logs/bl-var-25e4-1.server.log",
				"20261106-campaign/results/bl-logs/bl-fixed-25e4-1.server.log",
				"20261106-campaign/logs/optimes3.log",
				"20261106-campaign/results/sweep.log",
			},
			Notes: "Calibrated to match single-GPU L4 c=4/16/64 var and fixed tok/s, TTFT p50/p95/p99, and ITL p50/p95/p99 on integrate/main-landing-20261107 (30701de16).",
		},
		Envelope: &Envelope{
			MaxDecodeRows: 64,
			MaxStepRows:   512,
			Source:        "decode batches <= 64 from results/bl-logs/bl-{var,fixed}-25e4-1.server.log; step rows <= 512 from results/sweep.log; context owed",
		},
		TotalSMs:      58,
		SMGranularity: 8,
		MaxStepRows:   512,
		DecodeCurve: []DecodeLatencyPoint{
			{Batch: 0, MS: 9.80},
			{Batch: 1, MS: 10.36},
			{Batch: 2, MS: 10.66},
			{Batch: 3, MS: 10.80},
			{Batch: 4, MS: 10.88},
			{Batch: 8, MS: 11.12},
			{Batch: 16, MS: 11.76},
			{Batch: 32, MS: 13.20},
			{Batch: 64, MS: 15.50},
		},
		PrefillSlopes: []PrefillSlopeEntry{
			{MaxDecodeRows: 4, MaxPaddedRows: 352, MSPerRow: 0.0205},
			{MaxDecodeRows: 4, MaxPaddedRows: 384, MSPerRow: 0.0245},
			{MaxDecodeRows: 4, MaxPaddedRows: 8192, MSPerRow: 0.0320},
			{MaxDecodeRows: 16, MaxPaddedRows: 352, MSPerRow: 0.0275},
			{MaxDecodeRows: 16, MaxPaddedRows: 416, MSPerRow: 0.0350},
			{MaxDecodeRows: 16, MaxPaddedRows: 8192, MSPerRow: 0.0410},
			{MaxDecodeRows: 8192, MaxPaddedRows: 384, MSPerRow: 0.0385},
			{MaxDecodeRows: 8192, MaxPaddedRows: 8192, MSPerRow: 0.0440},
		},
		ConsecutivePrefillSlopes: []float64{
			0.0205,
			0.0265,
			0.0375,
			0.0465,
		},
		IsolatedPrefillBaseMS:       4.20,
		IsolatedPrefillMSPerRow:     0.0310,
		GreenDecodeMinEffSMs:        16,
		GreenSharedDRAMContention:   0.14,
		GreenPrefillComputeExponent: 0.82,
		GreenSwitchCostMS:           0.05,
		GreenMinReconfigMS:          10.0,
		KVBytesPerToken:             32768,
		NodeKVBandwidthGBps:         24.0,
		NodeKVOverheadMS:            0.15,
		NodeMinReconfigMS:           2000.0,
		FleetKVBandwidthGBps:        12.5,
		FleetKVOverheadMS:           1.20,
		FleetMinReconfigMS:          15000.0,
		WorkerDispatchStaggerMS:     0.15,
		ClientTurnaroundMS:          0.12,
	}
}

// LoadCostModel reads a legacy JSON CostModel from path. It rejects step_fit
// claims; reload the original pdcost artifact with LoadMeasuredCostModel.
func LoadCostModel(path string) (*CostModel, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read cost model: %w", err)
	}
	var m CostModel
	if err := json.Unmarshal(data, &m); err != nil {
		return nil, fmt.Errorf("parse cost model: %w", err)
	}
	if m.Provenance.StepFit != nil {
		return nil, fmt.Errorf("pdsim: step_fit claims require the checked measured-cost-model input path")
	}
	if m.TotalSMs <= 0 || m.MaxStepRows <= 0 || len(m.DecodeCurve) == 0 {
		return nil, fmt.Errorf("invalid cost model in %s: missing required fields", path)
	}
	return &m, nil
}

// SaveCostModel writes m as indented JSON to path. A fitted-step model export
// is a provenance report; LoadCostModel deliberately refuses its step_fit claim.
func SaveCostModel(path string, m *CostModel) error {
	data, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return fmt.Errorf("marshal cost model: %w", err)
	}
	data = append(data, '\n')
	if err := os.WriteFile(path, data, 0o644); err != nil {
		return fmt.Errorf("write cost model: %w", err)
	}
	return nil
}

// Clone returns a deep copy of m.
func (m *CostModel) Clone() *CostModel {
	cp := *m
	if m.Provenance.StepFit != nil {
		provenance := *m.Provenance.StepFit
		provenance.Sources = append([]pdcost.Source(nil), provenance.Sources...)
		cp.Provenance.StepFit = &provenance
	}
	if m.Provenance.StepFitContextTokens != nil {
		context := *m.Provenance.StepFitContextTokens
		cp.Provenance.StepFitContextTokens = &context
	}
	if m.Envelope != nil {
		env := *m.Envelope
		if m.Envelope.Context != nil {
			context := *m.Envelope.Context
			env.Context = &context
		}
		if m.Envelope.TransferBytes != nil {
			r := *m.Envelope.TransferBytes
			env.TransferBytes = &r
		}
		cp.Envelope = &env
	}
	if m.TensorParallel != nil {
		tp := *m.TensorParallel
		cp.TensorParallel = &tp
	}
	cp.Provenance.SourceFiles = append([]string(nil), m.Provenance.SourceFiles...)
	cp.DecodeCurve = append([]DecodeLatencyPoint(nil), m.DecodeCurve...)
	cp.PrefillSlopes = append([]PrefillSlopeEntry(nil), m.PrefillSlopes...)
	cp.ConsecutivePrefillSlopes = append([]float64(nil), m.ConsecutivePrefillSlopes...)
	return &cp
}

// ScaleModel returns a copy of m scaled to represent a larger model by scaling
// compute/weight-read costs by computeScale and KV cache bytes per token by kvScale.
// The copy prices one GPU: a tensor-parallel term measured for m does not
// carry over to another model.
func (m *CostModel) ScaleModel(name string, computeScale, kvScale float64) *CostModel {
	cp := m.Clone()
	cp.TensorParallel = nil
	cp.Provenance.Model = name
	// Scaling creates an estimate for another shape, not a measured fit.
	cp.Provenance.StepFit = nil
	cp.Provenance.StepFitContextTokens = nil
	cp.Envelope = nil
	const fixedLaunchMS = 3.20
	for i := range cp.DecodeCurve {
		weightPart := math.Max(0, cp.DecodeCurve[i].MS-fixedLaunchMS)
		cp.DecodeCurve[i].MS = fixedLaunchMS + weightPart*computeScale
	}
	for i := range cp.PrefillSlopes {
		cp.PrefillSlopes[i].MSPerRow *= computeScale
	}
	for i := range cp.ConsecutivePrefillSlopes {
		cp.ConsecutivePrefillSlopes[i] *= computeScale
	}
	cp.IsolatedPrefillBaseMS = fixedLaunchMS + math.Max(0, cp.IsolatedPrefillBaseMS-fixedLaunchMS)*computeScale
	cp.IsolatedPrefillMSPerRow *= computeScale
	cp.KVBytesPerToken = int(math.Round(float64(cp.KVBytesPerToken) * kvScale))
	return cp
}

// ServeRows rounds n up to the next captured CUDA Graph width used by
// examples/llama-infer/serve_cuda.go (1, 2, 4, 8, 16, 32, then multiples of 32).
func ServeRows(n int) int {
	switch {
	case n <= 1:
		return 1
	case n <= 2:
		return 2
	case n <= 4:
		return 4
	case n <= 8:
		return 8
	case n <= 16:
		return 16
	case n <= 32:
		return 32
	default:
		return ((n + 31) / 32) * 32
	}
}

// PureDecodeMS returns the pure-decode step duration in milliseconds for D
// active decode sequences (P=0) by piecewise-linear interpolation on DecodeCurve.
func (m *CostModel) PureDecodeMS(decodeRows int) float64 {
	if len(m.DecodeCurve) == 0 {
		return 10.0
	}
	if decodeRows <= m.DecodeCurve[0].Batch {
		return m.DecodeCurve[0].MS
	}
	for i := 1; i < len(m.DecodeCurve); i++ {
		lo := m.DecodeCurve[i-1]
		hi := m.DecodeCurve[i]
		if decodeRows <= hi.Batch {
			span := float64(hi.Batch - lo.Batch)
			if span <= 0 {
				return hi.MS
			}
			frac := float64(decodeRows-lo.Batch) / span
			return lo.MS + frac*(hi.MS-lo.MS)
		}
	}
	last := m.DecodeCurve[len(m.DecodeCurve)-1]
	if len(m.DecodeCurve) >= 2 {
		prev := m.DecodeCurve[len(m.DecodeCurve)-2]
		slope := (last.MS - prev.MS) / math.Max(1, float64(last.Batch-prev.Batch))
		return last.MS + slope*float64(decodeRows-last.Batch)
	}
	return last.MS
}

// PrefillSlopeMSPerRow returns the marginal cost in milliseconds per prompt row
// for a mixed step with decodeRows decode sequences and paddedRows = ServeRows(D+P).
func (m *CostModel) PrefillSlopeMSPerRow(decodeRows, paddedRows int) float64 {
	for _, e := range m.PrefillSlopes {
		if decodeRows <= e.MaxDecodeRows && paddedRows <= e.MaxPaddedRows {
			return e.MSPerRow
		}
	}
	if len(m.PrefillSlopes) > 0 {
		return m.PrefillSlopes[len(m.PrefillSlopes)-1].MSPerRow
	}
	return 0.035
}

// StepDurationMS returns the duration in milliseconds of a single-stream step
// executing decodeRows decode tokens and promptRows prefill tokens together.
func (m *CostModel) StepDurationMS(decodeRows, promptRows int) float64 {
	return m.StepDurationWithHistoryMS(decodeRows, promptRows, 1)
}

// StepDurationWithHistoryMS returns the single-stream step duration in
// milliseconds given consecutivePrefillSteps (1 for the first prefill step after
// pure decode, >=2 for consecutive back-to-back mixed prefill steps).
func (m *CostModel) StepDurationWithHistoryMS(decodeRows, promptRows, consecutivePrefillSteps int) float64 {
	ms := m.singleStepMS(decodeRows, promptRows, consecutivePrefillSteps)
	if m.TensorParallel != nil {
		ms = m.TensorParallel.stepMS(ms, decodeRows+promptRows)
	}
	return ms
}

func (m *CostModel) singleStepMS(decodeRows, promptRows, consecutivePrefillSteps int) float64 {
	base := m.PureDecodeMS(decodeRows)
	if promptRows <= 0 {
		return base
	}
	padded := ServeRows(decodeRows + promptRows)
	slope := m.PrefillSlopeMSPerRow(decodeRows, padded)
	if decodeRows <= 4 && consecutivePrefillSteps > 1 && len(m.ConsecutivePrefillSlopes) > 0 {
		idx := consecutivePrefillSteps - 1
		if idx >= len(m.ConsecutivePrefillSlopes) {
			idx = len(m.ConsecutivePrefillSlopes) - 1
		}
		if m.ConsecutivePrefillSlopes[idx] > slope {
			slope = m.ConsecutivePrefillSlopes[idx]
		}
	}
	return base + slope*float64(promptRows)
}

// Predict prices one step composition with m, so a
// continuousbatch.StepPlanner can plan with the simulator's own costs. A
// separate prompt step is priced as a prefill-only composition. The
// prediction is marked extrapolated outside m's Envelope, and everywhere
// when the envelope is owed, so a planner falls back rather than trust
// it. Context length does not change the price.
func (m *CostModel) Predict(c pdcost.Composition) (pdcost.Prediction, error) {
	if c.DecodeRows < 0 || c.PromptRows < 0 || c.ContextTokens < 0 || c.DecodeRows+c.PromptRows == 0 {
		return pdcost.Prediction{}, fmt.Errorf("pdsim: invalid composition %+v", c)
	}
	return pdcost.Prediction{
		StepMS:       m.StepDurationMS(c.DecodeRows, c.PromptRows),
		Extrapolated: m.Envelope == nil || !m.Envelope.Contains(c.DecodeRows, c.PromptRows, c.ContextTokens),
	}, nil
}

// StepDuration returns StepDurationMS as a time.Duration.
func (m *CostModel) StepDuration(decodeRows, promptRows int) time.Duration {
	return DurationFromMS(m.StepDurationMS(decodeRows, promptRows))
}

// DedicatedPrefillDurationMS returns the duration in milliseconds of a pure
// prefill step (no co-scheduled decode rows) on a dedicated prefill GPU.
func (m *CostModel) DedicatedPrefillDurationMS(promptRows int) float64 {
	if promptRows <= 0 {
		return 0
	}
	return m.StepDurationMS(0, promptRows)
}

// GreenContextStepDurationMS returns the concurrent decode step duration and
// prefill step duration (in ms) when the GPU's TotalSMs are partitioned into
// decodeSMs for the decode green context and (TotalSMs - decodeSMs) for the
// prefill green context.
func (m *CostModel) GreenContextStepDurationMS(decodeRows, promptRows, decodeSMs int) (decodeMS, prefillMS float64) {
	if decodeSMs <= 0 || decodeSMs >= m.TotalSMs {
		dur := m.StepDurationMS(decodeRows, promptRows)
		return dur, dur
	}
	prefillSMs := m.TotalSMs - decodeSMs
	baseDecode := m.PureDecodeMS(decodeRows)

	smFactor := 1.0
	minEff := math.Max(8, float64(m.GreenDecodeMinEffSMs))
	if float64(decodeSMs) < minEff {
		smFactor = 1.0 + 0.45*(minEff-float64(decodeSMs))/minEff
	} else {
		extra := (float64(decodeSMs) - minEff) / float64(m.TotalSMs)
		batchPressure := math.Min(1.0, float64(decodeRows)/64.0)
		smFactor = 1.0 - 0.08*extra*batchPressure
	}

	if decodeRows > 0 {
		decodeMS = baseDecode * smFactor
		switch {
		case promptRows > 0 && m.GreenDecodeContentionFactor > 0:
			decodeMS *= m.GreenDecodeContentionFactor
		case promptRows > 0:
			prefillIntensity := math.Min(1.25, float64(promptRows)/300.0)
			decodeMS *= 1.0 + m.GreenSharedDRAMContention*prefillIntensity
		}
	}

	if promptRows > 0 {
		isoPrefill := m.IsolatedPrefillBaseMS + m.IsolatedPrefillMSPerRow*float64(promptRows)
		ratio := float64(m.TotalSMs) / math.Max(8, float64(prefillSMs))
		prefillMS = isoPrefill * math.Pow(ratio, m.GreenPrefillComputeExponent)
		if decodeRows > 0 {
			prefillMS += 1.25 * (float64(decodeRows) / 16.0)
		}
	}
	if m.TensorParallel != nil {
		if decodeRows > 0 {
			decodeMS = m.TensorParallel.stepMS(decodeMS, decodeRows)
		}
		if promptRows > 0 {
			prefillMS = m.TensorParallel.stepMS(prefillMS, promptRows)
		}
	}
	return decodeMS, prefillMS
}

// AlignSMs rounds sms to the nearest valid green-context SM count in
// [SMGranularity, TotalSMs - SMGranularity].
func (m *CostModel) AlignSMs(sms int) int {
	gran := m.SMGranularity
	if gran <= 0 {
		gran = 8
	}
	aligned := ((sms + gran/2) / gran) * gran
	if aligned < gran {
		aligned = gran
	}
	maxSplit := ((m.TotalSMs - gran) / gran) * gran
	if aligned > maxSplit {
		aligned = maxSplit
	}
	return aligned
}

// KVTransferDurationMS returns the time in milliseconds required to move the KV
// cache of tokens prompt tokens from a prefill GPU to a decode GPU at the given
// actuator level. At LevelGPU, prefill and decode share physical device memory
// so the transfer cost is zero.
func (m *CostModel) KVTransferDurationMS(tokens int, level ActuatorLevel) float64 {
	if tokens <= 0 || level == LevelGPU {
		return 0
	}
	bytes := float64(tokens) * float64(m.KVBytesPerToken)
	switch level {
	case LevelNode:
		if math.IsInf(m.NodeKVBandwidthGBps, 1) {
			return 0
		}
		bwBytesPerMS := m.NodeKVBandwidthGBps * 1e6
		if bwBytesPerMS <= 0 {
			return m.NodeKVOverheadMS
		}
		return m.NodeKVOverheadMS + bytes/bwBytesPerMS
	case LevelFleet:
		if math.IsInf(m.FleetKVBandwidthGBps, 1) {
			return 0
		}
		bwBytesPerMS := m.FleetKVBandwidthGBps * 1e6
		if bwBytesPerMS <= 0 {
			return m.FleetKVOverheadMS
		}
		return m.FleetKVOverheadMS + bytes/bwBytesPerMS
	default:
		return 0
	}
}

// ReconfigMinIntervalMS returns the minimum interval in milliseconds between
// controller reconfigurations at the given actuator level.
func (m *CostModel) ReconfigMinIntervalMS(level ActuatorLevel) float64 {
	switch level {
	case LevelGPU:
		return m.GreenMinReconfigMS
	case LevelNode:
		return m.NodeMinReconfigMS
	case LevelFleet:
		return m.FleetMinReconfigMS
	default:
		return m.GreenMinReconfigMS
	}
}

// DurationFromMS converts milliseconds to time.Duration with nanosecond resolution.
func DurationFromMS(ms float64) time.Duration {
	return time.Duration(math.Round(ms * float64(time.Millisecond)))
}
