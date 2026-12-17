package expguard

import (
	"fmt"
	"slices"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/diff"
)

// Verdict strings for independent cudaprof trace coverage and timing gates.
const (
	TraceVerdictPass = "PASS"
	TraceVerdictHold = "HOLD"
)

// MemoryCounterSource names the explicit counter source for memory accounting.
type MemoryCounterSource string

const (
	MemorySourceNVMLProcess  MemoryCounterSource = "nvml_process"
	MemorySourceCgroup       MemoryCounterSource = "cgroup"
	MemorySourceCuMemGetInfo MemoryCounterSource = "cu_mem_get_info"
	MemorySourceProcMemInfo  MemoryCounterSource = "proc_meminfo"
)

// MemoryCounterScope names the address/memory domain covered by a counter.
type MemoryCounterScope string

const (
	MemoryScopeDeviceOnly     MemoryCounterScope = "device_only"
	MemoryScopeHostOnly       MemoryCounterScope = "host_only"
	MemoryScopeHostPlusDevice MemoryCounterScope = "host_plus_device"
)

// ExecutionMode tags the trace execution mode so eager, compiled, and CUDA
// graph-replay runs are never collapsed into one composite score.
type ExecutionMode string

const (
	ExecModeEager       ExecutionMode = "eager"
	ExecModeCompiled    ExecutionMode = "compiled"
	ExecModeGraphReplay ExecutionMode = "graph_replay"
)

// MemoryCounterSpec records one explicitly attributed memory counter reading.
type MemoryCounterSpec struct {
	Source     MemoryCounterSource `json:"source"`
	Scope      MemoryCounterScope  `json:"scope"`
	LowerBound bool                `json:"lower_bound,omitempty"`
	Status     diff.Status         `json:"status,omitempty"`
	Bytes      uint64              `json:"bytes,omitempty"`
	Label      string              `json:"label,omitempty"`
}

// Valid reports whether m names a supported counter source and scope.
func (m MemoryCounterSpec) Valid() bool {
	return validMemoryCounterSource(m.Source) && validMemoryCounterScope(m.Scope)
}

func validMemoryCounterSource(s MemoryCounterSource) bool {
	switch s {
	case MemorySourceNVMLProcess, MemorySourceCgroup, MemorySourceCuMemGetInfo, MemorySourceProcMemInfo:
		return true
	default:
		return false
	}
}

func validMemoryCounterScope(s MemoryCounterScope) bool {
	switch s {
	case MemoryScopeDeviceOnly, MemoryScopeHostOnly, MemoryScopeHostPlusDevice:
		return true
	default:
		return false
	}
}

// TraceVerdictInput holds raw cudaprof/CUPTI trace completeness, serialization,
// execution-mode, and memory-counter evidence for one trace capture.
type TraceVerdictInput struct {
	ExecutionMode          ExecutionMode       `json:"execution_mode,omitempty"`
	GraphReplay            bool                `json:"graph_replay,omitempty"`
	ProfilerStoppedCleanly bool                `json:"profiler_stopped_cleanly"`
	LostRows               int64               `json:"lost_rows"`
	ExpectedActivities     int64               `json:"expected_activities"`
	ObservedActivities     int64               `json:"observed_activities"`
	SerialOverlaps         int64               `json:"serial_overlaps"`
	MemoryCounters         []MemoryCounterSpec `json:"memory_counters,omitempty"`
}

// TraceVerdictReport holds two independent verdicts (CoverageVerdict and
// TimingVerdict) plus explicit, uncollapsed memory-counter and execution-mode
// accounting.
type TraceVerdictReport struct {
	ExecutionMode   ExecutionMode       `json:"execution_mode,omitempty"`
	GraphReplay     bool                `json:"graph_replay,omitempty"`
	CoverageVerdict string              `json:"coverage_verdict"`
	CoverageReasons []string            `json:"coverage_reasons,omitempty"`
	TimingVerdict   string              `json:"timing_verdict"`
	TimingReasons   []string            `json:"timing_reasons,omitempty"`
	MemoryCounters  []MemoryCounterSpec `json:"memory_counters,omitempty"`
	InvalidCounters []string            `json:"invalid_counters,omitempty"`
}

// EvaluateTraceVerdicts evaluates cudaprof trace coverage and timing as two
// strictly independent verdicts without collapsing coverage, timing,
// eager/compiled execution mode, graph replay, or memory counter scopes into a
// single composite score.
//
// CoverageVerdict is PASS iff ProfilerStoppedCleanly && LostRows == 0 &&
// ObservedActivities >= ExpectedActivities (with non-negative counts).
// TimingVerdict is PASS iff CoverageVerdict == PASS && SerialOverlaps == 0.
func EvaluateTraceVerdicts(in TraceVerdictInput) TraceVerdictReport {
	rep := TraceVerdictReport{
		ExecutionMode:   in.ExecutionMode,
		GraphReplay:     in.GraphReplay || in.ExecutionMode == ExecModeGraphReplay,
		CoverageVerdict: TraceVerdictPass,
		TimingVerdict:   TraceVerdictPass,
		MemoryCounters:  slices.Clone(in.MemoryCounters),
	}

	if !in.ProfilerStoppedCleanly {
		rep.CoverageReasons = append(rep.CoverageReasons, "profiler_did_not_stop_cleanly")
	}
	if in.LostRows != 0 {
		rep.CoverageReasons = append(rep.CoverageReasons, fmt.Sprintf("lost_rows=%d", in.LostRows))
	}
	if in.ExpectedActivities < 0 {
		rep.CoverageReasons = append(rep.CoverageReasons, fmt.Sprintf("negative_expected_activities=%d", in.ExpectedActivities))
	}
	if in.ObservedActivities < 0 {
		rep.CoverageReasons = append(rep.CoverageReasons, fmt.Sprintf("negative_observed_activities=%d", in.ObservedActivities))
	} else if in.ObservedActivities < in.ExpectedActivities {
		rep.CoverageReasons = append(rep.CoverageReasons, fmt.Sprintf("observed_activities=%d<expected=%d", in.ObservedActivities, in.ExpectedActivities))
	}
	if len(rep.CoverageReasons) > 0 {
		rep.CoverageVerdict = TraceVerdictHold
	}

	if rep.CoverageVerdict != TraceVerdictPass {
		rep.TimingReasons = append(rep.TimingReasons, "coverage_verdict_hold")
	}
	if in.SerialOverlaps != 0 {
		rep.TimingReasons = append(rep.TimingReasons, fmt.Sprintf("serial_overlaps=%d", in.SerialOverlaps))
	}
	if len(rep.TimingReasons) > 0 {
		rep.TimingVerdict = TraceVerdictHold
	}

	for i, c := range rep.MemoryCounters {
		if !validMemoryCounterSource(c.Source) {
			rep.InvalidCounters = append(rep.InvalidCounters, fmt.Sprintf("counter[%d]: invalid source %q", i, c.Source))
		}
		if !validMemoryCounterScope(c.Scope) {
			rep.InvalidCounters = append(rep.InvalidCounters, fmt.Sprintf("counter[%d]: invalid scope %q", i, c.Scope))
		}
	}
	return rep
}
