package cudaview

import (
	"encoding/json"
	"html/template"

	"github.com/tmc/lib/nvidia/internal/cudaevidence"

	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
)

// DiffRowType specifies the relationship between baseline and candidate instructions in a diff row.
type DiffRowType string

const (
	DiffRowMatch  DiffRowType = "match"
	DiffRowAdd    DiffRowType = "add"
	DiffRowDelete DiffRowType = "delete"
	DiffRowModify DiffRowType = "modify"
)

// DiffInstruction represents an annotated SASS instruction in the differential viewer.
type DiffInstruction struct {
	Address         uint64             `json:"address,omitempty"`
	Offset          string             `json:"offset,omitempty"`
	Predicate       string             `json:"predicate,omitempty"`
	Opcode          string             `json:"opcode,omitempty"`
	Operands        string             `json:"operands,omitempty"`
	Raw             string             `json:"raw,omitempty"`
	Text            string             `json:"text,omitempty"`
	SourceFile      string             `json:"source_file,omitempty"`
	PTXLine         int                `json:"ptx_line,omitempty"`
	SpillTrace      *SpillTrace        `json:"spill_trace,omitempty"`
	SourceLine      int                `json:"source_line,omitempty"`
	IsLocalMemory   bool               `json:"is_local_memory,omitempty"`
	LocalMemoryType string             `json:"local_memory_type,omitempty"`
	Pressure        string             `json:"pressure,omitempty"`
	PressureTooltip string             `json:"pressure_tooltip,omitempty"`
	LiveGPR         int                `json:"live_gpr,omitempty"`
	LivePred        int                `json:"live_pred,omitempty"`
	LiveUGPR        int                `json:"live_ugpr,omitempty"`
	LiveUPred       int                `json:"live_upred,omitempty"`
	StallPct        float64            `json:"stall_pct,omitempty"`
	StallBreakdown  map[string]float64 `json:"stall_breakdown,omitempty"`
	StallTooltip    string             `json:"stall_tooltip,omitempty"`
	SemanticTag     string             `json:"semantic_tag,omitempty"`
}

// DiffRow represents a single aligned comparison row between baseline and candidate.
type DiffRow struct {
	StallDeltaKnown bool             `json:"stall_delta_known,omitempty"`
	Num             int              `json:"num"`
	Type            DiffRowType      `json:"type"`
	Base            *DiffInstruction `json:"base,omitempty"`
	Candidate       *DiffInstruction `json:"candidate,omitempty"`
	StallDelta      float64          `json:"stall_delta,omitempty"`
	StallReason     string           `json:"stall_reason,omitempty"`
	StallSummary    string           `json:"stall_summary,omitempty"`
	NewSpill        bool             `json:"new_spill,omitempty"`
	HasLocalMemory  bool             `json:"has_local_memory,omitempty"`
}

// DiffSummary contains high-level differential statistics between two captures.
type DiffSummary struct {
	BaseInstructions   int                       `json:"base_instructions"`
	TargetInstructions int                       `json:"target_instructions"`
	InstructionDelta   int                       `json:"instruction_delta"`
	BaseSizeBytes      int                       `json:"base_size_bytes"`
	TargetSizeBytes    int                       `json:"target_size_bytes"`
	TotalSizeDelta     int                       `json:"total_size_delta"`
	BaseBranches       int                       `json:"base_branches"`
	TargetBranches     int                       `json:"target_branches"`
	BranchDelta        int                       `json:"branch_delta"`
	NewSpillSites      int                       `json:"new_spill_sites,omitempty"`
	LocalMemoryAdded   int                       `json:"local_memory_added"`
	LocalMemoryRemoved int                       `json:"local_memory_removed"`
	LocalMemoryDelta   int                       `json:"local_memory_delta"`
	HasDurationMetric  bool                      `json:"has_duration_metric,omitempty"`
	BaseRuntimeUs      float64                   `json:"base_runtime_us,omitempty"`
	TargetRuntimeUs    float64                   `json:"target_runtime_us,omitempty"`
	DurationDeltaUs    float64                   `json:"duration_delta_us,omitempty"`
	Speedup            float64                   `json:"speedup,omitempty"`
	HasSampleMetric    bool                      `json:"has_sample_metric,omitempty"`
	BaseSamples        int64                     `json:"base_samples,omitempty"`
	TargetSamples      int64                     `json:"target_samples,omitempty"`
	SampleDelta        int64                     `json:"sample_delta,omitempty"`
	BaseSampleShare    float64                   `json:"base_sample_share,omitempty"`
	TargetSampleShare  float64                   `json:"target_sample_share,omitempty"`
	ShareShift         float64                   `json:"share_shift,omitempty"`
	SampleShiftSummary string                    `json:"sample_shift_summary,omitempty"`
	Substitutions      []sass.OpcodeSubstitution `json:"substitutions,omitempty"`
	TopStallShifts     []StallShiftSummary       `json:"top_stall_shifts,omitempty"`
}

// StallShiftSummary records the aggregate shift of a PC stall reason across two captures.
type StallShiftSummary struct {
	Reason      string  `json:"reason"`
	BaseCount   int64   `json:"base_count"`
	TargetCount int64   `json:"target_count"`
	Delta       int64   `json:"delta"`
	ShiftPct    float64 `json:"shift_pct"`
	ShiftStr    string  `json:"shift_str"`
}

// DiffViewData is the data model passed to the differential web template and HTTP endpoints.
type DiffViewData struct {
	SampleEvidence    cudaevidence.Panels    `json:"-"`
	BaseLimiter       *limiter.Verdict       `json:"base_limiter,omitempty"`
	TargetLimiter     *limiter.Verdict       `json:"target_limiter,omitempty"`
	LimiterComparison *limiter.Comparison    `json:"limiter_comparison,omitempty"`
	AddedSpills       []SpillDelta           `json:"added_spills"`
	SpillContext      []PipelineTier         `json:"spill_context,omitempty"`
	Title             string                 `json:"title"`
	BaseCapture       string                 `json:"base_capture"`
	TargetCapture     string                 `json:"target_capture"`
	Kernels           []string               `json:"kernels"`
	ActiveKernel      string                 `json:"active_kernel"`
	KernelRows        map[string][]DiffRow   `json:"kernel_rows"`
	ActiveRows        []DiffRow              `json:"active_rows"`
	Summary           DiffSummary            `json:"summary"`
	KernelSummaries   map[string]DiffSummary `json:"kernel_summaries"`
}

// ToJSON serializes DiffViewData to JavaScript-safe JSON for offline viewing.
func (d *DiffViewData) ToJSON() template.JS {
	snapshot := *d
	if _, ok := snapshot.KernelRows[snapshot.ActiveKernel]; ok {
		snapshot.ActiveRows = nil
	}
	b, err := json.Marshal(&snapshot)
	if err != nil {
		return template.JS("{}")
	}
	return template.JS(b)
}

// SpillCounts records local loads and stores at one operation in one build.
type SpillCounts struct {
	STL         int      `json:"stl"`
	LDL         int      `json:"ldl"`
	PTXLines    []int    `json:"ptx_lines,omitempty"`
	SASSLines   []int    `json:"sass_lines,omitempty"`
	SASSOffsets []string `json:"sass_offsets,omitempty"`
}

// SpillDelta groups added local-memory instructions by their retained origin.
// A missing MLIR coordinate indicates an unresolved or ambiguous origin.
type SpillDelta struct {
	Kernel        string      `json:"kernel"`
	SourceFile    string      `json:"source_file,omitempty"`
	SourceLine    int         `json:"source_line,omitempty"`
	RawMLIRLine   int         `json:"raw_mlir_line,omitempty"`
	CleanMLIRLine int         `json:"clean_mlir_line,omitempty"`
	MLIROp        string      `json:"mlir_op,omitempty"`
	Before        SpillCounts `json:"before"`
	After         SpillCounts `json:"after"`
	Added         SpillCounts `json:"added"`
}
