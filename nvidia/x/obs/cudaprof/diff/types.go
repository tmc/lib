package diff

// Exit codes for the 4-code parity CLI contract.
const (
	ExitOK      = 0 // all fail-closed gates passed (or single-capture unblocked)
	ExitError   = 1 // runtime, I/O, or internal error
	ExitUsage   = 2 // invalid flags or malformed input contract
	ExitBlocked = 4 // fail-closed gate blocked (parity, mem_floor, or telemetry)
)

// DefaultMemFloorGiB and DefaultClockTolerancePct are the default gate thresholds.
const (
	DefaultMemFloorGiB       = 8.0
	DefaultClockTolerancePct = 3.0
)

// Status is the explicit capability-answer status for a measured value or stream.
type Status string

const (
	StatusMeasured    Status = "measured"
	StatusUnmeasured  Status = "unmeasured"
	StatusUnsupported Status = "unsupported"
)

// GateStatus is the disposition of a fail-closed gate.
type GateStatus string

const (
	GatePass        GateStatus = "pass"
	GateFail        GateStatus = "fail"
	GateUnmeasured  GateStatus = "unmeasured"
	GateUnsupported GateStatus = "unsupported"
)

// Snapshot is the pure, self-contained input for one profiled run.
type Snapshot struct {
	Label         string         `json:"label,omitempty"`
	CaptureSHA256 string         `json:"capture_sha256,omitempty"`
	BinarySHA256  string         `json:"binary_sha256,omitempty"`
	PromptSHA256  string         `json:"prompt_sha256,omitempty"`
	GitSHA        string         `json:"git_sha,omitempty"`
	GitDirty      bool           `json:"git_dirty,omitempty"`
	OverrideFlags []string       `json:"override_flags,omitempty"`
	UnifiedMemory bool           `json:"unified_memory,omitempty"`
	MemFloorGiB   *float64       `json:"mem_floor_gib,omitempty"` // nil => 8.0 on UM, 0 on discrete
	ProcessWallMS *float64       `json:"process_wall_ms,omitempty"`
	WholeWallMS   *float64       `json:"whole_wall_ms,omitempty"`
	Parity        *ParityInput   `json:"parity,omitempty"`
	Telemetry     TelemetryInput `json:"telemetry"`
	Memory        MemoryInput    `json:"memory"`
	Phases        []PhaseInput   `json:"phases,omitempty"`
	Ops           []OpInput      `json:"ops,omitempty"`
}

// ParityInput holds hash-bound correctness verification evidence for a snapshot.
type ParityInput struct {
	Status        Status   `json:"status"`
	Passed        bool     `json:"passed"`
	CaptureSHA256 string   `json:"capture_sha256,omitempty"`
	BinarySHA256  string   `json:"binary_sha256,omitempty"`
	PromptSHA256  string   `json:"prompt_sha256,omitempty"`
	MTimeOnly     bool     `json:"mtime_only,omitempty"` // true => rejected in strict hash-bound mode
	TokenAgree    int      `json:"token_agree,omitempty"`
	TokenTotal    int      `json:"token_total,omitempty"`
	FirstDiffPos  int      `json:"first_diff_pos"` // zero-based, -1 if unknown or no difference
	MaxAbsDiff    *float64 `json:"max_abs_diff,omitempty"`
	CosineSim     *float64 `json:"cosine_sim,omitempty"`
	OutsideFrac   *float64 `json:"outside_frac,omitempty"`
	AllFinite     *bool    `json:"all_finite,omitempty"`
	Detail        string   `json:"detail,omitempty"`
	HowToMeasure  string   `json:"how_to_measure,omitempty"`
}

// TelemetryInput holds capture-hygiene and hardware-stability signals.
type TelemetryInput struct {
	Status             Status   `json:"status"`
	CollectorFinalized *bool    `json:"collector_finalized,omitempty"`
	InteriorGaps       int      `json:"interior_gaps,omitempty"`
	SwPowerCapDeltaNS  int64    `json:"sw_power_cap_delta_ns,omitempty"`
	SMClockMHz         *float64 `json:"sm_clock_mhz,omitempty"`
	ClockTolerancePct  float64  `json:"clock_tolerance_pct,omitempty"`
	ObserverDistorted  bool     `json:"observer_distorted,omitempty"`
	ObserverDetail     string   `json:"observer_detail,omitempty"`
	CotenantDetected   bool     `json:"cotenant_detected,omitempty"`
	HowToMeasure       string   `json:"how_to_measure,omitempty"`
}

// MemoryInput holds strictly measured host and device memory facts.
type MemoryInput struct {
	MinMemAvailStatus Status         `json:"min_mem_avail_status"`
	MinMemAvailGiB    float64        `json:"min_mem_avail_gib,omitempty"`
	RssFileStatus     Status         `json:"rss_file_status"`
	RssFileDeltaGiB   float64        `json:"rss_file_delta_gib,omitempty"`
	MajFltStatus      Status         `json:"maj_flt_status"`
	MajFlt            int64          `json:"maj_flt,omitempty"`
	TopAllocsStatus   Status         `json:"top_allocs_status"`
	TopAllocs         []AllocSummary `json:"top_allocs,omitempty"`
	HowToMeasure      string         `json:"how_to_measure,omitempty"`
}

// AllocSummary describes one large measured allocation.
type AllocSummary struct {
	Label  string `json:"label"`
	Bytes  int64  `json:"bytes"`
	Source string `json:"source,omitempty"` // file:line, never truncated
}

// PhaseInput holds measured wall-time decomposition for one phase (Busy+Idle+Memcpy+LaunchTax == Wall).
type PhaseInput struct {
	Name          string  `json:"name"`
	WallMS        float64 `json:"wall_ms"`
	BusyMS        float64 `json:"busy_ms"`
	IdleMS        float64 `json:"idle_ms"`
	MemcpyMS      float64 `json:"memcpy_ms"`
	LaunchTaxMS   float64 `json:"launch_tax_ms"`
	Launches      int     `json:"launches"`
	GraphReplays  int     `json:"graph_replays,omitempty"`
	GraphCoverage float64 `json:"graph_coverage,omitempty"` // 0..1
}

// GEMMShape records matrix dimensions and data type from wire.KindGEMM.
type GEMMShape struct {
	M     int    `json:"m,omitempty"`
	N     int    `json:"n"`
	K     int    `json:"k"`
	DType string `json:"dtype,omitempty"`
}

// SASSProfile summarizes all-SM math pipeline, fastmath, and atomic counts.
type SASSProfile struct {
	Status       Status `json:"status"`
	Arch         string `json:"arch,omitempty"`
	MathPipe     string `json:"math_pipe,omitempty"`
	MMA          int    `json:"mma,omitempty"`
	DP4A         int    `json:"dp4a,omitempty"`
	FFMA         int    `json:"ffma,omitempty"`
	HFMA2        int    `json:"hfma2,omitempty"`
	FastMath     int    `json:"fast_math,omitempty"`
	Atomics      int    `json:"atomics,omitempty"`
	Instructions int    `json:"instructions,omitempty"`
}

// OpInput holds one kernel or NVTX-tagged operation in a snapshot.
type OpInput struct {
	Phase    string      `json:"phase,omitempty"`
	NVTXOp   string      `json:"nvtx_op,omitempty"`
	Kernel   string      `json:"kernel"`
	Source   string      `json:"source,omitempty"` // file:line, never truncated
	GEMM     *GEMMShape  `json:"gemm,omitempty"`
	WallMS   float64     `json:"wall_ms"`
	Launches int         `json:"launches"`
	SASS     SASSProfile `json:"sass"`
}

// Diff is the stateless 1-way, 2-way, or 3-way factual comparison result.
type Diff struct {
	Mode            string           `json:"mode"` // "single", "2way", "3way"
	ExitCode        int              `json:"exit_code"`
	BlockedBy       string           `json:"blocked_by,omitempty"`
	GitSHA          string           `json:"git_sha,omitempty"`
	GitDirty        bool             `json:"git_dirty,omitempty"`
	OverrideFlags   []string         `json:"override_flags,omitempty"`
	Gates           []Gate           `json:"gates"`
	Phases          []PhaseDelta     `json:"phases,omitempty"`
	WorkRelocation  *WorkRelocation  `json:"work_relocation,omitempty"`
	Ops             []OpDelta        `json:"ops,omitempty"`
	UnmatchedOps    []UnmatchedOp    `json:"unmatched_ops,omitempty"`
	Memory          MemorySnapshot   `json:"memory"`
	Counterfactuals []Counterfactual `json:"counterfactuals,omitempty"`
	WithheldCount   int              `json:"withheld_count,omitempty"`
}

// Gate reports the evaluated disposition of one fail-closed gate.
type Gate struct {
	Name         string     `json:"name"` // "parity", "mem_floor", "telemetry"
	Status       GateStatus `json:"status"`
	ValueStatus  Status     `json:"value_status"`
	Reason       string     `json:"reason,omitempty"`
	Detail       string     `json:"detail,omitempty"`
	HowToMeasure string     `json:"how_to_measure,omitempty"`
}

// PhaseDelta reports exact disjoint wall-time decomposition (DeltaWall = DeltaBusy + DeltaIdle + DeltaMemcpy + DeltaLaunchTax).
type PhaseDelta struct {
	Phase              string   `json:"phase"`
	BaseWallMS         float64  `json:"base_wall_ms,omitempty"`
	PrevWallMS         float64  `json:"prev_wall_ms,omitempty"`
	CandWallMS         float64  `json:"cand_wall_ms"`
	DeltaWallMS        float64  `json:"delta_wall_ms"`
	DeltaWallPct       float64  `json:"delta_wall_pct,omitempty"`
	PrevDeltaWallMS    float64  `json:"prev_delta_wall_ms,omitempty"`
	DeltaBusyMS        float64  `json:"delta_busy_ms"`
	DeltaIdleMS        float64  `json:"delta_idle_ms"`
	DeltaMemcpyMS      float64  `json:"delta_memcpy_ms"`
	DeltaLaunchTaxMS   float64  `json:"delta_launch_tax_ms"`
	DeltaLaunches      int      `json:"delta_launches"`
	CandLaunches       int      `json:"cand_launches"`
	CandGraphCoverage  float64  `json:"cand_graph_coverage,omitempty"`
	WholeWallMS        *float64 `json:"whole_wall_ms,omitempty"`
	DeltaWholeWallMS   *float64 `json:"delta_whole_wall_ms,omitempty"`
	ProcessWallMS      *float64 `json:"process_wall_ms,omitempty"`
	DeltaProcessWallMS *float64 `json:"delta_process_wall_ms,omitempty"`
}

// WorkRelocation flags window improvement offset by whole-capture or process wall regression.
type WorkRelocation struct {
	Detected           bool     `json:"detected"`
	WindowDeltaMS      float64  `json:"window_delta_ms"`
	WholeWallDeltaMS   *float64 `json:"whole_wall_delta_ms,omitempty"`
	ProcessWallDeltaMS *float64 `json:"process_wall_delta_ms,omitempty"`
	Detail             string   `json:"detail,omitempty"`
}

// OpDelta compares one aligned operation (Tier-0 NVTX op= or Tier-1 GEMM N,K).
type OpDelta struct {
	MatchTier     string     `json:"match_tier"` // "nvtx", "gemm_nk", "single"
	Key           string     `json:"key"`
	Phase         string     `json:"phase,omitempty"`
	BaseKernel    string     `json:"base_kernel,omitempty"`
	CandKernel    string     `json:"cand_kernel"`
	Source        string     `json:"source,omitempty"` // file:line, never truncated
	BaseWallMS    float64    `json:"base_wall_ms,omitempty"`
	CandWallMS    float64    `json:"cand_wall_ms"`
	DeltaWallMS   float64    `json:"delta_wall_ms"`
	BaseLaunches  int        `json:"base_launches,omitempty"`
	CandLaunches  int        `json:"cand_launches"`
	DeltaLaunches int        `json:"delta_launches"`
	BaseGEMM      *GEMMShape `json:"base_gemm,omitempty"`
	CandGEMM      *GEMMShape `json:"cand_gemm,omitempty"`
	GEMMDiff      string     `json:"gemm_diff,omitempty"`
	SASS          *SASSDelta `json:"sass,omitempty"`
}

// SASSDelta summarizes all-SM math pipeline, fastmath, and atomic differences.
type SASSDelta struct {
	Status        Status `json:"status"`
	BaseArch      string `json:"base_arch,omitempty"`
	CandArch      string `json:"cand_arch,omitempty"`
	BaseMathPipe  string `json:"base_math_pipe,omitempty"`
	CandMathPipe  string `json:"cand_math_pipe,omitempty"`
	MathDowngrade bool   `json:"math_downgrade,omitempty"`
	DeltaMMA      int    `json:"delta_mma,omitempty"`
	DeltaDP4A     int    `json:"delta_dp4a,omitempty"`
	DeltaFFMA     int    `json:"delta_ffma,omitempty"`
	DeltaFastMath int    `json:"delta_fast_math,omitempty"`
	DeltaAtomics  int    `json:"delta_atomics,omitempty"`
}

// UnmatchedOp reports a top unmatched operation with an NVTX tagging hint.
type UnmatchedOp struct {
	Side     string  `json:"side"` // "cand" or "base"
	Phase    string  `json:"phase,omitempty"`
	Kernel   string  `json:"kernel"`
	Source   string  `json:"source,omitempty"`
	WallMS   float64 `json:"wall_ms"`
	Launches int     `json:"launches"`
	NVTXHint string  `json:"nvtx_hint,omitempty"`
}

// MemorySnapshot reports strictly measured memory facts with per-axis status.
type MemorySnapshot struct {
	MinMemAvailStatus Status         `json:"min_mem_avail_status"`
	MinMemAvailGiB    float64        `json:"min_mem_avail_gib,omitempty"`
	MemFloorGiB       float64        `json:"mem_floor_gib,omitempty"`
	RssFileStatus     Status         `json:"rss_file_status"`
	RssFileDeltaGiB   float64        `json:"rss_file_delta_gib,omitempty"`
	MajFltStatus      Status         `json:"maj_flt_status"`
	MajFlt            int64          `json:"maj_flt,omitempty"`
	TopAllocsStatus   Status         `json:"top_allocs_status"`
	TopAllocs         []AllocSummary `json:"top_allocs,omitempty"`
	HowToMeasure      string         `json:"how_to_measure,omitempty"`
}

// Counterfactual states an exact arithmetic upper bound on a wall-time reduction.
type Counterfactual struct {
	ID           string  `json:"id"`
	Phase        string  `json:"phase,omitempty"`
	Kind         string  `json:"kind"` // "launch_tax", "idle_gap", "memcpy", "op_gap", "math_pipe"
	Summary      string  `json:"summary"`
	CeilingMS    float64 `json:"ceiling_ms"` // negative values represent potential reduction
	Disjoint     bool    `json:"disjoint"`
	Source       string  `json:"source,omitempty"` // file:line, never truncated
	VerifyAction string  `json:"verify_action,omitempty"`
}
