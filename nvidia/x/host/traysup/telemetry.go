package traysup

import (
	"context"
	"fmt"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// RunKindDevloop is the canonical run_kind value for devloop probe cell events.
const RunKindDevloop = "devloop"

// DefaultMaxLogBytes is the default local log ring-buffer byte cap.
const DefaultMaxLogBytes int64 = 4 << 20 // 4 MiB

// RollbackInfo records whether a failed attempt triggered a rollback to the
// last known good generation.
type RollbackInfo struct {
	Attempted bool   `json:"attempted"`
	Restored  int64  `json:"restored,omitempty"`
	Digest    string `json:"digest,omitempty"`
}

// StageTimings records monotonic stage durations in milliseconds anchored to a
// wall-clock RFC3339 timestamp. Missing stages are nil pointers and omitted
// from JSON so an unmeasured stage is never serialized as 0.
type StageTimings struct {
	WallAnchorRFC3339 string `json:"wall_anchor_rfc3339"`
	PullMS            *int64 `json:"pull_ms,omitempty"`
	PatchMS           *int64 `json:"patch_ms,omitempty"`
	StopMS            *int64 `json:"stop_ms,omitempty"`
	StartMS           *int64 `json:"start_ms,omitempty"`
	ReadyMS           *int64 `json:"ready_ms,omitempty"`
	ParityMS          *int64 `json:"parity_ms,omitempty"`
	RollbackMS        *int64 `json:"rollback_ms,omitempty"`
	TotalMS           *int64 `json:"total_ms,omitempty"`
}

// DurationMS converts a monotonic duration to a non-nil millisecond pointer for
// [StageTimings].
func DurationMS(d time.Duration) *int64 {
	ms := d.Milliseconds()
	return &ms
}

// NewStageTimings initializes a [StageTimings] with the current UTC wall anchor.
func NewStageTimings() StageTimings {
	return StageTimings{
		WallAnchorRFC3339: time.Now().UTC().Format(time.RFC3339Nano),
	}
}

// Digests holds the six SHA-256 digests that identify a devloop generation's
// inputs and artifacts.
type Digests struct {
	ProbeSuite       string `json:"probe_suite,omitempty"`
	ReferenceOutputs string `json:"reference_outputs,omitempty"`
	LaunchProfile    string `json:"launch_profile,omitempty"`
	Source           string `json:"source,omitempty"`
	Overlay          string `json:"overlay,omitempty"`
	Binary           string `json:"binary,omitempty"`
}

// Receipt is the single unsampled terminal audit record emitted for every
// control attempt (start, restart, patch, stop, pull, or rejected operation).
// It never contains bearer tokens or exporter credentials.
type Receipt struct {
	Who                 string           `json:"who"`
	Transport           string           `json:"transport"`
	EffectiveTier       Tier             `json:"effective_tier"`
	Op                  string           `json:"op"`
	Result              string           `json:"result"`
	Error               string           `json:"error,omitempty"`
	RunID               string           `json:"run_id"`
	GenerationID        int64            `json:"generation_id"`
	ServingGenerationID int64            `json:"serving_generation_id"`
	Rollback            *RollbackInfo    `json:"rollback,omitempty"`
	CUDAProvenance      *CUDAProvenance  `json:"cuda_provenance,omitempty"`
	CubinVet            *CubinVetReceipt `json:"cubin_vet,omitempty"`
	StageTimings        StageTimings     `json:"stage_timings"`
	Digests             Digests          `json:"digests"`
	TimestampRFC3339    string           `json:"timestamp_rfc3339"`
}

// ProbeCellEvent is an unsampled per-cell probe summary deduplicated by EventID.
type ProbeCellEvent struct {
	EventID           string       `json:"event_id"`
	RunID             string       `json:"run_id"`
	RunKind           string       `json:"run_kind"`
	TestStep          string       `json:"test_step"`
	StartGenerationID int64        `json:"start_generation_id"`
	EndGenerationID   int64        `json:"end_generation_id"`
	ParityOK          bool         `json:"parity_ok"`
	Denominator       float64      `json:"denominator"`
	Eligible          bool         `json:"eligible"`
	IneligibleReason  string       `json:"ineligible_reason,omitempty"`
	Warm              bool         `json:"warm"`
	ProfilerOn        bool         `json:"profiler_on"`
	SampleCount       int          `json:"sample_count"`
	StageTimings      StageTimings `json:"stage_timings"`
	Digests           Digests      `json:"digests"`
	TimestampRFC3339  string       `json:"timestamp_rfc3339"`
}

// FormatTestStep formats a canonical test step identifier such as "g000042-c32-r01".
func FormatTestStep(generationID int64, cell, repeat int) string {
	return fmt.Sprintf("g%06d-c%d-r%02d", generationID, cell, repeat)
}

// FormatEventID returns the canonical deduplication key "<run_id>/<test_step>".
func FormatEventID(runID, testStep string) string {
	return runID + "/" + testStep
}

// EvaluateComparability enforces comparability invariants on e and populates
// RunKind, EventID, Eligible, and IneligibleReason.
//
// A cell is marked ineligible (Eligible=false) if:
//   - StartGenerationID <= 0 or StartGenerationID != EndGenerationID (generation changed mid-cell)
//   - !ParityOK (parity failed)
//   - Denominator <= 0 (denominator missing or zero)
func (e *ProbeCellEvent) EvaluateComparability() {
	if e.RunKind == "" {
		e.RunKind = RunKindDevloop
	}
	if e.EventID == "" && e.RunID != "" && e.TestStep != "" {
		e.EventID = FormatEventID(e.RunID, e.TestStep)
	}
	if e.TimestampRFC3339 == "" {
		e.TimestampRFC3339 = time.Now().UTC().Format(time.RFC3339Nano)
	}
	if e.StageTimings.WallAnchorRFC3339 == "" {
		e.StageTimings.WallAnchorRFC3339 = e.TimestampRFC3339
	}

	var reasons []string
	if e.StartGenerationID <= 0 || e.StartGenerationID != e.EndGenerationID {
		reasons = append(reasons, "generation_changed_mid_cell")
	}
	if !e.ParityOK {
		reasons = append(reasons, "parity_failed")
	}
	if e.Denominator <= 0 {
		reasons = append(reasons, "missing_denominator")
	}
	if len(reasons) > 0 {
		e.Eligible = false
		e.IneligibleReason = strings.Join(reasons, ",")
	} else {
		e.Eligible = true
		e.IneligibleReason = ""
	}
}

// Exporter exports unsampled receipts and probe cell events from the supervisor
// process (supervisor UID, outside the worker UID). Implementations hold any
// collector credentials internally and never expose them to worker environments.
type Exporter interface {
	ExportReceipt(ctx context.Context, r Receipt) error
	ExportProbeCell(ctx context.Context, e ProbeCellEvent) error
}

// LogStats reports local log buffer drop counters.
type LogStats struct {
	BufferedBytes int64 `json:"buffered_bytes"`
	BufferedLines int   `json:"buffered_lines"`
	DroppedSpans  int64 `json:"dropped_spans"`
	DroppedBytes  int64 `json:"dropped_bytes"`
}

// LogBuffer is a bounded local ring buffer for raw worker logs and compiler
// output. Old entries are evicted when MaxBytes is exceeded, incrementing
// DroppedSpans and DroppedBytes.
type LogBuffer struct {
	mu           sync.Mutex
	maxBytes     int64
	curBytes     int64
	lines        []string
	droppedSpans atomic.Int64
	droppedBytes atomic.Int64
}

// NewLogBuffer creates a [LogBuffer] capped at maxBytes.
func NewLogBuffer(maxBytes int64) *LogBuffer {
	if maxBytes <= 0 {
		maxBytes = DefaultMaxLogBytes
	}
	return &LogBuffer{maxBytes: maxBytes}
}

// Append adds line to the buffer, evicting oldest entries if needed to stay
// within the byte cap.
func (b *LogBuffer) Append(line string) {
	b.mu.Lock()
	defer b.mu.Unlock()

	n := int64(len(line))
	if n > b.maxBytes {
		b.droppedSpans.Add(1)
		b.droppedBytes.Add(n)
		return
	}
	for b.curBytes+n > b.maxBytes && len(b.lines) > 0 {
		evicted := b.lines[0]
		b.lines = b.lines[1:]
		b.curBytes -= int64(len(evicted))
		b.droppedSpans.Add(1)
		b.droppedBytes.Add(int64(len(evicted)))
	}
	b.lines = append(b.lines, line)
	b.curBytes += n
}

// Lines returns a copy of the currently buffered lines.
func (b *LogBuffer) Lines() []string {
	b.mu.Lock()
	defer b.mu.Unlock()
	out := make([]string, len(b.lines))
	copy(out, b.lines)
	return out
}

// Stats returns the current buffer usage and drop counters.
func (b *LogBuffer) Stats() LogStats {
	b.mu.Lock()
	bufBytes := b.curBytes
	bufLines := len(b.lines)
	b.mu.Unlock()
	return LogStats{
		BufferedBytes: bufBytes,
		BufferedLines: bufLines,
		DroppedSpans:  b.droppedSpans.Load(),
		DroppedBytes:  b.droppedBytes.Load(),
	}
}
