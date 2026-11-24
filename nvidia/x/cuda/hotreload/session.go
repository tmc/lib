package hotreload

import (
	"crypto/rand"
	"encoding/hex"
	"fmt"
	"math"
	"slices"
	"sort"
	"strings"
	"sync"
	"time"
)

// Generation status values.
const (
	StatusOK           = "ok"
	StatusCompileError = "compile error"
	StatusSwapFailed   = "swap failed"
	StatusTestFailed   = "test failed"
)

// LaunchConfig describes the CUDA kernel launch geometry and ABI signature
// captured in an instantiated graph node.
type LaunchConfig struct {
	GridDim    [3]uint32 `json:"grid_dim"`
	BlockDim   [3]uint32 `json:"block_dim"`
	SharedMem  uint32    `json:"shared_mem"`
	ParamSizes []uint    `json:"param_sizes,omitempty"`
}

// NeedsRecapture reports whether transitioning from prev to next requires
// recapturing the CUDA graph instead of patching the kernel node in place.
func NeedsRecapture(prev, next LaunchConfig) (bool, string) {
	var reasons []string
	if prev.GridDim != next.GridDim {
		reasons = append(reasons, "grid dim changed")
	}
	if prev.BlockDim != next.BlockDim {
		reasons = append(reasons, "block dim changed")
	}
	if prev.SharedMem != next.SharedMem {
		reasons = append(reasons, "shared memory changed")
	}
	if !slices.Equal(prev.ParamSizes, next.ParamSizes) {
		reasons = append(reasons, "signature changed")
	}
	if len(reasons) == 0 {
		return false, ""
	}
	return true, strings.Join(reasons, ", ")
}

// StageTimings holds monotonic durations in nanoseconds for each reload stage.
// Pointer fields ensure unexecuted stages are omitted from JSON rather than
// serialized as zero.
type StageTimings struct {
	CompileNS *int64 `json:"compile_ns,omitempty"`
	PatchNS   *int64 `json:"patch_ns,omitempty"`
	ParityNS  *int64 `json:"parity_ns,omitempty"`
	BenchNS   *int64 `json:"bench_ns,omitempty"`
	PanesNS   *int64 `json:"panes_ns,omitempty"`
	PublishNS *int64 `json:"publish_ns,omitempty"`
}

// DurationPtr returns a pointer to d in nanoseconds for use in [StageTimings].
func DurationPtr(d time.Duration) *int64 {
	ns := d.Nanoseconds()
	return &ns
}

// Float64Ptr returns a pointer to v for optional numeric fields on [Generation].
func Float64Ptr(v float64) *float64 {
	return &v
}

// RollbackRecord records a failed attempt and the previously serving generation
// that remained or was restored on the GPU.
type RollbackRecord struct {
	Attempted int    `json:"attempted"`
	Restored  int    `json:"restored"`
	Digest    string `json:"digest"`
	Reason    string `json:"reason,omitempty"`
}

// Generation records one edit attempt in a hot-reload [Session].
type Generation struct {
	ID               int             `json:"generation_id"`
	Digest           string          `json:"digest"`
	WallAnchor       string          `json:"wall_anchor"`
	Status           string          `json:"status"`
	Swap             string          `json:"swap"`
	Launch           *LaunchConfig   `json:"launch,omitempty"`
	ParityPassed     bool            `json:"parity_passed"`
	MaxErr           *float64        `json:"max_err,omitempty"`
	P50US            *float64        `json:"p50_us,omitempty"`
	P95US            *float64        `json:"p95_us,omitempty"`
	GBs              *float64        `json:"gbs,omitempty"`
	Regs             int             `json:"regs,omitempty"`
	Timings          StageTimings    `json:"timings"`
	Rollback         *RollbackRecord `json:"rollback,omitempty"`
	Eligible         bool            `json:"eligible"`
	IneligibleReason string          `json:"ineligible_reason,omitempty"`
	Err              string          `json:"err,omitempty"`
}

// Delta compares an eligible generation's performance against the previous
// eligible generation.
type Delta struct {
	Against int     `json:"against"`
	P50Pct  float64 `json:"p50_pct"`
	GBsPct  float64 `json:"gbs_pct"`
}

// Pane is one rendered view of the kernel (source, Go host code, Tile IR, PTX,
// or SASS) along with its line-level diff against the previous generation.
type Pane struct {
	Name  string `json:"name"`
	Text  string `json:"text"`
	Diff  string `json:"diff,omitempty"`
	Bytes int    `json:"bytes"`
	Note  string `json:"note,omitempty"`
}

// Snapshot is the complete, immutable state pushed to [LiveView] subscribers.
type Snapshot struct {
	RunID               string       `json:"run_id"`
	ServingGenerationID int          `json:"serving_generation_id"`
	Current             *Generation  `json:"current,omitempty"`
	Delta               *Delta       `json:"delta,omitempty"`
	History             []Generation `json:"history"`
	LastError           string       `json:"last_error,omitempty"`
	Panes               []Pane       `json:"panes,omitempty"`
	Device              string       `json:"device,omitempty"`
	Elems               int          `json:"elems,omitempty"`
	HasOverview         bool         `json:"has_overview,omitempty"`
	HasCompare          bool         `json:"has_compare,omitempty"`
}

// Session manages the monotonic generation state machine for one hot-reload run.
type Session struct {
	mu            sync.Mutex
	runID         string
	device        string
	elems         int
	nextID        int
	servingID     int
	servingDigest string
	history       []Generation
	lastError     string
	prevPanes     map[string]Pane
	panes         []Pane
}

// NewSession creates a Session with a fresh random immutable RunID.
func NewSession(device string, elems int) *Session {
	var b [8]byte
	_, _ = rand.Read(b[:])
	return NewSessionWithRunID(hex.EncodeToString(b[:]), device, elems)
}

// NewSessionWithRunID creates a Session with an explicit immutable RunID.
func NewSessionWithRunID(runID, device string, elems int) *Session {
	return &Session{
		runID:     runID,
		device:    device,
		elems:     elems,
		prevPanes: make(map[string]Pane),
	}
}

// RunID returns the immutable session identifier.
func (s *Session) RunID() string {
	return s.runID
}

// ServingGenerationID returns the currently serving generation ID, or 0 if no
// generation has passed the parity gate yet.
func (s *Session) ServingGenerationID() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.servingID
}

// BeginAttempt allocates the next strictly monotonic positive GenerationID and
// stamps WallAnchor with the current UTC RFC3339Nano timestamp.
func (s *Session) BeginAttempt(digest string) Generation {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.nextID++
	return Generation{
		ID:         s.nextID,
		Digest:     digest,
		WallAnchor: time.Now().UTC().Format(time.RFC3339Nano),
	}
}

// Record finalizes generation g, enforces the parity gate before promoting
// ServingGenerationID, attaches rollback metadata on failure, computes pane
// diffs and performance delta, and returns the updated Snapshot.
func (s *Session) Record(g Generation, panes []Pane) Snapshot {
	s.mu.Lock()
	defer s.mu.Unlock()

	if g.ID <= 0 {
		s.nextID++
		g.ID = s.nextID
	} else if g.ID > s.nextID {
		s.nextID = g.ID
	}
	if g.WallAnchor == "" {
		g.WallAnchor = time.Now().UTC().Format(time.RFC3339Nano)
	}

	// Parity gate: only promote ServingGenerationID when both status is OK and
	// parity passed.
	if g.Status == StatusOK && g.ParityPassed {
		s.servingID = g.ID
		s.servingDigest = g.Digest
		s.lastError = ""
		if g.IneligibleReason == "" {
			if g.P50US != nil && *g.P50US > 0 && g.GBs != nil && *g.GBs > 0 {
				g.Eligible = true
			} else {
				g.Eligible = false
				g.IneligibleReason = "benchmark metrics unavailable"
			}
		}
	} else {
		g.Eligible = false
		if g.IneligibleReason == "" {
			switch {
			case g.Status != StatusOK:
				g.IneligibleReason = g.Status
			case !g.ParityPassed:
				g.IneligibleReason = "parity gate failed"
			}
		}
		if g.Err != "" {
			s.lastError = fmt.Sprintf("gen %d: %s", g.ID, g.Err)
		} else if g.Status != "" {
			s.lastError = fmt.Sprintf("gen %d: %s", g.ID, g.Status)
		}
		if s.servingID > 0 && g.Rollback == nil {
			g.Rollback = &RollbackRecord{
				Attempted: g.ID,
				Restored:  s.servingID,
				Digest:    s.servingDigest,
				Reason:    g.Err,
			}
		}
	}

	rendered := make([]Pane, len(panes))
	nextPrev := make(map[string]Pane, len(panes))
	for i, p := range panes {
		p.Bytes = len(p.Text)
		if p.Diff == "" {
			if prev, ok := s.prevPanes[p.Name]; ok {
				p.Diff = ComputeLineDiff(prev.Text, p.Text)
			} else if p.Text != "" {
				p.Diff = ComputeLineDiff("", p.Text)
			}
		}
		rendered[i] = p
		nextPrev[p.Name] = p
	}
	if len(panes) > 0 {
		s.prevPanes = nextPrev
		s.panes = rendered
	}

	s.history = append(s.history, g)
	return s.snapshotLocked()
}

// Snapshot returns a copy of the current session state.
func (s *Session) Snapshot() Snapshot {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.snapshotLocked()
}

func (s *Session) snapshotLocked() Snapshot {
	hist := slices.Clone(s.history)
	panes := slices.Clone(s.panes)
	snap := Snapshot{
		RunID:               s.runID,
		ServingGenerationID: s.servingID,
		History:             hist,
		LastError:           s.lastError,
		Panes:               panes,
		Device:              s.device,
		Elems:               s.elems,
	}
	if len(hist) > 0 {
		cur := hist[len(hist)-1]
		snap.Current = &cur
		snap.Delta = ComputeDelta(hist, cur)
	}
	return snap
}

// ComputeDelta compares cur against the most recent earlier eligible generation
// in hist. It returns nil if cur is ineligible or no prior eligible generation
// exists.
func ComputeDelta(hist []Generation, cur Generation) *Delta {
	if !cur.Eligible || cur.P50US == nil || cur.GBs == nil || *cur.P50US <= 0 || *cur.GBs <= 0 {
		return nil
	}
	for i := len(hist) - 1; i >= 0; i-- {
		p := hist[i]
		if p.ID >= cur.ID || !p.Eligible || p.P50US == nil || p.GBs == nil || *p.P50US <= 0 || *p.GBs <= 0 {
			continue
		}
		return &Delta{
			Against: p.ID,
			P50Pct:  100 * (*cur.P50US - *p.P50US) / *p.P50US,
			GBsPct:  100 * (*cur.GBs - *p.GBs) / *p.GBs,
		}
	}
	return nil
}

// Percentile returns the p-th percentile (0..100) of d by nearest rank.
func Percentile(d []time.Duration, p float64) time.Duration {
	if len(d) == 0 {
		return 0
	}
	s := slices.Clone(d)
	sort.Slice(s, func(i, j int) bool { return s[i] < s[j] })
	i := int(math.Ceil(p/100*float64(len(s)))) - 1
	return s[max(0, min(i, len(s)-1))]
}

// MaxDiffLines bounds the quadratic LCS diff computed by [ComputeLineDiff].
const MaxDiffLines = 4000

// ComputeLineDiff returns a unified-style line diff of a and b where each line
// is prefixed with "  ", "- ", or "+ ". It returns "" when a and b are equal.
func ComputeLineDiff(a, b string) string {
	if a == b {
		return ""
	}
	x, y := splitLines(a), splitLines(b)
	if len(x) > MaxDiffLines || len(y) > MaxDiffLines {
		return fmt.Sprintf("(diff skipped: %d and %d lines)\n", len(x), len(y))
	}
	lcs := make([][]int, len(x)+1)
	for i := range lcs {
		lcs[i] = make([]int, len(y)+1)
	}
	for i := len(x) - 1; i >= 0; i-- {
		for j := len(y) - 1; j >= 0; j-- {
			if x[i] == y[j] {
				lcs[i][j] = lcs[i+1][j+1] + 1
			} else {
				lcs[i][j] = max(lcs[i+1][j], lcs[i][j+1])
			}
		}
	}
	var sb strings.Builder
	i, j := 0, 0
	for i < len(x) || j < len(y) {
		switch {
		case i < len(x) && j < len(y) && x[i] == y[j]:
			sb.WriteString("  " + x[i] + "\n")
			i, j = i+1, j+1
		case i < len(x) && (j == len(y) || lcs[i+1][j] >= lcs[i][j+1]):
			sb.WriteString("- " + x[i] + "\n")
			i++
		default:
			sb.WriteString("+ " + y[j] + "\n")
			j++
		}
	}
	return sb.String()
}

func splitLines(s string) []string {
	s = strings.TrimSuffix(s, "\n")
	if s == "" {
		return nil
	}
	return strings.Split(s, "\n")
}
