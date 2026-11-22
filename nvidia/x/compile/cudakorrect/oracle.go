package cudakorrect

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"slices"

	"github.com/tmc/lib/nvidia/x/compile/hotswap"
	"github.com/tmc/lib/nvidia/x/cuda"
)

// Stage identifies which correctness stage produced a [Verdict].
type Stage string

const (
	StageStatic  Stage = "static"
	StageHostEmu Stage = "hostemu"
	StageEquiv   Stage = "equiv"
	StageOracle  Stage = "oracle"
)

// FindingSeverity classifies a [StaticFinding].
type FindingSeverity string

const (
	SeverityError   FindingSeverity = "error"
	SeverityWarning FindingSeverity = "warning"
	SeverityHint    FindingSeverity = "hint"
)

// StaticFinding records one static verification diagnostic from Stage 1.
type StaticFinding struct {
	Checker  string          `json:"checker"`
	Severity FindingSeverity `json:"severity"`
	Code     string          `json:"code,omitempty"`
	Message  string          `json:"message"`
	Location string          `json:"location,omitempty"`
	Proved   bool            `json:"proved,omitempty"`
}

// Counterexample captures a deterministic worst-element failure witness.
// Non-finite float fields encode in JSON as "NaN", "+Inf", or "-Inf".
type Counterexample struct {
	Kind     string  `json:"kind,omitempty"`
	Slice    string  `json:"slice"`
	Index    int     `json:"index"`
	Expected float64 `json:"expected"`
	Actual   float64 `json:"actual"`
	AbsErr   float64 `json:"abs_err"`
	RelErr   float64 `json:"rel_err"`
	Note     string  `json:"note,omitempty"`
}

type counterexampleJSON struct {
	Kind     string    `json:"kind,omitempty"`
	Slice    string    `json:"slice"`
	Index    int       `json:"index"`
	Expected jsonFloat `json:"expected"`
	Actual   jsonFloat `json:"actual"`
	AbsErr   jsonFloat `json:"abs_err"`
	RelErr   jsonFloat `json:"rel_err"`
	Note     string    `json:"note,omitempty"`
}

// MarshalJSON preserves non-finite counterexample evidence using explicit strings.
func (c Counterexample) MarshalJSON() ([]byte, error) {
	return json.Marshal(counterexampleJSON{
		Kind:     c.Kind,
		Slice:    c.Slice,
		Index:    c.Index,
		Expected: jsonFloat(c.Expected),
		Actual:   jsonFloat(c.Actual),
		AbsErr:   jsonFloat(c.AbsErr),
		RelErr:   jsonFloat(c.RelErr),
		Note:     c.Note,
	})
}

// UnmarshalJSON decodes Counterexample including "NaN", "+Inf", and "-Inf".
func (c *Counterexample) UnmarshalJSON(b []byte) error {
	if c == nil {
		return fmt.Errorf("cudakorrect: decode counterexample: nil destination")
	}
	var j counterexampleJSON
	if err := json.Unmarshal(b, &j); err != nil {
		return fmt.Errorf("cudakorrect: decode counterexample: %w", err)
	}
	*c = Counterexample{
		Kind:     j.Kind,
		Slice:    j.Slice,
		Index:    j.Index,
		Expected: float64(j.Expected),
		Actual:   float64(j.Actual),
		AbsErr:   float64(j.AbsErr),
		RelErr:   float64(j.RelErr),
		Note:     j.Note,
	}
	return nil
}

// Verdict is the structured correctness result for one candidate evaluation.
//
// Device timing and throughput are never measured by this harness and are
// always listed in Unmeasured.
type Verdict struct {
	Pass           bool            `json:"pass"`
	Stage          Stage           `json:"stage"`
	Outcome        hotswap.Outcome `json:"outcome"`
	Reason         string          `json:"reason,omitempty"`
	Slices         []SliceResult   `json:"slices,omitempty"`
	Routes         []RouteResult   `json:"routes,omitempty"`
	StaticFindings []StaticFinding `json:"static_findings,omitempty"`
	Counterexample *Counterexample `json:"counterexample,omitempty"`
	FixtureSHA256  string          `json:"fixture_sha256,omitempty"`
	SourceSHA256   string          `json:"source_sha256,omitempty"`
	Unmeasured     []string        `json:"unmeasured"`
}

// Candidate is one kernel submission evaluated by a [Runner] or [Session].
type Candidate struct {
	Name       string          `json:"name"`
	Label      string          `json:"label,omitempty"`
	Entry      string          `json:"entry,omitempty"`
	Source     string          `json:"source"`
	PTX        string          `json:"ptx,omitempty"`
	TileIR     string          `json:"tileir,omitempty"`
	SASS       string          `json:"sass,omitempty"`
	Signature  *cuda.Signature `json:"-"`
	ExtraFiles []BundleFile    `json:"-"`
}

// OracleFunc evaluates a candidate against an external or native GPU oracle
// (Stage 3), such as a [hotswap] service or pinned external fixture runner.
type OracleFunc func(ctx context.Context, candidate Candidate) (Verdict, error)

// DefaultUnmeasured returns the baseline list of quantities not measured by
// this correctness-only harness.
func DefaultUnmeasured() []string {
	return []string{"device timing", "throughput"}
}

func ensureUnmeasured(in []string) []string {
	out := DefaultUnmeasured()
	for _, s := range in {
		if s == "" || slices.Contains(out, s) {
			continue
		}
		out = append(out, s)
	}
	return out
}

// SHA256Hex returns the lowercase hexadecimal SHA-256 digest of data.
func SHA256Hex(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}
