package receipt

import "context"

// A ParityRunner re-executes the subjects and oracles of a parity section.
// Runners that do not implement it leave the parity claim at recomputed or
// unverified.
//
// RunParity returns [ErrSkipCheck] when it does not re-run in this mode (for
// example, static verification). A crash, timeout, missing output or runtime
// mismatch is returned as an error and makes Verify fail with ERROR, never a
// FAIL.
type ParityRunner interface {
	RunParity(ctx context.Context, r *Receipt, b *Bundle) (*ParityRun, error)
}

// ParityRun holds fresh outputs: per oracle id, per subject id ("candidate",
// control ids), per case id, per call (1-based), the output tensors as bytes.
// The runner returns them; Verify grades them, never the runner.
type ParityRun struct {
	Device   ParityDevice
	Oracles  map[string]map[string][]Tensor         // oracle -> case -> outputs
	Subjects map[string]map[string]map[int][]Tensor // subject -> case -> call -> outputs
	Ports    map[string]bool                        // subject -> port re-applied and digest matched
	Driver   string                                 // digest of the driver that ran
}

// ParityDevice identifies the device a parity section was measured on.
type ParityDevice struct {
	Name          string `json:"name"`
	DriverVersion string `json:"driver_version,omitempty"`
}

// A ParityVerdict is the verdict of a parity section. Unlike a case
// [Verdict], it can be WITHHELD.
type ParityVerdict string

const (
	ParityPass     ParityVerdict = "PASS"
	ParityFail     ParityVerdict = "FAIL"
	ParityWithheld ParityVerdict = "WITHHELD"
)

// Reasons a parity verdict is WITHHELD, in the order §5.7 tests them.
const (
	WithheldOracleDisagreement = "oracle_disagreement"
	WithheldExclusionBound     = "exclusion_bound"
	WithheldNonDiscriminating  = "non_discriminating"
)

// Compare formulas.
const (
	// FormulaAllcloseRtolCand marks an element bad iff
	// |r - c| > atol + rtol*|c|, the orientation of torch.allclose(ref, sol).
	FormulaAllcloseRtolCand = "allclose_rtol_cand_v1"
	// FormulaAllcloseRtolRef marks an element bad iff |c - r| > atol + rtol*|r|.
	FormulaAllcloseRtolRef = "allclose_rtol_ref_v1"
	// FormulaBitExact marks an element bad iff its bits differ.
	FormulaBitExact = "bit_exact"
)

// Normative names used by a parity section.
const (
	NonfiniteBad      = "bad"
	DiscriminationAll = "all_controls_pass"
	ComparativeWorst  = "worst_control"
	CriterionLT       = "lt"
	PlantUniformRel   = "uniform_rel"
	SearchBisectF64   = "bisect_f64_v1"
	GradingF64Unfused = "f64_unfused_fsum_v1"
	MetricMaxAbs      = "max_abs"
	MetricMeanAbs     = "mean_abs"
	MetricMaxTolRatio = "max_tol_ratio"
	SubjectCandidate  = "candidate"
)

// Parity is the parity section: tolerance spec, recorded per-case results,
// and the section verdict. It is backed by check device-parity at gate
// version 2 and is mutually exclusive with v0's correctness section.
type Parity struct {
	Device           ParityDevice                         `json:"device"`
	Compare          Compare                              `json:"compare"`
	PerCase          []PerCase                            `json:"per_case,omitempty"`
	Masks            []Mask                               `json:"masks,omitempty"`
	Regions          []Region                             `json:"regions"`
	Discrimination   string                               `json:"discrimination,omitempty"`
	Comparative      *Comparative                         `json:"comparative,omitempty"`
	Detection        *Detection                           `json:"detection,omitempty"`
	Cases            []ParityCase                         `json:"cases"`
	Counts           ParityCounts                         `json:"counts"`
	Refutes          []string                             `json:"refutes,omitempty"`
	CandidateOutputs map[string][]TensorRecord            `json:"candidate_outputs"`
	ControlOutputs   map[string]map[string][]TensorRecord `json:"control_outputs,omitempty"`
	Verdict          ParityVerdict                        `json:"verdict"`
	Reason           string                               `json:"reason,omitempty"`
	Detail           string                               `json:"detail,omitempty"`
}

// Compare is the element predicate. Against names an output of the oracle,
// optionally suffixed "@<dtype>" to round that output once to dtype (round
// to nearest even) before comparing.
type Compare struct {
	Mode               ToleranceMode `json:"mode"`
	Formula            string        `json:"formula"`
	Against            string        `json:"against"`
	ATol               *float64      `json:"atol,omitempty"`
	RTol               *float64      `json:"rtol,omitempty"`
	NonfiniteCandidate string        `json:"nonfinite_candidate"`
	Source             string        `json:"source"`
}

// A PerCase entry overrides atol and rtol, or the verdict-carrying regions,
// for the cases matching any of its globs. The first match wins.
type PerCase struct {
	Cases          []string `json:"cases"`
	ATol           *float64 `json:"atol,omitempty"`
	RTol           *float64 `json:"rtol,omitempty"`
	CarriesVerdict []string `json:"carries_verdict,omitempty"`
	Source         string   `json:"source"`
}

// A Mask marks elements whose primary-oracle output From satisfies
// From < Threshold (criterion "lt"; +Inf is never in the mask). Broadcast
// names the output dims From lacks.
type Mask struct {
	Name      string   `json:"name"`
	From      string   `json:"from"`
	Criterion string   `json:"criterion"`
	Threshold float64  `json:"threshold"`
	Broadcast []string `json:"broadcast,omitempty"`
}

// A Region is a named subset of output elements with its own metrics.
type Region struct {
	Name           string       `json:"name"`
	Select         RegionSelect `json:"select"`
	CarriesVerdict bool         `json:"carries_verdict,omitempty"`
	Excluded       bool         `json:"excluded,omitempty"`
	MaxFraction    *float64     `json:"max_fraction,omitempty"`
	Against        string       `json:"against,omitempty"`
}

// RegionSelect selects elements: all of them (All), those in a mask (Mask),
// or those whose index along Axis is not in ExcludeIndex; minus the elements
// of every mask in Exclude.
type RegionSelect struct {
	All          bool     `json:"all,omitempty"`
	Mask         string   `json:"mask,omitempty"`
	Axis         string   `json:"axis,omitempty"`
	ExcludeIndex []int64  `json:"exclude_index,omitempty"`
	Exclude      []string `json:"exclude,omitempty"`
}

// Comparative is the statement "the candidate's Metric on Region is at least
// MinFactor times the worst control's", on the cases matching Cases.
type Comparative struct {
	Metric    string   `json:"metric"`
	Region    string   `json:"region"`
	Of        string   `json:"of"`
	MinFactor float64  `json:"min_factor"`
	Cases     []string `json:"cases"`
}

// Detection records the smallest planted error the gate rejects, measured on
// control On. EMin[case] is nil when no e in [0, MaxE] makes it FAIL.
type Detection struct {
	Plant  string              `json:"plant"`
	On     string              `json:"on"`
	Cases  []string            `json:"cases"`
	Search string              `json:"search"`
	MaxE   float64             `json:"max_e"`
	EMin   map[string]*float64 `json:"e_min"`
}

// A ParityCase is the recorded result for one case.
type ParityCase struct {
	ID             string                   `json:"id"`
	Verdict        Verdict                  `json:"verdict"`
	Discriminating bool                     `json:"discriminating,omitempty"`
	Exact          bool                     `json:"exact"`
	Excluded       map[string]float64       `json:"excluded,omitempty"`
	Metrics        map[string]RegionMetrics `json:"metrics"`
	Comparative    *ComparativeResult       `json:"comparative,omitempty"`
	Calls          []CallResult             `json:"calls,omitempty"`
	Controls       map[string]Verdict       `json:"controls,omitempty"`
	Oracles        map[string]Verdict       `json:"oracles,omitempty"`
}

// RegionMetrics are the metrics of one (case, region). Non-finite element
// differences are bad and counted in Nonfinite; the maxima and mean are
// over the finite ones. MaxTolRatio is absent under bit_exact.
type RegionMetrics struct {
	N           int64    `json:"n"`
	Bad         int64    `json:"bad"`
	Nonfinite   int64    `json:"nonfinite,omitempty"`
	MaxAbs      float64  `json:"max_abs"`
	MaxTolRatio *float64 `json:"max_tol_ratio,omitempty"`
	MeanAbs     float64  `json:"mean_abs"`
}

// ComparativeResult records the comparative statement for one case. Factor
// is absent when the worst control's metric is 0.
type ComparativeResult struct {
	Candidate    float64  `json:"candidate"`
	WorstControl float64  `json:"worst_control"`
	Factor       *float64 `json:"factor,omitempty"`
}

// A CallResult records a candidate call other than the recorded one: its
// verdict and the digest of each output, by output name.
type CallResult struct {
	Call    int               `json:"call"`
	Verdict Verdict           `json:"verdict"`
	Outputs map[string]string `json:"outputs"`
}

// ParityCounts are the three counts the report keeps and never merges.
type ParityCounts struct {
	Exact         int `json:"exact"`
	PassTolerance int `json:"pass_tolerance"`
	Fail          int `json:"fail"`
}
