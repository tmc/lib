package receipt

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"path"
	"reflect"
	"slices"
	"strconv"
	"strings"
)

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
	// EnvObserved is the verifier's own observed env per subject. Verify
	// reports it next to the recorded one and never disagrees on it.
	EnvObserved map[string]*EnvObserved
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
// MinFactor times the worst control's", on the cases matching Cases. It
// is computed and reported on every matching case and is a condition of
// refuted only on the matching cases in refutes.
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

// parityEvidence groups the slice-1 sections of a receipt that grading
// reads.
type parityEvidence struct {
	inputs    *Inputs
	oracles   []Oracle
	agreement string
	controls  []Control
	candidate KernelArtifact
	parity    *Parity
}

// evidence returns the slice-1 sections of r as grading reads them, or nil
// when r has no parity section.
func (r *Receipt) evidence() *parityEvidence {
	if r.Parity == nil {
		return nil
	}
	return &parityEvidence{inputs: r.Inputs, oracles: r.Oracles, agreement: r.OracleAgreement,
		controls: r.Controls, candidate: r.Candidate, parity: r.Parity}
}

func (ev *parityEvidence) primary() *Oracle {
	for i := range ev.oracles {
		if ev.oracles[i].Role == OracleRolePrimary {
			return &ev.oracles[i]
		}
	}
	return nil
}

// recordedCall returns the recorded call of a subject, 1 by default.
func recordedCall(a KernelArtifact) int {
	if a.Process != nil && a.Process.RecordedCall > 0 {
		return a.Process.RecordedCall
	}
	return 1
}

// An outputSource supplies the outputs grading reads: an oracle's outputs
// for a case, and a subject's outputs for a case and call.
type outputSource interface {
	oracle(id, caseID string) (map[string]decoded, error)
	subject(id, caseID string, call int) (map[string]decoded, error)
	// calls returns the calls of subject id on case caseID to grade.
	calls(id, caseID string) []int
}

// A bundleSource reads pinned outputs from a bundle: oracle outputs, the
// recorded call of the candidate and controls, and the candidate's other
// calls by the digests recorded in parity.cases[].calls.
type bundleSource struct {
	ev *parityEvidence
	b  *Bundle
}

func decodeRecords(b *Bundle, recs []TensorRecord) (map[string]decoded, error) {
	out := make(map[string]decoded, len(recs))
	for _, rec := range recs {
		t, err := b.OpenTensor(rec)
		if err != nil {
			return nil, err
		}
		d, err := decodeTensor(t)
		if err != nil {
			return nil, err
		}
		out[rec.Name] = d
	}
	return out, nil
}

func (s *bundleSource) oracle(id, caseID string) (map[string]decoded, error) {
	for _, o := range s.ev.oracles {
		if o.ID == id {
			recs, ok := o.Outputs[caseID]
			if !ok {
				return nil, fmt.Errorf("oracle %s has no outputs for case %s", id, caseID)
			}
			return decodeRecords(s.b, recs)
		}
	}
	return nil, fmt.Errorf("no oracle %q", id)
}

func (s *bundleSource) subjectRecords(id, caseID string) ([]TensorRecord, error) {
	p := s.ev.parity
	var recs []TensorRecord
	var ok bool
	if id == SubjectCandidate {
		recs, ok = p.CandidateOutputs[caseID]
	} else {
		recs, ok = p.ControlOutputs[id][caseID]
	}
	if !ok {
		return nil, fmt.Errorf("no recorded outputs for subject %s case %s", id, caseID)
	}
	return recs, nil
}

func (s *bundleSource) subject(id, caseID string, call int) (map[string]decoded, error) {
	recs, err := s.subjectRecords(id, caseID)
	if err != nil {
		return nil, err
	}
	if call == recordedCall(s.subjectArtifact(id)) {
		return decodeRecords(s.b, recs)
	}
	pc := s.ev.parity.caseByID(caseID)
	if pc == nil || id != SubjectCandidate {
		return nil, fmt.Errorf("no outputs for subject %s case %s call %d", id, caseID, call)
	}
	for _, cr := range pc.Calls {
		if cr.Call != call {
			continue
		}
		other := make([]TensorRecord, len(recs))
		for i, rec := range recs {
			d, ok := cr.Outputs[rec.Name]
			if !ok {
				return nil, fmt.Errorf("case %s call %d: no output %q", caseID, call, rec.Name)
			}
			other[i] = TensorRecord{Name: rec.Name, DType: rec.DType, Shape: rec.Shape, SHA256: d}
		}
		return decodeRecords(s.b, other)
	}
	return nil, fmt.Errorf("case %s: no call %d", caseID, call)
}

func (s *bundleSource) subjectArtifact(id string) KernelArtifact {
	if id == SubjectCandidate {
		return s.ev.candidate
	}
	for _, c := range s.ev.controls {
		if c.ID == id {
			return c.Subject
		}
	}
	return KernelArtifact{}
}

func (s *bundleSource) calls(id, caseID string) []int {
	calls := []int{recordedCall(s.subjectArtifact(id))}
	if id == SubjectCandidate {
		if pc := s.ev.parity.caseByID(caseID); pc != nil {
			for _, cr := range pc.Calls {
				calls = append(calls, cr.Call)
			}
		}
	}
	return calls
}

func (p *Parity) caseByID(id string) *ParityCase {
	for i := range p.Cases {
		if p.Cases[i].ID == id {
			return &p.Cases[i]
		}
	}
	return nil
}

// A gradedCase is the recomputed result for one case.
type gradedCase struct {
	id             string
	verdict        Verdict // candidate, primary oracle, every call
	exact          bool
	metrics        map[string]RegionMetrics
	excluded       map[string]float64
	calls          map[int]Verdict    // candidate calls under the primary
	controls       map[string]Verdict // control -> verdict under the primary
	oracles        map[string]Verdict // cross-check oracle -> candidate verdict
	disagree       []string           // "<subject> under <oracle>" verdicts differing from the primary's
	discriminating bool
	comparative    *ComparativeResult
	controlMetrics map[string]map[string]RegionMetrics // control -> region -> recorded-call metrics
	grader         *caseGrader
}

// A gradedParity is the recomputation of a parity section.
type gradedParity struct {
	cases   []*gradedCase
	verdict ParityVerdict
	reason  string
	counts  ParityCounts
	eMin    map[string]*float64
}

// outputShape resolves the graded output's dims and shape for a case.
func (ev *parityEvidence) outputShape(c *Case) ([]string, []int64, DType, error) {
	name := ev.parity.gradedOutput()
	for _, d := range ev.inputs.Outputs {
		if d.Name != name {
			continue
		}
		shape := make([]int64, len(d.Dims))
		for i, dim := range d.Dims {
			v, ok := c.Dims[dim]
			if !ok {
				return nil, nil, "", fmt.Errorf("case %s: dim %q unresolved", c.ID, dim)
			}
			shape[i] = v
		}
		return d.Dims, shape, d.DType, nil
	}
	return nil, nil, "", fmt.Errorf("no declared output %q", name)
}

// subjectVerdict grades every listed call of subject id on case c under
// one oracle and returns FAIL if any call fails, plus the per-call grades.
func gradeSubject(g *caseGrader, src outputSource, id, caseID, output string, refs *oracleRefs) (Verdict, map[int]caseGrade, error) {
	v := Pass
	grades := make(map[int]caseGrade)
	for _, call := range src.calls(id, caseID) {
		out, err := src.subject(id, caseID, call)
		if err != nil {
			return "", nil, err
		}
		c, ok := out[output]
		if !ok {
			return "", nil, fmt.Errorf("subject %s case %s call %d: no output %q", id, caseID, call, output)
		}
		cg, err := g.grade(c.v, refs)
		if err != nil {
			return "", nil, fmt.Errorf("subject %s call %d: %w", id, call, err)
		}
		grades[call] = cg
		if cg.verdict == Fail {
			v = Fail
		}
	}
	return v, grades, nil
}

// gradeParity recomputes every per-case result, the §5.7 verdict, the
// counts and detection from the outputs src supplies.
func gradeParity(ev *parityEvidence, src outputSource) (*gradedParity, error) {
	return gradeCases(ev, src, nil)
}

// gradeCases is gradeParity restricted to the listed cases, or to every
// parity case when only is nil. Detection runs only on the full set.
func gradeCases(ev *parityEvidence, src outputSource, only []string) (*gradedParity, error) {
	p := ev.parity
	prim := ev.primary()
	if prim == nil {
		return nil, errors.New("no primary oracle")
	}
	output := p.gradedOutput()
	gp := &gradedParity{}
	for i := range ev.inputs.Cases {
		c := &ev.inputs.Cases[i]
		if p.caseByID(c.ID) == nil || (only != nil && !slices.Contains(only, c.ID)) {
			continue
		}
		dims, shape, _, err := ev.outputShape(c)
		if err != nil {
			return nil, err
		}
		primOut, err := src.oracle(prim.ID, c.ID)
		if err != nil {
			return nil, err
		}
		g, err := newCaseGrader(p, c.ID, dims, shape, primOut)
		if err != nil {
			return nil, err
		}
		gc := &gradedCase{id: c.ID, excluded: g.frac, calls: make(map[int]Verdict), controls: make(map[string]Verdict),
			oracles: make(map[string]Verdict), controlMetrics: make(map[string]map[string]RegionMetrics), grader: g}
		primRefs := newOracleRefs(primOut)
		v, grades, err := gradeSubject(g, src, SubjectCandidate, c.ID, output, primRefs)
		if err != nil {
			return nil, err
		}
		gc.verdict = v
		rc := recordedCall(ev.candidate)
		gc.exact = grades[rc].exact
		gc.metrics = grades[rc].metrics
		for call, cg := range grades {
			gc.calls[call] = cg.verdict
		}
		for _, ctl := range ev.controls {
			cv, cgr, err := gradeSubject(g, src, ctl.ID, c.ID, output, primRefs)
			if err != nil {
				return nil, err
			}
			gc.controls[ctl.ID] = cv
			gc.controlMetrics[ctl.ID] = cgr[recordedCall(ctl.Subject)].metrics
		}
		for _, o := range ev.oracles {
			if o.ID == prim.ID {
				continue
			}
			oOut, err := src.oracle(o.ID, c.ID)
			if err != nil {
				return nil, err
			}
			refs := newOracleRefs(oOut)
			ov, _, err := gradeSubject(g, src, SubjectCandidate, c.ID, output, refs)
			if err != nil {
				return nil, fmt.Errorf("oracle %s: %w", o.ID, err)
			}
			gc.oracles[o.ID] = ov
			if ov != gc.verdict {
				gc.disagree = append(gc.disagree, SubjectCandidate+" under "+o.ID)
			}
			for _, ctl := range ev.controls {
				cv, _, err := gradeSubject(g, src, ctl.ID, c.ID, output, refs)
				if err != nil {
					return nil, fmt.Errorf("oracle %s: %w", o.ID, err)
				}
				if cv != gc.controls[ctl.ID] {
					gc.disagree = append(gc.disagree, ctl.ID+" under "+o.ID)
				}
			}
		}
		gc.discriminating = gc.verdict == Fail
		for _, cv := range gc.controls {
			if cv != Pass {
				gc.discriminating = false
			}
		}
		if cmp := p.Comparative; cmp != nil && matchCase(cmp.Cases, c.ID) {
			res, err := comparativeResult(cmp, gc)
			if err != nil {
				return nil, err
			}
			gc.comparative = res
		}
		gp.cases = append(gp.cases, gc)
	}
	gp.verdict, gp.reason = decideParity(p, gp.cases)
	for _, gc := range gp.cases {
		switch {
		case gc.verdict == Fail:
			gp.counts.Fail++
		case gc.exact:
			gp.counts.Exact++
		default:
			gp.counts.PassTolerance++
		}
	}
	if p.Detection != nil && only == nil {
		e, err := detect(ev, src, gp)
		if err != nil {
			return nil, err
		}
		gp.eMin = e
	}
	return gp, nil
}

func metricValue(m RegionMetrics, name string) (float64, error) {
	switch name {
	case MetricMaxAbs:
		return m.MaxAbs, nil
	case MetricMeanAbs:
		return m.MeanAbs, nil
	case MetricMaxTolRatio:
		if m.MaxTolRatio == nil {
			return 0, errors.New("max_tol_ratio is not defined under bit_exact")
		}
		return *m.MaxTolRatio, nil
	}
	return 0, fmt.Errorf("unknown comparative metric %q", name)
}

func comparativeResult(cmp *Comparative, gc *gradedCase) (*ComparativeResult, error) {
	cm, ok := gc.metrics[cmp.Region]
	if !ok {
		return nil, fmt.Errorf("comparative region %q has no metrics", cmp.Region)
	}
	cand, err := metricValue(cm, cmp.Metric)
	if err != nil {
		return nil, err
	}
	worst := 0.0
	for _, m := range gc.controlMetrics {
		v, err := metricValue(m[cmp.Region], cmp.Metric)
		if err != nil {
			return nil, err
		}
		worst = max(worst, v)
	}
	res := &ComparativeResult{Candidate: cand, WorstControl: worst}
	if worst > 0 {
		f := cand / worst
		res.Factor = &f
	}
	return res, nil
}

// comparativeHolds reports whether the candidate's metric is at least
// min_factor times the worst control's: c >= float64(min_factor*w).
func comparativeHolds(cmp *Comparative, r *ComparativeResult) bool {
	return r != nil && r.Candidate >= float64(cmp.MinFactor*r.WorstControl)
}

// decideParity applies §5.7: the first rule that applies decides.
func decideParity(p *Parity, cases []*gradedCase) (ParityVerdict, string) {
	for _, gc := range cases {
		if len(gc.disagree) > 0 {
			return ParityWithheld, WithheldOracleDisagreement
		}
	}
	for _, gc := range cases {
		for _, rg := range p.Regions {
			if rg.Excluded && rg.MaxFraction != nil && gc.excluded[rg.Name] > *rg.MaxFraction {
				return ParityWithheld, WithheldExclusionBound
			}
		}
	}
	anyFail := false
	for _, gc := range cases {
		if gc.verdict == Fail {
			anyFail = true
			if gc.discriminating {
				return ParityFail, ""
			}
		}
	}
	if anyFail {
		return ParityWithheld, WithheldNonDiscriminating
	}
	return ParityPass, ""
}

// detect computes detection.e_min: for each listed case, the least e in
// [0, max_e] at which the control's output, with each element of the
// verdict-carrying regions multiplied by (1+e) and rounded once to the
// output dtype, FAILs under the primary oracle. 64 bisection steps on f64.
func detect(ev *parityEvidence, src outputSource, gp *gradedParity) (map[string]*float64, error) {
	det := ev.parity.Detection
	if det.Plant != PlantUniformRel || det.Search != SearchBisectF64 {
		return nil, fmt.Errorf("detection: unknown plant %q or search %q", det.Plant, det.Search)
	}
	var ctl *Control
	for i := range ev.controls {
		if ev.controls[i].ID == det.On {
			ctl = &ev.controls[i]
		}
	}
	if ctl == nil {
		return nil, fmt.Errorf("detection: no control %q", det.On)
	}
	prim := ev.primary()
	output := ev.parity.gradedOutput()
	out := make(map[string]*float64)
	for _, id := range det.Cases {
		var gc *gradedCase
		for _, x := range gp.cases {
			if x.id == id {
				gc = x
			}
		}
		if gc == nil {
			return nil, fmt.Errorf("detection: case %q is not graded", id)
		}
		c, _ := ev.inputs.caseByID(id)
		_, _, dt, err := ev.outputShape(c)
		if err != nil {
			return nil, err
		}
		subj, err := src.subject(ctl.ID, id, recordedCall(ctl.Subject))
		if err != nil {
			return nil, err
		}
		base := subj[output].v
		primOut, err := src.oracle(prim.ID, id)
		if err != nil {
			return nil, err
		}
		refs := newOracleRefs(primOut)
		g := gc.grader
		planted := make([]bool, len(base))
		for _, name := range g.carries {
			for i, in := range g.in[name] {
				planted[i] = planted[i] || in
			}
		}
		buf := make([]float64, len(base))
		fails := func(e float64) (bool, error) {
			f := 1 + e
			for i, x := range base {
				if !planted[i] {
					buf[i] = x
					continue
				}
				r, err := RoundTo(dt, x*f)
				if err != nil {
					return false, err
				}
				buf[i] = r
			}
			cg, err := g.grade(buf, refs)
			return cg.verdict == Fail, err
		}
		hiFails, err := fails(det.MaxE)
		if err != nil {
			return nil, fmt.Errorf("detection %s: %w", id, err)
		}
		if !hiFails {
			out[id] = nil
			continue
		}
		lo, hi := 0.0, det.MaxE
		if f0, err := fails(0); err != nil {
			return nil, err
		} else if f0 {
			hi = 0
		} else {
			for range 64 {
				mid := lo + (hi-lo)/2
				f, err := fails(mid)
				if err != nil {
					return nil, err
				}
				if f {
					hi = mid
				} else {
					lo = mid
				}
			}
		}
		e := hi
		out[id] = &e
	}
	return out, nil
}

// record writes the recomputed results gp into the parity section: every
// case's verdict, flags, fractions, metrics and per-subject verdicts, the
// counts, the verdict and reason, and detection.e_min. Cases are recorded
// in input order; existing call output digests are kept.
func (p *Parity) record(gp *gradedParity) {
	old := make(map[string]ParityCase)
	for _, pc := range p.Cases {
		old[pc.ID] = pc
	}
	p.Cases = p.Cases[:0]
	for _, gc := range gp.cases {
		pc := ParityCase{ID: gc.id, Verdict: gc.verdict, Discriminating: gc.discriminating, Exact: gc.exact,
			Metrics: gc.metrics, Comparative: gc.comparative}
		if len(gc.excluded) > 0 {
			pc.Excluded = gc.excluded
		}
		if len(gc.controls) > 0 {
			pc.Controls = gc.controls
		}
		if len(gc.oracles) > 0 {
			pc.Oracles = gc.oracles
		}
		for _, cr := range old[gc.id].Calls {
			cr.Verdict = gc.calls[cr.Call]
			pc.Calls = append(pc.Calls, cr)
		}
		p.Cases = append(p.Cases, pc)
	}
	p.Counts = gp.counts
	p.Verdict = gp.verdict
	p.Reason = gp.reason
	if p.Detection != nil {
		p.Detection.EMin = gp.eMin
	}
}

// compareRecorded compares the recorded results of p with the
// recomputation gp, field by field and exactly. Field names are
// parity.cases.<id>.<field>, parity.verdict, parity.reason, parity.counts
// and parity.detection.e_min.<case>.
func compareRecorded(p *Parity, gp *gradedParity) []FieldResult {
	var res []FieldResult
	add := func(field string, agree bool, rec, obs any) {
		res = append(res, FieldResult{Field: field, Agree: agree, Recorded: fmt.Sprint(rec), Observed: fmt.Sprint(obs)})
	}
	seen := make(map[string]bool)
	for _, gc := range gp.cases {
		seen[gc.id] = true
		f := "parity.cases." + gc.id
		pc := p.caseByID(gc.id)
		if pc == nil {
			add(f, false, "absent", "graded")
			continue
		}
		add(f+".verdict", pc.Verdict == gc.verdict, pc.Verdict, gc.verdict)
		add(f+".discriminating", pc.Discriminating == gc.discriminating, pc.Discriminating, gc.discriminating)
		add(f+".exact", pc.Exact == gc.exact, pc.Exact, gc.exact)
		for _, name := range sortedKeys(gc.excluded) {
			add(f+".excluded."+name, pc.Excluded[name] == gc.excluded[name], pc.Excluded[name], gc.excluded[name])
		}
		if len(pc.Excluded) != len(gc.excluded) {
			add(f+".excluded", false, sortedKeys(pc.Excluded), sortedKeys(gc.excluded))
		}
		for _, name := range sortedKeys(gc.metrics) {
			rm, ok := pc.Metrics[name]
			gm := gc.metrics[name]
			if !ok {
				add(f+".metrics."+name, false, "absent", "recomputed")
				continue
			}
			mf := f + ".metrics." + name
			add(mf+".n", rm.N == gm.N, rm.N, gm.N)
			add(mf+".bad", rm.Bad == gm.Bad, rm.Bad, gm.Bad)
			add(mf+".nonfinite", rm.Nonfinite == gm.Nonfinite, rm.Nonfinite, gm.Nonfinite)
			add(mf+".max_abs", sameFloatBits(rm.MaxAbs, gm.MaxAbs), rm.MaxAbs, gm.MaxAbs)
			add(mf+".mean_abs", sameFloatBits(rm.MeanAbs, gm.MeanAbs), rm.MeanAbs, gm.MeanAbs)
			add(mf+".max_tol_ratio", samePtr(rm.MaxTolRatio, gm.MaxTolRatio), fmtPtr(rm.MaxTolRatio), fmtPtr(gm.MaxTolRatio))
		}
		if len(pc.Metrics) != len(gc.metrics) {
			add(f+".metrics", false, sortedKeys(pc.Metrics), sortedKeys(gc.metrics))
		}
		switch {
		case gc.comparative == nil && pc.Comparative == nil:
		case gc.comparative == nil || pc.Comparative == nil:
			add(f+".comparative", false, pc.Comparative != nil, gc.comparative != nil)
		default:
			r, o := pc.Comparative, gc.comparative
			add(f+".comparative", sameFloatBits(r.Candidate, o.Candidate) && sameFloatBits(r.WorstControl, o.WorstControl) && samePtr(r.Factor, o.Factor),
				fmt.Sprintf("%v/%v", r.Candidate, r.WorstControl), fmt.Sprintf("%v/%v", o.Candidate, o.WorstControl))
		}
		for _, cr := range pc.Calls {
			add(fmt.Sprintf("%s.calls[%d].verdict", f, cr.Call), cr.Verdict == gc.calls[cr.Call], cr.Verdict, gc.calls[cr.Call])
		}
		cmpVerdicts(&res, f+".controls", pc.Controls, gc.controls)
		cmpVerdicts(&res, f+".oracles", pc.Oracles, gc.oracles)
	}
	for _, pc := range p.Cases {
		if !seen[pc.ID] {
			add("parity.cases."+pc.ID, false, "recorded", "not an input case")
		}
	}
	add("parity.counts", p.Counts == gp.counts, p.Counts, gp.counts)
	add("parity.verdict", p.Verdict == gp.verdict, p.Verdict, gp.verdict)
	add("parity.reason", p.Reason == gp.reason, p.Reason, gp.reason)
	if p.Detection != nil {
		for _, id := range p.Detection.Cases {
			add("parity.detection.e_min."+id, samePtr(p.Detection.EMin[id], gp.eMin[id]), fmtPtr(p.Detection.EMin[id]), fmtPtr(gp.eMin[id]))
		}
	}
	return res
}

func cmpVerdicts(res *[]FieldResult, field string, rec, obs map[string]Verdict) {
	for _, k := range sortedKeys(obs) {
		*res = append(*res, FieldResult{Field: field + "." + k, Agree: rec[k] == obs[k], Recorded: string(rec[k]), Observed: string(obs[k])})
	}
	for _, k := range sortedKeys(rec) {
		if _, ok := obs[k]; !ok {
			*res = append(*res, FieldResult{Field: field + "." + k, Agree: false, Recorded: string(rec[k]), Observed: "absent"})
		}
	}
}

func sortedKeys[V any](m map[string]V) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	return keys
}

func sameFloatBits(a, b float64) bool { return math.Float64bits(a) == math.Float64bits(b) }

func samePtr(a, b *float64) bool {
	if a == nil || b == nil {
		return a == nil && b == nil
	}
	return sameFloatBits(*a, *b)
}

func fmtPtr(p *float64) string {
	if p == nil {
		return "null"
	}
	return strconv.FormatFloat(*p, 'g', -1, 64)
}

// validate checks the slice-1 sections against SLICE1 §9: oracles, run
// subjects, the tolerance spec, and the recorded results, whose verdicts,
// flags and counts must follow from the recorded numbers.
func (ev *parityEvidence) validate(scope *ClaimScope, claim *Claim) error {
	if ev.inputs == nil {
		return errors.New("parity requires an inputs section")
	}
	if err := ev.inputs.validate(); err != nil {
		return err
	}
	p := ev.parity
	if strings.TrimSpace(p.Device.Name) == "" {
		return errors.New("parity.device.name is empty")
	}
	if err := ev.validateSubjects(scope); err != nil {
		return err
	}
	if err := ev.validateOracles(); err != nil {
		return err
	}
	if err := ev.validateSpec(); err != nil {
		return err
	}
	if err := ev.validateRecorded(); err != nil {
		return err
	}
	if claim != nil {
		if err := ev.validateClaim(claim); err != nil {
			return err
		}
	}
	return nil
}

func (ev *parityEvidence) validateSubjects(scope *ClaimScope) error {
	if err := ev.candidate.validateRun("candidate", ev.candidate.SHA256); err != nil {
		return err
	}
	if err := validateInit("candidate", ev.candidate.Init, ev.inputs.dims()); err != nil {
		return err
	}
	anyRun, anyPort := ev.candidate.isRun(), ev.candidate.Port != nil
	ids := map[string]bool{SubjectCandidate: true}
	for i, c := range ev.controls {
		if strings.TrimSpace(c.ID) == "" || ids[c.ID] {
			return fmt.Errorf("controls[%d]: empty or duplicate id %q", i, c.ID)
		}
		ids[c.ID] = true
		if err := c.Subject.validateRun("controls."+c.ID, c.Subject.SHA256); err != nil {
			return err
		}
		if err := validateInit("controls."+c.ID, c.Subject.Init, ev.inputs.dims()); err != nil {
			return err
		}
		anyRun = anyRun || c.Subject.isRun()
		anyPort = anyPort || c.Subject.Port != nil
	}
	if anyRun {
		if scope == nil {
			return errors.New("claim_scope is required for run subjects")
		}
		if strings.TrimSpace(scope.Statement) == "" {
			return errors.New("claim_scope.statement is empty")
		}
		if scope.Ported != anyPort {
			return fmt.Errorf("claim_scope.ported=%v, but a subject port is %v", scope.Ported, anyPort)
		}
		if ev.candidate.Process != nil && scope.ProcessModel != ev.candidate.Process.Mode {
			return fmt.Errorf("claim_scope.process_model %q, candidate process %q", scope.ProcessModel, ev.candidate.Process.Mode)
		}
	}
	if ev.candidate.isRun() && ev.parity.Verdict == ParityPass {
		return errors.New("parity.verdict PASS is forbidden for a run-only candidate")
	}
	return nil
}

func (ev *parityEvidence) validateOracles() error {
	p := ev.parity
	primaries, authors := 0, 0
	for _, o := range ev.oracles {
		if o.Role == OracleRolePrimary {
			primaries++
		}
	}
	if primaries != 1 {
		return fmt.Errorf("%d primary oracles, want exactly 1", primaries)
	}
	ids := make(map[string]bool)
	output := p.gradedOutput()
	for i, o := range ev.oracles {
		if strings.TrimSpace(o.ID) == "" || ids[o.ID] {
			return fmt.Errorf("oracles[%d]: empty or duplicate id %q", i, o.ID)
		}
		ids[o.ID] = true
		switch o.Role {
		case OracleRolePrimary, OracleRoleCrossCheck:
		default:
			return fmt.Errorf("oracle %s: unknown role %q", o.ID, o.Role)
		}
		switch o.Origin {
		case OriginAuthor:
			authors++
		case OriginChecker:
		default:
			return fmt.Errorf("oracle %s: unknown origin %q", o.ID, o.Origin)
		}
		if !ValidDigest(o.Program.SHA256) || (o.Program.Source != SourceBundle && o.Program.Source != SourceEnvironment) || strings.TrimSpace(o.Program.Entry) == "" {
			return fmt.Errorf("oracle %s: invalid program %+v", o.ID, o.Program)
		}
		if err := validateInit("oracles."+o.ID+".program", o.Program.Init, ev.inputs.dims()); err != nil {
			return err
		}
		if !o.Precision.Valid() {
			return fmt.Errorf("oracle %s: unknown precision %q", o.ID, o.Precision)
		}
		need := []string{output}
		if o.Role == OracleRolePrimary {
			for _, m := range p.Masks {
				need = append(need, m.From)
			}
		}
		switch o.Device {
		case "cpu":
		case "gpu":
			for _, n := range need {
				if b, ok := o.RerunBound[n]; !ok || !isFiniteNonNegative(b.MaxAbs) {
					return fmt.Errorf("oracle %s: device gpu requires a finite rerun_bound for %q", o.ID, n)
				}
			}
		default:
			return fmt.Errorf("oracle %s: unknown device %q", o.ID, o.Device)
		}
		if o.RerunMaskRows < 0 {
			return fmt.Errorf("oracle %s: negative rerun_mask_rows", o.ID)
		}
		for _, c := range ev.inputs.Cases {
			recs, ok := o.Outputs[c.ID]
			if !ok {
				return fmt.Errorf("oracle %s: no outputs for case %s", o.ID, c.ID)
			}
			for _, n := range need {
				if !slices.ContainsFunc(recs, func(r TensorRecord) bool { return r.Name == n && ValidDigest(r.SHA256) }) {
					return fmt.Errorf("oracle %s case %s: no output %q", o.ID, c.ID, n)
				}
			}
		}
		if len(o.Outputs) != len(ev.inputs.Cases) {
			return fmt.Errorf("oracle %s: outputs for %d cases, want %d", o.ID, len(o.Outputs), len(ev.inputs.Cases))
		}
	}
	if len(p.Refutes) > 0 {
		if authors == 0 {
			return errors.New("refutes requires an oracle with origin author")
		}
		if ev.agreement != OracleAgreementAllVerdicts {
			return fmt.Errorf("refutes requires oracle_agreement %q", OracleAgreementAllVerdicts)
		}
	}
	if ev.agreement != "" && ev.agreement != OracleAgreementAllVerdicts {
		return fmt.Errorf("unknown oracle_agreement %q", ev.agreement)
	}
	return nil
}

func (ev *parityEvidence) validateSpec() error {
	p := ev.parity
	c := p.Compare
	switch c.Formula {
	case FormulaBitExact:
		if c.Mode != ToleranceBitExact || c.ATol != nil || c.RTol != nil {
			return errors.New("parity.compare: bit_exact takes mode bit_exact and no atol or rtol")
		}
	case FormulaAllcloseRtolCand, FormulaAllcloseRtolRef:
		if c.Mode != ToleranceAbsRel || c.ATol == nil || c.RTol == nil || !isFiniteNonNegative(*c.ATol) || !isFiniteNonNegative(*c.RTol) {
			return errors.New("parity.compare: allclose formulas take mode abs_rel and finite atol, rtol >= 0")
		}
	default:
		return fmt.Errorf("parity.compare: unknown formula %q", c.Formula)
	}
	if c.NonfiniteCandidate != NonfiniteBad {
		return fmt.Errorf("parity.compare: nonfinite_candidate %q, want %q", c.NonfiniteCandidate, NonfiniteBad)
	}
	if err := validSource("parity.compare", c.Source); err != nil {
		return err
	}
	outputs := make(map[string]TensorDecl)
	for _, d := range ev.inputs.Outputs {
		outputs[d.Name] = d
	}
	checkAgainst := func(field, s string) error {
		name, d := splitAgainst(s)
		if _, ok := outputs[name]; !ok {
			return fmt.Errorf("%s: against %q names no declared output", field, s)
		}
		if d != "" {
			if _, err := RoundTo(d, 0); err != nil {
				return fmt.Errorf("%s: against %q: %w", field, s, err)
			}
		}
		return nil
	}
	if err := checkAgainst("parity.compare", c.Against); err != nil {
		return err
	}
	graded := outputs[p.gradedOutput()]
	masks := make(map[string]bool)
	for _, m := range p.Masks {
		if m.Name == "" || masks[m.Name] || m.Criterion != CriterionLT || math.IsNaN(m.Threshold) || math.IsInf(m.Threshold, 0) || m.From == "" {
			return fmt.Errorf("parity.masks: invalid mask %+v", m)
		}
		for _, b := range m.Broadcast {
			if !slices.Contains(graded.Dims, b) {
				return fmt.Errorf("parity.masks.%s: broadcast %q is not a dim of %s", m.Name, b, graded.Name)
			}
		}
		masks[m.Name] = true
	}
	regions := make(map[string]Region)
	for _, rg := range p.Regions {
		if rg.Name == "" {
			return errors.New("parity.regions: empty name")
		}
		if _, dup := regions[rg.Name]; dup {
			return fmt.Errorf("parity.regions: duplicate %q", rg.Name)
		}
		s := rg.Select
		if !s.All && s.Mask == "" && s.Axis == "" {
			return fmt.Errorf("parity.regions.%s: select sets none of all, mask, axis", rg.Name)
		}
		for _, m := range append(slices.Clone(s.Exclude), s.Mask) {
			if m != "" && !masks[m] {
				return fmt.Errorf("parity.regions.%s: unknown mask %q", rg.Name, m)
			}
		}
		if s.Axis != "" && !slices.Contains(graded.Dims, s.Axis) {
			return fmt.Errorf("parity.regions.%s: unknown axis %q", rg.Name, s.Axis)
		}
		if s.Axis == "" && len(s.ExcludeIndex) > 0 {
			return fmt.Errorf("parity.regions.%s: exclude_index without axis", rg.Name)
		}
		if rg.Excluded {
			if rg.CarriesVerdict {
				return fmt.Errorf("parity.regions.%s: an excluded region cannot carry the verdict", rg.Name)
			}
			if rg.MaxFraction == nil || !(*rg.MaxFraction > 0 && *rg.MaxFraction < 1) {
				return fmt.Errorf("parity.regions.%s: excluded region needs max_fraction in (0, 1)", rg.Name)
			}
		} else if rg.MaxFraction != nil {
			return fmt.Errorf("parity.regions.%s: max_fraction on a region that is not excluded", rg.Name)
		}
		if rg.Against != "" {
			if err := checkAgainst("parity.regions."+rg.Name, rg.Against); err != nil {
				return err
			}
		}
		regions[rg.Name] = rg
	}
	verdictRegions := func(field string, names []string) error {
		if len(names) == 0 {
			return fmt.Errorf("%s: no region carries the verdict", field)
		}
		for _, n := range names {
			rg, ok := regions[n]
			if !ok || rg.Excluded {
				return fmt.Errorf("%s: verdict region %q is not a graded region", field, n)
			}
			if rg.Against != "" {
				return fmt.Errorf("%s: verdict region %q sets against", field, n)
			}
		}
		return nil
	}
	if err := verdictRegions("parity.regions", p.carriesVerdict("")); err != nil {
		return err
	}
	for i, pc := range p.PerCase {
		f := fmt.Sprintf("parity.per_case[%d]", i)
		if len(pc.Cases) == 0 {
			return fmt.Errorf("%s: no case globs", f)
		}
		for _, g := range pc.Cases {
			if _, err := path.Match(g, ""); err != nil {
				return fmt.Errorf("%s: bad glob %q", f, g)
			}
		}
		if err := validSource(f, pc.Source); err != nil {
			return err
		}
		if (pc.ATol != nil && !isFiniteNonNegative(*pc.ATol)) || (pc.RTol != nil && !isFiniteNonNegative(*pc.RTol)) {
			return fmt.Errorf("%s: atol and rtol must be finite and >= 0", f)
		}
		if pc.ATol == nil && pc.RTol == nil && len(pc.CarriesVerdict) == 0 {
			return fmt.Errorf("%s: overrides nothing", f)
		}
		if len(pc.CarriesVerdict) > 0 {
			if pc.Source != OriginChecker {
				return fmt.Errorf("%s: a carries_verdict override is a checker choice and needs source checker", f)
			}
			if err := verdictRegions(f, pc.CarriesVerdict); err != nil {
				return err
			}
		}
	}
	if ev.parity.Discrimination != "" && ev.parity.Discrimination != DiscriminationAll {
		return fmt.Errorf("parity.discrimination: unknown %q", ev.parity.Discrimination)
	}
	if len(ev.controls) > 0 && ev.parity.Discrimination == "" {
		return errors.New("parity.discrimination is required with controls")
	}
	if len(p.Refutes) > 0 && len(ev.controls) == 0 {
		return errors.New("refutes requires at least one control")
	}
	if cmp := p.Comparative; cmp != nil {
		if _, ok := regions[cmp.Region]; !ok || cmp.Of != ComparativeWorst || !isFinitePositive(cmp.MinFactor) || len(cmp.Cases) == 0 {
			return fmt.Errorf("parity.comparative: invalid %+v", *cmp)
		}
		if _, err := metricValue(RegionMetrics{MaxTolRatio: new(float64)}, cmp.Metric); err != nil {
			return fmt.Errorf("parity.comparative: %w", err)
		}
		for _, ctl := range ev.controls {
			if ctl.MustPass == nil || !*ctl.MustPass {
				return fmt.Errorf("parity.comparative requires must_pass true on control %s", ctl.ID)
			}
		}
		// comparative conditions refuted only on the matching cases in
		// refutes (SLICE1 §5.4); other matching cases are reported.
		if !slices.ContainsFunc(ev.inputs.Cases, func(c Case) bool { return matchCase(cmp.Cases, c.ID) }) {
			return fmt.Errorf("parity.comparative.cases %q match no case", cmp.Cases)
		}
	}
	// No control may be the compare's reference: neither an oracle's
	// program nor an oracle's recorded output.
	for _, ctl := range ev.controls {
		for _, o := range ev.oracles {
			if ctl.Subject.SHA256 == o.Program.SHA256 {
				return fmt.Errorf("control %s is oracle %s's program", ctl.ID, o.ID)
			}
			for caseID, recs := range p.ControlOutputs[ctl.ID] {
				for _, cr := range recs {
					for _, or := range o.Outputs[caseID] {
						if cr.SHA256 == or.SHA256 {
							return fmt.Errorf("control %s case %s output is oracle %s's %s", ctl.ID, caseID, o.ID, or.Name)
						}
					}
				}
			}
		}
	}
	if det := p.Detection; det != nil {
		if det.Plant != PlantUniformRel || det.Search != SearchBisectF64 || !isFinitePositive(det.MaxE) || len(det.Cases) == 0 {
			return fmt.Errorf("parity.detection: invalid %+v", *det)
		}
		if !slices.ContainsFunc(ev.controls, func(c Control) bool { return c.ID == det.On }) {
			return fmt.Errorf("parity.detection.on %q is not a control", det.On)
		}
		for _, id := range det.Cases {
			if c, _ := ev.inputs.caseByID(id); c == nil {
				return fmt.Errorf("parity.detection: unknown case %q", id)
			}
			if _, ok := det.EMin[id]; !ok {
				return fmt.Errorf("parity.detection.e_min: no entry for %s", id)
			}
		}
		if len(det.EMin) != len(det.Cases) {
			return errors.New("parity.detection.e_min: entries for cases not listed")
		}
		for id, e := range det.EMin {
			if e != nil && !(isFiniteNonNegative(*e) && *e <= det.MaxE) {
				return fmt.Errorf("parity.detection.e_min.%s: %v out of [0, max_e]", id, *e)
			}
		}
	}
	return nil
}

func validSource(field, s string) error {
	if s != OriginAuthor && s != OriginChecker {
		return fmt.Errorf("%s: source %q, want author or checker", field, s)
	}
	return nil
}

// validateRecorded checks that the recorded per-case results and the
// section verdict follow from the recorded numbers, without reading blobs.
func (ev *parityEvidence) validateRecorded() error {
	p := ev.parity
	if len(p.Cases) != len(ev.inputs.Cases) {
		return fmt.Errorf("parity.cases: %d cases, want one per input case (%d)", len(p.Cases), len(ev.inputs.Cases))
	}
	output := p.gradedOutput()
	var counts ParityCounts
	var cases []*gradedCase
	for i, pc := range p.Cases {
		f := "parity.cases." + pc.ID
		if ev.inputs.Cases[i].ID != pc.ID {
			return fmt.Errorf("parity.cases[%d]: id %q, want %q (input order)", i, pc.ID, ev.inputs.Cases[i].ID)
		}
		if !pc.Verdict.Valid() {
			return fmt.Errorf("%s: invalid verdict %q", f, pc.Verdict)
		}
		recs, ok := p.CandidateOutputs[pc.ID]
		if !ok || !slices.ContainsFunc(recs, func(r TensorRecord) bool { return r.Name == output && ValidDigest(r.SHA256) }) {
			return fmt.Errorf("parity.candidate_outputs: case %s has no %q", pc.ID, output)
		}
		for _, rg := range p.Regions {
			m, ok := pc.Metrics[rg.Name]
			if rg.Excluded {
				if ok {
					return fmt.Errorf("%s.metrics: excluded region %s has metrics", f, rg.Name)
				}
				fr, ok := pc.Excluded[rg.Name]
				if !ok || !(fr >= 0 && fr <= 1) {
					return fmt.Errorf("%s.excluded: no fraction in [0, 1] for %s", f, rg.Name)
				}
				continue
			}
			if !ok {
				return fmt.Errorf("%s.metrics: no metrics for region %s", f, rg.Name)
			}
			if m.N < 0 || m.N > maxExactInt || m.Bad < 0 || m.Bad > m.N || m.Nonfinite < 0 || m.Nonfinite > m.Bad ||
				!isFiniteNonNegative(m.MaxAbs) || !isFiniteNonNegative(m.MeanAbs) || m.MeanAbs > m.MaxAbs {
				return fmt.Errorf("%s.metrics.%s: inconsistent %+v", f, rg.Name, m)
			}
			if (m.MaxTolRatio == nil) != (p.Compare.Formula == FormulaBitExact) || (m.MaxTolRatio != nil && !isFiniteNonNegative(*m.MaxTolRatio)) {
				return fmt.Errorf("%s.metrics.%s: max_tol_ratio must be present and finite unless bit_exact", f, rg.Name)
			}
			if m.MaxTolRatio != nil && m.Bad == m.Nonfinite && *m.MaxTolRatio > 1 {
				return fmt.Errorf("%s.metrics.%s: max_tol_ratio %v > 1 with no finite bad element", f, rg.Name, *m.MaxTolRatio)
			}
		}
		if len(pc.Metrics)+len(pc.Excluded) != len(p.Regions) {
			return fmt.Errorf("%s: metrics or excluded name an unknown region", f)
		}
		// The verdict follows from the verdict-carrying regions and the calls.
		want := Pass
		for _, name := range p.carriesVerdict(pc.ID) {
			if pc.Metrics[name].Bad > 0 {
				want = Fail
			}
		}
		calls := map[int]Verdict{}
		for _, cr := range pc.Calls {
			if cr.Call < 1 || cr.Call == recordedCall(ev.candidate) || (ev.candidate.Process != nil && cr.Call > ev.candidate.Process.Calls) {
				return fmt.Errorf("%s.calls: invalid call %d", f, cr.Call)
			}
			if _, dup := calls[cr.Call]; dup || !cr.Verdict.Valid() {
				return fmt.Errorf("%s.calls: duplicate or invalid call %d", f, cr.Call)
			}
			if d, ok := cr.Outputs[output]; !ok || !ValidDigest(d) {
				return fmt.Errorf("%s.calls[%d]: no output digest for %q", f, cr.Call, output)
			}
			calls[cr.Call] = cr.Verdict
			if cr.Verdict == Fail {
				want = Fail
			}
		}
		if pc.Verdict != want {
			return fmt.Errorf("%s: verdict %s does not follow from its metrics and calls (%s)", f, pc.Verdict, want)
		}
		if pc.Exact {
			for _, name := range p.carriesVerdict(pc.ID) {
				if m := pc.Metrics[name]; m.Bad != 0 || m.MaxAbs != 0 {
					return fmt.Errorf("%s: exact with bad=%d max_abs=%v in %s", f, m.Bad, m.MaxAbs, name)
				}
			}
		}
		// Every control and every cross-check oracle has a verdict.
		disc := pc.Verdict == Fail
		for _, ctl := range ev.controls {
			v, ok := pc.Controls[ctl.ID]
			if !ok || !v.Valid() {
				return fmt.Errorf("%s.controls: no verdict for %s", f, ctl.ID)
			}
			if v != Pass {
				disc = false
			}
			if _, ok := p.ControlOutputs[ctl.ID][pc.ID]; !ok {
				return fmt.Errorf("parity.control_outputs: no outputs for %s case %s", ctl.ID, pc.ID)
			}
		}
		if len(pc.Controls) != len(ev.controls) {
			return fmt.Errorf("%s.controls: verdicts for unknown controls", f)
		}
		if pc.Discriminating != disc {
			return fmt.Errorf("%s: discriminating=%v does not follow from the verdict and control verdicts", f, pc.Discriminating)
		}
		gc := &gradedCase{id: pc.ID, verdict: pc.Verdict, discriminating: disc, excluded: pc.Excluded}
		ncross := 0
		for _, o := range ev.oracles {
			if o.Role != OracleRoleCrossCheck {
				continue
			}
			ncross++
			v, ok := pc.Oracles[o.ID]
			if !ok || !v.Valid() {
				return fmt.Errorf("%s.oracles: no verdict for cross-check oracle %s", f, o.ID)
			}
			if v != pc.Verdict {
				gc.disagree = append(gc.disagree, o.ID)
			}
		}
		if len(pc.Oracles) != ncross {
			return fmt.Errorf("%s.oracles: verdicts for unknown oracles", f)
		}
		if cmp := p.Comparative; cmp != nil && matchCase(cmp.Cases, pc.ID) {
			if pc.Comparative == nil || !isFiniteNonNegative(pc.Comparative.Candidate) || !isFiniteNonNegative(pc.Comparative.WorstControl) {
				return fmt.Errorf("%s: comparative result missing or invalid", f)
			}
			if (pc.Comparative.WorstControl == 0) != (pc.Comparative.Factor == nil) {
				return fmt.Errorf("%s.comparative: factor must be present iff worst_control > 0", f)
			}
		} else if pc.Comparative != nil {
			return fmt.Errorf("%s: comparative result on a case comparative does not cover", f)
		}
		switch {
		case pc.Verdict == Fail:
			counts.Fail++
		case pc.Exact:
			counts.Exact++
		default:
			counts.PassTolerance++
		}
		cases = append(cases, gc)
	}
	if p.Counts != counts {
		return fmt.Errorf("parity.counts %+v does not match the cases %+v", p.Counts, counts)
	}
	v, reason := decideParity(p, cases)
	if p.Verdict != v || p.Reason != reason {
		return fmt.Errorf("parity.verdict %s %s does not follow from the cases (%s %s)", p.Verdict, p.Reason, v, reason)
	}
	// refutes: non-empty iff FAIL, and each is a discriminating FAIL.
	if (len(p.Refutes) > 0) != (p.Verdict == ParityFail) {
		return fmt.Errorf("parity.refutes has %d cases with verdict %s; it must be non-empty exactly when FAIL", len(p.Refutes), p.Verdict)
	}
	for i, id := range p.Refutes {
		pc := p.caseByID(id)
		if pc == nil || pc.Verdict != Fail || !pc.Discriminating {
			return fmt.Errorf("parity.refutes[%d]: %s is not a discriminating FAIL", i, id)
		}
		if slices.Index(p.Refutes, id) != i {
			return fmt.Errorf("parity.refutes: duplicate %s", id)
		}
		if cmp := p.Comparative; cmp != nil && matchCase(cmp.Cases, id) && !comparativeHolds(cmp, pc.Comparative) {
			return fmt.Errorf("parity.refutes: comparative does not hold on %s", id)
		}
	}
	return nil
}

// validateClaim checks the claim's relation against the cases and the
// tolerance sources.
func (ev *parityEvidence) validateClaim(c *Claim) error {
	switch c.Relation {
	case RelationAuthorContract:
		for _, cs := range ev.inputs.Cases {
			if cs.Role == RoleAdversarial {
				return fmt.Errorf("claim.relation author_contract with adversarial case %s", cs.ID)
			}
		}
		if ev.parity.Compare.Source == OriginChecker || slices.ContainsFunc(ev.parity.PerCase, func(pc PerCase) bool { return pc.Source == OriginChecker }) {
			return errors.New("claim.relation author_contract with a checker tolerance")
		}
	case RelationAuthorContractPlusAdversarial:
	default:
		return fmt.Errorf("claim.relation: unknown %q", c.Relation)
	}
	if math.IsNaN(c.Value) || math.IsInf(c.Value, 0) {
		return errors.New("claim.value is not finite")
	}
	return nil
}

// A runSource supplies the fresh outputs of a [ParityRun].
type runSource struct {
	ev  *parityEvidence
	run *ParityRun
}

func decodeTensors(ts []Tensor) (map[string]decoded, error) {
	out := make(map[string]decoded, len(ts))
	for _, t := range ts {
		d, err := decodeTensor(t)
		if err != nil {
			return nil, err
		}
		out[t.Name] = d
	}
	return out, nil
}

func (s *runSource) oracle(id, caseID string) (map[string]decoded, error) {
	ts, ok := s.run.Oracles[id][caseID]
	if !ok {
		return nil, fmt.Errorf("re-run: no outputs for oracle %s case %s", id, caseID)
	}
	return decodeTensors(ts)
}

func (s *runSource) subject(id, caseID string, call int) (map[string]decoded, error) {
	ts, ok := s.run.Subjects[id][caseID][call]
	if !ok {
		return nil, fmt.Errorf("re-run: no outputs for subject %s case %s call %d", id, caseID, call)
	}
	return decodeTensors(ts)
}

func (s *runSource) subjectFields(id string) KernelArtifact {
	if id == SubjectCandidate {
		return s.ev.candidate
	}
	for _, c := range s.ev.controls {
		if c.ID == id {
			return c.Subject
		}
	}
	return KernelArtifact{}
}

func (s *runSource) calls(id, caseID string) []int {
	n := 1
	if p := s.subjectFields(id).Process; p != nil {
		n = p.Calls
	}
	calls := make([]int, n)
	for i := range calls {
		calls[i] = i + 1
	}
	return calls
}

// checkRerun grades the fresh outputs of run on the cases in refutes and
// checks every condition of the refuted status (SLICE1 §7 and §4): the
// driver and ports, each re-run oracle output within its rerun_bound of the
// pinned one and the fresh masks within rerun_mask_rows, every refuted case
// failing in some call under every oracle, every control passing it in
// every call, the comparative statement, and the fresh tie fractions. A
// missing re-run output is an error. Pinned oracle outputs that the bundle
// lacks (a minimal bundle) are not compared; the fresh outputs decide.
func checkRerun(ev *parityEvidence, b *Bundle, run *ParityRun) ([]FieldResult, error) {
	var res []FieldResult
	add := func(field string, agree bool, rec, obs, detail string) {
		res = append(res, FieldResult{Field: field, Agree: agree, Recorded: rec, Observed: obs, Detail: detail})
	}
	p := ev.parity
	subjects := []struct {
		id string
		s  KernelArtifact
	}{{SubjectCandidate, ev.candidate}}
	for _, c := range ev.controls {
		subjects = append(subjects, struct {
			id string
			s  KernelArtifact
		}{c.ID, c.Subject})
	}
	for _, s := range subjects {
		add("subjects."+s.id+".driver", run.Driver == s.s.DriverSHA256, s.s.DriverSHA256, run.Driver, "")
		if s.s.Port != nil {
			add("subjects."+s.id+".port", run.Ports[s.id], "re-applied", fmt.Sprint(run.Ports[s.id]), "")
		}
	}
	prim := ev.primary()
	for _, o := range ev.oracles {
		for _, id := range p.Refutes {
			fresh, ok := run.Oracles[o.ID][id]
			if !ok {
				return nil, fmt.Errorf("re-run: no outputs for oracle %s case %s", o.ID, id)
			}
			for _, rec := range o.Outputs[id] {
				i := slices.IndexFunc(fresh, func(t Tensor) bool { return t.Name == rec.Name })
				if i < 0 {
					return nil, fmt.Errorf("re-run: oracle %s case %s: no output %q", o.ID, id, rec.Name)
				}
				if !b.Has(rec.SHA256) {
					continue
				}
				pinned, err := b.OpenTensor(rec)
				if err != nil {
					return nil, err
				}
				field := fmt.Sprintf("oracles.%s.%s.%s", o.ID, id, rec.Name)
				agree, obs, err := withinBound(pinned, fresh[i], o.RerunBound, o.Device)
				if err != nil {
					return nil, fmt.Errorf("%s: %w", field, err)
				}
				add(field, agree, rec.SHA256, obs, "rerun_bound")
				if o.ID != prim.ID {
					continue
				}
				for _, m := range p.Masks {
					if m.From != rec.Name {
						continue
					}
					n, err := maskDiff(pinned, fresh[i], m.Threshold)
					if err != nil {
						return nil, fmt.Errorf("%s: %w", field, err)
					}
					add(fmt.Sprintf("parity.masks.%s.%s", m.Name, id), n <= o.RerunMaskRows,
						fmt.Sprintf("<= %d rows", o.RerunMaskRows), fmt.Sprintf("%d rows differ", n), "rerun_mask_rows")
				}
			}
		}
	}
	if len(p.Refutes) == 0 {
		// gradeCases reads nil as every case; a section that refutes
		// nothing has nothing to re-grade.
		return res, nil
	}
	gp, err := gradeCases(ev, &runSource{ev: ev, run: run}, p.Refutes)
	if err != nil {
		return nil, err
	}
	for _, gc := range gp.cases {
		failsAll := gc.verdict == Fail
		for _, v := range gc.oracles {
			failsAll = failsAll && v == Fail
		}
		add("parity.refutes."+gc.id, failsAll, string(Fail), verdictsString(gc.verdict, gc.oracles), "candidate, every call, every oracle")
		for _, ctl := range ev.controls {
			v, obs := gc.controls[ctl.ID], "primary "+string(gc.controls[ctl.ID])
			if o := otherOracle(gc.disagree, ctl.ID); o != "" {
				obs += ", FAIL under " + o
			}
			add("parity.controls."+ctl.ID+"."+gc.id, v == Pass && otherOracle(gc.disagree, ctl.ID) == "", string(Pass), obs, "every call, every oracle")
		}
		if cmp := p.Comparative; cmp != nil && matchCase(cmp.Cases, gc.id) {
			obs := "absent"
			if gc.comparative != nil {
				obs = fmt.Sprintf("%v vs %v", gc.comparative.Candidate, gc.comparative.WorstControl)
			}
			add("parity.comparative."+gc.id, comparativeHolds(cmp, gc.comparative), fmt.Sprintf(">= %v x worst control", cmp.MinFactor), obs, "")
		}
		for _, rg := range p.Regions {
			if rg.Excluded && rg.MaxFraction != nil {
				fr := gc.excluded[rg.Name]
				add("parity.cases."+gc.id+".excluded."+rg.Name, fr <= *rg.MaxFraction,
					fmt.Sprintf("<= %v", *rg.MaxFraction), strconv.FormatFloat(fr, 'g', -1, 64), "fresh exclusion bound")
			}
		}
	}
	return res, nil
}

// otherOracle returns the oracle named in a "<subject> under <oracle>"
// disagreement for subject id, or "".
func otherOracle(disagree []string, id string) string {
	for _, d := range disagree {
		if o, ok := strings.CutPrefix(d, id+" under "); ok {
			return o
		}
	}
	return ""
}

func verdictsString(primary Verdict, oracles map[string]Verdict) string {
	s := "primary " + string(primary)
	for _, k := range sortedKeys(oracles) {
		s += ", " + k + " " + string(oracles[k])
	}
	return s
}

// withinBound reports whether a re-run output is within the oracle's
// rerun_bound of the pinned one: elementwise |fresh - pinned| <= max_abs
// for a bounded output, and bitwise equal bytes for an unbounded one (the
// default for CPU oracles).
func withinBound(pinned, fresh Tensor, bounds map[string]RerunBound, device string) (bool, string, error) {
	if pinned.DType != fresh.DType || !slices.Equal(pinned.Shape, fresh.Shape) {
		return false, fmt.Sprintf("%s%v", fresh.DType, fresh.Shape), nil
	}
	b, ok := bounds[pinned.Name]
	if !ok {
		if device == "gpu" {
			return false, "", errors.New("gpu oracle output has no rerun_bound")
		}
		d := DigestBytes(fresh.Data)
		return d == DigestBytes(pinned.Data), d, nil
	}
	pd, err := decodeTensor(pinned)
	if err != nil {
		return false, "", err
	}
	fd, err := decodeTensor(fresh)
	if err != nil {
		return false, "", err
	}
	worst := 0.0
	for i := range pd.v {
		a, c := pd.v[i], fd.v[i]
		if math.IsNaN(a) || math.IsNaN(c) || math.IsInf(a, 0) || math.IsInf(c, 0) {
			if math.Float64bits(a) != math.Float64bits(c) && !(math.IsNaN(a) && math.IsNaN(c)) {
				return false, fmt.Sprintf("non-finite mismatch at element %d", i), nil
			}
			continue
		}
		worst = max(worst, math.Abs(a-c))
	}
	return worst <= b.MaxAbs, fmt.Sprintf("max |diff| %g (bound %g)", worst, b.MaxAbs), nil
}

// maskDiff counts the elements whose mask membership (value < threshold)
// differs between the pinned and fresh margins.
func maskDiff(pinned, fresh Tensor, threshold float64) (int64, error) {
	pd, err := decodeTensor(pinned)
	if err != nil {
		return 0, err
	}
	fd, err := decodeTensor(fresh)
	if err != nil {
		return 0, err
	}
	if len(pd.v) != len(fd.v) {
		return 0, errors.New("margin shapes differ")
	}
	var n int64
	for i := range pd.v {
		if math.IsNaN(pd.v[i]) || math.IsNaN(fd.v[i]) {
			return 0, fmt.Errorf("NaN margin at element %d", i)
		}
		if (pd.v[i] < threshold) != (fd.v[i] < threshold) {
			n++
		}
	}
	return n, nil
}

// GateVersionParity is the device-parity gate version of a parity section.
const GateVersionParity = "2"

// paritySpecDigest is the part of a parity section that decides verdicts:
// everything but the recorded results and detection.e_min.
type paritySpecDigest struct {
	Compare        Compare      `json:"compare"`
	PerCase        []PerCase    `json:"per_case,omitempty"`
	Regions        []Region     `json:"regions"`
	Masks          []Mask       `json:"masks,omitempty"`
	Discrimination string       `json:"discrimination,omitempty"`
	Comparative    *Comparative `json:"comparative,omitempty"`
	Detection      *struct {
		Plant  string   `json:"plant"`
		On     string   `json:"on"`
		Cases  []string `json:"cases"`
		Search string   `json:"search"`
		MaxE   float64  `json:"max_e"`
	} `json:"detection,omitempty"`
}

// gateParams returns the device-parity gate v2 parameters (SLICE1
// §8): JCS digests of the inputs, the oracles and agreement rule, the
// verdict-deciding spec, the subjects (candidate and controls, which carry
// env, process, ports and the driver digest) and the claim scope.
func (ev *parityEvidence) gateParams(scope *ClaimScope) (map[string]string, error) {
	p := ev.parity
	spec := paritySpecDigest{Compare: p.Compare, PerCase: p.PerCase, Regions: p.Regions, Masks: p.Masks,
		Discrimination: p.Discrimination, Comparative: p.Comparative}
	if d := p.Detection; d != nil {
		spec.Detection = &struct {
			Plant  string   `json:"plant"`
			On     string   `json:"on"`
			Cases  []string `json:"cases"`
			Search string   `json:"search"`
			MaxE   float64  `json:"max_e"`
		}{d.Plant, d.On, d.Cases, d.Search, d.MaxE}
	}
	params := map[string]string{"gate_version": GateVersionParity, "grading": GradingF64Unfused}
	for name, v := range map[string]any{
		"inputs": ev.inputs,
		"oracles": struct {
			Oracles   []Oracle `json:"oracles,omitempty"`
			Agreement string   `json:"oracle_agreement,omitempty"`
		}{ev.oracles, ev.agreement},
		"spec": spec,
		"subjects": struct {
			Candidate KernelArtifact `json:"candidate"`
			Controls  []Control      `json:"controls,omitempty"`
		}{withoutObserved(ev.candidate), controlsWithoutObserved(ev.controls)},
		"claim_scope": scope,
	} {
		d, err := DigestJCS(v)
		if err != nil {
			return nil, fmt.Errorf("device-parity gate %s: %w", name, err)
		}
		params[name] = d
	}
	return params, nil
}

// withoutObserved returns a without its observed env, which is outside the
// subjects digest (SLICE1 §20.6).
func withoutObserved(a KernelArtifact) KernelArtifact {
	a.EnvObserved = nil
	return a
}

func controlsWithoutObserved(cs []Control) []Control {
	if cs == nil {
		return nil
	}
	out := make([]Control, len(cs))
	for i, c := range cs {
		c.Subject = withoutObserved(c.Subject)
		out[i] = c
	}
	return out
}

// scanSection walks a section's Go value and reports the first string
// that contains a host path, or integer that exceeds 2^53, naming it by its
// JSON path under name. Raw JSON values (init arguments) are scanned as
// JSON, where an integer is a number token with no fraction or exponent.
func scanSection(name string, v any) error {
	return scanReflect(name, reflect.ValueOf(v))
}

var rawMessageType = reflect.TypeFor[json.RawMessage]()

func scanReflect(at string, v reflect.Value) error {
	if v.Type() == rawMessageType {
		dec := json.NewDecoder(bytes.NewReader(v.Bytes()))
		dec.UseNumber()
		var x any
		if err := dec.Decode(&x); err != nil {
			return fmt.Errorf("%s: %w", at, err)
		}
		return scanJSON(at, x)
	}
	switch v.Kind() {
	case reflect.Pointer, reflect.Interface:
		if v.IsNil() {
			return nil
		}
		return scanReflect(at, v.Elem())
	case reflect.String:
		if m, bad := containsHostPath(v.String()); bad {
			return fmt.Errorf("%s contains host path %q", at, m)
		}
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		if n := v.Int(); n > maxExactInt || n < -maxExactInt {
			return fmt.Errorf("%s: integer %d exceeds 2^53; write it as a decimal string", at, n)
		}
	case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64:
		if v.Uint() > maxExactInt {
			return fmt.Errorf("%s: integer %d exceeds 2^53; write it as a decimal string", at, v.Uint())
		}
	case reflect.Slice, reflect.Array:
		for i := range v.Len() {
			if err := scanReflect(fmt.Sprintf("%s[%d]", at, i), v.Index(i)); err != nil {
				return err
			}
		}
	case reflect.Map:
		keys := v.MapKeys()
		slices.SortFunc(keys, func(a, b reflect.Value) int { return strings.Compare(a.String(), b.String()) })
		for _, k := range keys {
			if m, bad := containsHostPath(k.String()); bad {
				return fmt.Errorf("%s key contains host path %q", at, m)
			}
			if err := scanReflect(at+"."+k.String(), v.MapIndex(k)); err != nil {
				return err
			}
		}
	case reflect.Struct:
		t := v.Type()
		for i := range t.NumField() {
			f := t.Field(i)
			if !f.IsExported() {
				continue
			}
			name, _, _ := strings.Cut(f.Tag.Get("json"), ",")
			if name == "" || f.Anonymous {
				name = ""
			}
			sub := at
			if name != "" {
				sub = at + "." + name
			}
			if err := scanReflect(sub, v.Field(i)); err != nil {
				return err
			}
		}
	}
	return nil
}

func scanJSON(at string, x any) error {
	switch x := x.(type) {
	case string:
		if m, bad := containsHostPath(x); bad {
			return fmt.Errorf("%s contains host path %q", at, m)
		}
	case json.Number:
		s := string(x)
		if !strings.ContainsAny(s, ".eE") {
			if n, err := strconv.ParseInt(strings.TrimPrefix(s, "-"), 10, 64); err != nil || n > maxExactInt {
				return fmt.Errorf("%s: integer %s exceeds 2^53; write it as a decimal string", at, s)
			}
		}
	case []any:
		for i, e := range x {
			if err := scanJSON(fmt.Sprintf("%s[%d]", at, i), e); err != nil {
				return err
			}
		}
	case map[string]any:
		for _, k := range sortedKeys(x) {
			if m, bad := containsHostPath(k); bad {
				return fmt.Errorf("%s key contains host path %q", at, m)
			}
			if err := scanJSON(at+"."+k, x[k]); err != nil {
				return err
			}
		}
	}
	return nil
}
