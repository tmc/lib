package receipt

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"strconv"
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

// parityEvidence groups the slice-1 sections of a receipt that grading
// reads.
type parityEvidence struct {
	inputs    *Inputs
	oracles   []Oracle
	agreement string
	controls  []evControl
	candidate runSubject
	parity    *Parity
}

// A runSubject is the digest and run fields of a subject.
type runSubject struct {
	sha256 string
	RunFields
}

// An evControl is a control as grading sees it.
type evControl struct {
	ID       string
	Subject  runSubject
	MustPass *bool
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
func recordedCall(a runSubject) int {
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

func (s *bundleSource) subjectArtifact(id string) runSubject {
	if id == SubjectCandidate {
		return s.ev.candidate
	}
	for _, c := range s.ev.controls {
		if c.ID == id {
			return c.Subject
		}
	}
	return runSubject{}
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
	p := ev.parity
	prim := ev.primary()
	if prim == nil {
		return nil, errors.New("no primary oracle")
	}
	output := p.gradedOutput()
	gp := &gradedParity{}
	for i := range ev.inputs.Cases {
		c := &ev.inputs.Cases[i]
		if p.caseByID(c.ID) == nil {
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
	if p.Detection != nil {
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
	var ctl *evControl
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
