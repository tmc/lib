// SPDX-License-Identifier: Apache-2.0

package logprob

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"math"
	"slices"
	"sort"
)

// FlagSupportMismatch flags a position whose recorder found the support
// the sampler reported differs from the support the score was taken
// over, or found no report: its score may be of another distribution.
// Such a position stays in every comparison for diagnosis, but no
// comparison containing one passes, and no gate is calibrated or
// measured on one.
const FlagSupportMismatch = "support-mismatch"

// A Pair is one position scored in two records.
type Pair struct {
	Pos   int
	Token int32
	Ref   Position
	Got   Position
}

// Delta returns Got - Ref, 0 when their bits are equal (so two -Inf
// values agree) and NaN when either is NaN.
func (p Pair) Delta() float64 {
	if p.Ref.Bits == p.Got.Bits {
		return 0
	}
	return p.Got.LogProb - p.Ref.LogProb
}

// Aligned is two records of the same tokens, paired by position.
type Aligned struct {
	Pairs []Pair
	// Missing lists the positions scored in one record and not the
	// other. Every comparison fails while it is non-empty.
	Missing []int
	// Unverified counts the record pairs not both carrying a weights
	// digest: nothing shows they ran the same weights.
	Unverified int
	// Inputs lists the [InputDigest] of each compared sequence.
	Inputs []string
	// Flagged lists the paired positions either record flags
	// [FlagSupportMismatch]. Every comparison fails while it is
	// non-empty.
	Flagged []int
}

func unadmitted(p Position) bool { return slices.Contains(p.Flags, FlagSupportMismatch) }

// InputDigest returns the digest of a sequence's input, its prompt
// tokens: two records of one prompt have the same input whatever their
// IDs or completions.
func InputDigest(s Sequence) string {
	h := sha256.New()
	for _, t := range s.TokenIDs[:s.PromptLen] {
		h.Write(binary.LittleEndian.AppendUint32(nil, uint32(t)))
	}
	return "sha256:" + hex.EncodeToString(h.Sum(nil))
}

// Align pairs ref and got. A record with no positions leaves every
// position of the other missing. They must score the same tokens, with
// the same prompt boundary, in the same mode and, for processed records,
// under the same sampler settings: a record of different tokens was
// regenerated, not teacher-forced, and comparing it would measure
// nothing, and records of different prompt boundaries declare different
// inputs, which one input digest cannot describe. Records whose weights
// digests differ are an error too.
func Align(ref, got *Record) (*Aligned, error) {
	rw, gw := ref.Model.Weights, got.Model.Weights
	if rw != nil && gw != nil && (rw.Algo != gw.Algo || rw.Root != gw.Root) {
		return nil, fmt.Errorf("weights %s %s vs %s %s: the records ran different weights", rw.Algo, rw.Root, gw.Algo, gw.Root)
	}
	if ref.Mode != got.Mode {
		return nil, fmt.Errorf("mode %s vs %s", ref.Mode, got.Mode)
	}
	if ref.Mode == "processed" && !sameSampling(ref.Sampling, got.Sampling) {
		return nil, fmt.Errorf("processed records under different sampling: %+v vs %+v", ref.Sampling, got.Sampling)
	}
	if rp, gp := ref.Sequence.PromptLen, got.Sequence.PromptLen; rp != gp {
		return nil, fmt.Errorf("prompt_len %d vs %d: the records declare different inputs", rp, gp)
	}
	rt, gt := ref.Sequence.TokenIDs, got.Sequence.TokenIDs
	for i := range min(len(rt), len(gt)) {
		if rt[i] != gt[i] {
			return nil, fmt.Errorf("token %d: %d vs %d: the records are of different sequences", i, rt[i], gt[i])
		}
	}
	if len(ref.Pos) == 0 && len(got.Pos) == 0 {
		return nil, errors.New("neither record has scored positions")
	}
	a := &Aligned{Inputs: []string{InputDigest(ref.Sequence)}}
	if rw == nil || gw == nil {
		a.Unverified = 1
	}
	i, j := 0, 0
	for i < len(ref.Pos) || j < len(got.Pos) {
		switch {
		case j == len(got.Pos) || i < len(ref.Pos) && ref.Pos[i].Pos < got.Pos[j].Pos:
			a.Missing = append(a.Missing, ref.Pos[i].Pos)
			i++
		case i == len(ref.Pos) || got.Pos[j].Pos < ref.Pos[i].Pos:
			a.Missing = append(a.Missing, got.Pos[j].Pos)
			j++
		default:
			r, g := ref.Pos[i], got.Pos[j]
			a.Pairs = append(a.Pairs, Pair{Pos: r.Pos, Token: r.Token, Ref: r, Got: g})
			if unadmitted(r) || unadmitted(g) {
				a.Flagged = append(a.Flagged, r.Pos)
			}
			i++
			j++
		}
	}
	return a, nil
}

func sameSampling(a, b Sampling) bool {
	return a.Temperature == b.Temperature && a.TopK == b.TopK && a.TopP == b.TopP && a.MinP == b.MinP
}

// AbsDeltas returns |Delta| of each pair and its position.
func (a *Aligned) AbsDeltas() (values []float64, pos []int) {
	for _, p := range a.Pairs {
		values = append(values, math.Abs(p.Delta()))
		pos = append(pos, p.Pos)
	}
	return values, pos
}

// A ZeroResult is the outcome of [ZeroDiff].
type ZeroResult struct {
	N int `json:"n"`
	// Exact counts the bit-identical positions; it is never merged with
	// a tolerance pass.
	Exact   int   `json:"exact"`
	Unequal int   `json:"unequal"`
	First   int   `json:"first"` // first unequal position, -1 if none
	Missing []int `json:"missing,omitempty"`
	// Flagged lists the positions flagged [FlagSupportMismatch]; they
	// are counted above but fail the comparison.
	Flagged []int `json:"flagged,omitempty"`
	Pass    bool  `json:"pass"`
}

// ZeroDiff checks that every position's log-probability has the same
// bits in both records. It is a diagnostic for paths that should be
// identical, never a tolerance.
func ZeroDiff(a *Aligned) ZeroResult {
	r := ZeroResult{N: len(a.Pairs), First: -1, Missing: a.Missing, Flagged: a.Flagged}
	for _, p := range a.Pairs {
		if p.Ref.Bits != p.Got.Bits {
			if r.First < 0 {
				r.First = p.Pos
			}
			r.Unequal++
		}
	}
	r.Exact = r.N - r.Unequal
	r.Pass = r.Unequal == 0 && len(r.Missing) == 0 && len(r.Flagged) == 0 && r.N > 0
	return r
}

// A Gate is a tolerance on per-token |Δ log p| calibrated from A/A
// baselines: comparisons of a configuration with itself or with its
// reference on inputs where nothing is wrong.
//
// The threshold is the largest difference of the first baseline. Since a
// maximum grows with N and a fresh sample exceeds an old maximum about
// half the time, the gate does not fail on one position over it: the
// allowed count over the threshold is the largest count any further
// baseline (a null replicate of the same N) reached.
type Gate struct {
	Threshold float64 `json:"threshold"`
	// AllowedOver is the number of positions over Threshold a passing
	// comparison may have.
	AllowedOver int `json:"allowed_over"`
	// N is the number of positions of every baseline; the gate checks
	// only comparisons of the same N.
	N     int       `json:"n"`
	AA    Summary   `json:"aa"`
	Nulls []Summary `json:"nulls,omitempty"`
	// FalseFailBound bounds the chance the gate fails a fresh clean
	// comparison of the same config: it fails only one whose over-count
	// exceeds every null replicate's, which for exchangeable replicates
	// has probability at most 1/(len(Nulls)+1). It is 1 with no nulls.
	FalseFailBound float64 `json:"false_fail_bound"`
	// Detection is the gate's measured power; nil if never measured.
	Detection *Detection `json:"detection,omitempty"`
	// Inputs lists the inputs of the A/A and null comparisons, sorted.
	Inputs []string `json:"calibration_inputs"`
}

// A Detection is a gate's power against one kind of planted error at its
// N: the error sizes it rejected and the ones it passed. A gate's PASS
// says nothing about errors below Floor.
type Detection struct {
	// Plant names the planted error, such as "weight_row_scale" (one weight
	// row of the model multiplied by 1+e).
	Plant    string    `json:"plant"`
	N        int       `json:"n"`
	Detected []float64 `json:"detected"`
	Missed   []float64 `json:"missed"`
	// CalibrationInputs and DetectionInputs list the inputs the gate was
	// calibrated on and the inputs the errors were planted on. They are
	// disjoint: an error planted on a calibration input is measured
	// against a threshold fitted to that input's own noise and looks
	// detected at any size.
	CalibrationInputs []string `json:"calibration_inputs"`
	DetectionInputs   []string `json:"detection_inputs"`
	// Floor is the smallest e detected such that every larger e tried
	// was detected too; nil if none was.
	Floor *float64 `json:"floor"`
}

// Measure checks g against comparisons with planted errors of sizes
// sizes[i] and returns its detection power.
func (g Gate) Measure(plant string, sizes []float64, planted []*Aligned) (*Detection, error) {
	if len(sizes) != len(planted) {
		return nil, fmt.Errorf("%d sizes for %d comparisons", len(sizes), len(planted))
	}
	d := &Detection{Plant: plant, N: g.N, Detected: []float64{}, Missed: []float64{}, CalibrationInputs: g.Inputs}
	if len(g.Inputs) == 0 {
		return nil, errors.New("gate records no calibration inputs")
	}
	var in []string
	for _, a := range planted {
		in = append(in, a.Inputs...)
	}
	d.DetectionInputs = sortedSet(in)
	if err := d.Validate(); err != nil {
		return nil, err
	}
	idx := make([]int, len(sizes))
	for i := range idx {
		idx[i] = i
	}
	sort.Slice(idx, func(a, b int) bool { return sizes[idx[a]] > sizes[idx[b]] })
	floorOK := true
	for _, i := range idx {
		p, err := g.Power(fmt.Sprintf("%s e=%g", plant, sizes[i]), planted[i])
		if err != nil {
			return nil, fmt.Errorf("e=%g: %w", sizes[i], err)
		}
		if !p.Detected {
			d.Missed = append(d.Missed, sizes[i])
			floorOK = false
			continue
		}
		d.Detected = append(d.Detected, sizes[i])
		if floorOK {
			e := sizes[i]
			d.Floor = &e
		}
	}
	return d, nil
}

// Validate reports an error if d's detection inputs are missing or
// overlap its calibration inputs.
func (d *Detection) Validate() error {
	if len(d.DetectionInputs) == 0 {
		return errors.New("detection records no inputs")
	}
	for _, x := range d.DetectionInputs {
		if slices.Contains(d.CalibrationInputs, x) {
			return fmt.Errorf("input %s is both a calibration and a detection input: measure power on inputs the gate was not calibrated on", x)
		}
	}
	return nil
}

func sortedSet(s []string) []string {
	s = slices.Clone(s)
	slices.Sort(s)
	return slices.Compact(s)
}

// Reading states what a PASS of g means given its detection power.
func (g Gate) Reading() string {
	d := g.Detection
	switch {
	case d == nil:
		return "detection power not measured: a PASS bounds nothing"
	case d.Floor == nil:
		return fmt.Sprintf("no detection power against %s at N=%d: a PASS bounds nothing", d.Plant, d.N)
	}
	return fmt.Sprintf("a PASS rules out %s errors of e >= %g at N=%d; smaller errors are not ruled out", d.Plant, *d.Floor, d.N)
}

// Calibrate returns the gate of the A/A comparison aa and the null
// replicates nulls, which must all have aa's N. With no nulls the gate
// allows no position over the threshold, which is right only for
// comparisons expected to be bit-exact or exactly repeatable.
func Calibrate(aa *Aligned, nulls ...*Aligned) (Gate, error) {
	s, err := baseline(aa, 0)
	if err != nil {
		return Gate{}, fmt.Errorf("A/A baseline: %w", err)
	}
	g := Gate{Threshold: s.Max, N: s.N}
	g.AA, _ = baseline(aa, g.Threshold)
	in := slices.Clone(aa.Inputs)
	for _, n := range nulls {
		in = append(in, n.Inputs...)
	}
	g.Inputs = sortedSet(in)
	for i, n := range nulls {
		ns, err := baseline(n, g.Threshold)
		if err != nil {
			return Gate{}, fmt.Errorf("null %d: %w", i, err)
		}
		if ns.N != g.N {
			return Gate{}, fmt.Errorf("null %d has N=%d, A/A has N=%d", i, ns.N, g.N)
		}
		g.Nulls = append(g.Nulls, ns)
		g.AllowedOver = max(g.AllowedOver, ns.Over)
	}
	g.FalseFailBound = 1 / float64(len(g.Nulls)+1)
	return g, nil
}

func baseline(a *Aligned, threshold float64) (Summary, error) {
	if len(a.Missing) > 0 {
		return Summary{}, fmt.Errorf("missing positions %v", a.Missing)
	}
	if len(a.Flagged) > 0 {
		return Summary{}, fmt.Errorf("positions %v flagged %s", a.Flagged, FlagSupportMismatch)
	}
	if len(a.Pairs) == 0 {
		return Summary{}, errors.New("no positions")
	}
	v, pos := a.AbsDeltas()
	s := Summarize(v, pos, threshold)
	if s.NaN > 0 {
		return Summary{}, fmt.Errorf("%d NaN differences", s.NaN)
	}
	return s, nil
}

// A Result is a gate's verdict on one comparison.
type Result struct {
	Summary Summary `json:"summary"`
	Missing []int   `json:"missing,omitempty"`
	// Flagged lists the positions flagged [FlagSupportMismatch]; they
	// are summarized above but fail the comparison.
	Flagged []int `json:"flagged,omitempty"`
	Pass    bool  `json:"pass"`
}

// Reading returns g's reading of r: what r's verdict means.
func (r Result) Reading(g Gate) string {
	if len(r.Flagged) > 0 {
		return fmt.Sprintf("not qualified: %d positions flagged %s, so the scores compared are not admissible evidence", len(r.Flagged), FlagSupportMismatch)
	}
	return g.Reading()
}

// Check applies g to a. It fails when a position is missing or flagged,
// or more than AllowedOver differences are over the threshold.
func (g Gate) Check(a *Aligned) (Result, error) {
	if len(a.Pairs)+len(a.Missing) != g.N {
		return Result{}, fmt.Errorf("gate calibrated at N=%d, comparison has N=%d", g.N, len(a.Pairs)+len(a.Missing))
	}
	v, pos := a.AbsDeltas()
	s := Summarize(v, pos, g.Threshold)
	return Result{Summary: s, Missing: a.Missing, Flagged: a.Flagged, Pass: len(a.Missing) == 0 && len(a.Flagged) == 0 && s.Over <= g.AllowedOver}, nil
}

// Counts splits a gated comparison's positions three ways, never merged:
// bit-identical, different but within the gate, and failing (over the
// threshold, or missing). Flagged counts the positions flagged
// [FlagSupportMismatch], which are also in one of the three.
type Counts struct {
	Exact         int `json:"exact"`
	PassTolerance int `json:"pass_tolerance"`
	Fail          int `json:"fail"`
	Flagged       int `json:"flagged"`
}

// CountsOf returns the counts of a comparison checked as r with exact
// result z.
func CountsOf(z ZeroResult, r Result) Counts {
	fail := r.Summary.Over + len(r.Missing)
	return Counts{Exact: z.Exact, PassTolerance: z.N - z.Exact - r.Summary.Over, Fail: fail, Flagged: len(r.Flagged)}
}

// Power is the outcome of checking a gate against a planted error.
type Power struct {
	Planted  string `json:"planted"`
	Detected bool   `json:"detected"`
	Result   Result `json:"result"`
}

// Power checks g against a comparison with a known planted error. A gate
// that passes it has no power to detect that error. A comparison with
// flagged positions is an error: it would fail for the flags, not the
// planted error.
func (g Gate) Power(planted string, a *Aligned) (Power, error) {
	if len(a.Flagged) > 0 {
		return Power{}, fmt.Errorf("positions %v flagged %s", a.Flagged, FlagSupportMismatch)
	}
	r, err := g.Check(a)
	if err != nil {
		return Power{}, err
	}
	return Power{Planted: planted, Detected: !r.Pass, Result: r}, nil
}

// A FirstDivResult locates the first divergence of two records.
type FirstDivResult struct {
	// Pos is the first position whose |Δ| is over the threshold or that
	// is missing; -1 if none.
	Pos   int     `json:"pos"`
	Delta float64 `json:"delta"`
	// Pattern is "none", "missing", "from-start" (the first scored
	// position already diverges) or "jump" (earlier positions agree).
	Pattern string `json:"pattern"`
	// Persistent is the fraction of positions from Pos on that are over
	// the threshold.
	Persistent float64 `json:"persistent"`
	Before     Summary `json:"before"`
	After      Summary `json:"after"`
	// Reading is the interpretation of the pattern.
	Reading string `json:"reading"`
}

// FirstDiv finds the first position of a whose |Δ| exceeds threshold.
// A shift from the first position on means the two paths' shared
// numerics differ (kernels, rounding, accumulation order); a jump after
// agreeing positions means the inputs, cache or state differ there.
func FirstDiv(a *Aligned, threshold float64) FirstDivResult {
	r := FirstDivResult{Pos: -1, Pattern: "none", Reading: "no divergence"}
	first := -1
	for i, p := range a.Pairs {
		if !(math.Abs(p.Delta()) <= threshold) {
			first = i
			break
		}
	}
	if len(a.Missing) > 0 && (first < 0 || a.Missing[0] < a.Pairs[first].Pos) {
		r.Pos = a.Missing[0]
		r.Pattern = "missing"
		r.Reading = fmt.Sprintf("position %d is scored in only one record", r.Pos)
		return r
	}
	if first < 0 {
		return r
	}
	v, pos := a.AbsDeltas()
	r.Pos = a.Pairs[first].Pos
	r.Delta = a.Pairs[first].Delta()
	r.Before = Summarize(v[:first], pos[:first], threshold)
	r.After = Summarize(v[first:], pos[first:], threshold)
	r.Persistent = float64(r.After.Over) / float64(r.After.N)
	if first == 0 {
		r.Pattern = "from-start"
		r.Reading = "the first scored position already differs: shared numerics (kernels, rounding, accumulation order)"
	} else {
		r.Pattern = "jump"
		r.Reading = fmt.Sprintf("positions before %d agree: inputs, cache or state differ at position %d", r.Pos, r.Pos)
	}
	return r
}
