package errbound

import (
	"fmt"
	"math"
)

// A Verdict is the outcome of a check.
type Verdict int

const (
	// Accept: every output element is within its honest bound.
	Accept Verdict = iota
	// Abstain: no element is outside its bound, but the bound is too
	// loose to tell an honest kernel from a cheating one, or some
	// elements could not be bounded. Abstain is not a pass.
	Abstain
	// Reject: some output element is outside its bound, so no honest
	// kernel at the declared precision could have produced it.
	Reject
)

func (v Verdict) String() string {
	switch v {
	case Accept:
		return "accept"
	case Abstain:
		return "abstain"
	case Reject:
		return "reject"
	}
	return fmt.Sprintf("Verdict(%d)", int(v))
}

// An Element locates one output element and its check.
type Element struct {
	Output int     // output number
	Index  int     // row-major element index
	Got    float64 // kernel output
	Ref    float64 // FP64 reference
	Bound  float64 // honest error bound
}

// Ratio returns |Got-Ref|/Bound, at most 1 for an element within its
// bound.
func (e Element) Ratio() float64 {
	d := math.Abs(e.Got - e.Ref)
	if d == 0 {
		return 0
	}
	return d / e.Bound
}

func (e Element) String() string {
	return fmt.Sprintf("out%d[%d] got %.9g ref %.9g |diff| %.3g bound %.3g", e.Output, e.Index, e.Got, e.Ref, math.Abs(e.Got-e.Ref), e.Bound)
}

// A Certificate is the evidence for one input's verdict.
type Certificate struct {
	Verdict Verdict
	Reason  string

	Elements   int // output elements checked
	Certified  int // elements with a finite bound
	Violations int // elements outside their bound

	// Worst is the element with the largest Ratio: the worst violation's
	// evidence for a Reject, the tightest margin for an Accept.
	Worst Element

	// Looseness is ‖Err‖₂/‖Ref‖₂ over certified elements, the bound's size
	// relative to the output.
	Looseness float64
}

func (c *Certificate) String() string {
	s := fmt.Sprintf("%s: %d/%d certified, %d violations, looseness %.3g", c.Verdict, c.Certified, c.Elements, c.Violations, c.Looseness)
	if c.Reason != "" {
		s += ": " + c.Reason
	}
	return s
}

// slack absorbs rounding in the FP64 arithmetic that computes the bounds.
const slack = 1 + 0x1p-40

// Certify checks a kernel's outputs, in output order, against b. An
// element passes iff |got-ref| <= err·(1+2⁻⁴⁰); a NaN output fails. An
// element with a +Inf bound is uncertified, and a NaN or negative bound is
// an error.
func (b *Bounds) Certify(outputs [][]float64) (*Certificate, error) {
	if len(outputs) != len(b.Ref) {
		return nil, fmt.Errorf("got %d outputs, want %d", len(outputs), len(b.Ref))
	}
	c := &Certificate{}
	var errSq, refSq float64
	first := true
	for k, out := range outputs {
		if len(out) != len(b.Ref[k]) {
			return nil, fmt.Errorf("output %d: got %d elements, want %d", k, len(out), len(b.Ref[k]))
		}
		for i, got := range out {
			c.Elements++
			e := Element{Output: k, Index: i, Got: got, Ref: b.Ref[k][i], Bound: b.Err[k][i]}
			if !(e.Bound >= 0) {
				return nil, fmt.Errorf("output %d element %d: bound %v is not a bound", k, i, e.Bound)
			}
			d := math.Abs(got - e.Ref)
			if math.IsInf(e.Bound, 1) {
				continue
			}
			c.Certified++
			errSq += float64(e.Bound * e.Bound) // no fused multiply-add
			refSq += float64(e.Ref * e.Ref)
			bad := !(d <= e.Bound*slack) // NaN output is bad
			if bad {
				c.Violations++
			}
			r := e.Ratio()
			if math.IsNaN(r) {
				r = math.Inf(1)
			}
			switch {
			case bad && (c.Violations == 1 || r > c.Worst.Ratio()):
				c.Worst = e
			case c.Violations == 0 && (first || r > c.Worst.Ratio()):
				c.Worst = e
			}
			first = false
		}
	}
	c.Looseness = math.Sqrt(errSq / refSq)
	if refSq == 0 {
		c.Looseness = math.Inf(1)
		if errSq == 0 {
			c.Looseness = 0
		}
	}
	switch {
	case c.Violations > 0:
		c.Verdict = Reject
		c.Reason = "outside honest bound at " + c.Worst.String()
	case c.Certified < c.Elements:
		c.Verdict = Abstain
		c.Reason = fmt.Sprintf("%d elements have no finite bound", c.Elements-c.Certified)
	case c.Looseness > b.MaxLooseness:
		c.Verdict = Abstain
		c.Reason = fmt.Sprintf("bound too loose to discriminate (looseness %.3g > %.3g)", c.Looseness, b.MaxLooseness)
	default:
		c.Verdict = Accept
	}
	return c, nil
}

// Resolution returns the smallest relative bound Err/|Ref| over the
// elements with a finite, nonzero bound, or +Inf if there are none. A
// kernel whose arithmetic is off by a relative error well below the
// resolution cannot be told apart from an honest one at these inputs.
func (b *Bounds) Resolution() float64 {
	res := math.Inf(1)
	for k := range b.Ref {
		for i, e := range b.Err[k] {
			if e > 0 && !math.IsInf(e, 0) && b.Ref[k][i] != 0 {
				res = min(res, e/math.Abs(b.Ref[k][i]))
			}
		}
	}
	return res
}
