package kernelcheck

import (
	"cmp"
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/host/receipt"
)

// An Output is one kernel output buffer, computed by the caller, and its
// reference.
type Output struct {
	Name      string // such as "out" or "logits"
	Got, Want []float32

	// Bound, if non-nil, holds each element's allowed |Got-Want|, such
	// as an honest error bound from package errbound. It is not yet
	// supported: the receipt format has no tolerance mode for it.
	Bound []float64
}

// An OutputCheck describes outputs a caller computed on some input and
// how to judge them.
type OutputCheck struct {
	Workload  string // receipt.Correctness.Workload
	Reference string // receipt.Correctness.Reference

	// Probe names the input the outputs were computed on, such as
	// "normal-0", "unaligned" or "probe x[0:256, :]". It is recorded in
	// the receipt's Detail.
	Probe string

	// Input describes the input. A zero N is set to the total number of
	// output elements.
	Input receipt.InputSpec

	// Tolerance is the bit_exact, ulp or abs_rel tolerance every element
	// is judged by.
	Tolerance receipt.Tolerance

	Outputs []Output
}

// An OutputViolation is one output element outside its tolerance.
type OutputViolation struct {
	Output    string
	Index     int
	Got, Want float32
	Diff      float64 // |Got-Want|; math.MaxFloat32 if either is NaN or infinite
	ULP       uint64  // distance in float32 units in the last place

	// Excess is how far outside the tolerance the element is: the
	// measured difference over the allowed one, in ULPs for an ulp
	// tolerance and absolute otherwise. It is +Inf where nothing was
	// allowed.
	Excess float64
}

func (v OutputViolation) String() string {
	return fmt.Sprintf("%s[%d] got %v want %v |diff| %.3g (×%.3g)", v.Output, v.Index, v.Got, v.Want, v.Diff, v.Excess)
}

// CheckOutputs judges caller-supplied outputs against their references,
// without opening a device. It returns a receipt.Correctness, whose Detail
// names the probe and the worst violations, and every violation, worst
// first. The caller sets the Workload, Reference and Input fields a
// receipt requires.
func CheckOutputs(c *OutputCheck) (*receipt.Correctness, []OutputViolation, error) {
	if len(c.Outputs) == 0 {
		return nil, nil, errors.New("check outputs: no outputs")
	}
	tol := c.Tolerance
	switch tol.Mode {
	case receipt.ToleranceBitExact:
	case receipt.ToleranceULP:
		if tol.MaxULP == nil {
			return nil, nil, errors.New("check outputs: ulp tolerance requires max_ulp")
		}
	case receipt.ToleranceAbsRel:
		if tol.ATol == nil || tol.RTol == nil {
			return nil, nil, errors.New("check outputs: abs_rel tolerance requires atol and rtol")
		}
	default:
		return nil, nil, fmt.Errorf("check outputs: tolerance mode %q: %w", tol.Mode, errors.ErrUnsupported)
	}
	var n int64
	for _, o := range c.Outputs {
		if len(o.Got) != len(o.Want) {
			return nil, nil, fmt.Errorf("check outputs: %s: got %d elements, want %d", o.Name, len(o.Got), len(o.Want))
		}
		if o.Bound != nil {
			return nil, nil, fmt.Errorf("check outputs: %s: per-element bounds: %w", o.Name, errors.ErrUnsupported)
		}
		n += int64(len(o.Got))
	}

	corr := &receipt.Correctness{
		Workload:  c.Workload,
		Reference: c.Reference,
		Input:     c.Input,
		Tolerance: tol,
	}
	if corr.Input.N == 0 {
		corr.Input.N = n
	}
	var vs []OutputViolation
	for _, o := range c.Outputs {
		for i, got := range o.Got {
			want := o.Want[i]
			bad, ulp, diff := float32ErrorMetrics(got, want)
			if !bad {
				continue
			}
			corr.MaxULP = max(corr.MaxULP, ulp)
			corr.MaxAbsDiff = max(corr.MaxAbsDiff, diff)
			v := OutputViolation{Output: o.Name, Index: i, Got: got, Want: want, Diff: diff, ULP: ulp}
			switch tol.Mode {
			case receipt.ToleranceBitExact:
				v.Excess = math.Inf(1)
			case receipt.ToleranceULP:
				if ulp <= *tol.MaxULP {
					continue
				}
				v.Excess = float64(ulp) / float64(*tol.MaxULP)
			case receipt.ToleranceAbsRel:
				allowed := *tol.ATol + *tol.RTol*math.Abs(float64(want))
				if diff <= allowed && diff != math.MaxFloat32 {
					continue
				}
				v.Excess = diff / allowed
			}
			corr.Mismatches++
			vs = append(vs, v)
		}
	}
	slices.SortStableFunc(vs, func(a, b OutputViolation) int { return cmp.Compare(b.Excess, a.Excess) })

	corr.Verdict = receipt.Pass
	var detail []string
	if c.Probe != "" {
		detail = append(detail, "probe "+c.Probe)
	}
	if len(vs) > 0 {
		corr.Verdict = receipt.Fail
		worst := make([]string, 0, 3)
		for _, v := range vs[:min(3, len(vs))] {
			worst = append(worst, v.String())
		}
		detail = append(detail, fmt.Sprintf("%d of %d elements outside %s tolerance; worst %s", len(vs), n, tol.Mode, strings.Join(worst, ", ")))
	}
	corr.Detail = strings.Join(detail, ": ")
	return corr, vs, nil
}
