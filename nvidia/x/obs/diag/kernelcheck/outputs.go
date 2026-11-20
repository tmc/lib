package kernelcheck

import (
	"cmp"
	"encoding/binary"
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

	// Ref and Bound are the FP64 reference and each element's allowed
	// |Got-Ref|, for a [receipt.ToleranceBound] tolerance, which ignores
	// Want. A +Inf bound leaves its element uncertified; a NaN or negative
	// bound is an error.
	Ref   []float64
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

	// Tolerance is the bit_exact, ulp, abs_rel or bound tolerance every
	// element is judged by. For bound, Tolerance.Bound supplies the
	// source, algorithm, precision and max_looseness; CheckOutputs fills
	// in the digests, counts and looseness from the outputs' Ref and
	// Bound, and rejects digests that were set and do not match.
	Tolerance receipt.Tolerance

	// AnyNaN makes a NaN result match a NaN reference whatever their
	// payloads, which differ between GPUs (0x7fffffff) and Go
	// (0x7fc00000). It needs an ulp or abs_rel tolerance: bit_exact
	// means equal bits. Detail records it.
	AnyNaN bool

	// MaxViolations is how many violations CheckOutputs returns, the
	// worst ones; 0 means 8 and a negative value means all of them.
	// Correctness.Mismatches counts every one.
	MaxViolations int

	Outputs []Output
}

// An OutputViolation is one output element outside its tolerance.
type OutputViolation struct {
	Output    string
	Index     int
	Got, Want float32
	Diff      float64 // |Got-Want|; math.MaxFloat32 if either is NaN or infinite
	ULP       uint64  // distance in float32 units in the last place

	// Ref is the FP64 reference, for a bound tolerance; Want is then Ref
	// rounded for display and Diff is |Got-Ref| in float64.
	Ref float64

	// Excess is how far outside the tolerance the element is: the
	// measured difference over the allowed one, in ULPs for an ulp
	// tolerance and absolute otherwise. It is +Inf where nothing was
	// allowed, as under bit_exact, or abs_rel with atol = rtol = 0 at a
	// zero reference.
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
	case receipt.ToleranceBound:
		if c.AnyNaN {
			return nil, nil, errors.New("check outputs: AnyNaN needs an ulp or abs_rel tolerance; a NaN never passes a bound")
		}
		return checkBound(c)
	default:
		return nil, nil, fmt.Errorf("check outputs: tolerance mode %q: %w", tol.Mode, errors.ErrUnsupported)
	}
	if c.AnyNaN && tol.Mode == receipt.ToleranceBitExact {
		return nil, nil, errors.New("check outputs: AnyNaN needs an ulp or abs_rel tolerance; bit_exact means equal bits")
	}
	var n int64
	for _, o := range c.Outputs {
		if len(o.Got) != len(o.Want) {
			return nil, nil, fmt.Errorf("check outputs: %s: got %d elements, want %d", o.Name, len(o.Got), len(o.Want))
		}
		if o.Bound != nil || o.Ref != nil {
			return nil, nil, fmt.Errorf("check outputs: %s: ref and bound need a bound tolerance, not %s", o.Name, tol.Mode)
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
			if c.AnyNaN && got != got && want != want {
				continue
			}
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
			vs = keep(c, vs, v)
		}
	}
	vs = finish(c, corr, vs, n)
	return corr, vs, nil
}

// finish sorts vs worst first and sets corr's verdict and detail.
func finish(c *OutputCheck, corr *receipt.Correctness, vs []OutputViolation, n int64) []OutputViolation {
	vs = worst(vs, c.maxViolations())
	corr.Verdict = receipt.Pass
	var detail []string
	if c.Probe != "" {
		detail = append(detail, "probe "+c.Probe)
	}
	if c.AnyNaN {
		detail = append(detail, "any NaN matches")
	}
	if b := corr.Tolerance.Bound; b != nil && b.Uncertified > 0 {
		detail = append(detail, fmt.Sprintf("%d uncertified", b.Uncertified))
	}
	if len(vs) > 0 {
		corr.Verdict = receipt.Fail
		worst := make([]string, 0, 3)
		for _, v := range vs[:min(3, len(vs))] {
			worst = append(worst, v.String())
		}
		detail = append(detail, fmt.Sprintf("%d of %d elements outside %s tolerance; worst %s", corr.Mismatches, n, corr.Tolerance.Mode, strings.Join(worst, ", ")))
	}
	corr.Detail = strings.Join(detail, ": ")
	return vs
}

func (c *OutputCheck) maxViolations() int {
	if c.MaxViolations == 0 {
		return 8
	}
	return c.MaxViolations
}

// keep appends v to vs, trimming vs to the worst c.maxViolations() once it
// holds twice that many, so an all-wrong output costs O(k) memory.
func keep(c *OutputCheck, vs []OutputViolation, v OutputViolation) []OutputViolation {
	vs = append(vs, v)
	if k := c.maxViolations(); k >= 0 && len(vs) >= 2*k+1 {
		vs = worst(vs, k)
	}
	return vs
}

// worst sorts vs worst first, stably, and keeps the first k; k < 0 keeps all.
func worst(vs []OutputViolation, k int) []OutputViolation {
	slices.SortStableFunc(vs, func(a, b OutputViolation) int { return cmp.Compare(b.Excess, a.Excess) })
	if k >= 0 && len(vs) > k {
		vs = vs[:k:k]
	}
	return vs
}

// boundSlack absorbs rounding in the FP64 arithmetic that computes the
// bounds, as errbound.Certify does.
const boundSlack = 1 + 0x1p-40

func checkBound(c *OutputCheck) (*receipt.Correctness, []OutputViolation, error) {
	if c.Tolerance.Bound == nil {
		return nil, nil, errors.New("check outputs: bound tolerance requires bound")
	}
	tol := c.Tolerance
	b := *tol.Bound
	tol.Bound = &b
	if !(b.MaxLooseness > 0 && b.MaxLooseness <= 1) {
		return nil, nil, fmt.Errorf("check outputs: bound.max_looseness=%v must be in (0, 1]", b.MaxLooseness)
	}
	var refs, errs [][]float64
	var n int64
	for _, o := range c.Outputs {
		if len(o.Ref) != len(o.Got) || len(o.Bound) != len(o.Got) {
			return nil, nil, fmt.Errorf("check outputs: %s: %d elements, %d refs, %d bounds", o.Name, len(o.Got), len(o.Ref), len(o.Bound))
		}
		refs, errs = append(refs, o.Ref), append(errs, o.Bound)
		n += int64(len(o.Got))
	}
	for _, d := range []struct{ name, set, got string }{
		{"ref_sha256", b.RefSHA256, digestF64(refs)},
		{"err_sha256", b.ErrSHA256, digestF64(errs)},
	} {
		if d.set != "" && d.set != d.got {
			return nil, nil, fmt.Errorf("check outputs: bound.%s %s does not match the outputs' %s", d.name, d.set, d.got)
		}
	}
	b.RefSHA256, b.ErrSHA256 = digestF64(refs), digestF64(errs)

	corr := &receipt.Correctness{Workload: c.Workload, Reference: c.Reference, Input: c.Input, Tolerance: tol}
	if corr.Input.N == 0 {
		corr.Input.N = n
	}
	b.Certified, b.Uncertified = 0, 0
	var errSq, refSq float64
	var vs []OutputViolation
	for _, o := range c.Outputs {
		for i, got := range o.Got {
			ref, e := o.Ref[i], o.Bound[i]
			if !(e >= 0) {
				return nil, nil, fmt.Errorf("check outputs: %s[%d]: bound %v is not a bound", o.Name, i, e)
			}
			if math.IsInf(e, 1) {
				b.Uncertified++
				continue
			}
			b.Certified++
			errSq += float64(e * e) // no fused multiply-add
			refSq += float64(ref * ref)
			d := math.Abs(float64(got) - ref)
			if d <= e*boundSlack { // a NaN got fails
				corr.MaxAbsDiff = max(corr.MaxAbsDiff, d)
				continue
			}
			if math.IsNaN(d) || d > math.MaxFloat32 {
				d = math.MaxFloat32
			}
			corr.MaxAbsDiff = max(corr.MaxAbsDiff, d)
			corr.Mismatches++
			v := OutputViolation{Output: o.Name, Index: i, Got: got, Want: float32(ref), Ref: ref, Diff: d, Excess: d / e}
			vs = keep(c, vs, v)
		}
	}
	if b.Certified == 0 {
		return nil, nil, errors.New("check outputs: no element has a finite bound")
	}
	b.Looseness = math.Sqrt(errSq / refSq)
	if refSq == 0 {
		b.Looseness = math.Inf(1)
		if errSq == 0 {
			b.Looseness = 0
		}
	}
	if !(b.Looseness <= b.MaxLooseness) {
		return nil, nil, fmt.Errorf("check outputs: bounds too loose to discriminate (looseness %.3g > %.3g)", b.Looseness, b.MaxLooseness)
	}
	vs = finish(c, corr, vs, n)
	return corr, vs, nil
}

// digestF64 is SHA-256 over every output's float64 little-endian bytes,
// in output order, as "sha256:<hex>".
func digestF64(vs [][]float64) string {
	var buf []byte
	for _, v := range vs {
		for _, x := range v {
			buf = binary.LittleEndian.AppendUint64(buf, math.Float64bits(x))
		}
	}
	return receipt.DigestBytes(buf)
}
