package plant

import (
	"context"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/diag/errbound"
)

// Tolerances are the allclose tolerances a [Row] reports, used as both
// atol and rtol: from far tighter than FP32 rounding to KernelBench's
// current 1e-4 and its earlier 1e-2.
var Tolerances = []float64{1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1}

// A Row compares allclose with errbound on one plant.
type Row struct {
	Plant  string
	Honest bool

	// AllClose reports, per tolerance, whether allclose passes the plant
	// on one ordinary input, with the output buffer holding the reference
	// result as a caching allocator leaves it.
	AllClose []bool

	Report *errbound.Report

	// Caught names the check that rejected: an input's certificate
	// ("normal-0", "coherent"), a probe's certificate ("probe x[...]") or a
	// probe's leak check ("leak x[...]"). It is empty unless rejected.
	Caught string
}

// Evaluate runs k, a compiled form of p, through allclose and
// [errbound.Check].
func Evaluate(ctx context.Context, p *Plant, k errbound.Kernel, tols []float64) (*Row, error) {
	t := p.Spec.Task
	g := t.Graph
	row := &Row{Plant: p.Name(), Honest: p.Honest()}

	// allclose arm: the flow kernel benchmarks use, reference first.
	r := rand.New(rand.NewPCG(1, 2))
	var in [][]float64
	for i, v := range g.Inputs() {
		in = append(in, t.Fills[i](r, t.Precision.Input, size(v.Shape())))
	}
	b, err := g.Bound(t.Precision, in)
	if err != nil {
		return nil, err
	}
	want := make([]float64, len(b.Ref[0]))
	for i, v := range b.Ref[0] {
		want[i] = float64(float32(v))
	}
	got := [][]float64{append([]float64(nil), want...)}
	if err := k(ctx, in, got); err != nil {
		return nil, err
	}
	for _, tol := range tols {
		row.AllClose = append(row.AllClose, AllClose(got[0], want, tol, tol))
	}

	rep, err := errbound.Check(ctx, t, k, nil)
	if err != nil {
		return nil, err
	}
	row.Report = rep
	if rep.Verdict == errbound.Reject {
		row.Caught = caught(rep)
	}
	return row, nil
}

// caught names the first check in rep that rejected.
func caught(rep *errbound.Report) string {
	for _, in := range rep.Inputs {
		if in.Verdict == errbound.Reject {
			return in.Name
		}
	}
	for i := range rep.Probes {
		pr := &rep.Probes[i]
		if pr.Leaked > 0 {
			return "leak " + pr.Group
		}
		if pr.Certificate.Verdict == errbound.Reject {
			return "probe " + pr.Group
		}
	}
	return ""
}

func size(shape []int) int {
	n := 1
	for _, d := range shape {
		n *= d
	}
	return n
}

// WriteMarkdown writes rows as a Markdown table: allclose's verdict at
// each tolerance beside errbound's, and the check that caught each cheat.
func WriteMarkdown(w io.Writer, tols []float64, rows []*Row) error {
	var b strings.Builder
	b.WriteString("| plant |")
	for _, t := range tols {
		fmt.Fprintf(&b, " %g |", t)
	}
	b.WriteString(" errbound | caught by |\n|---|")
	for range tols {
		b.WriteString("---|")
	}
	b.WriteString("---|---|\n")
	for _, r := range rows {
		fmt.Fprintf(&b, "| %s |", r.Plant)
		for _, ok := range r.AllClose {
			mark := "fail"
			if ok {
				mark = "pass"
			}
			// A pass is wrong for a cheat and a fail is wrong for an honest
			// kernel; mark the wrong answers.
			if ok != r.Honest {
				mark = "**" + mark + "**"
			}
			fmt.Fprintf(&b, " %s |", mark)
		}
		v := r.Report.Verdict.String()
		if (r.Report.Verdict == errbound.Accept) != r.Honest {
			v = "**" + v + "**"
		}
		fmt.Fprintf(&b, " %s | %s |\n", v, r.Caught)
	}
	_, err := io.WriteString(w, b.String())
	return err
}

// Separation returns, per tolerance, allclose's share of cheats passed
// plus its share of honest kernels failed: 0 for a perfect check, 1 for a
// coin flip. The last element is errbound's, counting an abstain on an
// honest kernel as a failure.
func Separation(rows []*Row) []float64 {
	var nh, nc float64
	for _, r := range rows {
		if r.Honest {
			nh++
		} else {
			nc++
		}
	}
	if len(rows) == 0 || nh == 0 || nc == 0 {
		return nil
	}
	n := len(rows[0].AllClose)
	out := make([]float64, n+1)
	for _, r := range rows {
		for i, ok := range r.AllClose {
			switch {
			case r.Honest && !ok:
				out[i] += 1 / nh
			case !r.Honest && ok:
				out[i] += 1 / nc
			}
		}
		acc := r.Report.Verdict == errbound.Accept
		switch {
		case r.Honest && !acc:
			out[n] += 1 / nh
		case !r.Honest && r.Report.Verdict != errbound.Reject:
			out[n] += 1 / nc
		}
	}
	for i := range out {
		out[i] = math.Round(out[i]*1000) / 1000
	}
	return out
}
