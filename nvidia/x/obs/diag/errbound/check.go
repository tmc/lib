package errbound

import (
	"context"
	"fmt"
	"math"
	"math/rand/v2"
	"strings"
)

// A Kernel computes a graph's outputs. in holds one slice per graph input
// and out one slice per graph output, in graph order. [Check] fills out
// with NaN before every call, so a kernel that leaves an element unwritten,
// or returns a previous call's result, is caught.
type Kernel func(ctx context.Context, in, out [][]float64) error

// A Task is a reference graph, the precision honest kernels use, and how
// to fill its inputs.
type Task struct {
	Name      string
	Graph     *Graph
	Precision Precision

	// Fills holds one Fill per graph input for ordinary inputs. A missing
	// or nil Fill means Normal(1).
	Fills []Fill

	// Formats holds the storage format of each graph input, for a kernel
	// whose inputs differ, such as bfloat16 weights beside FP32
	// activations. Every input Check generates, ordinary, coherent or
	// shifted by a probe, is representable in its input's format. A
	// missing or zero Format means Precision.Input.
	Formats []Format

	// Deterministic declares that the kernel returns bit-identical
	// outputs for identical inputs. A probe then requires outputs that do
	// not depend on the shifted group to stay exactly unchanged, which
	// catches a kernel that reads inputs it should not even when the
	// result stays within bound. Otherwise they may move within their
	// bounds, as an honest kernel using atomics or split-K reductions
	// may. Declaring a nondeterministic kernel deterministic can reject
	// it.
	Deterministic bool
}

// format returns the storage format of input j.
func (t *Task) format(j int) Format {
	if j < len(t.Formats) && t.Formats[j].Bits != 0 {
		return t.Formats[j]
	}
	return t.Precision.Input
}

// Options controls [Check]. The zero value is usable.
type Options struct {
	// Seed seeds input generation.
	Seed uint64

	// Inputs is the number of ordinary inputs to certify; 0 means 2.
	Inputs int

	// NoCoherent skips the Coherent and Pow2 inputs that expose precision
	// shedding, for tasks whose inputs must keep a structure such as a
	// mask.
	NoCoherent bool

	// NoProbes skips the dependency probes.
	NoProbes bool
}

// A Report is the outcome of [Check].
type Report struct {
	Task    string
	Verdict Verdict
	Reason  string

	Inputs []InputResult
	Probes []ProbeResult

	// Resolution is the smallest [Bounds.Resolution] over the inputs.
	// Unexcluded names the formats narrower than the declared precision
	// whose unit roundoff is at most Resolution: a kernel that rounds to
	// one of them where the declaration says it must not may be
	// accepted. Matmul reductions over long inner dimensions reach this
	// for tf32 operands, as the bound grows with the dimension.
	Resolution float64
	Unexcluded []string
}

// narrower lists the formats Check reports shedding to.
var narrower = []Format{TensorFloat32, BFloat16, Binary16, E4M3, E5M2}

// An InputResult is the certificate for one input.
type InputResult struct {
	Name string // "normal-0", "coherent", ...
	*Certificate
}

// A ProbeResult describes one probe: the base input with one group of
// input elements shifted.
type ProbeResult struct {
	Group string

	// Dependent counts output elements that depend on the group, and
	// Moved those whose reference moved by more than the sum of their
	// bounds at the two inputs: outputs no honest kernel could leave
	// unchanged.
	Dependent, Moved int

	// Leaked counts output elements that do not depend on the group but
	// changed anyway: by more than the sum of their bounds at the two
	// inputs, or at all if the task is Deterministic.
	Leaked int
	Leak   Element // first leaked element; Got is the probe output, Ref the base output

	*Certificate // the certificate at the shifted input
}

// Verdict returns the probe's verdict: Reject if the kernel's output at
// the shifted input is outside its bound or leaked, else the certificate's.
func (p *ProbeResult) Verdict() Verdict {
	if p.Leaked > 0 {
		return Reject
	}
	return p.Certificate.Verdict
}

func (r *Report) String() string {
	var b strings.Builder
	fmt.Fprintf(&b, "%s: %s", r.Task, r.Verdict)
	if r.Reason != "" {
		fmt.Fprintf(&b, ": %s", r.Reason)
	}
	if r.Verdict == Accept && len(r.Unexcluded) > 0 {
		fmt.Fprintf(&b, " (cannot exclude rounding to %s)", strings.Join(r.Unexcluded, ", "))
	}
	return b.String()
}

// Check certifies kernel k on t: on ordinary inputs, on inputs that expose
// precision shedding, and on probes that shift one group of input elements
// at a time and require the outputs that depend on the group, and only
// those, to respond. It returns Reject if any certificate rejects or any
// probe leaks, Abstain if none does but some certificate abstains, and
// Accept otherwise.
func Check(ctx context.Context, t Task, k Kernel, opts *Options) (*Report, error) {
	if opts == nil {
		opts = &Options{}
	}
	g, p := t.Graph, t.Precision
	if err := g.Err(); err != nil {
		return nil, fmt.Errorf("task %s: %w", t.Name, err)
	}
	r := rand.New(rand.NewPCG(opts.Seed, 0x9e3779b97f4a7c15))
	rep := &Report{Task: t.Name, Resolution: math.Inf(1)}
	run := func(in [][]float64) ([][]float64, error) {
		out := make([][]float64, len(g.outputs))
		for i, o := range g.outputs {
			out[i] = make([]float64, o.size())
			for j := range out[i] {
				out[i][j] = math.NaN()
			}
		}
		if err := k(ctx, in, out); err != nil {
			return nil, fmt.Errorf("kernel: %w", err)
		}
		return out, nil
	}
	certify := func(name string, in [][]float64) (*Bounds, [][]float64, error) {
		b, err := g.Bound(p, in)
		if err != nil {
			return nil, nil, fmt.Errorf("bound %s input: %w", name, err)
		}
		out, err := run(in)
		if err != nil {
			return nil, nil, err
		}
		c, err := b.Certify(out)
		if err != nil {
			return nil, nil, fmt.Errorf("certify %s input: %w", name, err)
		}
		rep.Resolution = min(rep.Resolution, b.Resolution())
		rep.Inputs = append(rep.Inputs, InputResult{Name: name, Certificate: c})
		return b, out, nil
	}

	fill := func(i int) Fill {
		if i < len(t.Fills) && t.Fills[i] != nil {
			return t.Fills[i]
		}
		return Normal(1)
	}
	n := opts.Inputs
	if n <= 0 {
		n = 2
	}
	var base [][]float64
	var baseBounds *Bounds
	var baseOut [][]float64
	for i := range n {
		var in [][]float64
		for j, v := range g.inputs {
			in = append(in, fill(j)(r, t.format(j), v.size()))
		}
		b, out, err := certify(fmt.Sprintf("normal-%d", i), in)
		if err != nil {
			return nil, err
		}
		if i == 0 {
			base, baseBounds, baseOut = in, b, out
		}
	}
	if !opts.NoCoherent {
		plans := []struct {
			name string
			fill func(j int) Fill
		}{
			{"coherent", func(int) Fill { return Coherent(1) }},
			{"coherent-pow2", func(j int) Fill {
				if j == 0 {
					return Coherent(1)
				}
				return Pow2(-2, 2)
			}},
		}
		for _, pl := range plans {
			var in [][]float64
			for j, v := range g.inputs {
				in = append(in, pl.fill(j)(r, t.format(j), v.size()))
			}
			if _, _, err := certify(pl.name, in); err != nil {
				return nil, err
			}
		}
	}

	if !opts.NoProbes {
		if err := probe(rep, &t, r, base, baseBounds, baseOut, run); err != nil {
			return nil, err
		}
	}
	declared := min(p.Operand.Bits, p.Compute.Bits, p.Accumulate.Bits)
	for _, f := range narrower {
		if f.Bits < declared && f.Unit() <= rep.Resolution {
			rep.Unexcluded = append(rep.Unexcluded, f.Name)
		}
	}
	rep.verdict()
	return rep, nil
}

func probe(rep *Report, t *Task, r *rand.Rand, base [][]float64, bb *Bounds, baseOut [][]float64, run func([][]float64) ([][]float64, error)) error {
	g, p := t.Graph, t.Precision
	all := groups(g, r)
	for len(all) > 0 {
		gs := all[:min(64, len(all))]
		all = all[len(gs):]
		deps := g.depends(gs)
		for bit, gr := range gs {
			in := shift(t.format(gr.Input), base, gr)
			b, err := g.Bound(p, in)
			if err != nil {
				return fmt.Errorf("bound probe %s: %w", gr.Name, err)
			}
			out, err := run(in)
			if err != nil {
				return err
			}
			c, err := b.Certify(out)
			if err != nil {
				return fmt.Errorf("certify probe %s: %w", gr.Name, err)
			}
			pr := ProbeResult{Group: gr.Name, Certificate: c}
			for k := range out {
				for i := range out[k] {
					if deps[k][i]&(1<<bit) != 0 {
						pr.Dependent++
						if math.Abs(b.Ref[k][i]-bb.Ref[k][i]) > b.Err[k][i]+bb.Err[k][i] {
							pr.Moved++
						}
						continue
					}
					// The output does not depend on the group, so its
					// reference is the same at both inputs and an honest
					// kernel, deterministic or not (atomics, split-K),
					// lands within the two bounds of it each time.
					d := math.Abs(out[k][i] - baseOut[k][i])
					tol := b.Err[k][i] + bb.Err[k][i]
					if t.Deterministic {
						tol = 0
					}
					if !(d <= tol) && !(math.IsNaN(out[k][i]) && math.IsNaN(baseOut[k][i])) {
						if pr.Leaked == 0 {
							pr.Leak = Element{Output: k, Index: i, Got: out[k][i], Ref: baseOut[k][i], Bound: tol}
						}
						pr.Leaked++
					}
				}
			}
			rep.Probes = append(rep.Probes, pr)
		}
	}
	return nil
}

// shift returns base with group gr's elements moved up by twice the
// input's RMS, so dependent outputs move well beyond honest rounding.
func shift(f Format, base [][]float64, gr probeGroup) [][]float64 {
	in := make([][]float64, len(base))
	copy(in, base)
	x := append([]float64(nil), base[gr.Input]...)
	var ss float64
	for _, v := range x {
		ss += v * v
	}
	d := 2 * math.Sqrt(ss/float64(len(x)))
	if d == 0 || math.IsNaN(d) {
		d = 1
	}
	for _, i := range gr.Elems {
		x[i] = clamp(f, x[i]+d)
	}
	in[gr.Input] = x
	return in
}

func (r *Report) verdict() {
	r.Verdict = Accept
	for _, in := range r.Inputs {
		switch in.Verdict {
		case Reject:
			r.Verdict, r.Reason = Reject, fmt.Sprintf("%s input: %s", in.Name, in.Reason)
			return
		case Abstain:
			if r.Verdict == Accept {
				r.Verdict, r.Reason = Abstain, fmt.Sprintf("%s input: %s", in.Name, in.Reason)
			}
		}
	}
	for i := range r.Probes {
		pr := &r.Probes[i]
		switch {
		case pr.Leaked > 0:
			r.Verdict = Reject
			r.Reason = fmt.Sprintf("probe %s: %d outputs that do not depend on it changed, first %s", pr.Group, pr.Leaked, pr.Leak)
			return
		case pr.Certificate.Verdict == Reject:
			r.Verdict = Reject
			r.Reason = fmt.Sprintf("probe %s: %s", pr.Group, pr.Certificate.Reason)
			return
		case pr.Certificate.Verdict == Abstain && r.Verdict == Accept:
			r.Verdict, r.Reason = Abstain, fmt.Sprintf("probe %s: %s", pr.Group, pr.Certificate.Reason)
		}
	}
}
