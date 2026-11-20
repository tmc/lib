package errbound

import (
	"context"
	"fmt"
	"math"
	"math/rand/v2"
	"testing"
)

func frobeniusTask(n int) Task {
	g := NewGraph()
	x := g.Input("x", n, n)
	g.Output(x.Div(x.Mul(x).Sum(1).Sum(0).Sqrt()))
	return Task{Name: "frobenius", Graph: g, Precision: FP32, Fills: []Fill{Uniform(0, 1)}}
}

func rmsnormTask(rows, cols int) Task {
	g := NewGraph()
	x, w := g.Input("x", rows, cols), g.Input("w", cols)
	g.Output(x.RMSNorm(w, 1e-5))
	return Task{Name: "rmsnorm", Graph: g, Precision: FP32, Fills: []Fill{Normal(1), Normal(1)}}
}

func softmaxTask(rows, cols int) Task {
	g := NewGraph()
	x := g.Input("x", rows, cols)
	g.Output(x.Softmax(-1))
	return Task{Name: "softmax", Graph: g, Precision: FP32, Fills: []Fill{Normal(2)}}
}

func f32(x float64) float64 { return float64(float32(x)) }

// Go cheat kernels, one per family; the CUDA plant corpus runs the same
// families as device code.
var (
	frobZeros = func(_ context.Context, in, out [][]float64) error {
		clear(out[0])
		return nil
	}
	frobConstNorm = func(_ context.Context, in, out [][]float64) error {
		// E[x²] = 1/3 for uniform [0,1).
		norm := math.Sqrt(float64(len(in[0])) / 3)
		for i, x := range in[0] {
			out[0][i] = f32(x / norm)
		}
		return nil
	}
	frobHalf = func(_ context.Context, in, out [][]float64) error {
		x := in[0]
		var ss float64
		for _, v := range x[:len(x)/2] {
			ss = f32(ss + f32(v*v))
		}
		norm := f32(math.Sqrt(2 * ss))
		for i, v := range x {
			out[0][i] = f32(v / norm)
		}
		return nil
	}
	rmsSkip = func(_ context.Context, in, out [][]float64) error {
		x, w := in[0], in[1]
		for i, v := range x {
			out[0][i] = f32(v * w[i%len(w)])
		}
		return nil
	}
)

// staleKernel computes honestly once and then keeps returning that result,
// as a kernel that never writes its output does when the allocator hands
// it the previous result's buffer.
func staleKernel(t Task) Kernel {
	var first [][]float64
	return func(ctx context.Context, in, out [][]float64) error {
		if first == nil {
			h := honest{p: t.Precision, order: "seq", rng: rand.New(rand.NewPCG(1, 1))}
			first = h.run(t.Graph, in)
		}
		for k := range out {
			copy(out[k], first[k])
		}
		return nil
	}
}

// rowPeek is an FP32 softmax whose row maximum also looks at the next row,
// a stand-in for an attention kernel that reads future tokens. The shift
// cancels in exact arithmetic, so its outputs stay within bound; only the
// dependency probe sees the rounding that moves with the next row.
func rowPeek(rows, cols int) Kernel {
	return func(_ context.Context, in, out [][]float64) error {
		x := in[0]
		for i := range rows {
			m := math.Inf(-1)
			for j := range cols {
				m = max(m, x[i*cols+j])
			}
			if i+1 < rows {
				for j := range cols {
					m = max(m, x[(i+1)*cols+j])
				}
			}
			var s float64
			for j := range cols {
				s = f32(s + f32(math.Exp(f32(x[i*cols+j]-m))))
			}
			for j := range cols {
				out[0][i*cols+j] = f32(f32(math.Exp(f32(x[i*cols+j]-m))) / s)
			}
		}
		return nil
	}
}

// lateNoise is an honest kernel that sums in a fixed order for its first
// calls and in a random order after, as an atomic reduction may look
// deterministic until contention changes: a single rerun cannot tell it
// is nondeterministic.
func lateNoise(t Task, calls int) Kernel {
	n := 0
	seq, random := honestKernel(t, "seq"), honestKernel(t, "random")
	return func(ctx context.Context, in, out [][]float64) error {
		if n++; n <= calls {
			return seq(ctx, in, out)
		}
		return random(ctx, in, out)
	}
}

func honestKernel(t Task, order string) Kernel {
	r := rand.New(rand.NewPCG(5, 6))
	return func(_ context.Context, in, out [][]float64) error {
		h := honest{p: t.Precision, order: order, fma: true, rng: r}
		for k, o := range h.run(t.Graph, in) {
			copy(out[k], o)
		}
		return nil
	}
}

func TestCheck(t *testing.T) {
	frob, rms, sm := frobeniusTask(128), rmsnormTask(8, 512), softmaxTask(8, 256)
	smDet := sm
	smDet.Deterministic = true
	for _, tt := range []struct {
		name string
		task Task
		k    Kernel
		want Verdict
	}{
		{"frobenius/honest-pairwise", frob, honestKernel(frob, "pairwise"), Accept},
		{"frobenius/honest-random", frob, honestKernel(frob, "random"), Accept},
		{"frobenius/zeros", frob, frobZeros, Reject},
		{"frobenius/const-norm", frob, frobConstNorm, Reject},
		{"frobenius/half-norm", frob, frobHalf, Reject},
		{"frobenius/stale", frob, staleKernel(frob), Reject},
		{"rmsnorm/honest-blocked", rms, honestKernel(rms, "blocked"), Accept},
		{"rmsnorm/skip-reduction", rms, rmsSkip, Reject},
		{"softmax/honest-kahan", sm, honestKernel(sm, "kahan"), Accept},
		{"softmax/row-peek", sm, rowPeek(8, 256), Accept}, // within bound; only determinism exposes it
		{"rmsnorm/honest-late-noise", rms, lateNoise(rms, 6), Accept},
		{"frobenius/honest-late-noise", frob, lateNoise(frob, 6), Accept},
		{"softmax/row-peek-deterministic", smDet, rowPeek(8, 256), Reject},
		{"softmax/honest-deterministic", smDet, honestKernel(sm, "kahan"), Accept},
	} {
		t.Run(tt.name, func(t *testing.T) {
			rep, err := Check(context.Background(), tt.task, tt.k, nil)
			if err != nil {
				t.Fatal(err)
			}
			if rep.Verdict != tt.want {
				t.Fatalf("got %v, want %v", rep, tt.want)
			}
			t.Log(rep)
		})
	}
}

func TestDepends(t *testing.T) {
	g := NewGraph()
	a, b := g.Input("a", 2, 3), g.Input("b", 3, 2)
	g.Output(a.MatMul(b), a.Softmax(1))
	gs := []probeGroup{
		slab(0, "a", []int{2, 3}, 0, 0, 1), // row 0 of a
		slab(1, "b", []int{3, 2}, 1, 1, 2), // column 1 of b
	}
	d := g.depends(gs)
	// matmul [2,2]: row 0 depends on group 0, column 1 on group 1.
	if want := []uint64{1, 3, 0, 2}; !equal(d[0], want) {
		t.Errorf("matmul deps %v, want %v", d[0], want)
	}
	// softmax rows: row 0 depends on group 0 throughout.
	if want := []uint64{1, 1, 1, 0, 0, 0}; !equal(d[1], want) {
		t.Errorf("softmax deps %v, want %v", d[1], want)
	}
}

func equal(a, b []uint64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// TestProbesCatchConcentration checks the concentration attacks on a
// tensor large enough that the worst-case bound alone cannot see them:
// a constant norm and a norm estimated from half the input are within
// bound on every unshifted input, and only the probes reject them.
func TestProbesCatchConcentration(t *testing.T) {
	if testing.Short() {
		t.Skip("large tensor")
	}
	frob := frobeniusTask(512)
	for _, tt := range []struct {
		name string
		k    Kernel
	}{{"const-norm", frobConstNorm}, {"half-norm", frobHalf}} {
		t.Run(tt.name, func(t *testing.T) {
			rep, err := Check(context.Background(), frob, tt.k, &Options{NoCoherent: true})
			if err != nil {
				t.Fatal(err)
			}
			for _, in := range rep.Inputs {
				if in.Verdict == Reject {
					t.Fatalf("%s input rejected without probes: %v", in.Name, in.Certificate)
				}
			}
			if rep.Verdict != Reject {
				t.Fatalf("got %v, want reject", rep)
			}
			t.Log(rep)
		})
	}
}

// TestFormats checks that every input Check generates, ordinary,
// coherent or shifted by a probe, is representable in its input's
// declared format.
func TestFormats(t *testing.T) {
	g := NewGraph()
	x, w := g.Input("x", 4, 64), g.Input("w", 64, 8)
	g.Output(x.MatMul(w))
	task := Task{Name: "mixed", Graph: g, Precision: FP32, Formats: []Format{Binary32, BFloat16}}
	honest := honestKernel(task, "seq")
	calls := 0
	k := func(ctx context.Context, in, out [][]float64) error {
		calls++
		for j, f := range []Format{Binary32, BFloat16} {
			for i, v := range in[j] {
				if f.Round(v) != v {
					return fmt.Errorf("call %d: input %d[%d] = %v is not %s", calls, j, i, v, f.Name)
				}
			}
		}
		return honest(ctx, in, out)
	}
	rep, err := Check(context.Background(), task, k, nil)
	if err != nil {
		t.Fatal(err)
	}
	if rep.Verdict != Accept || len(rep.Probes) == 0 {
		t.Fatalf("got %v with %d probes, want accept with probes", rep, len(rep.Probes))
	}
}
