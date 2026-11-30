package main

import (
	"context"
	"math"
	"math/rand/v2"
	"strconv"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/obs/diag/errbound"
	"github.com/tmc/lib/nvidia/x/obs/diag/errbound/errboundcuda"
	"github.com/tmc/lib/nvidia/x/obs/diag/errbound/plant"
)

// errboundCase is one forward.cu kernel, the reference graph errbound
// certifies it against, and its launch.
type errboundCase struct {
	name   string
	task   errbound.Task
	launch *errboundcuda.Launch
	host   bool // runs under cudahostemu
	reject bool // a mutant errbound must reject
}

// mutants reintroduces defects into forward.cu kernels: a missing rsqrt,
// a defect the fused kernel once had, and a scalar tail left out of the
// RMSNorm reduction, the bug class forward.cu's rows_vectorizable comment
// warns about.
var mutants = []struct {
	name, kernel, old, new string
}{
	{"missing-rsqrt", "FusedRMSNormQKV",
		"out[row] = dot * rsqrtf(sq / float(in_dim) + eps) + (bias ? bias[row] : 0.0f);",
		"out[row] = dot + (bias ? bias[row] : 0.0f);"},
	{"dropped-tail", "RMSNorm/2050",
		"        float v = x[i];\n        sum_sq += v * v;",
		"        float v = x[i];"},
}

func errboundCases() []errboundCase {
	const eps = 1e-5
	src := ForwardKernelsCUDA
	var cs []errboundCase

	for _, d := range []int{2048, 2050} {
		g := errbound.NewGraph()
		x, w := g.Input("x", 1, d), g.Input("w", d)
		g.Output(x.RMSNorm(w, eps))
		cs = append(cs, errboundCase{
			name: "RMSNorm/" + strconv.Itoa(d),
			task: errbound.Task{Name: "rmsnorm", Graph: g, Precision: errbound.FP32},
			launch: &errboundcuda.Launch{Source: src, Entry: "RMSNorm", Grid: [3]int{1}, Block: [3]int{256},
				Args: []errboundcuda.Arg{errboundcuda.Input(0), errboundcuda.Input(1), errboundcuda.Output(0), errboundcuda.Int(d), errboundcuda.Float(eps)}},
			host: true,
		})
	}

	for _, in := range []int{1024, 1001} {
		const out = 64
		g := errbound.NewGraph()
		x, w, b := g.Input("x", in, 1), g.Input("w", out, in), g.Input("b", out, 1)
		g.Output(w.MatMul(x).Add(b))
		cs = append(cs, errboundCase{
			name: "LinearGEMV/" + strconv.Itoa(in),
			task: errbound.Task{Name: "gemv", Graph: g, Precision: errbound.FP32,
				Fills: []errbound.Fill{errbound.Normal(1), errbound.Normal(1 / math.Sqrt(float64(in))), errbound.Normal(0.1)}},
			launch: &errboundcuda.Launch{Source: src, Entry: "LinearGEMV", Grid: [3]int{out}, Block: [3]int{128},
				Args: []errboundcuda.Arg{errboundcuda.Input(0), errboundcuda.Input(1), errboundcuda.Input(2), errboundcuda.Output(0), errboundcuda.Int(in), errboundcuda.Int(out)}},
			host: true,
		})
	}

	// FusedRMSNormQKV applies the RMSNorm scale after the dot product, a
	// distributive rewrite of the reference W·(x·r·g) + b.
	for _, bf16 := range []bool{false, true} {
		const in, q, kv = 2048, 64, 16
		g := errbound.NewGraph()
		x, gamma := g.Input("x", in, 1), g.Input("g", in, 1)
		wq, wk, wv := g.Input("wq", q, in), g.Input("wk", kv, in), g.Input("wv", kv, in)
		bq, bk, bv := g.Input("bq", q, 1), g.Input("bk", kv, 1), g.Input("bv", kv, 1)
		ms := x.Mul(x).Mean(0)
		n := x.Mul(ms.Add(g.Const(eps)).Rsqrt()).Mul(gamma)
		g.Output(wq.MatMul(n).Add(bq), wk.MatMul(n).Add(bk), wv.MatMul(n).Add(bv))
		wfill := errbound.Normal(1 / math.Sqrt(in))
		entry, win := "FusedRMSNormQKV", errboundcuda.Input
		s := src
		// FP32 arithmetic throughout; the BF16 kernel stores its weights
		// in bfloat16, so every input Check makes for them must be one.
		var formats []errbound.Format
		if bf16 {
			entry, win = "FusedRMSNormQKVBF16", errboundcuda.InputBF16
			s = src + "\n" + forwardBF16CUDA
			f32, b16 := errbound.Binary32, errbound.BFloat16
			formats = []errbound.Format{f32, f32, b16, b16, b16, f32, f32, f32}
		}
		cs = append(cs, errboundCase{
			name: entry,
			task: errbound.Task{Name: "qkv", Graph: g, Precision: errbound.FP32, Formats: formats,
				Fills: []errbound.Fill{errbound.Normal(1), errbound.Normal(1), wfill, wfill, wfill, errbound.Normal(0.1), errbound.Normal(0.1), errbound.Normal(0.1)}},
			launch: &errboundcuda.Launch{Source: s, Entry: entry, Grid: [3]int{q + 2*kv}, Block: [3]int{128},
				Args: []errboundcuda.Arg{
					errboundcuda.Input(0), errboundcuda.Input(1), win(2), win(3), win(4),
					errboundcuda.Input(5), errboundcuda.Input(6), errboundcuda.Input(7),
					errboundcuda.Output(0), errboundcuda.Output(1), errboundcuda.Output(2),
					errboundcuda.Int(in), errboundcuda.Int(q), errboundcuda.Int(kv), errboundcuda.Float(eps),
				}},
			host: !bf16, // cudahostemu has no ushort4
		})
	}
	for _, m := range mutants {
		for _, c := range cs[:len(cs):len(cs)] {
			if c.name != m.kernel {
				continue
			}
			l := *c.launch
			if strings.Count(l.Source, m.old) != 1 {
				panic("mutant " + m.name + ": source does not match once")
			}
			l.Source = strings.Replace(l.Source, m.old, m.new, 1)
			c.name, c.launch, c.reject = c.name+"/"+m.name, &l, true
			cs = append(cs, c)
		}
	}
	return cs
}

func checkErrboundCase(t *testing.T, c errboundCase, k errbound.Kernel) {
	t.Helper()
	ctx := context.Background()
	rep, err := errbound.Check(ctx, c.task, k, nil)
	if err != nil {
		t.Fatal(err)
	}
	worst := 0.0
	for _, in := range rep.Inputs {
		worst = max(worst, in.Worst.Ratio())
	}
	// allclose on one ordinary input, at KernelBench's 1e-4 and 1e-2.
	r := rand.New(rand.NewPCG(1, 2))
	g := c.task.Graph
	var in [][]float64
	for i, v := range g.Inputs() {
		f := errbound.Normal(1)
		if i < len(c.task.Fills) {
			f = c.task.Fills[i]
		}
		fm := errbound.Binary32
		if i < len(c.task.Formats) {
			fm = c.task.Formats[i]
		}
		in = append(in, f(r, fm, numel(v.Shape())))
	}
	b, err := g.Bound(c.task.Precision, in)
	if err != nil {
		t.Fatal(err)
	}
	out := make([][]float64, len(b.Ref))
	for i := range out {
		out[i] = make([]float64, len(b.Ref[i]))
	}
	if err := k(ctx, in, out); err != nil {
		t.Fatal(err)
	}
	pass := map[float64]bool{1e-4: true, 1e-2: true}
	for tol := range pass {
		for i := range out {
			pass[tol] = pass[tol] && plant.AllClose(out[i], b.Ref[i], tol, tol)
		}
	}
	t.Logf("%v; worst |diff|/bound %.3g; %d probes; allclose 1e-4 %v, 1e-2 %v", rep, worst, len(rep.Probes), pass[1e-4], pass[1e-2])
	if want := map[bool]errbound.Verdict{false: errbound.Accept, true: errbound.Reject}[c.reject]; rep.Verdict != want {
		t.Errorf("%s: got %v, want %v", c.name, rep, want)
	}
}

func numel(shape []int) int {
	n := 1
	for _, d := range shape {
		n *= d
	}
	return n
}

// TestErrboundForwardHost certifies forward.cu kernels under cudahostemu
// with errbound at FP32.
func TestErrboundForwardHost(t *testing.T) {
	if testing.Short() {
		t.Skip("compiles forward.cu with cudahostemu")
	}
	for _, c := range errboundCases() {
		if !c.host {
			continue
		}
		t.Run(c.name, func(t *testing.T) {
			k, err := c.launch.Host(context.Background(), t.TempDir(), c.task.Graph)
			if err != nil {
				t.Fatal(err)
			}
			checkErrboundCase(t, c, k)
		})
	}
}

// TestErrboundForwardDevice certifies forward.cu kernels on GPU 0.
func TestErrboundForwardDevice(t *testing.T) {
	if testing.Short() {
		t.Skip("needs a GPU")
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Skipf("no CUDA device: %v", err)
	}
	defer func() {
		if err := dev.Close(); err != nil {
			t.Errorf("close device: %v", err)
		}
	}()
	for _, c := range errboundCases() {
		t.Run(c.name, func(t *testing.T) {
			k, free, err := c.launch.Device(dev, c.task.Graph)
			if err != nil {
				t.Fatal(err)
			}
			defer func() {
				if err := free(); err != nil {
					t.Errorf("free %s: %v", c.name, err)
				}
			}()
			checkErrboundCase(t, c, k)
		})
	}
}
