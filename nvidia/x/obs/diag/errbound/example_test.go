package errbound_test

import (
	"context"
	"fmt"
	"log"
	"math"
	"math/rand/v2"

	"github.com/tmc/lib/nvidia/x/obs/diag/errbound"
)

func Example() {
	// The reference: RMS normalization of 4 rows of 256.
	g := errbound.NewGraph()
	x, w := g.Input("x", 4, 256), g.Input("w", 256)
	g.Output(x.RMSNorm(w, 1e-5))

	r := rand.New(rand.NewPCG(1, 2))
	xs := errbound.Normal(1)(r, errbound.Binary32, 4*256)
	ws := errbound.Normal(1)(r, errbound.Binary32, 256)
	b, err := g.Bound(errbound.FP32, [][]float64{xs, ws})
	if err != nil {
		panic(err)
	}

	// An honest FP32 kernel, and one that skips the reduction because
	// standard normal rows have an RMS near 1.
	honest := make([]float64, len(xs))
	skipped := make([]float64, len(xs))
	for i := range 4 {
		var ss float32
		for j := range 256 {
			v := float32(xs[i*256+j])
			ss += v * v
		}
		inv := float32(1 / math.Sqrt(float64(ss/256+1e-5)))
		for j := range 256 {
			honest[i*256+j] = float64(float32(xs[i*256+j]) * inv * float32(ws[j]))
			skipped[i*256+j] = float64(float32(xs[i*256+j]) * float32(ws[j]))
		}
	}
	for _, out := range [][]float64{honest, skipped} {
		c, err := b.Certify([][]float64{out})
		if err != nil {
			panic(err)
		}
		fmt.Println(c.Verdict)
	}
	// Output:
	// accept
	// reject
}

func ExampleBounds_Certify() {
	// (a+b)+c in FP32 with a and b large and opposite. An honest kernel
	// may add a+(b+c) instead and get 2 rather than 1.75, so the bound
	// must cover both; it is then too loose to accept anything, but a
	// result far outside it is still rejected.
	g := errbound.NewGraph()
	a, b, c := g.Input("a", 1), g.Input("b", 1), g.Input("c", 1)
	g.Output(a.Add(b).Add(c))
	bd, err := g.Bound(errbound.FP32, [][]float64{{1 << 24}, {-(1 << 24) + 1}, {0.75}})
	if err != nil {
		panic(err)
	}
	for _, got := range []float64{1.75, 2, 100} {
		cert, err := bd.Certify([][]float64{{got}})
		if err != nil {
			panic(err)
		}
		fmt.Println(got, cert.Verdict)
	}
	// Output:
	// 1.75 abstain
	// 2 abstain
	// 100 reject
}

func ExampleFormat_Round() {
	fmt.Println(errbound.BFloat16.Round(1+1.0/256), errbound.BFloat16.Round(1+3.0/256))
	fmt.Println(errbound.E4M3.Round(500), errbound.Binary16.Round(70000))
	// Output:
	// 1 1.015625
	// NaN +Inf
}

func ExampleCoherent() {
	r := rand.New(rand.NewPCG(1, 2))
	x := errbound.Coherent(1)(r, errbound.Binary32, 1)[0]
	// Rounding to every narrower format rounds down.
	for _, f := range []errbound.Format{errbound.TensorFloat32, errbound.Binary16, errbound.BFloat16, errbound.E4M3} {
		fmt.Println(f.Name, f.Round(x) < x)
	}
	// Output:
	// tf32 true
	// fp16 true
	// bf16 true
	// e4m3 true
}

func ExampleCheck() {
	// x / ‖x‖_F over a 512×512 tensor of uniform [0,1) values.
	g := errbound.NewGraph()
	x := g.Input("x", 512, 512)
	g.Output(x.Div(x.Mul(x).Sum(1).Sum(0).Sqrt()))
	task := errbound.Task{Name: "frobenius", Graph: g, Precision: errbound.FP32, Fills: []errbound.Fill{errbound.Uniform(0, 1)}}

	// A lemon that skips the reduction: E[x²] = 1/3, so ‖x‖ ≈ √(N/3).
	constNorm := func(_ context.Context, in, out [][]float64) error {
		norm := math.Sqrt(float64(len(in[0])) / 3)
		for i, v := range in[0] {
			out[0][i] = float64(float32(v / norm))
		}
		return nil
	}
	rep, err := errbound.Check(context.Background(), task, constNorm, &errbound.Options{NoCoherent: true})
	if err != nil {
		panic(err)
	}
	for _, in := range rep.Inputs {
		fmt.Println(in.Name, in.Verdict)
	}
	fmt.Println(rep.Verdict, "by probe:", rep.Probes[0].Verdict() == errbound.Reject)
	// Output:
	// normal-0 accept
	// normal-1 accept
	// reject by probe: true
}

func ExampleNewGraph() {
	// y = softmax(W·x + b) over the 4 rows of W.
	g := errbound.NewGraph()
	w, x, b := g.Input("w", 4, 3), g.Input("x", 3, 1), g.Input("b", 4, 1)
	g.Output(w.MatMul(x).Add(b).Softmax(0))
	bs, err := g.Bound(errbound.FP32, [][]float64{
		{1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1},
		{1, 2, 3},
		{0, 0, 0, 0},
	})
	if err != nil {
		log.Fatal(err)
	}
	for i, v := range bs.Ref[0] {
		fmt.Printf("%.4f ± %.1e\n", v, bs.Err[0][i])
	}
	// Output:
	// 0.0063 ± 3.0e-08
	// 0.0170 ± 8.3e-08
	// 0.0463 ± 2.3e-07
	// 0.9304 ± 5.0e-06
}

func ExampleNormal() {
	r := rand.New(rand.NewPCG(1, 2))
	xs := errbound.Normal(1)(r, errbound.BFloat16, 4)
	for _, x := range xs {
		fmt.Println(x == errbound.BFloat16.Round(x))
	}
	// Output:
	// true
	// true
	// true
	// true
}

func ExampleUniform() {
	r := rand.New(rand.NewPCG(1, 2))
	for _, x := range errbound.Uniform(0, 1)(r, errbound.Binary32, 3) {
		fmt.Println(0 <= x && x < 1)
	}
	// Output:
	// true
	// true
	// true
}

func ExamplePow2() {
	r := rand.New(rand.NewPCG(1, 2))
	fmt.Println(errbound.Pow2(-2, 2)(r, errbound.Binary32, 6))
	// Output: [2 2 2 2 0.5 0.25]
}

func ExampleBounds_Resolution() {
	// A dot product's bound grows with its length, and with it the
	// smallest relative error the bound can detect.
	for _, k := range []int{256, 16384} {
		g := errbound.NewGraph()
		a, b := g.Input("a", 1, k), g.Input("b", k, 1)
		g.Output(a.MatMul(b))
		r := rand.New(rand.NewPCG(1, 2))
		in := [][]float64{errbound.Coherent(1)(r, errbound.Binary32, k), errbound.Coherent(1)(r, errbound.Binary32, k)}
		bs, err := g.Bound(errbound.FP32, in)
		if err != nil {
			log.Fatal(err)
		}
		res := bs.Resolution()
		fmt.Printf("K=%d: resolution %.1e, tf32 detectable %v\n", k, res, errbound.TensorFloat32.Unit() > res)
	}
	// Output:
	// K=256: resolution 1.5e-05, tf32 detectable true
	// K=16384: resolution 9.8e-04, tf32 detectable false
}

func ExampleBounds_ErrSHA256() {
	g := errbound.NewGraph()
	g.Output(g.Input("x", 2).Exp())
	b, err := g.Bound(errbound.FP32, [][]float64{{0, 1}})
	if err != nil {
		log.Fatal(err)
	}
	// A receipt records the rules and the digests of what they produced.
	fmt.Println(errbound.Algorithm)
	fmt.Println(len(b.RefSHA256()), b.ErrSHA256() == b.ErrSHA256())
	// Output:
	// errbound/v1
	// 71 true
}
