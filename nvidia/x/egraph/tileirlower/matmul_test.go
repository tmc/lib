package tileirlower

import (
	"bytes"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/tmc/lib/nvidia/x/tileir"
	"github.com/tmc/lib/nvidia/x/tileirdisasm"
)

// matmulInputs returns A and B for m, uniform in [-1, 1).
func matmulInputs(m Matmul, seed uint64) (a, b []float32) {
	rng := rand.New(rand.NewPCG(seed, seed+1))
	a, b = make([]float32, m.M*m.K), make([]float32, m.K*m.N)
	for _, s := range [][]float32{a, b} {
		for i := range s {
			s[i] = rng.Float32()*2 - 1
		}
	}
	return a, b
}

// matmulReference returns A B in float64.
func matmulReference(m Matmul, a, b []float32) []float64 {
	c := make([]float64, m.M*m.N)
	for i := range m.M {
		for j := range m.N {
			var s float64
			for l := range m.K {
				s += float64(a[i*m.K+l]) * float64(b[l*m.N+j])
			}
			c[i*m.N+j] = s
		}
	}
	return c
}

// compareMatmul compares got with A B, element by element, against the
// error bound of FP32 summation in any order: K * 2^-24 * sum_l |a_il b_lj|
// (Higham, Accuracy and Stability of Numerical Algorithms, 3.1). A
// relative bound on the result fails dot products that cancel. It returns
// the largest |got - ref|.
func compareMatmul(m Matmul, a, b, got []float32) (float64, error) {
	ref := matmulReference(m, a, b)
	if len(got) != len(ref) {
		return math.Inf(1), fmt.Errorf("%d elements, want %d", len(got), len(ref))
	}
	var worst float64
	for i := range m.M {
		for j := range m.N {
			var mag float64
			for l := range m.K {
				mag += math.Abs(float64(a[i*m.K+l]) * float64(b[l*m.N+j]))
			}
			e := i*m.N + j
			d := math.Abs(float64(got[e]) - ref[e])
			if math.IsNaN(d) || d > float64(m.K)*0x1p-24*mag {
				return d, fmt.Errorf("C[%d,%d] = %v, reference %v, bound %.3g", i, j, got[e], ref[e], float64(m.K)*0x1p-24*mag)
			}
			worst = max(worst, d)
		}
	}
	return worst, nil
}

// evalMatmul interprets mod, a lowering of m, on a and b and returns C,
// with every element of C first set to NaN.
func evalMatmul(mod *tileir.Module, m Matmul, a, b []float32) ([]float32, error) {
	grid, err := m.Grid()
	if err != nil {
		return nil, err
	}
	c := make([]float32, m.M*m.N)
	for i := range c {
		c[i] = float32(math.NaN())
	}
	if err := EvalGrid(mod, grid, map[string][]float32{"C": c, "A": a, "B": b}); err != nil {
		return nil, err
	}
	return c, nil
}

func matmuls() []Matmul {
	return []Matmul{
		{Name: "mm_tile", M: 16, N: 64, K: 64},
		{Name: "mm_ragged", M: 5, N: 70, K: 40},
		{Name: "mm_decode", M: 1, N: 128, K: 2048},
		{Name: "mm_small_tiles", M: 3, N: 9, K: 7, BM: 2, BN: 4, BK: 4},
	}
}

// TestLowerMatmul interprets each matmul module, encoded and decoded,
// against a float64 product, and checks that its bytecode survives
// printing and parsing and decoding and reprinting.
func TestLowerMatmul(t *testing.T) {
	for _, m := range matmuls() {
		t.Run(m.Name, func(t *testing.T) {
			mod, err := LowerMatmul(m)
			if err != nil {
				t.Fatal(err)
			}
			a, b := matmulInputs(m, 9)
			got, err := evalMatmul(mod, m, a, b)
			if err != nil {
				t.Fatal(err)
			}
			diff, err := compareMatmul(m, a, b, got)
			if err != nil {
				t.Fatal(err)
			}
			want, err := mod.EncodeBytecode()
			if err != nil {
				t.Fatal(err)
			}
			parsed, err := tileirdisasm.ParseString(mod.String())
			if err != nil {
				t.Fatal(err)
			}
			if got, err := parsed.EncodeBytecode(); err != nil || !bytes.Equal(got, want) {
				t.Fatalf("bytecode of the reparsed text differs: %v", err)
			}
			if got := decodedRoundTrip(t, want); !bytes.Equal(got, want) {
				t.Fatal("bytecode of the decoded and reprinted module differs")
			}
			mmas := mod.Functions[0].FilterOps(func(op *tileir.Operation) bool { return op.OpCode == "cuda_tile.mmaf" })
			n, _ := m.norm()
			if steps := (m.K + n.BK - 1) / n.BK; len(mmas) != steps {
				t.Errorf("%d mmaf, want one per K step, %d", len(mmas), steps)
			}
			t.Logf("%d ops, %d bytes, max |tileir-ref| = %.3g", len(mod.Functions[0].Operations), len(want), diff)
		})
	}
}

// TestLowerMatmulBounds checks that a module stores only inside C: the
// grid of mm_ragged covers 16 by 128 elements of a 5 by 70 C, and the
// lanes outside must stay as they were.
func TestLowerMatmulBounds(t *testing.T) {
	m := Matmul{Name: "mm_ragged", M: 5, N: 70, K: 40}
	mod, err := LowerMatmul(m)
	if err != nil {
		t.Fatal(err)
	}
	a, b := matmulInputs(m, 3)
	grid, _ := m.Grid()
	const guard = 64
	c := make([]float32, m.M*m.N+guard)
	for i := range c {
		c[i] = float32(math.NaN())
	}
	if err := EvalGrid(mod, grid, map[string][]float32{"C": c, "A": a, "B": b}); err != nil {
		t.Fatal(err)
	}
	for i, v := range c[m.M*m.N:] {
		if !math.IsNaN(float64(v)) {
			t.Fatalf("guard element %d written: %v", i, v)
		}
	}
}

func TestLowerMatmulRefuses(t *testing.T) {
	for _, m := range []Matmul{
		{Name: "", M: 1, N: 1, K: 1},
		{Name: "zero", M: 0, N: 1, K: 1},
		{Name: "tile3", M: 4, N: 4, K: 4, BM: 3},
		{Name: "tile2048", M: 4, N: 4, K: 4, BK: 2048},
	} {
		if _, err := LowerMatmul(m); !errors.Is(err, ErrUnsupported) {
			t.Errorf("%+v: %v, want ErrUnsupported", m, err)
		}
	}
}

func ExampleLowerMatmul() {
	m := Matmul{Name: "mm", M: 2, N: 2, K: 3}
	mod, err := LowerMatmul(m)
	if err != nil {
		fmt.Println(err)
		return
	}
	grid, _ := m.Grid()
	c := make([]float32, 4)
	bufs := map[string][]float32{
		"A": {1, 2, 3, 4, 5, 6},
		"B": {1, 0, 0, 1, 1, 1},
		"C": c,
	}
	if err := EvalGrid(mod, grid, bufs); err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(grid, c)
	// Output: [1 1 1] [4 5 10 11]
}
