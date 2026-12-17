package egraph

import (
	"slices"
	"strings"
	"testing"

	cudaref "github.com/tmc/lib/nvidia/x/nn/ref"
)

func TestQKVSumAndConcat(t *testing.T) {
	for _, op := range []string{"gemv", "matmul"} {
		t.Run(op, func(t *testing.T) {
			checkQKV(t, op, []float32{1}, []float32{2}, []float32{4})
		})
	}
}

// The normalization of x=1 with weight=2 and epsilon=3 is exactly 1.
// Small integer projections make both output oracles exact in float32.
func FuzzQKVRewrite(f *testing.F) {
	f.Add([]byte{1, 2, 4}, false)
	f.Add([]byte{3, 2, 1, 0, 255, 7}, true)
	f.Fuzz(func(t *testing.T, data []byte, matrix bool) {
		if len(data) < 3 || len(data) > 48 {
			return
		}
		op := "gemv"
		if matrix {
			op = "matmul"
		}
		n := len(data) / 3
		w := make([]float32, 3*n)
		for i := range w {
			w[i] = float32(int8(data[i]))
		}
		checkQKV(t, op, w[:n], w[n:2*n], w[2*n:])
	})
}

func checkQKV(t *testing.T, op string, qw, kw, vw []float32) {
	t.Helper()
	g := New()
	leaf := func(name string) Id { return g.Add(NewLeaf(name)) }
	node := func(op string, args ...Id) Id { return g.Add(NewNode(op, args...)) }
	norm := node("rmsnorm", leaf("x"), leaf("weight"), leaf("eps"))
	q, k, v := node(op, norm, leaf("q")), node(op, norm, leaf("k")), node(op, norm, leaf("v"))
	sum := node("add", q, node("add", k, v))
	concat := node("concat", q, k, v)
	tuple := node("qkv_split", q, k, v)
	if _, err := SaturateChecked(g, TransformerTileRules(), SaturationOptions{MaxIterations: 8}); err != nil {
		t.Fatal(err)
	}
	if g.Find(sum) == g.Find(concat) || g.Find(sum) == g.Find(tuple) {
		t.Fatal("sum merged with packed output")
	}
	if g.Find(tuple) != g.Find(concat) {
		t.Fatal("missing equivalent packed projection")
	}
	params := []Parameter{{Name: "x", Shape: []int{1}}, {Name: "weight", Shape: []int{1}}, {Name: "eps", Shape: []int{1}}}
	for _, name := range []string{"q", "k", "v"} {
		params = append(params, Parameter{Name: name, Shape: []int{len(qw), 1}})
	}
	input := map[string][]float32{"x": {1}, "weight": {2}, "eps": {3}, "q": qw, "k": kw, "v": vw}
	sums := make([]float32, len(qw))
	for i := range sums {
		sums[i] = qw[i] + (kw[i] + vw[i])
	}
	for _, tc := range []struct {
		id   Id
		want []float32
	}{{sum, sums}, {concat, slices.Concat(qw, kw, vw)}} {
		expr, cost, err := ExtractBest(g, tc.id, AstSizeCost{})
		if err != nil {
			t.Fatal(err)
		}
		src, err := EmitCUDA(expr, EmitOptions{Parameters: params, CostModel: "AstSizeCost", Cost: cost})
		if err != nil {
			t.Fatal(err)
		}
		if got := strings.Contains(src.CUDA, "q + (k + v)"); got != (tc.id == sum) {
			t.Errorf("%v: emitted grouped sum = %t", expr, got)
		}
		unequal := slices.Clone(params)
		unequal[4].Shape = []int{len(qw) + 1, 1}
		_, err = EmitCUDA(expr, EmitOptions{Parameters: unequal, CostModel: "AstSizeCost", Cost: cost})
		if tc.id == sum && (err == nil || !strings.Contains(err.Error(), "equal widths")) {
			t.Errorf("unequal sum widths: got %v, want width error", err)
		}
		if tc.id == concat && err != nil {
			t.Errorf("unequal concat widths: %v", err)
		}
		graph, err := src.ReferenceGraph()
		if err != nil {
			t.Fatal(err)
		}
		values, err := cudaref.Evaluate(graph, input)
		if err != nil {
			t.Fatal(err)
		}
		if got := values["result"]; !slices.Equal(got, tc.want) {
			t.Errorf("%v = %v, want %v", expr, got, tc.want)
		}
	}
}
