package main

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudadtype"
	"github.com/tmc/lib/nvidia/x/cudahostemu"
	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
)

// TestQwen35PlanRoutedSum is the precision plan's contract for the
// moe.routed site: the host reference (qwen35RoutedSum, through
// qwen35Layer.setPlan) and the GPU emitter (cudalower.ExpertSum, through
// WithSite, its CUDA source run by cudahostemu) are built from one Plan,
// agree bit for bit under it, and both change when the plan changes.
//
// The inputs are BF16 expert outputs and BF16 routing weights, as in a
// BF16 model, so each product is exact in FP32 and FMA contraction cannot
// tell the sides apart: only the declared rounding can.
func TestQwen35PlanRoutedSum(t *testing.T) {
	const tokens, k, width = 3, 8, 256
	r := rand.New(rand.NewPCG(35, 20))
	bf := func(f float64) float32 { return cudadtype.BF16.Round(float32(f)) }

	// Rows of y in ascending expert order per token; slots list them
	// shuffled, as the router's top-k does, and ExpertSum sorts them back.
	y := make([]float32, tokens*k*width)
	for i := range y {
		y[i] = bf(r.NormFloat64() * 3)
	}
	slots := make([]int32, tokens*k)
	weights := make([]float32, tokens*k)
	ys := make([][][]float32, tokens) // host: [token][route] in row order
	ws := make([][]float32, tokens)
	for tok := range tokens {
		for i, j := range r.Perm(k) {
			slots[tok*k+i] = int32(tok*k + j)
			weights[tok*k+i] = bf(r.Float64())
		}
		ys[tok] = make([][]float32, k)
		ws[tok] = make([]float32, k)
		for i := range k {
			row := int(slots[tok*k+i])
			ys[tok][row-tok*k] = y[row*width : (row+1)*width]
			ws[tok][row-tok*k] = weights[tok*k+i]
		}
	}

	plans := []struct {
		name string
		plan cudadtype.Plan
	}{
		{"bf16_acc", cudadtype.Plan{"moe.routed": {Store: cudadtype.BF16, Acc: cudadtype.BF16}}},
		{"f32_acc", cudadtype.Plan{"moe.routed": {Store: cudadtype.BF16, Acc: cudadtype.F32}}},
	}
	var host, gpu [][]float32
	for _, p := range plans {
		// Host side: the layer resolves its sites from the plan.
		l := &qwen35Layer{}
		if err := l.setPlan(p.plan); err != nil {
			t.Fatal(err)
		}
		var h []float32
		for tok := range tokens {
			h = append(h, qwen35RoutedSum(l.routed, ys[tok], ws[tok])...)
		}

		// GPU side: the emitter reads the same site.
		site, err := p.plan.Site("moe.routed")
		if err != nil {
			t.Fatal(err)
		}
		sum, err := cudalower.ExpertSum{Name: "qwen35_routed", Width: width, K: k, Y: cudalower.BF16, PreNormed: true}.WithSite(site)
		if err != nil {
			t.Fatal(err)
		}
		g := runQwen35ExpertSum(t, sum, tokens, y, slots, weights)

		if i := firstBitDiff(h, g); i >= 0 {
			t.Errorf("%s: host and emulated kernel differ at %d: host %v (%#x), kernel %v (%#x)",
				p.name, i, h[i], math.Float32bits(h[i]), g[i], math.Float32bits(g[i]))
		}
		host, gpu = append(host, h), append(gpu, g)
	}
	// The control: the plan change moves both sides.
	nh, ng := countBitDiff(host[0], host[1]), countBitDiff(gpu[0], gpu[1])
	t.Logf("elements changed by the plan: host %d, kernel %d of %d", nh, ng, len(host[0]))
	if nh == 0 {
		t.Error("host: changing moe.routed's Acc changed no element")
	}
	if ng == 0 {
		t.Error("kernel: changing moe.routed's Acc changed no element")
	}
}

// runQwen35ExpertSum runs s's CUDA source under cudahostemu.
func runQwen35ExpertSum(t *testing.T, s cudalower.ExpertSum, tokens int, y []float32, slots []int32, weights []float32) []float32 {
	t.Helper()
	src, err := s.CUDA()
	if err != nil {
		t.Fatal(err)
	}
	yb := make([]byte, 2*len(y))
	for i, v := range y {
		binary.LittleEndian.PutUint16(yb[2*i:], cudadtype.BF16bits(v))
	}
	sb := make([]byte, 4*len(slots))
	for i, v := range slots {
		binary.LittleEndian.PutUint32(sb[4*i:], uint32(v))
	}
	wb := make([]byte, 4*len(weights))
	for i, v := range weights {
		binary.LittleEndian.PutUint32(wb[4*i:], math.Float32bits(v))
	}
	grid, block := s.Grid(tokens)
	out, err := cudahostemu.Run(t.Context(), t.TempDir(), cudahostemu.Program{
		Source: cudalower.Prelude + src,
		Launch: fmt.Sprintf("eg_emu_launch(dim3(%d), dim3(%d), 0, %s, %d, y, slots, weights, out)", grid[0], block[0], s.Name, tokens),
		Buffers: []cudahostemu.Buffer{
			{Name: "y", CType: "uint16_t", Data: yb},
			{Name: "slots", CType: "int32_t", Data: sb},
			{Name: "weights", CType: "float", Data: wb},
			{Name: "out", CType: map[cudalower.DType]string{cudalower.BF16: "uint16_t", cudalower.F32: "float"}[s.Out], Data: make([]byte, tokens*s.Width*s.Out.Bits()/8)},
		},
	})
	if errors.Is(err, cudahostemu.ErrNoCompiler) {
		t.Skip("no host C++ compiler; emulated kernel not run")
	}
	if err != nil {
		t.Fatalf("emulated %s: %v", s.Name, err)
	}
	b := out["out"]
	got := make([]float32, tokens*s.Width)
	for i := range got {
		if s.Out == cudalower.BF16 {
			got[i] = cudadtype.BF16frombits(binary.LittleEndian.Uint16(b[2*i:]))
		} else {
			got[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
		}
	}
	return got
}

// firstBitDiff returns the first index where a and b differ in bits, or
// -1 if they are identical.
func firstBitDiff(a, b []float32) int {
	if len(a) != len(b) {
		return 0
	}
	for i := range a {
		if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
			return i
		}
	}
	return -1
}

func countBitDiff(a, b []float32) int {
	n := 0
	for i := range a {
		if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
			n++
		}
	}
	return n
}

// TestQwen35FP32PlanUnchanged checks that the float32 reference's plan
// computes the routed sum exactly as the reference did before it had a
// plan: float32 products summed in float64, in slot order.
func TestQwen35FP32PlanUnchanged(t *testing.T) {
	site, err := qwen35FP32Plan.Site("moe.routed")
	if err != nil {
		t.Fatal(err)
	}
	r := rand.New(rand.NewPCG(1, 2))
	ys := make([][]float32, 8)
	w := make([]float32, 8)
	for i := range ys {
		ys[i] = make([]float32, 4096)
		for j := range ys[i] {
			ys[i][j] = float32(r.NormFloat64() * math.Pow(2, float64(r.IntN(40)-20)))
		}
		w[i] = float32(r.Float64())
	}
	got := qwen35RoutedSum(site, ys, w)
	acc := make([]float64, 4096)
	for i, y := range ys {
		for j, v := range y {
			acc[j] += float64(v * w[i])
		}
	}
	for j, v := range acc {
		if want := float32(v); math.Float32bits(got[j]) != math.Float32bits(want) {
			t.Fatalf("routed[%d] = %v, want %v", j, got[j], want)
		}
	}
}

func TestQwen35SetPlan(t *testing.T) {
	ok := cudadtype.Site{Store: cudadtype.F32, Acc: cudadtype.F64}
	tests := []struct {
		name string
		plan cudadtype.Plan
		err  string
	}{
		{"fp32", qwen35FP32Plan, ""},
		{"missing", cudadtype.Plan{}, `no site "moe.routed"`},
		{"unread", cudadtype.Plan{"moe.routed": ok, "moe.shared": ok}, `"moe.shared" is not read`},
		{"invalid", cudadtype.Plan{"moe.routed": {Store: cudadtype.F32, Acc: cudadtype.BF16}}, "narrower"},
	}
	for _, tt := range tests {
		err := new(qwen35Layer).setPlan(tt.plan)
		if tt.err == "" && err != nil || tt.err != "" && (err == nil || !strings.Contains(err.Error(), tt.err)) {
			t.Errorf("%s: setPlan = %v, want %q", tt.name, err, tt.err)
		}
	}
}
