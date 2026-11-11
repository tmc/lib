package qualify

import (
	"fmt"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
	"github.com/tmc/lib/nvidia/x/ptxasinfo"
)

// cleanLog returns ptxas -v lines for sm_90a with one spill-free,
// 64-register entry per variant.
func cleanLog(vs []cudalower.Variant) string {
	var b strings.Builder
	for _, v := range vs {
		fn := fmt.Sprintf("_Z%d%sv", len(v.Name), v.Name)
		fmt.Fprintf(&b, "ptxas info    : Compiling entry function '%s' for 'sm_90a'\n", fn)
		fmt.Fprintf(&b, "ptxas info    : Function properties for %s\n", fn)
		b.WriteString("    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n")
		b.WriteString("ptxas info    : Used 64 registers, 0 bytes smem, 384 bytes cmem[0]\n")
	}
	return b.String()
}

// cleanReport parses cleanLog(vs).
func cleanReport(t *testing.T, vs []cudalower.Variant) ptxasinfo.Report {
	t.Helper()
	rep, err := ptxasinfo.Parse(strings.NewReader("ptxas info    : 0 bytes gmem\n" + cleanLog(vs)))
	if err != nil {
		t.Fatal(err)
	}
	return *rep
}

func boundsTuner() HopperTuner {
	return HopperTuner{
		Arch: "sm_90a",
		Gate: StaticGate{NoSpills: true, MaxRegisters: 255, MinCTAsPerSM: 1},
		Cost: cudalower.CostConfig{Device: "NVIDIA H200"},
	}
}

// TestTuneShapesUnboundedRouteEmulated tunes a SkinnyGEMM instantiated for
// m <= 4 against a TileGEMM and runs the dispatcher at m = 9, past every
// bucket. The skinny kernel ranks best at the small buckets; if it also
// takes the unbounded route (the last bucket with no shape 0, or shape 0
// ranked at M = 1), its launcher has no case for m = 9 and nothing runs.
func TestTuneShapesUnboundedRouteEmulated(t *testing.T) {
	const n, k, m = 64, 512, 9
	skinny, err := cudalower.SkinnyGEMM{
		Name: "proj_skinny", N: n, K: k, MaxM: 4, Weight: cudalower.WeightBF16, Out: cudalower.F32,
	}.Variant()
	if err != nil {
		t.Fatal(err)
	}
	tile, err := cudalower.TileGEMM{
		Name: "proj_tile", N: n, K: k, Weight: cudalower.WeightBF16, Out: cudalower.F32, BM: 64, BN: 64, Stages: 2,
	}.Variant()
	if err != nil {
		t.Fatal(err)
	}
	vs := []cudalower.Variant{skinny, tile}
	r := rand.New(rand.NewPCG(801, 802))
	w := cudalower.GEMMWeights{BF16: randBF16(r, n*k, 0.05)}
	x := randBF16(r, m*k, 1.0)
	want, err := cudalower.TileGEMM{
		Name: "ref", N: n, K: k, Weight: cudalower.WeightBF16, Out: cudalower.F32, BN: 64,
	}.Reference(m, x, nil, nil, []cudalower.GEMMWeights{w}, nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, shapes := range [][]int{{1, 4}, {1, 0}, {4, 0}} {
		t.Run(fmt.Sprint(shapes), func(t *testing.T) {
			src, winners, _, err := boundsTuner().TuneShapes("proj_tuned", vs, cleanReport(t, vs), shapes)
			if err != nil {
				t.Fatal(err)
			}
			if small := shapes[0]; winners[small].Name != skinny.Name {
				t.Fatalf("shape %d winner is %s, not %s: the test no longer has a bounded kernel in play", small, winners[small].Name, skinny.Name)
			}
			res := runHopperEmu(t, src, fmt.Sprintf("proj_tuned(%d, x, w, out, nullptr)", m),
				hopperEmuBuf{"x", "uint16_t", u16Bytes(x)},
				hopperEmuBuf{"w", "uint16_t", u16Bytes(w.BF16)},
				hopperEmuBuf{"out", "float", poison(4 * m * n)})
			got := bytesF32(res["out"])
			if i, ok := closeTo(got, want, 1e-5, 1e-6); !ok {
				t.Fatalf("m=%d: out[%d] = %g, want %g (winners %v)", m, i, got[i], want[i], winnerNames(winners))
			}
		})
	}
}

func winnerNames(w map[int]cudalower.Variant) map[int]string {
	out := make(map[int]string, len(w))
	for s, v := range w {
		out[s] = v.Name
	}
	return out
}

// TestBuildShapeDispatcherBoundedFallback hands BuildShapeDispatcher a
// SkinnyGEMM bounded at m <= 8 as the winner of the route that serves
// every larger m. It must refuse rather than emit a dispatcher that
// launches nothing for m > 8.
func TestBuildShapeDispatcherBoundedFallback(t *testing.T) {
	skinny, err := cudalower.SkinnyGEMM{Name: "s", N: 64, K: 256, MaxM: 8, Weight: cudalower.WeightBF16, Out: cudalower.F32}.Variant()
	if err != nil {
		t.Fatal(err)
	}
	tile, err := cudalower.TileGEMM{Name: "t", N: 64, K: 256, Weight: cudalower.WeightBF16, Out: cudalower.F32, BN: 64}.Variant()
	if err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		name    string
		shapes  []int
		winners map[int]cudalower.Variant
		ok      bool
	}{
		{"tile_fallback", []int{1, 8}, map[int]cudalower.Variant{1: skinny, 8: tile}, true},
		{"tile_shape0", []int{8, 0}, map[int]cudalower.Variant{8: skinny, 0: tile}, true},
		{"skinny_last_bucket", []int{1, 8}, map[int]cudalower.Variant{1: skinny, 8: skinny}, false},
		{"skinny_shape0", []int{1, 0}, map[int]cudalower.Variant{1: skinny, 0: skinny}, false},
		{"bucket_above_bound", []int{16, 0}, map[int]cudalower.Variant{16: skinny, 0: tile}, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := BuildHopperShapeDispatcher("d", tt.shapes, tt.winners)
			if (err == nil) != tt.ok {
				t.Fatalf("BuildHopperShapeDispatcher = %v, want ok %v", err, tt.ok)
			}
		})
	}
}

// TestTuneShapesPTXASGate requires the static gate to fail closed: an
// empty report and a variant the report does not mention are errors or
// rejections, not passes with zero registers and zero spills.
func TestTuneShapesPTXASGate(t *testing.T) {
	a, err := cudalower.TileGEMM{Name: "proj_a", N: 64, K: 64, Weight: cudalower.WeightBF16, Out: cudalower.F32, BN: 64}.Variant()
	if err != nil {
		t.Fatal(err)
	}
	b, err := cudalower.TileGEMM{Name: "proj_b", N: 64, K: 64, Weight: cudalower.WeightBF16, Out: cudalower.F32, BN: 64, Stages: 3}.Variant()
	if err != nil {
		t.Fatal(err)
	}
	tuner := boundsTuner()
	if _, _, _, err := tuner.TuneShapes("d", []cudalower.Variant{a, b}, ptxasinfo.Report{}, []int{0}); err == nil {
		t.Error("TuneShapes with an empty ptxas report: no error")
	}
	rep := cleanReport(t, []cudalower.Variant{a})
	kept, rejected := tuner.Filter([]cudalower.Variant{a, b}, rep)
	if len(kept) != 1 || kept[0].Name != a.Name {
		t.Errorf("kept %d variants, want only %s", len(kept), a.Name)
	}
	if len(rejected) != 1 || rejected[0].Variant.Name != b.Name || !strings.Contains(rejected[0].Reason(), "no ptxas") {
		t.Errorf("rejected = %+v, want %s with no ptxas entry", rejected, b.Name)
	}
	_, winners, _, err := tuner.TuneShapes("d", []cudalower.Variant{a, b}, rep, []int{0})
	if err != nil {
		t.Fatal(err)
	}
	if winners[0].Name != a.Name {
		t.Errorf("winner = %s, want %s (the only variant ptxas reported)", winners[0].Name, a.Name)
	}
}

// TestDispatcherLastRoute requires a dispatcher to end in an unbounded
// route: with only bounded routes, an m above them launches nothing.
func TestDispatcherLastRoute(t *testing.T) {
	v := Variant{Name: "v", Entry: "v_launch", Params: []string{"int m"}, Source: "inline void v_launch(int m, cudaStream_t stream) {}\n"}
	if _, err := Dispatcher("d", []Route{{Max: 8, Variant: v}}); err == nil {
		t.Error("Dispatcher with only a bounded route: no error")
	}
	if _, err := Dispatcher("d", []Route{{Max: 8, Variant: v}, {Variant: v}}); err != nil {
		t.Errorf("Dispatcher with an unbounded last route: %v", err)
	}
}
