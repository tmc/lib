package qualify

import (
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
)

// TestEstimateCandidateRefusesUnpriceablePlan checks that a beam candidate
// the device cannot price is an error, not a candidate ranked at +Inf.
// The sm_121 arch row has a memory ceiling but no tensor peak, so it
// cannot price a tile GEMM; the GB10 device entry can.
func TestEstimateCandidateRefusesUnpriceablePlan(t *testing.T) {
	tile := &cudalower.Plan{Name: "tile", Kernels: []cudalower.PlanKernel{{
		Tile: &cudalower.TileGEMM{Name: "proj", N: 4096, K: 4096, Weight: cudalower.WeightBF16, Out: cudalower.BF16},
		M:    4096,
	}}}
	noPeak := cudalower.CostConfig{Device: "sm_121"}

	if ns, err := estimateCandidateNs(nil, nil, noPeak); err == nil {
		t.Errorf("estimateCandidateNs(nil plan) = %v, want error", ns)
	}
	if ns, err := estimateCandidateNs(tile, nil, noPeak); err == nil || !strings.Contains(err.Error(), "no tensor peak") {
		t.Errorf("estimateCandidateNs(sm_121) = %v, %v; want no tensor peak error", ns, err)
	}
	if ns, err := estimateCandidateNs(tile, nil, cudalower.CostConfig{Device: "NVIDIA GB10"}); err != nil || math.IsInf(ns, 0) || ns <= 0 {
		t.Errorf("estimateCandidateNs(GB10) = %v, %v; want a finite estimate", ns, err)
	}

	b, root := buildTransformerFFNGraph(64, 128, 128)
	if beam, err := ExtractStructuralPlanBeam(b.G, root, "ffn", cudalower.F32, noPeak, 4); err == nil || !strings.Contains(err.Error(), "no tensor peak") {
		t.Errorf("ExtractStructuralPlanBeam(sm_121) = %d candidates, %v; want no tensor peak error", len(beam), err)
		for _, c := range beam {
			t.Logf("  %s: %v ns", c.Name, c.EstimatedNs)
		}
	}

	cal := NewCalibratedCostModel(nil)
	cal.SetCostConfig(noPeak)
	if beam, err := ExtractCalibratedStructuralBeam(b.G, root, 4, cal); err == nil || !strings.Contains(err.Error(), "no tensor peak") {
		t.Errorf("ExtractCalibratedStructuralBeam(sm_121) = %d candidates, %v; want no tensor peak error", len(beam), err)
	}

	beam, err := ExtractStructuralPlanBeam(b.G, root, "ffn", cudalower.F32, cudalower.CostConfig{Device: "NVIDIA H200"}, 4)
	if err != nil {
		t.Fatal(err)
	}
	for i := range beam {
		beam[i].CostConfig = noPeak
	}
	causal := map[string]KernelObservation{"tile_gemm": {SharedBankConflict: 0.28, WGMMASerialized: true, DeviceSMs: 132}}
	stalls := map[string]StallSample{"tile_gemm": {TotalSamples: 100, MIOThrottle: 35, LongScoreboard: 25}}
	if expanded, err := ExpandBeamWithProfile(beam, causal, stalls, 10); err == nil || !strings.Contains(err.Error(), "no tensor peak") {
		t.Errorf("ExpandBeamWithProfile(sm_121) = %d candidates, %v; want no tensor peak error", len(expanded), err)
	}
}
