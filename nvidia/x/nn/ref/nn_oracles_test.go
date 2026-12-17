package ref_test

import (
	"math"
	"testing"

	"github.com/tmc/lib/nvidia/x/nn/ref"
)

func TestDistinctQ8_1AndFP8Contracts(t *testing.T) {
	x := make([]float32, 32)
	w := make([]float32, 32)
	for i := range 32 {
		x[i] = float32(i-15) * 0.13
		w[i] = 1.0 + float32(i)*0.02
	}

	scaledBlocks, err := ref.RMSNormQ8_1ScaledSum(x, w, 1, 32, 1e-5, true)
	if err != nil {
		t.Fatalf("RMSNormQ8_1ScaledSum: %v", err)
	}
	ds4Blocks, err := ref.DS4RMSQuantQ8_1Unfused(x, w, 1e-5)
	if err != nil {
		t.Fatalf("DS4RMSQuantQ8_1Unfused: %v", err)
	}
	if scaledBlocks[0].D != ds4Blocks[0].D {
		t.Fatalf("scale D mismatch: scaled=%#x ds4=%#x", scaledBlocks[0].D, ds4Blocks[0].D)
	}
	if scaledBlocks[0].Quants != ds4Blocks[0].Quants {
		t.Fatalf("quants mismatch: scaled=%v ds4=%v", scaledBlocks[0].Quants, ds4Blocks[0].Quants)
	}

	// Verify tail-padded DS4 support (cols not divisible by 32).
	tailBlocks, err := ref.DS4RMSQuantQ8_1Unfused(x[:20], w[:20], 1e-5)
	if err != nil || len(tailBlocks) != 1 {
		t.Fatalf("DS4 tail blocks = (%d, %v), want (1, nil)", len(tailBlocks), err)
	}
	for i := 20; i < 32; i++ {
		if tailBlocks[0].Quants[i] != 0 {
			t.Fatalf("tail quant[%d] = %d, want 0", i, tailBlocks[0].Quants[i])
		}
	}

	// Verify OCP E4M3FN vs no-NaN E4M3IEEE at code 0x7f.
	if !math.IsNaN(ref.DecodeFP8E4M3FN(0x7f)) {
		t.Fatal("DecodeFP8E4M3FN(0x7f) expected NaN")
	}
	if got := ref.DecodeFP8E4M3IEEE(0x7f); got != 480.0 {
		t.Fatalf("DecodeFP8E4M3IEEE(0x7f) = %g, want 480.0", got)
	}
	if got := ref.DecodeFP8E4M3FN(ref.EncodeFP8E4M3FN(500.0)); got != 448.0 {
		t.Fatalf("saturated E4M3FN = %g, want 448.0", got)
	}
	if got := ref.DecodeNVFP4E2M1(0x0f); got != -6.0 {
		t.Fatalf("DecodeNVFP4E2M1(0x0f) = %g, want -6.0", got)
	}
}

func TestTreeAttentionAndTopKOracles(t *testing.T) {
	q := []float32{1, 0, 0, 1}
	k := []float32{1, 0, 0, 1}
	v := []float32{2, 4, 6, 8}
	// Node 0 masked completely -> exact zeros; Node 1 attends to 0 and 1.
	out, err := ref.TreeAttentionReference(q, k, v, []uint64{0, 0b11}, 2, 1, 2, 1.0)
	if err != nil {
		t.Fatalf("TreeAttentionReference: %v", err)
	}
	if out[0] != 0 || out[1] != 0 {
		t.Fatalf("masked node output = %v, want [0 0]", out[:2])
	}

	ids, weights := ref.RowTopKSoftmaxFloat64([]float64{1, 4, 4, 2}, nil, 1, 4, 2, true, 0, 1.0)
	if ids[0] != 1 || ids[1] != 2 {
		t.Fatalf("tie-broken top-2 ids = %v, want [1 2]", ids)
	}
	if math.Abs(weights[0]-0.5) > 1e-12 || math.Abs(weights[1]-0.5) > 1e-12 {
		t.Fatalf("normalized weights = %v, want [0.5 0.5]", weights)
	}
}

func TestScaledFP8GEMVSpecialValues(t *testing.T) {
	got := ref.ScaledFP8GEMVFloat64([]float32{1}, []byte{0x7e, 0x7f, 0xfe, 0xff}, []float32{1, 1, 1, 1}, 1, 4)
	if got[0] != 448 || !math.IsNaN(float64(got[1])) || got[2] != -448 || !math.IsNaN(float64(got[3])) {
		t.Fatalf("scaled E4M3FN values = %v, want [448 NaN -448 NaN]", got)
	}
}
