package qualify

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"
)

// decodeSpans generates row_kernel and skinny_gemm spans whose measured
// times are the analytical prediction times the given factors and 10%
// lognormal noise.
func decodeSpans(seed uint64, row, gemm float64) []SpanSample {
	r := rand.New(rand.NewPCG(seed, 1))
	var out []SpanSample
	for _, b := range spanBuckets {
		for _, op := range []struct {
			name   string
			pred   float64
			factor float64
		}{{"row_kernel", 2000, row}, {"skinny_gemm", 2040, gemm}} {
			pred := op.pred * (1 + 0.1*float64(b))
			for range 24 {
				out = append(out, SpanSample{Op: op.name, Bucket: b, PredictedNs: pred, MeasuredNs: pred * op.factor * math.Exp(0.1*r.NormFloat64())})
			}
		}
	}
	return out
}

// TestReselectWithSpansOnlyWhenHeldOutImproves runs the decode FFN beam,
// whose analytical top plan has one row kernel and two GEMMs. Planted row
// kernels at 0.8x and GEMMs at 1.25x their predicted time (no shared bias)
// make plans with more row stages cheaper under the megakernel launch
// model, so the selection must change. The same spans with the
// span-to-kernel assignment shuffled in the training buckets do not cut
// held-out error by MinGain (25%) for any of 20 seeds, so the plan must
// stay. Four of the 20 cut it strictly, by up to 10%, which is why a strict
// improvement is not the gate. The planted fit cuts it 64%. A GEMM-only correction cuts the error
// but scales every candidate's two GEMMs alike, so the plan stays and
// Changed must say so.
func TestReselectWithSpansOnlyWhenHeldOutImproves(t *testing.T) {
	b, root := buildTransformerFFNGraph(4, 256, 256)
	planted := decodeSpans(1, 0.8, 1.25)
	tests := []struct {
		name             string
		samples          []SpanSample
		applied, changed bool
	}{
		{"planted row correction", planted, true, true},
		{"uniform gemm correction", decodeSpans(2, 1, 2), true, false},
	}
	for seed := range uint64(20) {
		tests = append(tests, struct {
			name             string
			samples          []SpanSample
			applied, changed bool
		}{fmt.Sprintf("shuffled control %d", seed), shuffleTraining(planted, seed), false, false})
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cal := NewCalibratedCostModel(nil)
			r, err := ReselectWithSpans(b.G, root, 8, cal, tt.samples, SpanReselectOptions{Held: heldOutLarge, MinGain: 0.25})
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("held-out %.3f -> %.3f; top %s (%.0f ns) -> %s (%.0f ns)", r.HoldOut.Before, r.HoldOut.After, r.Before.PlanSignature, r.Before.EstimatedNs, r.After.PlanSignature, r.After.EstimatedNs)
			gained := r.HoldOut.After <= 0.75*r.HoldOut.Before
			if r.Applied != tt.applied || r.Changed != tt.changed || r.Applied != gained {
				t.Fatalf("applied=%v changed=%v gained=%v, want applied=%v changed=%v", r.Applied, r.Changed, gained, tt.applied, tt.changed)
			}
			if !r.Applied && r.After.PlanSignature != r.Before.PlanSignature {
				t.Fatal("plan changed without a held-out improvement")
			}
			if len(cal.span.Factor) != 0 {
				t.Fatal("re-selection changed the caller's model")
			}
		})
	}
}

func TestSetSpanCalibrationScalesSteps(t *testing.T) {
	b, root := buildTransformerFFNGraph(4, 256, 256)
	base, err := ExtractCalibratedStructuralBeam(b.G, root, 8, NewCalibratedCostModel(nil))
	if err != nil {
		t.Fatal(err)
	}
	cal := NewCalibratedCostModel(nil)
	f := SpanCalibration{Factor: map[string]float64{"skinny_gemm": 2}}
	cal.SetSpanCalibration(f)
	f.Factor["skinny_gemm"] = 100 // The model keeps its own copy.
	got, err := ExtractCalibratedStructuralBeam(b.G, root, 8, cal)
	if err != nil {
		t.Fatal(err)
	}
	// Two GEMM steps near 2043 ns each double: the top plan's estimate
	// grows by their sum, about 4090 ns.
	if d := got[0].EstimatedNs - base[0].EstimatedNs; d < 3900 || d > 4300 {
		t.Fatalf("top estimate %.0f -> %.0f, want about +4090", base[0].EstimatedNs, got[0].EstimatedNs)
	}
	cal.SetSpanCalibration(SpanCalibration{})
	off, err := ExtractCalibratedStructuralBeam(b.G, root, 8, cal)
	if err != nil {
		t.Fatal(err)
	}
	if off[0].EstimatedNs != base[0].EstimatedNs {
		t.Fatalf("zero calibration left estimate %.0f, want %.0f", off[0].EstimatedNs, base[0].EstimatedNs)
	}
}

func TestReselectWithSpansOptions(t *testing.T) {
	b, root := buildTransformerFFNGraph(4, 256, 256)
	for _, opt := range []SpanReselectOptions{{}, {Held: heldOutLarge, MinGain: -0.1}, {Held: heldOutLarge, MinGain: 1}} {
		if _, err := ReselectWithSpans(b.G, root, 8, nil, decodeSpans(1, 0.8, 1.25), opt); err == nil {
			t.Errorf("options %+v accepted", opt)
		}
	}
}

// shuffleTraining permutes span-to-kernel assignment in the training buckets
// only, so the held-out spans scored are the real ones.
func shuffleTraining(samples []SpanSample, seed uint64) []SpanSample {
	out := ShuffleSpanMeasurements(samples, rand.New(rand.NewPCG(seed, 3)))
	for i, s := range samples {
		if heldOutLarge(s.Bucket) {
			out[i] = s
		}
	}
	return out
}
