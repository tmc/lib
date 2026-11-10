package pdcost

import (
	"math"
	"math/rand/v2"
	"strings"
	"testing"
)

var termSources = []Source{{"synthetic-term", strings.Repeat("e", 64)}}

func noisy(r *rand.Rand, v, noise float64) float64 { return v * (1 + noise*(2*r.Float64()-1)) }

func TestContention(t *testing.T) {
	r := rand.New(rand.NewPCG(3, 4))
	var alone, contended, computeOnly []float64
	for range 21 {
		alone = append(alone, noisy(r, 10, .01))
		contended = append(contended, noisy(r, 14, .01))
		computeOnly = append(computeOnly, noisy(r, 10, .01))
	}
	pred := Prediction{HostMS: .5, OpMS: map[string]float64{"attention": 3, "gemm": 6}, StepMS: 9.5}
	for _, tt := range []struct {
		name      string
		contended []float64
		factor    float64
	}{
		{"saturating prefill", contended, 1.4},
		// The compute-only prefill arm is the positive control: its
		// predicted slowdown must fall to the no-contention value.
		{"compute-only prefill", computeOnly, 1},
	} {
		t.Run(tt.name, func(t *testing.T) {
			c, err := FitContention("gc25", MeasurementSynthetic, termSources, alone, tt.contended)
			if err != nil {
				t.Fatal(err)
			}
			if math.Abs(c.Factor-tt.factor) > .02 {
				t.Fatalf("factor %g, want %g", c.Factor, tt.factor)
			}
			got, err := c.Apply(pred)
			if err != nil {
				t.Fatal(err)
			}
			want := pred.HostMS + c.Factor*(pred.StepMS-pred.HostMS)
			if math.Abs(got.StepMS-want) > 1e-9 || got.HostMS != pred.HostMS {
				t.Fatalf("applied step %g host %g, want %g host %g", got.StepMS, got.HostMS, want, pred.HostMS)
			}
			if pred.OpMS["gemm"] != 6 {
				t.Fatal("Apply modified its input")
			}
		})
	}
	if _, err := FitContention("gc25", MeasurementDerived, termSources, alone, contended); err == nil || !strings.Contains(err.Error(), "derived") {
		t.Fatalf("accepted a derived contention term: %v", err)
	}
	if _, err := FitContention("gc25", MeasurementSynthetic, termSources, alone, nil); err == nil {
		t.Fatal("accepted contention without contended steps")
	}
}

// TestTransferDoubling plants a 50 us latency and 12 GB/s handoff. The fit
// predicts each of three sizes within 15% of the planted p50, and doubling
// the bytes moves prediction and planted value by amounts within 15%.
func TestTransferDoubling(t *testing.T) {
	const latency, msPerByte = .05, 1 / 12e6
	planted := func(b int64) float64 { return latency + msPerByte*float64(b) }
	r := rand.New(rand.NewPCG(5, 6))
	sizes := []int64{1 << 20, 4 << 20, 16 << 20}
	var samples []TransferSample
	for _, b := range sizes {
		for range 9 {
			samples = append(samples, TransferSample{b, noisy(r, planted(b), .02)})
		}
	}
	tr, err := FitTransfer(MeasurementSynthetic, termSources, samples)
	if err != nil {
		t.Fatal(err)
	}
	for _, b := range sizes {
		ms, extrapolated, err := tr.Predict(b)
		if err != nil || extrapolated {
			t.Fatalf("Predict(%d) = %g, %v, %v", b, ms, extrapolated, err)
		}
		if e := math.Abs(ms-planted(b)) / planted(b); e > .15 {
			t.Errorf("%d bytes: predicted %g, planted %g", b, ms, planted(b))
		}
	}
	base, _, _ := tr.Predict(8 << 20)
	doubled, _, _ := tr.Predict(16 << 20)
	moved, want := doubled-base, planted(16<<20)-planted(8<<20)
	if math.Abs(moved-want)/want > .15 {
		t.Fatalf("doubling moved prediction %g ms, planted %g ms", moved, want)
	}
	if _, extrapolated, _ := tr.Predict(64 << 20); !extrapolated {
		t.Fatal("unmarked transfer extrapolation")
	}
	if _, err := FitTransfer(MeasurementSynthetic, termSources, samples[:9]); err == nil {
		t.Fatal("fitted a transfer from one size")
	}
	if _, err := FitTransfer(MeasurementDerived, termSources, samples); err == nil {
		t.Fatal("accepted a derived transfer term")
	}
}
