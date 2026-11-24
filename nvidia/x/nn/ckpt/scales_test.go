package ckpt

import (
	"math"
	"slices"
	"testing"
)

func TestValidateScales(t *testing.T) {
	t.Run("valid singleton and per-head max reduction", func(t *testing.T) {
		got, err := ValidateScales([]ScaleSpec{
			{Name: "q_scale", Singleton: true, Values: []float32{0.5}},
			{Name: "k_scale", Singleton: false, Values: []float32{0.25, 1.75, 0.5}},
		})
		if err != nil {
			t.Fatalf("ValidateScales failed: %v", err)
		}
		if got["q_scale"] != 0.5 {
			t.Errorf("q_scale = %v, want 0.5", got["q_scale"])
		}
		if got["k_scale"] != 1.75 {
			t.Errorf("k_scale = %v, want 1.75 (max reduction)", got["k_scale"])
		}
	})

	negZero := float32(math.Copysign(0, -1))
	invalid := []struct {
		name  string
		specs []ScaleSpec
	}{
		{"empty name", []ScaleSpec{{Name: "", Values: []float32{1}}}},
		{"duplicate name", []ScaleSpec{{Name: "a", Values: []float32{1}}, {Name: "a", Values: []float32{2}}}},
		{"empty values", []ScaleSpec{{Name: "a", Values: nil}}},
		{"singleton with 2 values", []ScaleSpec{{Name: "a", Singleton: true, Values: []float32{1, 2}}}},
		{"zero scale", []ScaleSpec{{Name: "a", Values: []float32{0}}}},
		{"negative zero scale", []ScaleSpec{{Name: "a", Values: []float32{negZero}}}},
		{"negative scale", []ScaleSpec{{Name: "a", Values: []float32{1, -0.1}}}},
		{"NaN scale", []ScaleSpec{{Name: "a", Values: []float32{float32(math.NaN())}}}},
		{"+Inf scale", []ScaleSpec{{Name: "a", Values: []float32{float32(math.Inf(1))}}}},
		{"-Inf scale", []ScaleSpec{{Name: "a", Values: []float32{float32(math.Inf(-1))}}}},
	}
	for _, tc := range invalid {
		t.Run(tc.name, func(t *testing.T) {
			if got, err := ValidateScales(tc.specs); err == nil {
				t.Fatalf("ValidateScales(%s) = %v, nil; want error", tc.name, got)
			}
		})
	}
}

func TestPairAccumulator(t *testing.T) {
	var acc PairAccumulator[string]

	// Weight arrives first, then scale.
	if _, _, ready := acc.Add("layer0.wk", false, "W0"); ready {
		t.Fatal("expected ready=false when only weight arrived")
	}
	if p := acc.Pending(); !slices.Equal(p, []string{"layer0.wk"}) {
		t.Fatalf("Pending = %v, want [layer0.wk]", p)
	}
	w, s, ready := acc.Add("layer0.wk", true, "S0")
	if !ready || w != "W0" || s != "S0" {
		t.Fatalf("Add = (%q, %q, %v), want (W0, S0, true)", w, s, ready)
	}

	// Scale arrives first, then weight.
	if _, _, ready := acc.Add("layer1.wk", true, "S1"); ready {
		t.Fatal("expected ready=false when only scale arrived")
	}
	w, s, ready = acc.Add("layer1.wk", false, "W1")
	if !ready || w != "W1" || s != "S1" {
		t.Fatalf("Add = (%q, %q, %v), want (W1, S1, true)", w, s, ready)
	}

	// Stranded halves are reported in sorted order.
	acc.Add("layer3.wk", false, "W3")
	acc.Add("layer2.wk", true, "S2")
	if p := acc.Pending(); !slices.Equal(p, []string{"layer2.wk", "layer3.wk"}) {
		t.Fatalf("Pending = %v, want [layer2.wk layer3.wk]", p)
	}
}
