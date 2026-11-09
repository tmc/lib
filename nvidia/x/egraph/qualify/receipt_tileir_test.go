package qualify

import (
	"math"
	"testing"
)

// TestPassedTileIRTolerance checks that a receipt claiming Tile IR
// agreement passes only within hoppertileir.Verify's per-element
// tolerance. The old rule accepted any max |diff| below 2e-2.
func TestPassedTileIRTolerance(t *testing.T) {
	base := QualificationReceipt{Name: "k", CUDAValid: true, HazardsChecked: true}
	tests := []struct {
		name     string
		maxAbs   float64
		used     float64
		elements int
		want     bool
	}{
		{"within tolerance", 1e-7, 0.2, 256, true},
		{"at tolerance", 1e-6, 1, 256, true},
		{"1e-3 off, which 2e-2 accepted", 1e-3, 100, 256, false},
		{"just over", 1.1e-6, 1.1, 256, false},
		{"NaN", math.NaN(), math.NaN(), 256, false},
		{"Inf", math.Inf(1), math.Inf(1), 256, false},
		{"no elements", 0, 0, 0, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r := base
			r.TileIRAgreement = true
			r.TileIRMaxAbsDiff, r.TileIRToleranceUsed, r.TileIRElements = tt.maxAbs, tt.used, tt.elements
			if got := r.Passed(); got != tt.want {
				t.Errorf("Passed() = %v, want %v", got, tt.want)
			}
		})
	}
	if !base.Passed() {
		t.Error("receipt without a Tile IR claim failed")
	}
}
