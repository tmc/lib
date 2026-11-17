package sass_test

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/sass"
)

func TestUnsupportedSM90ModelEvidencePropagation(t *testing.T) {
	for _, allocation := range []sass.RegisterAllocation{sass.RegisterAllocationPresent, sass.RegisterAllocationCallerSupplied} {
		k := sass.KernelResource{Name: "kernel", Registers: 257, RegisterAllocation: allocation}
		model := k.CalculateDevice(sass.SM90, 160, 0)
		if model.Available {
			t.Fatal("fixture is not unavailable")
		}
		r, err := k.OccupancyEvidence(testEvidenceSource(), 160, 0, true)
		if err != nil {
			t.Fatal(err)
		}
		if r.Available || r.Number != nil || !strings.Contains(r.Reason, model.UnavailableReason) {
			t.Fatalf("unavailable model became numeric evidence: %+v", r)
		}
	}
}

func TestSupportedSM90ZeroAndManualEvidencePreserved(t *testing.T) {
	for _, tc := range []struct {
		name         string
		regs, shared int
		wantZero     bool
	}{
		{"known zero registers", 0, 0, false},
		{"manual supported registers", 119, 0, false},
		{"known nonfitting shared numeric zero", 32, 232576, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			for _, allocation := range []sass.RegisterAllocation{sass.RegisterAllocationPresent, sass.RegisterAllocationCallerSupplied} {
				k := sass.KernelResource{Name: "kernel", Registers: tc.regs, StaticSharedMem: tc.shared, RegisterAllocation: allocation}
				model := k.CalculateDevice(sass.SM90, 160, 0)
				r, err := k.OccupancyEvidence(testEvidenceSource(), 160, 0, true)
				if err != nil {
					t.Fatal(err)
				}
				if !model.Available || !r.Available || r.Number == nil || *r.Number != model.Occupancy || (*r.Number == 0) != tc.wantZero {
					t.Fatalf("valid static evidence changed: %+v, %+v", model, r)
				}
			}
		})
	}
	k := sass.KernelResource{Name: "kernel", Registers: 0, RegisterAllocation: sass.RegisterAllocationAbsent}
	r, err := k.OccupancyEvidence(testEvidenceSource(), 160, 0, true)
	if err != nil || r.Available || r.Number != nil {
		t.Fatalf("missing metadata changed: %+v, %v", r, err)
	}
	// Zero-value RegisterAllocation remains the legacy caller-supplied API.
	manual := sass.KernelResource{Name: "kernel", Registers: 119}
	if _, err := manual.Calculate("sm_90", 160, 0); err != nil {
		t.Fatal(err)
	}
	if _, err := sass.CalculateOccupancy("sm_90", 257, 0, 160); err == nil {
		t.Fatal("legacy unsupported static model should return error")
	}
}
