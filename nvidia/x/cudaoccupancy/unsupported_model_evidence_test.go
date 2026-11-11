package cudaoccupancy_test

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaevidence"
	"github.com/tmc/lib/nvidia/x/cudaoccupancy"
)

func TestUnsupportedSM90ModelEvidencePropagation(t *testing.T) {
	for _, allocation := range []cudaoccupancy.RegisterAllocation{cudaoccupancy.RegisterAllocationPresent, cudaoccupancy.RegisterAllocationCallerSupplied} {
		k := cudaoccupancy.KernelResource{Name: "kernel", Registers: 257, RegisterAllocation: allocation}
		model := k.CalculateDevice(cudaoccupancy.SM90, 160, 0)
		if model.Available {
			t.Fatal("fixture is not unavailable")
		}
		value, err := k.OccupancyValue(evidenceSource(), 160, 0, true)
		if err != nil {
			t.Fatal(err)
		}
		r := value.Record()
		if r.Class != cudaevidence.Unread || r.Number != nil || !strings.Contains(r.Reason, model.UnavailableReason) {
			t.Fatalf("unavailable model became numeric evidence: %+v", r)
		}
		if value.CheckClaim(cudaevidence.Derived, evidenceSource().Identity) == nil {
			t.Fatal("unavailable evidence admitted as derived")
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
			for _, allocation := range []cudaoccupancy.RegisterAllocation{cudaoccupancy.RegisterAllocationPresent, cudaoccupancy.RegisterAllocationCallerSupplied} {
				k := cudaoccupancy.KernelResource{Name: "kernel", Registers: tc.regs, StaticSharedMem: tc.shared, RegisterAllocation: allocation}
				model := k.CalculateDevice(cudaoccupancy.SM90, 160, 0)
				v, err := k.OccupancyValue(evidenceSource(), 160, 0, true)
				if err != nil {
					t.Fatal(err)
				}
				r := v.Record()
				if !model.Available || r.Class != cudaevidence.Derived || r.Number == nil || *r.Number != model.Occupancy || (*r.Number == 0) != tc.wantZero {
					t.Fatalf("valid static evidence changed: %+v, %+v", model, r)
				}
			}
		})
	}
	k := cudaoccupancy.KernelResource{Name: "kernel", Registers: 0, RegisterAllocation: cudaoccupancy.RegisterAllocationAbsent}
	v, err := k.OccupancyValue(evidenceSource(), 160, 0, true)
	if err != nil || v.Record().Class != cudaevidence.Unread || v.Record().Number != nil {
		t.Fatalf("missing metadata changed: %+v, %v", v.Record(), err)
	}
	// Zero-value RegisterAllocation remains the legacy caller-supplied API.
	manual := cudaoccupancy.KernelResource{Name: "kernel", Registers: 119}
	if _, err := manual.Calculate("sm_90", 160, 0); err != nil {
		t.Fatal(err)
	}
	if _, err := cudaoccupancy.CalculateOccupancy("sm_90", 257, 0, 160); err == nil {
		t.Fatal("legacy unsupported static model should return error")
	}
}
