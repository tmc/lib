package obsevidence_test

import (
	"encoding/json"
	"reflect"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
	"github.com/tmc/lib/nvidia/x/obs/diag"

	// Supplied ordinary host records exercise adapters, not GPU source authenticity.
	"github.com/tmc/lib/nvidia/x/obs/diag/obsevidence"
)

func TestOccupancyAndPressureRemainClassified(t *testing.T) {
	source := obsevidence.EvidenceSource{Identity: identity(), Producer: "supplied host records", Locator: "original83/adapter"}
	resource := sass.KernelResource{Name: "kernel", Registers: 32}
	occupied, err := diag.OccupancyValue(resource, source, 128, 0, true)
	if err != nil {
		t.Fatal(err)
	}
	rows, err := sass.ParseLifeRangeCount(strings.NewReader("Function : kernel\n/*0000*/ MOV R1, R2; // | 7 | 0 | 0 | 0 |\n/*0010*/ EXIT; // | 0 | 0 | 0 | 0 |\n"))
	if err != nil {
		t.Fatal(err)
	}
	pressure, err := diag.PeakGPRValue(rows, source)
	if err != nil {
		t.Fatal(err)
	}
	unknownOccupancy, err := diag.OccupancyValue(resource, source, 128, 0, false)
	if err != nil {
		t.Fatal(err)
	}
	unknownPressure, err := diag.PeakGPRValue(nil, source)
	if err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct {
		name  string
		value obsevidence.EvidenceValue
		known bool
	}{
		{"occupancy", occupied, true}, {"pressure", pressure, true}, {"missing occupancy", unknownOccupancy, false}, {"missing pressure", unknownPressure, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			r := tt.value.Record()
			if tt.known {
				if r.Class != obsevidence.Derived || r.Number == nil || r.Source != source || r.Basis == "" {
					t.Fatalf("adapter=%+v", r)
				}
				if err := tt.value.CheckClaim(obsevidence.Derived, source.Identity); err != nil {
					t.Fatal(err)
				}
				if tt.value.CheckClaim(obsevidence.EvidenceMeasured, source.Identity) == nil {
					t.Fatal("adapter promoted to measured")
				}
				other := source.Identity
				other.ArtifactDigest = strings.Repeat("f", 64)
				if tt.value.CheckClaim(obsevidence.Derived, other) == nil {
					t.Fatal("adapter accepted foreign artifact")
				}
			} else if r.Class != obsevidence.Unread || r.Number != nil || r.Reason == "" {
				t.Fatalf("unavailable=%+v", r)
			}
			data, err := json.Marshal(tt.value)
			if err != nil {
				t.Fatal(err)
			}
			round, err := obsevidence.DecodeEvidence(data)
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(round.Record(), r) {
				t.Fatalf("JSON lost typed fields: %s", data)
			}
		})
	}
	if !strings.Contains(occupied.Record().Basis, "not runtime occupancy") || !strings.Contains(pressure.Record().Basis, "not allocated registers or spill proof") {
		t.Fatal("adapter scope caveats absent")
	}
	if *pressure.Record().Number != 7 {
		t.Fatal("pressure did not use parsed exact entry")
	}
	item := advise.Item{Rule: "occupancy", Location: advise.Location{Kernel: "kernel"}, EvidenceLevel: advise.EvidenceSuspected, ShareOfProfile: 25}
	item, err = item.WithShareEvidence(source, true, "supplied device duration divided by supplied profile total")
	if err != nil {
		t.Fatal(err)
	}
	data, err := json.Marshal(item)
	if err != nil {
		t.Fatal(err)
	}
	var round advise.Item
	if err := json.Unmarshal(data, &round); err != nil {
		t.Fatal(err)
	}
	if round.ClassifiedShare == nil || round.ClassifiedShare.Record().Class != obsevidence.Inferred || round.CheckEvidenceClaim(obsevidence.Inferred, source.Identity) != nil || round.CheckEvidenceClaim(obsevidence.EvidenceMeasured, source.Identity) == nil {
		t.Fatalf("profile classification lost: %s", data)
	}
}
