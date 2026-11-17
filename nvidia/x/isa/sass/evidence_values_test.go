package sass_test

import (
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/sass"
)

func testEvidenceSource() sass.EvidenceSource {
	d := strings.Repeat("1", 64)
	return sass.EvidenceSource{
		Identity: sass.EvidenceIdentity{ArtifactDigest: d, Entry: "kernel", Target: "sm_90", CompilerKey: d, WorkloadKey: d},
		Producer: "compiled fixture",
		Locator:  "kernel record",
	}
}

func TestPeakGPREvidenceClassificationAndIdentity(t *testing.T) {
	rows, err := sass.ParseLifeRangeCount(strings.NewReader("Function : kernel\n/*0000*/ MOV R1, R2; // | 2 | 0 | 0 | 0 |\n/*0010*/ EXIT; // | 0 | 0 | 0 | 0 |\n"))
	if err != nil {
		t.Fatal(err)
	}
	source := testEvidenceSource()
	rec, err := sass.PeakGPREvidence(rows, source)
	if err != nil {
		t.Fatal(err)
	}
	if !rec.Available || rec.Number == nil || *rec.Number != 2 {
		t.Fatalf("parsed peak = %+v, want 2", rec)
	}
	absent, err := sass.PeakGPREvidence(nil, source)
	if err != nil {
		t.Fatal(err)
	}
	if absent.Available || absent.Number != nil || absent.Reason == "" {
		t.Fatalf("missing metadata = %+v", absent)
	}
	for _, field := range []string{"digest", "producer", "locator"} {
		bad := source
		switch field {
		case "digest":
			bad.Identity.ArtifactDigest = "bad"
		case "producer":
			bad.Producer = ""
		case "locator":
			bad.Locator = ""
		}
		if _, err := sass.PeakGPREvidence(nil, bad); err == nil {
			t.Errorf("invalid %s accepted", field)
		}
	}
}

func TestPressureEvidenceZeroAndAbsentAreDistinct(t *testing.T) {
	source := testEvidenceSource()
	rows := map[string]map[uint64]sass.RegisterPressure{"kernel": {0: {GPR: 0}}}
	rec, err := sass.PeakGPREvidence(rows, source)
	if err != nil {
		t.Fatal(err)
	}
	if !rec.Available || rec.Number == nil || *rec.Number != 0 {
		t.Fatalf("zero = %+v", rec)
	}
	source.Identity.Entry = "other"
	rec, err = sass.PeakGPREvidence(rows, source)
	if err != nil {
		t.Fatal(err)
	}
	if rec.Available || rec.Number != nil {
		t.Fatal("other entry silently joined")
	}
	source = testEvidenceSource()
	rows["kernel"][0] = sass.RegisterPressure{GPR: -1}
	if _, err = sass.PeakGPREvidence(rows, source); err == nil {
		t.Fatal("negative pressure accepted")
	}
}

func TestOccupancyEvidenceClassificationAndBounds(t *testing.T) {
	k := sass.KernelResource{Name: "kernel", Registers: 32}
	source := testEvidenceSource()
	rec, err := k.OccupancyEvidence(source, 128, 0, true)
	if err != nil {
		t.Fatal(err)
	}
	report, err := k.Calculate(source.Identity.Target, 128, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !rec.Available || rec.Number == nil || *rec.Number != report.Occupancy || *rec.Number <= 0 {
		t.Fatalf("occupancy = %+v, want %g", rec, report.Occupancy)
	}
	absent, err := k.OccupancyEvidence(source, 128, 0, false)
	if err != nil {
		t.Fatal(err)
	}
	if absent.Available || absent.Number != nil || absent.Reason == "" {
		t.Fatalf("missing metadata = %+v", absent)
	}
	for _, badK := range []sass.KernelResource{{Name: "other", Registers: 32}, {Name: "kernel", Registers: -1}, {Name: "kernel", StaticSharedMem: -1}} {
		if _, err := badK.OccupancyEvidence(source, 128, 0, true); err == nil {
			t.Errorf("invalid resources accepted: %+v", badK)
		}
	}
	for _, tc := range []struct {
		name                                string
		registers, shared, dynamic, threads int
	}{
		{"register multiplication", math.MaxInt, 0, 0, 128},
		{"register rounding", math.MaxInt / 32, 0, 0, 128},
		{"block register multiplication", math.MaxInt / 64, 0, 0, 128},
		{"shared addition", 32, math.MaxInt, 1, 128},
		{"shared rounding", 32, math.MaxInt, 0, 128},
		{"dynamic rounding", 32, 0, math.MaxInt, 128},
		{"excessive threads", 32, 0, 0, 1025},
		{"maximum threads", 32, 0, 0, math.MaxInt},
	} {
		t.Run(tc.name, func(t *testing.T) {
			rk := sass.KernelResource{Name: "kernel", Registers: tc.registers, StaticSharedMem: tc.shared}
			for _, known := range []bool{false, true} {
				if _, err := rk.OccupancyEvidence(testEvidenceSource(), tc.threads, tc.dynamic, known); err == nil {
					t.Fatalf("unsafe arithmetic accepted known=%t", known)
				}
			}
		})
	}
}
