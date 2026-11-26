package kernelfuzz

import (
	"encoding/json"
	"fmt"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cuptix/benchfmt"
)

func TestImportCudaprofCompare(t *testing.T) {
	src, err := os.ReadFile("../../cudaprof/testdata/compare/fused-ops.json")
	if err != nil {
		t.Fatal(err)
	}
	g, err := ImportCudaprofReceipt(src, nil, "layernorm")
	if err != nil || g.BaselineMedianNs != 20 || g.CandidateMedianNs != 10 || g.ABBAConsistent ||
		!strings.Contains(g.ConsistencyNote, "no ordered ABBA") {
		t.Fatalf("compare import: %+v %v", g, err)
	}
	for _, src := range []string{
		`{"base":`,
		`{"base":{},"target":{},"ops":[{"op":"k","base_median_ns":100}]}`,
		`{"base":{},"target":{},"ops":[{"op":"k","base_median_ns":100,"target_median_ns":-1}]}`,
	} {
		if _, err := ImportCudaprofReceipt([]byte(src), nil, "k"); err == nil {
			t.Fatalf("accepted invalid comparison %s", src)
		}
	}
}

func TestImportABBARun(t *testing.T) {
	const advice = `{"items":[{"rule":"local_memory_spill","severity":"warning","category":"kernel","location":{"kernel":"k"},"finding":"Local loads and stores are present.","actionable_recommendation":"Review register pressure."}]}`
	for _, tc := range []struct {
		name            string
		order           string
		ns              []float64
		missingMetadata bool
		want            string
	}{
		{"accepted", "ABBA", []float64{200, 100, 110, 220}, false, Accepted},
		{"inconsistent", "ABBA", []float64{200, 100, 240, 220}, false, RejectedInconsistent},
		{"wrong-order", "ABAB", []float64{200, 100, 220, 100}, false, RejectedInconsistent},
		{"too-few", "AB", []float64{200, 100}, false, RejectedInconsistent},
		{"unqualified", "ABBA", []float64{200, 100, 110, 220}, true, RejectedInconsistent},
		{"regression", "ABBA", []float64{100, 200, 220, 110}, false, RejectedRegression},
	} {
		t.Run(tc.name, func(t *testing.T) {
			run := benchfmt.Run{Version: 1}
			for i, ns := range tc.ns {
				prov := map[string]string{"arm": string(tc.order[i]), "device_name": "test device", "driver_version": "580.1", "cuda_version": "13.0"}
				if tc.missingMetadata {
					delete(prov, "cuda_version")
				}
				total := ns * 2
				run.Samples = append(run.Samples, benchfmt.Sample{
					Name: "BenchmarkKernel", ID: fmt.Sprintf("trial-%d", i), Source: "timing.json", Operations: 2, Scope: "isolated", Provenance: prov,
					Measurements: []benchfmt.Measurement{{Unit: "gpu-ns/op", Value: &total, Basis: "total", Kind: "device-elapsed"}},
				})
			}
			b, err := json.Marshal(run)
			if err != nil {
				t.Fatal(err)
			}
			g, err := ImportCudaprofReceipt(b, []byte(advice), "k")
			if err != nil {
				t.Fatal(err)
			}
			e, err := EvaluateCandidate(t.Context(), hillRequest("ret;"), g)
			if err != nil || e.Verdict != tc.want {
				t.Fatalf("verdict %s, want %s: %+v %v", e.Verdict, tc.want, g, err)
			}
			if !slices.Equal(g.AdviseTopCauses, []string{"local_memory_spill: Local loads and stores are present."}) {
				t.Fatalf("unexpected findings %v", g.AdviseTopCauses)
			}
			if tc.want == Accepted && (g.BaselineMedianNs != 210 || g.CandidateMedianNs != 105 ||
				g.SpeedupPct != 50 || g.DeviceName != "test device" || g.DriverVersion != "580.1" || g.CUDAVersion != "13.0") {
				t.Fatalf("unexpected GPU receipt %+v", g)
			}
		})
	}
}
