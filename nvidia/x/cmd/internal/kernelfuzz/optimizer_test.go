package kernelfuzz

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/ir/contract"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
	"github.com/tmc/lib/nvidia/x/obs/cuptix/benchfmt"
)

func TestEvaluateOptimizer(t *testing.T) {
	for _, tc := range []struct {
		name   string
		want   string
		reason string
	}{
		{"relieved", Accepted, ""},
		{"still-limited", RejectedLimiter, "changed limiter"},
		{"missing-signal", RejectedLimiter, "comparable measurements"},
		{"missing-report", RejectedLimiter, "matching limiter report digest"},
		{"mismatched-device", RejectedLimiter, "device, target, or kernel"},
		{"missing-validity", RejectedLimiter, "capture validity"},
		{"unbound-report", RejectedLimiter, "matching limiter report digest"},
		{"unbound-artifact", RejectedLimiter, "checked candidate artifact digest"},
		{"unbound-baseline", RejectedLimiter, "consistent baseline artifact digest"},
		{"mixed-baseline", RejectedLimiter, "consistent baseline artifact digest"},
		{"timing-regression", RejectedRegression, "did not improve"},
		{"host-rejection", RejectedHostGate, "unsupported_target_arch"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			req := hillRequest("ret;")
			var baseline, candidate [][]byte
			run := benchfmt.Run{Version: 1}
			for i, ns := range []float64{200, 100, 101, 201} {
				arm := string("ABBA"[i])
				device := "test device"
				if tc.name == "mismatched-device" && arm == "B" {
					device = "other device"
				}
				metrics := map[string]float64{
					"gpu__time_duration.sum":                              ns,
					"dram__throughput.avg.pct_of_peak_sustained_elapsed":  95,
					"smsp__issue_active.avg.pct_of_peak_sustained_active": 35,
				}
				if arm == "B" && tc.name != "still-limited" {
					metrics["dram__throughput.avg.pct_of_peak_sustained_elapsed"] = 30
					metrics["smsp__issue_active.avg.pct_of_peak_sustained_active"] = 95
				}
				if arm == "B" && tc.name == "missing-signal" {
					delete(metrics, "dram__throughput.avg.pct_of_peak_sustained_elapsed")
				}
				var validity *advise.Validity
				if tc.name != "missing-validity" {
					validity = &advise.Validity{
						LivenessControls: advise.ValidityLivenessControls{Passed: 2},
						Contention:       advise.ValidityContention{Status: "uncontended"},
					}
				}
				v, err := limiter.Diagnose(limiter.Input{Kernel: "k", Device: device, Arch: req.TargetArch, Metrics: metrics})
				if err != nil {
					t.Fatal(err)
				}
				report, err := json.Marshal(struct {
					KernelName string           `json:"kernel_name"`
					DeviceName string           `json:"device_name"`
					Arch       string           `json:"arch"`
					Validity   *advise.Validity `json:"validity"`
					Limiter    *limiter.Verdict `json:"limiter"`
				}{"k", device, req.TargetArch, validity, v})
				if err != nil {
					t.Fatal(err)
				}
				prov := map[string]string{
					"arm": arm, "device_name": "test device", "driver_version": "580.1", "cuda_version": "13.0",
					"limiter_report_sha256": contract.SHA256Hex(report),
				}
				if arm == "A" && tc.name != "unbound-baseline" {
					prov["ptx_sha256"] = contract.SHA256Hex([]byte("baseline PTX identity"))
					if i == 3 && tc.name == "mixed-baseline" {
						prov["ptx_sha256"] = contract.SHA256Hex([]byte("different baseline PTX identity"))
					}
				}
				if arm == "B" && tc.name != "unbound-artifact" {
					prov["ptx_sha256"] = contract.SHA256Hex(req.PTX)
				}
				if tc.name == "unbound-report" && arm == "B" {
					delete(prov, "limiter_report_sha256")
				}
				if arm == "A" {
					baseline = append(baseline, report)
				} else if tc.name != "missing-report" {
					candidate = append(candidate, report)
				}
				if tc.name == "timing-regression" && arm == "B" {
					ns += 150
				}
				run.Samples = append(run.Samples, benchfmt.Sample{
					Name: "BenchmarkKernel", ID: fmt.Sprint(i), Source: "timing.json", Operations: 1, Scope: "isolated", Provenance: prov,
					Measurements: []benchfmt.Measurement{{Unit: "gpu-ns/op", Value: &ns, Basis: "total", Kind: "device-elapsed"}},
				})
			}
			bench, err := json.Marshal(run)
			if err != nil {
				t.Fatal(err)
			}
			if tc.name == "host-rejection" {
				req.TargetArch = "invalid"
				bench = []byte("malformed")
			}
			e, err := EvaluateOptimizerCandidate(t.Context(), req, bench, nil, baseline, candidate)
			if err != nil || e.Verdict != tc.want || !strings.Contains(e.Reason, tc.reason) {
				t.Fatalf("got %s (%s), want %s (%s): %v", e.Verdict, e.Reason, tc.want, tc.reason, err)
			}
			if tc.want == Accepted && (e.Optimizer.Comparison.Base != limiter.MemoryBandwidth ||
				e.Optimizer.Comparison.Candidate != limiter.Issue || len(e.Optimizer.BaselineActions) == 0 ||
				e.Optimizer.CandidateArtifactSHA256 != contract.SHA256Hex(req.PTX) ||
				e.Optimizer.BaselineArtifactSHA256 != contract.SHA256Hex([]byte("baseline PTX identity"))) {
				t.Fatalf("missing comparison or actions: %+v", e.Optimizer)
			}
			path := filepath.Join(t.TempDir(), "ledger.jsonl")
			if err := AppendLedger(path, e); err != nil {
				t.Fatal(err)
			}
			entries, err := ReadLedger(path)
			if err != nil || len(entries) != 1 {
				t.Fatalf("invalid ledger: %+v %v", entries, err)
			}
			_, ok := BestAccepted(entries)
			if ok != (tc.want == Accepted) {
				t.Fatalf("best selected=%t for %s", ok, tc.want)
			}
			if tc.want == Accepted {
				entries[0].Optimizer.CandidateArtifactSHA256 = contract.SHA256Hex([]byte("other candidate"))
				if _, ok := BestAccepted(entries); ok {
					t.Fatal("selected candidate with a mismatched artifact digest")
				}
				badLedger, err := json.Marshal(entries[0])
				if err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(path, append(badLedger, '\n'), 0o600); err != nil {
					t.Fatal(err)
				}
				if _, err := ReadLedger(path); err == nil {
					t.Fatal("read accepted optimizer entry with mismatched artifact digest")
				}
			}

		})
	}
}

func TestOptimizerNonFinite(t *testing.T) {
	v := &limiter.Verdict{Limiter: limiter.Issue, Confidence: 1, Scores: []limiter.Score{{Limiter: limiter.Issue, Score: 1}},
		Evidence: []limiter.Evidence{{Name: "duration", Unit: "ns", Value: math.Inf(1)}}}
	if err := validateOptimizerVerdict(v); err == nil {
		t.Fatal("accepted infinite duration")
	}
}
