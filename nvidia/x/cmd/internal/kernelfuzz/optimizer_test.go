package kernelfuzz

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cmd/internal/windowattest"
	"github.com/tmc/lib/nvidia/x/ir/contract"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/stallmap"
	"github.com/tmc/lib/nvidia/x/obs/cuptix/benchfmt"
)

func TestEvaluateOptimizer(t *testing.T) {
	for _, tc := range []struct {
		name   string
		want   string
		reason string
	}{
		{"relieved", Accepted, ""},
		{"proposal-feedback", PendingGPU, "independent site window"},
		{"proposal-wrong-baseline", PendingGPU, "independent site window"},
		{"still-limited", RejectedLimiter, "changed limiter"},
		{"missing-signal", RejectedLimiter, "comparable measurements"},
		{"missing-report", RejectedLimiter, "matching limiter report digest"},
		{"mismatched-device", RejectedLimiter, "device, target, or kernel"},
		{"missing-validity", RejectedLimiter, "capture validity"},
		{"unbound-report", RejectedLimiter, "matching limiter report digest"},
		{"unbound-artifact", RejectedLimiter, "checked candidate artifact digest"},
		{"unaudited-baseline-cubin", RejectedLimiter, "did not check a candidate cubin"},
		{"unaudited-candidate-cubin", RejectedLimiter, "did not check a candidate cubin"},
		{"unbound-baseline", RejectedLimiter, "consistent baseline artifact digest"},
		{"mixed-baseline", RejectedLimiter, "consistent baseline artifact digest"},
		{"timing-regression", RejectedRegression, "did not improve"},
		{"host-rejection", RejectedHostGate, "unsupported_target_arch"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			req := hillRequest("ret;")
			var baseline, candidate [][]byte
			var plan *OptimizerPlan
			planTest := strings.HasPrefix(tc.name, "proposal-")
			basePTXSHA256 := contract.SHA256Hex([]byte("baseline PTX identity"))
			wantBase := limiter.MemoryBandwidth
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
				input := limiter.Input{Kernel: "k", Device: device, Arch: req.TargetArch, Metrics: metrics}
				if planTest {
					metrics["dram__throughput.avg.pct_of_peak_sustained_elapsed"] = 5
					metrics["sm__warps_active.avg.pct_of_peak_sustained_active"] = 85
					if arm == "A" {
						metrics["sm__warps_active.avg.pct_of_peak_sustained_active"] = 8
						metrics["smsp__issue_active.avg.pct_of_peak_sustained_active"] = 10
						input.Stalls = map[string]uint64{"long_scoreboard": 800, "selected": 100}
					}
					wantBase = limiter.Occupancy
				}
				v, err := limiter.Diagnose(input)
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
				if planTest && i == 0 {
					cubin := []byte("retained cubin fixture")
					m := stallmap.Map{Schema: stallmap.Schema, Kernel: "k", Arch: req.TargetArch,
						CubinSHA256: contract.SHA256Hex(cubin), Lines: []stallmap.Line{{Samples: 10}, {Samples: 90}}}
					stalls, err := json.Marshal(m)
					if err != nil {
						t.Fatal(err)
					}
					plan, err = ProposeOptimizerCandidate(t.Context(), req, report, stalls, cubin, 48, []string{"-manifest", "experiment.json"})
					if err != nil || plan.Candidate.Verdict != PendingGPU || !strings.Contains(plan.CandidatePTX, ".maxnreg 48") ||
						plan.HotLine == nil || plan.HotLine.Samples != 90 || plan.CampaignArgs[1] != "experiment.json" {
						t.Fatalf("proposal: %+v, %v", plan, err)
					}
					parent, err := EvaluateCandidate(t.Context(), req, nil)
					if err != nil || parent.CandidateID != plan.Candidate.ParentID || parent.CandidateID == plan.Candidate.CandidateID {
						t.Fatalf("proposal parent: %+v, %v", parent, err)
					}
					if _, err := plan.Evaluate(t.Context(), req, nil, nil, nil, nil); err == nil {
						t.Fatal("proposal accepted a different PTX request")
					}
					if tc.name == "proposal-feedback" {
						basePTXSHA256 = contract.SHA256Hex(req.PTX)
					}
					req.PTX = []byte(plan.CandidatePTX)
				}
				prov := map[string]string{
					"arm": arm, "device_name": "test device", "driver_version": "580.1", "cuda_version": "13.0",
					"limiter_report_sha256": contract.SHA256Hex(report),
				}
				if arm == "A" && tc.name != "unbound-baseline" {
					prov["ptx_sha256"] = basePTXSHA256
					if i == 3 && tc.name == "mixed-baseline" {
						prov["ptx_sha256"] = contract.SHA256Hex([]byte("different baseline PTX identity"))
					}
				}
				if arm == "B" && tc.name != "unbound-artifact" {
					prov["ptx_sha256"] = contract.SHA256Hex(req.PTX)
				}
				if tc.name == "unaudited-baseline-cubin" && arm == "A" || tc.name == "unaudited-candidate-cubin" && arm == "B" {
					prov["cubin_sha256"] = contract.SHA256Hex([]byte("distinct alleged image"))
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
			legacy := e
			if plan != nil {
				relabeled := *plan
				relabeled.Candidate.ParentID = contract.SHA256Hex([]byte("unrelated parent"))
				if _, err := relabeled.Evaluate(t.Context(), req, bench, nil, baseline, candidate); err == nil || !strings.Contains(err.Error(), "parent") {
					t.Fatalf("relabeled proposal: %v", err)
				}
				e, err = plan.Evaluate(t.Context(), req, bench, nil, baseline, candidate)
				if err == nil && e.ParentID != plan.Candidate.ParentID {
					t.Fatalf("feedback parent = %q, want %q", e.ParentID, plan.Candidate.ParentID)
				}
			}
			if err != nil || e.Verdict != tc.want || !strings.Contains(e.Reason, tc.reason) {
				t.Fatalf("got %s (%s), want %s (%s): %v", e.Verdict, e.Reason, tc.want, tc.reason, err)
			}
			if tc.want == Accepted && (e.Optimizer.Comparison.Base != wantBase ||
				e.Optimizer.Comparison.Candidate != limiter.Issue || len(e.Optimizer.BaselineActions) == 0 ||
				e.Optimizer.CandidateArtifactSHA256 != contract.SHA256Hex(req.PTX) ||
				e.Optimizer.BaselineArtifactSHA256 != basePTXSHA256) {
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
			if tc.name == "proposal-feedback" {
				run.Samples[0].Provenance["optimizer_plan_sha256"] = contract.SHA256Hex([]byte("plan"))
				marked, err := json.Marshal(run)
				if err != nil {
					t.Fatal(err)
				}
				if _, err := EvaluateOptimizerCandidate(t.Context(), req, marked, nil, baseline, candidate); err == nil || !strings.Contains(err.Error(), "requires the planned optimizer") {
					t.Fatalf("campaign escaped through legacy evaluation: %v", err)
				}
				delete(run.Samples[0].Provenance, "optimizer_plan_sha256")
				old := legacy
				old.Attempt = 1
				old.Optimizer.PlannedBaselinePTX = plan.BaselinePTXSHA256
				old.Optimizer.PlannedBaselineSHA256 = plan.BaselinePTXSHA256
				old.Optimizer.PlannedBaselineLimiter = plan.Action.Relieves
				oldPath := filepath.Join(t.TempDir(), "old.jsonl")
				oldJSON, err := json.Marshal(old)
				if err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(oldPath, append(oldJSON, '\n'), 0600); err != nil {
					t.Fatal(err)
				}
				oldEntries, err := ReadLedger(oldPath)
				if err != nil || len(oldEntries) != 1 {
					t.Fatalf("old planned entry no longer readable: %v", err)
				}
				if _, ok := BestAccepted(oldEntries); ok {
					t.Fatal("selected pre-window planned acceptance")
				}
				if err := AppendLedger(oldPath, old); err == nil {
					t.Fatal("appended a new planned acceptance without verified window")
				}
				old.Optimizer.SiteWindow = &windowattest.Binding{
					VerifierSHA256: contract.SHA256Hex([]byte("verifier")),
					ReceiptSHA256:  contract.SHA256Hex([]byte("substituted receipt")),
					CampaignSHA256: contract.SHA256Hex([]byte("campaign")),
					PlanSHA256:     contract.SHA256Hex([]byte("plan")),
					GPU:            "GPU-01000000-0000-0000-0000-000000000001",
				}
				if !old.Optimizer.SiteWindow.Valid() {
					t.Fatal("bad substitution fixture")
				}
				if err := AppendLedger(oldPath, old); err == nil {
					t.Fatal("appended planned acceptance with substituted provenance")
				}
				// Simulate the authority assigned by the successful evaluator.
				old.siteWindowDigest = old.siteAcceptanceDigest()
				if _, ok := BestAccepted([]HillClimbEntry{old}); !ok {
					t.Fatal("rejected in-process verified acceptance")
				}
				saved, err := AppendLedgerEntry(oldPath, old)
				if err != nil {
					t.Fatal(err)
				}
				if _, ok := BestAccepted([]HillClimbEntry{saved}); !ok {
					t.Fatal("ledger attempt number invalidated in-process acceptance")
				}
				oldEntries, err = ReadLedger(oldPath)
				if err != nil || len(oldEntries) != 2 || oldEntries[1].Optimizer.SiteWindow == nil {
					t.Fatalf("lost persisted site provenance: %v", err)
				}
				if _, ok := BestAccepted(oldEntries); ok {
					t.Fatal("selected planned acceptance from JSON provenance")
				}
				if err := AppendLedger(oldPath, oldEntries[1]); err == nil {
					t.Fatal("reappended planned acceptance from JSON provenance")
				}
				t.Run("sealed ledger", func(t *testing.T) { testLedgerSeal(t, oldPath, saved) })
				copy := saved
				copy.ParentID = contract.SHA256Hex([]byte("different parent"))
				if _, ok := BestAccepted([]HillClimbEntry{copy}); ok {
					t.Fatal("selected a modified live entry")
				}
				saved.Optimizer.SiteWindow.ReceiptSHA256 = contract.SHA256Hex([]byte("another receipt"))
				if err := AppendLedger(oldPath, saved); err == nil {
					t.Fatal("appended a live entry with replaced receipt")
				}
				stage1 := *e.Stage1
				stage1.CubinSHA256 = contract.SHA256Hex([]byte("candidate cubin fixture"))
				for _, sample := range run.Samples {
					sample.Provenance["cubin_sha256"] = plan.BaselineCubinSHA256
					if sample.Provenance["arm"] == "B" {
						sample.Provenance["cubin_sha256"] = stage1.CubinSHA256
					}
				}
				check := func(wantErr string) {
					t.Helper()
					buf, err := json.Marshal(run)
					if err != nil {
						t.Fatal(err)
					}
					evidence := *legacy.Optimizer
					evidence.PlannedBaselinePTX = plan.BaselinePTXSHA256
					evidence.PlannedBaselineLimiter = plan.Action.Relieves
					evidence.BenchSHA256 = contract.SHA256Hex(buf)
					evidence.BaselineArtifactSHA256 = ""
					evidence.PlannedBaselineSHA256 = plan.BaselineCubinSHA256
					err = compareOptimizerReports(&evidence, &stage1, legacy.Stage2, run, baseline, candidate)
					if wantErr == "" && err != nil || wantErr != "" && (err == nil || !strings.Contains(err.Error(), wantErr)) {
						t.Fatalf("cubin feedback: %v, want %q", err, wantErr)
					}
				}
				check("")
				run.Samples[1].Provenance["cubin_sha256"] = contract.SHA256Hex([]byte("another cubin"))
				check("checked candidate artifact digest")
				delete(run.Samples[1].Provenance, "cubin_sha256")
				check("checked candidate artifact digest")
				run.Samples[1].Provenance["cubin_sha256"] = stage1.CubinSHA256
				delete(run.Samples[0].Provenance, "ptx_sha256")
				check("does not match proposed PTX digest")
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
