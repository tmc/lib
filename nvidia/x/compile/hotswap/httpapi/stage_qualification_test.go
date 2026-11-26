package httpapi

import (
	"net/http"
	"net/http/httptest"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/compile/hotswap"
	"github.com/tmc/lib/nvidia/x/compile/hotswap/stage"
	"github.com/tmc/lib/nvidia/x/host/receipt"
)

func TestStageQualification(t *testing.T) {
	source := stage.Source{Code: "fixture source", Flags: []string{"-O1"}}
	candidate := []byte("candidate fixture")
	correct := &receipt.Correctness{
		Workload: "k", Reference: "reference",
		Input:     receipt.InputSpec{Generator: "input", N: 128, DType: "f32"},
		Tolerance: receipt.Tolerance{Mode: receipt.ToleranceBitExact}, Verdict: receipt.Pass,
	}
	timing := &receipt.Timing{
		N: 128, Warmup: 20, Rounds: 200, Seed: 1,
		OrderRandomization: receipt.OrderInterleavedPCG64, BootstrapResamples: receipt.DefaultBootstrapResamples,
		BaselineMedianUs: 4, CandidateMedianUs: 2, MedianSpeedup: 2,
		CI95: [2]float64{1.9, 2.1}, Threshold: 1.02,
		DeviceName: "fixture", DriverVersion: "580", Verdict: receipt.Pass,
	}
	artifact := receipt.KernelArtifact{
		SHA256: receipt.DigestBytes(candidate), Kernel: "k",
		Launch: receipt.LaunchContract{Grid: receipt.CeilDiv1DGrid(128), Block: [3]uint32{128, 1, 1}},
	}
	r := &receipt.Receipt{
		Format: receipt.FormatVersion, CreatedAt: "2026-11-18T22:00:00Z", Verdict: receipt.Pass,
		Scope: receipt.ScopeIsolatedKernel, Candidate: artifact, Baseline: artifact,
		Correctness: correct, Timing: timing,
	}
	r.Baseline.SHA256 = receipt.DigestBytes([]byte("baseline fixture"))
	for _, name := range []string{receipt.CheckStaticContract, receipt.CheckDeviceParity, receipt.CheckPairedTiming} {
		digest, _ := receipt.ExpectedCheckDigest(r, name)
		r.Checks = append(r.Checks, receipt.Check{
			Name: name, DefinitionDigest: digest, Tool: "fixture", ToolSHA256: receipt.DigestBytes([]byte("tool")), Verdict: receipt.Pass,
		})
	}
	q, err := QualifyStage(source, candidate, r)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := QualifyStage(source, []byte("other bytes"), r); err == nil {
		t.Fatal("accepted different candidate bytes")
	}
	missingStatic := *r
	missingStatic.Checks = r.Checks[1:]
	if _, err := QualifyStage(source, candidate, &missingStatic); err == nil {
		t.Fatal("accepted receipt without static contract check")
	}
	r.Checks[0].DefinitionDigest = receipt.DigestBytes([]byte("wrong definition"))
	if _, err := QualifyStage(source, candidate, r); err == nil {
		t.Fatal("accepted different check definition")
	}
	if _, err := New(new(fakeStageService), Resources{
		QualifiedStagesOnly: true,
		Stages: map[string]StageBinding{
			"stage": {Builder: &stage.Builder{}, Schema: hotswap.StageSpec{HostOnly: true}},
		},
	}); err == nil {
		t.Fatal("restricted handler admitted a stage without a policy")
	}
	approvals := []StageQualification{q}
	service := new(fakeStageService)
	h, err := New(service, Resources{QualifiedStagesOnly: true, Stages: map[string]StageBinding{
		"stage": {Builder: &stage.Builder{}, Schema: hotswap.StageSpec{HostOnly: true}, Flags: source.Flags, Qualifications: approvals},
		"deny":  {Builder: &stage.Builder{}, Schema: hotswap.StageSpec{HostOnly: true}, Qualifications: []StageQualification{}},
		"other": {Builder: &stage.Builder{}, Schema: hotswap.StageSpec{HostOnly: true}, Qualifications: approvals},
	}})
	if err != nil {
		t.Fatal(err)
	}
	for _, method := range []string{"register", "push", "select", "revert_stage", "set_watch_paths", "watch", "close"} {
		w := httptest.NewRecorder()
		h.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/"+method, nil))
		if w.Code != http.StatusNotFound {
			t.Fatalf("restricted handler admitted %s: %d", method, w.Code)
		}
	}
	if len(service.calls) != 0 {
		t.Fatalf("restricted requests reached service: %v", service.calls)
	}
	approvals[0] = StageQualification{}
	source.Flags[0] = "-O2"
	for _, method := range []string{"register_stage", "push_stage"} {
		for _, bad := range []Request{
			{Name: "stage", Label: "test", StageCode: source.Code + " "},
			{Name: "deny", Label: "test", StageCode: source.Code},
			{Name: "other", Label: "test", StageCode: source.Code},
		} {
			if _, status := stageRequest(t, h, method, bad); status != http.StatusBadRequest {
				t.Fatalf("%s accepted unqualified source for %s: %d", method, bad.Name, status)
			}
		}
		if slices.Contains(service.calls, "RegisterStage") || slices.Contains(service.calls, "PushStage") {
			t.Fatal("unqualified source reached service")
		}
	}
	for _, method := range []string{"register_stage", "push_stage"} {
		if r, status := stageRequest(t, h, method, Request{Name: "stage", Label: "test", StageCode: source.Code}); status != http.StatusOK || r.Failure != nil {
			t.Fatalf("%s rejected qualified source: %d %+v", method, status, r)
		}
	}
}
