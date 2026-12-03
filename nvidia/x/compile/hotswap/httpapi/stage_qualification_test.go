package httpapi

import (
	"context"
	"net/http"
	"net/http/httptest"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/compile/hotswap"
	"github.com/tmc/lib/nvidia/x/compile/hotswap/stage"
	"github.com/tmc/lib/nvidia/x/host/receipt"
)

type qualifiedStageTestService struct {
	fakeStageService
	digest string
}

func (s *qualifiedStageTestService) RegisterQualifiedStage(ctx context.Context, name string, b *stage.Builder, source stage.Source, spec hotswap.StageSpec, label, digest string, kernels ...hotswap.StageKernelArtifact) (hotswap.State, error) {
	s.digest = digest
	return s.RegisterStage(ctx, name, b, source, spec, label)
}

func (s *qualifiedStageTestService) PushQualifiedStage(ctx context.Context, name string, source stage.Source, spec hotswap.StageSpec, label, digest string, kernels ...hotswap.StageKernelArtifact) (*hotswap.PushResult, error) {
	s.digest = digest
	return s.PushStage(ctx, name, source, spec, label)
}

func stageTestReceipt(candidate []byte) *receipt.Receipt {
	correct := &receipt.Correctness{
		Workload: "k", Reference: "reference",
		Input:     receipt.InputSpec{Generator: "input", N: 128, DType: "f32"},
		Tolerance: receipt.Tolerance{Mode: receipt.ToleranceBitExact}, Verdict: receipt.Pass,
	}
	timing := &receipt.Timing{
		N: 128, Warmup: 20, Rounds: 200, Seed: 1,
		OrderRandomization: receipt.OrderInterleavedPCG64, BootstrapResamples: receipt.DefaultBootstrapResamples,
		PersistenceReset: true, PostParity: &receipt.PostParity{Checked: 200, Passed: 200},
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
	return r
}

func TestStageQualification(t *testing.T) {
	source := stage.Source{Code: "fixture source", Flags: []string{"-O1"}}
	candidate := []byte("candidate fixture")
	r := stageTestReceipt(candidate)
	q, err := QualifyStage(source, candidate, r)
	if err != nil {
		t.Fatal(err)
	}
	kernel := hotswap.StageKernelArtifact{Function: "compute", CUBINSHA256: receipt.DigestBytes([]byte("test cubin")), Entry: "entry"}
	kernelPins := []hotswap.StageKernelArtifact{kernel}
	bound, err := QualifyStage(source, candidate, r, kernelPins...)
	if err != nil {
		t.Fatal(err)
	}
	kernelPins[0] = hotswap.StageKernelArtifact{}
	if len(bound.kernelArtifacts) != 1 || bound.kernelArtifacts[0] != kernel {
		t.Fatal("qualification aliases caller-owned pins")
	}
	alternate := kernel
	alternate.CUBINSHA256 = receipt.DigestBytes([]byte("another CUBIN"))
	other, err := QualifyStage(source, candidate, r, alternate)
	if err != nil || other.ID() == bound.ID() {
		t.Fatalf("changed CUBIN retained the same approval ID: %q, %v", other.ID(), err)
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
	service := new(qualifiedStageTestService)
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
	if service.digest != receipt.DigestBytes(candidate) {
		t.Fatalf("publication received %q, want approved artifact sha256", service.digest)
	}
	legacy := new(fakeStageService)
	legacyHandler, err := New(legacy, Resources{Stages: map[string]StageBinding{
		"stage": {Builder: &stage.Builder{}, Schema: hotswap.StageSpec{HostOnly: true},
			Flags: []string{"-O1"}, Qualifications: []StageQualification{q}},
	}})
	if err != nil {
		t.Fatal(err)
	}
	for _, method := range []string{"register_stage", "push_stage"} {
		if _, status := stageRequest(t, legacyHandler, method, Request{Name: "stage", Label: "test", StageCode: source.Code}); status != http.StatusBadRequest {
			t.Fatalf("legacy service admitted qualified %s: %d", method, status)
		}
	}
	for _, call := range legacy.calls {
		if call != "Err" {
			t.Fatalf("request reached unqualified mutation: %v", legacy.calls)
		}
	}
}
