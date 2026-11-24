package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
	"github.com/tmc/lib/nvidia/x/obs/diag/obsevidence"
)

func buildTestProfileReport(t *testing.T, kernel, artifactDigest string) []byte {
	t.Helper()
	share := 42.5
	ev, err := obsevidence.NewEvidence(obsevidence.EvidenceRecord{
		Class:  obsevidence.Derived,
		Number: &share,
		Unit:   "percent",
		Basis:  "stall_cycles / total_cycles",
		Source: obsevidence.EvidenceSource{
			Producer: "cupti-pc-sampling",
			Locator:  "capture#1",
			Identity: obsevidence.EvidenceIdentity{
				Entry:          kernel,
				ArtifactDigest: artifactDigest,
				Target:         "sm_90",
				CompilerKey:    strings.Repeat("a", 64),
				WorkloadKey:    strings.Repeat("b", 64),
			},
		},
	})
	if err != nil {
		t.Fatalf("NewEvidence: %v", err)
	}
	rep := advise.Report{
		Items: []advise.Item{
			{
				Rule:                     "reg-spill-local",
				Severity:                 advise.SeverityCost,
				Category:                 advise.CategoryRegisterPressure,
				EvidenceLevel:            advise.EvidenceObserved,
				ClassifiedShare:          &ev,
				Location:                 advise.Location{Kernel: kernel, File: "kernel/saxpy.cu", Line: 4, PC: 0x0010},
				Finding:                  "64 bytes local spill with long_scoreboard stall",
				ActionableRecommendation: "reduce live registers across loop body",
			},
		},
	}
	raw, err := json.Marshal(rep)
	if err != nil {
		t.Fatalf("marshal advise.Report: %v", err)
	}
	return raw
}

func TestAdviseFindingsCorrelationAndRanking(t *testing.T) {
	dir := t.TempDir()
	seedPath := filepath.Join(dir, "seed.txtar")
	profilePath := filepath.Join(dir, "profile.json")

	cuSrc := `__global__ void saxpy(const float* x, float* y, int n) {
    int i = threadIdx.x;
    if (i < n) {
        y[i] = x[i] + 1.0f;
    }
}
`
	sassSrc := `	.text.saxpy:
	//## File "kernel/saxpy.cu", line 4
	/*0010*/                   FADD R2, R2, 1.0 ;
	/*0020*/                   EXIT ;
`
	seed := "-- kernel/saxpy.cu --\n" + cuSrc + "-- compiled/saxpy.sass --\n" + sassSrc
	if err := os.WriteFile(seedPath, []byte(seed), 0o600); err != nil {
		t.Fatal(err)
	}

	sassDigest := sha256Hex([]byte(sassSrc))
	cuDigest := sha256Hex([]byte(cuSrc))

	env := profileEnvelope{
		Name:           "saxpy-profile",
		ArtifactDigest: sassDigest,
		TargetPath:     "compiled/saxpy.sass",
		Provenance:     "cupti:test",
		Report:         buildTestProfileReport(t, "saxpy", sassDigest),
	}
	envBytes, err := json.Marshal(env)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(profilePath, envBytes, 0o600); err != nil {
		t.Fatal(err)
	}

	h, err := newHarness(harnessConfig{
		SeedPath:      seedPath,
		WritablePaths: []string{"kernel/saxpy.cu"},
		ProfilePath:   profilePath,
		DeviceReceipt: deviceReceiptConfig{arch: "sm_90"},
	})
	if err != nil {
		t.Fatalf("newHarness: %v", err)
	}
	cs, cleanup := connectInMemory(t, h)
	defer cleanup()

	// Link .cu <-> .sass via verified SHA-256 provenance so cudalsp correlation works.
	_, isErr, raw := callToolJSON[map[string]any](t, cs, "lsp_link_artifacts", map[string]any{
		"from_path":   "kernel/saxpy.cu",
		"from_digest": cuDigest,
		"to_path":     "compiled/saxpy.sass",
		"to_digest":   sassDigest,
		"kind":        "compile",
		"entry":       "saxpy",
		"provenance":  "nvcc-test",
	})
	if isErr {
		t.Fatalf("lsp_link_artifacts failed: %s", raw)
	}

	out, isErr, raw := callToolJSON[adviseFindingsOutput](t, cs, "advise_findings", map[string]any{
		"kernel": "saxpy",
	})
	if isErr {
		t.Fatalf("advise_findings failed: %s", raw)
	}
	if len(out.Findings) != 1 {
		t.Fatalf("got %d findings, want 1: %s", len(out.Findings), raw)
	}
	f := out.Findings[0]
	if f.RuleID != "reg-spill-local" || !strings.HasPrefix(f.FindingID, "finding-") {
		t.Errorf("unexpected rule/finding id: %+v", f)
	}
	if f.BoundClass != "register_pressure" {
		t.Errorf("BoundClass = %q, want register_pressure", f.BoundClass)
	}
	if f.AchievedVsRoofline.AchievedPct == nil || *f.AchievedVsRoofline.AchievedPct != 42.5 {
		t.Errorf("AchievedVsRoofline = %+v, want 42.5", f.AchievedVsRoofline)
	}
	if f.Spills == nil || !f.Spills.Detected || f.Spills.SpillBytes != 64 {
		t.Errorf("Spills = %+v, want detected=true spill_bytes=64", f.Spills)
	}
	if len(f.TopStallReasons) == 0 || f.TopStallReasons[0] != "long_scoreboard" {
		t.Errorf("TopStallReasons = %v, want [long_scoreboard]", f.TopStallReasons)
	}
	if f.SourceLocation.Path != "kernel/saxpy.cu" || f.SourceLocation.Line != 4 {
		t.Errorf("SourceLocation = %+v, want kernel/saxpy.cu:4", f.SourceLocation)
	}

	// Verify advise_stats reflects surfaced=1.
	statsOut, isErr, raw := callToolJSON[adviseStatsOutput](t, cs, "advise_stats", map[string]any{
		"rule_id": "reg-spill-local",
		"device":  "sm_90",
	})
	if isErr || len(statsOut.Stats) != 1 || statsOut.Stats[0].Surfaced != 1 {
		t.Fatalf("advise_stats = %+v (err=%v): %s", statsOut, isErr, raw)
	}
}

func TestAdviseFeedbackValidationAndAntiGaming(t *testing.T) {
	dir := t.TempDir()
	seedPath := filepath.Join(dir, "seed.txtar")
	profilePath := filepath.Join(dir, "profile.json")
	fbDir := filepath.Join(dir, "feedback")

	cuSrc := `__global__ void saxpy(const float* x, float* y, int n) {
    int i = threadIdx.x;
    if (i < n) {
        y[i] = x[i] + 1.0f;
    }
}
`
	if err := os.WriteFile(seedPath, []byte("-- kernel/saxpy.cu --\n"+cuSrc), 0o600); err != nil {
		t.Fatal(err)
	}
	cuDigest := sha256Hex([]byte(cuSrc))
	env := profileEnvelope{
		Name:           "saxpy-profile",
		ArtifactDigest: cuDigest,
		TargetPath:     "kernel/saxpy.cu",
		Provenance:     "cupti:test",
		Report:         buildTestProfileReport(t, "saxpy", cuDigest),
	}
	envBytes, err := json.Marshal(env)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(profilePath, envBytes, 0o600); err != nil {
		t.Fatal(err)
	}

	h, err := newHarness(harnessConfig{
		SeedPath:      seedPath,
		WritablePaths: []string{"kernel/saxpy.cu"},
		ProfilePath:   profilePath,
		FeedbackDir:   fbDir,
		DeviceReceipt: deviceReceiptConfig{arch: "sm_90"},
	})
	if err != nil {
		t.Fatalf("newHarness: %v", err)
	}
	cs, cleanup := connectInMemory(t, h)
	defer cleanup()

	// Start session so feedback attaches to feedback.jsonl.
	if _, isErr, raw := callToolJSON[sessionStartOutput](t, cs, "session_start", map[string]any{"goal": "closed-loop advise test"}); isErr {
		t.Fatalf("session_start: %s", raw)
	}

	findings, isErr, raw := callToolJSON[adviseFindingsOutput](t, cs, "advise_findings", map[string]any{})
	if isErr || len(findings.Findings) != 1 {
		t.Fatalf("advise_findings = %+v (err=%v): %s", findings, isErr, raw)
	}
	fid := findings.Findings[0].FindingID

	// 1. Correction with empty evidence MUST be rejected.
	if _, isErr, _ := callToolJSON[map[string]any](t, cs, "advise_feedback", map[string]any{
		"finding_id": fid,
		"kind":       "correction",
		"note":       "not actually spilling",
		"evidence":   "   ",
	}); !isErr {
		t.Fatal("expected advise_feedback kind==correction with empty evidence to fail")
	}

	// 2. Correction with evidence succeeds, is audited locally, and increments corrections.
	fbOut, isErr, raw := callToolJSON[adviseFeedbackOutput](t, cs, "advise_feedback", map[string]any{
		"finding_id": fid,
		"kind":       "correction",
		"note":       "ptxas shows 0 spill bytes",
		"evidence":   "ptxas --verbose: 0 bytes stack frame, 0 bytes spill stores",
	})
	if isErr || !fbOut.AuditedOnly || fbOut.RuleID != "reg-spill-local" {
		t.Fatalf("advise_feedback = %+v (err=%v): %s", fbOut, isErr, raw)
	}

	// 3. Anti-gaming: attempt_begin(acts_on: [fid]) -> attempt_end WITHOUT check_correctness
	// must NOT increment helped or n!
	if _, isErr, raw := callToolJSON[attemptBeginOutput](t, cs, "attempt_begin", map[string]any{
		"hypothesis_id": "explore",
		"intent":        "try without checking",
		"acts_on":       []string{fid},
	}); isErr {
		t.Fatalf("attempt_begin 1: %s", raw)
	}
	if _, isErr, raw := callToolJSON[attemptEndOutput](t, cs, "attempt_end", map[string]any{
		"status": "passed",
		"notes":  "claiming helped without verification",
	}); isErr {
		t.Fatalf("attempt_end 1: %s", raw)
	}
	st1, isErr, raw := callToolJSON[adviseStatsOutput](t, cs, "advise_stats", map[string]any{
		"rule_id": "reg-spill-local",
	})
	if isErr || len(st1.Stats) != 1 {
		t.Fatalf("advise_stats 1: %s", raw)
	}
	if st1.Stats[0].Acted != 0 || st1.Stats[0].Helped != 0 || st1.Stats[0].N != 0 || st1.Stats[0].Corrections != 1 {
		t.Fatalf("anti-gaming violated: stats without verified check = %+v", st1.Stats[0])
	}

	// 4. Verified check_correctness records outcome in advise_stats.
	if _, isErr, raw := callToolJSON[attemptBeginOutput](t, cs, "attempt_begin", map[string]any{
		"hypothesis_id": "explore",
		"intent":        "verified check on finding",
		"acts_on":       []string{fid},
	}); isErr {
		t.Fatalf("attempt_begin 2: %s", raw)
	}
	if _, isErr, raw := callToolJSON[checkCorrectnessOutput](t, cs, "check_correctness", map[string]any{}); isErr {
		t.Fatalf("check_correctness: %s", raw)
	}
	if _, isErr, raw := callToolJSON[attemptEndOutput](t, cs, "attempt_end", map[string]any{
		"status": "passed",
	}); isErr {
		t.Fatalf("attempt_end 2: %s", raw)
	}

	st2, isErr, raw := callToolJSON[adviseStatsOutput](t, cs, "advise_stats", map[string]any{
		"rule_id": "reg-spill-local",
	})
	if isErr || len(st2.Stats) != 1 {
		t.Fatalf("advise_stats 2: %s", raw)
	}
	if st2.Stats[0].Acted != 1 || st2.Stats[0].N != 1 {
		t.Fatalf("expected verified check to record acted=1 n=1; got %+v", st2.Stats[0])
	}
}
