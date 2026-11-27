package dsv4bench

import (
	"bytes"
	"encoding/json"
	"math"
	"strings"
	"testing"
)

const (
	testCBinSHA    = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
	testGoBinSHA   = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
	testPromptSHA  = "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"
	testModelSHA   = "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd"
	testOtherSHA   = "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee"
)

func testParityReceipts() (ParityReceipt, ParityReceipt) {
	base := ParityReceipt{
		SchemaVersion:  ParitySchemaVersion,
		Implementation: "c",
		GitRev:         "b0a147a7fba6d1a104d047d5a140e9bb4bfc13cd",
		BinarySHA256:   testCBinSHA,
		PatchSHA256:    "none",
		ModelSHA256:    testModelSHA,
		PromptSHA256:   testPromptSHA,
		Seed:           42,
		KVLen:          4096,
		PromptTokens:   2048,
		DecodeTokens:   32,
		Device:         "NVIDIA GB10",
		DriverVersion:  "580.173.02",
		CUDAVersion:    "13.0",
		Status:         ReceiptMeasured,
		Phases: map[Phase][]float64{
			PhasePrefill:   {100.0, 100.2, 99.8, 100.1, 99.9, 100.0, 100.3, 99.7},
			PhaseDecode:    {20.0, 20.1, 19.9, 20.0, 20.2, 19.8, 20.1, 19.9},
			PhaseAttention: {30.0, 30.1, 29.9, 30.0, 30.2, 29.8, 30.0, 30.1},
			PhaseMLPMoE:    {45.0, 45.2, 44.8, 45.1, 44.9, 45.0, 45.1, 44.9},
			PhaseNorm:      {5.0, 5.02, 4.98, 5.01, 4.99, 5.0, 5.01, 4.99},
			PhaseSampling:  {1.20, 1.21, 1.19, 1.20, 1.22, 1.18, 1.20, 1.21},
		},
	}
	goRec := ParityReceipt{
		SchemaVersion:  ParitySchemaVersion,
		Implementation: "go",
		GitRev:         "4a26851507",
		BinarySHA256:   testGoBinSHA,
		PatchSHA256:    "none",
		ModelSHA256:    testModelSHA,
		PromptSHA256:   testPromptSHA,
		Seed:           42,
		KVLen:          4096,
		PromptTokens:   2048,
		DecodeTokens:   32,
		Device:         "NVIDIA GB10",
		DriverVersion:  "580.173.02",
		CUDAVersion:    "13.0",
		Status:         ReceiptMeasured,
		Phases: map[Phase][]float64{
			// ~1.5% to ~2.0% slower, tight variance -> well inside 5% gate.
			PhasePrefill:   {101.8, 102.0, 101.6, 101.9, 101.7, 101.8, 102.1, 101.5},
			PhaseDecode:    {20.3, 20.4, 20.2, 20.3, 20.5, 20.1, 20.4, 20.2},
			PhaseAttention: {30.5, 30.6, 30.4, 30.5, 30.7, 30.3, 30.5, 30.6},
			PhaseMLPMoE:    {45.8, 46.0, 45.6, 45.9, 45.7, 45.8, 45.9, 45.7},
			PhaseNorm:      {5.08, 5.10, 5.06, 5.09, 5.07, 5.08, 5.09, 5.07},
			PhaseSampling:  {1.22, 1.23, 1.21, 1.22, 1.24, 1.20, 1.22, 1.23},
		},
	}
	return base, goRec
}

func TestParityGatePass(t *testing.T) {
	base, goRec := testParityReceipts()
	cfg := DefaultParityGateConfig()
	cfg.MinBlocks = 8

	report, err := EvaluateParityGate(base, goRec, cfg)
	if err != nil {
		t.Fatalf("EvaluateParityGate: %v", err)
	}
	if report.Verdict != ParityPass {
		t.Fatalf("verdict = %s, want %s", report.Verdict, ParityPass)
	}
	if len(report.Phases) != len(CanonicalParityPhases) {
		t.Fatalf("phases = %d, want %d", len(report.Phases), len(CanonicalParityPhases))
	}
	if len(report.AdviseActions) != 0 {
		t.Fatalf("advise actions = %d, want 0", len(report.AdviseActions))
	}
	for _, p := range report.Phases {
		if p.Verdict != ParityPass {
			t.Errorf("phase %s verdict = %s, want PASS", p.Phase, p.Verdict)
		}
		if p.Blocks != 8 {
			t.Errorf("phase %s blocks = %d, want 8", p.Phase, p.Blocks)
		}
		if p.UpperBound95Ratio > 1.05 {
			t.Errorf("phase %s upper bound = %.4f, want <= 1.05", p.Phase, p.UpperBound95Ratio)
		}
		if p.BaseMS.IQR < 0 || p.BaseMS.MAD < 0 {
			t.Errorf("phase %s invalid robust stats: %+v", p.Phase, p.BaseMS)
		}
	}

	var buf bytes.Buffer
	if err := WriteParityGateReportJSON(&buf, report); err != nil {
		t.Fatalf("WriteParityGateReportJSON: %v", err)
	}
	var roundTrip ParityGateReport
	if err := json.Unmarshal(buf.Bytes(), &roundTrip); err != nil {
		t.Fatalf("unmarshal report: %v", err)
	}
	if roundTrip.Verdict != ParityPass || len(roundTrip.Phases) != len(CanonicalParityPhases) {
		t.Fatalf("round-trip mismatch: %+v", roundTrip)
	}
}

func TestParityGateFailTriggersAdvise(t *testing.T) {
	base, goRec := testParityReceipts()
	// Regress attention (+8%) and mlp/moe (+12%) past the 5% gate.
	goRec.Phases[PhaseAttention] = []float64{32.4, 32.5, 32.3, 32.4, 32.6, 32.2, 32.4, 32.5}
	goRec.Phases[PhaseMLPMoE] = []float64{50.4, 50.6, 50.2, 50.5, 50.3, 50.4, 50.5, 50.3}

	report, err := EvaluateParityGate(base, goRec, DefaultParityGateConfig())
	if err != nil {
		t.Fatalf("EvaluateParityGate: %v", err)
	}
	if report.Verdict != ParityFail {
		t.Fatalf("verdict = %s, want %s", report.Verdict, ParityFail)
	}
	if len(report.AdviseActions) != 2 {
		t.Fatalf("advise actions = %d, want 2: %+v", len(report.AdviseActions), report.AdviseActions)
	}
	gotPhases := map[Phase]AdviseTriageAction{}
	for _, a := range report.AdviseActions {
		gotPhases[a.Phase] = a
		if !strings.Contains(a.AdviseCommand, "cudaprof advise -format=json") {
			t.Errorf("phase %s advise command missing cudaprof advise: %q", a.Phase, a.AdviseCommand)
		}
		if !strings.Contains(a.CompareCommand, "ds4-c-go.ops") || !strings.Contains(a.CompareCommand, "ds4.stages") {
			t.Errorf("phase %s compare command missing ops/stages: %q", a.Phase, a.CompareCommand)
		}
		if a.MedianSlowdownPct <= 5.0 {
			t.Errorf("phase %s slowdown = %.2f%%, want > 5%%", a.Phase, a.MedianSlowdownPct)
		}
	}
	if _, ok := gotPhases[PhaseAttention]; !ok {
		t.Errorf("expected advise triage action for %s", PhaseAttention)
	}
	if _, ok := gotPhases[PhaseMLPMoE]; !ok {
		t.Errorf("expected advise triage action for %s", PhaseMLPMoE)
	}
}

func TestParityGateInconclusiveNoise(t *testing.T) {
	base, goRec := testParityReceipts()
	// Median is ~+3% (under 5%), but wide block-to-block spread pushes the
	// one-sided 95% upper bound above 1.05 -> INCONCLUSIVE, not PASS.
	goRec.Phases[PhaseDecode] = []float64{19.2, 22.1, 19.1, 21.8, 19.4, 21.9, 19.3, 22.0}

	report, err := EvaluateParityGate(base, goRec, DefaultParityGateConfig())
	if err != nil {
		t.Fatalf("EvaluateParityGate: %v", err)
	}
	if report.Verdict != ParityInconclusive {
		t.Fatalf("verdict = %s, want %s", report.Verdict, ParityInconclusive)
	}
	for _, p := range report.Phases {
		if p.Phase == PhaseDecode && p.Verdict != ParityInconclusive {
			t.Fatalf("decode verdict = %s, want INCONCLUSIVE (median=%.2f%%, upper=%.2f%%)", p.Verdict, p.MedianSlowdownPct, p.UpperBound95Pct)
		}
	}
}

func TestParityGateCustodyMismatch(t *testing.T) {
	cases := []struct {
		name   string
		mutate func(base, goRec *ParityReceipt)
		want   string
	}{
		{
			name:   "prompt sha mismatch",
			mutate: func(_, g *ParityReceipt) { g.PromptSHA256 = testOtherSHA },
			want:   "prompt_sha256 mismatch",
		},
		{
			name:   "seed mismatch",
			mutate: func(_, g *ParityReceipt) { g.Seed = 99 },
			want:   "seed mismatch",
		},
		{
			name:   "kv len mismatch",
			mutate: func(_, g *ParityReceipt) { g.KVLen = 8192 },
			want:   "kv_len mismatch",
		},
		{
			name:   "invalid binary sha",
			mutate: func(_, g *ParityReceipt) { g.BinarySHA256 = "not-a-sha256" },
			want:   "invalid binary_sha256",
		},
		{
			name:   "identical c and go binary sha",
			mutate: func(b, g *ParityReceipt) { g.BinarySHA256 = b.BinarySHA256 },
			want:   "must differ",
		},
		{
			name:   "missing git rev",
			mutate: func(b, _ *ParityReceipt) { b.GitRev = "" },
			want:   "missing git_rev",
		},
		{
			name:   "void receipt rejected",
			mutate: func(_, g *ParityReceipt) { g.Status = ReceiptVoid },
			want:   "not MEASURED",
		},
		{
			name:   "unmeasured receipt rejected",
			mutate: func(b, _ *ParityReceipt) { b.Status = ReceiptUnmeasured },
			want:   "not MEASURED",
		},
		{
			name:   "model sha mismatch",
			mutate: func(_, g *ParityReceipt) { g.ModelSHA256 = testOtherSHA },
			want:   "model_sha256 mismatch",
		},
		{
			name:   "device mismatch",
			mutate: func(_, g *ParityReceipt) { g.Device = "NVIDIA H100" },
			want:   "device mismatch",
		},
		{
			name: "mismatched block counts",
			mutate: func(_, g *ParityReceipt) {
				g.Phases[PhasePrefill] = g.Phases[PhasePrefill][:5]
			},
			want: "mismatched block counts",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			base, goRec := testParityReceipts()
			tc.mutate(&base, &goRec)
			_, err := EvaluateParityGate(base, goRec, DefaultParityGateConfig())
			if err == nil {
				t.Fatalf("expected error containing %q, got nil", tc.want)
			}
			if !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error = %q, want substring %q", err.Error(), tc.want)
			}
		})
	}
}

func TestEstimateRequiredBlocks(t *testing.T) {
	// Plan 011 B3 example: 2.5% design slowdown, 5% limit, 2.5% block SD.
	// K=5 is on the cliff; K >= 8 gives clean margin.
	k, err := EstimateRequiredBlocks(0.025, 0.005, 0.025, 0.05, 8, 64)
	if err != nil {
		t.Fatalf("EstimateRequiredBlocks: %v", err)
	}
	if k < 8 || k > 16 {
		t.Fatalf("recommended K = %d, want in [8, 16]", k)
	}
	// Verify the returned K actually satisfies the inequality.
	margin := math.Log(1.05) - math.Log(1.025)
	hw := tQuantile95(k-1) * 0.025 / math.Sqrt(float64(k))
	if hw > margin {
		t.Fatalf("K=%d half-width %.5f > margin %.5f", k, hw, margin)
	}

	// Excessively noisy pilot must fail rather than returning an infeasible K.
	if _, err := EstimateRequiredBlocks(0.50, 0.005, 0.025, 0.05, 8, 32); err == nil {
		t.Fatal("expected error for infeasible noise SD")
	}
}
