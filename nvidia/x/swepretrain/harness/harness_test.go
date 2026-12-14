// Copyright 2026 The Authors. All rights reserved.

package harness

import (
	"math"
	"strings"
	"testing"
)

func TestBuildRoofline8Phase(t *testing.T) {
	// Real cc3fe2ea18 Step-2 profile numbers (wall_ms = 11322.20, residual = 8.39 ms).
	jsonl := `{"step":1,"loss":12.25}
{"step":2,"loss":11.80,"profile":{"wall_ms":11322.20,"lm_head_ce_ms":4765.89,"attn_bwd_ms":3385.88,"attn_fwd_ms":1076.38,"proj_gemm_ms":1142.40,"elem_ms":873.94,"opt_ms":61.45,"embed_ms":7.88}}
`
	gp, err := LoadGoProfileStep(strings.NewReader(jsonl), 2)
	if err != nil {
		t.Fatalf("LoadGoProfileStep: %v", err)
	}
	doc, resMS, err := BuildRoofline8Phase("GB10 Test", gp, DefaultPyStepBuckets(), 44.80)
	if err != nil {
		t.Fatalf("BuildRoofline8Phase: %v", err)
	}
	if len(doc.Phases) != 7 {
		t.Fatalf("got %d phases, want 7", len(doc.Phases))
	}
	if math.Abs(resMS-8.38) > 0.05 {
		t.Fatalf("residual = %.3f ms, want ~8.38 ms", resMS)
	}
	if resMS >= MaxRooflineResidualMS {
		t.Fatalf("residual %.3f ms >= %.1f ms gate", resMS, MaxRooflineResidualMS)
	}
	if len(doc.RefArms) != 1 || len(doc.RefArms[0].Phases) != 6 {
		t.Fatalf("unexpected ref arms: %+v", doc.RefArms)
	}
	if doc.Phases[0].AlgBytes != 44.80e9 {
		t.Fatalf("go lm_head+ce alg_bytes = %.2e, want 44.80e9", doc.Phases[0].AlgBytes)
	}
	if doc.RefArms[0].Phases[0].AlgBytes != 814.82e9 {
		t.Fatalf("py lm_head+ce alg_bytes = %.2e, want 814.82e9", doc.RefArms[0].Phases[0].AlgBytes)
	}
}

func TestABBASchedule(t *testing.T) {
	slots, err := ABBASchedule(5, "A_py", "B_go")
	if err != nil {
		t.Fatalf("ABBASchedule: %v", err)
	}
	if len(slots) != 20 {
		t.Fatalf("got %d slots, want 20", len(slots))
	}
	wantPattern := []string{"A_py", "B_go", "B_go", "A_py"}
	for i, sl := range slots {
		if sl.Arm != wantPattern[i%4] {
			t.Fatalf("slot %d arm=%q, want %q", i, sl.Arm, wantPattern[i%4])
		}
		if sl.Block != i/4 || sl.RunOrder != i {
			t.Fatalf("slot %d metadata mismatch: %+v", i, sl)
		}
	}
	if _, err := ABBASchedule(0, "A", "B"); err == nil {
		t.Fatal("expected error for blocks=0")
	}
}

func TestMannWhitneyU(t *testing.T) {
	tests := []struct {
		name  string
		xs    []float64
		ys    []float64
		wantU float64
		wantP float64
		tolP  float64
	}{
		{
			name:  "separated_10v10",
			xs:    []float64{10, 11, 12, 13, 14, 15, 16, 17, 18, 19},
			ys:    []float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9},
			wantU: 0,
			wantP: 2.0 / 184756.0, // exact 2 / C(20, 10) = 1.0825e-5
			tolP:  1e-10,
		},
		{
			name:  "interleaved_4v4",
			xs:    []float64{1, 3, 5, 7},
			ys:    []float64{2, 4, 6, 8},
			wantU: 6,
			wantP: 0.6857142857,
			tolP:  1e-6,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			u, p, err := MannWhitneyU(tc.xs, tc.ys)
			if err != nil {
				t.Fatalf("MannWhitneyU: %v", err)
			}
			if u != tc.wantU {
				t.Fatalf("U = %v, want %v", u, tc.wantU)
			}
			if math.Abs(p-tc.wantP) > tc.tolP {
				t.Fatalf("p = %.10g, want %.10g", p, tc.wantP)
			}
		})
	}
}

func TestEvaluateABBA(t *testing.T) {
	// Table-driven verdict verification across RETAINED, WITHHELD, and REJECTED cases.
	mkSamples := func(aVals, bVals []float64) []ABBASample {
		var out []ABBASample
		for i, v := range aVals {
			out = append(out, ABBASample{Arm: "A_py", SampleIdx: i, StepMS: v, TokS: 524288000 / v})
		}
		for i, v := range bVals {
			out = append(out, ABBASample{Arm: "B_go", SampleIdx: i, StepMS: v, TokS: 524288000 / v})
		}
		return out
	}

	tests := []struct {
		name        string
		aVals       []float64
		bVals       []float64
		wantVerdict Verdict
	}{
		{
			name:        "retained_clean_win",
			aVals:       []float64{12310, 12350, 12280, 12330, 12300, 12340, 12290, 12360, 12320, 12315},
			bVals:       []float64{11850, 11880, 11840, 11870, 11860, 11890, 11830, 11875, 11865, 11855},
			wantVerdict: VerdictRetained,
		},
		{
			name:        "withheld_too_few_samples",
			aVals:       []float64{12310, 12320, 12330, 12340},
			bVals:       []float64{11850, 11860, 11870, 11880},
			wantVerdict: VerdictWithheld,
		},
		{
			name:        "rejected_regression",
			aVals:       []float64{11850, 11860, 11870, 11880, 11890, 11855, 11865, 11875, 11885, 11895},
			bVals:       []float64{12310, 12320, 12330, 12340, 12350, 12315, 12325, 12335, 12345, 12355},
			wantVerdict: VerdictRejected,
		},
	}

	cfg := DefaultABBAGateConfig()
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			rep, err := EvaluateABBA(mkSamples(tc.aVals, tc.bVals), cfg)
			if err != nil {
				t.Fatalf("EvaluateABBA: %v", err)
			}
			if rep.Verdict != tc.wantVerdict {
				t.Fatalf("verdict=%s (reasons=%v), want %s", rep.Verdict, rep.Reasons, tc.wantVerdict)
			}
		})
	}
}

func TestTier2GateSpec(t *testing.T) {
	spec := DefaultTier2Gate("~/swe-pretrain-gb10/step7/qwen3.test", "~/swe-pretrain-gb10/fixture_bf16_prod_32k")
	cmds, err := spec.BuildCommands()
	if err != nil {
		t.Fatalf("BuildCommands: %v", err)
	}
	if len(cmds) != 2 {
		t.Fatalf("got %d commands, want 2", len(cmds))
	}
	if !strings.Contains(cmds[1].CommandLine, "MemoryMax=48G") || !strings.Contains(cmds[1].CommandLine, "gpu-lock") {
		t.Fatalf("native gate command missing GB10 safety guards: %s", cmds[1].CommandLine)
	}
	if _, err := (Tier2GateSpec{}).BuildCommands(); err == nil {
		t.Fatal("expected error for empty Tier2GateSpec")
	}
}
