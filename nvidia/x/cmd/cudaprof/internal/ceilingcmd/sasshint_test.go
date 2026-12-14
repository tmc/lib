// Copyright 2026 The Authors. All rights reserved.

package ceilingcmd

import (
	"bytes"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/sasslint"
	"github.com/tmc/lib/nvidia/x/obs/diag/obsmodel"
)

func TestCorrelateSASSAndStalls(t *testing.T) {
	tests := []struct {
		name             string
		input            sasslint.Input
		verdict          *limiter.Verdict
		wantRule         sasslint.RuleID
		wantCorroborated bool
		wantCombinedPct  float64
		wantExplainSub   []string
		wantSuggestSub   string
	}{
		{
			name: "mio_throttle + 64 STS.U16 recommends stmatrix.x4.trans",
			input: sasslint.Input{
				Kernel: "bwd_fused_v2",
				Arch:   "sm_121a",
				SASS: &sasslint.SASSStats{
					Kernel: "bwd_fused_v2",
					HMMA:   32,
					STSU16: 64,
				},
			},
			verdict: &limiter.Verdict{
				Kernel:  "bwd_fused_v2",
				Limiter: limiter.Latency,
				Evidence: []limiter.Evidence{
					{Name: "stall.mio_throttle", Value: 5747, Unit: "samples", Fraction: 0.19, Basis: limiter.BasisSampled},
				},
			},
			wantRule:         sasslint.RuleScalarSmemStoreNearMMA,
			wantCorroborated: true,
			wantCombinedPct:  19.0,
			wantExplainSub:   []string{"mio_throttle 19.0%", "64 scalar STS.U16"},
			wantSuggestSub:   "stmatrix.x4.trans",
		},
		{
			name: "long_scoreboard + barrier + 11 DEPBAR.LE 0 recommends cp.async.wait_group 1",
			input: sasslint.Input{
				Kernel: "cce_fwd_lse_dh",
				Arch:   "sm_121a",
				SASS: &sasslint.SASSStats{
					Kernel:    "cce_fwd_lse_dh",
					HMMA:      24,
					BarSync:   15,
					DepBarLE0: 11,
				},
			},
			verdict: &limiter.Verdict{
				Kernel:  "cce_fwd_lse_dh",
				Limiter: limiter.Latency,
				Evidence: []limiter.Evidence{
					{Name: "stall.long_scoreboard", Value: 5637, Unit: "samples", Fraction: 0.19, Basis: limiter.BasisSampled},
					{Name: "stall.barrier", Value: 5157, Unit: "samples", Fraction: 0.15, Basis: limiter.BasisSampled},
				},
			},
			wantRule:         sasslint.RuleExcessiveBarriers,
			wantCorroborated: true,
			wantCombinedPct:  34.0,
			wantExplainSub:   []string{"long_scoreboard 19.0%", "barrier 15.0%", "11 DEPBAR.LE 0"},
			wantSuggestSub:   "cp.async.wait_group 1",
		},
		{
			name: "math_pipe_throttle + CALL.REL.NOINC recommends rcp.approx.ftz.f32",
			input: sasslint.Input{
				Kernel: "swiglu_fwd",
				Arch:   "sm_121a",
				SASS: &sasslint.SASSStats{
					Kernel:       "swiglu_fwd",
					CallRelNoinc: 13,
				},
			},
			verdict: &limiter.Verdict{
				Kernel:  "swiglu_fwd",
				Limiter: limiter.Latency,
				Evidence: []limiter.Evidence{
					{Name: "stall.math_pipe_throttle", Value: 3000, Unit: "samples", Fraction: 0.22, Basis: limiter.BasisSampled},
				},
			},
			wantRule:         sasslint.RuleHotCallSlowpath,
			wantCorroborated: true,
			wantCombinedPct:  22.0,
			wantExplainSub:   []string{"math_pipe_throttle 22.0%", "13 CALL.REL.NOINC"},
			wantSuggestSub:   "rcp.approx.ftz.f32",
		},
		{
			name: "nil limiter verdict still returns uncorroborated static hint",
			input: sasslint.Input{
				Kernel: "bwd_fused_v2",
				Arch:   "sm_121a",
				SASS: &sasslint.SASSStats{
					Kernel: "bwd_fused_v2",
					HMMA:   16,
					STSU16: 64,
				},
			},
			verdict:          nil,
			wantRule:         sasslint.RuleScalarSmemStoreNearMMA,
			wantCorroborated: false,
			wantCombinedPct:  0.0,
			wantExplainSub:   []string{"64 scalar STS.U16"},
			wantSuggestSub:   "stmatrix.x4.trans",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			rep := sasslint.Lint(tc.input)
			got := CorrelateSASSAndStalls(rep, tc.verdict)
			if len(got) == 0 {
				t.Fatalf("CorrelateSASSAndStalls returned 0 hints, want rule %q", tc.wantRule)
			}
			h := got[0]
			if h.Rule != tc.wantRule {
				t.Errorf("Rule = %q, want %q", h.Rule, tc.wantRule)
			}
			if h.Corroborated != tc.wantCorroborated {
				t.Errorf("Corroborated = %v, want %v", h.Corroborated, tc.wantCorroborated)
			}
			if math.Abs(h.CombinedPct-tc.wantCombinedPct) > 0.01 {
				t.Errorf("CombinedPct = %.2f, want %.2f", h.CombinedPct, tc.wantCombinedPct)
			}
			for _, sub := range tc.wantExplainSub {
				if !strings.Contains(h.Explanation, sub) {
					t.Errorf("Explanation %q missing %q", h.Explanation, sub)
				}
			}
			if !strings.Contains(h.Suggestion, tc.wantSuggestSub) {
				t.Errorf("Suggestion %q missing %q", h.Suggestion, tc.wantSuggestSub)
			}
		})
	}
}

func TestCorrelateSASSAndStallsRedCases(t *testing.T) {
	// RED 1: clean kernel (zero findings) must produce zero hints even when stalls exist.
	cleanRep := sasslint.Lint(sasslint.Input{
		Kernel: "fa2_fwd_clean",
		Arch:   "sm_121a",
		SASS: &sasslint.SASSStats{
			Kernel:       "fa2_fwd_clean",
			Instructions: 400,
			HMMA:         64,
			STSM:         8,
		},
	})
	verdict := &limiter.Verdict{
		Kernel: "fa2_fwd_clean",
		Evidence: []limiter.Evidence{
			{Name: "stall.mio_throttle", Value: 5000, Fraction: 0.25, Basis: limiter.BasisSampled},
		},
	}
	if hints := CorrelateSASSAndStalls(cleanRep, verdict); len(hints) != 0 {
		t.Fatalf("clean kernel produced %d hints, want 0", len(hints))
	}

	// RED 2: unrelated stall reason must NOT falsely corroborate STS.U16 finding.
	smemRep := sasslint.Lint(sasslint.Input{
		Kernel: "bwd_fused_v2",
		Arch:   "sm_121a",
		SASS: &sasslint.SASSStats{
			Kernel: "bwd_fused_v2",
			HMMA:   32,
			STSU16: 64,
		},
	})
	unrelatedVerdict := &limiter.Verdict{
		Kernel: "bwd_fused_v2",
		Evidence: []limiter.Evidence{
			{Name: "stall.branch_resolving", Value: 5000, Fraction: 0.25, Basis: limiter.BasisSampled},
		},
	}
	hints := CorrelateSASSAndStalls(smemRep, unrelatedVerdict)
	if len(hints) != 1 {
		t.Fatalf("got %d hints, want 1", len(hints))
	}
	if hints[0].Corroborated || hints[0].CombinedPct != 0 {
		t.Fatalf("unrelated stall falsely corroborated STS.U16 finding: corroborated=%v pct=%.1f",
			hints[0].Corroborated, hints[0].CombinedPct)
	}
}

func TestRunRooflineWithCorrelatedSASSHints(t *testing.T) {
	dir := t.TempDir()
	inPath := filepath.Join(dir, "phases.json")
	svgPath := filepath.Join(dir, "roofline.svg")
	htmlPath := filepath.Join(dir, "roofline.html")

	cceHints := CorrelateSASSAndStalls(
		sasslint.Lint(sasslint.Input{
			Kernel: "cce_fwd_lse_dh",
			Arch:   "sm_121a",
			SASS:   &sasslint.SASSStats{Kernel: "cce_fwd_lse_dh", HMMA: 24, BarSync: 15, DepBarLE0: 11},
		}),
		&limiter.Verdict{
			Kernel: "cce_fwd_lse_dh",
			Evidence: []limiter.Evidence{
				{Name: "stall.long_scoreboard", Fraction: 0.19, Basis: limiter.BasisSampled},
				{Name: "stall.barrier", Fraction: 0.15, Basis: limiter.BasisSampled},
			},
		},
	)

	inp := RooflineInput{
		Title:  "GB10 Correlated Hints Test",
		WallMs: 6000.0,
		Phases: []obsmodel.PhaseSpec{
			{
				Name:       "lm_head+ce",
				Precision:  obsmodel.BF16Tensor,
				FLOPs:      206.571e12,
				MinBytes:   7.90e9,
				AlgBytes:   44.80e9,
				MeasuredMs: 4765.887,
				RefMs:      5729.3,
			},
			{
				Name:       "norms_rope_swiglu",
				Precision:  obsmodel.FP32,
				FLOPs:      0.40e12,
				MinBytes:   12.88e9,
				AlgBytes:   170.00e9,
				MeasuredMs: 873.942,
				RefMs:      1614.1,
			},
		},
		PhaseHints: map[string][]obsmodel.PhaseHint{
			"lm_head+ce": ToPhaseHints(cceHints),
		},
	}
	b, err := json.Marshal(inp)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(inPath, b, 0o644); err != nil {
		t.Fatal(err)
	}

	var out bytes.Buffer
	if err := runRoofline(inPath, "", "NVIDIA GB10", obsmodel.BF16Tensor, svgPath, htmlPath, false, &out); err != nil {
		t.Fatalf("runRoofline: %v", err)
	}
	table := out.String()
	for _, want := range []string{"GAP_SOL_MS", "ACH_GB/S", "%DRAM_BW", "194.5", "81.2%"} {
		if !strings.Contains(table, want) {
			t.Errorf("CLI table missing %q:\n%s", want, table)
		}
	}
	htmlBytes, err := os.ReadFile(htmlPath)
	if err != nil {
		t.Fatal(err)
	}
	htmlStr := string(htmlBytes)
	for _, want := range []string{"<th>SASS Hints</th>", "cp.async.wait_group 1", "long_scoreboard+barrier 34.0%"} {
		if !strings.Contains(htmlStr, want) {
			t.Errorf("HTML missing %q", want)
		}
	}
}
