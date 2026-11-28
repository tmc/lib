package advise

import (
	"testing"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

func TestCalibrationGuards(t *testing.T) {
	servingLow := 0.07
	servingGood := 36.8
	tests := []struct {
		name       string
		entry      CalibrationEntry
		wantVoided bool
		wantCodes  []string
	}{
		{
			name: "moe uniform routing voided",
			entry: CalibrationEntry{
				RuleID:           "moe-1cta-gather",
				VerdictID:        "v-moe-uni",
				Kernel:           "fused_moe_e576_bs32",
				TargetArch:       "sm_103a",
				PredictedGainPct: 15.0,
				MeasuredGainPct:  45.0,
				Routing:          "uniform",
			},
			wantVoided: true,
			wantCodes:  []string{"moe-uniform-routing"},
		},
		{
			name: "moe real routing accepted",
			entry: CalibrationEntry{
				RuleID:           "moe-1cta-gather",
				VerdictID:        "v-moe-real",
				Kernel:           "fused_moe_e576_bs32",
				TargetArch:       "sm_103a",
				PredictedGainPct: 15.0,
				MeasuredGainPct:  11.1,
				Routing:          "real",
			},
			wantVoided: false,
		},
		{
			name: "baseline impl mismatch SDPA vs FlashInfer voided",
			entry: CalibrationEntry{
				RuleID:           "tma-remark",
				VerdictID:        "v-sdpa",
				Kernel:           "tileir_paged_attn",
				TargetArch:       "sm_103a",
				PredictedGainPct: 40.0,
				MeasuredGainPct:  59.75,
				BaselineImpl:     "pytorch_sdpa",
				ProductionImpl:   "flashinfer",
			},
			wantVoided: true,
			wantCodes:  []string{"baseline-mismatch"},
		},
		{
			name: "baseline dtype mismatch MXFP8 vs BF16 voided",
			entry: CalibrationEntry{
				RuleID:           "mma-remark-tile-shape",
				VerdictID:        "v-mxfp8-bf16",
				Kernel:           "t2_mxfp8_grouped_moe",
				TargetArch:       "sm_103a",
				PredictedGainPct: 20.0,
				MeasuredGainPct:  13.6,
				BaselineDtype:    "mxfp8",
				ProductionDtype:  "bf16",
			},
			wantVoided: true,
			wantCodes:  []string{"baseline-mismatch"},
		},
		{
			name: "baseline shape mismatch D=1920 vs D=960 voided",
			entry: CalibrationEntry{
				RuleID:           "chain-fusion",
				VerdictID:        "v-d1920",
				Kernel:           "add_rmsnorm_decode",
				TargetArch:       "sm_103a",
				PredictedGainPct: 15.0,
				MeasuredGainPct:  28.1,
				BaselineShape:    "D=1920",
				ProductionShape:  "D=960",
			},
			wantVoided: true,
			wantCodes:  []string{"baseline-mismatch"},
		},
		{
			name: "kernel win vs serving gap + 1-ULP fast-math warn without voiding",
			entry: CalibrationEntry{
				RuleID:           "chain-fusion",
				VerdictID:        "v-lowbs",
				Kernel:           "fused_moe_lowbs",
				TargetArch:       "sm_103a",
				PredictedGainPct: 15.0,
				MeasuredGainPct:  74.0,
				Routing:          "real",
				ServingGainPct:   &servingLow,
				FastMath1ULP:     true,
			},
			wantVoided: false,
			wantCodes:  []string{"kernel-serving-gap", "fastmath-1ulp-drift"},
		},
		{
			name: "aligned serving gain triggers no gap warning",
			entry: CalibrationEntry{
				RuleID:           "wave-quantization",
				VerdictID:        "v-aligned",
				Kernel:           "exact4_pl20",
				TargetArch:       "sm_103a",
				PredictedGainPct: 40.0,
				MeasuredGainPct:  36.8,
				ServingGainPct:   &servingGood,
			},
			wantVoided: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			l := NewCalibrationLedger()
			if err := l.Record(tt.entry); err != nil {
				t.Fatalf("Record: %v", err)
			}
			got := l.Entries()[0]
			if got.Voided != tt.wantVoided {
				t.Errorf("Voided = %v, want %v (guards=%+v)", got.Voided, tt.wantVoided, got.Guards)
			}
			if len(got.Guards) != len(tt.wantCodes) {
				t.Fatalf("len(Guards) = %d (%+v), want %d (%v)", len(got.Guards), got.Guards, len(tt.wantCodes), tt.wantCodes)
			}
			for i, wantCode := range tt.wantCodes {
				if got.Guards[i].Code != wantCode {
					t.Errorf("Guards[%d].Code = %q, want %q", i, got.Guards[i].Code, wantCode)
				}
			}
			s, ok := l.Summary(tt.entry.RuleID, tt.entry.TargetArch)
			if !ok {
				t.Fatalf("Summary(%q) missing", tt.entry.RuleID)
			}
			if tt.wantVoided {
				if s.Samples != 0 || s.VoidedSamples != 1 {
					t.Errorf("voided summary: Samples=%d VoidedSamples=%d, want 0/1", s.Samples, s.VoidedSamples)
				}
			} else {
				if s.Samples != 1 || s.VoidedSamples != 0 {
					t.Errorf("valid summary: Samples=%d VoidedSamples=%d, want 1/0", s.Samples, s.VoidedSamples)
				}
			}
		})
	}
}

func TestCampaignRule_CPAsyncDecodeNoTMA(t *testing.T) {
	sassCPAsync := `code for sm_103a
	Function : fa4_decode_v4_cpasync
	.headerflags @"EF_CUDA_SM103"
	/*0000*/ LDGSTS.E.BYPASS.128 [R2], [R4] ;
	/*0010*/ LDGSTS.E.BYPASS.128 [R6], [R8] ;
	/*0020*/ EXIT ;
`
	sassWithTMA := `code for sm_103a
	Function : fa4_decode_v5_tma
	.headerflags @"EF_CUDA_SM103"
	/*0000*/ LDGSTS.E.BYPASS.128 [R2], [R4] ;
	/*0010*/ LDGSTS.E.BYPASS.128 [R6], [R8] ;
	/*0020*/ UTMALDG.2D [UR4], [R8] ;
	/*0030*/ EXIT ;
`
	sassSM80 := `code for sm_80
	Function : fa4_decode_v4_cpasync
	.headerflags @"EF_CUDA_SM80"
	/*0000*/ LDGSTS.E.BYPASS.128 [R2], [R4] ;
	/*0010*/ LDGSTS.E.BYPASS.128 [R6], [R8] ;
	/*0020*/ EXIT ;
`

	tests := []struct {
		name     string
		arch     string
		sass     string
		wantRule bool
	}{
		{"sm_103a cp.async decode fires", "sm_103a", sassCPAsync, true},
		{"sm_103a TMA decode does not fire", "sm_103a", sassWithTMA, false},
		{"sm_80 cp.async decode does not fire", "sm_80", sassSM80, false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cap := &obsprofcore.Capture{
				SystemInfo: &obsprofcore.SystemInfo{SMArch: tt.arch, SMCount: 152},
				Files:      map[string][]byte{"kernel.sass": []byte(tt.sass)},
			}
			rep, err := Analyze(cap)
			if err != nil {
				t.Fatalf("Analyze: %v", err)
			}
			if got := hasRule(rep, "cpasync-decode-no-tma"); got != tt.wantRule {
				t.Errorf("hasRule(cpasync-decode-no-tma) = %v, want %v (items=%+v)", got, tt.wantRule, rep.Items)
			}
		})
	}
}

func TestCampaignRule_MoE1CTAGather(t *testing.T) {
	tests := []struct {
		name     string
		kernel   string
		grid     int64
		tokens   int64
		wantRule bool
	}{
		{"1-CTA MoE gather at T=64 fires", "v31_moe_c64_gather", 1, 64, true},
		{"multi-CTA MoE gather does not fire", "v32_moe_c64_gather", 16, 64, false},
		{"1-CTA MoE gather at T=256 does not fire", "v31_moe_c64_gather", 1, 256, false},
		{"non-MoE 1-CTA kernel does not fire", "vec_add_gather", 1, 64, false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cap := &obsprofcore.Capture{
				SystemInfo: &obsprofcore.SystemInfo{SMArch: "sm_103a", SMCount: 152},
				Profile: &profile.Profile{
					SampleType: []*profile.ValueType{{Type: "gpu_time", Unit: "nanoseconds"}},
					Sample: []*profile.Sample{
						{
							Value: []int64{61390},
							Label: map[string][]string{
								"kernel": {tt.kernel},
							},
							NumLabel: map[string][]int64{
								"grid_blocks":   {tt.grid},
								"block_threads": {256},
								"tokens":        {tt.tokens},
							},
						},
					},
				},
			}
			rep, err := Analyze(cap)
			if err != nil {
				t.Fatalf("Analyze: %v", err)
			}
			if got := hasRule(rep, "moe-1cta-gather"); got != tt.wantRule {
				t.Errorf("hasRule(moe-1cta-gather) = %v, want %v (items=%+v)", got, tt.wantRule, rep.Items)
			}
		})
	}
}

func TestCampaignRule_ShortContextSplitKV(t *testing.T) {
	tests := []struct {
		name     string
		kernel   string
		splits   int64
		kvTiles  int64
		wantRule bool
	}{
		{"SPLITS=16 on 2 KV tiles fires", "fa4_decode_splitkv_v4", 16, 2, true},
		{"SPLITS=16 on 32 KV tiles does not fire", "fa4_decode_splitkv_v4", 16, 32, false},
		{"SPLITS=2 on 2 KV tiles does not fire", "fa4_decode_splitkv_v4", 2, 2, false},
		{"non-splitkv kernel does not fire", "fa4_decode_v4", 16, 2, false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cap := &obsprofcore.Capture{
				SystemInfo: &obsprofcore.SystemInfo{SMArch: "sm_103a", SMCount: 152},
				Profile: &profile.Profile{
					SampleType: []*profile.ValueType{{Type: "gpu_time", Unit: "nanoseconds"}},
					Sample: []*profile.Sample{
						{
							Value: []int64{50000},
							Label: map[string][]string{
								"kernel": {tt.kernel},
							},
							NumLabel: map[string][]int64{
								"grid_blocks":   {64},
								"block_threads": {128},
								"splits":        {tt.splits},
								"kv_tiles":      {tt.kvTiles},
							},
						},
					},
				},
			}
			rep, err := Analyze(cap)
			if err != nil {
				t.Fatalf("Analyze: %v", err)
			}
			if got := hasRule(rep, "short-context-splitkv"); got != tt.wantRule {
				t.Errorf("hasRule(short-context-splitkv) = %v, want %v (items=%+v)", got, tt.wantRule, rep.Items)
			}
		})
	}
}

func hasRule(rep *Report, rule string) bool {
	for _, it := range rep.Items {
		if it.Rule == rule {
			return true
		}
		for _, p := range it.Patterns {
			if p.Rule == rule {
				return true
			}
		}
	}
	return false
}
