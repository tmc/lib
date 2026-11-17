package rank_test

import (
	"errors"
	"fmt"
	nvrtc "github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	cudaautotune "github.com/tmc/lib/nvidia/x/ir/rank"
	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"strings"
	"testing"
)

const testMegakernelPTX = (`.version 8.5
.target sm_90a
.address_size 64

.visible .func gpu_doom_worker_always(.param .u32 tid) {
	.reg .b32 %r<4>;
	ld.param.u32 %r1, [tid];
	ret;
}

` + nvrtc.PTXEntryDirective + ` open_flapping_megakernel(
	.param .u64 param_state,
	.param .u64 param_fb,
	.param .u32 param_frame
)
.maxntid 256, 1, 1
{
	.reg .b32 %r<8>;
	.reg .b64 %rd<4>;
	ret;
}
`)

func TestNewCampaignValidation(t *testing.T) {
	validCand := []cudaautotune.AutotuneCandidate{{Name: "r64", MaxNReg: 64, UnrollFactor: 4, PipelineStages: 3, SharedBytes: 12288}}
	tests := []struct {
		name    string
		cfg     cudaautotune.CampaignConfig
		wantErr bool
	}{
		{
			name: "ValidDefaultConfig",
			cfg: cudaautotune.CampaignConfig{
				EntryName:  "open_flapping_megakernel",
				BasePTX:    testMegakernelPTX,
				TargetArch: "sm_121a",
				Candidates: validCand,
			},
			wantErr: false,
		},
		{
			name: "EmptyTargetArch",
			cfg: cudaautotune.CampaignConfig{
				EntryName:  "open_flapping_megakernel",
				BasePTX:    testMegakernelPTX,
				Candidates: validCand,
			},
			wantErr: true,
		},
		{
			name: "UnknownTargetArchDefaultLimits",
			cfg: cudaautotune.CampaignConfig{
				EntryName:  "open_flapping_megakernel",
				BasePTX:    testMegakernelPTX,
				TargetArch: "sm_130a",
				Candidates: validCand,
			},
			wantErr: true,
		},
		{
			name: "UnknownTargetArchExplicitLimits",
			cfg: cudaautotune.CampaignConfig{
				EntryName:       "open_flapping_megakernel",
				BasePTX:         testMegakernelPTX,
				TargetArch:      "sm_107a",
				MaxSharedPerSM:  233472,
				MaxSharedPerCTA: 232448,
				MaxWarpsPerSM:   64,
				Candidates:      validCand,
			},
			wantErr: false,
		},
		{
			name: "PerCTAAbovePerSM",
			cfg: cudaautotune.CampaignConfig{
				EntryName:       "open_flapping_megakernel",
				BasePTX:         testMegakernelPTX,
				TargetArch:      "sm_121a",
				MaxSharedPerSM:  102400,
				MaxSharedPerCTA: 102401,
				Candidates:      validCand,
			},
			wantErr: true,
		},
		{
			name: "EmptyEntryName",
			cfg: cudaautotune.CampaignConfig{
				BasePTX:    testMegakernelPTX,
				Candidates: validCand,
			},
			wantErr: true,
		},
		{
			name: "EmptyBasePTX",
			cfg: cudaautotune.CampaignConfig{
				EntryName:  "open_flapping_megakernel",
				Candidates: validCand,
			},
			wantErr: true,
		},
		{
			name: "InvalidThreadsPerCTA",
			cfg: cudaautotune.CampaignConfig{
				EntryName:     "open_flapping_megakernel",
				BasePTX:       testMegakernelPTX,
				ThreadsPerCTA: 100,
				Candidates:    validCand,
			},
			wantErr: true,
		},
		{
			name: "NoCandidates",
			cfg: cudaautotune.CampaignConfig{
				EntryName: "open_flapping_megakernel",
				BasePTX:   testMegakernelPTX,
			},
			wantErr: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, err := cudaautotune.NewCampaign(tc.cfg)
			if (err != nil) != tc.wantErr {
				t.Fatalf("NewCampaign() error = %v, wantErr %v", err, tc.wantErr)
			}
		})
	}
}

func TestCampaignEvaluateAndHeuristicSelection(t *testing.T) {
	const (
		ptxasLogSpill40 = `ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function 'open_flapping_megakernel' for 'sm_121a'
ptxas info    : Function properties for open_flapping_megakernel
    64 bytes stack frame, 48 bytes spill stores, 64 bytes spill loads
ptxas info    : Used 40 registers, 12288 bytes smem, 384 bytes cmem[0]
`
		ptxasLogClean64 = `ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function 'open_flapping_megakernel' for 'sm_121a'
ptxas info    : Function properties for open_flapping_megakernel
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 64 registers, 12288 bytes smem, 384 bytes cmem[0]
`
		ptxasLogClean96 = `ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function 'open_flapping_megakernel' for 'sm_121a'
ptxas info    : Function properties for open_flapping_megakernel
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 96 registers, 12288 bytes smem, 384 bytes cmem[0]
`
		ptxasLogBloated128 = `ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function 'open_flapping_megakernel' for 'sm_121a'
ptxas info    : Function properties for open_flapping_megakernel
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 128 registers, 16384 bytes smem, 384 bytes cmem[0]
`
	)

	cfg := cudaautotune.CampaignConfig{
		EntryName:      "open_flapping_megakernel",
		BasePTX:        testMegakernelPTX,
		TargetArch:     "sm_121a",
		ThreadsPerCTA:  256,
		MaxRegsPerSM:   32768,
		MaxSharedPerSM: 101376,
		MaxWarpsPerSM:  48,
		ColdCallees:    []string{"gpu_doom_worker_always"},
		Candidates: []cudaautotune.AutotuneCandidate{
			{
				Name:            "reg40_spilling",
				MaxNReg:         40,
				UnrollFactor:    2,
				PipelineStages:  2,
				SharedBytes:     12288,
				PTXASVerboseLog: ptxasLogSpill40,
			},
			{
				Name:            "reg64_2cta_clean",
				MaxNReg:         64,
				UnrollFactor:    4,
				PipelineStages:  3,
				SharedBytes:     12288,
				PTXASVerboseLog: ptxasLogClean64,
			},
			{
				Name:            "reg96_1cta_clean",
				MaxNReg:         96,
				UnrollFactor:    4,
				PipelineStages:  3,
				SharedBytes:     12288,
				PTXASVerboseLog: ptxasLogClean96,
			},
			{
				Name:            "reg128_1cta_bloated",
				MaxNReg:         128,
				UnrollFactor:    8,
				PipelineStages:  4,
				SharedBytes:     16384,
				PTXASVerboseLog: ptxasLogBloated128,
			},
			{
				Name:           "shared_overflow_refused",
				MaxNReg:        64,
				UnrollFactor:   4,
				PipelineStages: 4,
				SharedBytes:    131072,
			},
		},
	}

	camp, err := cudaautotune.NewCampaign(cfg)
	if err != nil {
		t.Fatalf("NewCampaign: %v", err)
	}

	receipts, err := camp.EvaluateAll()
	if err != nil {
		t.Fatalf("EvaluateAll: %v", err)
	}
	if len(receipts) != 5 {
		t.Fatalf("len(receipts) = %d, want 5", len(receipts))
	}

	wantTable := []struct {
		name        string
		wantState   cudaautotune.EvalState
		wantErr     error
		wantRegs    int
		wantSpillSt int
		wantSpillLd int
		wantCTAs    int
		wantWarps   int
		wantSubstr  string
	}{
		{
			name:        "reg40_spilling",
			wantState:   cudaautotune.StatePending,
			wantErr:     cuda.ErrHardwarePending,
			wantRegs:    40,
			wantSpillSt: 48,
			wantSpillLd: 64,
			wantCTAs:    3,
			wantWarps:   24,
			wantSubstr:  ".maxnreg 40",
		},
		{
			name:       "reg64_2cta_clean",
			wantState:  cudaautotune.StatePending,
			wantErr:    cuda.ErrHardwarePending,
			wantRegs:   64,
			wantCTAs:   2,
			wantWarps:  16,
			wantSubstr: ".maxnreg 64",
		},
		{
			name:       "reg96_1cta_clean",
			wantState:  cudaautotune.StatePending,
			wantErr:    cuda.ErrHardwarePending,
			wantRegs:   96,
			wantCTAs:   1,
			wantWarps:  8,
			wantSubstr: ".maxnreg 96",
		},
		{
			name:       "reg128_1cta_bloated",
			wantState:  cudaautotune.StatePending,
			wantErr:    cuda.ErrHardwarePending,
			wantRegs:   128,
			wantCTAs:   1,
			wantWarps:  8,
			wantSubstr: ".maxnreg 128",
		},
		{
			name:       "shared_overflow_refused",
			wantState:  cudaautotune.StateRefused,
			wantErr:    cuda.ErrUnsupported,
			wantRegs:   64,
			wantCTAs:   0,
			wantWarps:  0,
			wantSubstr: ".maxnreg 64",
		},
	}

	for i, want := range wantTable {
		got := receipts[i]
		if got.Candidate.Name != want.name {
			t.Fatalf("receipt[%d].Candidate.Name = %q, want %q", i, got.Candidate.Name, want.name)
		}
		if got.State != want.wantState {
			t.Errorf("%s: State = %q, want %q (err=%v)", want.name, got.State, want.wantState, got.Err)
		}
		if !errors.Is(got.Err, want.wantErr) {
			t.Errorf("%s: Err = %v, want errors.Is(_, %v)", want.name, got.Err, want.wantErr)
		}
		if got.RegistersPerThread != want.wantRegs {
			t.Errorf("%s: RegistersPerThread = %d, want %d", want.name, got.RegistersPerThread, want.wantRegs)
		}
		if got.SpillStoreBytes != want.wantSpillSt || got.SpillLoadBytes != want.wantSpillLd {
			t.Errorf("%s: spills = (%d, %d), want (%d, %d)",
				want.name, got.SpillStoreBytes, got.SpillLoadBytes, want.wantSpillSt, want.wantSpillLd)
		}
		if got.ActiveCTAsPerSM != want.wantCTAs || got.ActiveWarpsPerSM != want.wantWarps {
			t.Errorf("%s: occupancy = (%d CTAs, %d warps), want (%d CTAs, %d warps)",
				want.name, got.ActiveCTAsPerSM, got.ActiveWarpsPerSM, want.wantCTAs, want.wantWarps)
		}
		if !strings.Contains(got.SpecializedPTX, want.wantSubstr) {
			t.Errorf("%s: SpecializedPTX missing %q:\n%s", want.name, want.wantSubstr, got.SpecializedPTX)
		}
		if !strings.Contains(got.SpecializedPTX, `.pragma "nounroll";`) {
			t.Errorf("%s: SpecializedPTX missing cold callee pragma", want.name)
		}
		mod, err := ptx.ParseString(got.SpecializedPTX)
		if err != nil {
			t.Fatalf("%s: ParseString(SpecializedPTX): %v", want.name, err)
		}
		k := mod.Kernel("open_flapping_megakernel")
		if k == nil {
			t.Fatalf("%s: missing kernel open_flapping_megakernel", want.name)
		}
		if k.Tuning.MaxNReg != got.Candidate.MaxNReg {
			t.Errorf("%s: parsed MaxNReg = %d, want %d", want.name, k.Tuning.MaxNReg, got.Candidate.MaxNReg)
		}
	}

	bestH, err := camp.BestHeuristic()
	if err != nil {
		t.Fatalf("BestHeuristic: %v", err)
	}
	if bestH.Candidate.Name != "reg64_2cta_clean" {
		t.Errorf("BestHeuristic = %q (score=%.2f), want \"reg64_2cta_clean\"", bestH.Candidate.Name, bestH.HeuristicScore)
	}
	if bestH.HeuristicScore <= receipts[0].HeuristicScore {
		t.Errorf("clean 64-reg score (%.2f) should beat spilling 40-reg score (%.2f)",
			bestH.HeuristicScore, receipts[0].HeuristicScore)
	}
	if bestH.HeuristicScore <= receipts[3].HeuristicScore {
		t.Errorf("2-CTA 64-reg score (%.2f) should beat 1-CTA 128-reg score (%.2f)",
			bestH.HeuristicScore, receipts[3].HeuristicScore)
	}

	_, err = camp.BestMeasured()
	if !errors.Is(err, cuda.ErrHardwarePending) {
		t.Errorf("BestMeasured() on unmeasured campaign error = %v, want errors.Is(_, %v)",
			err, cuda.ErrHardwarePending)
	}
}

func TestCampaignRefusedAndMeasuredStates(t *testing.T) {
	tests := []struct {
		name             string
		maxRegsPerSM     int
		maxSharedPerSM   int
		candidates       []cudaautotune.AutotuneCandidate
		wantBestMeasured string
		wantMeasuredErr  error
		wantHeuristicErr error
	}{
		{
			name:           "MeasuredHardwareTimingsSelectLowestLatency",
			maxRegsPerSM:   65536,
			maxSharedPerSM: 101376,
			candidates: []cudaautotune.AutotuneCandidate{
				{
					Name:              "reg64_s2_u2",
					MaxNReg:           64,
					UnrollFactor:      2,
					PipelineStages:    2,
					SharedBytes:       8192,
					MeasuredLatencyNs: 18400,
				},
				{
					Name:              "reg64_s3_u4",
					MaxNReg:           64,
					UnrollFactor:      4,
					PipelineStages:    3,
					SharedBytes:       12288,
					MeasuredLatencyNs: 14200,
				},
				{
					Name:              "reg128_s4_u8",
					MaxNReg:           128,
					UnrollFactor:      8,
					PipelineStages:    4,
					SharedBytes:       16384,
					MeasuredLatencyNs: 19900,
				},
			},
			wantBestMeasured: "reg64_s3_u4",
		},
		{
			name:           "AllCandidatesRefusedByRegisterOrSharedCeiling",
			maxRegsPerSM:   16384,
			maxSharedPerSM: 32768,
			candidates: []cudaautotune.AutotuneCandidate{
				{
					Name:           "regs_exceed_sm",
					MaxNReg:        128,
					UnrollFactor:   4,
					PipelineStages: 3,
					SharedBytes:    8192,
				},
				{
					Name:           "shared_exceeds_sm",
					MaxNReg:        64,
					UnrollFactor:   2,
					PipelineStages: 2,
					SharedBytes:    65536,
				},
			},
			wantMeasuredErr:  cuda.ErrUnsupported,
			wantHeuristicErr: cuda.ErrUnsupported,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			camp, err := cudaautotune.NewCampaign(cudaautotune.CampaignConfig{
				EntryName:      "open_flapping_megakernel",
				BasePTX:        testMegakernelPTX,
				TargetArch:     "sm_121a",
				ThreadsPerCTA:  256,
				MaxRegsPerSM:   tc.maxRegsPerSM,
				MaxSharedPerSM: tc.maxSharedPerSM,
				Candidates:     tc.candidates,
			})
			if err != nil {
				t.Fatalf("NewCampaign: %v", err)
			}

			_, errH := camp.BestHeuristic()
			if tc.wantHeuristicErr != nil {
				if !errors.Is(errH, tc.wantHeuristicErr) {
					t.Fatalf("BestHeuristic error = %v, want %v", errH, tc.wantHeuristicErr)
				}
			} else if errH != nil {
				t.Fatalf("BestHeuristic unexpected error: %v", errH)
			}

			bestM, errM := camp.BestMeasured()
			if tc.wantMeasuredErr != nil {
				if !errors.Is(errM, tc.wantMeasuredErr) {
					t.Fatalf("BestMeasured error = %v, want %v", errM, tc.wantMeasuredErr)
				}
				return
			}
			if errM != nil {
				t.Fatalf("BestMeasured unexpected error: %v", errM)
			}
			if bestM.State != cudaautotune.StateMeasured {
				t.Errorf("bestM.State = %q, want %q", bestM.State, cudaautotune.StateMeasured)
			}
			if bestM.Err != nil {
				t.Errorf("bestM.Err = %v, want nil", bestM.Err)
			}
			if bestM.Candidate.Name != tc.wantBestMeasured {
				t.Errorf("BestMeasured = %q (%d ns), want %q",
					bestM.Candidate.Name, bestM.MeasuredLatencyNs, tc.wantBestMeasured)
			}
		})
	}
}

// TestCampaignSharedLimitIsPerCTA checks that a candidate is refused at the
// target's per-CTA opt-in limit from cudadevicetable, not at its per-SM
// capacity, and that each target gets its own limits rather than GB10's.
func TestCampaignSharedLimitIsPerCTA(t *testing.T) {
	tests := []struct {
		target  string
		shared  int
		refused bool
	}{
		{"sm_121a", 101376, false}, // GB10: 99 KB per CTA
		{"sm_121a", 102400, true},  // GB10's 100 KB per SM
		{"sm_90a", 232448, false},  // H200: 227 KB per CTA
		{"sm_90a", 233472, true},   // H200's 228 KB per SM
		{"sm_90", 150000, false},   // plain target: sm_90a's limits
		{"sm_89", 101377, true},    // Ada: 99 KB per CTA
	}
	for _, tt := range tests {
		t.Run(fmt.Sprintf("%s/%d", tt.target, tt.shared), func(t *testing.T) {
			camp, err := cudaautotune.NewCampaign(cudaautotune.CampaignConfig{
				EntryName:  "open_flapping_megakernel",
				BasePTX:    testMegakernelPTX,
				TargetArch: tt.target,
				Candidates: []cudaautotune.AutotuneCandidate{{Name: "c", MaxNReg: 32, SharedBytes: tt.shared}},
			})
			if err != nil {
				t.Fatal(err)
			}
			recs, err := camp.EvaluateAll()
			if err != nil {
				t.Fatal(err)
			}
			if got := recs[0].State == cudaautotune.StateRefused; got != tt.refused {
				t.Errorf("refused = %v (%v), want %v", got, recs[0].Err, tt.refused)
			}
		})
	}
}
