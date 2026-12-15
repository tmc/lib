package diff_test

import (
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/diff"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/sasslint"
)

func ptr[T any](v T) *T { return &v }

func healthyMemory(minAvail float64) diff.MemoryInput {
	return diff.MemoryInput{
		MinMemAvailStatus: diff.StatusMeasured,
		MinMemAvailGiB:    minAvail,
		RssFileStatus:     diff.StatusMeasured,
		RssFileDeltaGiB:   0.2,
		MajFltStatus:      diff.StatusMeasured,
		MajFlt:            0,
		TopAllocsStatus:   diff.StatusMeasured,
		TopAllocs:         []diff.AllocSummary{{Label: "kv_cache", Bytes: 2 << 30, Source: "engine/kv.go:42"}},
	}
}

func healthyTelemetry(clockMHz float64) diff.TelemetryInput {
	return diff.TelemetryInput{
		Status:             diff.StatusMeasured,
		CollectorFinalized: ptr(true),
		SMClockMHz:         ptr(clockMHz),
	}
}

func healthyParity(capSHA, binSHA, promptSHA string) *diff.ParityInput {
	return &diff.ParityInput{
		Status:        diff.StatusMeasured,
		Passed:        true,
		CaptureSHA256: capSHA,
		BinarySHA256:  binSHA,
		PromptSHA256:  promptSHA,
		TokenAgree:    128,
		TokenTotal:    128,
		FirstDiffPos:  -1,
		OutsideFrac:   ptr(0.0),
		AllFinite:     ptr(true),
	}
}

func TestCompareNilCandidate(t *testing.T) {
	d := diff.Compare(nil, nil, nil)
	if d.ExitCode != diff.ExitUsage {
		t.Fatalf("ExitCode = %d, want %d", d.ExitCode, diff.ExitUsage)
	}
	if d.BlockedBy != "input" {
		t.Fatalf("BlockedBy = %q, want input", d.BlockedBy)
	}
}

func TestGatePrecedenceAndUnmeasuredHonesty(t *testing.T) {
	t.Run("mem_floor_outranks_unfinalized_telemetry", func(t *testing.T) {
		cand := &diff.Snapshot{
			UnifiedMemory: true,
			Parity:        healthyParity("", "", ""),
			Telemetry: diff.TelemetryInput{
				Status:             diff.StatusMeasured,
				CollectorFinalized: ptr(false), // SIGKILL rc=137
			},
			Memory: diff.MemoryInput{
				MinMemAvailStatus: diff.StatusMeasured,
				MinMemAvailGiB:    7.4, // < 8.0 GiB default UM floor
				RssFileStatus:     diff.StatusMeasured,
				RssFileDeltaGiB:   78.7,
				MajFltStatus:      diff.StatusUnmeasured,
				TopAllocsStatus:   diff.StatusUnmeasured,
			},
			Phases: []diff.PhaseInput{{Name: "prefill", WallMS: 100, BusyMS: 80, IdleMS: 20}},
		}
		d := diff.Compare(nil, nil, cand)
		if d.ExitCode != diff.ExitBlocked {
			t.Fatalf("ExitCode = %d, want %d", d.ExitCode, diff.ExitBlocked)
		}
		if d.BlockedBy != "mem_floor" {
			t.Fatalf("BlockedBy = %q, want mem_floor", d.BlockedBy)
		}
		if len(d.Counterfactuals) != 0 || d.WithheldCount == 0 {
			t.Fatalf("perf counterfactuals should be withheld when blocked: got %d, withheld=%d", len(d.Counterfactuals), d.WithheldCount)
		}
		if d.Memory.MajFltStatus != diff.StatusUnmeasured {
			t.Fatalf("MajFltStatus = %q, want unmeasured", d.Memory.MajFltStatus)
		}
	})

	t.Run("parity_outranks_mem_floor_and_rejects_forged_pass", func(t *testing.T) {
		cand := &diff.Snapshot{
			UnifiedMemory: true,
			CaptureSHA256: "cap-aaa",
			BinarySHA256:  "bin-bbb",
			PromptSHA256:  "prm-ccc",
			Parity: &diff.ParityInput{
				Status:        diff.StatusMeasured,
				Passed:        true, // forged pass!
				CaptureSHA256: "cap-aaa",
				BinarySHA256:  "bin-bbb",
				PromptSHA256:  "prm-ccc",
				OutsideFrac:   ptr(0.05),
			},
			Telemetry: healthyTelemetry(2100),
			Memory:    healthyMemory(5.0), // also breaches mem floor
		}
		d := diff.Compare(nil, nil, cand)
		if d.ExitCode != diff.ExitBlocked || d.BlockedBy != "parity" {
			t.Fatalf("got ExitCode=%d BlockedBy=%q, want 4/parity", d.ExitCode, d.BlockedBy)
		}
		if d.Gates[0].Reason != "parity_outside_tolerance" {
			t.Fatalf("parity reason = %q, want parity_outside_tolerance", d.Gates[0].Reason)
		}
	})

	t.Run("mtime_only_and_hash_mismatch_rejected", func(t *testing.T) {
		for _, tc := range []struct {
			name   string
			parity *diff.ParityInput
			want   string
		}{
			{
				name: "mtime_only",
				parity: &diff.ParityInput{
					Status:    diff.StatusMeasured,
					Passed:    true,
					MTimeOnly: true,
				},
				want: "parity_mtime_only_rejected",
			},
			{
				name: "capture_sha_mismatch",
				parity: &diff.ParityInput{
					Status:        diff.StatusMeasured,
					Passed:        true,
					CaptureSHA256: "stale-cap",
					BinarySHA256:  "bin-1",
					PromptSHA256:  "prm-1",
				},
				want: "parity_capture_hash_mismatch",
			},
		} {
			t.Run(tc.name, func(t *testing.T) {
				cand := &diff.Snapshot{
					CaptureSHA256: "cap-1",
					BinarySHA256:  "bin-1",
					PromptSHA256:  "prm-1",
					Parity:        tc.parity,
					Telemetry:     healthyTelemetry(2100),
					Memory:        healthyMemory(64),
				}
				d := diff.Compare(nil, nil, cand)
				if d.ExitCode != diff.ExitBlocked || d.Gates[0].Reason != tc.want {
					t.Fatalf("got ExitCode=%d reason=%q, want 4/%s", d.ExitCode, d.Gates[0].Reason, tc.want)
				}
			})
		}
	})

	t.Run("unmeasured_is_never_pass", func(t *testing.T) {
		cand := &diff.Snapshot{
			UnifiedMemory: true,
			Phases:        []diff.PhaseInput{{Name: "steady_decode", WallMS: 10, BusyMS: 8, IdleMS: 2}},
		}
		d := diff.Compare(nil, nil, cand)
		if d.ExitCode != diff.ExitOK {
			t.Fatalf("ExitCode = %d, want 0 when only unmeasured", d.ExitCode)
		}
		for _, g := range d.Gates {
			if g.Status == diff.GatePass {
				t.Errorf("gate %s unexpectedly passed with missing telemetry", g.Name)
			}
			if g.Status != diff.GateUnmeasured || g.ValueStatus != diff.StatusUnmeasured {
				t.Errorf("gate %s = (%s, %s), want (unmeasured, unmeasured)", g.Name, g.Status, g.ValueStatus)
			}
			if g.HowToMeasure == "" {
				t.Errorf("gate %s missing HowToMeasure hint", g.Name)
			}
		}
	})
}

func TestDisjointPhaseDeltaAndWorkRelocation(t *testing.T) {
	base := &diff.Snapshot{
		WholeWallMS:   ptr(1000.0),
		ProcessWallMS: ptr(1050.0),
		Telemetry:     healthyTelemetry(2100),
		Memory:        healthyMemory(64),
		Phases: []diff.PhaseInput{
			{Name: "prefill", WallMS: 320.0, BusyMS: 300.0, IdleMS: 10.0, MemcpyMS: 5.0, LaunchTaxMS: 5.0, Launches: 120},
			{Name: "steady_decode", WallMS: 11.0, BusyMS: 9.0, IdleMS: 1.0, MemcpyMS: 0.2, LaunchTaxMS: 0.8, Launches: 10},
		},
	}
	prev := &diff.Snapshot{
		WholeWallMS:   ptr(1000.0),
		ProcessWallMS: ptr(1050.0),
		Telemetry:     healthyTelemetry(2100),
		Memory:        healthyMemory(64),
		Phases: []diff.PhaseInput{
			{Name: "prefill", WallMS: 361.8, BusyMS: 330.0, IdleMS: 15.0, MemcpyMS: 6.8, LaunchTaxMS: 10.0, Launches: 400},
			{Name: "steady_decode", WallMS: 11.14, BusyMS: 9.14, IdleMS: 1.0, MemcpyMS: 0.2, LaunchTaxMS: 0.8, Launches: 10},
		},
	}
	// Candidate shrinks prefill window by -24.1 ms, but WholeWallMS jumps +350 ms (CPU work relocation).
	cand := &diff.Snapshot{
		GitSHA:        "abc1234",
		GitDirty:      true,
		OverrideFlags: []string{"--allow-withheld"},
		WholeWallMS:   ptr(1350.0),
		ProcessWallMS: ptr(1420.0),
		Parity:        healthyParity("", "", ""),
		Telemetry:     healthyTelemetry(2100),
		Memory:        healthyMemory(64),
		Phases: []diff.PhaseInput{
			{Name: "prefill", WallMS: 337.7, BusyMS: 306.0, IdleMS: 14.9, MemcpyMS: 6.8, LaunchTaxMS: 10.0, Launches: 400},
			{Name: "steady_decode", WallMS: 11.14, BusyMS: 9.14, IdleMS: 1.0, MemcpyMS: 0.2, LaunchTaxMS: 0.8, Launches: 10},
		},
	}

	d := diff.Compare(base, prev, cand)
	if d.Mode != "3way" {
		t.Fatalf("Mode = %q, want 3way", d.Mode)
	}
	if !d.GitDirty || len(d.OverrideFlags) != 1 || d.OverrideFlags[0] != "--allow-withheld" {
		t.Fatalf("GitDirty/OverrideFlags not preserved: dirty=%v flags=%v", d.GitDirty, d.OverrideFlags)
	}
	for _, p := range d.Phases {
		sum := p.DeltaBusyMS + p.DeltaIdleMS + p.DeltaMemcpyMS + p.DeltaLaunchTaxMS
		if math.Abs(p.DeltaWallMS-sum) > 1e-9 {
			t.Errorf("phase %s violates disjoint identity: DeltaWall=%.6f != sum=%.6f", p.Phase, p.DeltaWallMS, sum)
		}
	}
	if d.WorkRelocation == nil || !d.WorkRelocation.Detected {
		t.Fatalf("expected WorkRelocation.Detected=true, got %+v", d.WorkRelocation)
	}
}

func TestOpAlignmentAndAllSMSASSDiff(t *testing.T) {
	baseSASS := diff.ProfileSASS(sasslint.SASSStats{
		Kernel:       "mul_mat_vec_q8_0",
		Arch:         "sm_121a",
		Instructions: 120,
		OpcodeCounts: map[string]int{"IDP.4A.S8.S8": 32, "FFMA": 4},
	})
	candSASS := diff.ProfileSASS(sasslint.SASSStats{
		Kernel:       "go_q8_mv",
		Arch:         "sm_121a",
		Instructions: 240,
		OpcodeCounts: map[string]int{"FFMA": 96, "MUFU.RSQ": 4, "ATOMG.ADD": 2},
	})
	if baseSASS.MathPipe != "dp4a" || candSASS.MathPipe != "fp32_fma" {
		t.Fatalf("unexpected pipes: base=%s cand=%s", baseSASS.MathPipe, candSASS.MathPipe)
	}
	if candSASS.FastMath != 4 || candSASS.Atomics != 2 {
		t.Fatalf("sm_121a fastmath/atomics missed: fastmath=%d atomics=%d", candSASS.FastMath, candSASS.Atomics)
	}

	base := &diff.Snapshot{
		Telemetry: healthyTelemetry(2100),
		Memory:    healthyMemory(64),
		Ops: []diff.OpInput{
			// 3 kernels sharing NVTX op=mlp_block (3-to-1 fusion test)
			{Phase: "prefill", NVTXOp: "mlp_block", Kernel: "gate_proj", WallMS: 4.0, Launches: 1},
			{Phase: "prefill", NVTXOp: "mlp_block", Kernel: "up_proj", WallMS: 4.0, Launches: 1},
			{Phase: "prefill", NVTXOp: "mlp_block", Kernel: "silu_mul", WallMS: 2.0, Launches: 1},
			// Tier-1 GEMM (N,K) match with different Go kernel name
			{Phase: "prefill", Kernel: "mul_mat_vec_q8_0", GEMM: &diff.GEMMShape{M: 1, N: 4096, K: 4096, DType: "int8"}, WallMS: 6.0, Launches: 32, SASS: baseSASS},
		},
	}
	cand := &diff.Snapshot{
		Parity:    healthyParity("", "", ""),
		Telemetry: healthyTelemetry(2100),
		Memory:    healthyMemory(64),
		Ops: []diff.OpInput{
			{Phase: "prefill", NVTXOp: "mlp_block", Kernel: "fused_mlp_go", Source: "model/mlp.go:118", WallMS: 8.5, Launches: 1},
			{Phase: "prefill", Kernel: "go_q8_mv", Source: "kernels/q8_mv.cu:214", GEMM: &diff.GEMMShape{M: 1, N: 4096, K: 4096, DType: "fp32"}, WallMS: 22.0, Launches: 32, SASS: candSASS},
			{Phase: "prefill", Kernel: "mystery_custom_kernel", Source: "kernels/custom.cu:19", WallMS: 1.5, Launches: 4},
		},
	}

	d := diff.Compare(base, nil, cand)
	if len(d.Ops) != 2 {
		t.Fatalf("matched ops = %d, want 2: %+v", len(d.Ops), d.Ops)
	}
	// Largest abs delta first: gemm:4096x4096 (+16.0 ms)
	gemmOp := d.Ops[0]
	if gemmOp.MatchTier != "gemm_nk" || gemmOp.Source != "kernels/q8_mv.cu:214" {
		t.Fatalf("unexpected top op: %+v", gemmOp)
	}
	if gemmOp.GEMMDiff != "dtype:int8->fp32" {
		t.Fatalf("GEMMDiff = %q, want dtype:int8->fp32", gemmOp.GEMMDiff)
	}
	if gemmOp.SASS == nil || !gemmOp.SASS.MathDowngrade || gemmOp.SASS.DeltaFastMath != 4 || gemmOp.SASS.DeltaAtomics != 2 {
		t.Fatalf("unexpected SASSDelta: %+v", gemmOp.SASS)
	}
	// Second op: NVTX 3-to-1 fused (-1.5 ms, -2 launches)
	nvtxOp := d.Ops[1]
	if nvtxOp.MatchTier != "nvtx" || math.Abs(nvtxOp.DeltaWallMS-(-1.5)) > 1e-9 || nvtxOp.DeltaLaunches != -2 {
		t.Fatalf("unexpected nvtx fused op: %+v", nvtxOp)
	}
	if len(d.UnmatchedOps) != 1 || !strings.Contains(d.UnmatchedOps[0].NVTXHint, `nvtx.RangePush("op=mystery_custom_kernel")`) {
		t.Fatalf("unexpected unmatched ops: %+v", d.UnmatchedOps)
	}
	if len(d.Counterfactuals) == 0 || d.Counterfactuals[0].Kind != "math_pipe" || d.Counterfactuals[0].Source != "kernels/q8_mv.cu:214" {
		t.Fatalf("expected math_pipe counterfactual preserving full source, got %+v", d.Counterfactuals)
	}
}

func TestAdaptiveClockDriftGate(t *testing.T) {
	base := &diff.Snapshot{
		Telemetry: healthyTelemetry(2000),
		Memory:    healthyMemory(64),
		Phases:    []diff.PhaseInput{{Name: "prefill", WallMS: 100, BusyMS: 100}},
	}
	// 3.4% clock drift on a +60% gap -> should NOT block (noise is tiny vs signal)
	bigGapCand := &diff.Snapshot{
		Parity:    healthyParity("", "", ""),
		Telemetry: healthyTelemetry(2068),
		Memory:    healthyMemory(64),
		Phases:    []diff.PhaseInput{{Name: "prefill", WallMS: 160, BusyMS: 160}},
	}
	if d := diff.Compare(base, nil, bigGapCand); d.ExitCode != diff.ExitOK {
		t.Fatalf("3.4%% drift on +60%% gap should pass, got ExitCode=%d (%s)", d.ExitCode, d.BlockedBy)
	}

	// 3.4% clock drift on a +4% gap -> MUST block
	smallGapCand := &diff.Snapshot{
		Parity:    healthyParity("", "", ""),
		Telemetry: healthyTelemetry(2068),
		Memory:    healthyMemory(64),
		Phases:    []diff.PhaseInput{{Name: "prefill", WallMS: 104, BusyMS: 104}},
	}
	if d := diff.Compare(base, nil, smallGapCand); d.ExitCode != diff.ExitBlocked || d.BlockedBy != "telemetry" {
		t.Fatalf("3.4%% drift on +4%% gap should block telemetry, got ExitCode=%d (%s)", d.ExitCode, d.BlockedBy)
	}
}
