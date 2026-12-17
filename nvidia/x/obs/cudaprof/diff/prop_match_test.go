package diff_test

import (
	"math"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/diff"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/sasslint"
)

func TestTier3PropFingerprintMatcher(t *testing.T) {
	rmsBaseSASS := diff.ProfileSASS(sasslint.SASSStats{
		Kernel:       "llama_rmsnorm_f32",
		Arch:         "sm_121a",
		Instructions: 84,
		OpcodeCounts: map[string]int{"FFMA": 24, "MUFU.RSQ": 2},
	})
	rmsCandSASS := diff.ProfileSASS(sasslint.SASSStats{
		Kernel:       "go_rms_norm_kernel",
		Arch:         "sm_121a",
		Instructions: 92,
		OpcodeCounts: map[string]int{"FFMA": 28, "MUFU.RSQ": 2},
	})
	atomicSASS := diff.ProfileSASS(sasslint.SASSStats{
		Kernel:       "reduce_atomic",
		Arch:         "sm_121a",
		Instructions: 48,
		OpcodeCounts: map[string]int{"FFMA": 8, "ATOMG.ADD": 4},
	})
	fmaSASS := diff.ProfileSASS(sasslint.SASSStats{
		Kernel:       "elemwise_fma",
		Arch:         "sm_121a",
		Instructions: 40,
		OpcodeCounts: map[string]int{"FFMA": 16},
	})
	dp4aSASS := diff.ProfileSASS(sasslint.SASSStats{
		Kernel:       "quant_dp4a",
		Arch:         "sm_121a",
		Instructions: 120,
		OpcodeCounts: map[string]int{"IDP.4A.S8.S8": 32, "FFMA": 4},
	})
	mmaSASS := diff.ProfileSASS(sasslint.SASSStats{
		Kernel:       "tc_mma",
		Arch:         "sm_121a",
		Instructions: 160,
		OpcodeCounts: map[string]int{"HMMA.16816.F32": 16, "FFMA": 8},
	})

	t.Run("unique_1to1_match_across_all_buckets", func(t *testing.T) {
		base := &diff.Snapshot{
			Telemetry: healthyTelemetry(2100),
			Memory:    healthyMemory(64),
			Ops: []diff.OpInput{
				{Phase: "decode", Kernel: "llama_rmsnorm_f32", WallMS: 2.0, Launches: 64, SASS: rmsBaseSASS},
				{Phase: "decode", Kernel: "llama_scatter_atomic", WallMS: 1.2, Launches: 16, SASS: atomicSASS},
				{Phase: "decode", Kernel: "llama_add_fma", WallMS: 0.9, Launches: 32, SASS: fmaSASS},
				{Phase: "decode", Kernel: "llama_dp4a_vec", WallMS: 4.5, Launches: 28, SASS: dp4aSASS},
				{Phase: "prefill", Kernel: "llama_tc_proj", WallMS: 9.0, Launches: 12, SASS: mmaSASS},
			},
		}
		cand := &diff.Snapshot{
			Parity:    healthyParity("", "", ""),
			Telemetry: healthyTelemetry(2100),
			Memory:    healthyMemory(64),
			Ops: []diff.OpInput{
				{Phase: "decode", Kernel: "go_rms_norm_kernel", Source: "nn/norm.cu:41", WallMS: 2.8, Launches: 64, SASS: rmsCandSASS},
				{Phase: "decode", Kernel: "go_atomic_reduce", Source: "nn/red.cu:18", WallMS: 1.5, Launches: 16, SASS: atomicSASS},
				{Phase: "decode", Kernel: "go_residual_add", Source: "nn/add.cu:10", WallMS: 1.0, Launches: 32, SASS: fmaSASS},
				{Phase: "decode", Kernel: "go_q8_vec", Source: "nn/q8.cu:77", WallMS: 5.5, Launches: 28, SASS: dp4aSASS},
				{Phase: "prefill", Kernel: "go_mma_proj", Source: "nn/mma.cu:90", WallMS: 7.5, Launches: 12, SASS: mmaSASS},
			},
		}

		d := diff.Compare(base, nil, cand)
		if len(d.Ops) != 5 {
			t.Fatalf("matched ops = %d, want 5: %+v", len(d.Ops), d.Ops)
		}
		if len(d.UnmatchedOps) != 0 {
			t.Fatalf("unmatched ops = %d, want 0: %+v", len(d.UnmatchedOps), d.UnmatchedOps)
		}
		wantByCand := map[string]struct {
			baseKernel string
			key        string
			deltaMS    float64
		}{
			"go_rms_norm_kernel": {"llama_rmsnorm_f32", "prop:fp32_fma:fastmath:L64", 0.8},
			"go_atomic_reduce":   {"llama_scatter_atomic", "prop:fp32_fma:atomic:L16", 0.3},
			"go_residual_add":    {"llama_add_fma", "prop:fp32_fma:fma:L32", 0.1},
			"go_q8_vec":          {"llama_dp4a_vec", "prop:dp4a:dp4a:L28", 1.0},
			"go_mma_proj":        {"llama_tc_proj", "prop:mma:mma:L12", -1.5},
		}
		for _, op := range d.Ops {
			if op.MatchTier != diff.MatchTierPropFingerprint {
				t.Errorf("op %s MatchTier = %q, want %q", op.CandKernel, op.MatchTier, diff.MatchTierPropFingerprint)
			}
			want, ok := wantByCand[op.CandKernel]
			if !ok {
				t.Errorf("unexpected matched cand kernel %q", op.CandKernel)
				continue
			}
			if op.BaseKernel != want.baseKernel || op.Key != want.key || math.Abs(op.DeltaWallMS-want.deltaMS) > 1e-9 {
				t.Errorf("op %s = (base=%q key=%q delta=%.3f), want (base=%q key=%q delta=%.3f)",
					op.CandKernel, op.BaseKernel, op.Key, op.DeltaWallMS, want.baseKernel, want.key, want.deltaMS)
			}
			if op.SASS == nil || op.SASS.Status != diff.StatusMeasured {
				t.Errorf("op %s missing measured SASSDelta: %+v", op.CandKernel, op.SASS)
			}
		}
	})

	t.Run("ambiguous_collision_left_unmatched", func(t *testing.T) {
		base := &diff.Snapshot{
			Telemetry: healthyTelemetry(2100),
			Memory:    healthyMemory(64),
			Ops: []diff.OpInput{
				// Two base ops share identical fingerprint (decode + fp32_fma + fma + 32 launches).
				{Phase: "decode", Kernel: "base_add_a", WallMS: 1.0, Launches: 32, SASS: fmaSASS},
				{Phase: "decode", Kernel: "base_add_b", WallMS: 1.1, Launches: 32, SASS: fmaSASS},
				// Unique on base, but two colliding ops on cand.
				{Phase: "decode", Kernel: "base_rms_only", WallMS: 2.0, Launches: 64, SASS: rmsBaseSASS},
			},
		}
		cand := &diff.Snapshot{
			Parity:    healthyParity("", "", ""),
			Telemetry: healthyTelemetry(2100),
			Memory:    healthyMemory(64),
			Ops: []diff.OpInput{
				{Phase: "decode", Kernel: "cand_add_single", WallMS: 1.2, Launches: 32, SASS: fmaSASS},
				{Phase: "decode", Kernel: "cand_rms_1", WallMS: 2.1, Launches: 64, SASS: rmsCandSASS},
				{Phase: "decode", Kernel: "cand_rms_2", WallMS: 2.2, Launches: 64, SASS: rmsCandSASS},
			},
		}

		d := diff.Compare(base, nil, cand)
		if len(d.Ops) != 0 {
			t.Fatalf("ambiguous collisions must not match, got %+v", d.Ops)
		}
		if len(d.UnmatchedOps) != 6 {
			t.Fatalf("unmatched ops = %d, want 6: %+v", len(d.UnmatchedOps), d.UnmatchedOps)
		}
	})

	t.Run("zero_sass_and_different_phase_or_launches_left_unmatched", func(t *testing.T) {
		zeroSASS := diff.SASSProfile{} // Status == "" (unmeasured)
		copyOnlySASS := diff.ProfileSASS(sasslint.SASSStats{
			Kernel:       "memcpy_kernel",
			Arch:         "sm_121a",
			Instructions: 16,
			OpcodeCounts: map[string]int{"LDG": 8, "STG": 8},
		})
		base := &diff.Snapshot{
			Telemetry: healthyTelemetry(2100),
			Memory:    healthyMemory(64),
			Ops: []diff.OpInput{
				{Phase: "decode", Kernel: "base_no_sass", WallMS: 1.0, Launches: 10, SASS: zeroSASS},
				{Phase: "decode", Kernel: "base_copy_only", WallMS: 1.0, Launches: 11, SASS: copyOnlySASS},
				{Phase: "prefill", Kernel: "base_phase_mismatch", WallMS: 2.0, Launches: 20, SASS: fmaSASS},
				{Phase: "decode", Kernel: "base_launch_mismatch", WallMS: 2.0, Launches: 21, SASS: fmaSASS},
			},
		}
		cand := &diff.Snapshot{
			Parity:    healthyParity("", "", ""),
			Telemetry: healthyTelemetry(2100),
			Memory:    healthyMemory(64),
			Ops: []diff.OpInput{
				{Phase: "decode", Kernel: "cand_no_sass", WallMS: 1.2, Launches: 10, SASS: zeroSASS},
				{Phase: "decode", Kernel: "cand_copy_only", WallMS: 1.2, Launches: 11, SASS: copyOnlySASS},
				{Phase: "decode", Kernel: "cand_phase_mismatch", WallMS: 2.2, Launches: 20, SASS: fmaSASS},
				{Phase: "decode", Kernel: "cand_launch_mismatch", WallMS: 2.2, Launches: 22, SASS: fmaSASS},
			},
		}

		d := diff.Compare(base, nil, cand)
		if len(d.Ops) != 0 {
			t.Fatalf("zero-SASS / phase-mismatch / launch-mismatch must not match, got %+v", d.Ops)
		}
		if len(d.UnmatchedOps) != 8 {
			t.Fatalf("unmatched ops = %d, want 8: %+v", len(d.UnmatchedOps), d.UnmatchedOps)
		}
	})

	t.Run("nvtx_and_gemm_tiers_take_precedence_never_conflated", func(t *testing.T) {
		base := &diff.Snapshot{
			Telemetry: healthyTelemetry(2100),
			Memory:    healthyMemory(64),
			Ops: []diff.OpInput{
				{Phase: "decode", NVTXOp: "norm", Kernel: "base_norm", WallMS: 2.0, Launches: 64, SASS: rmsBaseSASS},
				{Phase: "decode", Kernel: "base_gemm", GEMM: &diff.GEMMShape{M: 1, N: 4096, K: 4096}, WallMS: 5.0, Launches: 32, SASS: mmaSASS},
				{Phase: "decode", Kernel: "base_untagged", WallMS: 1.0, Launches: 16, SASS: atomicSASS},
			},
		}
		cand := &diff.Snapshot{
			Parity:    healthyParity("", "", ""),
			Telemetry: healthyTelemetry(2100),
			Memory:    healthyMemory(64),
			Ops: []diff.OpInput{
				{Phase: "decode", NVTXOp: "norm", Kernel: "cand_norm", WallMS: 1.8, Launches: 64, SASS: rmsCandSASS},
				{Phase: "decode", Kernel: "cand_gemm", GEMM: &diff.GEMMShape{M: 1, N: 4096, K: 4096}, WallMS: 4.5, Launches: 32, SASS: mmaSASS},
				{Phase: "decode", Kernel: "cand_untagged", WallMS: 1.4, Launches: 16, SASS: atomicSASS},
			},
		}

		d := diff.Compare(base, nil, cand)
		if len(d.Ops) != 3 {
			t.Fatalf("matched ops = %d, want 3: %+v", len(d.Ops), d.Ops)
		}
		tiers := make(map[string]string, len(d.Ops))
		for _, op := range d.Ops {
			tiers[op.CandKernel] = op.MatchTier
		}
		if tiers["cand_norm"] != "nvtx" || tiers["cand_gemm"] != "gemm_nk" || tiers["cand_untagged"] != diff.MatchTierPropFingerprint {
			t.Fatalf("unexpected tiers: %+v", tiers)
		}
	})
}
