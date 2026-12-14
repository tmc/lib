package limiter

import (
	"math"
	"slices"
	"testing"
)

func TestAnalyzeOccupancyAndMutations(t *testing.T) {
	// Clean full-wave launch on GB10 (48 SMs, 2 resident blocks/SM = 96 blocks/wave, 4 full waves = 384 CTAs).
	base := OccupancyInput{
		Kernel: "bf16_flash_attn_fwd",
		Launch: Launch{
			Grid:               [3]int{384, 1, 1},
			Block:              [3]int{256, 1, 1},
			RegistersPerThread: 96,
			SharedBytes:        32768,
			SMs:                48,
		},
		LocalSpillBytes:     0,
		ResidentBlocksPerSM: 2,
		MaxWarpsPerSM:       48,
		Metrics: map[string]float64{
			"sm__warps_active.avg.pct_of_peak_sustained_active": 30.0,
		},
	}

	rep, err := AnalyzeOccupancy(base)
	if err != nil {
		t.Fatalf("AnalyzeOccupancy: %v", err)
	}
	if !rep.Pass() {
		t.Fatalf("expected GREEN pass, got flags=%v", rep.Flags)
	}
	if rep.CapacityPerWave != 96 || rep.FullWaves != 4 || rep.TailBlocks != 0 {
		t.Errorf("waves geometry: cap=%d full=%d tail=%d, want 96/4/0", rep.CapacityPerWave, rep.FullWaves, rep.TailBlocks)
	}
	if math.Abs(rep.TailEfficiency-1.0) > 1e-6 {
		t.Errorf("TailEfficiency = %.6f, want 1.0", rep.TailEfficiency)
	}
	// 2 blocks * 8 warps / 48 max warps = 33.333%
	if math.Abs(rep.TheoreticalOccupancyPct-33.333333) > 1e-3 {
		t.Errorf("TheoreticalOccupancyPct = %.4f, want 33.3333", rep.TheoreticalOccupancyPct)
	}
	if math.Abs(rep.AchievedOccupancyPct-30.0) > 1e-6 {
		t.Errorf("AchievedOccupancyPct = %.4f, want 30.0", rep.AchievedOccupancyPct)
	}

	// RED Mutation 1: register spills (168 B, matching bwd_dkv __launch_bounds__ dead-end).
	t.Run("RED_mutant_register_spills", func(t *testing.T) {
		m := base
		m.LocalSpillBytes = 168
		r, err := AnalyzeOccupancy(m)
		if err != nil {
			t.Fatalf("AnalyzeOccupancy: %v", err)
		}
		if r.Pass() || !slices.Contains(r.Flags, FlagRegisterSpills) || !r.HasSpills {
			t.Fatalf("spill mutant did not trigger %s: flags=%v hasSpills=%v", FlagRegisterSpills, r.Flags, r.HasSpills)
		}
		t.Logf("RED_CONFIRMED spill mutant: spill=%dB flags=%v", r.LocalSpillBytes, r.Flags)
	})

	// RED Mutation 2: severe tail wave (1 wave + 1 block = 97 CTAs -> 50.5% tail efficiency, 47 idle SMs).
	t.Run("RED_mutant_severe_tail_wave", func(t *testing.T) {
		m := base
		m.Launch.Grid = [3]int{97, 1, 1}
		r, err := AnalyzeOccupancy(m)
		if err != nil {
			t.Fatalf("AnalyzeOccupancy: %v", err)
		}
		if r.Pass() || !slices.Contains(r.Flags, FlagSevereTailEffect) {
			t.Fatalf("tail mutant did not trigger %s: tailEff=%.3f flags=%v", FlagSevereTailEffect, r.TailEfficiency, r.Flags)
		}
		if r.IdleSMsInTail != 47 {
			t.Errorf("IdleSMsInTail = %d, want 47", r.IdleSMsInTail)
		}
		t.Logf("RED_CONFIRMED tail mutant: waves=%.3f tailEff=%.3f idleSMs=%d flags=%v",
			r.Waves, r.TailEfficiency, r.IdleSMsInTail, r.Flags)
	})

	// RED Mutation 3: underfilled grid (24 CTAs < 48 SMs).
	t.Run("RED_mutant_underfilled_grid", func(t *testing.T) {
		m := base
		m.Launch.Grid = [3]int{24, 1, 1}
		r, err := AnalyzeOccupancy(m)
		if err != nil {
			t.Fatalf("AnalyzeOccupancy: %v", err)
		}
		if r.Pass() || !slices.Contains(r.Flags, FlagUnderfilledGrid) {
			t.Fatalf("underfilled grid mutant did not trigger %s: flags=%v", FlagUnderfilledGrid, r.Flags)
		}
		t.Logf("RED_CONFIRMED underfilled grid: ctas=%d sms=%d flags=%v", r.CTAs, r.SMs, r.Flags)
	})

	// RED Mutation 4: achieved occupancy collapses below 50% of theoretical.
	t.Run("RED_mutant_low_achieved_occupancy", func(t *testing.T) {
		m := base
		m.Metrics = map[string]float64{
			"sm__warps_active.avg.pct_of_peak_sustained_active": 10.0, // < 0.5 * 33.33%
		}
		r, err := AnalyzeOccupancy(m)
		if err != nil {
			t.Fatalf("AnalyzeOccupancy: %v", err)
		}
		if r.Pass() || !slices.Contains(r.Flags, FlagLowAchievedOccupancy) {
			t.Fatalf("low achieved occupancy mutant did not trigger %s: theo=%.1f ach=%.1f flags=%v",
				FlagLowAchievedOccupancy, r.TheoreticalOccupancyPct, r.AchievedOccupancyPct, r.Flags)
		}
		t.Logf("RED_CONFIRMED low achieved occupancy: theo=%.1f%% ach=%.1f%% gap=%.1f%% flags=%v",
			r.TheoreticalOccupancyPct, r.AchievedOccupancyPct, r.OccupancyGapPct, r.Flags)
	})
}
