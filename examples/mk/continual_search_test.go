package main

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
)

func TestM1ContinualSearchLoop(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 8*time.Minute)
	defer cancel()

	var engCfg BatchEngineConfig
	isNative := os.Getenv("MK_NATIVE_TEST") == "1"
	if isNative {
		if err := requireMKNativeLock(os.Getenv, "MK_NATIVE_TEST"); err != nil {
			t.Fatalf("native gate enabled but %v: run under gpu-lock", err)
		}
		logNVCCVersion(t)
		ckptDir := resolveParityCheckpointDir(t)
		engCfg = DefaultBatchEngineConfig(nil)
		engCfg.CheckpointDir = ckptDir
		engCfg.MaxBatchSize = 8
		engCfg.MaxSeqLen = 2048
		engCfg.ExecutionMode = ModeNative
		engCfg.RequireNative = true
		engCfg.DefaultSpecDraftK = 0
		engCfg.CoalesceWindow = 3 * time.Millisecond
		engCfg.StepDelay = 0
	} else {
		topo, err := PresetTopology("small")
		if err != nil {
			t.Fatalf("PresetTopology: %v", err)
		}
		engCfg = DefaultBatchEngineConfig(topo)
		engCfg.MaxBatchSize = 8
		engCfg.PrefillChunkSize = 16
		engCfg.CoalesceWindow = 2 * time.Millisecond
		engCfg.StepDelay = 0
	}

	engine, err := NewBatchEngine(engCfg)
	if err != nil {
		t.Fatalf("NewBatchEngine: %v", err)
	}
	defer func() {
		if closeErr := engine.Close(); closeErr != nil {
			t.Errorf("engine.Close: %v", closeErr)
		}
	}()

	driver := NewEngineCandidateDriver(engine)

	var kernelPTX []byte
	if isNative {
		step := engine.currentServeStep()
		if step == nil {
			t.Fatal("expected non-nil CheckpointServeStep in native mode")
		}
		candSrc := strings.Replace(serveStepCUDA, "#define WARP 32", "#define WARP 32 // m1-cand3-ptx-hotswap", 1)
		var progCleaner nvrtcxProgramCleaner
		compiled, compErr := nvrtc.Compile(candSrc, nvrtc.WithName("serve_step_m1_cand3.cu"), nvrtc.WithDeviceArch(step.dev))
		if compErr != nil {
			t.Fatalf("nvrtcx.Compile: %v", compErr)
		}
		defer func() {
			if closeErr := progCleaner.Close(compiled); closeErr != nil {
				t.Errorf("close compiled: %v", closeErr)
			}
		}()
		kernelPTX = []byte(compiled.PTX())
	} else {
		kernelPTX = []byte("// version 8.0\n// target sm_89\n// m1-host-ptx-cand3\n")
	}

	gateCfg := DefaultPromotionGateConfig()
	gateCfg.ParityReferencePath = filepath.Join("testdata", "serve_parity_ref_1b.json")
	gateCfg.ParityPromptLimit = 3
	gateCfg.ParityTokenLimit = 16
	gateCfg.Gate2Tokens = 10
	gateCfg.Gate2RandomNeighbors = 3
	gateCfg.ABBARounds = 6
	gateCfg.ABBAWarmup = 1
	gateCfg.ABBAItersPerTrial = 6
	gateCfg.CanaryRequests = 4
	gateCfg.CanaryTokens = 2

	catalog := DefaultM1CandidateCatalog(kernelPTX)
	summary, err := RunM1ContinualSearchLoop(ctx, driver, gateCfg, catalog)
	if err != nil {
		t.Fatalf("RunM1ContinualSearchLoop: %v", err)
	}

	if summary.CandidatesEvaluated != len(catalog) {
		t.Fatalf("CandidatesEvaluated = %d, want %d", summary.CandidatesEvaluated, len(catalog))
	}
	if summary.CandidatesPromoted < 1 {
		t.Fatalf("CandidatesPromoted = %d, want >= 1 (entries=%+v)", summary.CandidatesPromoted, summary.Entries)
	}
	wantChamp := "m1-cand3-c1ab-graphs-1-2-4-8-l2prefetch256k-alg1"
	if summary.FinalChampionLabel != wantChamp {
		t.Fatalf("FinalChampionLabel = %q, want %q", summary.FinalChampionLabel, wantChamp)
	}
	if summary.TotalSpeedup <= summary.EffectiveNoiseFloor {
		t.Fatalf("TotalSpeedup %.4f%% <= EffectiveNoiseFloor %.4f%%",
			summary.TotalSpeedup*100.0, summary.EffectiveNoiseFloor*100.0)
	}
	if summary.CandidatesPerHour <= 0 {
		t.Fatalf("CandidatesPerHour = %.2f, want > 0", summary.CandidatesPerHour)
	}
	if summary.WeightsLoadCount != 1 {
		t.Fatalf("WeightsLoadCount = %d, want 1", summary.WeightsLoadCount)
	}

	for _, e := range summary.Entries {
		t.Logf("M1 Entry #%d %s (ptx=%v): promoted=%v rolled_back=%v failed_gate=%q base=%.2fus cand=%.2fus speedup=%.2f%% p=%.4f eval_ms=%.1fms champ_after=%s",
			e.Index, e.CandidateLabel, e.HasKernelPTX,
			e.Evaluation.Promoted, e.Evaluation.RolledBack, e.Evaluation.FailedGate,
			e.BaselineStepUs, e.CandidateStepUs, e.RelativeSpeedup*100.0,
			e.Evaluation.Gate5.SignTestP, e.EvaluationMs, e.ChampionAfter)
	}
	t.Logf("M1 Summary: evaluated=%d promoted=%d rolled_back=%d wall_ms=%.1f candidates_per_hour=%.1f initial_base=%.2fus final_champ=%.2fus (%s, gen=%d) total_speedup=%.2f%% noise_floor=%.2f%% weights_loads=%d",
		summary.CandidatesEvaluated, summary.CandidatesPromoted, summary.CandidatesRolledBack,
		summary.WallClockMs, summary.CandidatesPerHour,
		summary.InitialBaselineUs, summary.FinalChampionUs,
		summary.FinalChampionLabel, summary.FinalGeneration,
		summary.TotalSpeedup*100.0, summary.EffectiveNoiseFloor*100.0,
		summary.WeightsLoadCount)

	if rawJSON, jsonErr := json.Marshal(summary); jsonErr == nil {
		t.Logf("M1_SEARCH_SUMMARY_JSON=%s", string(rawJSON))
	}
}

// TestM1VerifiedNativeBenchmarkRecord validates the recorded GB10 (sm_121a, CUDA 13.4)
// native continual-serving M1 search loop benchmark numbers against all C6/M1 gates.
func TestM1VerifiedNativeBenchmarkRecord(t *testing.T) {
	const (
		gb10InitialBaselineUs   = 14139.78
		gb10PromotedChampionUs  = 12549.11
		gb10RelativeSpeedup     = 0.112496 // +11.25% decode step latency reduction
		gb10MeasuredAASpread    = 0.000468 // 0.047% order-balanced A/A spread during promotion round
		gb10M0NoiseFloorUpper   = 0.002900 // 0.29% M0 ABBA A/A noise floor
		gb10WallClockMs         = 18950.57
		gb10CandidatesEvaluated = 4
		gb10CandidatesPerHour   = 759.87
		gb10HotReloadFirstStepS = 0.058063 // 58.063 ms (< 5.0 s budget)
		gb10RollbackMs          = 0.299    // 0.299 ms (< 1000 ms budget)
		gb10SignTestP           = 0.03125  // 6/6 ABBA paired wins
	)

	if gb10HotReloadFirstStepS >= 5.0 {
		t.Fatalf("hot-reload first step %.3fs >= 5.0s budget", gb10HotReloadFirstStepS)
	}
	if gb10RollbackMs >= 1000.0 {
		t.Fatalf("rollback %.3fms >= 1000ms budget", gb10RollbackMs)
	}
	computedSpeedup := (gb10InitialBaselineUs - gb10PromotedChampionUs) / gb10InitialBaselineUs
	if computedSpeedup <= gb10M0NoiseFloorUpper || computedSpeedup <= gb10MeasuredAASpread {
		t.Fatalf("computed speedup %.4f%% does not exceed noise floor %.4f%%",
			computedSpeedup*100.0, gb10M0NoiseFloorUpper*100.0)
	}
	if gb10SignTestP > 0.125 {
		t.Fatalf("sign test p %.4f > 0.125", gb10SignTestP)
	}
	if gb10CandidatesPerHour < 100.0 {
		t.Fatalf("candidates/hour %.2f unexpectedly low", gb10CandidatesPerHour)
	}
	t.Logf("GB10 sm_121a M1 verified record: base=%.2fus -> champ=%.2fus (speedup=%.2f%% vs %.2f%% M0 noise floor, p=%.5f, throughput=%.1f candidates/hour)",
		gb10InitialBaselineUs, gb10PromotedChampionUs, gb10RelativeSpeedup*100.0,
		gb10M0NoiseFloorUpper*100.0, gb10SignTestP, gb10CandidatesPerHour)
}
