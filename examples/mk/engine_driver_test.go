package main

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
)

func TestCandidateHotReload(t *testing.T) {
	t.Run("HostCandidateHotReloadAndRollback", func(t *testing.T) {
		topo, err := PresetTopology("small")
		if err != nil {
			t.Fatalf("PresetTopology: %v", err)
		}
		engCfg := DefaultBatchEngineConfig(topo)
		engCfg.MaxBatchSize = 8
		engCfg.PrefillChunkSize = 16
		engCfg.CoalesceWindow = 2 * time.Millisecond
		engCfg.StepDelay = 0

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
		ts := httptest.NewServer(NewServer(engine))
		defer ts.Close()

		ctx := context.Background()
		prompt := []int32{101, 202, 303, 404, 505, 606, 707, 808}

		baseResp, err := engine.Submit(ctx, GenerateRequest{
			RequestID:    "baseline-0",
			PromptTokens: prompt,
			MaxNewTokens: 12,
		})
		if err != nil {
			t.Fatalf("baseline Submit: %v", err)
		}
		if baseResp.CandidateGeneration != 1 {
			t.Fatalf("baseline CandidateGeneration = %d, want 1", baseResp.CandidateGeneration)
		}
		digestBefore := GreedyTokenDigest(baseResp.GeneratedTokens)
		weightsDigestBefore := engine.WeightsPointerDigest()
		weightsLoadBefore := engine.WeightsLoadCount()
		if weightsLoadBefore != 1 {
			t.Fatalf("WeightsLoadCount = %d, want 1", weightsLoadBefore)
		}

		// C1(b) step plan + Phase 6b CUDA graph recapture via driver.ReloadAndMeasureFirstStep.
		planCand := &StepPlanCandidate{
			Label:                 "plan-l2-splitkv-g124",
			GEMMTileID:            1,
			MatmulAlgID:           0,
			MatmulAlgByOp:         map[string]int{"q": 0, "down": 0},
			PrefillChunkSize:      32,
			GraphWidthBuckets:     []int{1, 2, 4},
			SplitKVFactor:         2,
			L2PrefetchWindowBytes: 262144,
			AttnThreads:           128,
		}
		ctrlResp, firstStepResp, err := driver.ReloadAndMeasureFirstStep(ctx, CandidateSpec{
			Label:             planCand.Label,
			Plan:              planCand,
			RecaptureGraphs:   true,
			GraphWidthBuckets: []int{1, 2, 4},
		}, GenerateRequest{
			RequestID:    "probe-gen-2",
			PromptTokens: prompt,
			MaxNewTokens: 4,
		})
		if err != nil {
			t.Fatalf("ReloadAndMeasureFirstStep: %v", err)
		}
		if ctrlResp.FirstMeasuredStepMs <= 0 || ctrlResp.FirstMeasuredStepMs >= 5000.0 {
			t.Fatalf("FirstMeasuredStepMs = %.3f ms, want in (0, 5000)", ctrlResp.FirstMeasuredStepMs)
		}
		if ctrlResp.CandidateGeneration < 2 {
			t.Fatalf("CandidateGeneration after reload = %d, want >= 2", ctrlResp.CandidateGeneration)
		}
		if firstStepResp.CandidateGeneration != ctrlResp.CandidateGeneration {
			t.Fatalf("firstStepResp.CandidateGeneration = %d, want %d", firstStepResp.CandidateGeneration, ctrlResp.CandidateGeneration)
		}
		if ctrlResp.WeightsLoadCount != weightsLoadBefore {
			t.Fatalf("WeightsLoadCount changed during hot-reload: got %d, want %d", ctrlResp.WeightsLoadCount, weightsLoadBefore)
		}
		if ctrlResp.WeightsPointerDigest != weightsDigestBefore {
			t.Fatalf("WeightsPointerDigest changed during hot-reload: got %q, want %q", ctrlResp.WeightsPointerDigest, weightsDigestBefore)
		}

		// C1(a) PTX candidate hot-reload via HTTP control endpoint /v1/candidate/control.
		httpReqBody, err := json.Marshal(CandidateControlRequest{
			Action: CandidateActionLoad,
			Candidate: CandidateSpec{
				Label:             "ptx-cand-gen3",
				PTX:               []byte("// synthetic ptx candidate for host control plane verification\n"),
				Plan:              planCand,
				RecaptureGraphs:   true,
				GraphWidthBuckets: []int{1, 2, 4, 8},
			},
		})
		if err != nil {
			t.Fatalf("marshal CandidateControlRequest: %v", err)
		}
		httpCtrlResp, err := http.Post(ts.URL+"/v1/candidate/control", "application/json", bytes.NewReader(httpReqBody))
		if err != nil {
			t.Fatalf("POST /v1/candidate/control: %v", err)
		}
		defer func() {
			if cerr := httpCtrlResp.Body.Close(); cerr != nil {
				t.Errorf("close body: %v", cerr)
			}
		}()
		if httpCtrlResp.StatusCode != http.StatusOK {
			b, _ := io.ReadAll(httpCtrlResp.Body)
			t.Fatalf("POST /v1/candidate/control status=%d: %s", httpCtrlResp.StatusCode, string(b))
		}
		var loadedViaHTTP CandidateControlResponse
		if err := json.NewDecoder(httpCtrlResp.Body).Decode(&loadedViaHTTP); err != nil {
			t.Fatalf("decode CandidateControlResponse: %v", err)
		}
		if loadedViaHTTP.CandidateGeneration <= ctrlResp.CandidateGeneration {
			t.Fatalf("HTTP load CandidateGeneration = %d, want > %d", loadedViaHTTP.CandidateGeneration, ctrlResp.CandidateGeneration)
		}
		if loadedViaHTTP.HotswapModuleDigest == "" {
			t.Fatalf("expected non-empty HotswapModuleDigest for PTX candidate")
		}

		// Verify /healthz stamps candidate_generation.
		hzResp, err := http.Get(ts.URL + "/healthz")
		if err != nil {
			t.Fatalf("GET /healthz: %v", err)
		}
		defer func() {
			if cerr := hzResp.Body.Close(); cerr != nil {
				t.Errorf("close healthz body: %v", cerr)
			}
		}()
		var hz HealthzResponse
		if err := json.NewDecoder(hzResp.Body).Decode(&hz); err != nil {
			t.Fatalf("decode HealthzResponse: %v", err)
		}
		if hz.CandidateGeneration != loadedViaHTTP.CandidateGeneration {
			t.Fatalf("healthz CandidateGeneration = %d, want %d", hz.CandidateGeneration, loadedViaHTTP.CandidateGeneration)
		}

		// Rollback via HTTP /v1/candidate/control and verify baseline greedy-token sha256 digest is restored.
		rbReqBody, err := json.Marshal(CandidateControlRequest{
			Action: CandidateActionRollback,
		})
		if err != nil {
			t.Fatalf("marshal rollback req: %v", err)
		}
		rbHTTPResp, err := http.Post(ts.URL+"/v1/candidate/control", "application/json", bytes.NewReader(rbReqBody))
		if err != nil {
			t.Fatalf("POST rollback: %v", err)
		}
		defer func() {
			if cerr := rbHTTPResp.Body.Close(); cerr != nil {
				t.Errorf("close rollback body: %v", cerr)
			}
		}()
		var rbOut CandidateControlResponse
		if err := json.NewDecoder(rbHTTPResp.Body).Decode(&rbOut); err != nil {
			t.Fatalf("decode rollback response: %v", err)
		}
		if !rbOut.RolledBack {
			t.Fatalf("expected RolledBack=true")
		}
		if rbOut.RollbackDurationMs >= 1000.0 {
			t.Fatalf("RollbackDurationMs = %.3f ms, want < 1000 ms", rbOut.RollbackDurationMs)
		}

		afterResp, err := engine.Submit(ctx, GenerateRequest{
			RequestID:    "post-rollback-0",
			PromptTokens: prompt,
			MaxNewTokens: 12,
		})
		if err != nil {
			t.Fatalf("post-rollback Submit: %v", err)
		}
		digestAfter := GreedyTokenDigest(afterResp.GeneratedTokens)
		if digestAfter != digestBefore {
			t.Fatalf("greedy token sha256 mismatch after rollback: got %s, want %s", digestAfter, digestBefore)
		}
		t.Logf("host hot-reload verified: first_step=%.3fms rollback=%.3fms digest=%s",
			ctrlResp.FirstMeasuredStepMs, rbOut.RollbackDurationMs, digestAfter)
	})

	if os.Getenv("MK_NATIVE_TEST") != "1" {
		t.Log("skipping native GPU subtest of TestCandidateHotReload (set MK_NATIVE_TEST=1 under gpu-lock)")
		return
	}
	if err := requireMKNativeLock(os.Getenv, "MK_NATIVE_TEST"); err != nil {
		t.Fatalf("native gate enabled but %v: run under gpu-lock", err)
	}
	logNVCCVersion(t)

	t.Run("NativeGPUCandidateHotReloadAndGraphRecapture", func(t *testing.T) {
		ckptDir := resolveParityCheckpointDir(t)
		refBytes, err := os.ReadFile(filepath.Join("testdata", "serve_parity_ref_1b.json"))
		if err != nil {
			t.Fatalf("read serve_parity_ref_1b.json: %v", err)
		}
		var ref serveParityReference
		if err := json.Unmarshal(refBytes, &ref); err != nil {
			t.Fatalf("unmarshal serve_parity_ref_1b.json: %v", err)
		}
		if len(ref.Prompts) == 0 {
			t.Fatal("empty reference prompts")
		}

		engCfg := DefaultBatchEngineConfig(nil)
		engCfg.CheckpointDir = ckptDir
		engCfg.MaxBatchSize = 4
		engCfg.MaxSeqLen = 2048
		engCfg.ExecutionMode = ModeNative
		engCfg.RequireNative = true
		engCfg.DefaultSpecDraftK = 0
		engCfg.CoalesceWindow = 5 * time.Millisecond
		engCfg.StepDelay = 0

		engine, err := NewBatchEngine(engCfg)
		if err != nil {
			t.Fatalf("NewBatchEngine(%s): %v", ckptDir, err)
		}
		defer func() {
			if closeErr := engine.Close(); closeErr != nil {
				t.Errorf("engine.Close: %v", closeErr)
			}
		}()

		ctx := context.Background()
		prompt0 := ref.Prompts[0].IDs
		const genTokens = 16

		baseResp, err := engine.Submit(ctx, GenerateRequest{
			RequestID:    "native-base-0",
			PromptTokens: prompt0,
			MaxNewTokens: genTokens,
			MinTokens:    genTokens,
			IgnoreEOS:    true,
		})
		if err != nil {
			t.Fatalf("baseline Submit: %v", err)
		}
		if baseResp.CandidateGeneration != 1 {
			t.Fatalf("baseline CandidateGeneration = %d, want 1", baseResp.CandidateGeneration)
		}
		digestBefore := GreedyTokenDigest(baseResp.GeneratedTokens)
		weightsDigestBefore := engine.WeightsPointerDigest()
		weightsLoadBefore := engine.WeightsLoadCount()
		if weightsLoadBefore != 1 {
			t.Fatalf("WeightsLoadCount = %d, want 1", weightsLoadBefore)
		}

		// Compile a real C1(a) PTX candidate from serveStepCUDA with a candidate banner comment.
		step := engine.currentServeStep()
		if step == nil {
			t.Fatal("expected non-nil CheckpointServeStep in native mode")
		}
		candSrc := strings.Replace(serveStepCUDA, "const int kMaxWarps = 32;", "const int kMaxWarps = 32; // candidate-ptx-hot-reload", 1)
		var progCleaner nvrtcxProgramCleaner
		compiled, err := nvrtc.Compile(candSrc, nvrtc.WithName("serve_step_cand.cu"), nvrtc.WithDeviceArch(step.dev))
		if err != nil {
			t.Fatalf("nvrtcx.Compile: %v", err)
		}
		defer func() {
			if closeErr := progCleaner.Close(compiled); closeErr != nil {
				t.Errorf("close compiled: %v", closeErr)
			}
		}()
		ptxBytes := []byte(compiled.PTX())

		driver := NewEngineCandidateDriver(engine)
		planCand := &StepPlanCandidate{
			Label:                 "native-c1ab-l2-256k-g124",
			MatmulAlgID:           0,
			MatmulAlgByOp:         map[string]int{"q": 0, "k": 0, "v": 0, "o": 0, "gate": 0, "up": 0, "down": 0},
			PrefillChunkSize:      64,
			GraphWidthBuckets:     []int{1, 2, 4},
			SplitKVFactor:         2,
			L2PrefetchWindowBytes: 262144,
			AttnThreads:           128,
		}

		ctrlResp, firstStepResp, err := driver.ReloadAndMeasureFirstStep(ctx, CandidateSpec{
			Label:             planCand.Label,
			PTX:               ptxBytes,
			Plan:              planCand,
			RecaptureGraphs:   true,
			GraphWidthBuckets: []int{1, 2, 4},
		}, GenerateRequest{
			RequestID:    "native-first-step-after-reload",
			PromptTokens: prompt0,
			MaxNewTokens: 1,
			MinTokens:    1,
			IgnoreEOS:    true,
		})
		if err != nil {
			t.Fatalf("native ReloadAndMeasureFirstStep: %v", err)
		}
		if ctrlResp.FirstMeasuredStepMs <= 0 || ctrlResp.FirstMeasuredStepMs >= 5000.0 {
			t.Fatalf("native FirstMeasuredStepMs = %.3f ms, want < 5000.0 ms", ctrlResp.FirstMeasuredStepMs)
		}
		if ctrlResp.WeightsLoadCount != 1 {
			t.Fatalf("native WeightsLoadCount = %d, want 1 (weights must not be reloaded)", ctrlResp.WeightsLoadCount)
		}
		if ctrlResp.WeightsPointerDigest != weightsDigestBefore {
			t.Fatalf("native WeightsPointerDigest changed: got %s, want %s", ctrlResp.WeightsPointerDigest, weightsDigestBefore)
		}
		if firstStepResp.CandidateGeneration != ctrlResp.CandidateGeneration {
			t.Fatalf("firstStepResp.CandidateGeneration = %d, want %d", firstStepResp.CandidateGeneration, ctrlResp.CandidateGeneration)
		}
		if len(ctrlResp.GraphBucketsCaptured) != 3 {
			t.Fatalf("GraphBucketsCaptured = %v, want [1 2 4]", ctrlResp.GraphBucketsCaptured)
		}

		candFullResp, err := engine.Submit(ctx, GenerateRequest{
			RequestID:    "native-cand-full-0",
			PromptTokens: prompt0,
			MaxNewTokens: genTokens,
			MinTokens:    genTokens,
			IgnoreEOS:    true,
		})
		if err != nil {
			t.Fatalf("candidate full Submit: %v", err)
		}
		digestCandidate := GreedyTokenDigest(candFullResp.GeneratedTokens)

		rbResp, err := driver.Rollback(ctx)
		if err != nil {
			t.Fatalf("native Rollback: %v", err)
		}
		if !rbResp.RolledBack || rbResp.RollbackDurationMs >= 1000.0 {
			t.Fatalf("native Rollback RolledBack=%v RollbackDurationMs=%.3f ms", rbResp.RolledBack, rbResp.RollbackDurationMs)
		}

		afterResp, err := engine.Submit(ctx, GenerateRequest{
			RequestID:    "native-after-rollback-0",
			PromptTokens: prompt0,
			MaxNewTokens: genTokens,
			MinTokens:    genTokens,
			IgnoreEOS:    true,
		})
		if err != nil {
			t.Fatalf("after-rollback Submit: %v", err)
		}
		digestAfter := GreedyTokenDigest(afterResp.GeneratedTokens)
		if digestAfter != digestBefore {
			t.Fatalf("native greedy token sha256 mismatch after rollback: got %s, want %s", digestAfter, digestBefore)
		}
		t.Logf("native hot-reload verified: swap=%.3fms recapture=%.3fms first_step=%.3fms rollback=%.3fms gen=%d->%d weights_load_count=%d digest_before=%s digest_cand=%s digest_after=%s",
			ctrlResp.SwapDurationMs, ctrlResp.RecaptureDurationMs, ctrlResp.FirstMeasuredStepMs, rbResp.RollbackDurationMs,
			baseResp.CandidateGeneration, ctrlResp.CandidateGeneration, ctrlResp.WeightsLoadCount,
			digestBefore[:16], digestCandidate[:16], digestAfter[:16])
	})
}
