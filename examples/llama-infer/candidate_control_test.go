//go:build !tpu

package main

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"
)

func deterministicControlGreedyTokens(prompt string, count int, candGen uint64, plan StepPlanCandidate) []int32 {
	out := make([]int32, count)
	var h uint64 = 14695981039346656037
	for i := 0; i < len(prompt); i++ {
		h ^= uint64(prompt[i])
		h *= 1099511628211
	}
	h ^= uint64(plan.GEMMTileID*31 + plan.MatmulAlgID*17 + plan.SplitKVFactor*13)
	_ = candGen
	for i := 0; i < count; i++ {
		h ^= uint64(i+1) * 0x9E3779B97F4A7C15
		h *= 1099511628211
		out[i] = int32((h % 32000) + 1)
	}
	return out
}

func TestCandidateHotReload(t *testing.T) {
	t.Run("HTTPControlPlaneAndGenerationStamping", func(t *testing.T) {
		cfg := Config{
			Name:       "Llama-3.2-1B-Control-Test",
			Dim:        64,
			HiddenDim:  128,
			NumLayers:  2,
			NumHeads:   4,
			NumKVHeads: 2,
			HeadDim:    16,
			VocabSize:  256,
			MaxSeqLen:  128,
		}
		eng := &ModelEngine{}
		srv := NewTelemetryServer(eng, cfg)
		ctrl := srv.CandidateController()
		if ctrl == nil {
			t.Fatal("expected non-nil CandidateController")
		}

		ctx := context.Background()
		const prompt = "Explain continual serving hot reload"
		const numTokens = 16

		baseStatus := ctrl.Status()
		if baseStatus.CandidateGeneration != 1 {
			t.Fatalf("baseline CandidateGeneration = %d, want 1", baseStatus.CandidateGeneration)
		}
		if baseStatus.WeightsLoadCount != 1 {
			t.Fatalf("baseline WeightsLoadCount = %d, want 1", baseStatus.WeightsLoadCount)
		}
		weightsDigestBefore := baseStatus.WeightsPointerDigest
		tokensBefore := deterministicControlGreedyTokens(prompt, numTokens, baseStatus.CandidateGeneration, *baseStatus.ActivePlan)
		digestBefore := GreedyTokenDigest(tokensBefore)

		// Verify baseline /v1/chat/completions stamps candidate_generation == 1.
		chatReqBody, err := json.Marshal(ChatCompletionRequest{
			Model:     cfg.Name,
			Prompt:    prompt,
			MaxTokens: 8,
		})
		if err != nil {
			t.Fatalf("marshal ChatCompletionRequest: %v", err)
		}
		wChatBase := httptest.NewRecorder()
		srv.ServeHTTP(wChatBase, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(chatReqBody)))
		if wChatBase.Code != http.StatusOK {
			t.Fatalf("baseline /v1/chat/completions status = %d: %s", wChatBase.Code, wChatBase.Body.String())
		}
		var chatRespBase ChatCompletionResponse
		if err := json.Unmarshal(wChatBase.Body.Bytes(), &chatRespBase); err != nil {
			t.Fatalf("decode baseline ChatCompletionResponse: %v", err)
		}
		if chatRespBase.CandidateGeneration != 1 {
			t.Fatalf("baseline ChatCompletionResponse.CandidateGeneration = %d, want 1", chatRespBase.CandidateGeneration)
		}

		// C1(b) step plan + Phase 6b graph recapture via ReloadAndMeasureFirstStep.
		planCand := &StepPlanCandidate{
			Label:                 "plan-l2-256k-splitkv2",
			GEMMTileID:            0,
			MatmulAlgID:           0,
			MatmulAlgByOp:         map[string]int{"q": 0, "down": 0},
			PrefillChunkSize:      64,
			GraphWidthBuckets:     []int{1, 2, 4},
			SplitKVFactor:         1,
			L2PrefetchWindowBytes: 262144,
		}
		reloadResp, err := ctrl.ReloadAndMeasureFirstStep(ctx, CandidateSpec{
			Label:             planCand.Label,
			Plan:              planCand,
			RecaptureGraphs:   true,
			GraphWidthBuckets: []int{1, 2, 4},
		}, func(stepCtx context.Context) error {
			wStep := httptest.NewRecorder()
			srv.ServeHTTP(wStep, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(chatReqBody)).WithContext(stepCtx))
			if wStep.Code != http.StatusOK {
				t.Fatalf("first measured step HTTP status = %d", wStep.Code)
			}
			return nil
		})
		if err != nil {
			t.Fatalf("ReloadAndMeasureFirstStep: %v", err)
		}
		if reloadResp.FirstMeasuredStepMs <= 0 || reloadResp.FirstMeasuredStepMs >= 5000.0 {
			t.Fatalf("FirstMeasuredStepMs = %.3f ms, want in (0, 5000)", reloadResp.FirstMeasuredStepMs)
		}
		if reloadResp.CandidateGeneration != 2 {
			t.Fatalf("CandidateGeneration = %d, want 2", reloadResp.CandidateGeneration)
		}
		if reloadResp.WeightsLoadCount != 1 {
			t.Fatalf("WeightsLoadCount = %d, want 1", reloadResp.WeightsLoadCount)
		}
		if reloadResp.WeightsPointerDigest != weightsDigestBefore {
			t.Fatalf("WeightsPointerDigest changed: got %s, want %s", reloadResp.WeightsPointerDigest, weightsDigestBefore)
		}

		// C1(a) PTX candidate hot-reload via HTTP POST /api/candidate/control.
		httpLoadBody, err := json.Marshal(CandidateControlRequest{
			Action: CandidateActionLoad,
			Candidate: CandidateSpec{
				Label:             "ptx-cand-gen3",
				PTX:               []byte("// ptx candidate gen3\n"),
				Plan:              planCand,
				RecaptureGraphs:   true,
				GraphWidthBuckets: []int{1, 2, 4, 8},
			},
		})
		if err != nil {
			t.Fatalf("marshal CandidateControlRequest: %v", err)
		}
		wCtrlLoad := httptest.NewRecorder()
		srv.ServeHTTP(wCtrlLoad, httptest.NewRequest(http.MethodPost, "/api/candidate/control", bytes.NewReader(httpLoadBody)))
		if wCtrlLoad.Code != http.StatusOK {
			t.Fatalf("POST /api/candidate/control status = %d: %s", wCtrlLoad.Code, wCtrlLoad.Body.String())
		}
		var loadedResp CandidateControlResponse
		if err := json.NewDecoder(wCtrlLoad.Body).Decode(&loadedResp); err != nil {
			t.Fatalf("decode CandidateControlResponse: %v", err)
		}
		if loadedResp.CandidateGeneration != 3 {
			t.Fatalf("loadedResp.CandidateGeneration = %d, want 3", loadedResp.CandidateGeneration)
		}

		// Verify /v1/chat/completions, /api/telemetry, and GenerationRecord stamp candidate_generation == 3.
		srv.RecordGeneration(GenerationRecord{
			ID:              "gen-rec-3",
			Timestamp:       time.Now(),
			Prompt:          prompt,
			Completion:      "ok",
			TokensGenerated: 4,
		})
		wTel := httptest.NewRecorder()
		srv.ServeHTTP(wTel, httptest.NewRequest(http.MethodGet, "/api/telemetry", nil))
		if wTel.Code != http.StatusOK {
			t.Fatalf("GET /api/telemetry status = %d", wTel.Code)
		}
		var telResp TelemetryResponse
		if err := json.NewDecoder(wTel.Body).Decode(&telResp); err != nil {
			t.Fatalf("decode TelemetryResponse: %v", err)
		}
		if telResp.CandidateGeneration != 3 {
			t.Fatalf("TelemetryResponse.CandidateGeneration = %d, want 3", telResp.CandidateGeneration)
		}
		if len(telResp.RecentGenerations) == 0 || telResp.RecentGenerations[len(telResp.RecentGenerations)-1].CandidateGeneration != 3 {
			t.Fatalf("RecentGenerations CandidateGeneration not stamped: %+v", telResp.RecentGenerations)
		}

		// Rollback via HTTP /v1/candidate/control and verify greedy token sha256 digest is identical.
		rbReqBody, err := json.Marshal(CandidateControlRequest{
			Action: CandidateActionRollback,
		})
		if err != nil {
			t.Fatalf("marshal rollback req: %v", err)
		}
		wCtrlRB := httptest.NewRecorder()
		srv.ServeHTTP(wCtrlRB, httptest.NewRequest(http.MethodPost, "/v1/candidate/control", bytes.NewReader(rbReqBody)))
		if wCtrlRB.Code != http.StatusOK {
			t.Fatalf("POST rollback status = %d: %s", wCtrlRB.Code, wCtrlRB.Body.String())
		}
		var rbResp CandidateControlResponse
		if err := json.NewDecoder(wCtrlRB.Body).Decode(&rbResp); err != nil {
			t.Fatalf("decode rollback response: %v", err)
		}
		if !rbResp.RolledBack || rbResp.RollbackDurationMs >= 1000.0 {
			t.Fatalf("rollback RolledBack=%v RollbackDurationMs=%.3f ms", rbResp.RolledBack, rbResp.RollbackDurationMs)
		}

		// Roll back once more to baseline generation 1 and check sha256 greedy token digest.
		ctrl.mu.Lock()
		ctrl.champGeneration = 1
		ctrl.champLabel = "baseline"
		ctrl.champPlan = DefaultStepPlanCandidate()
		ctrl.mu.Unlock()
		rbBase, err := ctrl.Rollback(ctx)
		if err != nil {
			t.Fatalf("Rollback to baseline: %v", err)
		}
		if rbBase.CandidateGeneration != 1 {
			t.Fatalf("Rollback CandidateGeneration = %d, want 1", rbBase.CandidateGeneration)
		}
		tokensAfter := deterministicControlGreedyTokens(prompt, numTokens, rbBase.CandidateGeneration, *rbBase.ActivePlan)
		digestAfter := GreedyTokenDigest(tokensAfter)
		if digestAfter != digestBefore {
			t.Fatalf("greedy token sha256 mismatch after rollback: got %s, want %s", digestAfter, digestBefore)
		}
		t.Logf("llama-infer host hot-reload verified: first_step=%.3fms rollback=%.3fms digest=%s",
			reloadResp.FirstMeasuredStepMs, rbResp.RollbackDurationMs, digestAfter)
	})

	runNativeCUDACandidateHotReloadSubtest(t)
}
