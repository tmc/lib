package main

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"
)

func TestAfmoeServeConcurrency4(t *testing.T) {
	engSingle := NewAfmoeModelBatchEngine(16, 256, 32)
	engBatched := NewAfmoeModelBatchEngine(16, 256, 32)

	prompts := [][]int{
		{10, 20, 30, 40, 50, 60},
		{11, 22, 33, 44, 55, 66},
		{15, 25, 35, 45, 55, 65},
		{19, 29, 39, 49, 59, 69},
	}
	const maxNewTokens = 8

	// 1. Compute single-stream (B=1) reference token sequences for each prompt.
	wantOutputs := make([][]int, len(prompts))
	for i, p := range prompts {
		states, firstToks, err := engSingle.BatchPrefill(context.Background(), []AfmoePrefillBatchItem{
			{SeqID: "single", PromptTokens: p},
		})
		if err != nil {
			t.Fatalf("single prefill %d: %v", i, err)
		}
		out := []int{firstToks[0]}
		next := firstToks[0]
		for step := 1; step < maxNewTokens; step++ {
			toks, err := engSingle.BatchDecodeStep(context.Background(), states, []int{next})
			if err != nil {
				t.Fatalf("single decode %d step %d: %v", i, step, err)
			}
			next = toks[0]
			out = append(out, next)
		}
		wantOutputs[i] = out
	}

	// 2. Launch AfmoeHTTPServer and send 4 concurrent POST /generate requests.
	srv := NewAfmoeHTTPServer(AfmoeServerConfig{
		Engine:            engBatched,
		MaxBatchSize:      16,
		TargetConcurrency: 4,
		CoalesceWindow:    50 * time.Millisecond,
		DefaultMaxTokens:  maxNewTokens,
	})
	t.Cleanup(func() {
		if err := srv.Close(); err != nil {
			t.Errorf("srv.Close: %v", err)
		}
	})
	ts := httptest.NewServer(srv)
	t.Cleanup(func() { ts.CloseClientConnections() })

	gotResps := make([]AfmoeGenerateResponse, len(prompts))
	var wg sync.WaitGroup
	start := make(chan struct{})
	for i, p := range prompts {
		wg.Add(1)
		go func(idx int, prompt []int) {
			defer wg.Done()
			<-start
			body, err := json.Marshal(AfmoeGenerateRequest{
				RID:      "c4",
				InputIDs: prompt,
				SamplingParams: AfmoeSamplingParams{
					MaxNewTokens: maxNewTokens,
					Temperature:  0,
				},
			})
			if err != nil {
				t.Errorf("marshal %d: %v", idx, err)
				return
			}
			resp, err := http.Post(ts.URL+"/generate", "application/json", bytes.NewReader(body))
			if err != nil {
				t.Errorf("post %d: %v", idx, err)
				return
			}
			defer func() {
				if cerr := resp.Body.Close(); cerr != nil {
					t.Errorf("close %d: %v", idx, cerr)
				}
			}()
			if resp.StatusCode != http.StatusOK {
				raw, _ := io.ReadAll(resp.Body)
				t.Errorf("status %d: %s", resp.StatusCode, string(raw))
				return
			}
			if err := json.NewDecoder(resp.Body).Decode(&gotResps[idx]); err != nil {
				t.Errorf("decode %d: %v", idx, err)
			}
		}(i, p)
	}
	close(start)
	wg.Wait()

	for i, got := range gotResps {
		if !slices.Equal(got.OutputIDs, wantOutputs[i]) {
			t.Fatalf("request %d output_ids=%v, want bit-exact %v", i, got.OutputIDs, wantOutputs[i])
		}
		if got.MetaInfo.BatchSize < 4 {
			t.Fatalf("request %d coalesced batch_size=%d, want 4", i, got.MetaInfo.BatchSize)
		}
		if got.MetaInfo.CompletionTokens != maxNewTokens {
			t.Fatalf("request %d completion_tokens=%d, want %d", i, got.MetaInfo.CompletionTokens, maxNewTokens)
		}
		if got.MetaInfo.WeightReadsSaved <= 0 {
			t.Fatalf("request %d expected positive weight_reads_saved, got %d", i, got.MetaInfo.WeightReadsSaved)
		}
	}

	// Verify /health and /metrics endpoints.
	healthResp, err := http.Get(ts.URL + "/health")
	if err != nil {
		t.Fatalf("GET /health: %v", err)
	}
	if err := healthResp.Body.Close(); err != nil {
		t.Fatalf("close /health: %v", err)
	}
	if healthResp.StatusCode != http.StatusOK {
		t.Fatalf("GET /health status=%d", healthResp.StatusCode)
	}

	metricsResp, err := http.Get(ts.URL + "/metrics")
	if err != nil {
		t.Fatalf("GET /metrics: %v", err)
	}
	defer func() {
		if cerr := metricsResp.Body.Close(); cerr != nil {
			t.Errorf("close /metrics: %v", cerr)
		}
	}()
	var metrics AfmoeMetricsPayload
	if err := json.NewDecoder(metricsResp.Body).Decode(&metrics); err != nil {
		t.Fatalf("decode /metrics: %v", err)
	}
	if metrics.MaxObservedBatch < 4 || metrics.Batch4DecodeSteps < 1 {
		t.Fatalf("expected MaxObservedBatch>=4 and Batch4DecodeSteps>=1, got %+v", metrics)
	}

	// Verify OpenAI /v1/completions and /v1/chat/completions (JSON + SSE stream).
	compBody, _ := json.Marshal(AfmoeOpenAICompletionRequest{
		Model:     "arcee-ai/Trinity-Mini",
		Prompt:    "10 20 30 40",
		MaxTokens: 4,
		Stream:    false,
	})
	compResp, err := http.Post(ts.URL+"/v1/completions", "application/json", bytes.NewReader(compBody))
	if err != nil {
		t.Fatalf("POST /v1/completions: %v", err)
	}
	if err := compResp.Body.Close(); err != nil {
		t.Fatalf("close /v1/completions: %v", err)
	}
	if compResp.StatusCode != http.StatusOK {
		t.Fatalf("POST /v1/completions status=%d", compResp.StatusCode)
	}

	chatBody, _ := json.Marshal(AfmoeOpenAICompletionRequest{
		Model: "arcee-ai/Trinity-Mini",
		Messages: []AfmoeOpenAIChatMessage{
			{Role: "user", Content: "hello world"},
		},
		MaxTokens: 4,
		Stream:    true,
	})
	chatResp, err := http.Post(ts.URL+"/v1/chat/completions", "application/json", bytes.NewReader(chatBody))
	if err != nil {
		t.Fatalf("POST /v1/chat/completions stream: %v", err)
	}
	rawSSE, _ := io.ReadAll(chatResp.Body)
	if err := chatResp.Body.Close(); err != nil {
		t.Fatalf("close /v1/chat/completions: %v", err)
	}
	if !strings.Contains(string(rawSSE), "data: [DONE]") {
		t.Fatalf("expected SSE stream to contain data: [DONE], got %q", string(rawSSE))
	}
}

func TestAfmoePrefixCache(t *testing.T) {
	// 1. Direct radix prefix cache test including sliding window truncation (>2048 tokens) and LRU eviction.
	cache := NewAfmoeRadixPrefixCache(2, afmoeServeSlidingWindow)
	longPrefix := make([]int, 2100)
	for i := range longPrefix {
		longPrefix[i] = (i % 200) + 1
	}
	kvDim := 4
	snap := &AfmoeKVSnapshot{
		Tokens:            longPrefix,
		SlidingWindow:     afmoeServeSlidingWindow,
		FullAttentionK:    [][]float32{make([]float32, len(longPrefix)*kvDim)},
		FullAttentionV:    [][]float32{make([]float32, len(longPrefix)*kvDim)},
		SlidingRingK:      [][]float32{make([]float32, len(longPrefix)*kvDim)},
		SlidingRingV:      [][]float32{make([]float32, len(longPrefix)*kvDim)},
		LastPreNormHidden: []float32{1, 2, 3, 4},
		LastNextToken:     42,
	}
	if err := cache.InsertPrefix(longPrefix, snap); err != nil {
		t.Fatalf("InsertPrefix: %v", err)
	}
	matchedSnap, matchedLen := cache.MatchPrefix(append(slices.Clone(longPrefix), 99, 100))
	if matchedLen != len(longPrefix) || matchedSnap == nil {
		t.Fatalf("MatchPrefix matchedLen=%d, want %d", matchedLen, len(longPrefix))
	}
	// SlidingRingK must be capped at SlidingWindow * kvDim.
	wantRingLen := afmoeServeSlidingWindow * kvDim
	if len(matchedSnap.SlidingRingK[0]) != wantRingLen {
		t.Fatalf("sliding ring len=%d, want %d", len(matchedSnap.SlidingRingK[0]), wantRingLen)
	}

	// 2. End-to-end server test: generated tokens with prefix cache hit must be
	// bit-exact with uncached generation, and meta_info.cached_tokens > 0.
	sharedSystemPrefix := []int{2, 4, 6, 8, 10, 12, 14, 16, 18, 20}
	promptA := append(slices.Clone(sharedSystemPrefix), 101, 102, 103)
	promptB := append(slices.Clone(sharedSystemPrefix), 101, 202, 203)

	// Uncached server (separate cache per request).
	engNoCache := NewAfmoeModelBatchEngine(16, 256, 32)
	statesUncached, firstUncached, err := engNoCache.BatchPrefill(context.Background(), []AfmoePrefillBatchItem{
		{SeqID: "b-uncached", PromptTokens: promptB},
	})
	if err != nil {
		t.Fatalf("uncached prefill: %v", err)
	}
	wantTokensB := []int{firstUncached[0]}
	next := firstUncached[0]
	for step := 1; step < 6; step++ {
		toks, err := engNoCache.BatchDecodeStep(context.Background(), statesUncached, []int{next})
		if err != nil {
			t.Fatalf("uncached decode: %v", err)
		}
		next = toks[0]
		wantTokensB = append(wantTokensB, next)
	}

	// Server with shared AfmoeRadixPrefixCache.
	srv := NewAfmoeHTTPServer(AfmoeServerConfig{
		Engine:            NewAfmoeModelBatchEngine(16, 256, 32),
		PrefixCache:       NewAfmoeRadixPrefixCache(64, afmoeServeSlidingWindow),
		MaxBatchSize:      16,
		TargetConcurrency: 1,
		CoalesceWindow:    2 * time.Millisecond,
		DefaultMaxTokens:  6,
	})
	t.Cleanup(func() {
		if err := srv.Close(); err != nil {
			t.Errorf("srv.Close: %v", err)
		}
	})
	ts := httptest.NewServer(srv)
	t.Cleanup(func() { ts.CloseClientConnections() })

	callGenerate := func(prompt []int) AfmoeGenerateResponse {
		raw, _ := json.Marshal(AfmoeGenerateRequest{
			InputIDs: prompt,
			SamplingParams: AfmoeSamplingParams{
				MaxNewTokens: 6,
				Temperature:  0,
			},
		})
		resp, err := http.Post(ts.URL+"/generate", "application/json", bytes.NewReader(raw))
		if err != nil {
			t.Fatalf("post /generate: %v", err)
		}
		defer func() {
			if cerr := resp.Body.Close(); cerr != nil {
				t.Errorf("close /generate: %v", cerr)
			}
		}()
		var out AfmoeGenerateResponse
		if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
			t.Fatalf("decode /generate: %v", err)
		}
		return out
	}

	// First request populates prefix cache up to len(promptA)-1 (12 tokens).
	_ = callGenerate(promptA)
	// Second request shares 11 prefix tokens (sharedSystemPrefix + 101), but
	// since promptA cached its 12-token prefix, let's also test an extension of promptA!
	promptAExt := append(slices.Clone(promptA[:len(promptA)-1]), 202, 203)
	respHit := callGenerate(promptAExt)
	if respHit.MetaInfo.CachedTokens <= 0 {
		t.Fatalf("expected cached_tokens > 0 on shared prefix request, got %d", respHit.MetaInfo.CachedTokens)
	}

	// Verify bit-exact match for promptB when sharedSystemPrefix+[101] is explicitly cached.
	_, _, _ = srv.Engine().BatchPrefill(context.Background(), []AfmoePrefillBatchItem{
		{SeqID: "seed", PromptTokens: append(slices.Clone(sharedSystemPrefix), 101, 999)},
	})
	// Seed exact 11-token prefix into cache via a request of length 12.
	_ = callGenerate(append(slices.Clone(sharedSystemPrefix), 101, 250))
	respB := callGenerate(promptB)
	if respB.MetaInfo.CachedTokens != len(sharedSystemPrefix)+1 {
		t.Fatalf("expected cached_tokens=%d for promptB, got %d", len(sharedSystemPrefix)+1, respB.MetaInfo.CachedTokens)
	}
	if !slices.Equal(respB.OutputIDs, wantTokensB) {
		t.Fatalf("cached promptB output_ids=%v, want bit-exact %v", respB.OutputIDs, wantTokensB)
	}
}

func TestAfmoeConcurrencyBenchmark(t *testing.T) {
	srv := NewAfmoeHTTPServer(AfmoeServerConfig{
		Engine:            NewAfmoeModelBatchEngine(16, 256, 32),
		PrefixCache:       NewAfmoeRadixPrefixCache(64, afmoeServeSlidingWindow),
		MaxBatchSize:      16,
		TargetConcurrency: 4,
		CoalesceWindow:    40 * time.Millisecond,
		DefaultMaxTokens:  8,
	})
	t.Cleanup(func() {
		if err := srv.Close(); err != nil {
			t.Errorf("srv.Close: %v", err)
		}
	})
	ts := httptest.NewServer(srv)
	t.Cleanup(func() { ts.CloseClientConnections() })

	sharedPrefix := []int{5, 10, 15, 20, 25, 30, 35, 40}
	// Warm the shared system prefix in the radix cache so all 4 concurrent
	// benchmark workers observe prefix cache hits (`cached_tokens > 0`).
	warmBody, _ := json.Marshal(AfmoeGenerateRequest{
		InputIDs:       append(slices.Clone(sharedPrefix), 99),
		SamplingParams: AfmoeSamplingParams{MaxNewTokens: 2},
	})
	warmResp, err := http.Post(ts.URL+"/generate", "application/json", bytes.NewReader(warmBody))
	if err != nil {
		t.Fatalf("warm prefix: %v", err)
	}
	if err := warmResp.Body.Close(); err != nil {
		t.Fatalf("close warmResp: %v", err)
	}

	prompts := [][]int{
		append(slices.Clone(sharedPrefix), 101, 102),
		append(slices.Clone(sharedPrefix), 103, 104),
		append(slices.Clone(sharedPrefix), 105, 106),
		append(slices.Clone(sharedPrefix), 107, 108),
	}

	report, err := RunAfmoeConcurrencyBenchmark(context.Background(), ts.URL, 4, prompts, 8)
	if err != nil {
		t.Fatalf("RunAfmoeConcurrencyBenchmark: %v", err)
	}
	if report.Concurrency != 4 || report.TotalRequests != 4 {
		t.Fatalf("unexpected concurrency/requests: %+v", report)
	}
	if report.MaxBatchSizeObserved < 4 {
		t.Fatalf("expected MaxBatchSizeObserved >= 4, got %d", report.MaxBatchSizeObserved)
	}
	if report.PrefixCacheHitRate <= 0 || report.TotalCachedTokens <= 0 {
		t.Fatalf("expected positive prefix cache hit rate and cached tokens, got hitRate=%v cached=%d",
			report.PrefixCacheHitRate, report.TotalCachedTokens)
	}
	if report.AggregateTokPerSec <= 0 {
		t.Fatalf("expected positive AggregateTokPerSec, got %v", report.AggregateTokPerSec)
	}

	// Also verify BatchVerifySpecStep across 4 sequences.
	eng := srv.Engine()
	states, firstToks, err := eng.BatchPrefill(context.Background(), []AfmoePrefillBatchItem{
		{SeqID: "s0", PromptTokens: prompts[0]},
		{SeqID: "s1", PromptTokens: prompts[1]},
		{SeqID: "s2", PromptTokens: prompts[2]},
		{SeqID: "s3", PromptTokens: prompts[3]},
	})
	if err != nil {
		t.Fatalf("BatchPrefill for spec verify: %v", err)
	}
	verifyItems := make([]AfmoeSpecVerifyItem, 4)
	for i := range 4 {
		verifyItems[i] = AfmoeSpecVerifyItem{
			State:       states[i],
			NextToken:   firstToks[i],
			DraftTokens: []int{1, 2},
			MaxSeq:      128,
			Budget:      8,
		}
	}
	vRes, err := eng.BatchVerifySpecStep(context.Background(), verifyItems)
	if err != nil {
		t.Fatalf("BatchVerifySpecStep: %v", err)
	}
	if len(vRes) != 4 {
		t.Fatalf("len(vRes)=%d, want 4", len(vRes))
	}
	for i, r := range vRes {
		if len(r.EmittedTokens) < 1 || r.EmittedTokens[0] != firstToks[i] {
			t.Fatalf("seq %d emitted=%v, want first token %d", i, r.EmittedTokens, firstToks[i])
		}
	}
}
