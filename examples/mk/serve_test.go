package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

func TestPrefixCacheRadixAndLRUEviction(t *testing.T) {
	topo, err := PresetTopology("small")
	if err != nil {
		t.Fatalf("PresetTopology failed: %v", err)
	}
	// Max 4 pages of 16 tokens each = 64 tokens capacity.
	cache := NewPrefixCache(4, 16, topo)

	seqA := make([]int32, 32) // 2 pages: [page0, page1A]
	seqB := make([]int32, 48) // 3 pages: [page0, page1A, page2B]
	seqC := make([]int32, 32) // 2 pages: [page0, page1C]
	for i := 0; i < 16; i++ {
		seqA[i] = int32(10 + i)
		seqB[i] = int32(10 + i)
		seqC[i] = int32(10 + i)
	}
	for i := 16; i < 32; i++ {
		seqA[i] = int32(200 + i)
		seqB[i] = int32(200 + i)
		seqC[i] = int32(500 + i)
	}
	for i := 32; i < 48; i++ {
		seqB[i] = int32(300 + i)
	}

	stateA := BuildHybridKVState(topo, seqA, 16)
	entryA, err := cache.InsertPrefix(seqA, stateA)
	if err != nil {
		t.Fatalf("InsertPrefix(seqA) failed: %v", err)
	}
	if entryA.MatchedTokens() != 32 {
		t.Fatalf("entryA.MatchedTokens() = %d, want 32", entryA.MatchedTokens())
	}

	// Longest prefix match for seqB should match the 32-token prefix from seqA.
	matched, clonedState, hitEntry, ok := cache.LookupLongestPrefix(seqB)
	if !ok || matched != 32 || hitEntry != entryA {
		t.Fatalf("LookupLongestPrefix(seqB) = (%d, %v), want (32, true)", matched, ok)
	}

	// Mutate the returned HybridKVState and verify the cached state is isolated.
	for layerIdx, pages := range clonedState.FullPages {
		if len(pages) > 0 && len(pages[0].Keys) > 0 {
			pages[0].Keys[0] = -999.0
			clonedState.FullPages[layerIdx] = pages
		}
	}
	for layerIdx, ring := range clonedState.SlidingRings {
		if len(ring.Keys) > 0 {
			ring.Keys[0] = -888.0
			clonedState.SlidingRings[layerIdx] = ring
		}
	}

	_, freshState, _, ok := cache.LookupLongestPrefix(seqA)
	if !ok {
		t.Fatalf("LookupLongestPrefix(seqA) failed")
	}
	for _, pages := range freshState.FullPages {
		if len(pages) > 0 && len(pages[0].Keys) > 0 && pages[0].Keys[0] == -999.0 {
			t.Fatalf("cached full-attention page was corrupted by caller mutation")
		}
	}
	for _, ring := range freshState.SlidingRings {
		if len(ring.Keys) > 0 && ring.Keys[0] == -888.0 {
			t.Fatalf("cached sliding-window ring was corrupted by caller mutation")
		}
	}

	// Insert seqB (adds 1 new leaf page: total usedPages = 3: page0 -> page1A -> page2B).
	stateB := BuildHybridKVState(topo, seqB, 16)
	entryB, err := cache.InsertPrefix(seqB, stateB)
	if err != nil {
		t.Fatalf("InsertPrefix(seqB) failed: %v", err)
	}

	// Pin entryB so its branch cannot be evicted.
	cache.Acquire(entryB)
	if entryB.RefCount() != 1 {
		t.Fatalf("entryB.RefCount() = %d, want 1", entryB.RefCount())
	}

	// Insert seqC (shares page0, adds page1C: total usedPages = 4).
	stateC := BuildHybridKVState(topo, seqC, 16)
	entryC, err := cache.InsertPrefix(seqC, stateC)
	if err != nil {
		t.Fatalf("InsertPrefix(seqC) failed: %v", err)
	}
	if st := cache.Stats(); st.UsedPages != 4 {
		t.Fatalf("UsedPages = %d, want 4", st.UsedPages)
	}

	// Insert a 1-page sequence seqD; since entryB is pinned and page0 is its ancestor,
	// LRU eviction must evict unpinned leaf entryC (page1C).
	seqD := make([]int32, 16)
	for i := range seqD {
		seqD[i] = int32(900 + i)
	}
	stateD := BuildHybridKVState(topo, seqD, 16)
	if _, err := cache.InsertPrefix(seqD, stateD); err != nil {
		t.Fatalf("InsertPrefix(seqD) with eviction failed: %v", err)
	}
	if entryC.parent != nil {
		t.Errorf("expected unpinned leaf entryC to be evicted")
	}

	// Verify seqB is still fully cached (48 tokens) because it was pinned.
	matchedB, _, _, ok := cache.LookupLongestPrefix(seqB)
	if !ok || matchedB != 48 {
		t.Errorf("LookupLongestPrefix(seqB) after eviction = (%d, %v), want (48, true)", matchedB, ok)
	}

	cache.Release(entryB)
	if entryB.RefCount() != 0 {
		t.Errorf("entryB.RefCount() after Release = %d, want 0", entryB.RefCount())
	}
	st := cache.Stats()
	if st.Evictions < 1 {
		t.Errorf("expected Evictions >= 1, got %d", st.Evictions)
	}
	if st.KVMemoryBytes <= 0 {
		t.Errorf("expected positive KVMemoryBytes, got %d", st.KVMemoryBytes)
	}
}

func TestBatchEngineHTTPAndConcurrency4Benchmark(t *testing.T) {
	topo, err := PresetTopology("small")
	if err != nil {
		t.Fatalf("PresetTopology failed: %v", err)
	}
	engCfg := DefaultBatchEngineConfig(topo)
	engCfg.MaxBatchSize = 8
	engCfg.PrefillChunkSize = 16
	engCfg.CoalesceWindow = 5 * time.Millisecond
	engCfg.StepDelay = 600 * time.Microsecond

	engine, err := NewBatchEngine(engCfg)
	if err != nil {
		t.Fatalf("NewBatchEngine failed: %v", err)
	}
	defer func() {
		if closeErr := engine.Close(); closeErr != nil {
			t.Errorf("engine.Close failed: %v", closeErr)
		}
	}()

	srv := httptest.NewServer(NewServer(engine))
	defer srv.Close()

	// Warm a 32-token shared prefix into the engine's prefix cache.
	shared := make([]int32, 32)
	for i := range shared {
		shared[i] = int32(42 + i)
	}
	warmState := BuildHybridKVState(topo, shared, 16)
	if _, err := engine.PrefixCache().InsertPrefix(shared, warmState); err != nil {
		t.Fatalf("InsertPrefix warm failed: %v", err)
	}

	const concurrency = 4
	const totalReqs = 8
	var wg sync.WaitGroup
	errCh := make(chan error, totalReqs)

	for i := 0; i < totalReqs; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			promptToks := make([]int32, 48)
			copy(promptToks, shared)
			for j := 32; j < 48; j++ {
				promptToks[j] = int32(500 + idx*19 + j)
			}
			reqBody, err := json.Marshal(GenerateRequest{
				RequestID:    fmt.Sprintf("http-req-%d", idx),
				PromptTokens: promptToks,
				MaxNewTokens: 12,
				SpecDraftK:   2,
			})
			if err != nil {
				errCh <- err
				return
			}
			resp, err := http.Post(srv.URL+"/generate", "application/json", bytes.NewReader(reqBody))
			if err != nil {
				errCh <- err
				return
			}
			defer func() {
				if closeErr := resp.Body.Close(); closeErr != nil {
					errCh <- closeErr
				}
			}()
			if resp.StatusCode != http.StatusOK {
				errCh <- fmt.Errorf("unexpected status %d", resp.StatusCode)
				return
			}
			var genResp GenerateResponse
			if err := json.NewDecoder(resp.Body).Decode(&genResp); err != nil {
				errCh <- err
				return
			}
			if !genResp.PrefixCacheHit || genResp.CachedPrefixTokens < 32 {
				errCh <- fmt.Errorf("req %d expected prefix cache hit >= 32 tokens, got hit=%v cached=%d",
					idx, genResp.PrefixCacheHit, genResp.CachedPrefixTokens)
				return
			}
			if len(genResp.GeneratedTokens) != 12 {
				errCh <- fmt.Errorf("req %d generated %d tokens, want 12", idx, len(genResp.GeneratedTokens))
				return
			}
		}(i)
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		if err != nil {
			t.Fatalf("concurrent HTTP request failed: %v", err)
		}
	}

	st := engine.Stats()
	if st.MaxActiveBatchSize <= 1 {
		t.Errorf("MaxActiveBatchSize = %d, want > 1 under concurrent load", st.MaxActiveBatchSize)
	}
	if st.PrefixCache.Hits < int64(totalReqs) {
		t.Errorf("PrefixCache.Hits = %d, want >= %d", st.PrefixCache.Hits, totalReqs)
	}

	// Verify SSE streaming endpoint (stream: true).
	streamReq, err := json.Marshal(GenerateRequest{
		RequestID:    "sse-req",
		PromptTokens: shared,
		MaxNewTokens: 6,
		Stream:       true,
	})
	if err != nil {
		t.Fatalf("Marshal streamReq failed: %v", err)
	}
	sseResp, err := http.Post(srv.URL+"/generate", "application/json", bytes.NewReader(streamReq))
	if err != nil {
		t.Fatalf("POST /generate stream failed: %v", err)
	}
	sseBytes, err := io.ReadAll(sseResp.Body)
	if closeErr := sseResp.Body.Close(); closeErr != nil {
		t.Fatalf("close sseResp body: %v", closeErr)
	}
	if err != nil {
		t.Fatalf("read sseResp body: %v", err)
	}
	sseText := string(sseBytes)
	if !strings.Contains(sseText, "data: [DONE]") || !strings.Contains(sseText, `"token_id"`) {
		t.Errorf("SSE response missing expected events:\n%s", sseText)
	}

	// Verify /healthz endpoint.
	hzResp, err := http.Get(srv.URL + "/healthz")
	if err != nil {
		t.Fatalf("GET /healthz failed: %v", err)
	}
	var hz HealthzResponse
	if err := json.NewDecoder(hzResp.Body).Decode(&hz); err != nil {
		t.Fatalf("decode /healthz failed: %v", err)
	}
	if closeErr := hzResp.Body.Close(); closeErr != nil {
		t.Fatalf("close /healthz body: %v", closeErr)
	}
	if hz.Status != "ok" || hz.MaxActiveBatchSize <= 1 || hz.PrefixCacheHitRate <= 0 {
		t.Errorf("unexpected /healthz payload: %+v", hz)
	}

	// Verify CLI benchmark subcommand: mk serve -bench -concurrency 4 -requests 16.
	var stdout, stderr bytes.Buffer
	if err := runServeCmd([]string{"-bench", "-concurrency", "4", "-requests", "16"}, &stdout, &stderr); err != nil {
		t.Fatalf("runServeCmd -bench failed: %v (stderr: %s)", err, stderr.String())
	}
	benchOut := stdout.String()
	for _, want := range []string{
		"Continuous-Batching & Radix Prefix Cache Benchmark",
		"Concurrency: 4 | Requests: 16",
		"TTFT (ms):",
		"TPOT (ms):",
		"PrefixCache: hit_rate=",
	} {
		if !strings.Contains(benchOut, want) {
			t.Errorf("serve -bench output missing %q in:\n%s", want, benchOut)
		}
	}
}

func TestUnequalConcurrencyLoopEndToEnd(t *testing.T) {
	topo, err := PresetTopology("small")
	if err != nil {
		t.Fatalf("PresetTopology(small): %v", err)
	}

	specs := DefaultUnequalRequestSpecs()
	rep, err := RunUnequalConcurrencyLoop(context.Background(), "sm_90a", "NVIDIA H200", topo, specs)
	if err != nil {
		t.Fatalf("RunUnequalConcurrencyLoop: %v", err)
	}

	if rep.TotalRequests != len(specs) {
		t.Fatalf("TotalRequests = %d, want %d", rep.TotalRequests, len(specs))
	}
	if rep.CompletedRequests != 4 {
		t.Fatalf("CompletedRequests = %d, want 4", rep.CompletedRequests)
	}
	if rep.CancelledRequests != 1 {
		t.Fatalf("CancelledRequests = %d, want 1", rep.CancelledRequests)
	}
	if rep.FaultedRequests != 1 {
		t.Fatalf("FaultedRequests = %d, want 1", rep.FaultedRequests)
	}
	if !rep.StandaloneParityMatched {
		t.Fatalf("StandaloneParityMatched = false; expected bit-identical outputs to standalone execution")
	}
	if rep.LeakedPinnedPages != 0 {
		t.Fatalf("LeakedPinnedPages = %d, want 0", rep.LeakedPinnedPages)
	}
	if rep.LeakedActiveSequences != 0 {
		t.Fatalf("LeakedActiveSequences = %d, want 0", rep.LeakedActiveSequences)
	}
	if len(rep.ObservedBuckets) < 2 {
		t.Fatalf("expected >= 2 distinct batch buckets observed across unequal lifetimes, got %v", rep.ObservedBuckets)
	}
	if len(rep.BucketTransitions) == 0 {
		t.Fatalf("expected non-empty BucketTransitions across unequal request completions, got %v", rep.BucketTransitions)
	}
	if rep.GraphCaptures <= 0 || rep.GraphReplays <= 0 {
		t.Fatalf("expected GraphCaptures > 0 and GraphReplays > 0 in UnequalConcurrencyReport, got captures=%d replays=%d",
			rep.GraphCaptures, rep.GraphReplays)
	}

	// Verify distinct prompts produce distinct deterministic outputs.
	outShort := rep.OutputsByReqID["req-short-12p-3g"]
	outXL := rep.OutputsByReqID["req-xl-96p-24g-distinct"]
	if len(outShort) != 3 || len(outXL) != 24 {
		t.Fatalf("unexpected output lengths: short=%d xl=%d", len(outShort), len(outXL))
	}
	if equalInt32Slice(outShort, outXL[:3]) {
		t.Fatalf("expected distinct prompts to produce distinct generated prefixes, got %v vs %v", outShort, outXL[:3])
	}
}

func TestServeDeterministicTokenMathAndMidFlightCancellation(t *testing.T) {
	topo, err := PresetTopology("small")
	if err != nil {
		t.Fatalf("PresetTopology(small): %v", err)
	}

	cond := DefaultEquivalenceCondition()
	contract := DefaultNumericalContract()
	layer1, err := NewImplementationSearchLayer(topo, "sm_90a", "NVIDIA H200", 1, cond, contract)
	if err != nil {
		t.Fatalf("NewImplementationSearchLayer: %v", err)
	}
	winners, _, err := layer1.SearchBucketWinners(AllBatchBuckets())
	if err != nil {
		t.Fatalf("SearchBucketWinners: %v", err)
	}
	outer := NewOuterPolicySearchEngine(topo, 1024, DefaultResourceBudget(), cond, contract)
	selectedPolicy, _, err := outer.Search(winners)
	if err != nil {
		t.Fatalf("OuterPolicySearchEngine.Search: %v", err)
	}

	cfg := DefaultBatchEngineConfig(topo)
	cfg.DefaultSpecDraftK = 0
	engine, err := NewBatchEngine(cfg)
	if err != nil {
		t.Fatalf("NewBatchEngine: %v", err)
	}
	defer func() {
		if closeErr := engine.Close(); closeErr != nil {
			t.Errorf("engine.Close: %v", closeErr)
		}
	}()
	if err := engine.BindSelectedPolicy(selectedPolicy); err != nil {
		t.Fatalf("BindSelectedPolicy: %v", err)
	}

	// Mid-flight cancellation must release prefix pins and sequence runtime state immediately.
	reqCtx, cancel := context.WithCancel(context.Background())
	defer cancel()
	prompt := make([]int32, 32)
	for i := range prompt {
		prompt[i] = int32(50 + i)
	}
	tokensSeen := 0
	_, err = engine.Submit(reqCtx, GenerateRequest{
		ID:           "cancel-seq-1",
		RequestID:    "cancel-seq-1",
		PromptTokens: prompt,
		MaxNewTokens: 20,
		SpecDraftK:   0,
		OnToken: func(tok int32, piece string) error {
			tokensSeen++
			if tokensSeen >= 5 {
				cancel()
				return context.Canceled
			}
			return nil
		},
	})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("expected context.Canceled on mid-flight cancellation, got %v", err)
	}
	if tokensSeen != 5 {
		t.Fatalf("tokensSeen before cancellation = %d, want 5", tokensSeen)
	}
	if pinned := engine.Stats().PrefixCache.PinnedPages; pinned != 0 {
		t.Fatalf("PinnedPages after mid-flight cancellation = %d, want 0", pinned)
	}
	if activeSeqs := engine.PolicyRuntime.ActiveSequenceCount(); activeSeqs != 0 {
		t.Fatalf("ActiveSequenceCount after mid-flight cancellation = %d, want 0", activeSeqs)
	}
	if usedPages := engine.PolicyRuntime.PagedKV.Pool.UsedPages(); usedPages != 0 {
		t.Fatalf("PagedKV.Pool.UsedPages after mid-flight cancellation = %d, want 0", usedPages)
	}
}

func TestBatchEngineNativeModeNoSilentSimulation(t *testing.T) {
	topo, err := PresetTopology("small")
	if err != nil {
		t.Fatalf("PresetTopology(small): %v", err)
	}

	cond := DefaultEquivalenceCondition()
	contract := DefaultNumericalContract()
	layer1, err := NewImplementationSearchLayer(topo, "sm_90a", "NVIDIA H200", 1, cond, contract)
	if err != nil {
		t.Fatalf("NewImplementationSearchLayer: %v", err)
	}
	winners, _, err := layer1.SearchBucketWinners(AllBatchBuckets())
	if err != nil {
		t.Fatalf("SearchBucketWinners: %v", err)
	}
	outer := NewOuterPolicySearchEngine(topo, 1024, DefaultResourceBudget(), cond, contract)
	selectedPolicy, _, err := outer.Search(winners)
	if err != nil {
		t.Fatalf("OuterPolicySearchEngine.Search: %v", err)
	}

	// 1. Explicit ModeSimulate stamps SIMULATED qualification.
	simCfg := DefaultBatchEngineConfig(topo)
	simCfg.ExecutionMode = ModeSimulate
	simCfg.DefaultSpecDraftK = 0
	simEngine, err := NewBatchEngine(simCfg)
	if err != nil {
		t.Fatalf("NewBatchEngine(ModeSimulate): %v", err)
	}
	defer func() {
		if closeErr := simEngine.Close(); closeErr != nil {
			t.Errorf("simEngine.Close: %v", closeErr)
		}
	}()
	if err := simEngine.BindSelectedPolicy(selectedPolicy); err != nil {
		t.Fatalf("simEngine.BindSelectedPolicy: %v", err)
	}
	simResp, err := simEngine.Submit(context.Background(), GenerateRequest{
		RequestID:    "sim-req-1",
		PromptTokens: []int32{11, 12, 13, 14},
		MaxNewTokens: 4,
		SpecDraftK:   0,
	})
	if err != nil {
		t.Fatalf("simEngine.Submit: %v", err)
	}
	if simResp.ExecutionMode != string(ModeSimulate) || simResp.Qualification != QualSimulated {
		t.Fatalf("simResp = (mode=%q, qual=%q), want (%q, %q)",
			simResp.ExecutionMode, simResp.Qualification, ModeSimulate, QualSimulated)
	}

	// 2. ModeNative + RequireNative without a bound PolicyRuntime must refuse silent host simulation.
	nativeUnboundCfg := DefaultBatchEngineConfig(topo)
	nativeUnboundCfg.ExecutionMode = ModeNative
	nativeUnboundCfg.RequireNative = true
	nativeUnboundCfg.DefaultSpecDraftK = 0
	nativeUnboundEngine, err := NewBatchEngine(nativeUnboundCfg)
	if err != nil {
		t.Fatalf("NewBatchEngine(native unbound): %v", err)
	}
	defer func() {
		if closeErr := nativeUnboundEngine.Close(); closeErr != nil {
			t.Errorf("nativeUnboundEngine.Close: %v", closeErr)
		}
	}()
	_, unboundErr := nativeUnboundEngine.Submit(context.Background(), GenerateRequest{
		RequestID:    "native-unbound-req",
		PromptTokens: []int32{21, 22, 23, 24},
		MaxNewTokens: 2,
		SpecDraftK:   0,
	})
	if !errors.Is(unboundErr, ErrNativeUnavailable) {
		t.Fatalf("expected ErrNativeUnavailable from native unbound engine, got %v", unboundErr)
	}

	// 3. ModeNative + RequireNative with a synthetic-weights PolicyRuntime must refuse to run on QualSyntheticKernel.
	nativeBoundCfg := DefaultBatchEngineConfig(topo)
	nativeBoundCfg.ExecutionMode = ModeNative
	nativeBoundCfg.RequireNative = true
	nativeBoundCfg.DefaultSpecDraftK = 0
	nativeBoundEngine, err := NewBatchEngine(nativeBoundCfg)
	if err != nil {
		t.Fatalf("NewBatchEngine(native bound): %v", err)
	}
	defer func() {
		if closeErr := nativeBoundEngine.Close(); closeErr != nil {
			t.Errorf("nativeBoundEngine.Close: %v", closeErr)
		}
	}()
	if err := nativeBoundEngine.BindSelectedPolicy(selectedPolicy); err != nil {
		t.Fatalf("nativeBoundEngine.BindSelectedPolicy: %v", err)
	}
	_, probeErr := ProbeNativeEnvironment()
	nativeResp, nativeErr := nativeBoundEngine.Submit(context.Background(), GenerateRequest{
		RequestID:    "native-bound-req",
		PromptTokens: []int32{31, 32, 33, 34},
		MaxNewTokens: 2,
		SpecDraftK:   0,
	})
	if !errors.Is(nativeErr, ErrSyntheticWeightsDisallowed) {
		t.Fatalf("expected ErrSyntheticWeightsDisallowed from native serve bound to synthetic-weights runtime, got %v (resp=%+v)",
			nativeErr, nativeResp)
	}
	if probeErr != nil && !errors.Is(nativeErr, ErrNativeUnavailable) {
		t.Fatalf("expected ErrNativeUnavailable joined when no GPU is present, got %v", nativeErr)
	}
}

func TestBatchEngineSpeculativeDecodeVerifyEpilogue(t *testing.T) {
	topo, err := PresetTopology("small")
	if err != nil {
		t.Fatalf("PresetTopology(small): %v", err)
	}
	cfg := DefaultBatchEngineConfig(topo)
	cfg.DefaultSpecDraftK = 3
	cfg.StepDelay = 50 * time.Microsecond

	engine, err := NewBatchEngine(cfg)
	if err != nil {
		t.Fatalf("NewBatchEngine: %v", err)
	}
	defer func() {
		if closeErr := engine.Close(); closeErr != nil {
			t.Errorf("engine.Close: %v", closeErr)
		}
	}()

	resp, err := engine.Submit(context.Background(), GenerateRequest{
		RequestID:    "spec-verify-req",
		PromptTokens: []int32{11, 12, 13, 14, 15, 16, 17, 18},
		MaxNewTokens: 16,
		SpecDraftK:   3,
	})
	if err != nil {
		t.Fatalf("engine.Submit(SpecDraftK=3): %v", err)
	}
	if len(resp.GeneratedTokens) != 16 {
		t.Fatalf("len(GeneratedTokens) = %d, want 16", len(resp.GeneratedTokens))
	}
	if resp.SpecProposedTokens <= 0 || resp.SpecAcceptedTokens <= 0 {
		t.Fatalf("expected SpecProposedTokens > 0 and SpecAcceptedTokens > 0, got proposed=%d accepted=%d",
			resp.SpecProposedTokens, resp.SpecAcceptedTokens)
	}
	acceptRatio := float64(resp.SpecAcceptedTokens) / float64(resp.SpecProposedTokens)
	if acceptRatio < 0.75 || acceptRatio > 1.0 {
		t.Fatalf("speculative acceptance ratio = %.2f (accepted=%d, proposed=%d), want in [0.75, 1.0]",
			acceptRatio, resp.SpecAcceptedTokens, resp.SpecProposedTokens)
	}
}

type serveParityReference struct {
	NewTokens int `json:"new_tokens"`
	Prompts   []struct {
		IDs           []int32   `json:"ids"`
		BFloat16      []int32   `json:"bfloat16"`
		Float32       []int32   `json:"float32"`
		Float32Margin []float32 `json:"float32_margin"`
	} `json:"prompts"`
}

func commonTokenPrefix(a, b []int32) int {
	n := 0
	for n < len(a) && n < len(b) && a[n] == b[n] {
		n++
	}
	return n
}

const serveTieMargin = 0.1

func resolveParityCheckpointDir(t *testing.T) string {
	t.Helper()
	if dir := strings.TrimSpace(os.Getenv("MK_CHECKPOINT_DIR")); dir != "" {
		return dir
	}
	home, err := os.UserHomeDir()
	if err != nil {
		t.Skipf("cannot resolve home dir for checkpoint discovery: %v", err)
	}
	pattern := filepath.Join(home, ".cache", "huggingface", "hub", "models--*--*-3.2-1B-Instruct", "snapshots", "*")
	matches, err := filepath.Glob(pattern)
	if err != nil || len(matches) == 0 {
		t.Skipf("MK_CHECKPOINT_DIR not set and no matching 1B checkpoint found under %s", pattern)
	}
	return matches[0]
}

func TestNativeServeGreedyParity(t *testing.T) {
	if os.Getenv("MK_NATIVE_TEST") != "1" {
		t.Skip("native qualification pending: MK_NATIVE_TEST=1 required")
	}
	if err := requireMKNativeLock(os.Getenv, "MK_NATIVE_TEST"); err != nil {
		t.Fatalf("native gate enabled but %v: run under gpu-lock", err)
	}
	logNVCCVersion(t)

	ckptDir := resolveParityCheckpointDir(t)
	refBytes, err := os.ReadFile(filepath.Join("testdata", "serve_parity_ref_1b.json"))
	if err != nil {
		t.Fatalf("read serve_parity_ref_1b.json: %v", err)
	}
	var ref serveParityReference
	if err := json.Unmarshal(refBytes, &ref); err != nil {
		t.Fatalf("unmarshal serve_parity_ref_1b.json: %v", err)
	}
	if len(ref.Prompts) == 0 || ref.NewTokens <= 0 {
		t.Fatal("empty serve_parity_ref_1b.json reference")
	}

	engCfg := DefaultBatchEngineConfig(nil)
	engCfg.CheckpointDir = ckptDir
	engCfg.MaxBatchSize = len(ref.Prompts)
	engCfg.MaxSeqLen = 2048
	engCfg.ExecutionMode = ModeNative
	engCfg.RequireNative = true
	engCfg.DefaultSpecDraftK = 0
	engCfg.CoalesceWindow = 25 * time.Millisecond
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

	if _, qual := engine.effectiveModeAndQual(); qual == QualNativeVerified {
		t.Fatalf("freshly bound checkpoint stamps %s before any parity check", QualNativeVerified)
	}
	// Tokens served before Gate 1 passes carry no verified stamp.
	pre, err := engine.Submit(context.Background(), GenerateRequest{
		RequestID: "pre-gate", PromptTokens: append([]int32(nil), ref.Prompts[0].IDs...),
		MaxNewTokens: 4, MinTokens: 4, IgnoreEOS: true,
	})
	if err != nil {
		t.Fatalf("Submit before Gate 1: %v", err)
	}
	if pre.Qualification != QualSyntheticKernel {
		t.Fatalf("response before Gate 1 has qualification %q, want %s", pre.Qualification, QualSyntheticKernel)
	}
	gateCfg := DefaultPromotionGateConfig()
	gateCfg.ParityReferencePath = filepath.Join("testdata", "serve_parity_ref_1b.json")
	g1, err := RunGate1GreedyParity(context.Background(), engine, gateCfg)
	if err != nil || !g1.Passed {
		t.Fatalf("RunGate1GreedyParity = %+v, %v; want a pass", g1, err)
	}

	ts := httptest.NewServer(NewServer(engine))
	defer ts.Close()

	generateHTTP := func(reqID string, promptIDs []int32) (*GenerateResponse, error) {
		reqBody, err := json.Marshal(GenerateRequest{
			RequestID:    reqID,
			PromptTokens: promptIDs,
			MaxNewTokens: ref.NewTokens,
			MinTokens:    ref.NewTokens,
			IgnoreEOS:    true,
		})
		if err != nil {
			return nil, err
		}
		httpResp, err := http.Post(ts.URL+"/v1/completions", "application/json", bytes.NewReader(reqBody))
		if err != nil {
			return nil, err
		}
		defer func() {
			if closeErr := httpResp.Body.Close(); closeErr != nil {
				t.Errorf("httpResp.Body.Close: %v", closeErr)
			}
		}()
		if httpResp.StatusCode != http.StatusOK {
			body, _ := io.ReadAll(httpResp.Body)
			return nil, fmt.Errorf("HTTP %d: %s", httpResp.StatusCode, string(body))
		}
		var out GenerateResponse
		if err := json.NewDecoder(httpResp.Body).Decode(&out); err != nil {
			return nil, err
		}
		return &out, nil
	}

	batched := make([]*GenerateResponse, len(ref.Prompts))
	errs := make([]error, len(ref.Prompts))
	var wg sync.WaitGroup
	for i := range ref.Prompts {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			batched[idx], errs[idx] = generateHTTP(fmt.Sprintf("batched-%d", idx), ref.Prompts[idx].IDs)
		}(i)
	}
	wg.Wait()

	serial := make([]*GenerateResponse, len(ref.Prompts))
	for i := range ref.Prompts {
		if errs[i] != nil {
			t.Fatalf("prompt %d batched failed: %v", i, errs[i])
		}
		serial[i], err = generateHTTP(fmt.Sprintf("serial-%d", i), ref.Prompts[i].IDs)
		if err != nil {
			t.Fatalf("prompt %d serial failed: %v", i, err)
		}
	}

	for i, p := range ref.Prompts {
		for _, run := range []struct {
			name string
			resp *GenerateResponse
		}{
			{"batched", batched[i]},
			{"serial", serial[i]},
		} {
			if run.resp.Qualification != QualNativeVerified {
				t.Errorf("prompt %d %s: qualification = %q, want %q",
					i, run.name, run.resp.Qualification, QualNativeVerified)
			}
			ids := run.resp.GeneratedTokens
			if len(ids) != ref.NewTokens {
				t.Errorf("prompt %d %s: %d tokens, want %d", i, run.name, len(ids), ref.NewTokens)
			}
			d := commonTokenPrefix(ids, p.Float32)
			divNote := "exact float32 match"
			if d < len(ids) && d < len(p.Float32Margin) {
				divNote = fmt.Sprintf("diverges at pos %d: got=%d f32=%d bf16=%d float32_margin=%.4f (< %.2f tie threshold)",
					d, ids[d], p.Float32[d], p.BFloat16[d], p.Float32Margin[d], serveTieMargin)
			}
			t.Logf("prompt %d (%d prompt tokens) %s: agrees with float32 for %d/%d, bfloat16 for %d/%d; transformers bfloat16 agrees with float32 for %d/%d (%s)",
				i, len(p.IDs), run.name, d, ref.NewTokens, commonTokenPrefix(ids, p.BFloat16), ref.NewTokens, commonTokenPrefix(p.BFloat16, p.Float32), ref.NewTokens, divNote)
			if d < len(ids) && d < len(p.Float32Margin) && p.Float32Margin[d] >= serveTieMargin {
				t.Errorf("prompt %d %s: diverges at token %d (got %d, want %d), where float32 margin is %.4f >= %.2f",
					i, run.name, d, ids[d], p.Float32[d], p.Float32Margin[d], serveTieMargin)
			}
		}
	}

	// Must-fail control: corrupt one weight tensor (layer 0 o_proj) and verify that
	// greedy parity against the float32 reference fails at a non-tied position and
	// that Qualification is downgraded from QualNativeVerified.
	if err := engine.CorruptWeightsForTest(true); err != nil {
		t.Fatalf("CorruptWeightsForTest(true): %v", err)
	}
	defer func() {
		if restoreErr := engine.CorruptWeightsForTest(false); restoreErr != nil {
			t.Errorf("CorruptWeightsForTest(false): %v", restoreErr)
		}
	}()

	corruptResp, err := generateHTTP("corrupt-control-0", ref.Prompts[0].IDs)
	if err != nil {
		t.Fatalf("corrupt control request failed: %v", err)
	}
	if corruptResp.Qualification == QualNativeVerified {
		t.Errorf("expected corrupted weights to downgrade Qualification from %s, still got %s",
			QualNativeVerified, corruptResp.Qualification)
	}
	corruptPrefix := commonTokenPrefix(corruptResp.GeneratedTokens, ref.Prompts[0].Float32)
	if corruptPrefix >= ref.NewTokens || (corruptPrefix < len(ref.Prompts[0].Float32Margin) && ref.Prompts[0].Float32Margin[corruptPrefix] < serveTieMargin) {
		t.Fatalf("must-fail control did not trip parity check: corruptPrefix=%d/%d", corruptPrefix, ref.NewTokens)
	}
	t.Logf("must-fail corrupted-weight control passed: diverged at token %d/%d (margin=%.4f) with qualification=%s",
		corruptPrefix, ref.NewTokens, ref.Prompts[0].Float32Margin[corruptPrefix], corruptResp.Qualification)

	if err := engine.CorruptWeightsForTest(false); err != nil {
		t.Fatalf("CorruptWeightsForTest(false): %v", err)
	}
	restoredResp, err := generateHTTP("restored-control-0", ref.Prompts[0].IDs)
	if err != nil {
		t.Fatalf("restored control request failed: %v", err)
	}
	if restoredResp.Qualification != QualNativeVerified {
		t.Errorf("restored control qualification = %q, want %q", restoredResp.Qualification, QualNativeVerified)
	}
	restoredPrefix := commonTokenPrefix(restoredResp.GeneratedTokens, ref.Prompts[0].Float32)
	if restoredPrefix < len(restoredResp.GeneratedTokens) && restoredPrefix < len(ref.Prompts[0].Float32Margin) && ref.Prompts[0].Float32Margin[restoredPrefix] >= serveTieMargin {
		t.Errorf("restored control diverges at token %d with margin %.4f", restoredPrefix, ref.Prompts[0].Float32Margin[restoredPrefix])
	}

	// Verify mk infer (CheckpointModel.Infer) and LayerExecutor.StepForward against
	// the same transformers reference and corrupted-weight must-fail control.
	t.Run("InferAndLayerExecutorParity", func(t *testing.T) {
		ckpt, loadErr := LoadCheckpointDirectory(ckptDir)
		if loadErr != nil {
			t.Fatalf("LoadCheckpointDirectory(%s): %v", ckptDir, loadErr)
		}
		defer func() {
			if closeErr := ckpt.Close(); closeErr != nil {
				t.Errorf("ckpt.Close: %v", closeErr)
			}
		}()

		const inferTokens = 16
		p0 := ref.Prompts[0]
		inferRes, inferErr := ckpt.Infer(InferRequest{
			PromptTokens: p0.IDs,
			MaxTokens:    inferTokens,
			SpecK:        0,
			Sampling:     DefaultSamplingConfig(),
		})
		if inferErr != nil {
			t.Fatalf("ckpt.Infer: %v", inferErr)
		}
		if inferRes.Qualification == QualNativeVerified {
			t.Errorf("ckpt.Infer stamps %s without a parity check", QualNativeVerified)
		}
		dInfer := commonTokenPrefix(inferRes.GeneratedTokens, p0.Float32[:inferTokens])
		t.Logf("mk infer prompt 0: agrees with float32 for %d/%d, bfloat16 for %d/%d (qualification=%s)",
			dInfer, inferTokens, commonTokenPrefix(inferRes.GeneratedTokens, p0.BFloat16[:inferTokens]), inferTokens, inferRes.Qualification)
		if dInfer < inferTokens && p0.Float32Margin[dInfer] >= serveTieMargin {
			t.Errorf("mk infer diverges at token %d (got %d, want %d), margin %.4f >= %.2f",
				dInfer, inferRes.GeneratedTokens[dInfer], p0.Float32[dInfer], p0.Float32Margin[dInfer], serveTieMargin)
		}

		// Corrupted-weight must-fail control for mk infer.
		if corrErr := ckpt.CorruptWeightsForTest(true); corrErr != nil {
			t.Fatalf("ckpt.CorruptWeightsForTest(true): %v", corrErr)
		}
		corruptInfer, corrInferErr := ckpt.Infer(InferRequest{
			PromptTokens: p0.IDs,
			MaxTokens:    inferTokens,
			SpecK:        0,
			Sampling:     DefaultSamplingConfig(),
		})
		if corrInferErr != nil {
			t.Fatalf("ckpt.Infer corrupt control: %v", corrInferErr)
		}
		if corruptInfer.Qualification == QualNativeVerified {
			t.Errorf("corrupted ckpt.Infer still reported %s", QualNativeVerified)
		}
		dCorrInfer := commonTokenPrefix(corruptInfer.GeneratedTokens, p0.Float32[:inferTokens])
		if dCorrInfer >= inferTokens || p0.Float32Margin[dCorrInfer] < serveTieMargin {
			t.Fatalf("ckpt.Infer must-fail control did not trip parity check: dCorrInfer=%d/%d", dCorrInfer, inferTokens)
		}
		t.Logf("mk infer corrupted-weight control passed: diverged at token %d/%d (margin=%.4f, qualification=%s)",
			dCorrInfer, inferTokens, p0.Float32Margin[dCorrInfer], corruptInfer.Qualification)
		if restoreErr := ckpt.CorruptWeightsForTest(false); restoreErr != nil {
			t.Fatalf("ckpt.CorruptWeightsForTest(false): %v", restoreErr)
		}

		// LayerExecutor.StepForward host reference parity check (4 greedy tokens on prompt 0)
		// + corrupted-weight control.
		const hostTokens = 4
		runHostGreedy := func() ([]int32, error) {
			e := ckpt.Executor
			for lIdx := range e.SlidingKV {
				kv, kvErr := NewSlidingRingKV(e.WindowSize, ckpt.Topology.NumKeyValueHeads, ckpt.Topology.HeadDim)
				if kvErr != nil {
					return nil, kvErr
				}
				e.SlidingKV[lIdx] = kv
			}
			for lIdx := range e.FullKV {
				kv, kvErr := NewFullVerifyKV(e.MaxSeqLen, ckpt.Topology.NumKeyValueHeads, ckpt.Topology.HeadDim)
				if kvErr != nil {
					return nil, kvErr
				}
				e.FullKV[lIdx] = kv
			}
			if len(p0.IDs) > 1 {
				if _, preErr := e.StepForward(p0.IDs[:len(p0.IDs)-1], 0, false); preErr != nil {
					return nil, preErr
				}
			}
			out := make([]int32, 0, hostTokens)
			curTok := p0.IDs[len(p0.IDs)-1]
			curPos := len(p0.IDs) - 1
			for s := 0; s < hostTokens; s++ {
				res, stepErr := e.StepForward([]int32{curTok}, curPos, false)
				if stepErr != nil {
					return nil, stepErr
				}
				tok, _, _, sampErr := SampleTokenHost(res.Logits[:ckpt.Topology.VocabSize], nil, DefaultSamplingConfig(), uint64(s))
				if sampErr != nil {
					return nil, sampErr
				}
				out = append(out, tok)
				curTok = tok
				curPos++
			}
			return out, nil
		}

		hostIDs, hostErr := runHostGreedy()
		if hostErr != nil {
			t.Fatalf("LayerExecutor host greedy failed: %v", hostErr)
		}
		dHost := commonTokenPrefix(hostIDs, p0.Float32[:hostTokens])
		t.Logf("LayerExecutor.StepForward prompt 0: agrees with float32 for %d/%d (%v)", dHost, hostTokens, hostIDs)
		if dHost < hostTokens && p0.Float32Margin[dHost] >= serveTieMargin {
			t.Errorf("LayerExecutor diverges at token %d (got %d, want %d), margin %.4f >= %.2f",
				dHost, hostIDs[dHost], p0.Float32[dHost], p0.Float32Margin[dHost], serveTieMargin)
		}

		if corrErr := ckpt.CorruptWeightsForTest(true); corrErr != nil {
			t.Fatalf("ckpt.CorruptWeightsForTest(true): %v", corrErr)
		}
		hostCorruptIDs, hostCorrErr := runHostGreedy()
		if hostCorrErr != nil {
			t.Fatalf("LayerExecutor corrupt control failed: %v", hostCorrErr)
		}
		dHostCorr := commonTokenPrefix(hostCorruptIDs, p0.Float32[:hostTokens])
		if dHostCorr >= hostTokens || p0.Float32Margin[dHostCorr] < serveTieMargin {
			t.Fatalf("LayerExecutor must-fail control did not trip parity check: %v vs %v", hostCorruptIDs, p0.Float32[:hostTokens])
		}
		t.Logf("LayerExecutor corrupted-weight control passed: diverged at token %d/%d (got %d vs %d, margin=%.4f)",
			dHostCorr, hostTokens, hostCorruptIDs[dHostCorr], p0.Float32[dHostCorr], p0.Float32Margin[dHostCorr])
		if restoreErr := ckpt.CorruptWeightsForTest(false); restoreErr != nil {
			t.Fatalf("ckpt.CorruptWeightsForTest(false): %v", restoreErr)
		}
	})
}

func TestServePrefillOnlyBudget(t *testing.T) {
	for _, tc := range []struct {
		name      string
		env       string
		wantRows  int
		wantErr   bool
		decode    int
		wantLimit int
	}{
		{"default_prefill_only", "", 512, false, 0, 512},
		{"default_mixed", "", 512, false, 1, 512},
		{"env_1024_prefill_only", "1024", 1024, false, 0, 1024},
		{"env_1024_mixed", "1024", 1024, false, 4, 512},
		{"env_2048_prefill_only", "2048", 2048, false, 0, 2048},
		{"env_2048_mixed", "2048", 2048, false, 1, 512},
		{"env_invalid_high", "4096", 0, true, 0, 0},
		{"env_invalid_low", "256", 0, true, 0, 0},
		{"env_invalid_str", "bad", 0, true, 0, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("MK_SERVE_PREFILL_ROWS", tc.env)
			gotRows, err := servePrefillOnlyRows()
			if (err != nil) != tc.wantErr || gotRows != tc.wantRows {
				t.Fatalf("servePrefillOnlyRows() with MK_SERVE_PREFILL_ROWS=%q = (%d, %v), want (%d, err=%v)", tc.env, gotRows, err, tc.wantRows, tc.wantErr)
			}
			if !tc.wantErr {
				gotLimit := serveStepRowBudget(tc.decode, gotRows)
				if gotLimit != tc.wantLimit {
					t.Fatalf("serveStepRowBudget(decode=%d, prefillRows=%d) = %d, want %d", tc.decode, gotRows, gotLimit, tc.wantLimit)
				}
			}
		})
	}
}
