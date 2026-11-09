//go:build linux && !tpu

package main

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"reflect"
	"strings"
	"testing"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/servesettings"
)

func requirePrefixCacheNativeGate(t *testing.T) string {
	t.Helper()
	if os.Getenv("LLAMA_NATIVE_TESTS") != "1" && os.Getenv("CUDA_NATIVE_TESTS") != "1" && os.Getenv("LLAMA_INFER_NATIVE_TEST") != "1" {
		t.Skip("native qualification pending: set LLAMA_NATIVE_TESTS=1 or CUDA_NATIVE_TESTS=1 under gpu-lock")
	}
	if strings.TrimSpace(os.Getenv("GPU_LOCK_HELD")) == "" {
		t.Fatal("native gate enabled but GPU_LOCK_HELD is empty: run under gpu-lock")
	}
	path := os.Getenv("LLAMA_MODEL_PATH")
	if path == "" {
		t.Fatal("native gate enabled but LLAMA_MODEL_PATH is empty")
	}
	if out, err := exec.Command("nvidia-smi", "--query-gpu=index,name,driver_version,compute_cap", "--format=csv,noheader").CombinedOutput(); err == nil {
		t.Logf("nvidia-smi provenance: %s", strings.TrimSpace(string(out)))
	}
	if out, err := exec.Command("nvcc", "--version").CombinedOutput(); err == nil {
		lines := strings.Split(strings.TrimSpace(string(out)), "\n")
		if len(lines) > 0 {
			t.Logf("nvcc provenance: %s", lines[len(lines)-1])
		}
	}
	return path
}

func maxAbsLogitDiff(a, b []float32) float32 {
	var maxDiff float32
	for i := range a {
		d := float32(math.Abs(float64(a[i] - b[i])))
		if d > maxDiff {
			maxDiff = d
		}
	}
	return maxDiff
}

// TestServePrefixCacheExactParity verifies 16-token block prefix caching
// (-serve-prefix-cache=true) against -serve-prefix-cache=false across:
//  1. Sequential 7-prompt shared-prefix workload (prefix_cache_hit_rate > 0.75);
//  2. Two prompts sharing a prefix in the same step (PrefillBatch);
//  3. Multi-step chunked prefill (serve.prompt_rows_per_step = 40 < 144);
//  4. LRU eviction pressure (capacity = 12 blocks < 18 workload blocks);
//  5. Non-LIFO sequence slot allocation (slot != 0); and
//  6. Corrupted-hash / remapped-slot GPU mutant and corrupted KV pool slot
//     negative controls.
func TestServePrefixCacheExactParity(t *testing.T) {
	path := requirePrefixCacheNativeGate(t)

	cfg := Llama3_2_1BConfig(path)
	cfg.Precision = "bf16"
	cfg.MaxSeqLen = 2048
	eng, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatalf("GetOrCompileEngine: %v", err)
	}
	vocab := eng.mCfg.VocabSize

	systemPrefix := make([]int32, 128)
	systemPrefix[0] = int32(eng.mCfg.BOSTokenID)
	for i := 1; i < len(systemPrefix); i++ {
		systemPrefix[i] = int32(200 + (i*17)%2000)
	}

	const (
		numPrompts = 7
		suffixLen  = 16
		genTokens  = 16
	)
	prompts := make([][]int32, numPrompts)
	for p := 0; p < numPrompts; p++ {
		suffix := make([]int32, suffixLen)
		for j := range suffix {
			suffix[j] = int32(1000 + p*31 + j*7)
		}
		prompts[p] = append(append([]int32(nil), systemPrefix...), suffix...)
	}

	newConfiguredBackend := func(t *testing.T, slots int, bootstrap map[string]any) (*serveBackend, *servesettings.Manager) {
		t.Helper()
		boot := map[string]any{
			"serve.slots":      slots,
			"serve.max_active": slots,
		}
		for k, v := range bootstrap {
			boot[k] = v
		}
		mgr, err := servesettings.New(servesettings.Options{Bootstrap: boot})
		if err != nil {
			t.Fatalf("servesettings.New: %v", err)
		}
		runCfg := cfg
		runCfg.Settings = mgr
		backend, err := newTestServeBackend(t, eng, runCfg, slots)
		if err != nil {
			t.Fatalf("newTestServeBackend: %v", err)
		}
		if err := backend.setSettings(mgr); err != nil {
			backend.Close()
			t.Fatalf("backend.setSettings: %v", err)
		}
		if backend.step.fp8 {
			if err := backend.step.setScaleLogits(true); err != nil {
				backend.Close()
				t.Fatalf("setScaleLogits: %v", err)
			}
		}
		return backend, mgr
	}

	// Measure the uncached A/A prefill logit spread between a 144-row single-step
	// prefill and a 128+16 two-step prefill on the exact same tokens (which runs
	// the same 16-row suffix attention tile shape as a 128-token prefix cache hit).
	measureUncachedAASpread := func() float32 {
		bAA, _ := newConfiguredBackend(t, 4, map[string]any{
			"serve.prefix_cache": false,
		})
		defer bAA.Close()
		if bAA.step.fp8 {
			if err := bAA.step.setScaleLogits(true); err != nil {
				t.Fatal(err)
			}
		}
		tokens := prompts[1]
		rows144 := make([]serveRow, len(tokens))
		for i, tok := range tokens {
			rows144[i] = serveRow{token: tok, slot: 0, pos: i}
		}
		if _, err := bAA.step.run(context.Background(), rows144, []int{len(tokens) - 1}); err != nil {
			t.Fatalf("aa-full step.run: %v", err)
		}
		logitsFull := make([]float32, vocab)
		if err := bAA.step.dev.WithContext(func() error {
			return bAA.step.logits.Slice(0, vocab).CopyToHost(logitsFull)
		}); err != nil {
			t.Fatal(err)
		}

		rows128 := make([]serveRow, 128)
		for i := 0; i < 128; i++ {
			rows128[i] = serveRow{token: tokens[i], slot: 1, pos: i}
		}
		if _, err := bAA.step.run(context.Background(), rows128, nil); err != nil {
			t.Fatalf("aa-split(128) step.run: %v", err)
		}
		rows16 := make([]serveRow, 16)
		for i := 0; i < 16; i++ {
			rows16[i] = serveRow{token: tokens[128+i], slot: 1, pos: 128 + i}
		}
		if _, err := bAA.step.run(context.Background(), rows16, []int{15}); err != nil {
			t.Fatalf("aa-split(16) step.run: %v", err)
		}
		logitsSplit := make([]float32, vocab)
		if err := bAA.step.dev.WithContext(func() error {
			return bAA.step.logits.Slice(0, vocab).CopyToHost(logitsSplit)
		}); err != nil {
			t.Fatal(err)
		}
		return maxAbsLogitDiff(logitsFull, logitsSplit)
	}

	aaSpread := measureUncachedAASpread()
	logitTol := float32(math.Max(1e-4, float64(2*aaSpread)))
	if logitTol > 5e-3 {
		logitTol = 5e-3
	}
	t.Logf("uncached 144-row vs 128+16-row A/A logit spread = %g -> logitTol = %g", aaSpread, logitTol)

	runSequential := func(enablePrefixCache bool, extra map[string]any, customPrompts [][]int32, capacity int) (prefillLogits [][]float32, greedyTokens [][]int32, hits, total uint64, hitRate float64) {
		t.Helper()
		boot := map[string]any{"serve.prefix_cache": enablePrefixCache}
		for k, v := range extra {
			boot[k] = v
		}
		backend, mgr := newConfiguredBackend(t, 8, boot)
		defer backend.Close()
		if backend.step.fp8 {
			if err := backend.step.setScaleLogits(true); err != nil {
				t.Fatal(err)
			}
		}
		if capacity > 0 {
			backend.step.prefixGPU.state = newServePrefixCacheState(capacity, backend.step.prefixGPU.state.bytesPerBlock)
		}

		prefillLogits = make([][]float32, len(customPrompts))
		greedyTokens = make([][]int32, len(customPrompts))
		for i, promptIDs := range customPrompts {
			st := &continuousbatch.State{
				ID:             fmt.Sprintf("req-%d", i),
				PromptTokenIDs: promptIDs,
			}
			firstTok, err := backend.Prefill(context.Background(), st)
			if err != nil {
				t.Fatalf("Prefill(prefixCache=%v, prompt=%d): %v", enablePrefixCache, i, err)
			}
			logits := make([]float32, vocab)
			if err := backend.step.dev.WithContext(func() error {
				return backend.step.logits.Slice(0, vocab).CopyToHost(logits)
			}); err != nil {
				t.Fatalf("CopyToHost logits: %v", err)
			}
			prefillLogits[i] = logits

			seq := make([]int32, 0, genTokens)
			seq = append(seq, firstTok.ID)
			st.Current = firstTok.ID
			st.Generated = 1
			for step := 1; step < genTokens; step++ {
				res := backend.DecodeBatch(context.Background(), []*continuousbatch.State{st})
				if len(res) != 1 || res[0].Err != nil {
					t.Fatalf("DecodeBatch(prefixCache=%v, prompt=%d, step=%d): %+v", enablePrefixCache, i, step, res)
				}
				seq = append(seq, res[0].Token.ID)
				st.Current = res[0].Token.ID
				st.Generated++
			}
			backend.Release(st)
			greedyTokens[i] = seq
		}

		hits, total, hitRate = backend.servePrefixTokenCounters()

		// Verify /metrics and /api/memory/kvcache telemetry with backend attached.
		runCfg := cfg
		runCfg.Settings = mgr
		srv := &TelemetryServer{
			engine:           eng,
			cfg:              runCfg,
			mux:              http.NewServeMux(),
			continuousEngine: backend,
			settings:         mgr,
			prefixState:      newServePrefixCacheState(servePrefixPoolBlocks, 0),
		}
		srv.routes()
		rec := httptest.NewRecorder()
		srv.mux.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/metrics", nil))
		if enablePrefixCache {
			if rec.Code != http.StatusOK {
				t.Fatalf("GET /metrics (enabled) status = %d, want 200", rec.Code)
			}
			if !strings.Contains(rec.Body.String(), fmt.Sprintf("prefix_cache_hits_tokens %d", hits)) {
				t.Fatalf("/metrics body missing expected hits=%d:\n%s", hits, rec.Body.String())
			}
		} else if rec.Code != http.StatusNotFound {
			t.Fatalf("GET /metrics (disabled) status = %d, want 404", rec.Code)
		}

		kvRec := httptest.NewRecorder()
		srv.mux.ServeHTTP(kvRec, httptest.NewRequest(http.MethodGet, "/api/memory/kvcache", nil))
		var memResp MemoryTelemetryResponse
		if err := json.Unmarshal(kvRec.Body.Bytes(), &memResp); err != nil {
			t.Fatalf("decode /api/memory/kvcache: %v", err)
		}
		if enablePrefixCache {
			if memResp.PrefixCache.State != "observed" {
				t.Fatalf("/api/memory/kvcache enabled state = %q, want observed", memResp.PrefixCache.State)
			}
		} else if memResp.PrefixCache.State != "unavailable" {
			t.Fatalf("/api/memory/kvcache disabled state = %q, want unavailable", memResp.PrefixCache.State)
		}
		return prefillLogits, greedyTokens, hits, total, hitRate
	}

	var baseLogits [][]float32
	var baseTokens [][]int32

	t.Run("SequentialSharedPrefixParity", func(t *testing.T) {
		var baseHits, baseTotal uint64
		var baseRate float64
		baseLogits, baseTokens, baseHits, baseTotal, baseRate = runSequential(false, nil, prompts, 0)
		if baseHits != 0 || baseTotal != 0 || baseRate != 0 {
			t.Fatalf("prefix cache off touched counters: hits=%d total=%d rate=%.4f, want all 0", baseHits, baseTotal, baseRate)
		}

		cachedLogits, cachedTokens, cachedHits, cachedTotal, cachedRate := runSequential(true, nil, prompts, 0)
		t.Logf("serve-prefix-cache=true: hits=%d total=%d hit_rate=%.4f", cachedHits, cachedTotal, cachedRate)
		if cachedRate <= 0.75 {
			t.Fatalf("prefix_cache_hit_rate = %.4f (%d/%d), want > 0.75", cachedRate, cachedHits, cachedTotal)
		}

		var overallMaxDiff float32
		for i := range prompts {
			maxDiff := maxAbsLogitDiff(baseLogits[i], cachedLogits[i])
			if maxDiff > overallMaxDiff {
				overallMaxDiff = maxDiff
			}
			if maxDiff > logitTol {
				t.Fatalf("prompt %d prefill logit maxDiff = %g, want <= %g", i, maxDiff, logitTol)
			}
			if !reflect.DeepEqual(baseTokens[i], cachedTokens[i]) {
				t.Fatalf("prompt %d greedy tokens mismatch:\n  baseline: %v\n  cached:   %v", i, baseTokens[i], cachedTokens[i])
			}
		}
		t.Logf("sequential parity passed: %d prompts matched 100%% greedy tokens, maxDiff=%g (tol=%g)", len(prompts), overallMaxDiff, logitTol)
	})

	t.Run("SameStepSharedPrefixBatch", func(t *testing.T) {
		runBatch := func(enablePrefixCache bool) [][]int32 {
			backend, _ := newConfiguredBackend(t, 8, map[string]any{
				"serve.prefix_cache":         enablePrefixCache,
				"serve.prompt_rows_per_step": 512,
				"serve.prefill_rows":         512,
			})
			defer backend.Close()

			// Wave 0: two prompts sharing systemPrefix arrive in the SAME step on a cold cache.
			// Wave 1: two more prompts sharing systemPrefix arrive in the SAME step on the warm cache.
			out := make([][]int32, 4)
			for wave := 0; wave < 2; wave++ {
				stA := &continuousbatch.State{ID: fmt.Sprintf("w%d-a", wave), PromptTokenIDs: prompts[2*wave]}
				stB := &continuousbatch.State{ID: fmt.Sprintf("w%d-b", wave), PromptTokenIDs: prompts[2*wave+1]}
				res := backend.PrefillBatch([]continuousbatch.PrefillRequest{
					{Context: context.Background(), State: stA},
					{Context: context.Background(), State: stB},
				})
				if len(res) != 2 || res[0].Err != nil || res[1].Err != nil {
					t.Fatalf("PrefillBatch(enable=%v, wave=%d): %+v", enablePrefixCache, wave, res)
				}
				if res[0].Token.StepID != res[1].Token.StepID {
					t.Fatalf("PrefillBatch(enable=%v, wave=%d) split across steps %d and %d, want same step",
						enablePrefixCache, wave, res[0].Token.StepID, res[1].Token.StepID)
				}
				seqA := []int32{res[0].Token.ID}
				seqB := []int32{res[1].Token.ID}
				stA.Current, stA.Generated = res[0].Token.ID, 1
				stB.Current, stB.Generated = res[1].Token.ID, 1
				for step := 1; step < 8; step++ {
					dec := backend.DecodeBatch(context.Background(), []*continuousbatch.State{stA, stB})
					if len(dec) != 2 || dec[0].Err != nil || dec[1].Err != nil {
						t.Fatalf("DecodeBatch(enable=%v, wave=%d, step=%d): %+v", enablePrefixCache, wave, step, dec)
					}
					seqA = append(seqA, dec[0].Token.ID)
					seqB = append(seqB, dec[1].Token.ID)
					stA.Current = dec[0].Token.ID
					stB.Current = dec[1].Token.ID
					stA.Generated++
					stB.Generated++
				}
				backend.Release(stA)
				backend.Release(stB)
				out[2*wave] = seqA
				out[2*wave+1] = seqB
			}
			return out
		}

		want := runBatch(false)
		got := runBatch(true)
		if !reflect.DeepEqual(want, got) {
			t.Fatalf("same-step PrefillBatch greedy tokens mismatch:\n  baseline: %v\n  cached:   %v", want, got)
		}
	})

	t.Run("ChunkedPrefillAcrossSteps", func(t *testing.T) {
		// 192-token prompts (128 system + 64 suffix) queued while a live anchor
		// sequence is decoding with serve.prompt_rows_per_step=40 (< 144), so
		// uncached prefill spans 5 mixed steps (40+40+40+40+32) and warm cached
		// prefill spans 2 mixed steps (128 cached + 40 + 24).
		chunkPrompts := make([][]int32, 3)
		for i := range chunkPrompts {
			sfx := make([]int32, 64)
			for j := range sfx {
				sfx[j] = int32(3000 + i*53 + j*11)
			}
			chunkPrompts[i] = append(append([]int32(nil), systemPrefix...), sfx...)
		}

		runChunked := func(enablePrefixCache bool) (logitsOut [][]float32, toksOut [][]int32, stepCounts []int, hits, total uint64) {
			backend, _ := newConfiguredBackend(t, 8, map[string]any{
				"serve.prefix_cache":         enablePrefixCache,
				"serve.prompt_rows_per_step": 40,
			})
			defer backend.Close()
			if backend.step.fp8 {
				if err := backend.step.setScaleLogits(true); err != nil {
					t.Fatal(err)
				}
			}

			// Keep a short anchor sequence decoding so StartPrefill queues into
			// mixed steps bounded by serve.prompt_rows_per_step=40.
			anchor := &continuousbatch.State{
				ID:             "chunk-anchor",
				PromptTokenIDs: []int32{int32(eng.mCfg.BOSTokenID), 701, 702, 703},
			}
			anchorTok, err := backend.Prefill(context.Background(), anchor)
			if err != nil {
				t.Fatalf("anchor Prefill: %v", err)
			}
			anchor.Current = anchorTok.ID
			anchor.Generated = 1
			defer backend.Release(anchor)

			logitsOut = make([][]float32, len(chunkPrompts))
			toksOut = make([][]int32, len(chunkPrompts))
			stepCounts = make([]int, len(chunkPrompts))

			for i, promptIDs := range chunkPrompts {
				st := &continuousbatch.State{
					ID:             fmt.Sprintf("chunk-req-%d", i),
					PromptTokenIDs: promptIDs,
				}
				var prefillRes continuousbatch.Result
				done := false
				backend.StartPrefill([]continuousbatch.PrefillRequest{{Context: context.Background(), State: st}}, func(_ int, r continuousbatch.Result) {
					prefillRes = r
					done = true
				})
				steps := 0
				for !done {
					steps++
					dec := backend.DecodeBatch(context.Background(), []*continuousbatch.State{anchor})
					if len(dec) != 1 || dec[0].Err != nil {
						t.Fatalf("anchor DecodeBatch during chunked prefill %d step %d: %+v", i, steps, dec)
					}
					anchor.Current = dec[0].Token.ID
					anchor.Generated++
				}
				if prefillRes.Err != nil {
					t.Fatalf("chunked prefill %d error: %v", i, prefillRes.Err)
				}
				stepCounts[i] = steps

				// In the final mixed step, output[0] is anchor and output[1] is st.
				logits := make([]float32, vocab)
				if err := backend.step.dev.WithContext(func() error {
					return backend.step.logits.Slice(vocab, 2*vocab).CopyToHost(logits)
				}); err != nil {
					t.Fatal(err)
				}
				logitsOut[i] = logits

				seq := []int32{prefillRes.Token.ID}
				st.Current = prefillRes.Token.ID
				st.Generated = 1
				for step := 1; step < genTokens; step++ {
					dec := backend.DecodeBatch(context.Background(), []*continuousbatch.State{st})
					if len(dec) != 1 || dec[0].Err != nil {
						t.Fatalf("chunked DecodeBatch(prompt=%d, step=%d): %+v", i, step, dec)
					}
					seq = append(seq, dec[0].Token.ID)
					st.Current = dec[0].Token.ID
					st.Generated++
				}
				backend.Release(st)
				toksOut[i] = seq
			}
			hits, total, _ = backend.servePrefixTokenCounters()
			return logitsOut, toksOut, stepCounts, hits, total
		}

		wantLogits, wantToks, wantSteps, _, _ := runChunked(false)
		gotLogits, gotToks, gotSteps, hits, total := runChunked(true)
		t.Logf("chunked prefill step counts: uncached=%v cached=%v (hits=%d total=%d)", wantSteps, gotSteps, hits, total)
		if !reflect.DeepEqual(wantSteps, []int{5, 5, 5}) {
			t.Fatalf("uncached chunked step counts = %v, want [5 5 5]", wantSteps)
		}
		if !reflect.DeepEqual(gotSteps, []int{5, 2, 2}) {
			t.Fatalf("cached chunked step counts = %v, want [5 2 2]", gotSteps)
		}
		if hits != 2*128 || total != 4+3*192 {
			t.Fatalf("chunked prefill counters = (%d, %d), want (%d, %d)", hits, total, 2*128, 4+3*192)
		}
		for i := range chunkPrompts {
			if diff := maxAbsLogitDiff(wantLogits[i], gotLogits[i]); diff > logitTol {
				t.Fatalf("chunked prompt %d logit maxDiff = %g, want <= %g", i, diff, logitTol)
			}
			if !reflect.DeepEqual(wantToks[i], gotToks[i]) {
				t.Fatalf("chunked prompt %d greedy tokens mismatch:\n  baseline: %v\n  cached:   %v", i, wantToks[i], gotToks[i])
			}
		}
	})

	t.Run("EvictionPressureSmallCapacity", func(t *testing.T) {
		// Two 128-token (8-block) system prefixes sysA and sysB with capacity=12
		// blocks (< 16 blocks across sysA+sysB), forcing partial LRU eviction and
		// re-population on alternating prompts.
		sysB := make([]int32, 128)
		sysB[0] = int32(eng.mCfg.BOSTokenID)
		for i := 1; i < len(sysB); i++ {
			sysB[i] = int32(400 + (i*23)%2000)
		}
		evictPrompts := [][]int32{
			prompts[0],
			append(append([]int32(nil), sysB...), prompts[1][128:]...),
			prompts[2],
			append(append([]int32(nil), sysB...), prompts[3][128:]...),
		}
		wantLogits, wantToks, _, _, _ := runSequential(false, nil, evictPrompts, 12)
		gotLogits, gotToks, _, _, _ := runSequential(true, nil, evictPrompts, 12)
		for i := range evictPrompts {
			if diff := maxAbsLogitDiff(wantLogits[i], gotLogits[i]); diff > logitTol {
				t.Fatalf("eviction prompt %d logit maxDiff = %g, want <= %g", i, diff, logitTol)
			}
			if !reflect.DeepEqual(wantToks[i], gotToks[i]) {
				t.Fatalf("eviction prompt %d greedy tokens mismatch:\n  baseline: %v\n  cached:   %v", i, wantToks[i], gotToks[i])
			}
		}
	})

	t.Run("NonLIFOSlotAllocation", func(t *testing.T) {
		backend, _ := newConfiguredBackend(t, 8, map[string]any{"serve.prefix_cache": true})
		defer backend.Close()
		if backend.step.fp8 {
			if err := backend.step.setScaleLogits(true); err != nil {
				t.Fatal(err)
			}
		}

		// Warm prompts[0] in slot 0 to populate the prefix cache pool, then release slot 0.
		warm := &continuousbatch.State{ID: "warm-slot-0", PromptTokenIDs: prompts[0]}
		if _, err := backend.Prefill(context.Background(), warm); err != nil {
			t.Fatal(err)
		}
		backend.Release(warm)

		// Overwrite slot 0's KV cache with an unrelated 144-token prompt and release slot 0.
		fillerTokens := make([]int32, 144)
		fillerTokens[0] = int32(eng.mCfg.BOSTokenID)
		for i := 1; i < len(fillerTokens); i++ {
			fillerTokens[i] = int32(1500 + i*5)
		}
		filler := &continuousbatch.State{ID: "overwrite-slot-0", PromptTokenIDs: fillerTokens}
		if _, err := backend.Prefill(context.Background(), filler); err != nil {
			t.Fatal(err)
		}
		backend.Release(filler)

		// Reserve slots 0 and 1 from the LIFO free list so the next prefill lands
		// in slot 2, which has never held systemPrefix's KV.
		held0, err := backend.acquire()
		if err != nil {
			t.Fatal(err)
		}
		defer backend.release(held0)
		held1, err := backend.acquire()
		if err != nil {
			t.Fatal(err)
		}
		defer backend.release(held1)

		target := &continuousbatch.State{ID: "target-slot-2", PromptTokenIDs: prompts[1]}
		firstTok, err := backend.Prefill(context.Background(), target)
		if err != nil {
			t.Fatal(err)
		}
		if seq, ok := target.KV.(serveSequence); !ok || seq.slot != 2 {
			t.Fatalf("target assigned KV = %+v, want slot=2", target.KV)
		}
		gotLogits := make([]float32, vocab)
		if err := backend.step.dev.WithContext(func() error {
			return backend.step.logits.Slice(0, vocab).CopyToHost(gotLogits)
		}); err != nil {
			t.Fatal(err)
		}
		if diff := maxAbsLogitDiff(baseLogits[1], gotLogits); diff > logitTol {
			t.Fatalf("non-LIFO slot 2 logit maxDiff = %g, want <= %g", diff, logitTol)
		}
		seq := []int32{firstTok.ID}
		target.Current = firstTok.ID
		target.Generated = 1
		for step := 1; step < genTokens; step++ {
			res := backend.DecodeBatch(context.Background(), []*continuousbatch.State{target})
			if len(res) != 1 || res[0].Err != nil {
				t.Fatalf("DecodeBatch non-LIFO step %d: %+v", step, res)
			}
			seq = append(seq, res[0].Token.ID)
			target.Current = res[0].Token.ID
			target.Generated++
		}
		backend.Release(target)
		if !reflect.DeepEqual(baseTokens[1], seq) {
			t.Fatalf("non-LIFO slot 2 greedy tokens = %v, want %v", seq, baseTokens[1])
		}
	})

	t.Run("CorruptedHashAndPoolMutants", func(t *testing.T) {
		backend, _ := newConfiguredBackend(t, 4, map[string]any{"serve.prefix_cache": true})
		defer backend.Close()
		if backend.step.fp8 {
			if err := backend.step.setScaleLogits(true); err != nil {
				t.Fatal(err)
			}
		}

		st0 := &continuousbatch.State{ID: "warm", PromptTokenIDs: prompts[0]}
		if _, err := backend.Prefill(context.Background(), st0); err != nil {
			t.Fatal(err)
		}
		backend.Release(st0)

		// 1. Corrupted-hash GPU mutant: remap sequence block 0's restore to pool
		// slot 5 (simulating a hash collision / skipped token check that restores
		// the wrong 16-token block's KV onto the GPU).
		backend.step.prefixGPU.remapRestoreSlot = map[int]int{0: 5}
		stHashMut := &continuousbatch.State{ID: "corrupt-hash-remap", PromptTokenIDs: prompts[1]}
		if _, err := backend.Prefill(context.Background(), stHashMut); err != nil {
			t.Fatal(err)
		}
		hashMutLogits := make([]float32, vocab)
		if err := backend.step.dev.WithContext(func() error {
			return backend.step.logits.Slice(0, vocab).CopyToHost(hashMutLogits)
		}); err != nil {
			t.Fatal(err)
		}
		backend.Release(stHashMut)
		backend.step.prefixGPU.remapRestoreSlot = nil

		hashDiff := maxAbsLogitDiff(baseLogits[1], hashMutLogits)
		t.Logf("negative control (corrupted-hash pool slot remap 0->5): max logit diff = %g", hashDiff)
		if hashDiff <= 1e-4 {
			t.Fatalf("corrupted-hash GPU mutant did not perturb prefill logits (maxDiff=%g <= 1e-4)", hashDiff)
		}

		// 2. Corrupted GPU KV pool slot negative control.
		if err := backend.corruptPrefixPoolSlotKV(0); err != nil {
			t.Fatalf("corruptPrefixPoolSlotKV(0): %v", err)
		}
		stKVMut := &continuousbatch.State{ID: "corrupt-kv", PromptTokenIDs: prompts[1]}
		if _, err := backend.Prefill(context.Background(), stKVMut); err != nil {
			t.Fatal(err)
		}
		badLogits := make([]float32, vocab)
		if err := backend.step.dev.WithContext(func() error {
			return backend.step.logits.Slice(0, vocab).CopyToHost(badLogits)
		}); err != nil {
			t.Fatal(err)
		}
		backend.Release(stKVMut)

		badDiff := maxAbsLogitDiff(baseLogits[1], badLogits)
		t.Logf("negative control (corrupted pool slot 0 KV): max logit diff = %g", badDiff)
		if badDiff <= 1e-4 {
			t.Fatalf("corrupted GPU KV pool slot did not perturb prefill logits (maxDiff=%g <= 1e-4)", badDiff)
		}
	})
}
