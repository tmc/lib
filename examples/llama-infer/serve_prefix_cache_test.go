//go:build !tpu

package main

import (
	"context"
	"encoding/json"
	"math"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strconv"
	"strings"
	"testing"

	"github.com/tmc/lib/examples/internal/servesettings"
	cudakv "github.com/tmc/lib/nvidia/x/nn/kv"
)

func makeServePrefixTokens(n int, seed int32) []int32 {
	out := make([]int32, n)
	for i := range out {
		out[i] = seed + int32(i*3+1)
	}
	return out
}

func TestServePrefixCacheCumulativeBlockHashingAndSuffixInvariant(t *testing.T) {
	state := newServePrefixCacheState(64, 4096)

	// 128-token system prompt (8 blocks of 16 tokens).
	system := makeServePrefixTokens(128, 100)
	writes := state.storeBlocks(system, len(system))
	if len(writes) != 8 {
		t.Fatalf("storeBlocks(128) wrote %d blocks, want 8", len(writes))
	}

	// Verify cumulative hash chain H_b = Hash(H_{b-1}, tokens[16b : 16b+16]).
	wantHashes := cudakv.HashPrefixBlocks(system, servePrefixBlockTokens)
	if len(wantHashes) != 8 {
		t.Fatalf("len(HashPrefixBlocks) = %d, want 8", len(wantHashes))
	}
	for b, w := range writes {
		if w.BlockIndex != b || w.PoolSlot != b || w.Hash != wantHashes[b] {
			t.Fatalf("write[%d] = %+v, want block=%d slot=%d hash=%#x", b, w, b, b, wantHashes[b])
		}
	}

	// 1. Exact 128-token prompt with all 8 blocks cached must match at most 7
	// blocks (112 tokens) so 16 suffix tokens remain to prefill (16*B < L).
	_, _, match128 := state.observePromptWithSlot(system, 0, true)
	if match128.CachedTokens != 112 || match128.SuffixStart != 112 || len(match128.Blocks) != 7 {
		t.Fatalf("128-token match = %+v, want CachedTokens=112 SuffixStart=112 len(Blocks)=7", match128)
	}
	if rem := len(system) - match128.SuffixStart; rem != 16 {
		t.Fatalf("128-token remaining suffix = %d, want 16", rem)
	}

	// 2. A 160-token prompt sharing the 128-token system prompt + 32-token
	// suffix matches all 8 cached blocks (128 tokens) and prefills 32 tokens,
	// giving a 128/160 = 0.80 (> 0.75) hit rate on that request.
	state.reset()
	state.storeBlocks(system, len(system))
	prompt160 := append(append([]int32(nil), system...), makeServePrefixTokens(32, 9000)...)
	_, _, match160 := state.observePromptWithSlot(prompt160, 0, true)
	if match160.CachedTokens != 128 || match160.SuffixStart != 128 || !reflect.DeepEqual(match160.Blocks, []int{0, 1, 2, 3, 4, 5, 6, 7}) {
		t.Fatalf("160-token match = %+v, want 128 cached tokens across blocks 0..7", match160)
	}
	hits, total, rate := state.counters()
	if hits != 128 || total != 160 || math.Abs(rate-0.80) > 1e-9 {
		t.Fatalf("counters = (%d, %d, %.4f), want (128, 160, 0.8000)", hits, total, rate)
	}
	if rate <= 0.75 {
		t.Fatalf("prefix_cache_hit_rate = %.4f, want > 0.75", rate)
	}
}

func TestServePrefixCacheMutationAndCorruptedHashInvalidation(t *testing.T) {
	state := newServePrefixCacheState(64, 4096)
	system := makeServePrefixTokens(128, 500)
	suffix := makeServePrefixTokens(32, 7000)
	full := append(append([]int32(nil), system...), suffix...)
	state.storeBlocks(system, len(system))

	// With enabled=false (-serve-prefix-cache=false), observePromptWithSlot must
	// be a pure no-op and must not increment any token or prompt counters.
	_, _, disabledMatch := state.observePromptWithSlot(full, 0, false)
	if disabledMatch.CachedTokens != 0 || len(disabledMatch.Blocks) != 0 {
		t.Fatalf("observePromptWithSlot(enabled=false) = %+v, want zero match", disabledMatch)
	}
	if h, tot, _ := state.counters(); h != 0 || tot != 0 {
		t.Fatalf("counters after observePromptWithSlot(enabled=false) = (%d, %d), want (0, 0)", h, tot)
	}
	if pm := state.prefixCacheMetrics(); pm.Hits != 0 || pm.Misses != 0 {
		t.Fatalf("prefixCacheMetrics after observePromptWithSlot(enabled=false) = %+v, want 0 hits and 0 misses", pm)
	}

	for k := 0; k < 8; k++ {
		mut := append([]int32(nil), full...)
		mut[k*16+7] ^= 0x3fff
		_, _, got := state.observePromptWithSlot(mut, 0, true)
		wantCached := k * 16
		if got.CachedTokens != wantCached || len(got.Blocks) != k {
			t.Fatalf("single-token mutation in block %d: CachedTokens=%d len(Blocks)=%d, want %d and %d",
				k, got.CachedTokens, len(got.Blocks), wantCached, k)
		}
		for b := 0; b < k; b++ {
			if got.Blocks[b] != b {
				t.Fatalf("mutation in block %d altered block %d mapping to %d", k, b, got.Blocks[b])
			}
		}
	}
}

func TestServePrefixCachePrometheusMetricsAndLiveSetting(t *testing.T) {
	srv := NewTelemetryServer(nil, Config{AdminToken: "secret", MaxSeqLen: 2048})
	defer srv.Close()
	if srv.continuousInitErr != nil {
		t.Fatalf("continuousInitErr: %v", srv.continuousInitErr)
	}

	// Default is false per baseline knob policy; /metrics must return 404 when disabled.
	if srv.settings.Snapshot().Prefill.PrefixCache {
		t.Fatal("serve.prefix_cache default is true, want false")
	}
	offRec := httptest.NewRecorder()
	srv.ServeHTTP(offRec, httptest.NewRequest(http.MethodGet, "/metrics", nil))
	if offRec.Code != http.StatusNotFound {
		t.Fatalf("GET /metrics with serve.prefix_cache=false status = %d, want 404", offRec.Code)
	}
	enable := servesettings.Update{
		Layer:   "admin",
		Version: "enable-prefix-cache",
		Values:  map[string]any{"serve.prefix_cache": true},
	}
	// Generic serving has no prefix cache, so it refuses to turn one on.
	if res := srv.settings.Apply(context.Background(), enable); res.ACK || srv.settings.Snapshot().Prefill.PrefixCache {
		t.Fatalf("generic serving enabled serve.prefix_cache: %+v", res)
	}
	// The bfloat16 backend accepts it; stand in for its transition.
	srv.settings.SetTransition(func(_ context.Context, _, _ *servesettings.Snapshot, activate func()) error {
		activate()
		return nil
	})
	if res := srv.settings.Apply(context.Background(), enable); !res.ACK || !srv.settings.Snapshot().Prefill.PrefixCache {
		t.Fatalf("enable serve.prefix_cache failed: %+v", res)
	}

	system := makeServePrefixTokens(128, 300)
	srv.prefixState.storeBlocks(system, len(system))
	for i := 0; i < 4; i++ {
		prompt := append(append([]int32(nil), system...), makeServePrefixTokens(32, int32(2000+i*100))...)
		srv.prefixState.observePromptWithSlot(prompt, 0, srv.settings.Snapshot().Prefill.PrefixCache)
	}

	req := httptest.NewRequest(http.MethodGet, "/metrics", nil)
	rec := httptest.NewRecorder()
	srv.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("GET /metrics status = %d, want 200", rec.Code)
	}
	body := rec.Body.String()
	parsed := map[string]float64{}
	for _, line := range strings.Split(body, "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) != 2 {
			t.Fatalf("unexpected /metrics line %q", line)
		}
		v, err := strconv.ParseFloat(fields[1], 64)
		if err != nil {
			t.Fatalf("parse %q: %v", line, err)
		}
		parsed[fields[0]] = v
	}

	const (
		wantHits  = 4 * 128
		wantTotal = 4 * 160
		wantRate  = float64(wantHits) / float64(wantTotal)
	)
	if parsed["prefix_cache_hits_tokens"] != wantHits {
		t.Fatalf("prefix_cache_hits_tokens = %v, want %v\nbody:\n%s", parsed["prefix_cache_hits_tokens"], wantHits, body)
	}
	if parsed["prefix_cache_total_tokens"] != wantTotal {
		t.Fatalf("prefix_cache_total_tokens = %v, want %v\nbody:\n%s", parsed["prefix_cache_total_tokens"], wantTotal, body)
	}
	if math.Abs(parsed["prefix_cache_hit_rate"]-wantRate) > 1e-5 {
		t.Fatalf("prefix_cache_hit_rate = %v, want %.6f\nbody:\n%s", parsed["prefix_cache_hit_rate"], wantRate, body)
	}

	// Verify /api/memory/kvcache also decodes cleanly.
	kvReq := httptest.NewRequest(http.MethodGet, "/api/memory/kvcache", nil)
	kvRec := httptest.NewRecorder()
	srv.ServeHTTP(kvRec, kvReq)
	if kvRec.Code != http.StatusOK {
		t.Fatalf("GET /api/memory/kvcache status = %d", kvRec.Code)
	}
	var memResp MemoryTelemetryResponse
	if err := json.Unmarshal(kvRec.Body.Bytes(), &memResp); err != nil {
		t.Fatalf("decode /api/memory/kvcache: %v", err)
	}
}
