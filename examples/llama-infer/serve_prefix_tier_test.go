//go:build !tpu

package main

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/servesettings"
)

// TestServePrefixTierCounters checks that each prompt's cached tokens
// are counted against the tier that served them, and that the two tiers
// sum to the hit counter.
func TestServePrefixTierCounters(t *testing.T) {
	s := newServePrefixCacheState(64, 0)
	system := makeServePrefixTokens(128, 400)
	s.storeBlocks(system, len(system))
	prompt := append(append([]int32(nil), system...), makeServePrefixTokens(32, 4100)...)

	// The pool holds 128 tokens; a slot holding 64 loses to it.
	if got, usePool, _ := s.observePromptWithSlot(prompt, 64, true); got != 128 || !usePool {
		t.Fatalf("pool lookup: %d cached, pool %v; want 128 from the pool", got, usePool)
	}
	// A slot holding 144 beats the pool's 128.
	if got, usePool, _ := s.observePromptWithSlot(prompt, 144, true); got != 144 || usePool {
		t.Fatalf("slot lookup: %d cached, pool %v; want 144 from the slot", got, usePool)
	}
	// A cold prompt hits neither.
	if got, _, _ := s.observePromptWithSlot(makeServePrefixTokens(48, 5000), 0, true); got != 0 {
		t.Fatalf("cold lookup: %d cached, want 0", got)
	}
	slot, pool := s.tierCounters()
	hits, _, _ := s.counters()
	if slot != 144 || pool != 128 || slot+pool != hits {
		t.Errorf("tiers slot %d pool %d hits %d, want 144, 128, 272", slot, pool, hits)
	}
	s.reset()
	if slot, pool := s.tierCounters(); slot != 0 || pool != 0 {
		t.Errorf("after reset: slot %d pool %d", slot, pool)
	}
}

// TestUsageCachedTokens checks usage.prompt_tokens_details.cached_tokens
// is present, even when 0, exactly when the first token measured it.
func TestUsageCachedTokens(t *testing.T) {
	for _, tt := range []struct {
		name string
		tok  continuousbatch.Token
		want string
	}{
		{"unmeasured", continuousbatch.Token{CachedPromptTokens: 64}, ""},
		{"measured", continuousbatch.Token{CachedPromptTokens: 64, CachedPromptKnown: true}, `"prompt_tokens_details":{"cached_tokens":64}`},
		{"measured miss", continuousbatch.Token{CachedPromptKnown: true}, `"prompt_tokens_details":{"cached_tokens":0}`},
	} {
		b, err := json.Marshal(newUsage(100, 5, firstTokenCached(tt.tok)))
		if err != nil {
			t.Fatal(err)
		}
		if tt.want == "" && strings.Contains(string(b), "prompt_tokens_details") || !strings.Contains(string(b), tt.want) {
			t.Errorf("%s: usage %s, want %q", tt.name, b, tt.want)
		}
	}
}

// enablePrefixCache turns serve.prefix_cache on, so a missing
// cached_tokens means the path did not measure it, not that the cache is off.
// Generic serving refuses the setting, so it stands in for the bfloat16
// backend's transition.
func enablePrefixCache(t *testing.T, srv *TelemetryServer) {
	t.Helper()
	srv.settings.SetTransition(func(_ context.Context, _, _ *servesettings.Snapshot, activate func()) error {
		activate()
		return nil
	})
	res := srv.settings.Apply(context.Background(), servesettings.Update{
		Layer:   "admin",
		Version: "enable-prefix-cache",
		Values:  map[string]any{"serve.prefix_cache": true},
	})
	if !res.ACK || !srv.prefixCacheEnabled() {
		t.Fatalf("enable serve.prefix_cache: %+v", res)
	}
}

// postCompletionUsage posts body and returns the raw response and its usage
// object, which must be present.
func postCompletionUsage(t *testing.T, srv *TelemetryServer, body ChatCompletionRequest) string {
	t.Helper()
	data, err := json.Marshal(body)
	if err != nil {
		t.Fatal(err)
	}
	w := httptest.NewRecorder()
	srv.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(data)))
	if w.Code != http.StatusOK {
		t.Fatalf("status %d: %s", w.Code, w.Body.String())
	}
	if !strings.Contains(w.Body.String(), `"usage":{"prompt_tokens"`) {
		t.Fatalf("response has no usage: %s", w.Body.String())
	}
	return w.Body.String()
}

// TestUsageCachedTokensEnginePath checks the non-continuous engine path,
// which has no prefix cache lookup, omits cached_tokens with the cache on.
func TestUsageCachedTokensEnginePath(t *testing.T) {
	srv := NewTelemetryServer(&ModelEngine{metrics: NewRuntimeMetrics(4)}, Config{Name: "engine"})
	defer srv.Close()
	if srv.continuous != nil {
		srv.continuous.Close()
		srv.continuous = nil
	}
	enablePrefixCache(t, srv)
	for _, body := range []ChatCompletionRequest{
		{Prompt: "engine path", MaxTokens: 2},
		{Prompt: "engine path", MaxTokens: 2, Stream: true, StreamOptions: &StreamOptions{IncludeUsage: true}},
	} {
		if got := postCompletionUsage(t, srv, body); strings.Contains(got, "prompt_tokens_details") {
			t.Errorf("stream=%v: engine path reports cached tokens it did not measure: %s", body.Stream, got)
		}
	}
}

// TestUsageCachedTokensRemotePath checks generation on a remote cluster
// node, which does not report its prefix cache, omits cached_tokens.
func TestUsageCachedTokensRemotePath(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	dir := t.TempDir()
	node := func(name string) *IrohClusterNode {
		n, err := NewIrohClusterNode(ctx, &ModelEngine{metrics: NewRuntimeMetrics(4)}, Config{
			NodeKeyPath:   filepath.Join(dir, name+".key"),
			PeerStatePath: filepath.Join(dir, name+"-peers.json"),
		}, 0)
		if err != nil {
			t.Fatalf("create %s node: %v", name, err)
		}
		t.Cleanup(func() { n.Close() })
		return n
	}
	local, remote := node("local"), node("remote")
	var err error
	for range 3 {
		if err = local.ConnectIroh(ctx, testEndpointAddr(remote)); err == nil {
			break
		}
		time.Sleep(100 * time.Millisecond)
	}
	if err != nil {
		t.Fatalf("connect nodes: %v", err)
	}
	srv := NewTelemetryServer(local.engine, Config{Name: "local model"})
	defer srv.Close()
	srv.SetClusterNode(local)
	enablePrefixCache(t, srv)
	got := postCompletionUsage(t, srv, ChatCompletionRequest{Prompt: "selected peer", MaxTokens: 2, ExecutionNodeID: remote.NodeID()})
	if !strings.Contains(got, remote.NodeID()) {
		t.Fatalf("response did not run on the remote node: %s", got)
	}
	if strings.Contains(got, "prompt_tokens_details") {
		t.Errorf("remote path reports cached tokens it did not measure: %s", got)
	}
}
