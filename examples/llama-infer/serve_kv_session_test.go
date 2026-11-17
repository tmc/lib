//go:build !tpu

package main

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	cudakv "github.com/tmc/lib/nvidia/x/nn/kv"
)

func TestKVSessionDecode(t *testing.T) {
	tests := []struct {
		name    string
		body    string
		want    *KVSession
		wantErr bool
	}{
		{"absent", `{"prompt":"x"}`, nil, false},
		{"branch", `{"kv_session":{"session_id":"a","version":2}}`, &KVSession{SessionID: "a", Version: 2}, false},
		{"end", `{"kv_session":{"session_id":"a","version":3,"end":true}}`, &KVSession{SessionID: "a", Version: 3, End: true}, false},
		{"no id", `{"kv_session":{"version":1}}`, &KVSession{Version: 1}, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var req ChatCompletionRequest
			if err := json.Unmarshal([]byte(tt.body), &req); err != nil {
				t.Fatal(err)
			}
			if (req.KVSession == nil) != (tt.want == nil) || req.KVSession != nil && *req.KVSession != *tt.want {
				t.Fatalf("KVSession = %+v, want %+v", req.KVSession, tt.want)
			}
			if err := req.KVSession.validate(); (err != nil) != tt.wantErr {
				t.Fatalf("validate() = %v, want error %v", err, tt.wantErr)
			}
		})
	}
}

// TestServePrefixKVSession checks that the request's branch reaches the
// prefix cache's counts, and that only a request marked End releases them.
func TestServePrefixKVSession(t *testing.T) {
	state := newServePrefixCacheState(64, 4096)
	tokens := make([]int32, 2*servePrefixBlockTokens+1)
	for i := range tokens {
		tokens[i] = int32(i + 1)
	}
	h := cudakv.HashPrefixBlocks(tokens, servePrefixBlockTokens)
	refs := func() [2]int { return [2]int{state.cache.BranchRefs(h[0]), state.cache.BranchRefs(h[1])} }

	state.attachBranch(context.Background(), tokens)
	if got := refs(); got != [2]int{} {
		t.Fatalf("refs without kv_session = %v, want none", got)
	}
	a := withKVSession(context.Background(), &KVSession{SessionID: "a"})
	state.attachBranch(a, tokens)
	b := withKVSession(context.Background(), &KVSession{SessionID: "b"})
	state.attachBranch(b, tokens[:servePrefixBlockTokens])
	if got := refs(); got != [2]int{2, 1} {
		t.Fatalf("refs after branches a and b = %v, want [2 1]", got)
	}
	state.endBranch(a)
	if got := refs(); got != [2]int{2, 1} {
		t.Fatalf("refs after a request without end = %v, want [2 1]", got)
	}
	state.endBranch(withKVSession(context.Background(), &KVSession{SessionID: "a", End: true}))
	if got := refs(); got != [2]int{1, 0} {
		t.Fatalf("refs after a ends = %v, want [1 0]", got)
	}
}

// TestServePrefixEvictionOrder checks that each order name reaches the
// cache: with two slots, a block a live branch references survives a
// store that must evict, ahead of an older-used unreferenced block, only
// under the branch-aware orders.
func TestServePrefixEvictionOrder(t *testing.T) {
	tests := []struct {
		name     string
		wantKept bool
		wantErr  bool
	}{
		{"", false, false},
		{"lru", false, false},
		{"branch-lru", true, false},
		{"predicted-return", true, false},
		{"mru", false, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			state := newServePrefixCacheState(2, 4096)
			err := state.setEvictionOrder(tt.name)
			if (err != nil) != tt.wantErr {
				t.Fatalf("setEvictionOrder(%q) = %v, want error %v", tt.name, err, tt.wantErr)
			}
			if err != nil {
				return
			}
			block := func(seed int32) []int32 { return makeServePrefixTokens(servePrefixBlockTokens, seed) }
			paused, idle, next := block(1000), block(2000), block(3000)
			ctx := withKVSession(context.Background(), &KVSession{SessionID: "paused"})
			state.attachBranch(ctx, paused)
			state.storeBlocks(paused, len(paused))
			state.storeBlocks(idle, len(idle))
			state.storeBlocks(next, len(next))
			_, kept := state.cache.LookupBlock(cudakv.HashPrefixBlocks(paused, servePrefixBlockTokens)[0])
			if kept != tt.wantKept {
				t.Errorf("referenced block kept = %v, want %v", kept, tt.wantKept)
			}
		})
	}
}

// sessionBackend records the kv_session each prefill request's context
// carries.
type sessionBackend struct {
	scriptBackend
	mu   sync.Mutex
	seen []*KVSession
}

func (b *sessionBackend) PrefillBatch(requests []continuousbatch.PrefillRequest) []continuousbatch.Result {
	b.mu.Lock()
	for _, r := range requests {
		var k *KVSession
		if v, ok := kvSessionFrom(r.Context); ok {
			k = &v
		}
		b.seen = append(b.seen, k)
	}
	b.mu.Unlock()
	return b.scriptBackend.PrefillBatch(requests)
}

// TestKVSessionReachesBackend checks that the handler passes a request's
// kv_session to the serving backend in the request context, and refuses
// one without a session id.
func TestKVSessionReachesBackend(t *testing.T) {
	tests := []struct {
		name     string
		path     string
		body     string
		wantCode int
		want     *KVSession
	}{
		{"absent", "/v1/completions", `{"prompt":"p","max_tokens":2}`, 200, nil},
		{"completions", "/v1/completions", `{"prompt":"p","max_tokens":2,"kv_session":{"session_id":"a","version":1}}`, 200, &KVSession{SessionID: "a", Version: 1}},
		{"chat end", "/v1/chat/completions", `{"messages":[{"role":"user","content":"p"}],"max_tokens":2,"kv_session":{"session_id":"b","end":true}}`, 200, &KVSession{SessionID: "b", End: true}},
		{"no id", "/v1/completions", `{"prompt":"p","max_tokens":2,"kv_session":{"version":1}}`, 400, nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			backend := &sessionBackend{scriptBackend: scriptBackend{text: "ab"}}
			srv := NewTelemetryServer(&ModelEngine{}, Config{Name: "test"})
			sched, err := continuousbatch.New(backend, continuousbatch.Config{MaxActive: 1, MaxQueue: 1, MaxBatch: 1, TokenBuffer: 16})
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = sched.Close() })
			srv.continuous, srv.continuousEngine = sched, backend
			w := httptest.NewRecorder()
			srv.ServeHTTP(w, httptest.NewRequest(http.MethodPost, tt.path, strings.NewReader(tt.body)))
			if w.Code != tt.wantCode {
				t.Fatalf("status %d, want %d: %s", w.Code, tt.wantCode, w.Body)
			}
			backend.mu.Lock()
			defer backend.mu.Unlock()
			if tt.wantCode != 200 {
				if len(backend.seen) != 0 {
					t.Fatalf("refused request reached the backend: %v", backend.seen)
				}
				return
			}
			if len(backend.seen) != 1 {
				t.Fatalf("backend saw %d prefills, want 1", len(backend.seen))
			}
			if got := backend.seen[0]; (got == nil) != (tt.want == nil) || got != nil && *got != *tt.want {
				t.Fatalf("backend saw kv_session %+v, want %+v", got, tt.want)
			}
		})
	}
}

// endingBackend refuses every prefill and counts branches in a prefix
// cache, as the CUDA backend does.
type endingBackend struct {
	scriptBackend
	state *servePrefixCacheState
}

func (b *endingBackend) PrefillBatch(requests []continuousbatch.PrefillRequest) []continuousbatch.Result {
	results := make([]continuousbatch.Result, len(requests))
	for i := range results {
		results[i].Err = errors.New("prompt does not fit")
	}
	return results
}

func (b *endingBackend) endKVSession(ctx context.Context) { b.state.endBranch(ctx) }

// TestKVSessionEndOnRejectedRequest checks that a branch's last request
// releases the branch's counts when the backend or the scheduler refuses
// it, so that its prompt never reaches the serving loop.
func TestKVSessionEndOnRejectedRequest(t *testing.T) {
	for _, closed := range []bool{false, true} {
		name := "backend refuses"
		if closed {
			name = "scheduler refuses"
		}
		t.Run(name, func(t *testing.T) {
			backend := &endingBackend{scriptBackend: scriptBackend{text: "ab"}, state: newServePrefixCacheState(64, 4096)}
			tokens := makeServePrefixTokens(2*servePrefixBlockTokens, 900)
			h := cudakv.HashPrefixBlocks(tokens, servePrefixBlockTokens)
			backend.state.attachBranch(withKVSession(context.Background(), &KVSession{SessionID: "a"}), tokens)
			if got := backend.state.cache.BranchRefs(h[0]); got != 1 {
				t.Fatalf("refs after an earlier request of branch a = %d, want 1", got)
			}
			srv := NewTelemetryServer(&ModelEngine{}, Config{Name: "test"})
			sched, err := continuousbatch.New(backend, continuousbatch.Config{MaxActive: 1, MaxQueue: 1, MaxBatch: 1, TokenBuffer: 16})
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = sched.Close() })
			if closed {
				_ = sched.Close()
			}
			srv.continuous, srv.continuousEngine = sched, backend
			w := httptest.NewRecorder()
			body := `{"prompt":"p","max_tokens":2,"kv_session":{"session_id":"a","end":true}}`
			srv.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/completions", strings.NewReader(body)))
			if w.Code == http.StatusOK {
				t.Fatalf("status %d, want a refusal: %s", w.Code, w.Body)
			}
			if got := backend.state.cache.BranchRefs(h[0]); got != 0 {
				t.Errorf("refs after a's refused last request = %d, want 0", got)
			}
		})
	}
}
