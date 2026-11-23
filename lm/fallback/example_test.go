// SPDX-License-Identifier: Apache-2.0

package fallback_test

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"time"

	"github.com/tmc/lib/lm/fallback"
)

func Example() {
	// Primary cloud returns 503 during an outage.
	cloud := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusServiceUnavailable)
	}))
	defer cloud.Close()

	// Local Apple Silicon MLX server serves the 3B edge model.
	edgeSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Model string `json:"model"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"id":     "chatcmpl-edge-1",
			"object": "chat.completion",
			"model":  req.Model,
			"choices": []map[string]any{
				{"index": 0, "message": map[string]string{"role": "assistant", "content": "served locally"}},
			},
		})
	}))
	defer edgeSrv.Close()

	edge, err := fallback.NewHTTPBackend(edgeSrv.URL, "mlx-community/Qwen2.5-3B-Instruct-4bit", edgeSrv.Client())
	if err != nil {
		panic(err)
	}
	proxy, err := fallback.NewProxy(fallback.ProxyConfig{
		CloudEndpoint: cloud.URL,
		CloudClient:   cloud.Client(),
		Edge:          edge,
	})
	if err != nil {
		panic(err)
	}

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions",
		strings.NewReader(`{"model":"gpt-4o","messages":[{"role":"user","content":"hi"}]}`))
	rec := httptest.NewRecorder()
	proxy.ServeHTTP(rec, req)

	var resp struct {
		Model string `json:"model"`
	}
	_ = json.NewDecoder(rec.Body).Decode(&resp)
	fmt.Println(rec.Code, rec.Header().Get(fallback.HeaderServedBy), rec.Header().Get(fallback.HeaderFallbackReason), resp.Model)
	// Output:
	// 200 edge-mlx cloud-503 mlx-community/Qwen2.5-3B-Instruct-4bit
}

func ExampleBreaker() {
	now := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	b, err := fallback.NewBreaker(fallback.BreakerConfig{
		FailureThreshold: 2,
		OpenCooldown:     10 * time.Second,
		Now:              func() time.Time { return now },
	})
	if err != nil {
		panic(err)
	}

	b.RecordFailure(false, 0)
	b.RecordFailure(false, 0)
	probe, state := b.Allow()
	fmt.Println("during cooldown:", probe, state)

	now = now.Add(10 * time.Second)
	probe1, state1 := b.Allow()
	probe2, state2 := b.Allow()
	fmt.Println("after cooldown probe1:", probe1, state1)
	fmt.Println("after cooldown probe2:", probe2, state2)

	b.RecordSuccess(probe1)
	fmt.Println("after probe success:", b.State())
	// Output:
	// during cooldown: false open
	// after cooldown probe1: true half-open
	// after cooldown probe2: false half-open
	// after probe success: closed
}
