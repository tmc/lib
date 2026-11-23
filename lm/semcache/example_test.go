// SPDX-License-Identifier: Apache-2.0

package semcache_test

import (
	"context"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"

	"github.com/tmc/lib/lm/semcache"
)

func Example() {
	cache, _ := semcache.NewCache(semcache.Config{MaxEntries: 128})

	upstreamCalls := 0
	upstream := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		upstreamCalls++
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"id":"chatcmpl-1","object":"chat.completion","model":"gpt-4o","choices":[{"index":0,"message":{"role":"assistant","content":"Paris"},"finish_reason":"stop"}]}`)
	})

	embedder := semcache.EmbedderFunc(func(ctx context.Context, text string) ([]float32, error) {
		if strings.Contains(text, "capital city") {
			return []float32{0.992, float32(math.Sqrt(1 - 0.992*0.992))}, nil
		}
		return []float32{1, 0}, nil
	})

	gw, _ := semcache.NewGateway(upstream, embedder, cache, semcache.GatewayOptions{})

	send := func(prompt string) string {
		body := fmt.Sprintf(`{"model":"gpt-4o","messages":[{"role":"user","content":%q}]}`, prompt)
		rec := httptest.NewRecorder()
		gw.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body)))
		return rec.Header().Get("X-SemCache")
	}

	first := send("What is the capital of France?")
	second := send("What is the capital city of France?")
	fmt.Printf("first=%s second=%s upstream_calls=%d\n", first, second, upstreamCalls)
	// Output:
	// first=MISS second=HIT upstream_calls=1
}

func ExampleCosineSimilarity() {
	a := []float32{1, 0, 0, 0}
	b := []float32{49, 9, 3, 3} // 49/50 = 0.98 exactly
	c := []float32{0, 1, 0, 0}

	simAB, _ := semcache.CosineSimilarity(a, b)
	simAC, _ := semcache.CosineSimilarity(a, c)
	fmt.Printf("sim(a,b)=%.2f sim(a,c)=%.2f\n", simAB, simAC)
	// Output:
	// sim(a,b)=0.98 sim(a,c)=0.00
}
