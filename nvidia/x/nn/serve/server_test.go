package serve_test

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync"
	"testing"

	nnserve "github.com/tmc/lib/nvidia/x/nn/serve"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

type mockEngine struct{}

func (m *mockEngine) Generate(ctx context.Context, req nnserve.ChatCompletionRequest, tokenChan chan<- string) error {
	tokenChan <- "Hello"
	tokenChan <- " world"
	tokenChan <- "!"
	return nil
}

func TestServerModels(t *testing.T) {
	srv := nnserve.New(&mockEngine{}, "llama-3.2-1b")
	req := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	w := httptest.NewRecorder()

	srv.Handler().ServeHTTP(w, req)

	if w.Code != http.StatusOK {
		t.Fatalf("expected 200 OK, got %d", w.Code)
	}

	var resp map[string]any
	if err := json.Unmarshal(w.Body.Bytes(), &resp); err != nil {
		t.Fatalf("unmarshal models resp: %v", err)
	}
}

func TestServerNonStreaming(t *testing.T) {
	srv := nnserve.New(&mockEngine{}, "llama-3.2-1b")
	payload := `{"model":"llama-3.2-1b","messages":[{"role":"user","content":"Hi"}],"stream":false}`
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString(payload))
	w := httptest.NewRecorder()

	srv.Handler().ServeHTTP(w, req)

	if w.Code != http.StatusOK {
		t.Fatalf("expected 200 OK, got %d (body: %s)", w.Code, w.Body.String())
	}

	var resp nnserve.ChatCompletionResponse
	if err := json.Unmarshal(w.Body.Bytes(), &resp); err != nil {
		t.Fatalf("unmarshal completion resp: %v", err)
	}

	if len(resp.Choices) != 1 || resp.Choices[0].Message.Content != "Hello world!" {
		t.Errorf("unexpected content: %+v", resp)
	}
}

func TestServerStreamingSSE(t *testing.T) {
	srv := nnserve.New(&mockEngine{}, "llama-3.2-1b")
	payload := `{"model":"llama-3.2-1b","messages":[{"role":"user","content":"Hi"}],"stream":true}`
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString(payload))
	w := httptest.NewRecorder()

	srv.Handler().ServeHTTP(w, req)

	if w.Code != http.StatusOK {
		t.Fatalf("expected 200 OK, got %d", w.Code)
	}

	body := w.Body.String()
	if !strings.Contains(body, "data: ") || !strings.Contains(body, "[DONE]") {
		t.Errorf("expected SSE streaming chunks in body:\n%s", body)
	}
}

func TestServerConcurrentCompletionIDs(t *testing.T) {
	handlers := [2]http.Handler{
		nnserve.New(&mockEngine{}, "test").Handler(),
		nnserve.New(&mockEngine{}, "test").Handler(),
	}
	const requests = 128
	var wg sync.WaitGroup
	start := make(chan struct{})
	ids := make([]string, requests)
	for i := range requests {
		wg.Go(func() {
			<-start
			stream := i%2 == 0
			payload := fmt.Sprintf(`{"messages":[{"role":"user","content":"Hi"}],"stream":%t}`, stream)
			req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(payload))
			w := httptest.NewRecorder()
			handlers[(i/2)%len(handlers)].ServeHTTP(w, req)
			if w.Code != http.StatusOK {
				t.Errorf("request %d: HTTP %d: %s", i, w.Code, w.Body)
				return
			}
			if !stream {
				var resp nnserve.ChatCompletionResponse
				if err := json.Unmarshal(w.Body.Bytes(), &resp); err != nil {
					t.Errorf("request %d: %v", i, err)
					return
				}
				ids[i] = resp.ID
				return
			}
			var chunks int
			for line := range strings.SplitSeq(w.Body.String(), "\n") {
				data, ok := strings.CutPrefix(line, "data: ")
				if !ok || data == "[DONE]" {
					continue
				}
				var chunk nnserve.ChatCompletionChunk
				if err := json.Unmarshal([]byte(data), &chunk); err != nil {
					t.Errorf("request %d: %v", i, err)
					return
				}
				if chunks > 0 && chunk.ID != ids[i] {
					t.Errorf("request %d: stream ID changed from %q to %q", i, ids[i], chunk.ID)
				}
				ids[i] = chunk.ID
				chunks++
			}
			if chunks != 4 {
				t.Errorf("request %d: got %d chunks, want 4", i, chunks)
			}
		})
	}
	close(start)
	wg.Wait()

	seen := make(map[uint64]bool, requests)
	for i, id := range ids {
		suffix, hasPrefix := strings.CutPrefix(id, "chatcmpl-")
		_, sequence, hasSequence := strings.Cut(suffix, "-")
		n, err := strconv.ParseUint(sequence, 10, 64)
		if !hasPrefix || !hasSequence || err != nil || n == 0 || seen[n] {
			t.Errorf("request %d: invalid or duplicate completion ID %q", i, id)
		}
		seen[n] = true
	}
}

func TestServerMetrics(t *testing.T) {
	srv := nnserve.New(&mockEngine{}, "llama-3.2-1b")
	req := httptest.NewRequest(http.MethodGet, "/metrics", nil)
	w := httptest.NewRecorder()

	srv.Handler().ServeHTTP(w, req)

	if w.Code != http.StatusOK {
		t.Fatalf("expected 200 OK, got %d", w.Code)
	}

	if !strings.Contains(w.Body.String(), "gpu_requests_total") {
		t.Errorf("expected gpu_requests_total in metrics output:\n%s", w.Body.String())
	}
}

func TestServerPerfettoTrace(t *testing.T) {
	srv := nnserve.New(&mockEngine{}, "llama-3.2-1b")
	fr := cudaprof.NewFlightRecorder(cudaprof.WithWindowSize(10))
	_ = fr.Start()
	fr.Record(cudaprof.SampleRecord{
		KernelName:  "LinearGEMV",
		TimestampNs: 1000000,
		Values: cudaprof.SampleValues{
			Samples: 100,
		},
	})
	srv.SetFlightRecorder(fr)

	req := httptest.NewRequest(http.MethodGet, "/debug/trace.pftrace", nil)
	w := httptest.NewRecorder()

	srv.Handler().ServeHTTP(w, req)

	if w.Code != http.StatusOK {
		t.Fatalf("expected 200 OK, got %d", w.Code)
	}
	if w.Header().Get("Content-Type") != "application/octet-stream" {
		t.Errorf("unexpected content type: %s", w.Header().Get("Content-Type"))
	}
	if w.Body.Len() == 0 {
		t.Fatal("expected non-empty trace body")
	}
}
