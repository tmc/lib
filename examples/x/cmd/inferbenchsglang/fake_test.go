package main

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// fakeSGLang serves /generate the way SGLang 0.5.18 streams it by default:
// cumulative output_ids and logprob lists in each "data:" event, then
// "data: [DONE]". It generates token i of a request as 1000+i+len(input).
type fakeSGLang struct {
	perChunk  int           // tokens per event
	itl       time.Duration // delay between events
	headDelay time.Duration // delay before the response headers
	// short stops the stream that many tokens early; trimPrompt reports
	// that many fewer prompt tokens than were sent.
	short, trimPrompt int
	// barrier, if positive, holds every response until that many
	// requests have arrived, then lets all through: a client with that
	// many in flight reaches it deterministically, with no sleep. It
	// opens once, so a test using it must send no request before the
	// ones it gates, and never fewer than barrier of them.
	barrier  int
	mu       sync.Mutex
	arrived  int
	open     chan struct{}
	inflight atomic.Int64
	peak     atomic.Int64
}

func (f *fakeSGLang) serve(t *testing.T) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(f.ServeHTTP))
	t.Cleanup(srv.Close)
	return srv
}

func (f *fakeSGLang) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	switch r.URL.Path {
	case "/health_generate":
		return
	case "/generate":
	default:
		http.NotFound(w, r)
		return
	}
	var req generateRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	n := f.inflight.Add(1)
	defer f.inflight.Add(-1)
	for {
		p := f.peak.Load()
		if n <= p || f.peak.CompareAndSwap(p, n) {
			break
		}
	}
	if f.barrier > 0 {
		f.mu.Lock()
		if f.open == nil {
			f.open = make(chan struct{})
		}
		f.arrived++
		if f.arrived == f.barrier {
			close(f.open)
		}
		open := f.open
		f.mu.Unlock()
		select {
		case <-open:
		case <-r.Context().Done():
			return
		}
	}
	time.Sleep(f.headDelay)
	w.Header().Set("Content-Type", "text/event-stream")
	w.WriteHeader(http.StatusOK)
	per := max(f.perChunk, 1)
	var ids []int
	var lps []any
	var top []any
	total := req.SamplingParams.MaxNewTokens - f.short
	for len(ids) < total {
		time.Sleep(f.itl)
		for k := 0; k < per && len(ids) < total; k++ {
			id := 1000 + len(ids) + len(req.InputIDs)
			ids = append(ids, id)
			lps = append(lps, []any{-0.5, id, nil})
			top = append(top, []any{[]any{-0.5, id, nil}, []any{-1.5, id + 1, nil}})
		}
		meta := map[string]any{
			"prompt_tokens":     len(req.InputIDs) - f.trimPrompt,
			"completion_tokens": len(ids),
			"cached_tokens":     0,
			"finish_reason":     nil,
		}
		if len(ids) == total {
			meta["finish_reason"] = map[string]any{"type": "length", "length": total}
		}
		if req.ReturnLogprob {
			meta["output_token_logprobs"] = lps
			if req.TopLogprobsNum > 0 {
				meta["output_top_logprobs"] = top
			}
		}
		b, _ := json.Marshal(map[string]any{"text": nil, "output_ids": ids, "meta_info": meta})
		fmt.Fprintf(w, "data: %s\n\n", b)
		w.(http.Flusher).Flush()
	}
	fmt.Fprint(w, "data: [DONE]\n\n")
}
