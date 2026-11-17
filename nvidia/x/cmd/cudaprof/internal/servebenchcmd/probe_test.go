package servebenchcmd

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestProbeSchedulingMetadata(t *testing.T) {
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/runtime/scheduling" {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"serve_burst_prefill_tokens":4096,"admission_policy":{"burst_coalesce_ms":2}}`))
	}))
	defer s.Close()
	got := probe(s.Client(), s.URL)
	var settings struct {
		Tokens int `json:"serve_burst_prefill_tokens"`
	}
	if err := json.Unmarshal(got["/api/runtime/scheduling"], &settings); err != nil {
		t.Fatal(err)
	}
	if settings.Tokens != 4096 {
		t.Fatalf("budget %d, want4096", settings.Tokens)
	}
}
