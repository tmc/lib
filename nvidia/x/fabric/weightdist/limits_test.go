package weightdist

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func TestClampSeconds(t *testing.T) {
	for _, tt := range []struct {
		in   int64
		want time.Duration
	}{
		{-1, 0},
		{0, 0},
		{5, 5 * time.Second},
		{1 << 62, maxLeaseSeconds * time.Second},
	} {
		if got := clampSeconds(tt.in); got != tt.want {
			t.Errorf("clampSeconds(%d) = %v, want %v", tt.in, got, tt.want)
		}
	}
}

func TestPostBodyLimit(t *testing.T) {
	body := `{"worker_id":"` + strings.Repeat("a", maxRequestBody) + `"}`
	mem := NewMemoryStore(time.Now)
	for name, h := range map[string]http.Handler{
		"store":  NewHTTPHandler(mem, 0),
		"worker": NewWorkerManifestHandler(WorkerManifest{}, time.Second, nil),
	} {
		path := "/v1/publish"
		if name == "worker" {
			path = "/v1/leases/prepare"
		}
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, path, strings.NewReader(body)))
		if rec.Code != http.StatusBadRequest {
			t.Errorf("%s: status = %d, want 400", name, rec.Code)
		}
	}
}

func TestPrepareReadLeaseCap(t *testing.T) {
	h := NewWorkerManifestHandler(WorkerManifest{}, time.Hour, nil)
	for i := 0; i < maxActiveLeases; i++ {
		if _, err := h.PrepareRead(0); err != nil {
			t.Fatalf("PrepareRead %d: %v", i, err)
		}
	}
	if _, err := h.PrepareRead(0); err == nil {
		t.Fatal("PrepareRead past cap succeeded")
	}
}
