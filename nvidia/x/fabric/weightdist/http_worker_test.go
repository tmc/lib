package weightdist

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"
)

func TestHTTPStoreRoundTrip(t *testing.T) {
	now := time.Date(2026, 11, 24, 12, 0, 0, 0, time.UTC)
	mem := NewMemoryStore(func() time.Time { return now })
	srv := httptest.NewServer(NewHTTPHandler(mem, 90*time.Second))
	defer srv.Close()

	client := NewHTTPClient(srv.URL, srv.Client())
	ctx := context.Background()

	id := baseIdentity()
	step := uint64(42)
	srcID, err := client.Publish(ctx, id, "worker-0", WorkerMetadata{
		WorkerRank:   0,
		Status:       StatusReady,
		Accelerator:  "cuda",
		TrainingStep: &step,
		Topology:     map[string]string{"block": "b1", "rack": "r1"},
		Tensors: []TensorDescriptor{
			{Name: "layer.0.weight", Addr: 0x7f0000001234, Size: 1 << 30, DeviceID: 0, DType: "bfloat16", MemType: MemTypeVRAM},
		},
	})
	if err != nil {
		t.Fatalf("HTTP Publish: %v", err)
	}
	if srcID != "e0d1bc7459cb4cde" {
		t.Fatalf("HTTP Publish sourceID = %q, want e0d1bc7459cb4cde", srcID)
	}

	sources, err := client.List(ctx, ListFilter{SourceID: srcID, MinTrainingStep: uint64Ptr(40)})
	if err != nil {
		t.Fatalf("HTTP List: %v", err)
	}
	if len(sources) != 1 || sources[0].WorkerID != "worker-0" {
		t.Fatalf("HTTP List = %+v, want 1 worker-0", sources)
	}

	rec, err := client.Get(ctx, srcID, "worker-0")
	if err != nil {
		t.Fatalf("HTTP Get: %v", err)
	}
	if len(rec.Metadata.Tensors) != 1 || rec.Metadata.Tensors[0].Addr != 0x7f0000001234 {
		t.Fatalf("HTTP Get tensors = %+v", rec.Metadata.Tensors)
	}

	if err := client.UpdateStatus(ctx, srcID, "worker-0", 0, StatusReady, float64Ptr(0.25)); err != nil {
		t.Fatalf("HTTP UpdateStatus: %v", err)
	}

	ok, err := client.DonorLease(ctx, srcID, "owner-1", LeaseAcquire, 30*time.Second)
	if err != nil || !ok {
		t.Fatalf("HTTP DonorLease acquire = (%v, %v), want (true, nil)", ok, err)
	}

	if err := client.RemoveWorker(ctx, srcID, "worker-0"); err != nil {
		t.Fatalf("HTTP RemoveWorker: %v", err)
	}
	if _, err := client.Get(ctx, srcID, "worker-0"); !errors.Is(err, ErrNotFound) {
		t.Fatalf("HTTP Get after remove = %v, want ErrNotFound", err)
	}
}

func TestWorkerManifestHandlerAndLeases(t *testing.T) {
	manifest := WorkerManifest{
		SourceID:    "e0d1bc7459cb4cde",
		WorkerID:    "worker-0",
		WorkerRank:  0,
		Accelerator: "cuda",
		Tensors: []TensorDescriptor{
			{Name: "w0", Addr: 0x1000, Size: 64, DeviceID: 0, DType: "bfloat16", MemType: MemTypeVRAM},
		},
	}
	h := NewWorkerManifestHandler(manifest, 5*time.Second, nil)
	srv := httptest.NewServer(h)
	defer srv.Close()

	// Valid manifest fetch.
	resp, err := srv.Client().Get(srv.URL + "/v1/manifest?source_id=e0d1bc7459cb4cde&worker_id=worker-0")
	if err != nil {
		t.Fatalf("GET manifest: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET manifest status = %d, want 200", resp.StatusCode)
	}
	var got WorkerManifest
	if err := json.NewDecoder(resp.Body).Decode(&got); err != nil {
		t.Fatalf("decode manifest: %v", err)
	}
	if got.SourceID != manifest.SourceID || len(got.Tensors) != 1 {
		t.Fatalf("got manifest = %+v", got)
	}

	// Mismatched source_id returns 404.
	badResp, err := srv.Client().Get(srv.URL + "/v1/manifest?source_id=wrong")
	if err != nil {
		t.Fatalf("GET bad manifest: %v", err)
	}
	badResp.Body.Close()
	if badResp.StatusCode != http.StatusNotFound {
		t.Fatalf("mismatched source_id status = %d, want 404", badResp.StatusCode)
	}

	// Acquire lease, start drain in background, verify new leases rejected while draining, then release.
	lease, err := h.PrepareRead(2 * time.Second)
	if err != nil {
		t.Fatalf("PrepareRead: %v", err)
	}
	if h.ActiveLeases() != 1 {
		t.Fatalf("ActiveLeases = %d, want 1", h.ActiveLeases())
	}

	drainDone := make(chan error, 1)
	go func() {
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		drainDone <- h.Drain(ctx)
	}()

	// Wait briefly for Drain to flip accepting=false (poll GET /v1/manifest without creating leases).
	deadline := time.Now().Add(time.Second)
	for time.Now().Before(deadline) {
		r, err := srv.Client().Get(srv.URL + "/v1/manifest?source_id=e0d1bc7459cb4cde")
		if err == nil {
			r.Body.Close()
			if r.StatusCode == http.StatusServiceUnavailable {
				break
			}
		}
		time.Sleep(5 * time.Millisecond)
	}
	if _, err := h.PrepareRead(time.Second); !errors.Is(err, ErrDraining) {
		t.Fatalf("PrepareRead during drain = %v, want ErrDraining", err)
	}

	if err := h.ReleaseRead(lease.LeaseID); err != nil {
		t.Fatalf("ReleaseRead: %v", err)
	}
	if err := <-drainDone; err != nil {
		t.Fatalf("Drain returned %v, want nil", err)
	}
}

func TestResolveK8sServiceEndpoint(t *testing.T) {
	tests := []struct {
		pattern  string
		rank     uint32
		basePort int
		want     string
		wantErr  bool
	}{
		{"mx-worker.default.svc.cluster.local", 0, 0, "mx-worker.default.svc.cluster.local:6555", false},
		{"mx-worker.default.svc.cluster.local", 3, 6555, "mx-worker.default.svc.cluster.local:6558", false},
		{"mx-rank-{rank}.default.svc", 2, 7000, "mx-rank-2.default.svc:7002", false},
		{"mx-rank-{rank}.default.svc:9000", 2, 7000, "mx-rank-2.default.svc:9000", false},
		{"", 0, 6555, "", true},
	}
	for _, tc := range tests {
		got, err := ResolveK8sServiceEndpoint(tc.pattern, tc.rank, tc.basePort)
		if (err != nil) != tc.wantErr {
			t.Errorf("ResolveK8sServiceEndpoint(%q, %d, %d) err = %v, wantErr=%v", tc.pattern, tc.rank, tc.basePort, err, tc.wantErr)
			continue
		}
		if got != tc.want {
			t.Errorf("ResolveK8sServiceEndpoint(%q, %d, %d) = %q, want %q", tc.pattern, tc.rank, tc.basePort, got, tc.want)
		}
	}
}
