package nativecontrol_test

import (
	"bytes"
	"encoding/json"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

func TestMemoryTimelineHooks(t *testing.T) {
	bin := controlBinary(t, "-DCUPTI_API_VERSION=28")
	dir := t.TempDir()
	cmd := exec.Command(bin, "memory-timeline")
	cmd.Env = append(os.Environ(),
		"CUDAPROF_TRANSPORT="+dir,
		"CUDAPROF_SESSION="+sessionHex,
		"CUDAPROF_MEMORY_TIMELINE=1",
	)
	if b, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("control: %v: %s", err, b)
	}
	paths, err := filepath.Glob(filepath.Join(dir, "process-*", "capture.journal"))
	if err != nil || len(paths) != 1 {
		t.Fatalf("journals: %v %v", paths, err)
	}
	data, err := os.ReadFile(paths[0])
	if err != nil {
		t.Fatal(err)
	}
	records, err := timeline.Decode(map[string][]byte{"native": data}, 1000, 1<<20)
	if err != nil {
		t.Fatal(err)
	}
	if len(records.MemoryTimeline) == 0 {
		t.Fatal("expected memory timeline records, got 0")
	}

	seenAPI := make(map[string]timeline.MemoryEvent)
	var graphCaptureCount int
	for _, ev := range records.MemoryTimeline {
		seenAPI[ev.API] = ev
		if ev.GraphCapture {
			graphCaptureCount++
		}
	}

	wantAPIs := []struct {
		api       string
		op        string
		allocKind string
	}{
		// Sync
		{"cuMemAlloc_v2", "alloc", "sync"},
		{"cuMemFree_v2", "free", "sync"},
		{"cudaMalloc", "alloc", "sync"},
		{"cudaFree", "free", "sync"},
		// VMM
		{"cuMemAddressReserve", "reserve", "vmm"},
		{"cuMemCreate", "alloc", "vmm"},
		{"cuMemMap", "map", "vmm"},
		{"cuMemUnmap", "unmap", "vmm"},
		{"cuMemRelease", "free", "vmm"},
		{"cuMemAddressFree", "unreserve", "vmm"},
		// Async & Pool (driver)
		{"cuMemPoolCreate", "pool_create", "pool"},
		{"cuMemAllocAsync", "alloc", "async"},
		{"cuMemAllocFromPoolAsync", "alloc", "pool"},
		{"cuMemFreeAsync", "free", "async"},
		{"cuMemPoolTrimTo", "pool_trim", "pool"},
		{"cuMemPoolDestroy", "pool_destroy", "pool"},
		// Async & Pool (runtime)
		{"cudaMemPoolCreate", "pool_create", "pool"},
		{"cudaMallocAsync", "alloc", "async"},
		{"cudaMallocFromPoolAsync", "alloc", "pool"},
		{"cudaFreeAsync", "free", "async"},
		{"cudaMemPoolTrimTo", "pool_trim", "pool"},
		{"cudaMemPoolDestroy", "pool_destroy", "pool"},
	}

	for _, want := range wantAPIs {
		ev, ok := seenAPI[want.api]
		if !ok {
			t.Errorf("missing memory timeline event for API %q", want.api)
			continue
		}
		if ev.Op != want.op {
			t.Errorf("API %q: op = %q, want %q", want.api, ev.Op, want.op)
		}
		if ev.AllocKind != want.allocKind {
			t.Errorf("API %q: alloc_kind = %q, want %q", want.api, ev.AllocKind, want.allocKind)
		}
		if !ev.ResultKnown || ev.Result != 0 {
			t.Errorf("API %q: result = %d (known=%t), want 0 (known=true)", want.api, ev.Result, ev.ResultKnown)
		}
	}

	if graphCaptureCount == 0 {
		t.Error("expected at least one allocation tagged with graph_capture=true during stream capture")
	}
	if ev, ok := seenAPI["cuMemAllocFromPoolAsync"]; ok {
		if !ev.GraphCapture || ev.GraphID == 0 {
			t.Errorf("cuMemAllocFromPoolAsync during stream capture: graph_capture=%t graph_id=%d, want true and non-zero", ev.GraphCapture, ev.GraphID)
		}
		if ev.Pool == 0 {
			t.Errorf("cuMemAllocFromPoolAsync: pool = 0, want non-zero")
		}
	}
	if ev, ok := seenAPI["cudaMallocFromPoolAsync"]; ok {
		if ev.Address != 0x700000 || ev.Pool != 0x4444 || ev.Bytes != 10<<20 {
			t.Errorf("cudaMallocFromPoolAsync: address=%#x pool=%#x bytes=%d, want 0x700000 0x4444 10485760", ev.Address, ev.Pool, ev.Bytes)
		}
	}
	if ev, ok := seenAPI["cuMemAlloc_v2"]; ok && ev.GraphCapture {
		t.Errorf("cuMemAlloc_v2 outside stream capture unexpectedly tagged graph_capture=true")
	}

	// Verify capability record.
	decoder := wire.NewDecoder(bytes.NewReader(data), wire.Limits{})
	foundCap := false
	for {
		rec, err := decoder.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			t.Fatal(err)
		}
		if rec.Kind != wire.KindCapability {
			continue
		}
		var capRec struct {
			MemoryTimeline struct {
				Requested        bool   `json:"requested"`
				Enabled          bool   `json:"enabled"`
				DriverCallbacks  uint32 `json:"driver_callbacks"`
				RuntimeCallbacks uint32 `json:"runtime_callbacks"`
			} `json:"memory_timeline"`
		}
		if err := json.Unmarshal(rec.Payload, &capRec); err != nil {
			t.Fatal(err)
		}
		if !capRec.MemoryTimeline.Requested || !capRec.MemoryTimeline.Enabled {
			t.Fatalf("memory_timeline capability = %+v, want requested=true enabled=true", capRec.MemoryTimeline)
		}
		if capRec.MemoryTimeline.DriverCallbacks == 0 || capRec.MemoryTimeline.RuntimeCallbacks == 0 {
			t.Fatalf("memory_timeline callback counts = %+v, want non-zero driver and runtime", capRec.MemoryTimeline)
		}
		foundCap = true
	}
	if !foundCap {
		t.Fatal("missing capability record")
	}
}

func TestMemoryTimelineDormantOff(t *testing.T) {
	bin := controlBinary(t, "-DCUPTI_API_VERSION=28")
	dir := t.TempDir()
	cmd := exec.Command(bin, "memory-timeline")
	cmd.Env = append(os.Environ(),
		"CUDAPROF_TRANSPORT="+dir,
		"CUDAPROF_SESSION="+sessionHex,
	)
	if b, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("control: %v: %s", err, b)
	}
	paths, err := filepath.Glob(filepath.Join(dir, "process-*", "capture.journal"))
	if err != nil || len(paths) != 1 {
		t.Fatalf("journals: %v %v", paths, err)
	}
	data, err := os.ReadFile(paths[0])
	if err != nil {
		t.Fatal(err)
	}
	records, err := timeline.Decode(map[string][]byte{"native": data}, 1000, 1<<20)
	if err != nil {
		t.Fatal(err)
	}
	if len(records.MemoryTimeline) != 0 {
		t.Fatalf("expected 0 memory timeline events when disabled, got %d", len(records.MemoryTimeline))
	}
}
