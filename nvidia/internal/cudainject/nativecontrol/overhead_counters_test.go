package nativecontrol_test

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

func TestOverheadCountersAtExit(t *testing.T) {
	_, status, captures := runEnv(t, []string{
		"CUDAPROF_OVERHEAD_COUNTERS=1",
		"CUDAPROF_CAPTURE_RANGE=cudaProfilerApi",
		"CUDAPROF_FLUSH_INTERVAL_MS=2",
	}, "overhead-counters")
	if status.ExitStatus() != 0 {
		t.Fatalf("overhead control exited %v", status)
	}
	path := filepath.Join(filepath.Dir(only(t, captures).path), "overhead-counters.json")
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	type counter struct {
		Count     uint64 `json:"count"`
		ElapsedNS uint64 `json:"elapsed_ns"`
	}
	var got struct {
		Version int                           `json:"version"`
		Calls   map[string]map[string]counter `json:"callbacks"`
		CPU     *uint64                       `json:"flush_thread_cpu_ns"`
		Waits   map[string]counter            `json:"lock_waits"`
	}
	if err := json.Unmarshal(raw, &got); err != nil {
		t.Fatal(err)
	}
	t.Logf("host stub attribution: %s", raw)
	if got.Version != 1 {
		t.Fatalf("version = %d, want 1", got.Version)
	}
	for _, state := range []string{"dormant", "active"} {
		if len(got.Calls[state]) != 7 {
			t.Fatalf("%s has %d callback domains, want 7", state, len(got.Calls[state]))
		}
		for _, domain := range []string{"driver_api", "buffer_requested", "buffer_completed"} {
			if c := got.Calls[state][domain]; c.Count == 0 {
				t.Errorf("%s %s = %+v, want an observed call", state, domain, c)
			}
		}
	}
	if got.Calls["active"]["driver_api"].ElapsedNS == 0 {
		t.Error("active driver callbacks recorded no elapsed time")
	}
	if got.CPU == nil || *got.CPU == 0 {
		t.Errorf("flush worker did not report CPU time: %s", raw)
	}
	for _, lock := range []string{"pending", "journal"} {
		if c := got.Waits[lock]; c.Count == 0 || c.ElapsedNS == 0 {
			t.Errorf("%s contention missing: %+v", lock, c)
		}
	}
}

func TestOverheadCountersDisabledByDefault(t *testing.T) {
	_, status, captures := runEnv(t, []string{"CUDAPROF_OVERHEAD_COUNTERS=0"}, "buffer-pool", "0", "1")
	if status.ExitStatus() != 0 {
		t.Fatalf("control exited %v", status)
	}
	path := filepath.Join(filepath.Dir(only(t, captures).path), "overhead-counters.json")
	if _, err := os.Stat(path); !os.IsNotExist(err) {
		t.Fatalf("stat disabled attribution: %v, want no sidecar", err)
	}
}
