package nativecontrol_test

import (
	"strconv"
	"strings"
	"testing"
)

// bufferPool is the producer's account of its activity buffer pool.
type bufferPool struct {
	Buffers     uint64 `json:"buffers"`
	BufferBytes uint64 `json:"buffer_bytes"`
	Granted     uint64 `json:"granted"`
	Exhausted   uint64 `json:"exhausted"`
	HighWater   uint64 `json:"high_water"`
	Touched     uint64 `json:"touched"`
}

const bufferBytes = 4 << 20

// TestBufferPoolExhaustionIsCounted holds more buffers than a pool of four
// has, as CUPTI does when its contexts fill buffers faster than they are
// completed, and offers kernels while they are held. Every request the pool
// refuses must be counted, in the finalized record and in the last window,
// and the pool must serve again once the buffers come back.
func TestBufferPoolExhaustionIsCounted(t *testing.T) {
	const hold, kernels = 7, 100
	result, status, captures := runEnv(t, []string{"CUDAPROF_BUFFER_POOL=4", "CUDAPROF_WINDOW_MS=5"}, "buffer-pool", "7", "100")
	if status.ExitStatus() != 0 {
		t.Fatalf("harness exited %v", status)
	}
	// Three of the seven holds and the one offer made while all four were
	// held.
	if result.PoolExhausted != hold-4+1 || result.Offered != kernels {
		t.Fatalf("harness saw %d refusals and placed %d kernels, want %d and %d", result.PoolExhausted, result.Offered, hold-4+1, kernels)
	}
	c := only(t, captures)
	if c.finalized == nil || c.finalized.BufferPool == nil {
		t.Fatal("finalized record carries no buffer_pool")
	}
	want := bufferPool{Buffers: 4, BufferBytes: bufferBytes, Granted: 5, Exhausted: result.PoolExhausted, HighWater: 4, Touched: 4}
	if got := *c.finalized.BufferPool; got != want {
		t.Errorf("buffer_pool = %+v, want %+v", got, want)
	}
	if c.capability.BufferCount != 4 || c.capability.BufferBytes != bufferBytes {
		t.Errorf("capability buffer_count %d buffer_bytes %d, want 4 and %d", c.capability.BufferCount, c.capability.BufferBytes, bufferBytes)
	}
	if len(c.windows) == 0 {
		t.Fatal("no windows")
	}
	if w := c.windows[len(c.windows)-1]; w.BuffersExhausted != want.Exhausted || w.BuffersHighWater != want.HighWater {
		t.Errorf("final window counts %d exhausted at a high water of %d, want %d and %d", w.BuffersExhausted, w.BuffersHighWater, want.Exhausted, want.HighWater)
	}
	if c.finalized.State != "collected" {
		t.Errorf("state = %q, want collected", c.finalized.State)
	}
}

// TestBufferPoolIsReused offers kernels a buffer at a time, as a target whose
// buffers are completed before the next fills. The pool hands out its lowest
// free buffer, so every request reuses the first one: one buffer is ever
// resident however many are granted.
func TestBufferPoolIsReused(t *testing.T) {
	result, status, captures := run(t, "buffer-pool", "0", "60000")
	if status.ExitStatus() != 0 || result.Offered != 120000 {
		t.Fatalf("harness exited %v having placed %d kernels, want 0 and 120000", status, result.Offered)
	}
	c := only(t, captures)
	if c.finalized == nil || c.finalized.BufferPool == nil {
		t.Fatal("finalized record carries no buffer_pool")
	}
	p := *c.finalized.BufferPool
	if p.Buffers != 64 || p.BufferBytes != bufferBytes || p.Granted < 4 || p.Exhausted != 0 || p.HighWater != 1 || p.Touched != 1 {
		t.Errorf("buffer_pool = %+v, want 64 buffers of %d, at least 4 granted, none exhausted, and one held and touched", p, bufferBytes)
	}
}

// TestBufferPoolSetting checks CUDAPROF_BUFFER_POOL: a count in range is the
// pool, and one outside it runs the default and says so.
func TestBufferPoolSetting(t *testing.T) {
	for _, tt := range []struct {
		value   string
		want    uint64
		refused bool
	}{
		{"1", 1, false},
		{"256", 256, false},
		{"0", 64, true},
		{"257", 64, true},
		{"many", 64, true},
	} {
		t.Run(tt.value, func(t *testing.T) {
			_, status, captures := runEnv(t, []string{"CUDAPROF_BUFFER_POOL=" + tt.value}, "buffer-pool", "0", "10")
			if status.ExitStatus() != 0 {
				t.Fatalf("harness exited %v", status)
			}
			c := only(t, captures)
			if c.finalized == nil || c.finalized.State != "collected" {
				t.Fatalf("finalized record %+v, want state collected", c.finalized)
			}
			if c.capability.BufferCount != tt.want {
				t.Errorf("capability buffer_count = %d, want %d", c.capability.BufferCount, tt.want)
			}
			named := false
			for _, f := range c.failures {
				named = named || strings.Contains(f, "CUDAPROF_BUFFER_POOL")
			}
			if named != tt.refused {
				t.Errorf("failures %q, want one naming CUDAPROF_BUFFER_POOL: %v", c.failures, tt.refused)
			}
		})
	}
}

func TestPendingRecordsSetting(t *testing.T) {
	for _, tt := range []struct {
		value string
		want  int
	}{
		{"32", 32},
		{"16384", 16384},
		{"16385", 16384},
	} {
		t.Run(tt.value, func(t *testing.T) {
			_, status, captures := runEnv(t, []string{"CUDAPROF_PENDING_RECORDS=" + tt.value}, "buffer-pool", "0", "10")
			if status.ExitStatus() != 0 {
				t.Fatalf("harness exited %v", status)
			}
			c := only(t, captures)
			if c.capability.QueueCapacity != tt.want {
				t.Errorf("queue_capacity = %d, want %d", c.capability.QueueCapacity, tt.want)
			}
		})
	}
}

func TestPreallocatedPendingRing(t *testing.T) {
	for _, tt := range []struct {
		name         string
		override     string
		openRange    int
		wantCapacity int
		wantRecords  uint64
	}{
		{"dormant", "", 0, 16384, 0},
		{"default", "", 1, 16384, 32},
		{"override", "4096", 1, 4096, 32},
	} {
		t.Run(tt.name, func(t *testing.T) {
			env := []string{
				"CUDAPROF_CAPTURE_RANGE=cudaProfilerApi",
				"CUDAPROF_FLUSH_INTERVAL_MS=1",
				"CUDAPROF_WINDOW_MS=5",
				"CUDAPROF_PENDING_RECORDS=" + tt.override,
			}
			result, status, captures := runEnv(t, env, "preallocated-pending-ring", strconv.Itoa(tt.wantCapacity), strconv.Itoa(tt.openRange))
			if status.ExitStatus() != 0 || result.Offered != tt.wantRecords {
				t.Fatalf("harness exited %v with %d records offered, want exit 0 and %d records", status, result.Offered, tt.wantRecords)
			}
			c := only(t, captures)
			if got := c.capability.QueueCapacity; got != tt.wantCapacity {
				t.Errorf("queue_capacity = %d, want %d", got, tt.wantCapacity)
			}
			if c.finalized == nil {
				t.Fatal("no finalized record")
			}
			if c.finalized.ByKind["window"].Retained == 0 {
				t.Error("finalization did not retain a window")
			}
			k := c.finalized.ByKind["activity"]
			if c.finalized.Dropped != 0 || k.Retained != tt.wantRecords {
				t.Errorf("finalized with %d drops and %d retained activity records, want 0 drops and %d records", c.finalized.Dropped, k.Retained, tt.wantRecords)
			}
		})
	}
}
