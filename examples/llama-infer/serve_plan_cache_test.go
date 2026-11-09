//go:build !tpu

package main

import (
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"
)

func TestServeRowsBuckets(t *testing.T) {
	tests := []struct {
		n    int
		want int
	}{
		{n: 1, want: 1},
		{n: 2, want: 2},
		{n: 3, want: 4},
		{n: 4, want: 4},
		{n: 5, want: 8},
		{n: 15, want: 16},
		{n: 17, want: 24},
		{n: 25, want: 32},
		{n: 33, want: 48},
		{n: 49, want: 64},
		{n: 64, want: 64},
		{n: 65, want: 68},
		{n: 68, want: 68},
		{n: 69, want: 72},
		{n: 72, want: 72},
		{n: 73, want: 80},
		{n: 80, want: 80},
		{n: 81, want: 96},
		{n: 96, want: 96},
		{n: 97, want: 128},
		{n: 128, want: 128},
		{n: 384, want: 384},
		{n: 512, want: 512},
	}
	for _, tt := range tests {
		if got := serveRows(tt.n); got != tt.want {
			t.Errorf("serveRows(%d) = %d, want %d", tt.n, got, tt.want)
		}
	}

	wantOutputWidths := []int{1, 2, 4, 8, 16, 24, 32, 48, 64, 68, 72, 80, 96, 128}
	gotOutputWidths := serveWidths(128)
	if !slices.Equal(gotOutputWidths, wantOutputWidths) {
		t.Errorf("serveWidths(128) = %v, want %v", gotOutputWidths, wantOutputWidths)
	}
}

func TestServeTuneCacheRoundTrip(t *testing.T) {
	dir := t.TempDir()
	key := serveTuneCacheKey{
		DeviceName:     "NVIDIA L4",
		DriverVersion:  12080,
		CUDAVersion:    12080,
		Dtype:          "fp8",
		M:              68,
		N:              128256,
		K:              2048,
		WorkspaceBytes: 32 << 20,
	}
	if _, ok := loadServeTuneCache(dir, key); ok {
		t.Fatal("expected cache miss before save")
	}
	want := serveTuneCacheEntry{
		Key:           key,
		AlgoData:      [8]uint64{11, 22, 33, 44, 55, 66, 77, 88},
		WorkspaceSize: 4096,
		DurationNs:    123456,
	}
	if err := saveServeTuneCache(dir, want); err != nil {
		t.Fatalf("saveServeTuneCache: %v", err)
	}
	got, ok := loadServeTuneCache(dir, key)
	if !ok {
		t.Fatal("expected cache hit after save")
	}
	if got != want {
		t.Errorf("loadServeTuneCache = %+v, want %+v", got, want)
	}

	// Changing any key field must miss the cache.
	otherKeys := []serveTuneCacheKey{
		{DeviceName: "NVIDIA GB10", DriverVersion: 12080, CUDAVersion: 12080, Dtype: "fp8", M: 68, N: 128256, K: 2048, WorkspaceBytes: 32 << 20},
		{DeviceName: "NVIDIA L4", DriverVersion: 12090, CUDAVersion: 12080, Dtype: "fp8", M: 68, N: 128256, K: 2048, WorkspaceBytes: 32 << 20},
		{DeviceName: "NVIDIA L4", DriverVersion: 12080, CUDAVersion: 12090, Dtype: "fp8", M: 68, N: 128256, K: 2048, WorkspaceBytes: 32 << 20},
		{DeviceName: "NVIDIA L4", DriverVersion: 12080, CUDAVersion: 12080, Dtype: "bf16", M: 68, N: 128256, K: 2048, WorkspaceBytes: 32 << 20},
		{DeviceName: "NVIDIA L4", DriverVersion: 12080, CUDAVersion: 12080, Dtype: "fp8", M: 72, N: 128256, K: 2048, WorkspaceBytes: 32 << 20},
		{DeviceName: "NVIDIA L4", DriverVersion: 12080, CUDAVersion: 12080, Dtype: "fp8", M: 68, N: 4096, K: 2048, WorkspaceBytes: 32 << 20},
		{DeviceName: "NVIDIA L4", DriverVersion: 12080, CUDAVersion: 12080, Dtype: "fp8", M: 68, N: 128256, K: 4096, WorkspaceBytes: 32 << 20},
		{DeviceName: "NVIDIA L4", DriverVersion: 12080, CUDAVersion: 12080, Dtype: "fp8", M: 68, N: 128256, K: 2048, WorkspaceBytes: 16 << 20},
	}
	for i, k := range otherKeys {
		if _, ok := loadServeTuneCache(dir, k); ok {
			t.Errorf("otherKeys[%d] unexpectedly hit cache", i)
		}
	}

	// Corrupted cache file must return ok == false.
	path, err := serveTuneCachePath(dir, key)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte("{corrupt"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, ok := loadServeTuneCache(dir, key); ok {
		t.Error("expected cache miss on corrupted JSON")
	}

	// Oversized WorkspaceSize in cache entry must be rejected.
	badWS := want
	badWS.WorkspaceSize = uint(key.WorkspaceBytes) + 1024
	if err := saveServeTuneCache(dir, badWS); err != nil {
		t.Fatal(err)
	}
	if _, ok := loadServeTuneCache(dir, key); ok {
		t.Error("expected cache miss when entry WorkspaceSize exceeds key WorkspaceBytes")
	}

	// The default cache path is independent of the removed environment knob.
	base, err := os.UserCacheDir()
	if err == nil && base != "" {
		if got := serveTuneCacheDir(); got != filepath.Join(base, "llama-infer", "cublaslt-tune") {
			t.Fatalf("default tune cache directory %q", got)
		}
	}

}

func TestServePlanMonotonicViolations(t *testing.T) {
	widths := []int{1, 2, 4, 8, 16}
	monotonic := map[int]time.Duration{
		1:  10 * time.Microsecond,
		2:  11 * time.Microsecond,
		4:  12 * time.Microsecond,
		8:  15 * time.Microsecond,
		16: 20 * time.Microsecond,
	}
	if got := servePlanMonotonicViolations("qkv", widths, monotonic); len(got) != 0 {
		t.Errorf("unexpected violations on monotonic map: %v", got)
	}

	nonMonotonic := map[int]time.Duration{
		1:  10 * time.Microsecond,
		2:  18 * time.Microsecond,
		4:  12 * time.Microsecond,
		8:  15 * time.Microsecond,
		16: 20 * time.Microsecond,
	}
	got := servePlanMonotonicViolations("qkv", widths, nonMonotonic)
	if len(got) != 1 {
		t.Fatalf("len(violations) = %d, want 1 (%v)", len(got), got)
	}
}
