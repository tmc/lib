//go:build !tpu

package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"time"
)

// serveRows returns the row count a step of n rows runs at. Steps are
// padded to a fixed set of widths so that a small set of matrix plans
// covers them; padding rows store and attend nothing.
func serveRows(n int) int {
	for _, w := range [...]int{1, 2, 4, 8, 16, 24, 32, 48, 64, 68, 72, 80} {
		if n <= w {
			return w
		}
	}
	return (n + 31) / 32 * 32
}

// serveWidths returns every width serveRows can return for at most max rows.
func serveWidths(max int) []int {
	var ws []int
	for n := 1; n <= max; n++ {
		if w := serveRows(n); len(ws) == 0 || ws[len(ws)-1] != w {
			ws = append(ws, w)
		}
	}
	return ws
}

// serveTuneCacheKey uniquely identifies a cuBLASLt matrix multiply plan for
// disk caching of empirical autotuning results.
type serveTuneCacheKey struct {
	DeviceName     string `json:"device_name"`
	DriverVersion  int    `json:"driver_version"`
	CUDAVersion    int    `json:"cuda_version"`
	Dtype          string `json:"dtype"`
	M              int    `json:"m"`
	N              int    `json:"n"`
	K              int    `json:"k"`
	WorkspaceBytes uint64 `json:"workspace_bytes"`
}

// serveTuneCacheEntry stores the winning algorithm descriptor and workspace
// size for a serveTuneCacheKey.
type serveTuneCacheEntry struct {
	Key           serveTuneCacheKey `json:"key"`
	AlgoData      [8]uint64         `json:"algo_data"`
	WorkspaceSize uint              `json:"workspace_size"`
	DurationNs    int64             `json:"duration_ns,omitempty"`
}

func serveTuneCacheDir() string {
	if dir := os.Getenv("LLAMA_SERVE_TUNE_CACHE_DIR"); dir != "" {
		return dir
	}
	base, err := os.UserCacheDir()
	if err != nil || base == "" {
		return ""
	}
	return filepath.Join(base, "llama-infer", "cublaslt-tune")
}

func serveTuneCachePath(dir string, key serveTuneCacheKey) (string, error) {
	if dir == "" {
		return "", fmt.Errorf("empty cache directory")
	}
	b, err := json.Marshal(key)
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(b)
	return filepath.Join(dir, hex.EncodeToString(sum[:])+".json"), nil
}

func loadServeTuneCache(dir string, key serveTuneCacheKey) (serveTuneCacheEntry, bool) {
	path, err := serveTuneCachePath(dir, key)
	if err != nil {
		return serveTuneCacheEntry{}, false
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return serveTuneCacheEntry{}, false
	}
	var entry serveTuneCacheEntry
	if err := json.Unmarshal(data, &entry); err != nil {
		return serveTuneCacheEntry{}, false
	}
	if entry.Key != key || uint64(entry.WorkspaceSize) > key.WorkspaceBytes {
		return serveTuneCacheEntry{}, false
	}
	return entry, true
}

func saveServeTuneCache(dir string, entry serveTuneCacheEntry) error {
	path, err := serveTuneCachePath(dir, entry.Key)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	data, err := json.Marshal(entry)
	if err != nil {
		return err
	}
	tmp, err := os.CreateTemp(dir, ".tune-*.tmp")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	if _, err := tmp.Write(data); err != nil {
		_ = tmp.Close()
		_ = os.Remove(tmpName)
		return err
	}
	if err := tmp.Close(); err != nil {
		_ = os.Remove(tmpName)
		return err
	}
	return os.Rename(tmpName, path)
}

// servePlanMonotonicViolations reports any pair of consecutive widths (m1 < m2)
// where the smaller width m1 has a strictly slower duration than the larger
// width m2.
func servePlanMonotonicViolations(op string, widths []int, times map[int]time.Duration) []string {
	sorted := append([]int(nil), widths...)
	sort.Ints(sorted)
	var violations []string
	for i := 0; i+1 < len(sorted); i++ {
		m1, m2 := sorted[i], sorted[i+1]
		t1, ok1 := times[m1]
		t2, ok2 := times[m2]
		if !ok1 || !ok2 {
			continue
		}
		if t1 > t2 {
			violations = append(violations, fmt.Sprintf("%s: m=%d (%v) slower than m=%d (%v)", op, m1, t1, m2, t2))
		}
	}
	return violations
}
