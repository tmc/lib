package nvrtc

import (
	"context"
	"errors"
	"fmt"
	"os"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda/kernel"
)

func makePruneTestArtifact(t *testing.T, name string, padLen int) *kernel.Artifact {
	t.Helper()
	schema, err := kernel.NewSchema(kernel.Param{Name: "data", Type: "ptr", IsPointer: true})
	if err != nil {
		t.Fatalf("NewSchema: %v", err)
	}
	pad := make([]byte, padLen)
	for i := range pad {
		pad[i] = ' '
	}
	ptx := fmt.Sprintf(".version 8.0\n.target sm_121a\n.address_size 64\n// %s\n.entry %s(.param .u64 ptr) { ret; }\n", string(pad), name)
	art, err := kernel.NewArtifact(kernel.KindPTX, []byte(ptx), name, schema, "sm_121a")
	if err != nil {
		t.Fatalf("NewArtifact: %v", err)
	}
	return art
}

func TestCachePruneLRU(t *testing.T) {
	c, err := New(Config{RootDir: t.TempDir()})
	if err != nil {
		t.Fatalf("New: %v", err)
	}

	ctx := context.Background()
	base := time.Date(2026, 11, 24, 12, 0, 0, 0, time.UTC)

	keys := []string{"k0", "k1", "k2", "k3", "k4"}
	for i, key := range keys {
		art := makePruneTestArtifact(t, "k_"+key, 128)
		if err := c.PutArtifact(ctx, key, art); err != nil {
			t.Fatalf("PutArtifact(%s): %v", key, err)
		}
		ts := base.Add(time.Duration(i) * time.Minute)
		if err := os.Chtimes(c.artifactPath(key), ts, ts); err != nil {
			t.Fatalf("Chtimes(%s): %v", key, err)
		}
	}

	// Touch k0 so it becomes newest (t+10m).
	newest := base.Add(10 * time.Minute)
	if err := os.Chtimes(c.artifactPath("k0"), newest, newest); err != nil {
		t.Fatalf("Chtimes(k0): %v", err)
	}

	// Prune to MaxCount=3: oldest are k1 (t+1m) and k2 (t+2m); survivors must be k3, k4, k0.
	stats, err := c.Prune(ctx, EvictPolicy{MaxCount: 3})
	if err != nil {
		t.Fatalf("Prune(MaxCount=3): %v", err)
	}
	if stats.RemovedEntries != 2 || stats.FreedBytes <= 0 {
		t.Fatalf("Prune stats = %+v, want RemovedEntries=2 and FreedBytes>0", stats)
	}

	for _, evicted := range []string{"k1", "k2"} {
		if _, err := c.GetArtifact(ctx, evicted); !errors.Is(err, ErrNotFound) {
			t.Errorf("LRU eviction failed: expected %s to be evicted (ErrNotFound), got %v", evicted, err)
		}
	}
	for _, survivor := range []string{"k3", "k4", "k0"} {
		if _, err := c.GetArtifact(ctx, survivor); err != nil {
			t.Errorf("LRU eviction failed: expected survivor %s to remain, got %v", survivor, err)
		}
	}

	// Prune by MaxUnused: now = t+12m, MaxUnused = 5m -> k3 (t+3m, age 9m) and k4 (t+4m, age 8m) expire; k0 (t+10m, age 2m) survives.
	stats, err = c.Prune(ctx, EvictPolicy{
		MaxUnused: 5 * time.Minute,
		Now:       func() time.Time { return base.Add(12 * time.Minute) },
	})
	if err != nil {
		t.Fatalf("Prune(MaxUnused): %v", err)
	}
	if stats.RemovedEntries != 2 {
		t.Fatalf("Prune(MaxUnused) RemovedEntries = %d, want 2", stats.RemovedEntries)
	}
	if _, err := c.GetArtifact(ctx, "k0"); err != nil {
		t.Fatalf("expected k0 to survive MaxUnused prune, got %v", err)
	}

	// Prune by MaxBytes: 1 byte budget evicts k0.
	stats, err = c.Prune(ctx, EvictPolicy{MaxBytes: 1})
	if err != nil {
		t.Fatalf("Prune(MaxBytes=1): %v", err)
	}
	if stats.RemovedEntries != 1 {
		t.Fatalf("Prune(MaxBytes=1) RemovedEntries = %d, want 1", stats.RemovedEntries)
	}
	if _, err := c.GetArtifact(ctx, "k0"); !errors.Is(err, ErrNotFound) {
		t.Fatalf("expected k0 evicted under MaxBytes=1, got %v", err)
	}
}

func TestCachePruneRespectsInFlight(t *testing.T) {
	c, err := New(Config{RootDir: t.TempDir()})
	if err != nil {
		t.Fatalf("New: %v", err)
	}

	ctx := context.Background()
	base := time.Date(2026, 11, 24, 12, 0, 0, 0, time.UTC)

	for i, key := range []string{"inflight-old", "newer"} {
		art := makePruneTestArtifact(t, "k_"+fmt.Sprint(i), 64)
		if err := c.PutArtifact(ctx, key, art); err != nil {
			t.Fatalf("PutArtifact(%s): %v", key, err)
		}
		ts := base.Add(time.Duration(i) * time.Minute)
		if err := os.Chtimes(c.artifactPath(key), ts, ts); err != nil {
			t.Fatalf("Chtimes(%s): %v", key, err)
		}
	}

	// Mark the oldest entry as in-flight; Prune(MaxCount: 1) must skip it and evict "newer" instead.
	c.flightMu.Lock()
	c.flight["inflight-old"] = &cacheFlightCall{done: make(chan struct{})}
	c.flightMu.Unlock()
	defer func() {
		c.flightMu.Lock()
		delete(c.flight, "inflight-old")
		c.flightMu.Unlock()
	}()

	stats, err := c.Prune(ctx, EvictPolicy{MaxCount: 1})
	if err != nil {
		t.Fatalf("Prune: %v", err)
	}
	if stats.RemovedEntries != 1 {
		t.Fatalf("RemovedEntries = %d, want 1", stats.RemovedEntries)
	}
	if _, err := os.Stat(c.artifactPath("inflight-old")); err != nil {
		t.Errorf("in-flight key was evicted: %v", err)
	}
	if _, err := os.Stat(c.artifactPath("newer")); !os.IsNotExist(err) {
		t.Errorf("expected newer key to be evicted, stat err = %v", err)
	}
}

func TestCachePruneManifestCleanup(t *testing.T) {
	c, err := New(Config{RootDir: t.TempDir()})
	if err != nil {
		t.Fatalf("New: %v", err)
	}

	ctx := context.Background()
	art := makePruneTestArtifact(t, "manifest_kernel", 64)
	artKey := "key1-" + art.Digest()
	if err := c.PutArtifact(ctx, artKey, art); err != nil {
		t.Fatalf("PutArtifact: %v", err)
	}

	mData, err := prepareManifest(Manifest{
		Version:       manifestVersion,
		Key:           "key1",
		InputKey:      "src",
		ArtifactKey:   artKey,
		PayloadSHA256: art.Digest(),
	})
	if err != nil {
		t.Fatalf("prepareManifest: %v", err)
	}
	c.publicationMu.Lock()
	writeErr := c.writeManifest("key1", mData)
	c.publicationMu.Unlock()
	if writeErr != nil {
		t.Fatalf("writeManifest: %v", writeErr)
	}

	stats, err := c.Prune(ctx, EvictPolicy{MaxBytes: 1})
	if err != nil {
		t.Fatalf("Prune: %v", err)
	}
	if stats.RemovedEntries != 1 {
		t.Fatalf("RemovedEntries = %d, want 1", stats.RemovedEntries)
	}
	if _, err := os.Stat(c.manifestPath("key1")); !os.IsNotExist(err) {
		t.Errorf("associated manifest was not removed: %v", err)
	}
}
