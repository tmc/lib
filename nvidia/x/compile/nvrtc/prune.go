package nvrtc

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"
)

// EvictPolicy bounds the on-disk size, entry count, or age of a [Cache].
// Zero values disable the corresponding bound.
type EvictPolicy struct {
	MaxBytes  int64            // maximum total artifact bytes to retain (0 = unlimited)
	MaxCount  int              // maximum number of cached artifacts to retain (0 = unlimited)
	MaxUnused time.Duration    // maximum age since last modification (0 = unlimited)
	Now       func() time.Time // optional clock; defaults to time.Now
}

// EvictStats reports the entries and bytes removed by [Cache.Prune].
type EvictStats struct {
	RemovedEntries int
	FreedBytes     int64
}

type pruneCandidate struct {
	key     string
	path    string
	size    int64
	modTime time.Time
}

type manifestRef struct {
	path string
	size int64
}

// Prune removes least-recently-used artifacts (and any associated manifests
// referencing them) until the cache satisfies policy. In-flight keys currently
// loading via [Cache.GetArtifact] are never evicted.
func (c *Cache) Prune(ctx context.Context, policy EvictPolicy) (EvictStats, error) {
	if c == nil {
		return EvictStats{}, errors.New("cudacache: nil cache")
	}
	if err := ctx.Err(); err != nil {
		return EvictStats{}, err
	}
	if policy.MaxBytes < 0 || policy.MaxCount < 0 || policy.MaxUnused < 0 {
		return EvictStats{}, errors.New("cudacache: negative eviction limit")
	}
	if policy.MaxBytes == 0 && policy.MaxCount == 0 && policy.MaxUnused == 0 {
		return EvictStats{}, nil
	}

	nowFn := policy.Now
	if nowFn == nil {
		nowFn = time.Now
	}
	now := nowFn()

	c.publicationMu.Lock()
	defer c.publicationMu.Unlock()

	inFlight := c.snapshotInFlight()

	entries, err := os.ReadDir(c.artifactsDir)
	if err != nil {
		if os.IsNotExist(err) {
			return EvictStats{}, nil
		}
		return EvictStats{}, fmt.Errorf("cudacache: read artifacts dir: %w", err)
	}

	var candidates []pruneCandidate
	var totalBytes int64
	var totalCount int
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".artifact") {
			continue
		}
		info, err := entry.Info()
		if err != nil {
			if os.IsNotExist(err) {
				continue
			}
			return EvictStats{}, fmt.Errorf("cudacache: stat artifact %s: %w", entry.Name(), err)
		}
		if !info.Mode().IsRegular() {
			continue
		}
		key := strings.TrimSuffix(entry.Name(), ".artifact")
		size := info.Size()
		totalBytes += size
		totalCount++
		if inFlight[key] {
			continue
		}
		candidates = append(candidates, pruneCandidate{
			key:     key,
			path:    filepath.Join(c.artifactsDir, entry.Name()),
			size:    size,
			modTime: info.ModTime(),
		})
	}

	// Sort oldest (least recently used) first, with deterministic key tie-breaker.
	slices.SortFunc(candidates, func(a, b pruneCandidate) int {
		if cmp := a.modTime.Compare(b.modTime); cmp != 0 {
			return cmp
		}
		return strings.Compare(a.key, b.key)
	})

	manifestIndex := c.indexManifestsByArtifactKey()

	var stats EvictStats
	remainingCount := totalCount
	remainingBytes := totalBytes

	evict := func(cand pruneCandidate) error {
		c.evictMemory(cand.key)
		if err := os.Remove(cand.path); err != nil && !os.IsNotExist(err) {
			return fmt.Errorf("cudacache: remove artifact %s: %w", cand.key, err)
		}
		freed := cand.size
		for _, mref := range manifestIndex[cand.key] {
			if err := os.Remove(mref.path); err != nil && !os.IsNotExist(err) {
				return fmt.Errorf("cudacache: remove manifest %s: %w", mref.path, err)
			}
			freed += mref.size
		}
		stats.RemovedEntries++
		stats.FreedBytes += freed
		remainingCount--
		remainingBytes -= cand.size
		return nil
	}

	evicted := make([]bool, len(candidates))

	// 1. Age-based eviction first.
	if policy.MaxUnused > 0 {
		for i, cand := range candidates {
			if err := ctx.Err(); err != nil {
				return stats, err
			}
			if now.Sub(cand.modTime) > policy.MaxUnused {
				if err := evict(cand); err != nil {
					return stats, err
				}
				evicted[i] = true
			}
		}
	}

	// 2. Count and byte-budget eviction in LRU order.
	for i, cand := range candidates {
		if evicted[i] {
			continue
		}
		needCount := policy.MaxCount > 0 && remainingCount > policy.MaxCount
		needBytes := policy.MaxBytes > 0 && remainingBytes > policy.MaxBytes
		if !needCount && !needBytes {
			break
		}
		if err := ctx.Err(); err != nil {
			return stats, err
		}
		if err := evict(cand); err != nil {
			return stats, err
		}
		evicted[i] = true
	}

	return stats, nil
}

func (c *Cache) snapshotInFlight() map[string]bool {
	c.flightMu.Lock()
	defer c.flightMu.Unlock()
	if len(c.flight) == 0 {
		return nil
	}
	out := make(map[string]bool, len(c.flight))
	for k := range c.flight {
		out[k] = true
	}
	return out
}

func (c *Cache) indexManifestsByArtifactKey() map[string][]manifestRef {
	manifestsDir := filepath.Join(c.rootDir, "manifests")
	entries, err := os.ReadDir(manifestsDir)
	if err != nil {
		return nil
	}
	index := make(map[string][]manifestRef)
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".manifest") {
			continue
		}
		full := filepath.Join(manifestsDir, entry.Name())
		data, err := readFileBounded(full, c.maxArtifactBytes)
		if err != nil {
			continue
		}
		var header struct {
			ArtifactKey string `json:"artifact_key"`
		}
		if err := json.Unmarshal(data, &header); err != nil || header.ArtifactKey == "" {
			continue
		}
		index[header.ArtifactKey] = append(index[header.ArtifactKey], manifestRef{
			path: full,
			size: int64(len(data)),
		})
	}
	return index
}
