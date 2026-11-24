package artifact

import (
	"os"
	"path/filepath"
	"sync"
	"time"
)

// cacheSignature summarizes the state of regular files across cache roots.
type cacheSignature struct {
	count      int
	totalBytes int64
	maxMtimeNS int64
}

// SettleGate reports ready only after an engine readiness predicate succeeds
// and the regular-file signature (count, total bytes, maximum modification
// time) across roots remains non-empty and unchanged for a settle window.
type SettleGate struct {
	roots   []CacheRoot
	readyFn func() bool
	settle  time.Duration
	now     func() time.Time

	mu          sync.Mutex
	engineReady bool
	hasSig      bool
	lastSig     cacheSignature
	stableSince time.Time
}

// NewSettleGate returns a SettleGate for roots. If readyFn is nil, the engine
// is treated as already ready. If now is nil, time.Now is used.
func NewSettleGate(roots []CacheRoot, readyFn func() bool, settle time.Duration, now func() time.Time) *SettleGate {
	copied := make([]CacheRoot, len(roots))
	copy(copied, roots)
	if now == nil {
		now = time.Now
	}
	if settle < 0 {
		settle = 0
	}
	return &SettleGate{
		roots:   copied,
		readyFn: readyFn,
		settle:  settle,
		now:     now,
	}
}

// Ready evaluates engine readiness and directory signature stability.
func (g *SettleGate) Ready() bool {
	g.mu.Lock()
	defer g.mu.Unlock()

	if !g.engineReady {
		if g.readyFn != nil && !g.readyFn() {
			g.hasSig = false
			g.stableSince = time.Time{}
			return false
		}
		g.engineReady = true
	}

	sig, ok := computeCacheSignature(g.roots)
	if !ok {
		g.hasSig = false
		g.stableSince = time.Time{}
		return false
	}

	now := g.now()
	if !g.hasSig || sig != g.lastSig {
		g.hasSig = true
		g.lastSig = sig
		g.stableSince = now
		return false
	}

	return now.Sub(g.stableSince) >= g.settle
}

func computeCacheSignature(roots []CacheRoot) (cacheSignature, bool) {
	if len(roots) == 0 {
		return cacheSignature{}, false
	}

	var sig cacheSignature
	for _, r := range roots {
		rootCount, rootBytes, rootMaxMtime, err := walkRootSignature(r.SourceRoot)
		if err != nil || rootCount == 0 {
			if !r.Optional {
				return cacheSignature{}, false
			}
			continue
		}
		sig.count += rootCount
		sig.totalBytes += rootBytes
		if rootMaxMtime > sig.maxMtimeNS {
			sig.maxMtimeNS = rootMaxMtime
		}
	}
	if sig.count == 0 {
		return cacheSignature{}, false
	}
	return sig, true
}

func walkRootSignature(root string) (count int, totalBytes int64, maxMtimeNS int64, err error) {
	if root == "" {
		return 0, 0, 0, os.ErrNotExist
	}
	info, err := os.Stat(root)
	if err != nil {
		return 0, 0, 0, err
	}
	if !info.IsDir() {
		return 0, 0, 0, os.ErrNotExist
	}

	err = filepath.WalkDir(root, func(p string, d os.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		if d.Type()&os.ModeSymlink != 0 {
			return nil
		}
		if d.IsDir() {
			return nil
		}
		fi, err := d.Info()
		if err != nil {
			return err
		}
		if !fi.Mode().IsRegular() {
			return nil
		}
		count++
		totalBytes += fi.Size()
		if mt := fi.ModTime().UnixNano(); mt > maxMtimeNS {
			maxMtimeNS = mt
		}
		return nil
	})
	if err != nil {
		return 0, 0, 0, err
	}
	return count, totalBytes, maxMtimeNS, nil
}
