package lock

import (
	"context"
	"errors"
	"fmt"
	"os"
	"strconv"
	"strings"
	"sync/atomic"
	"time"
)

// A scopeLease excludes a host-wide owner from every device in that host
// directory. Its inode is permanent. The per-directory .lease file is
// removed on retirement and cannot safely coordinate shared holders.
type scopeLease struct {
	file *os.File
	refs atomic.Int32
}

// The acquiring call keeps one reference through rollback. Each published
// root keeps another until its last local handle retires, even when a nested
// handle outlives the multi-device handle that published the root.
func (s *scopeLease) retain() *scopeLease {
	s.refs.Add(1)
	return s
}

func (s *scopeLease) release() {
	if s.refs.Add(-1) == 0 {
		_ = closeLeaseFile(s.file)
	}
}

// tryScope returns (nil, nil) on contention.
func tryScope(dir string, lock func(*os.File) error) (*scopeLease, error) {
	g, err := openPermanent(dir, ".scope")
	if err != nil {
		return nil, err
	}
	if err := lock(g.file); err != nil {
		if guardBusy(err) {
			return nil, g.file.Close()
		}
		return nil, errors.Join(fmt.Errorf("cudalock: lock host scope: %w", err), g.file.Close())
	}
	if err := g.check(); err != nil {
		return nil, errors.Join(err, closeLeaseFile(g.file))
	}
	return (&scopeLease{file: g.file}).retain(), nil
}

// acquireDeviceScope takes one shared lease before any sorted device lock.
// A verified host owner already covers the request. Retry that verification
// on contention in case its namespace guard was busy on the first attempt.
func acquireDeviceScope(ctx context.Context, dir string, poll time.Duration) (*scopeLease, error) {
	host := canonicalLockDir(dir)
	pid, parseErr := strconv.Atoi(strings.TrimSpace(os.Getenv("GPU_LOCK_HELD")))
	ticker := time.NewTicker(poll)
	defer ticker.Stop()
	for {
		if err := ctx.Err(); err != nil {
			return nil, fmt.Errorf("cudalock: wait for host scope: %w", err)
		}
		// Local reentrancy does not depend on the environment. Select
		// the host path, then let acquireGuarded verify its exact owner.
		processMu.Lock()
		local := processHolds[host] != nil
		processMu.Unlock()
		if local {
			return nil, nil
		}
		if parseErr == nil && pid > 0 {
			if _, err := inheritedDir(dir, pid); err == nil {
				return nil, nil
			}
		}
		scope, err := tryScope(dir, guardLockShared)
		if err != nil || scope != nil {
			return scope, err
		}
		select {
		case <-ctx.Done():
			return nil, fmt.Errorf("cudalock: wait for host scope: %w", ctx.Err())
		case <-ticker.C:
		}
	}
}
