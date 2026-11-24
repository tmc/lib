//go:build unix

package artifact

import (
	"context"
	"errors"
	"fmt"
	"os"
	"sync"
	"time"

	"golang.org/x/sys/unix"
)

func lockFileExclusive(ctx context.Context, path string) (func() error, error) {
	f, err := os.OpenFile(path, os.O_CREATE|os.O_RDWR, 0o644)
	if err != nil {
		return nil, fmt.Errorf("artifact: open lock file %s: %w", path, err)
	}

	if ctx.Done() == nil {
		if err := unix.Flock(int(f.Fd()), unix.LOCK_EX); err != nil {
			_ = f.Close()
			return nil, fmt.Errorf("artifact: flock %s: %w", path, err)
		}
	} else {
		backoff := 2 * time.Millisecond
		for {
			err := unix.Flock(int(f.Fd()), unix.LOCK_EX|unix.LOCK_NB)
			if err == nil {
				break
			}
			if !errors.Is(err, unix.EWOULDBLOCK) && !errors.Is(err, unix.EAGAIN) {
				_ = f.Close()
				return nil, fmt.Errorf("artifact: flock %s: %w", path, err)
			}
			timer := time.NewTimer(backoff)
			select {
			case <-ctx.Done():
				timer.Stop()
				_ = f.Close()
				return nil, ctx.Err()
			case <-timer.C:
			}
			if backoff < 50*time.Millisecond {
				backoff *= 2
			}
		}
	}

	var once sync.Once
	var unlockErr error
	return func() error {
		once.Do(func() {
			uErr := unix.Flock(int(f.Fd()), unix.LOCK_UN)
			cErr := f.Close()
			unlockErr = errors.Join(uErr, cErr)
		})
		return unlockErr
	}, nil
}

func tryLockFileExclusive(path string) (func() error, bool, error) {
	f, err := os.OpenFile(path, os.O_CREATE|os.O_RDWR, 0o644)
	if err != nil {
		return nil, false, fmt.Errorf("artifact: open lease file %s: %w", path, err)
	}
	if err := unix.Flock(int(f.Fd()), unix.LOCK_EX|unix.LOCK_NB); err != nil {
		_ = f.Close()
		if errors.Is(err, unix.EWOULDBLOCK) || errors.Is(err, unix.EAGAIN) {
			return nil, false, nil
		}
		return nil, false, fmt.Errorf("artifact: flock %s: %w", path, err)
	}

	var once sync.Once
	var releaseErr error
	return func() error {
		once.Do(func() {
			uErr := unix.Flock(int(f.Fd()), unix.LOCK_UN)
			cErr := f.Close()
			releaseErr = errors.Join(uErr, cErr)
		})
		return releaseErr
	}, true, nil
}
