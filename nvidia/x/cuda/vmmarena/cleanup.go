package vmmarena

import (
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/driver"
)

// cleanupError reports a successful unmap or address release followed by
// a failure. After unmap, retry finishes any outstanding handle release.
// Returning progress through the error also works through Backend wrappers.
type cleanupError struct {
	err   error
	retry func() error
}

func (e *cleanupError) Error() string { return e.err.Error() }
func (e *cleanupError) Unwrap() error { return e.err }

func cleanupProgress(err error) (unmapped bool, retry func() error) {
	if err == nil {
		return true, nil
	}
	var e *cleanupError
	if errors.As(err, &e) {
		return true, e.retry
	}
	return false, nil
}

type cudaCleanup struct {
	withContext func(func() error) error
	unmap       func(driver.DevicePtr, uint) error
	release     func(uint64) error
	free        func(driver.DevicePtr, uint) error
}

// A failed rollback transfers the remaining work to Arena.Close. For a
// reservation, only va and size are set.
type rollbackError struct {
	err     error
	pending liveAlloc
}

func (e *rollbackError) Error() string {
	return fmt.Sprintf("%v (cleanup pending, call Arena.Close)", e.err)
}

func (e *rollbackError) Unwrap() error { return e.err }

func (b cudaCleanup) rollbackAllocation(r liveAlloc, cause error) error {
	err := b.deallocate(r)
	if err == nil {
		return cause
	}
	r.unmapped, r.retry = cleanupProgress(err)
	err = errors.Join(cause, err)
	if r.unmapped && r.retry == nil {
		return err
	}
	return &rollbackError{err: err, pending: r}
}

func (b cudaCleanup) rollbackReserve(base driver.DevicePtr, size uint64, cause error) error {
	err := b.ReleaseReserve(base, size)
	released, _ := cleanupProgress(err)
	err = errors.Join(cause, err)
	if released {
		return err
	}
	return &rollbackError{err: err, pending: liveAlloc{va: base, size: size}}
}

func (b cudaCleanup) Deallocate(va driver.DevicePtr, size uint64, handle uint64) error {
	return b.deallocate(liveAlloc{va: va, size: size, handle: handle})
}

func (b cudaCleanup) deallocate(r liveAlloc) error {
	var released bool
	err := b.withContext(func() error {
		if !r.unmapped {
			if err := b.unmap(r.va, uint(r.size)); err != nil {
				return fmt.Errorf("cuMemUnmap: %w", err)
			}
			r.unmapped = true
		}
		if err := b.release(r.handle); err != nil {
			return fmt.Errorf("cuMemRelease: %w", err)
		}
		released = true
		return nil
	})
	if err == nil || !r.unmapped {
		return err
	}
	e := &cleanupError{err: err}
	if !released {
		e.retry = func() error { return b.deallocate(r) }
	}
	return e
}

func (b cudaCleanup) ReleaseReserve(base driver.DevicePtr, size uint64) error {
	var released bool
	err := b.withContext(func() error {
		if err := b.free(base, uint(size)); err != nil {
			return fmt.Errorf("cuMemAddressFree: %w", err)
		}
		released = true
		return nil
	})
	if err != nil && released {
		return &cleanupError{err: err}
	}
	return err
}
