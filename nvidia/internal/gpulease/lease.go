// Package gpulease checks and acquires cooperative GPU leases.
package gpulease

import (
	"context"

	"github.com/tmc/lib/nvidia/x/cuda/lock"
)

// Identity binds the raw owner record and process generations.
type Identity = lock.JobIdentity

// Ensure acquires or reuses a cooperative GPU lease, returning a no-op
// handle when locking is disabled.
func Ensure(ctx context.Context, opts ...lock.Option) (*lock.Handle, error) {
	return lock.Ensure(ctx, opts...)
}

// Observe verifies an inherited Linux GPU lease when present, and otherwise
// falls back to [lock.Ensure] so callers work without an external gpu-lock
// wrapper or when locking is disabled.
func Observe() (lock.Owner, Identity, error) {
	if owner, id, err := lock.ObserveInheritedJob(); err == nil {
		return owner, id, nil
	}
	h, err := lock.Ensure(context.Background())
	if err != nil {
		return lock.Owner{}, Identity{}, err
	}
	owner := h.Owner()
	if err := h.Close(); err != nil {
		return lock.Owner{}, Identity{}, err
	}
	return owner, Identity{}, nil
}
