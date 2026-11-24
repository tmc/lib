//go:build !(darwin || linux || freebsd || openbsd || netbsd || dragonfly)

package hfcache

import (
	"context"
	"fmt"

	"errors"
)

func flockFile(_ context.Context, _ string) (func() error, error) {
	return nil, fmt.Errorf("hfcache: file locking not supported on this platform: %w", errors.ErrUnsupported)
}

func fsyncDir(_ string) error {
	return nil
}
