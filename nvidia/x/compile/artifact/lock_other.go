//go:build !unix

package artifact

import (
	"context"
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda"
)

func lockFileExclusive(_ context.Context, _ string) (func() error, error) {
	return nil, fmt.Errorf("artifact: exclusive file locking unavailable on this platform: %w", cuda.ErrUnsupported)
}

func tryLockFileExclusive(_ string) (func() error, bool, error) {
	return nil, false, fmt.Errorf("artifact: non-blocking file locking unavailable on this platform: %w", cuda.ErrUnsupported)
}
