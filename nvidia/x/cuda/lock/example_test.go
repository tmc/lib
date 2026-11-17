package lock_test

import (
	"context"
	"fmt"
	"os"
	"path/filepath"

	"github.com/tmc/lib/nvidia/x/cuda/lock"
)

func Example() {
	tmpDir, err := os.MkdirTemp("", "cudalock-example-*")
	if err != nil {
		panic(err)
	}
	defer os.RemoveAll(tmpDir)

	lockDir := filepath.Join(tmpDir, "lock")

	// Acquire exclusive lock
	ctx := context.Background()
	handle, err := lock.Acquire(ctx, lock.WithDir(lockDir), lock.WithLabel("example-job"))
	if err != nil {
		panic(err)
	}

	fmt.Printf("Lock acquired: %v\n", handle.Owner().Label)

	// Release lock
	if err := handle.Release(); err != nil {
		panic(err)
	}
	fmt.Println("Lock released")

	// Output:
	// Lock acquired: example-job
	// Lock released
}
