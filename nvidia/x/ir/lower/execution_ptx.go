package lower

import (
	"bytes"
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
)

// Ask the driver whether it accepts the PTX. A version error accompanied
// by an unload or context restoration failure must reach the caller.
func retryExecutionPTX(err error) bool {
	var pending io.Closer
	var joined interface{ Unwrap() []error }
	return errors.Is(err, driver.ErrUnsupportedPtxVersion) &&
		!errors.As(err, &pending) && !errors.As(err, &joined)
}

// Recompile the same source with the matching toolkit. Editing the PTX
// version directive could leave instructions the driver cannot assemble.
func loadCompatiblePTX(ctx context.Context, dev *cuda.Device, source string, receipt *KernelReceipt) (*cuda.Module, error) {
	version, err := driver.DriverGetVersion()
	if err != nil {
		return nil, fmt.Errorf("query CUDA driver version: %w", err)
	}
	compiler := fmt.Sprintf("/usr/local/cuda-%d.%d/bin/nvcc", version/1000, version%1000/10)
	ptx, err := compileExecutionPTX(ctx, compiler, receipt.Target, source)
	if err != nil {
		return nil, fmt.Errorf("recompile with %s: %w", compiler, err)
	}
	m, err := cuda.LoadModule(dev, append(ptx, 0))
	if err != nil {
		return nil, fmt.Errorf("load PTX from %s: %w", compiler, err)
	}
	receipt.PTXDigest = fmt.Sprintf("%x", sha256.Sum256(ptx))
	key := compiler + "\x00" + receipt.Target + "\x00--fmad=false\x00" + receipt.SourceDigest + "\x00" + receipt.PTXDigest
	receipt.CompilerKey = fmt.Sprintf("%x", sha256.Sum256([]byte(key)))
	return m, nil
}

func compileExecutionPTX(ctx context.Context, compiler, target, source string) ([]byte, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	ctx, cancel := context.WithTimeout(ctx, time.Minute)
	defer cancel()
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	dir, err := os.MkdirTemp("", "lazy-ptx-")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(dir)
	if err := os.WriteFile(filepath.Join(dir, "kernel.cu"), []byte(source), 0600); err != nil {
		return nil, err
	}
	cmd := exec.CommandContext(ctx, compiler, "--ptx", "--fmad=false", "-arch="+target, "-o", "kernel.ptx", "kernel.cu")
	cmd.Dir = dir
	cmd.WaitDelay = time.Second
	out, err := cmd.CombinedOutput()
	if ctx.Err() != nil {
		return nil, ctx.Err()
	}
	if err != nil {
		if msg := bytes.TrimSpace(out); len(msg) > 0 {
			return nil, fmt.Errorf("%w: %s", err, msg)
		}
		return nil, err
	}
	ptx, err := os.ReadFile(filepath.Join(dir, "kernel.ptx"))
	if err != nil {
		return nil, err
	}
	if len(bytes.TrimSpace(ptx)) == 0 || bytes.IndexByte(ptx, 0) >= 0 {
		return nil, errors.New("expected nonempty PTX text")
	}
	return ptx, nil
}
