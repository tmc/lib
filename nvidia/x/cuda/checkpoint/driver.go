package checkpoint

import (
	"context"
	"errors"
	"fmt"
	"math"
	"runtime"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
)

// Driver is the minimal CUDA Driver Process Checkpoint interface used by
// [Coordinator]. Callers may inject a fake implementation in tests; production
// callers use [Client].
type Driver interface {
	Lock(ctx context.Context, pid int, timeout time.Duration) error
	Checkpoint(ctx context.Context, pid int) error
	Restore(ctx context.Context, pid int, remap []DeviceMap) error
	Unlock(ctx context.Context, pid int) error
	State(ctx context.Context, pid int) (State, error)
	RestoreThreadID(ctx context.Context, pid int) (int, error)
}

// Client implements [Driver] by calling the lazy purego bindings in
// [github.com/tmc/lib/nvidia/driver]. Every driver call passes argument
// structs by pointer (never by value) to avoid purego >8-byte struct truncation.
//
// The zero value of Client is ready to use; [NewClient] is provided for clarity.
type Client struct{}

// NewClient returns a [Client] backed by the CUDA Driver API.
func NewClient() *Client {
	return &Client{}
}

// Lock acquires the CUDA checkpoint API lock on pid, waiting at most timeout
// (0 means no driver timeout).
func (c *Client) Lock(ctx context.Context, pid int, timeout time.Duration) error {
	if err := checkContext(ctx, "lock"); err != nil {
		return err
	}
	if err := validatePID(pid); err != nil {
		return fmt.Errorf("checkpoint lock: %w", err)
	}
	timeoutMs, err := encodeLockTimeout(timeout)
	if err != nil {
		return fmt.Errorf("checkpoint lock: %w", err)
	}
	args := driver.CheckpointLockArgs{
		TimeoutMs: timeoutMs,
	}
	if err := driver.CheckpointProcessLock(int32(pid), &args); err != nil {
		return classifyDriverError("checkpoint lock", err)
	}
	return nil
}

// Checkpoint copies GPU memory for pid into host memory and releases device
// handles. The process must already be in [StateLocked].
func (c *Client) Checkpoint(ctx context.Context, pid int) error {
	if err := checkContext(ctx, "checkpoint"); err != nil {
		return err
	}
	if err := validatePID(pid); err != nil {
		return fmt.Errorf("checkpoint process: %w", err)
	}
	var args driver.CheckpointCheckpointArgs
	if err := driver.CheckpointProcessCheckpoint(int32(pid), &args); err != nil {
		return classifyDriverError("checkpoint process", err)
	}
	return nil
}

// Restore copies checkpointed GPU memory back to devices for pid, optionally
// remapping source GPU UUIDs to target GPU UUIDs according to remap.
func (c *Client) Restore(ctx context.Context, pid int, remap []DeviceMap) error {
	if err := checkContext(ctx, "restore"); err != nil {
		return err
	}
	if err := validatePID(pid); err != nil {
		return fmt.Errorf("checkpoint restore: %w", err)
	}
	args, pairs, err := buildRestoreArgs(remap)
	if err != nil {
		return fmt.Errorf("checkpoint restore: %w", err)
	}
	err = driver.CheckpointProcessRestore(int32(pid), &args)
	runtime.KeepAlive(pairs)
	if err != nil {
		return classifyDriverError("checkpoint restore", err)
	}
	return nil
}

// Unlock releases the CUDA checkpoint API lock on pid, resuming CUDA execution.
func (c *Client) Unlock(ctx context.Context, pid int) error {
	if err := checkContext(ctx, "unlock"); err != nil {
		return err
	}
	if err := validatePID(pid); err != nil {
		return fmt.Errorf("checkpoint unlock: %w", err)
	}
	var args driver.CheckpointUnlockArgs
	if err := driver.CheckpointProcessUnlock(int32(pid), &args); err != nil {
		return classifyDriverError("checkpoint unlock", err)
	}
	return nil
}

// State queries the current CUDA checkpoint lifecycle state of pid.
func (c *Client) State(ctx context.Context, pid int) (State, error) {
	if err := checkContext(ctx, "state"); err != nil {
		return 0, err
	}
	if err := validatePID(pid); err != nil {
		return 0, fmt.Errorf("checkpoint state: %w", err)
	}
	st, err := driver.CheckpointProcessGetState(int32(pid))
	if err != nil {
		return 0, classifyDriverError("checkpoint state", err)
	}
	return State(st), nil
}

// RestoreThreadID queries the CUDA driver restore thread ID for pid.
func (c *Client) RestoreThreadID(ctx context.Context, pid int) (int, error) {
	if err := checkContext(ctx, "restore thread id"); err != nil {
		return 0, err
	}
	if err := validatePID(pid); err != nil {
		return 0, fmt.Errorf("checkpoint restore thread id: %w", err)
	}
	tid, err := driver.CheckpointProcessGetRestoreThreadId(int32(pid))
	if err != nil {
		return 0, classifyDriverError("checkpoint restore thread id", err)
	}
	return int(tid), nil
}

// ProbeSupport reports whether drv can query checkpoint state for pid.
//
// If drv is nil, or if the CUDA driver library is not present on the host,
// ProbeSupport returns an error wrapping [cuda.ErrHardwarePending]. If the
// loaded driver lacks the checkpoint symbols or reports CUDA_ERROR_NOT_SUPPORTED,
// ProbeSupport returns an error wrapping [cuda.ErrUnsupported].
func ProbeSupport(ctx context.Context, drv Driver, pid int) error {
	if err := validatePID(pid); err != nil {
		return fmt.Errorf("probe checkpoint support: %w", err)
	}
	if drv == nil {
		return fmt.Errorf("probe checkpoint support: nil driver: %w", cuda.ErrHardwarePending)
	}
	if _, err := drv.State(ctx, pid); err != nil {
		return classifyDriverError("probe checkpoint support", err)
	}
	return nil
}

func checkContext(ctx context.Context, op string) error {
	if ctx != nil && ctx.Err() != nil {
		return fmt.Errorf("checkpoint %s: %w", op, ctx.Err())
	}
	return nil
}

func validatePID(pid int) error {
	if pid < 1 || pid > math.MaxInt32 {
		return fmt.Errorf("invalid pid %d: must be in [1, %d]", pid, math.MaxInt32)
	}
	return nil
}

const maxLockTimeout = time.Duration(math.MaxUint32) * time.Millisecond

func encodeLockTimeout(timeout time.Duration) (uint32, error) {
	if timeout < 0 {
		return 0, fmt.Errorf("negative lock timeout %s", timeout)
	}
	if timeout > maxLockTimeout {
		return 0, fmt.Errorf("lock timeout %s exceeds maximum %s", timeout, maxLockTimeout)
	}
	if timeout == 0 {
		return 0, nil
	}
	ms := timeout / time.Millisecond
	if ms == 0 {
		// Round positive sub-millisecond timeouts up to 1ms so they never
		// silently become 0 (no timeout / infinite wait).
		return 1, nil
	}
	return uint32(ms), nil
}

func buildRestoreArgs(remap []DeviceMap) (driver.CheckpointRestoreArgs, []driver.CheckpointGpuPair, error) {
	if len(remap) == 0 {
		return driver.CheckpointRestoreArgs{}, nil, nil
	}
	if err := validateDeviceMaps(remap); err != nil {
		return driver.CheckpointRestoreArgs{}, nil, err
	}
	if len(remap) > math.MaxUint32 {
		return driver.CheckpointRestoreArgs{}, nil, fmt.Errorf("device map count %d exceeds uint32", len(remap))
	}
	pairs := make([]driver.CheckpointGpuPair, len(remap))
	for i, m := range remap {
		pairs[i] = driver.CheckpointGpuPair{
			OldUuid: driver.Uuid{Bytes: m.Old},
			NewUuid: driver.Uuid{Bytes: m.New},
		}
	}
	args := driver.CheckpointRestoreArgs{
		GpuPairs:      uintptr(unsafe.Pointer(&pairs[0])),
		GpuPairsCount: uint32(len(pairs)),
	}
	return args, pairs, nil
}

func classifyDriverError(op string, err error) error {
	if err == nil {
		return nil
	}
	if errors.Is(err, cuda.ErrUnsupported) || errors.Is(err, cuda.ErrHardwarePending) {
		return fmt.Errorf("%s: %w", op, err)
	}
	var symErr *driver.SymbolError
	if errors.As(err, &symErr) || errors.Is(err, driver.ErrNotSupported) {
		return fmt.Errorf("%s: %w: %w", op, cuda.ErrUnsupported, err)
	}
	var libErr *driver.LibraryError
	if errors.As(err, &libErr) {
		return fmt.Errorf("%s: %w: %w", op, cuda.ErrHardwarePending, err)
	}
	return fmt.Errorf("%s: %w", op, err)
}
