package paritytest

import (
	"context"
	"encoding/hex"
	"errors"
	"fmt"
	"testing"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/kernel"
)

const (
	// DefaultTailRows is the standard 128-row tail padding required for vectorized/TMA loads.
	DefaultTailRows = 128
	// CanaryByte is the repeating byte pattern written into tail-slack elements.
	// Note that 0xA5A5A5A5 (float32) and 0xA5A5A5A5A5A5A5A5 (float64) are both finite
	// normal negative IEEE numbers, avoiding NaN != NaN comparison traps while catching
	// zero, NaN, and partial-byte overwrites.
	CanaryByte byte = 0xA5
)

// CanaryValue returns a value of type T whose in-memory representation is filled with [CanaryByte].
func CanaryValue[T comparable]() T {
	var v T
	sz := unsafe.Sizeof(v)
	if sz == 0 {
		return v
	}
	dst := unsafe.Slice((*byte)(unsafe.Pointer(&v)), sz)
	for i := range dst {
		dst[i] = CanaryByte
	}
	return v
}

// FillTailCanary populates buf[logicalElems : logicalElems+tailElems] with [CanaryByte].
func FillTailCanary[T comparable](buf []T, logicalElems, tailElems int) error {
	if logicalElems < 0 || tailElems <= 0 {
		return fmt.Errorf("paritytest: invalid tail bounds logical=%d tail=%d", logicalElems, tailElems)
	}
	if logicalElems > len(buf) || tailElems > len(buf)-logicalElems {
		return fmt.Errorf("paritytest: buffer length %d < logical+tail (%d+%d)", len(buf), logicalElems, tailElems)
	}
	canary := CanaryValue[T]()
	tail := buf[logicalElems : logicalElems+tailElems]
	for i := range tail {
		tail[i] = canary
	}
	return nil
}

// VerifyTailCanary checks that every byte in buf[logicalElems : logicalElems+tailElems]
// remains equal to [CanaryByte], returning an error naming the first clobbered element.
func VerifyTailCanary[T comparable](buf []T, logicalElems, tailElems int) error {
	if logicalElems < 0 || tailElems <= 0 {
		return fmt.Errorf("paritytest: invalid tail bounds logical=%d tail=%d", logicalElems, tailElems)
	}
	if logicalElems > len(buf) || tailElems > len(buf)-logicalElems {
		return fmt.Errorf("paritytest: buffer length %d < logical+tail (%d+%d)", len(buf), logicalElems, tailElems)
	}
	var zero T
	elemSize := unsafe.Sizeof(zero)
	if elemSize == 0 {
		return nil
	}
	tail := buf[logicalElems : logicalElems+tailElems]
	for i := range tail {
		elem := tail[i]
		raw := unsafe.Slice((*byte)(unsafe.Pointer(&elem)), elemSize)
		for bIdx, b := range raw {
			if b != CanaryByte {
				return fmt.Errorf("paritytest: tail canary clobbered at tail element %d (buffer index %d, byte +%d): got 0x%s, want repeated 0x%02x",
					i, logicalElems+i, bIdx, hex.EncodeToString(raw), CanaryByte)
			}
		}
	}
	return nil
}

// CheckAlignment verifies that ptr is aligned to alignBytes (any positive power of two).
// For alignments <= 16 bytes it delegates directly to [kernel.CheckPointerAlignment];
// for larger arena/TMA alignments (e.g. 128 or 256 bytes) it checks both 16-byte ABI
// alignment and the requested power-of-two boundary.
func CheckAlignment(name string, ptr driver.DevicePtr, alignBytes int) error {
	if name == "" {
		return errors.New("paritytest: buffer name is required for alignment check")
	}
	if alignBytes <= 0 || alignBytes&(alignBytes-1) != 0 {
		return fmt.Errorf("paritytest: alignment %d for %q must be a positive power of two: %w", alignBytes, name, cuda.ErrUnsupported)
	}
	if alignBytes <= 16 {
		return kernel.CheckPointerAlignment(name, ptr, alignBytes)
	}
	if err := kernel.CheckPointerAlignment(name, ptr, 16); err != nil {
		return err
	}
	if uint64(ptr)%uint64(alignBytes) != 0 {
		return fmt.Errorf("paritytest: buffer %q: device pointer 0x%x is not %d-byte aligned", name, uint64(ptr), alignBytes)
	}
	return nil
}

// CheckTailSlack fills out[logicalElems : logicalElems+tailElems] with [CanaryByte],
// checks pointer alignment against alignBytes, runs fn on a fresh stream, and asserts
// zero out-of-bounds writes into the tail slack.
func CheckTailSlack[T comparable](
	tb testing.TB, dev *cuda.Device,
	out cuda.Slice[T], logicalElems, tailElems, alignBytes int,
	fn KernelRunner,
) error {
	tb.Helper()
	err := RunCheckTailSlack(dev, out, logicalElems, tailElems, alignBytes, fn)
	if err != nil {
		tb.Errorf("paritytest.CheckTailSlack: %v", err)
	}
	return err
}

// RunCheckTailSlack is the non-testing.TB entry point for [CheckTailSlack].
// When dev is nil, it returns an error wrapping [cuda.ErrHardwarePending] after validating
// scalar arguments.
func RunCheckTailSlack[T comparable](
	dev *cuda.Device,
	out cuda.Slice[T], logicalElems, tailElems, alignBytes int,
	fn KernelRunner,
) error {
	if fn == nil {
		return errors.New("paritytest: nil KernelRunner")
	}
	if logicalElems < 0 || tailElems <= 0 {
		return fmt.Errorf("paritytest: invalid tail bounds logical=%d tail=%d", logicalElems, tailElems)
	}
	if alignBytes <= 0 || alignBytes&(alignBytes-1) != 0 {
		return fmt.Errorf("paritytest: alignment %d must be a positive power of two: %w", alignBytes, cuda.ErrUnsupported)
	}
	if dev == nil {
		return fmt.Errorf("paritytest: check tail slack: nil device: %w", cuda.ErrHardwarePending)
	}
	if out.Cap() < logicalElems+tailElems {
		return fmt.Errorf("paritytest: slice capacity %d < logical+tail (%d+%d)", out.Cap(), logicalElems, tailElems)
	}
	if err := CheckAlignment("out", out.Ptr(), alignBytes); err != nil {
		return err
	}

	tailSlice := out.Slice(logicalElems, logicalElems+tailElems)
	canaries := make([]T, tailElems)
	if err := FillTailCanary(canaries, 0, tailElems); err != nil {
		return err
	}
	if err := tailSlice.CopyFromHost(canaries); err != nil {
		return fmt.Errorf("paritytest: write tail canary: %w", err)
	}

	stream, err := dev.NewStream()
	if err != nil {
		return fmt.Errorf("paritytest: create stream: %w", err)
	}
	defer stream.Close()

	if err := fn(stream); err != nil {
		return fmt.Errorf("paritytest: run kernel: %w", err)
	}
	if err := stream.Synchronize(context.Background()); err != nil {
		return fmt.Errorf("paritytest: synchronize stream: %w", err)
	}

	readback := make([]T, tailElems)
	if err := tailSlice.CopyToHost(readback); err != nil {
		return fmt.Errorf("paritytest: read tail canary: %w", err)
	}
	return VerifyTailCanary(readback, 0, tailElems)
}
