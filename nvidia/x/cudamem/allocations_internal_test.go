package cudamem

import (
	"errors"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
)

// TestAllocationsCountsDriverCalls checks Allocations counts every call
// to the driver's allocator, failed ones included, and none that the
// allocator never made.
func TestAllocationsCountsDriverCalls(t *testing.T) {
	dev := &cuda.Device{}
	call := func(fn func() error) error { return fn() }
	refuse := func(func() error) error { return errors.New("no context") }
	ok := func(uint) (driver.DevicePtr, error) { return 0x1000, nil }
	fail := func(uint) (driver.DevicePtr, error) { return 0, errors.New("out of memory") }
	async := func(fn func(driver.Stream) error) error { return fn(0) }
	okAsync := func(driver.Stream, uint) (driver.DevicePtr, error) { return 0x2000, nil }

	for _, tt := range []struct {
		name  string
		alloc func() error
		want  uint64
	}{
		{"success", func() error { _, err := allocateSlice[byte](dev, nil, 8, call, ok); return err }, 1},
		{"driver failure", func() error { _, err := allocateSlice[byte](dev, nil, 8, call, fail); return err }, 1},
		{"no driver call", func() error { _, err := allocateSlice[byte](dev, nil, 8, refuse, ok); return err }, 0},
		{"negative length", func() error { _, err := allocateSlice[byte](dev, nil, -1, call, ok); return err }, 0},
		{"async", func() error { _, err := allocateAsyncSlice[byte](dev, 8, async, okAsync); return err }, 1},
	} {
		before := Allocations()
		_ = tt.alloc()
		if got := Allocations() - before; got != tt.want {
			t.Errorf("%s: Allocations rose by %d, want %d", tt.name, got, tt.want)
		}
	}
}
