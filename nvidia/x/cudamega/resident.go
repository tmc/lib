package cudamega

import (
	"errors"
	"fmt"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
)

// ErrNotResident reports a [RoleSplit] whose CTAs the device cannot hold
// all at once.
//
// The partitioned kernel's roles finish without co-residency, since a
// ticket depends only on tickets of lower phases and a bounded spin
// aborts the launch, but a [Yield] does not: a CTA that has not started
// cannot acknowledge a pause, so Pause would wait until a resident CTA
// exits. A partitioned launch therefore checks the compiled kernel's
// occupancy, refuses a grid that does not fit, and launches cooperatively.
var ErrNotResident = errors.New("cudamega: partitioned grid exceeds the device's resident CTAs")

// checkResident returns an error wrapping [ErrNotResident] if dev cannot
// hold all of split's CTAs of kernel at once.
func checkResident(dev *cuda.Device, kernel *cuda.Kernel, split RoleSplit) error {
	var perSM int32
	var sms int
	err := dev.WithContext(func() error {
		var err error
		perSM, err = kernel.Raw().MaxActiveBlocksPerMultiprocessor(int32(split.ThreadsPerCTA), 0)
		if err != nil {
			return err
		}
		sms, err = dev.MultiprocessorCount()
		return err
	})
	if err != nil {
		return fmt.Errorf("cudamega: partitioned kernel occupancy: %w", err)
	}
	grid := uint64(split.TotalCTAs())
	if resident := uint64(max(perSM, 0)) * uint64(max(sms, 0)); resident < grid {
		return fmt.Errorf("%w: %d CTAs of %d threads, %d resident (%d per SM x %d SMs)",
			ErrNotResident, grid, split.ThreadsPerCTA, resident, perSM, sms)
	}
	return nil
}

// launchResident launches kernel on stream as one cooperative grid of
// split's CTAs, so the driver also refuses a grid that cannot be resident.
func launchResident(stream *cuda.Stream, kernel *cuda.Kernel, split RoleSplit, args []unsafe.Pointer) error {
	return stream.WithHandle(func(s driver.Stream) error {
		cfg := &driver.LaunchConfig{
			GridDim:  driver.Dim3{X: split.TotalCTAs(), Y: 1, Z: 1},
			BlockDim: driver.Dim3{X: split.ThreadsPerCTA, Y: 1, Z: 1},
			HStream:  s,
			Attrs:    make([]driver.LaunchAttribute, 1),
		}
		cfg.Attrs[0].Id = driver.LaunchAttributeCooperative
		*cfg.Attrs[0].Value.Cooperative() = 1
		return kernel.LaunchEx(cfg, args)
	})
}
