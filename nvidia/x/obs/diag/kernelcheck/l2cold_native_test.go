package kernelcheck

import (
	"context"
	"fmt"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	cudalock "github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/host/receipt"
)

// measureColdRotating times plain vector add over n elements with no L2
// scrub: it rotates through windows of pools large enough that the window
// a launch reads was last touched at least 8 L2 sizes of traffic earlier.
// The median is the cold-DRAM time for a working set of 12n bytes, by a
// mechanism independent of the scrub that flushed timing uses.
func measureColdRotating(ctx context.Context, cubin []byte, n int64, rounds int) (float64, error) {
	dev, _, closeDev, err := openLockedDevice(ctx, cudalock.WithLabel("kernelcheck-l2cold"))
	if err != nil {
		return 0, err
	}
	defer closeDev()
	l2, err := dev.Attribute(driver.DevAttrL2CacheSize)
	if err != nil {
		return 0, err
	}
	windows := int(8*int64(l2)/(12*n)) + 2
	total := int(n) * windows
	x, err := cuda.Alloc[float32](dev, total)
	defer func() { _ = x.Close() }()
	if err != nil {
		return 0, err
	}
	y, err := cuda.Alloc[float32](dev, total)
	defer func() { _ = y.Close() }()
	if err != nil {
		return 0, err
	}
	out, err := cuda.Alloc[float32](dev, total)
	defer func() { _ = out.Close() }()
	if err != nil {
		return 0, err
	}
	for _, s := range []cuda.Slice[float32]{x, y, out} {
		if err := s.CopyFromHost(make([]float32, total)); err != nil {
			return 0, err
		}
	}
	mod, err := cuda.LoadModule(dev, cubin)
	if err != nil {
		return 0, err
	}
	defer func() { _ = mod.Close() }()
	fn, err := mod.Function("add_kernel")
	if err != nil {
		return 0, err
	}
	stream, err := dev.NewStream()
	if err != nil {
		return 0, err
	}
	defer func() { _ = stream.Close() }()
	startEv, err := dev.NewEvent()
	if err != nil {
		return 0, err
	}
	defer func() { _ = startEv.Close() }()
	endEv, err := dev.NewEvent()
	if err != nil {
		return 0, err
	}
	defer func() { _ = endEv.Close() }()

	grid := uint32((n + 127) / 128)
	launch := func(w int) error {
		off := uintptr(w) * uintptr(n) * 4
		return dev.WithContext(func() error {
			return cuda.RawKernel(fn.Raw()).Grid(grid, 1, 1).Block(128, 1, 1).On(stream).
				Launch(x.Ptr()+driver.DevicePtr(off), y.Ptr()+driver.DevicePtr(off), out.Ptr()+driver.DevicePtr(off), int32(n))
		})
	}
	// One pass over every window, untimed, so each window has been
	// touched once and the timed launches all read data evicted since.
	for w := range windows {
		if err := launch(w); err != nil {
			return 0, err
		}
	}
	ts := make([]float64, rounds)
	for i := range rounds {
		w := i % windows
		if err := startEv.Record(stream); err != nil {
			return 0, err
		}
		if err := launch(w); err != nil {
			return 0, err
		}
		if err := endEv.Record(stream); err != nil {
			return 0, err
		}
		if err := stream.Synchronize(ctx); err != nil {
			return 0, err
		}
		d, err := endEv.ElapsedSince(startEv)
		if err != nil {
			return 0, err
		}
		if d <= 0 {
			return 0, fmt.Errorf("launch %d: non-positive duration %v", i, d)
		}
		ts[i] = float64(d) / 1e3
	}
	slices.Sort(ts)
	return ts[rounds/2], nil
}

// checkFlushIsCold fails t unless the flushed baseline median is at least
// 0.95 of the cold-DRAM median, and the warm one is below it: the scrub
// must evict the working set, and the reference must tell warm from cold.
func checkFlushIsCold(t *testing.T, n int64, warm, flushed *PairedTimingResult, cold float64) {
	t.Helper()
	w, f := warm.Timing.BaselineMedianUs, flushed.Timing.BaselineMedianUs
	t.Logf("n=%d cold-DRAM (rotating) %.2fus, flushed %.2fus (%.3f), warm %.2fus (%.3f)",
		n, cold, f, f/cold, w, w/cold)
	if flushed.Timing.L2Mode() != receipt.L2Flushed {
		t.Fatalf("n=%d: flushed result in mode %q", n, flushed.Timing.L2Mode())
	}
	if f < 0.95*cold {
		t.Errorf("n=%d: flushed baseline %.2fus is faster than cold DRAM %.2fus: the scrub did not evict", n, f, cold)
	}
	if w >= 0.95*cold {
		t.Errorf("control: n=%d warm baseline %.2fus is not faster than cold DRAM %.2fus; the reference cannot tell a warm L2", n, w, cold)
	}
}
