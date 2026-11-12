//go:build linux

package cudamega

import (
	"context"
	"errors"
	"runtime"
	"strconv"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/cudagreen"
)

// TestNativeGreenTileWaitDeadline launches a tile that would run for
// minutes and waits for it under a 1 s context. Wait must return when
// the context ends, with an error matching ErrTileRunning and
// context.DeadlineExceeded, so that a caller's deadline fires while the
// device is still busy. A Wait that synchronizes the stream instead
// blocks until the tile ends, and the watchdog fails the test after 20 s.
// After the deadline, a yield must let a second Wait succeed.
func TestNativeGreenTileWaitDeadline(t *testing.T) {
	requireNative(t)
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := driver.Init(0); err != nil {
		t.Fatal(err)
	}
	if err := nvrtc.Load(""); err != nil {
		t.Fatal(err)
	}
	if err := cudagreen.Supported(); err != nil {
		t.Fatal(err)
	}
	dev, err := driver.DeviceGet(0)
	if err != nil {
		t.Fatal(err)
	}
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatal(err)
	}
	arch := "sm_" + strconv.Itoa(major) + strconv.Itoa(minor)
	total, g, err := cudagreen.DeviceGranularity(dev)
	if err != nil {
		t.Fatal(err)
	}
	if g.Min == 0 || g.Alignment == 0 {
		if g, err = cudagreen.DefaultGranularity(arch); err != nil {
			t.Fatal(err)
		}
	}
	if g, err = cudagreen.DeviceSplit(dev, g); err != nil {
		t.Fatal(err)
	}
	plan, err := cudagreen.ComputePlan(arch, total, g, []cudagreen.Spec{
		{Role: cudagreen.RoleDecode, Fraction: 0.83},
		{Role: cudagreen.RoleMaintenance, Fraction: 0.17},
	})
	if err != nil {
		t.Fatal(err)
	}
	part := -1
	for i, q := range plan.Partitions {
		if q.Spec.Role == cudagreen.RoleMaintenance {
			part = i
		}
	}
	if part < 0 {
		t.Fatalf("plan %+v lacks a maintenance partition", plan.Partitions)
	}
	parts, err := cudagreen.Open(dev, plan)
	if err != nil {
		t.Fatal(err)
	}
	defer parts.Close()

	ctx := context.Background()
	tile, err := OpenGreenTile(ctx, dev, parts, part, BackgroundTile{Iters: 16384})
	if err != nil {
		t.Fatal(err)
	}
	defer tile.Close()
	const budget = 1 << 20
	t.Logf("tile: %d CTAs, block %v, unyielded run about %v", tile.CTAs(), tile.BlockTime().Time, budget*tile.BlockTime().Time)
	if err := tile.Launch(budget); err != nil {
		t.Fatal(err)
	}

	type result struct {
		blocks uint64
		err    error
		took   time.Duration
	}
	wait := func(ctx context.Context) chan result {
		ch := make(chan result, 1)
		go func() {
			start := time.Now()
			blocks, _, err := tile.Wait(ctx)
			ch <- result{blocks, err, time.Since(start)}
		}()
		return ch
	}

	short, cancel := context.WithTimeout(ctx, time.Second)
	defer cancel()
	select {
	case r := <-wait(short):
		if !errors.Is(r.err, ErrTileRunning) || !errors.Is(r.err, context.DeadlineExceeded) {
			t.Errorf("Wait under a 1 s context = %v, want ErrTileRunning and DeadlineExceeded", r.err)
		}
		if r.took > 3*time.Second {
			t.Errorf("Wait under a 1 s context returned after %v", r.took)
		}
		t.Logf("Wait under a 1 s context returned after %v: %v", r.took, r.err)
	case <-time.After(20 * time.Second):
		tile.Yield()
		t.Fatal("Wait under a 1 s context still blocked after 20 s: it does not honor ctx")
	}

	if err := tile.Yield(); err != nil {
		t.Fatal(err)
	}
	long, cancel2 := context.WithTimeout(ctx, 30*time.Second)
	defer cancel2()
	r := <-wait(long)
	if r.err != nil {
		t.Fatalf("Wait after Yield: %v", r.err)
	}
	if max := uint64(tile.CTAs()) * budget; r.blocks == 0 || r.blocks >= max {
		t.Errorf("Wait after Yield ran %d blocks, want between 1 and %d", r.blocks, max-1)
	}
	t.Logf("Wait after Yield returned after %v with %d blocks", r.took, r.blocks)
}
