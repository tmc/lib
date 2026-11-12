//go:build linux

package cudamega

import (
	"context"
	"errors"
	"fmt"
	"runtime"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cudagreen"
)

var _ TileDevice = (*GreenTile)(nil)

// A GreenTile is a [TileDevice] that runs the background tile on one
// partition of a [cudagreen.Partitions], one CTA per SM, with tile.Iters
// mma.sync per warp per block, a block whose time on the device was
// measured. The yield word is set with a stream memory write on a second
// stream, which needs no SM. A tile with [BackgroundTraffic] runs
// [BackgroundTrafficKernelSource], reading from a buffer of its own.
type GreenTile struct {
	ctx    driver.Context
	stream driver.Stream // the partition's stream
	yield  driver.Stream // for the yield write
	done   driver.Event  // recorded on stream by Wait
	mod    driver.Module
	fn     driver.Function
	words  driver.DevicePtr // progress, yield, abort, accumulator sum
	buf    driver.DevicePtr // TrafficL2, TrafficDRAM: tile.Footprint bytes
	grid   uint32
	tile   BackgroundTile
	block  BlockTime
	spread cudagreen.SMSpread
}

// OpenGreenTile compiles the background tile for dev and loads it in
// partition i of p. It compiles as TestNativeBackgroundBlockTime does and
// refuses, with an error wrapping [ErrUnmeasured], a tile whose block
// time on dev, compiled by the NVRTC this process loads, that test has
// not measured: the block time is the longest a foreground waits for the
// tile to leave an SM.
//
// A tile with [BackgroundTraffic] is keyed by its parameters as well,
// through [BackgroundTile.BlockKey], and a TrafficL2 or TrafficDRAM tile
// gets a zeroed read buffer of tile.Footprint bytes in the partition's
// context; a TrafficDRAM footprint must split evenly across the
// partition's CTAs.
//
// OpenGreenTile also checks from the device, with [cudagreen.Partitions.Verify],
// that a launch on the partition's stream, where the tile launches, stays
// on the partition's SMs, and returns an error wrapping
// [cudagreen.ErrPartitionEscaped] if it does not.
func OpenGreenTile(ctx context.Context, dev driver.Device, p *cudagreen.Partitions, i int, tile BackgroundTile) (_ *GreenTile, err error) {
	if i < 0 || i >= len(p.Plan.Partitions) {
		return nil, fmt.Errorf("cudamega: partition %d of %d", i, len(p.Plan.Partitions))
	}
	tile, err = tile.norm()
	if err != nil {
		return nil, err
	}
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		return nil, fmt.Errorf("cudamega: compute capability: %w", err)
	}
	sms, err := dev.Attribute(driver.DevAttrMultiprocessorCount)
	if err != nil {
		return nil, fmt.Errorf("cudamega: sm count: %w", err)
	}
	grid := p.Plan.Partitions[i].Grid(1)
	if err := tile.checkGrid(grid); err != nil {
		return nil, err
	}
	target := fmt.Sprintf("sm_%d%d", major, minor)
	version, err := NVRTCVersion()
	if err != nil {
		return nil, err
	}
	bt, err := LookupBlockTime(tile.BlockKey(version, target, int(sms)))
	if err != nil {
		return nil, err
	}
	src, entry := BackgroundKernelSource(), BackgroundKernelEntry
	if tile.Traffic != TrafficNone {
		src, entry = BackgroundTrafficKernelSource(), BackgroundTrafficKernelEntry
	}
	cm, err := compilePartitionedKernel(ctx, src, target)
	if err != nil {
		return nil, err
	}
	gctx, err := driver.CtxFromGreenCtx(p.GreenCtx(i))
	if err != nil {
		return nil, fmt.Errorf("cudamega: green context %d: %w", i, err)
	}
	t := &GreenTile{ctx: gctx, stream: p.Stream(i), grid: uint32(grid), tile: tile, block: bt}
	defer func() {
		if err != nil {
			t.Close()
		}
	}()
	err = t.do(func() error {
		var err error
		if t.mod, err = driver.ModuleLoadData(cm.CUBIN()); err != nil {
			return fmt.Errorf("load background tile: %w", err)
		}
		if t.fn, err = t.mod.Function(entry); err != nil {
			return err
		}
		if t.words, err = driver.MemAllocBytes(16); err != nil {
			return err
		}
		if tile.BlockBytes() != 0 {
			if t.buf, err = driver.MemAllocBytes(uint(tile.Footprint)); err != nil {
				return err
			}
			if err = t.buf.MemsetD32(0, uint(tile.Footprint/4)); err != nil {
				return err
			}
		}
		if t.yield, err = driver.NewStream(driver.StreamNonBlocking); err != nil {
			return err
		}
		if t.done, err = driver.NewEvent(driver.EventDisableTiming); err != nil {
			return err
		}
		t.spread, err = p.Verify(i)
		return err
	})
	if err != nil {
		return nil, fmt.Errorf("cudamega: open background tile: %w", err)
	}
	return t, nil
}

// do runs f with t's context current on a locked OS thread, and then
// restores the thread's previous context: a caller locked to its thread,
// as a CUDA test is, must not find the partition's context left current.
func (t *GreenTile) do(f func() error) (err error) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := t.ctx.PushCurrent(); err != nil {
		return err
	}
	defer func() {
		if _, perr := driver.CtxPopCurrent(); perr != nil && err == nil {
			err = perr
		}
	}()
	return f()
}

// BlockTime returns the measured time of one of t's blocks, the longest a
// foreground waits for t to leave an SM after [GreenTile.Yield].
func (t *GreenTile) BlockTime() BlockTime { return t.block }

// Spread returns the SMs the partition check at open ran on.
func (t *GreenTile) Spread() cudagreen.SMSpread { return t.spread }

// CTAs returns the CTAs a launch runs.
func (t *GreenTile) CTAs() int { return int(t.grid) }

// BlockFLOPs returns the FLOPs of one CTA's block.
func (t *GreenTile) BlockFLOPs() int64 {
	return t.tile.BlockFLOPs(tileThreads)
}

// BlockBytes returns the bytes one CTA's block reads, zero for a tile
// with no memory traffic. A launch that ran blocks blocks, as
// [GreenTile.Wait] reports them, read blocks·BlockBytes bytes.
func (t *GreenTile) BlockBytes() int64 {
	return t.tile.BlockBytes()
}

// Launch implements [TileDevice].
func (t *GreenTile) Launch(budget uint64) error {
	return t.do(func() error {
		if err := t.words.MemsetD32Async(0, 4, t.stream); err != nil {
			return err
		}
		words, acks, iters, maxPause := t.words, driver.DevicePtr(0), t.tile.Iters, uint64(t.tile.MaxPause)
		args := []unsafe.Pointer{unsafe.Pointer(&words), unsafe.Pointer(&acks), unsafe.Pointer(&budget), unsafe.Pointer(&iters), unsafe.Pointer(&maxPause)}
		traffic, buf, footprint, read, sleep := uint32(t.tile.Traffic), t.buf, uint64(t.tile.Footprint), t.tile.ReadBytes, t.tile.SleepNs
		if traffic != uint32(TrafficNone) {
			args = append(args, unsafe.Pointer(&traffic), unsafe.Pointer(&buf), unsafe.Pointer(&footprint), unsafe.Pointer(&read), unsafe.Pointer(&sleep))
		}
		return t.fn.LaunchKernel(driver.Dim3{X: t.grid, Y: 1, Z: 1}, driver.Dim3{X: tileThreads, Y: 1, Z: 1}, 0, t.stream, args)
	})
}

// Yield implements [TileDevice].
func (t *GreenTile) Yield() error {
	return t.do(func() error {
		return t.yield.WriteValue32(t.words+4, 1, driver.StreamWriteValueDefault)
	})
}

// Wait implements [TileDevice]. It records an event on the partition's
// stream and polls it rather than synchronize the stream, so that it
// returns when ctx ends even if the launch never does, with an error
// matching [ErrTileRunning]. The launch then still holds t's memory, and
// [GreenTile.Close] blocks until it ends.
func (t *GreenTile) Wait(ctx context.Context) (uint64, uint32, error) {
	var w [4]uint32
	if err := t.do(func() error { return t.done.Record(t.stream) }); err != nil {
		return 0, 0, fmt.Errorf("cudamega: record tile event: %w", err)
	}
	err := pollDone(ctx, func() (bool, error) {
		var ok bool
		err := t.do(func() error {
			err := t.done.Query()
			ok = err == nil
			if errors.Is(err, driver.ErrNotReady) {
				err = nil
			}
			return err
		})
		if err != nil {
			return false, fmt.Errorf("cudamega: query tile event: %w", err)
		}
		return ok, nil
	})
	if err != nil {
		return 0, 0, err
	}
	err = t.do(func() error { return t.words.CopyToHost(w[:]) })
	return uint64(w[0]), w[2], err
}

// Background returns a [TileBackground] on t with the given budget and
// solo window.
//
// A tile whose blocks do no FLOPs, as a [TrafficSleep] tile's, counts its
// work in blocks: its TileBackground has BlockFLOPs 1.
func (t *GreenTile) Background(budget uint64, window time.Duration) *TileBackground {
	w := t.BlockFLOPs()
	if w == 0 {
		w = 1
	}
	return &TileBackground{Device: t, CTAs: t.CTAs(), BlockFLOPs: w, Budget: budget, Window: window}
}

// Close frees what OpenGreenTile made.
func (t *GreenTile) Close() error {
	return t.do(func() error {
		var errs []error
		if t.done != 0 {
			errs = append(errs, t.done.Close())
		}
		if t.yield != 0 {
			errs = append(errs, t.yield.Close())
		}
		if t.words != 0 {
			errs = append(errs, t.words.Free())
		}
		if t.buf != 0 {
			errs = append(errs, t.buf.Free())
		}
		if t.mod != 0 {
			errs = append(errs, t.mod.Close())
		}
		return errors.Join(errs...)
	})
}
