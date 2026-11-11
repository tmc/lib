//go:build linux

package corun

import (
	"context"
	"errors"
	"fmt"
	"runtime"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudagreen"
	"github.com/tmc/lib/nvidia/x/cudamega"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

var _ TileDevice = (*GreenTile)(nil)

// tileThreads is the CTA size of a [GreenTile]: four warps.
const tileThreads = 128

// A GreenTile is a [TileDevice] that runs cudamega's background tile on
// one partition of a [cudagreen.Partitions], one CTA per SM, with
// tile.Iters mma.sync per warp per block. The yield word is set with a
// stream memory write on a second stream, which needs no SM.
//
// TODO: check from the device that the partition held, with the SM probe
// in cudagreen from work/gpuos-ceilings (a3b476c91, queued for b13), once
// it is on this branch. Until then a tile that ran on every SM, as a graph
// node given a green context can, is not detected here.
type GreenTile struct {
	ctx    driver.Context
	stream driver.Stream // the partition's stream
	yield  driver.Stream // for the yield write
	mod    driver.Module
	fn     driver.Function
	words  driver.DevicePtr // progress, yield, abort, accumulator sum
	grid   uint32
	iters  uint32
}

// OpenTile compiles the background tile for dev and loads it in partition
// i of p.
func OpenTile(dev driver.Device, p *cudagreen.Partitions, i int, tile cudamega.BackgroundTile) (_ *GreenTile, err error) {
	if i < 0 || i >= len(p.Plan.Partitions) {
		return nil, fmt.Errorf("corun: partition %d of %d", i, len(p.Plan.Partitions))
	}
	if tile.Iters == 0 {
		tile.Iters = 64
	}
	if tile.Iters > 1<<20 {
		return nil, fmt.Errorf("corun: background tile iters %d over %d", tile.Iters, 1<<20)
	}
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		return nil, fmt.Errorf("corun: compute capability: %w", err)
	}
	cm, err := nvrtcx.Compile(cudamega.BackgroundKernelSource(), nvrtcx.WithName("background_tile.cu"), nvrtcx.WithArch(major, minor))
	if err != nil {
		return nil, fmt.Errorf("corun: compile background tile: %w", err)
	}
	ctx, err := driver.CtxFromGreenCtx(p.GreenCtx(i))
	if err != nil {
		return nil, fmt.Errorf("corun: green context %d: %w", i, err)
	}
	t := &GreenTile{ctx: ctx, stream: p.Stream(i), grid: uint32(p.Plan.Partitions[i].Grid(1)), iters: tile.Iters}
	defer func() {
		if err != nil {
			t.Close()
		}
	}()
	err = t.do(func() error {
		var err error
		if t.mod, err = driver.ModuleLoadData([]byte(cm.PTX())); err != nil {
			return fmt.Errorf("load background tile: %w", err)
		}
		if t.fn, err = t.mod.Function(cudamega.BackgroundKernelEntry); err != nil {
			return err
		}
		if t.words, err = driver.MemAllocBytes(16); err != nil {
			return err
		}
		t.yield, err = driver.NewStream(driver.StreamNonBlocking)
		return err
	})
	if err != nil {
		return nil, fmt.Errorf("corun: open background tile: %w", err)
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

// CTAs returns the CTAs a launch runs.
func (t *GreenTile) CTAs() int { return int(t.grid) }

// BlockFLOPs returns the FLOPs of one CTA's block.
func (t *GreenTile) BlockFLOPs() int64 {
	return cudamega.BackgroundTile{Iters: t.iters}.BlockFLOPs(tileThreads)
}

// Launch implements [TileDevice].
func (t *GreenTile) Launch(budget uint64) error {
	return t.do(func() error {
		if err := t.words.MemsetD32Async(0, 4, t.stream); err != nil {
			return err
		}
		words, iters := t.words, t.iters
		args := []unsafe.Pointer{unsafe.Pointer(&words), unsafe.Pointer(&budget), unsafe.Pointer(&iters)}
		return t.fn.LaunchKernel(driver.Dim3{X: t.grid, Y: 1, Z: 1}, driver.Dim3{X: tileThreads, Y: 1, Z: 1}, 0, t.stream, args)
	})
}

// Yield implements [TileDevice].
func (t *GreenTile) Yield() error {
	return t.do(func() error {
		return t.yield.WriteValue32(t.words+4, 1, driver.StreamWriteValueDefault)
	})
}

// Wait implements [TileDevice].
func (t *GreenTile) Wait(ctx context.Context) (uint64, uint32, error) {
	var w [4]uint32
	err := t.do(func() error {
		if err := ctx.Err(); err != nil {
			return err
		}
		if err := t.stream.Synchronize(); err != nil {
			return err
		}
		return t.words.CopyToHost(w[:])
	})
	return uint64(w[0]), w[2], err
}

// Background returns a [TileBackground] on t with the given budget and
// solo window.
func (t *GreenTile) Background(budget uint64, window time.Duration) *TileBackground {
	return &TileBackground{Device: t, CTAs: t.CTAs(), BlockFLOPs: t.BlockFLOPs(), Budget: budget, Window: window}
}

// Close frees what OpenTile made.
func (t *GreenTile) Close() error {
	return t.do(func() error {
		var errs []error
		if t.yield != 0 {
			errs = append(errs, t.yield.Close())
		}
		if t.words != 0 {
			errs = append(errs, t.words.Free())
		}
		if t.mod != 0 {
			errs = append(errs, t.mod.Close())
		}
		return errors.Join(errs...)
	})
}

// GreenStream returns a stream in partition i of p, for a foreground to
// launch on, such as with cudalayer.WithDecodeStream, and the SM count
// the partition's green context reports, which sizes a persistent grid to
// it. dev must be the device p was opened on. The caller closes the stream
// before p.
//
// TODO: check with an SM probe that work on the stream stays in the
// partition, as for OpenTile.
func GreenStream(dev *cuda.Device, p *cudagreen.Partitions, i int) (*cuda.Stream, int, error) {
	sms, err := PartitionSMs(p, i)
	if err != nil {
		return nil, 0, err
	}
	s, err := dev.NewGreenStream(p.GreenCtx(i))
	if err != nil {
		return nil, 0, fmt.Errorf("corun: green stream for partition %d: %w", i, err)
	}
	return s, sms, nil
}

// PartitionSMs returns the SM count that partition i's green context
// reports to the driver, not the count p's plan asked for.
func PartitionSMs(p *cudagreen.Partitions, i int) (int, error) {
	if i < 0 || i >= len(p.Plan.Partitions) {
		return 0, fmt.Errorf("corun: partition %d of %d", i, len(p.Plan.Partitions))
	}
	res, err := p.GreenCtx(i).DevResource(driver.DevResourceTypeSm)
	if err != nil {
		return 0, fmt.Errorf("corun: partition %d sm resource: %w", i, err)
	}
	return int(res.Sm().SmCount), nil
}
