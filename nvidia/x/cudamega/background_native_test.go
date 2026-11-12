package cudamega

import (
	"context"
	"fmt"
	"os"
	"slices"
	"strconv"
	"testing"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudamem"
)

// TestNativeBackgroundBlockTime times the background role's block on a
// device: one CTA of 128 threads per SM, budgets of 256 and 512 blocks,
// the per-block time taken from the difference so that launch cost
// cancels. It fails if a block of CUDAMEGA_BG_ITERS (default 64)
// iterations takes more than 20 µs, the co-run limit, and, as a control
// that the mma.sync survived compilation, if doubling the iterations does
// not take between 1.5 and 2.5 times as long.
func TestNativeBackgroundBlockTime(t *testing.T) {
	requireNative(t)
	iters := uint32(64)
	if s := os.Getenv("CUDAMEGA_BG_ITERS"); s != "" {
		n, err := strconv.ParseUint(s, 10, 32)
		if err != nil || n == 0 || n > 1<<19 {
			t.Fatalf("CUDAMEGA_BG_ITERS=%q: want 1 to %d", s, 1<<19)
		}
		iters = uint32(n)
	}
	nd := openNativeBackground(t, BackgroundKernelSource(), BackgroundKernelEntry)
	dev, stream, sms, target, ctx, kernel := nd.dev, nd.stream, nd.sms, nd.target, nd.ctx, nd.kernel

	// words: progress, yield, abort, sink
	dWords, err := cudamem.Alloc[uint32](dev, 4)
	if err != nil {
		t.Fatal(err)
	}
	defer dWords.Free()

	timer, err := cuda.NewEventTimer(dev, []*cuda.Stream{stream})
	if err != nil {
		t.Fatal(err)
	}
	defer timer.Close()

	run := func(budget uint64, iters uint32) time.Duration {
		t.Helper()
		if err := dWords.CopyFromHost(make([]uint32, 4)); err != nil {
			t.Fatal(err)
		}
		pWords, acks, maxPause := dWords.Ptr(), driver.DevicePtr(0), uint64(time.Second)
		args := []unsafe.Pointer{unsafe.Pointer(&pWords), unsafe.Pointer(&acks), unsafe.Pointer(&budget), unsafe.Pointer(&iters), unsafe.Pointer(&maxPause)}
		d, err := timer.Measure(func() error {
			return stream.WithHandle(func(s driver.Stream) error {
				return kernel.Launch([3]uint32{uint32(sms), 1, 1}, [3]uint32{128, 1, 1}, 0, s, args)
			})
		})
		if err != nil {
			t.Fatal(err)
		}
		if err := stream.Synchronize(ctx); err != nil {
			t.Fatal(err)
		}
		words := make([]uint32, 4)
		if err := dWords.CopyToHost(words); err != nil {
			t.Fatal(err)
		}
		if want := uint32(sms) * uint32(budget); words[0] != want {
			t.Fatalf("budget %d: progress %d, want %d", budget, words[0], want)
		}
		return d
	}
	perBlock := func(iters uint32) time.Duration {
		run(256, iters) // warm up
		var ds []time.Duration
		for range 5 {
			ds = append(ds, run(512, iters)-run(256, iters))
		}
		slices.Sort(ds)
		return ds[len(ds)/2] / 256
	}
	one, two := perBlock(iters), perBlock(2*iters)
	t.Logf("%s, %d SMs: %d iters %v per block, %d iters %v per block", target, sms, iters, one, 2*iters, two)
	for _, b := range []BlockTime{
		{BackgroundTile{Iters: iters}.BlockKey(nd.nvrtc, target, sms), one},
		{BackgroundTile{Iters: 2 * iters}.BlockKey(nd.nvrtc, target, sms), two},
	} {
		t.Logf("row: {BlockKey{Kernel: %q, NVRTC: %q, Arch: %q, SMs: %d, Iters: %d}, %d * time.Nanosecond},",
			b.Kernel, b.NVRTC, b.Arch, b.SMs, b.Iters, b.Time.Nanoseconds())
	}
	if one > 20*time.Microsecond {
		t.Errorf("a block of %d iters takes %v, over the 20 µs co-run limit", iters, one)
	}
	if r := float64(two) / float64(one); r < 1.5 || r > 2.5 {
		t.Errorf("doubling iters scaled the block time by %.2f, want 1.5 to 2.5: the mma.sync may have been compiled away", r)
	}
}

// A nativeBackground is a device with a background kernel loaded.
type nativeBackground struct {
	dev    *cuda.Device
	stream *cuda.Stream
	sms    int
	target string
	nvrtc  string // NVRTC version, as BlockKey records it
	ctx    context.Context
	kernel *cuda.Kernel
}

// openNativeBackground checks the native test gates, compiles src for
// device 0 and loads its entry point, closing everything at t's cleanup.
func openNativeBackground(t *testing.T, src, entry string) nativeBackground {
	t.Helper()
	requireNative(t)
	if err := driver.Load(""); err != nil {
		t.Fatalf("load cuda driver: %v", err)
	}
	if err := nvrtc.Load(""); err != nil {
		t.Fatalf("load nvrtc: %v", err)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { dev.Close() })
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { stream.Close() })
	sms, err := dev.Attribute(driver.DevAttrMultiprocessorCount)
	if err != nil {
		t.Fatal(err)
	}
	target := nativeArch(t, dev)
	version, err := NVRTCVersion()
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	t.Cleanup(cancel)
	cm, err := compilePartitionedKernel(ctx, src, target)
	if err != nil {
		t.Fatal(err)
	}
	mod, err := cm.LoadModule(dev)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { mod.Close() })
	kernel, err := mod.Function(entry)
	if err != nil {
		t.Fatal(err)
	}
	return nativeBackground{dev: dev, stream: stream, sms: int(sms), target: target, nvrtc: version, ctx: ctx, kernel: kernel}
}

// TestNativeBackgroundTrafficBlockTime times a block of a tile with
// traffic, [BackgroundTrafficKernelSource], as
// TestNativeBackgroundBlockTime times the compute-only tile, and logs the
// per-block time, the read bandwidth over all CTAs, and the blockTimes
// row to record. The tile is chosen by
//
//	CUDAMEGA_BG_TRAFFIC    sleep, l2 or dram
//	CUDAMEGA_BG_ITERS      mma.sync per warp per block (default 64; 0 for sleep)
//	CUDAMEGA_BG_FOOTPRINT  read buffer bytes (default 4 MiB for l2, 1.5 GiB for dram)
//	CUDAMEGA_BG_READ_BYTES bytes per CTA per block (default 16384)
//	CUDAMEGA_BG_SLEEP_NS   nanoseconds per block (default 10000)
//
// As a control that the second phase ran, a sleep block must take within
// 20% of its sleep, and doubling ReadBytes must make a block at least 10%
// longer.
func TestNativeBackgroundTrafficBlockTime(t *testing.T) {
	requireNative(t)
	env := func(name string, def uint64) uint64 {
		t.Helper()
		s := os.Getenv(name)
		if s == "" {
			return def
		}
		n, err := strconv.ParseUint(s, 10, 64)
		if err != nil {
			t.Fatalf("%s=%q: %v", name, s, err)
		}
		return n
	}
	var tile BackgroundTile
	switch s := os.Getenv("CUDAMEGA_BG_TRAFFIC"); s {
	case "sleep":
		tile = BackgroundTile{Traffic: TrafficSleep, Iters: uint32(env("CUDAMEGA_BG_ITERS", 0)), SleepNs: uint32(env("CUDAMEGA_BG_SLEEP_NS", 10000))}
	case "l2":
		tile = BackgroundTile{Traffic: TrafficL2, Footprint: int64(env("CUDAMEGA_BG_FOOTPRINT", 4<<20))}
	case "dram":
		tile = BackgroundTile{Traffic: TrafficDRAM, Footprint: int64(env("CUDAMEGA_BG_FOOTPRINT", 3<<29))}
	case "":
		t.Skip("set CUDAMEGA_BG_TRAFFIC to sleep, l2 or dram")
	default:
		t.Fatalf("CUDAMEGA_BG_TRAFFIC=%q: want sleep, l2 or dram", s)
	}
	if tile.Traffic != TrafficSleep {
		tile.Iters = uint32(env("CUDAMEGA_BG_ITERS", 64))
		tile.ReadBytes = uint32(env("CUDAMEGA_BG_READ_BYTES", 16384))
	}
	nd := openNativeBackground(t, BackgroundTrafficKernelSource(), BackgroundTrafficKernelEntry)
	// Return any lines another context left persisting in L2 to normal,
	// so that they neither warm this tile's reads nor shrink the L2 it
	// reads from.
	if err := nd.dev.WithContext(driver.CtxResetPersistingL2Cache); err != nil {
		t.Fatalf("reset persisting L2 lines: %v", err)
	}
	tile, err := tile.norm()
	if err != nil {
		t.Fatal(err)
	}
	if err := tile.checkGrid(nd.sms); err != nil {
		t.Fatal(err)
	}
	double := tile
	double.ReadBytes *= 2
	if tile.BlockBytes() != 0 {
		if _, err := double.norm(); err != nil {
			t.Fatalf("control with ReadBytes doubled: %v", err)
		}
		if err := double.checkGrid(nd.sms); err != nil {
			t.Fatalf("control with ReadBytes doubled: %v", err)
		}
	}

	words, err := cudamem.Alloc[uint32](nd.dev, 4)
	if err != nil {
		t.Fatal(err)
	}
	defer words.Free()
	var buf driver.DevicePtr
	if tile.Footprint != 0 {
		b, err := cudamem.Alloc[uint32](nd.dev, int(tile.Footprint/4))
		if err != nil {
			t.Fatal(err)
		}
		defer b.Free()
		buf = b.Ptr()
		if err := nd.stream.WithHandle(func(s driver.Stream) error {
			return buf.MemsetD32Async(1, uint(tile.Footprint/4), s)
		}); err != nil {
			t.Fatal(err)
		}
	}
	timer, err := cuda.NewEventTimer(nd.dev, []*cuda.Stream{nd.stream})
	if err != nil {
		t.Fatal(err)
	}
	defer timer.Close()

	run := func(budget uint64, tile BackgroundTile) time.Duration {
		t.Helper()
		if err := words.CopyFromHost(make([]uint32, 4)); err != nil {
			t.Fatal(err)
		}
		pWords, acks, maxPause := words.Ptr(), driver.DevicePtr(0), uint64(time.Second)
		traffic, footprint := uint32(tile.Traffic), uint64(tile.Footprint)
		args := []unsafe.Pointer{
			unsafe.Pointer(&pWords), unsafe.Pointer(&acks), unsafe.Pointer(&budget), unsafe.Pointer(&tile.Iters),
			unsafe.Pointer(&maxPause), unsafe.Pointer(&traffic), unsafe.Pointer(&buf), unsafe.Pointer(&footprint),
			unsafe.Pointer(&tile.ReadBytes), unsafe.Pointer(&tile.SleepNs),
		}
		d, err := timer.Measure(func() error {
			return nd.stream.WithHandle(func(s driver.Stream) error {
				return nd.kernel.Launch([3]uint32{uint32(nd.sms), 1, 1}, [3]uint32{tileThreads, 1, 1}, 0, s, args)
			})
		})
		if err != nil {
			t.Fatal(err)
		}
		if err := nd.stream.Synchronize(nd.ctx); err != nil {
			t.Fatal(err)
		}
		w := make([]uint32, 4)
		if err := words.CopyToHost(w); err != nil {
			t.Fatal(err)
		}
		if want := uint32(nd.sms) * uint32(budget); w[0] != want {
			t.Fatalf("budget %d: progress %d, want %d", budget, w[0], want)
		}
		return d
	}
	perBlock := func(tile BackgroundTile) time.Duration {
		run(256, tile) // warm up
		var ds []time.Duration
		for range 5 {
			ds = append(ds, run(512, tile)-run(256, tile))
		}
		slices.Sort(ds)
		return ds[len(ds)/2] / 256
	}
	one := perBlock(tile)
	key := tile.BlockKey(nd.nvrtc, nd.target, nd.sms)
	t.Logf("%v: %v per block", key, one)
	t.Logf("row: {BlockKey{Kernel: %q, NVRTC: %q, Arch: %q, SMs: %d, Iters: %d, Traffic: %#v, Footprint: %d, ReadBytes: %d, SleepNs: %d}, %d * time.Nanosecond},",
		key.Kernel, key.NVRTC, key.Arch, key.SMs, key.Iters, key.Traffic, key.Footprint, key.ReadBytes, key.SleepNs, one.Nanoseconds())
	if tile.Traffic == TrafficSleep {
		if r := float64(one) / float64(tile.SleepNs); r < 0.8 || r > 1.2 {
			t.Errorf("a block sleeping %d ns takes %v, %.2f times as long: want 0.8 to 1.2", tile.SleepNs, one, r)
		}
		return
	}
	bw := func(d time.Duration, read uint32) float64 {
		return float64(nd.sms) * float64(read) / d.Seconds() / 1e9
	}
	two := perBlock(double)
	t.Logf("%d bytes per CTA per block: %v per block, %.1f GB/s; %d bytes: %v per block, %.1f GB/s",
		tile.ReadBytes, one, bw(one, tile.ReadBytes), double.ReadBytes, two, bw(two, double.ReadBytes))
	if r := float64(two) / float64(one); r < 1.1 {
		t.Errorf("doubling ReadBytes scaled the block time by %.2f, want at least 1.1: the reads may not have run", r)
	}
}

// requireNative skips t unless CUDAMEGA_NATIVE_TEST=1, the package's one
// opt-in for tests that need a device, and fails it outside the GPU lock.
func requireNative(t *testing.T) {
	t.Helper()
	if os.Getenv("CUDAMEGA_NATIVE_TEST") != "1" {
		t.Skip("native qualification opt-in: CUDAMEGA_NATIVE_TEST=1")
	}
	// The lock exports the holder's pid, not "1".
	if os.Getenv("GPU_LOCK_HELD") == "" {
		t.Fatal("CUDAMEGA_NATIVE_TEST=1 requires running under the GPU lock")
	}
}

// nativeArch returns the target to compile for dev:
// CUDA_MEGA_NATIVE_ARCH if set, else dev's sm_XY, the target that keys
// the block times.
func nativeArch(t *testing.T, dev *cuda.Device) string {
	t.Helper()
	if target := os.Getenv("CUDA_MEGA_NATIVE_ARCH"); target != "" {
		return target
	}
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatal(err)
	}
	return fmt.Sprintf("sm_%d%d", major, minor)
}
