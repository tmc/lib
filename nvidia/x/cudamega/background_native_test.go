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

const bgTimeKernel = `
extern "C" __global__ void bg_time(const unsigned int* pad, unsigned int* progress, const unsigned int* yield,
                                   unsigned int* abort, unsigned long long budget, unsigned int iters,
                                   unsigned int* sink) {
    __shared__ unsigned int stop;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    cudamega_background_role(pad, progress, yield, abort, budget, iters, acc, &stop);
    if (threadIdx.x == 0u) atomicAdd(sink, (unsigned int)acc[0]);
}
`

// TestNativeBackgroundBlockTime times the background role's block on a
// device: one CTA of 128 threads per SM, budgets of 256 and 512 blocks,
// the per-block time taken from the difference so that launch cost
// cancels. It fails if a block of CUDAMEGA_BG_ITERS (default 64)
// iterations takes more than 20 µs, the co-run limit, and, as a control
// that the mma.sync survived compilation, if doubling the iterations does
// not take between 1.5 and 2.5 times as long.
func TestNativeBackgroundBlockTime(t *testing.T) {
	if os.Getenv("CUDA_MEGA_NATIVE") != "1" && os.Getenv("CUDAMEGA_NATIVE_TEST") != "1" {
		t.Skip("native qualification opt-in: CUDA_MEGA_NATIVE=1 or CUDAMEGA_NATIVE_TEST=1")
	}
	if os.Getenv("GPU_LOCK_HELD") == "" {
		t.Fatal("CUDA_MEGA_NATIVE=1 / CUDAMEGA_NATIVE_TEST=1 requires running under the GPU lock")
	}
	if err := driver.Load(""); err != nil {
		t.Fatalf("load cuda driver: %v", err)
	}
	if err := nvrtc.Load(""); err != nil {
		t.Fatalf("load nvrtc: %v", err)
	}
	iters := uint32(64)
	if s := os.Getenv("CUDAMEGA_BG_ITERS"); s != "" {
		n, err := strconv.ParseUint(s, 10, 32)
		if err != nil || n == 0 || n > 1<<19 {
			t.Fatalf("CUDAMEGA_BG_ITERS=%q: want 1 to %d", s, 1<<19)
		}
		iters = uint32(n)
	}

	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Close()
	sms, err := dev.Attribute(driver.DevAttrMultiprocessorCount)
	if err != nil {
		t.Fatal(err)
	}
	target := os.Getenv("CUDA_MEGA_NATIVE_ARCH")
	if target == "" {
		major, minor, err := dev.ComputeCapability()
		if err != nil {
			t.Fatal(err)
		}
		target = fmt.Sprintf("sm_%d%d", major, minor)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	cm, err := compilePartitionedKernel(ctx, backgroundSource+bgTimeKernel, target)
	if err != nil {
		t.Fatal(err)
	}
	mod, err := cm.LoadModule(dev)
	if err != nil {
		t.Fatal(err)
	}
	defer mod.Close()
	kernel, err := mod.Function("bg_time")
	if err != nil {
		t.Fatal(err)
	}

	pad := make([]uint32, BackgroundPadWords)
	for i := range pad {
		pad[i] = 0x3f803f80
	}
	dPad, err := cudamem.Alloc[uint32](dev, len(pad))
	if err != nil {
		t.Fatal(err)
	}
	defer dPad.Free()
	if err := dPad.CopyFromHost(pad); err != nil {
		t.Fatal(err)
	}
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
		pPad, pWords := dPad.Ptr(), dWords.Ptr()
		pProgress, pYield, pAbort, pSink := pWords, pWords+4, pWords+8, pWords+12
		args := []unsafe.Pointer{
			unsafe.Pointer(&pPad), unsafe.Pointer(&pProgress), unsafe.Pointer(&pYield),
			unsafe.Pointer(&pAbort), unsafe.Pointer(&budget), unsafe.Pointer(&iters), unsafe.Pointer(&pSink),
		}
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
	if one > 20*time.Microsecond {
		t.Errorf("a block of %d iters takes %v, over the 20 µs co-run limit", iters, one)
	}
	if r := float64(two) / float64(one); r < 1.5 || r > 2.5 {
		t.Errorf("doubling iters scaled the block time by %.2f, want 1.5 to 2.5: the mma.sync may have been compiled away", r)
	}
}
