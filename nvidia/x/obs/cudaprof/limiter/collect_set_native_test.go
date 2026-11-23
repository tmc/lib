//go:build linux

package limiter_test

import (
	"errors"
	"os"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
)

// hardwareEnv gates the device tests that record nothing. They must run
// under gpu-lock.
const hardwareEnv = "LIB_CUDA_HARDWARE_TEST"

// twoKernels loads the planted source as two modules and returns one
// kernel of each, as the stages of a two-kernel candidate would be.
func twoKernels(t *testing.T, dev *cuda.Device) []limiter.Kernel {
	t.Helper()
	sms, err := dev.Attribute(driver.DevAttrMultiprocessorCount)
	if err != nil {
		t.Fatal(err)
	}
	sink, err := cuda.Alloc[float32](dev, 1<<22)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { sink.Close() })
	kernel := func(name string, grid int, iters int32) limiter.Kernel {
		cm, err := nvrtc.Compile(plantedSource, nvrtc.WithDeviceArch(dev), nvrtc.WithNoCache())
		if err != nil {
			t.Fatal(err)
		}
		mod, err := cm.Load(dev)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { dev.WithContext(mod.Close) })
		var f driver.Function
		if err := dev.WithContext(func() (err error) { f, err = mod.Function(name); return err }); err != nil {
			t.Fatal(err)
		}
		return limiter.Kernel{
			Name:   name,
			Launch: limiter.Launch{Grid: [3]int{grid, 1, 1}, Block: [3]int{256, 1, 1}},
			Run: func() error {
				return cuda.RawKernel(f).Grid(uint32(grid), 1, 1).Block(256, 1, 1).Launch(sink, iters)
			},
		}
	}
	return []limiter.Kernel{
		kernel("fma_ilp", sms*12, 4096),
		kernel("fma_chain", sms*4, 1<<15),
	}
}

// attributed returns the PC samples in attributed to its kernel.
func attributed(in *limiter.Input) uint64 {
	var n uint64
	for _, s := range in.Stalls {
		n += s
	}
	return n
}

// TestNativeCollectTwoKernels collects two kernels of one candidate in one
// process. Each must come back with counters, PC samples attributed to it,
// and a verdict.
func TestNativeCollectTwoKernels(t *testing.T) {
	if os.Getenv(hardwareEnv) != "1" {
		t.Skipf("set %s=1 under gpu-lock", hardwareEnv)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()
	for i, k := range twoKernels(t, dev) {
		in, err := limiter.Collect(dev, k, limiter.Options{})
		if err != nil {
			t.Errorf("kernel %d %s: %v", i, k.Name, err)
			continue
		}
		v, err := limiter.Diagnose(*in)
		if err != nil {
			t.Errorf("kernel %d %s: diagnose: %v", i, k.Name, err)
			continue
		}
		t.Logf("kernel %d %s: %s (%.2f), %d samples, %d attributed, %d metrics", i, k.Name, v.Limiter, v.Confidence, in.Cost.Samples, attributed(in), len(in.Metrics))
		if attributed(in) == 0 {
			t.Errorf("kernel %d %s: none of %d PC samples attributed to it", i, k.Name, in.Cost.Samples)
		}
		if len(in.Metrics) == 0 {
			t.Errorf("kernel %d %s: no counters", i, k.Name)
		}
	}
}

// TestNativeCollectAfterRangeProfiler collects a kernel after another
// user of the process has queried range counter availability, as making a
// cuptix plan does. The kernel must still get PC samples attributed to it.
func TestNativeCollectAfterRangeProfiler(t *testing.T) {
	if os.Getenv(hardwareEnv) != "1" {
		t.Skipf("set %s=1 under gpu-lock", hardwareEnv)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()
	if _, err := cuptix.RangeCounterAvailability(dev, 16<<20); err != nil {
		t.Fatal(err)
	}
	k := twoKernels(t, dev)[0]
	in, err := limiter.Collect(dev, k, limiter.Options{})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%s: %d samples, %d attributed, %d metrics", k.Name, in.Cost.Samples, attributed(in), len(in.Metrics))
	if attributed(in) == 0 {
		t.Errorf("%s: none of %d PC samples attributed to it", k.Name, in.Cost.Samples)
	}
}

// TestNativeCollectAll collects two kernels as one set, twice. Each Input
// must be its kernel's, with counters and PC samples attributed to it.
func TestNativeCollectAll(t *testing.T) {
	if os.Getenv(hardwareEnv) != "1" {
		t.Skipf("set %s=1 under gpu-lock", hardwareEnv)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()
	ks := twoKernels(t, dev)
	for rep := range 2 {
		ins, err := limiter.CollectAll(dev, ks, limiter.Options{})
		if err != nil {
			t.Fatalf("rep %d: %v", rep, err)
		}
		if len(ins) != len(ks) {
			t.Fatalf("rep %d: %d inputs for %d kernels", rep, len(ins), len(ks))
		}
		for i, in := range ins {
			t.Logf("rep %d kernel %d %s: %d samples, %d attributed, %d metrics, kernel %.1f us", rep, i, in.Kernel, in.Cost.Samples, attributed(in), len(in.Metrics), in.Cost.KernelNs/1e3)
			if in.Kernel != ks[i].Name {
				t.Errorf("rep %d: input %d is of %s, want %s", rep, i, in.Kernel, ks[i].Name)
			}
			if attributed(in) == 0 {
				t.Errorf("rep %d kernel %d %s: none of %d PC samples attributed to it", rep, i, in.Kernel, in.Cost.Samples)
			}
			if len(in.Metrics) == 0 {
				t.Errorf("rep %d kernel %d %s: no counters", rep, i, in.Kernel)
			}
		}
	}
}

// TestNativeCollectUnattributed collects kernels PC sampling attributes
// nothing to. Each must be an error wrapping ErrUnattributed, never an
// Input without stall counts.
func TestNativeCollectUnattributed(t *testing.T) {
	if os.Getenv(hardwareEnv) != "1" {
		t.Skipf("set %s=1 under gpu-lock", hardwareEnv)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()
	ks := twoKernels(t, dev)
	// The first collection attaches CUPTI and is the positive control.
	in, err := limiter.Collect(dev, ks[0], limiter.Options{})
	if err != nil {
		t.Fatal(err)
	}
	if attributed(in) == 0 {
		t.Fatalf("%s: none of %d PC samples attributed to it", ks[0].Name, in.Cost.Samples)
	}

	t.Run("WrongName", func(t *testing.T) {
		k := ks[0]
		k.Name = "not_the_entry_symbol"
		in, err := limiter.Collect(dev, k, limiter.Options{})
		if !errors.Is(err, limiter.ErrUnattributed) {
			t.Fatalf("input %+v, error %v; want an error wrapping ErrUnattributed", in, err)
		}
		t.Log(err)
	})
	t.Run("RanUnsampled", func(t *testing.T) {
		k := ks[1]
		err := dev.WithContext(func() error {
			if err := k.Run(); err != nil {
				return err
			}
			return driver.CtxSynchronize()
		})
		if err != nil {
			t.Fatal(err)
		}
		in, err := limiter.Collect(dev, k, limiter.Options{})
		if !errors.Is(err, limiter.ErrUnattributed) {
			t.Fatalf("input %+v, error %v; want an error wrapping ErrUnattributed", in, err)
		}
		t.Log(err)
	})
}
