//go:build linux

package limiter_test

import (
	"errors"
	"os"
	"strings"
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

// plantedKernels loads the planted source as a module of its own for each
// kernel named and returns the kernels, which no one has launched.
func plantedKernels(t *testing.T, dev *cuda.Device, launches ...plantedLaunch) []limiter.Kernel {
	t.Helper()
	sink, err := cuda.Alloc[float32](dev, 1<<22)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { sink.Close() })
	var ks []limiter.Kernel
	for _, l := range launches {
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
		if err := dev.WithContext(func() (err error) { f, err = mod.Function(l.name); return err }); err != nil {
			t.Fatal(err)
		}
		ks = append(ks, limiter.Kernel{
			Name:   l.name,
			Launch: limiter.Launch{Grid: [3]int{l.grid, 1, 1}, Block: [3]int{256, 1, 1}},
			Run: func() error {
				return cuda.RawKernel(f).Grid(uint32(l.grid), 1, 1).Block(256, 1, 1).Launch(sink, l.iters)
			},
		})
	}
	return ks
}

// A plantedLaunch is a launch of a planted kernel that takes (float*, int).
type plantedLaunch struct {
	name  string
	grid  int
	iters int32
}

// twoKernels returns two kernels of two modules, as the stages of a
// two-kernel candidate would be. The first runs about 2.5 times as long as
// the second.
func twoKernels(t *testing.T, dev *cuda.Device) []limiter.Kernel {
	t.Helper()
	sms, err := dev.Attribute(driver.DevAttrMultiprocessorCount)
	if err != nil {
		t.Fatal(err)
	}
	return plantedKernels(t, dev,
		plantedLaunch{"fma_ilp", sms * 12, 4096},
		plantedLaunch{"fma_chain", sms * 4, 1 << 15})
}

// attach attaches CUPTI to the process, as another user of the profiler
// would have, so that a kernel's first launch is one CUPTI sees.
func attach(t *testing.T, dev *cuda.Device) {
	t.Helper()
	if _, err := cuptix.RangeCounterAvailability(dev, 16<<20); err != nil {
		t.Fatal(err)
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

// TestNativeCollectAll collects two kernels as one set, twice, after CUPTI
// attached. Each Input must be its kernel's, with counters, PC samples
// attributed to it, and the sampling period its own duration chooses.
func TestNativeCollectAll(t *testing.T) {
	if os.Getenv(hardwareEnv) != "1" {
		t.Skipf("set %s=1 under gpu-lock", hardwareEnv)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()
	attach(t, dev)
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
			t.Logf("rep %d kernel %d %s: %d samples, %d attributed, %d metrics, kernel %.1f us, period %d", rep, i, in.Kernel, in.Cost.Samples, attributed(in), len(in.Metrics), in.Cost.KernelNs/1e3, in.Cost.Period)
			if in.Kernel != ks[i].Name {
				t.Errorf("rep %d: input %d is of %s, want %s", rep, i, in.Kernel, ks[i].Name)
			}
			if want := limiter.Period(limiter.Options{}, in.Cost.KernelNs, in.Launch.SMs); in.Cost.Period != want {
				t.Errorf("rep %d kernel %d %s: sampled at period %d, want %d for its %.1f us", rep, i, in.Kernel, in.Cost.Period, want, in.Cost.KernelNs/1e3)
			}
			if attributed(in) == 0 {
				t.Errorf("rep %d kernel %d %s: none of %d PC samples attributed to it", rep, i, in.Kernel, in.Cost.Samples)
			}
			if len(in.Metrics) == 0 {
				t.Errorf("rep %d kernel %d %s: no counters", rep, i, in.Kernel)
			}
		}
		// The period check above cannot tell whose period a kernel got
		// unless the two differ.
		if ins[0].Cost.Period == ins[1].Cost.Period {
			t.Errorf("rep %d: both kernels sampled at period %d; want kernels whose periods differ", rep, ins[0].Cost.Period)
		}
	}
}

// TestNativeCollectShortKernel collects, after CUPTI attached, a kernel of
// one block that runs for a few microseconds: shorter than the period of
// the session CollectAll first runs it in, which takes no sample of it. It
// must still get PC samples attributed to it.
func TestNativeCollectShortKernel(t *testing.T) {
	if os.Getenv(hardwareEnv) != "1" {
		t.Skipf("set %s=1 under gpu-lock", hardwareEnv)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()
	attach(t, dev)
	k := plantedKernels(t, dev, plantedLaunch{"fma_chain", 1, 64})[0]
	in, err := limiter.Collect(dev, k, limiter.Options{})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%s: kernel %.1f us, period %d, %d samples, %d attributed, %d metrics", k.Name, in.Cost.KernelNs/1e3, in.Cost.Period, in.Cost.Samples, attributed(in), len(in.Metrics))
	if in.Cost.KernelNs > 50e3 {
		t.Errorf("%s: kernel took %.1f us, want a short one", k.Name, in.Cost.KernelNs/1e3)
	}
	if attributed(in) == 0 {
		t.Errorf("%s: none of %d PC samples attributed to it", k.Name, in.Cost.Samples)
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
	// A kernel long enough that the first sampled launch itself takes
	// samples fails there, before any session of the kernel's own. The
	// error must still say which kernel.
	t.Run("RanUnsampledLong", func(t *testing.T) {
		sms, err := dev.Attribute(driver.DevAttrMultiprocessorCount)
		if err != nil {
			t.Fatal(err)
		}
		k := plantedKernels(t, dev, plantedLaunch{"fma_ilp", sms * 12, 1 << 18})[0]
		err = dev.WithContext(func() error {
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
		if want := "collect " + k.Name + ": pc sampling: first launches: "; !strings.HasPrefix(err.Error(), want) {
			t.Errorf("error does not begin %q", want)
		}
	})
}
