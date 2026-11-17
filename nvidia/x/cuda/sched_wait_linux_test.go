//go:build linux

package cuda_test

import (
	"fmt"
	"math/rand"
	"os"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
)

// cpuTime returns the CPU time of clock (CLOCK_THREAD_CPUTIME_ID or
// CLOCK_PROCESS_CPUTIME_ID).
func cpuTime(t *testing.T, clock uintptr) time.Duration {
	var ts syscall.Timespec
	if _, _, errno := syscall.Syscall(syscall.SYS_CLOCK_GETTIME, clock, uintptr(unsafe.Pointer(&ts)), 0); errno != 0 {
		t.Fatalf("clock_gettime(%d): %v", clock, errno)
	}
	return time.Duration(ts.Nano())
}

const (
	clockProcessCPU = 2
	clockThreadCPU  = 3
)

// schedContext is a context created with explicit scheduling flags and the
// spin kernel loaded into it.
type schedContext struct {
	ctx        driver.Context
	mod        driver.Module
	fn         driver.Function
	stream     driver.Stream
	start, end driver.Event
}

func newSchedContext(t *testing.T, dev *cuda.Device, flags driver.CtxFlags, image []byte) *schedContext {
	c := new(schedContext)
	var err error
	if c.ctx, err = driver.NewContext(dev.Raw(), flags); err != nil {
		t.Fatalf("NewContext(%#x): %v", flags, err)
	}
	t.Cleanup(func() {
		if err := c.ctx.SetCurrent(); err != nil {
			t.Error(err)
			return
		}
		for _, fn := range []func() error{c.start.Close, c.end.Close, c.stream.Close, c.mod.Close, c.ctx.Close} {
			if err := fn(); err != nil {
				t.Error(err)
			}
		}
	})
	if c.mod, err = driver.ModuleLoadData(image); err != nil {
		t.Fatal(err)
	}
	if c.fn, err = c.mod.Function("spin"); err != nil {
		t.Fatal(err)
	}
	if c.stream, err = driver.NewStream(driver.StreamNonBlocking); err != nil {
		t.Fatal(err)
	}
	if c.start, err = driver.NewEvent(driver.EventDefault); err != nil {
		t.Fatal(err)
	}
	if c.end, err = driver.NewEvent(driver.EventDefault); err != nil {
		t.Fatal(err)
	}
	return c
}

// TestStreamSynchronizeSchedFlags measures the blocking wait under the
// default scheduling flags (CU_CTX_SCHED_AUTO) and under
// CU_CTX_SCHED_BLOCKING_SYNC: the excess of host time over device span and
// the CPU time spent per wait. It runs only with CUDA_SCHED_AB=1;
// CUDA_SCHED_SEED fixes the order and CUDA_SCHED_OUT names a file for the
// raw samples. It measures and reports; it has no pass rule.
func TestStreamSynchronizeSchedFlags(t *testing.T) {
	if os.Getenv("CUDA_SCHED_AB") != "1" {
		t.Skip("set CUDA_SCHED_AB=1 to run the scheduling flag comparison")
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	dev := cudatest.RequireDevice(t)
	owners := cuda.NewTestOwners(t)
	owners.Add("device", dev.Close)
	previous, err := driver.CtxGetCurrent()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := previous.SetCurrent(); err != nil {
			t.Error(err)
		}
	})
	pflags, active, err := dev.Raw().PrimaryCtxGetState()
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("primary context flags %#x active %d, GOMAXPROCS %d, NumCPU %d", pflags, active, runtime.GOMAXPROCS(0), runtime.NumCPU())
	cm, err := nvrtc.Compile(spinSource, nvrtc.WithDeviceArch(dev))
	if err != nil {
		t.Fatal(err)
	}
	image := cm.CUBIN()
	if len(image) == 0 {
		image = []byte(cm.PTX() + "\x00")
	}
	arms := []struct {
		name string
		c    *schedContext
	}{
		{"auto", newSchedContext(t, dev, driver.CtxSchedAuto, image)},
		{"blocksync", newSchedContext(t, dev, driver.CtxSchedBlockingSync, image)},
	}
	for _, a := range arms {
		if err := a.c.ctx.SetCurrent(); err != nil {
			t.Fatal(err)
		}
		f, err := driver.CtxGetFlags()
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("arm %s: context flags %#x", a.name, f)
	}
	sizes := []time.Duration{200 * time.Microsecond, 2 * time.Millisecond, 6 * time.Millisecond, 12 * time.Millisecond, 16 * time.Millisecond}
	const n = 200

	seed := time.Now().UnixNano()
	if v := os.Getenv("CUDA_SCHED_SEED"); v != "" {
		if seed, err = strconv.ParseInt(v, 10, 64); err != nil {
			t.Fatal(err)
		}
	}
	t.Logf("seed %d", seed)
	type job struct{ arm, size int }
	var jobs []job
	for a := range arms {
		for s := range sizes {
			for range n {
				jobs = append(jobs, job{a, s})
			}
		}
	}
	rand.New(rand.NewSource(seed)).Shuffle(len(jobs), func(i, j int) { jobs[i], jobs[j] = jobs[j], jobs[i] })

	type sample struct{ excess, threadCPU, processCPU, host time.Duration }
	run := func(j job) sample {
		c := arms[j.arm].c
		if err := c.ctx.SetCurrent(); err != nil {
			t.Fatal(err)
		}
		ns := uint64(sizes[j.size])
		args := []unsafe.Pointer{unsafe.Pointer(&ns)}
		tc0, pc0 := cpuTime(t, clockThreadCPU), cpuTime(t, clockProcessCPU)
		t0 := time.Now()
		if err := c.start.Record(c.stream); err != nil {
			t.Fatal(err)
		}
		if err := c.fn.LaunchKernel(driver.Dim3{X: 1, Y: 1, Z: 1}, driver.Dim3{X: 1, Y: 1, Z: 1}, 0, c.stream, args); err != nil {
			t.Fatal(err)
		}
		if err := c.end.Record(c.stream); err != nil {
			t.Fatal(err)
		}
		if err := c.stream.Synchronize(); err != nil {
			t.Fatal(err)
		}
		host := time.Since(t0)
		tc, pc := cpuTime(t, clockThreadCPU)-tc0, cpuTime(t, clockProcessCPU)-pc0
		ms, err := c.start.ElapsedTime(c.end)
		if err != nil {
			t.Fatal(err)
		}
		span := time.Duration(float64(ms) * float64(time.Millisecond))
		return sample{host - span, tc, pc, host}
	}
	for _, s := range []int{0, 4} {
		for a := range arms {
			run(job{a, s})
		}
	}
	samples := make([][][]sample, len(arms))
	for a := range samples {
		samples[a] = make([][]sample, len(sizes))
	}
	var raw strings.Builder
	fmt.Fprintf(&raw, "# seed %d\nseq\tarm\tsize_us\thost_ns\texcess_ns\tthread_cpu_ns\tprocess_cpu_ns\n", seed)
	for i, j := range jobs {
		s := run(j)
		samples[j.arm][j.size] = append(samples[j.arm][j.size], s)
		fmt.Fprintf(&raw, "%d\t%s\t%d\t%d\t%d\t%d\t%d\n", i, arms[j.arm].name, sizes[j.size].Microseconds(), s.host, s.excess, s.threadCPU, s.processCPU)
	}
	if out := os.Getenv("CUDA_SCHED_OUT"); out != "" {
		if err := os.WriteFile(out, []byte(raw.String()), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	quantile := func(x []time.Duration, q int) time.Duration {
		x = slices.Clone(x)
		slices.Sort(x)
		return x[len(x)*q/100]
	}
	t.Logf("%-9s %6s | %-21s | %-21s | %-21s", "arm", "size", "excess med / p95", "thread CPU med / p95", "process CPU med / p95")
	for a := range arms {
		for s := range sizes {
			var ex, tc, pc []time.Duration
			for _, x := range samples[a][s] {
				ex = append(ex, x.excess)
				tc = append(tc, x.threadCPU)
				pc = append(pc, x.processCPU)
			}
			t.Logf("%-9s %6v | %9v / %9v | %9v / %9v | %9v / %9v", arms[a].name, sizes[s],
				quantile(ex, 50), quantile(ex, 95), quantile(tc, 50), quantile(tc, 95), quantile(pc, 50), quantile(pc, 95))
		}
	}
}
