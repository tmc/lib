//go:build linux

package cudalayer

import (
	"context"
	"errors"
	"fmt"
	"os"
	"runtime"
	"strconv"
	"strings"
	"testing"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudagreen"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudalock"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
	"github.com/tmc/lib/nvidia/x/stepdesc"
	"github.com/tmc/lib/nvidia/x/stepwait"
)

// The native cooperative-launch tests run with CUDALAYER_COOP_NATIVE=1
// under an inherited gpu lock, each in its own process, killed from
// outside if it outlives its budget. COOP_MODE is "full" for the whole
// device or "green" for a green context of COOP_GREEN_SMS SMs (default
// 24). A step that outlives its context deadline is a hang: the test
// exits at once without closing anything, since closing a context whose
// kernel never finishes would block too.

func coopNative(t *testing.T) (*cuda.Device, string) {
	t.Helper()
	if os.Getenv("CUDALAYER_COOP_NATIVE") != "1" {
		t.Skip("set CUDALAYER_COOP_NATIVE=1 to run on device 0")
	}
	if _, err := cudalock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native test without an inherited gpu lock: %v", err)
	}
	runtime.LockOSThread()
	t.Cleanup(runtime.UnlockOSThread)
	if err := driver.Init(0); err != nil {
		t.Fatal(err)
	}
	if err := nvrtc.Load(""); err != nil {
		t.Fatal(err)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	mode := os.Getenv("COOP_MODE")
	if mode == "" {
		mode = "full"
	}
	if mode != "full" && mode != "green" {
		t.Fatalf("COOP_MODE=%q, want full or green", mode)
	}
	return dev, mode
}

// greenPartition opens a green context of COOP_GREEN_SMS SMs on dev and
// returns it, its partition index, and the SM count the driver reports
// for it.
func greenPartition(t *testing.T, dev *cuda.Device) (*cudagreen.Partitions, int, int) {
	t.Helper()
	want := 24
	if s := os.Getenv("COOP_GREEN_SMS"); s != "" {
		var err error
		if want, err = strconv.Atoi(s); err != nil {
			t.Fatal(err)
		}
	}
	if err := cudagreen.Supported(); err != nil {
		t.Fatal(err)
	}
	raw := dev.Raw()
	major, minor, err := raw.ComputeCapability()
	if err != nil {
		t.Fatal(err)
	}
	arch := fmt.Sprintf("sm_%d%d", major, minor)
	total, g, err := cudagreen.DeviceGranularity(raw)
	if err != nil {
		t.Fatal(err)
	}
	if g.Min == 0 || g.Alignment == 0 {
		if g, err = cudagreen.DefaultGranularity(arch); err != nil {
			t.Fatal(err)
		}
	}
	if g, err = cudagreen.DeviceSplit(raw, g); err != nil {
		t.Fatal(err)
	}
	plan, err := cudagreen.ComputePlan(arch, total, g, []cudagreen.Spec{{Role: cudagreen.RoleDecode, Fraction: float64(want) / float64(total)}})
	if err != nil {
		t.Fatal(err)
	}
	parts, err := cudagreen.Open(raw, plan)
	if err != nil {
		t.Fatal(err)
	}
	res, err := parts.GreenCtx(0).DevResource(driver.DevResourceTypeSm)
	if err != nil {
		t.Fatal(err)
	}
	sms := int(res.Sm().SmCount)
	t.Logf("%s: %d SMs; green partition 0 planned %d SMs, driver reports %d", arch, total, plan.Partitions[0].SMs, sms)
	if sms != want {
		t.Fatalf("green partition holds %d SMs, want %d", sms, want)
	}
	return parts, 0, sms
}

// coopRunner builds the benchmark-weight decode runner for mode, and
// returns it with the SM count its launches may use.
func coopRunner(t *testing.T, dev *cuda.Device, mode string, cfg LlamaDecodeConfig, grid int) (*LlamaDecodeMegakernelGPU, int, error) {
	t.Helper()
	var opts []DecodeOption
	sms, err := dev.MultiprocessorCount()
	if err != nil {
		t.Fatal(err)
	}
	if mode == "green" {
		parts, i, n := greenPartition(t, dev)
		s, err := dev.NewGreenStream(parts.GreenCtx(i))
		if err != nil {
			t.Fatal(err)
		}
		if n2, err := streamSMs(s); err != nil || n2 != n {
			t.Logf("cuStreamGetDevResource on the green stream: %d SMs, %v", n2, err)
		}
		sms = n
		if grid == 0 {
			grid = n
		}
		opts = append(opts, WithDecodeStream(s, grid))
	} else if grid != 0 {
		s, err := dev.NewStream()
		if err != nil {
			t.Fatal(err)
		}
		opts = append(opts, WithDecodeStream(s, grid))
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Minute)
	defer cancel()
	r, err := NewLlamaDecodeMegakernelGPUBenchmark(ctx, dev, cfg, opts...)
	return r, sms, err
}

func coopConfig() LlamaDecodeConfig {
	cfg := Llama32_1BConfig()
	cfg.ThreadsPerCTA = 256
	cfg.MaxSeqLen = 512
	return cfg
}

// step runs one decode step with a deadline and exits the process,
// closing nothing, if the step hangs past it.
func step(t *testing.T, r *LlamaDecodeMegakernelGPU, tok int32, pos int) (int32, error) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	t0 := time.Now()
	next, err := r.StepDecode(ctx, tok, pos)
	if errors.Is(err, context.DeadlineExceeded) {
		fmt.Fprintf(os.Stderr, "HANG: step at pos %d did not finish in %v: %v\n", pos, time.Since(t0), err)
		os.Exit(3)
	}
	return next, err
}

// TestNativeCoopDecode runs COOP_STEPS (default 32) decode steps with the
// cooperative launch and requires every one to finish.
func TestNativeCoopDecode(t *testing.T) {
	dev, mode := coopNative(t)
	r, sms, err := coopRunner(t, dev, mode, coopConfig(), 0)
	if err != nil {
		t.Fatal(err)
	}
	n := 32
	if s := os.Getenv("COOP_STEPS"); s != "" {
		if n, err = strconv.Atoi(s); err != nil {
			t.Fatal(err)
		}
	}
	grid, maxGrid, rsms := r.Residency()
	t.Logf("COOP %s: grid %d CTAs x %d threads on %d SMs (device query %d), at most %d resident", mode, grid, r.cfg.ThreadsPerCTA, rsms, sms, maxGrid)
	tok := int32(1)
	// COOP_STEP_LOG names a file for each step's wall time in nanoseconds.
	var log strings.Builder
	t0 := time.Now()
	for i := range n {
		ts := time.Now()
		// Positions wrap inside MaxSeqLen, so a long run keeps stepping.
		if tok, err = step(t, r, tok, i%(r.cfg.MaxSeqLen-1)); err != nil {
			t.Fatalf("step %d: %v", i, err)
		}
		fmt.Fprintf(&log, "%d\t%d\n", i, time.Since(ts))
	}
	t.Logf("COOP %s: %d steps in %v, last token %d", mode, n, time.Since(t0), tok)
	if path := os.Getenv("COOP_STEP_LOG"); path != "" {
		if err := os.WriteFile(path, []byte(log.String()), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if err := r.Close(); err != nil {
		t.Fatal(err)
	}
}

// TestNativeCoopOversubscribed asks for more CTAs than can be resident,
// first through the runner's options, which the host must refuse before
// building anything, then past the host check, which the cooperative
// launch must refuse. Neither may hang or reach the barrier.
func TestNativeCoopOversubscribed(t *testing.T) {
	dev, mode := coopNative(t)
	cfg := coopConfig()
	r, sms, err := coopRunner(t, dev, mode, cfg, 0)
	if err != nil {
		t.Fatal(err)
	}
	maxGrid := r.maxGrid
	t.Logf("COOP %s: %d SMs hold %d CTAs of %d threads", mode, sms, maxGrid, cfg.ThreadsPerCTA)

	// The driver's check, with the host's bypassed.
	r.maxGrid = 1 << 30
	r.cfg.GridCTAs = maxGrid + 1
	t0 := time.Now()
	_, err = step(t, r, 1, 0)
	t.Logf("COOP %s driver: grid %d of %d resident: %v after %v", mode, maxGrid+1, maxGrid, err, time.Since(t0))
	// On a green stream too, with the primary context current, the
	// driver checks the grid against the green context's SMs: measured
	// on the GB10 by TestNativeCoopContextProbe.
	if !errors.Is(err, driver.ErrCooperativeLaunchTooLarge) {
		t.Fatalf("grid of %d with %d resident: %v; want driver.ErrCooperativeLaunchTooLarge", maxGrid+1, maxGrid, err)
	}
	r.maxGrid, r.cfg.GridCTAs = maxGrid, sms
	if _, err := step(t, r, 1, 0); err != nil {
		t.Fatalf("step after the refused launch: %v", err)
	}
	if err := r.Close(); err != nil {
		t.Fatal(err)
	}

	// The host's check, at construction.
	perSM := maxGrid / sms
	_, _, err = coopRunner(t, dev, mode, cfg, perSM*sms+1)
	t.Logf("COOP %s host: grid %d: %v", mode, perSM*sms+1, err)
	if !errors.Is(err, ErrInvalidConfig) {
		t.Fatalf("runner with a grid of %d, %d resident: %v; want ErrInvalidConfig", perSM*sms+1, maxGrid, err)
	}

	// The occupancy half of the host's check: a block so wide that the
	// kernel's registers may not fit one CTA per SM must either fit, and
	// run, or be refused at construction, never fail at launch.
	wide := cfg
	wide.ThreadsPerCTA = 1024
	r, _, err = coopRunner(t, dev, mode, wide, 0)
	if err != nil {
		t.Logf("COOP %s host: %d threads: %v", mode, wide.ThreadsPerCTA, err)
		if !errors.Is(err, ErrInvalidConfig) {
			t.Fatalf("runner of %d threads: %v; want it to run or ErrInvalidConfig", wide.ThreadsPerCTA, err)
		}
		return
	}
	_, err = step(t, r, 1, 0)
	t.Logf("COOP %s host: %d threads: %d resident, step: %v", mode, wide.ThreadsPerCTA, r.maxGrid, err)
	if err != nil {
		t.Fatalf("runner of %d threads built with %d resident, then its step failed: %v", wide.ThreadsPerCTA, r.maxGrid, err)
	}
	if err := r.Close(); err != nil {
		t.Fatal(err)
	}
}

// TestNativeBarrierTimeout sets a 1 µs barrier timeout, which a real
// barrier wait outlives, and requires each step to fail with
// ErrBarrierTimeout and to leave the context usable for the next.
func TestNativeBarrierTimeout(t *testing.T) {
	dev, mode := coopNative(t)
	cfg := coopConfig()
	cfg.BarrierTimeout = time.Microsecond
	r, _, err := coopRunner(t, dev, mode, cfg, 0)
	if err != nil {
		t.Fatal(err)
	}
	for i := range 3 {
		t0 := time.Now()
		_, err := step(t, r, 1, 0)
		t.Logf("COOP %s 1us: step %d: %v after %v", mode, i, err, time.Since(t0))
		var ae *AbortError
		if !errors.Is(err, ErrBarrierTimeout) || !errors.As(err, &ae) || ae.Barrier == "" {
			t.Fatalf("step %d: %v; want ErrBarrierTimeout at a named barrier", i, err)
		}
	}
	if err := r.Close(); err != nil {
		t.Fatal(err)
	}
}

const coopProbeSource = `
extern "C" __global__ void coop_probe(unsigned long long* slot, unsigned* abort, unsigned* smid, unsigned long long budget_ns) {
    unsigned id;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(id));
    if (threadIdx.x == 0u) smid[blockIdx.x] = id;
    eg_grid_barrier(slot, 1u, eg_now_ns() + budget_ns, abort, 0ull);
}

extern "C" __global__ void timer_step(unsigned long long* out) {
    unsigned long long prev = eg_now_ns(), min_step = ~0ull, steps = 0ull;
    const unsigned long long t0 = prev;
    while (eg_now_ns() - t0 < 2000000ull) {
        const unsigned long long now = eg_now_ns();
        if (now != prev) {
            if (now - prev < min_step) min_step = now - prev;
            prev = now;
            ++steps;
        }
    }
    out[0] = min_step;
    out[1] = steps;
}
`

// TestNativeCoopContextProbe settles which context a cooperative launch
// onto a green stream is checked against: it launches a small kernel
// with a bounded grid barrier onto the green stream, with the primary
// context current and with the green context current, at grids around
// the partition's and the device's resident limits, and logs whether
// the driver refused each, whether its barrier timed out, and on how many
// SMs its CTAs ran. It also measures %globaltimer's step.
func TestNativeCoopContextProbe(t *testing.T) {
	dev, _ := coopNative(t)
	cm, err := nvrtcx.Compile(stepwait.Header()+coopProbeSource, nvrtcx.WithName("coop_probe.cu"), nvrtcx.WithDeviceArch(dev))
	if err != nil {
		t.Fatal(err)
	}
	mod, err := cm.LoadModule(dev)
	if err != nil {
		t.Fatal(err)
	}
	fn, err := mod.Function("coop_probe")
	if err != nil {
		t.Fatal(err)
	}
	timer, err := mod.Function("timer_step")
	if err != nil {
		t.Fatal(err)
	}
	devSMs, err := dev.MultiprocessorCount()
	if err != nil {
		t.Fatal(err)
	}
	const threads = 256
	perSM, err := residentGrid(dev, fn, threads, 1)
	if err != nil {
		t.Fatal(err)
	}
	parts, gi, greenSMs := greenPartition(t, dev)
	gs, err := dev.NewGreenStream(parts.GreenCtx(gi))
	if err != nil {
		t.Fatal(err)
	}
	if n, err := streamSMs(gs); err != nil || n != greenSMs {
		t.Logf("PROBE cuStreamGetDevResource(green stream): %d SMs, %v", n, err)
	} else {
		t.Logf("PROBE cuStreamGetDevResource(green stream): %d SMs", n)
	}
	gctx, err := driver.CtxFromGreenCtx(parts.GreenCtx(gi))
	if err != nil {
		t.Fatal(err)
	}

	maxGrid := perSM * devSMs
	words := make([]uint32, 4+maxGrid+1)
	var buf driver.DevicePtr
	if err := dev.WithContext(func() error {
		var err error
		buf, err = driver.MemAllocBytes(uint(4 * len(words)))
		return err
	}); err != nil {
		t.Fatal(err)
	}
	slot, abort, smid := buf, buf+8, buf+16
	budget := uint64(time.Second)
	args := []unsafe.Pointer{unsafe.Pointer(&slot), unsafe.Pointer(&abort), unsafe.Pointer(&smid), unsafe.Pointer(&budget)}

	type result struct {
		launch  error
		abort   uint32
		sms     int
		elapsed time.Duration
	}
	run := func(current string, grid int) result {
		var res result
		zero := make([]uint32, len(words))
		if err := dev.WithContext(func() error { return buf.CopyFromHost(zero) }); err != nil {
			t.Fatal(err)
		}
		cfg := &driver.LaunchConfig{
			GridDim:  driver.Dim3{X: uint32(grid), Y: 1, Z: 1},
			BlockDim: driver.Dim3{X: threads, Y: 1, Z: 1},
			HStream:  gs.Raw(),
			Attrs:    []driver.LaunchAttribute{cudalaunch.CooperativeAttr(true)},
		}
		t0 := time.Now()
		switch current {
		case "primary":
			res.launch = fn.LaunchEx(cfg, args)
		case "green":
			prev, _ := driver.CtxGetCurrent()
			if err := gctx.SetCurrent(); err != nil {
				t.Fatal(err)
			}
			res.launch = fn.Raw().LaunchKernelEx(cfg, args)
			if err := prev.SetCurrent(); err != nil {
				t.Fatal(err)
			}
		}
		if res.launch != nil {
			return res
		}
		ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
		defer cancel()
		if err := gs.Synchronize(ctx); err != nil {
			fmt.Fprintf(os.Stderr, "HANG: probe %s grid %d: %v\n", current, grid, err)
			os.Exit(3)
		}
		res.elapsed = time.Since(t0)
		if err := dev.WithContext(func() error { return buf.CopyToHost(words) }); err != nil {
			t.Fatal(err)
		}
		res.abort = words[2]
		seen := map[uint32]bool{}
		for _, id := range words[4 : 4+grid] {
			seen[id] = true
		}
		res.sms = len(seen)
		return res
	}
	t.Logf("PROBE %d SMs on the device, %d in the green partition, %d CTAs of %d threads per SM", devSMs, greenSMs, perSM, threads)
	for _, current := range []string{"primary", "green"} {
		for _, grid := range []int{perSM * greenSMs, perSM*greenSMs + 1, perSM * devSMs, perSM*devSMs + 1} {
			r := run(current, grid)
			cause := "none"
			if r.abort != 0 {
				cause = stepdesc.AbortName(r.abort)
			}
			t.Logf("PROBE current=%s grid=%d: launch err=%v abort=%s ran on %d SMs in %v", current, grid, r.launch, cause, r.sms, r.elapsed)
		}
	}

	out := make([]uint64, 2)
	var tb driver.DevicePtr
	if err := dev.WithContext(func() error {
		var err error
		tb, err = driver.MemAllocBytes(16)
		return err
	}); err != nil {
		t.Fatal(err)
	}
	if err := timer.Launch([3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, 0, 0, []unsafe.Pointer{unsafe.Pointer(&tb)}); err != nil {
		t.Fatal(err)
	}
	if err := dev.WithContext(func() error {
		if err := driver.CtxSynchronize(); err != nil {
			return err
		}
		return tb.CopyToHost(out)
	}); err != nil {
		t.Fatal(err)
	}
	t.Logf("PROBE %%globaltimer: smallest step %d ns, %d steps in 2 ms", out[0], out[1])
}
