package main

import (
	"context"
	"fmt"
	"math"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/graph"
	"github.com/tmc/lib/nvidia/x/cuda/hotreload"
)

// An engine owns the device, buffers, graph and the last good kernel.
// All its methods run on one goroutine.
type engine struct {
	dev    *cuda.Device
	stream *cuda.Stream
	n      int
	a      float32
	x, y   cuda.Slice[float32]
	out    cuda.Slice[float32]
	hx, hy []float32
	hout   []float32
	events []*cuda.Event

	g    *graph.Graph
	exec *graph.Exec
	node *graph.Node

	good    *cuda.Module // module of the serving generation
	goodFn  *cuda.Kernel
	goodCfg hotreload.LaunchConfig
	recap   bool // always recapture instead of patching
	replays int
}

func newEngine(n, replays int, recap bool) (*engine, error) {
	if err := cuda.Init(); err != nil {
		return nil, fmt.Errorf("cuda init: %w", err)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		return nil, fmt.Errorf("open device: %w", err)
	}
	e := &engine{dev: dev, n: n, a: 2.5, replays: replays, recap: recap}
	if e.stream, err = dev.NewStream(); err != nil {
		return nil, fmt.Errorf("new stream: %w", err)
	}
	e.hx, e.hy, e.hout = make([]float32, n), make([]float32, n), make([]float32, n)
	for i := range n {
		e.hx[i] = float32(math.Sin(float64(i) * 0.001))
		e.hy[i] = float32(i%1000) / 1000
	}
	for _, p := range []*cuda.Slice[float32]{&e.x, &e.y, &e.out} {
		if *p, err = cuda.Alloc[float32](dev, n); err != nil {
			return nil, fmt.Errorf("alloc: %w", err)
		}
	}
	if err := e.x.CopyFromHost(e.hx); err != nil {
		return nil, fmt.Errorf("copy x: %w", err)
	}
	if err := e.y.CopyFromHost(e.hy); err != nil {
		return nil, fmt.Errorf("copy y: %w", err)
	}
	e.events = make([]*cuda.Event, replays+1)
	for i := range e.events {
		if e.events[i], err = dev.NewEvent(); err != nil {
			return nil, fmt.Errorf("new event: %w", err)
		}
	}
	return e, nil
}

func (e *engine) describe() string {
	name, _ := e.dev.Name()
	major, minor, _ := e.dev.ComputeCapability()
	return fmt.Sprintf("%s (sm_%d%d)", name, major, minor)
}

func (e *engine) sync() error {
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	if err := e.stream.Synchronize(ctx); err != nil {
		return fmt.Errorf("synchronize: %w", err)
	}
	return nil
}

// compiled is the output of one NVRTC compile.
type compiled struct {
	cm  *nvrtc.CompiledModule
	mod *cuda.Module
	fn  *cuda.Kernel
}

func (e *engine) compile(src string) (*compiled, error) {
	if _, err := hotreload.ValidateSource(src, hotreload.CompileOptions{}); err != nil {
		return nil, err
	}
	cm, err := nvrtc.Compile(src,
		nvrtc.WithName(kernelName+".cu"),
		nvrtc.WithDeviceArch(e.dev),
		nvrtc.WithNoCache(),
	)
	if err != nil {
		return nil, fmt.Errorf("%s", hotreload.SanitizeLog(err.Error(), hotreload.DefaultMaxLogBytes))
	}
	mod, err := cm.LoadModule(e.dev)
	if err != nil {
		return nil, fmt.Errorf("load module: %w", err)
	}
	fn, err := mod.Function(kernelName)
	if err != nil {
		mod.Close()
		return nil, fmt.Errorf("get function: %w", err)
	}
	return &compiled{cm: cm, mod: mod, fn: fn}, nil
}

// swap installs fn in the graph and reports how: "capture" for the first
// generation, "patch" when the instantiated graph was patched in place,
// or "recapture".
func (e *engine) swap(fn *cuda.Kernel, cfg hotreload.LaunchConfig) (string, error) {
	if e.exec == nil || e.goodFn == nil {
		return "capture", e.capture(fn, cfg)
	}
	if !e.recap {
		if recap, reason := hotreload.NeedsRecapture(e.goodCfg, cfg); recap {
			return fmt.Sprintf("recapture (%s)", reason), e.capture(fn, cfg)
		}
		err := e.patch(fn.Raw(), cfg)
		if err == nil {
			return "patch", nil
		}
		if capErr := e.capture(fn, cfg); capErr != nil {
			return "recapture", capErr
		}
		return fmt.Sprintf("recapture (patch failed: %v)", err), nil
	}
	return "recapture", e.capture(fn, cfg)
}

// test runs the graph once on poisoned output and checks it on the CPU.
func (e *engine) test() (maxErr float64, ok bool, err error) {
	if err := e.out.MemsetAsync(0xff, e.stream); err != nil { // NaN
		return 0, false, fmt.Errorf("poison output: %w", err)
	}
	if err := e.exec.Launch(e.stream); err != nil {
		return 0, false, err
	}
	if err := e.sync(); err != nil {
		return 0, false, err
	}
	if err := e.out.CopyToHost(e.hout); err != nil {
		return 0, false, fmt.Errorf("copy out: %w", err)
	}
	maxErr, ok = checkSaxpy(e.a, e.hx, e.hy, e.hout)
	return maxErr, ok, nil
}

// profile replays the graph and times each replay with CUDA events.
func (e *engine) profile() (p50, p95 time.Duration, gbs float64, err error) {
	for range 10 { // warm up
		if err := e.exec.Launch(e.stream); err != nil {
			return 0, 0, 0, err
		}
	}
	if err := e.events[0].Record(e.stream); err != nil {
		return 0, 0, 0, fmt.Errorf("record event: %w", err)
	}
	for i := 1; i < len(e.events); i++ {
		if err := e.exec.Launch(e.stream); err != nil {
			return 0, 0, 0, err
		}
		if err := e.events[i].Record(e.stream); err != nil {
			return 0, 0, 0, fmt.Errorf("record event: %w", err)
		}
	}
	if err := e.sync(); err != nil {
		return 0, 0, 0, err
	}
	d := make([]time.Duration, len(e.events)-1)
	for i := range d {
		if d[i], err = e.events[i+1].ElapsedSince(e.events[i]); err != nil {
			return 0, 0, 0, fmt.Errorf("elapsed: %w", err)
		}
	}
	p50, p95 = hotreload.Percentile(d, 50), hotreload.Percentile(d, 95)
	bytes := float64(3 * 4 * e.n) // read x and y, write out
	return p50, p95, bytes / p50.Seconds() / 1e9, nil
}

// load compiles src and, if it passes the parity test, makes it the serving
// generation. On any failure the previous generation keeps serving.
func (e *engine) load(g *hotreload.Generation, src string) *compiled {
	t0 := time.Now()
	c, err := e.compile(src)
	g.Timings.CompileNS = hotreload.DurationPtr(time.Since(t0))
	if err != nil {
		g.Status, g.Swap, g.Err = hotreload.StatusCompileError, "none", err.Error()
		return nil
	}
	e.dev.WithContext(func() error {
		r, _ := c.fn.Attribute(driver.FuncAttributeNumRegs)
		g.Regs = r
		return nil
	})
	cfg := e.launchConfig(c.fn.Raw())
	g.Launch = &cfg

	tPatch := time.Now()
	g.Swap, err = e.swap(c.fn, cfg)
	g.Timings.PatchNS = hotreload.DurationPtr(time.Since(tPatch))
	if err != nil {
		g.Status, g.Err = hotreload.StatusSwapFailed, err.Error()
		c.mod.Close()
		return c
	}

	tParity := time.Now()
	maxErr, pass, err := e.test()
	g.Timings.ParityNS = hotreload.DurationPtr(time.Since(tParity))
	g.ParityPassed = pass && err == nil
	if !math.IsNaN(maxErr) && !math.IsInf(maxErr, 0) {
		g.MaxErr = hotreload.Float64Ptr(maxErr)
	}
	if err != nil || !pass {
		g.Status = hotreload.StatusTestFailed
		if err != nil {
			g.Err = err.Error()
		} else {
			g.Err = fmt.Sprintf("max error %g exceeds tolerance", maxErr)
		}
		if e.goodFn != nil {
			how, rerr := e.swap(e.goodFn, e.goodCfg)
			g.Swap += "+revert"
			if rerr != nil {
				g.Err += "; revert " + how + ": " + rerr.Error()
			}
		}
		_ = e.sync()
		c.mod.Close()
		return c
	}

	tBench := time.Now()
	p50, p95, gbs, err := e.profile()
	g.Timings.BenchNS = hotreload.DurationPtr(time.Since(tBench))
	if err != nil {
		g.Err = "profile: " + err.Error()
	} else {
		g.P50US = hotreload.Float64Ptr(us(p50))
		g.P95US = hotreload.Float64Ptr(us(p95))
		g.GBs = hotreload.Float64Ptr(gbs)
	}
	g.Status = hotreload.StatusOK
	if e.good != nil {
		e.good.Close()
	}
	e.good, e.goodFn, e.goodCfg = c.mod, c.fn, cfg
	return c
}

// checkSaxpy compares out against a*x+y computed on the CPU.
// It reports the largest absolute error and whether every element is
// within a relative tolerance. NaN never passes.
func checkSaxpy(a float32, x, y, out []float32) (maxErr float64, ok bool) {
	ok = len(out) == len(x) && len(x) == len(y)
	if !ok {
		return math.Inf(1), false
	}
	for i := range out {
		want := float64(a*x[i] + y[i])
		e := math.Abs(float64(out[i]) - want)
		if math.IsNaN(e) {
			return math.NaN(), false
		}
		if e > maxErr {
			maxErr = e
		}
		if e > 1e-5*(1+math.Abs(want)) {
			ok = false
		}
	}
	return maxErr, ok
}

func us(d time.Duration) float64 { return float64(d.Nanoseconds()) / 1e3 }
