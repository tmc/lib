//go:build linux

package timing_test

import (
	"context"
	"fmt"
	"os"
	"runtime"
	"strconv"
	"sync/atomic"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/graph"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/host/timing"
	cudalayer "github.com/tmc/lib/nvidia/x/nn/attn"
	"github.com/tmc/lib/nvidia/x/tile/mega"
)

func envInt(t *testing.T, name string, def int) int {
	t.Helper()
	s := os.Getenv(name)
	if s == "" {
		return def
	}
	n, err := strconv.Atoi(s)
	if err != nil || n <= 0 {
		t.Fatalf("%s=%q: want a positive integer", name, s)
	}
	return n
}

// A rig is device 0 split into a decode partition and a tile partition,
// with the decode megakernel's configuration, for the native co-run
// tests. openRig locks the calling goroutine to its thread for the rest
// of the test.
type rig struct {
	dev            driver.Device
	cdev           *cuda.Device
	arch           string
	total          int // the device's SMs
	parts          *graph.Partitions
	fgPart, bgPart int
	l2             int64
	cfg            cudalayer.LlamaDecodeConfig
	weights        int64 // distinct weight bytes per decode step
}

// openRig opens device 0 under the inherited gpu lock and plans a decode
// partition and a tile partition of about CORUN_BG_FRACTION_PCT percent
// (default 17) of the SMs. It closes what it opened when the test ends.
func openRig(t *testing.T) *rig {
	t.Helper()
	if _, err := lock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native gate open without inherited gpu lock: %v", err)
	}
	runtime.LockOSThread()
	t.Cleanup(runtime.UnlockOSThread)
	if err := driver.Init(0); err != nil {
		t.Fatal(err)
	}
	if err := nvrtc.Load(""); err != nil {
		t.Fatal(err)
	}
	if err := graph.Supported(); err != nil {
		t.Fatal(err)
	}
	r := new(rig)
	var err error
	if r.dev, err = driver.DeviceGet(0); err != nil {
		t.Fatal(err)
	}
	major, minor, err := r.dev.ComputeCapability()
	if err != nil {
		t.Fatal(err)
	}
	r.arch = "sm_" + strconv.Itoa(major) + strconv.Itoa(minor)
	total, g, err := graph.DeviceGranularity(r.dev)
	if err != nil {
		t.Fatal(err)
	}
	r.total = total
	if g.Min == 0 || g.Alignment == 0 {
		if g, err = graph.DefaultGranularity(r.arch); err != nil {
			t.Fatal(err)
		}
	}
	if g, err = graph.DeviceSplit(r.dev, g); err != nil {
		t.Fatal(err)
	}
	frac := float64(envInt(t, "CORUN_BG_FRACTION_PCT", 17)) / 100
	plan, err := graph.ComputePlan(r.arch, total, g, []graph.Spec{
		{Role: graph.RoleDecode, Fraction: 1 - frac},
		{Role: graph.RoleMaintenance, Fraction: frac},
	})
	if err != nil {
		t.Fatal(err)
	}
	r.fgPart, r.bgPart = -1, -1
	for i, q := range plan.Partitions {
		switch q.Spec.Role {
		case graph.RoleDecode:
			r.fgPart = i
		case graph.RoleMaintenance:
			r.bgPart = i
		}
	}
	if r.fgPart < 0 || r.bgPart < 0 {
		t.Fatalf("plan %+v lacks a decode or maintenance partition", plan.Partitions)
	}
	if r.parts, err = graph.Open(r.dev, plan); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { r.parts.Close() })
	l2, err := r.dev.Attribute(driver.DevAttrL2CacheSize)
	if err != nil {
		t.Fatal(err)
	}
	r.l2 = int64(l2)
	t.Logf("%s: %d SMs; foreground partition %d SMs, tile partition %d SMs, %d unassigned",
		r.arch, total, plan.Partitions[r.fgPart].SMs, plan.Partitions[r.bgPart].SMs, plan.Unassigned)
	for _, i := range []int{r.fgPart, r.bgPart} {
		sms, err := partitionSMs(r.parts, i)
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("device: partition %d (%v) green context holds %d SMs", i, plan.Partitions[i].Spec.Role, sms)
	}
	if r.cdev, err = cuda.NewDevice(0); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { r.cdev.Close() })
	r.cfg = cudalayer.Llama32_1BConfig()
	// The default 512 threads per CTA asks more registers than an SM
	// holds (CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES on sm_121); use the
	// cudalayer native test's 256.
	r.cfg.ThreadsPerCTA = 256
	r.cfg.MaxSeqLen = 512
	roof, err := r.cfg.Roofline(1, 1, 1)
	if err != nil {
		t.Fatal(err)
	}
	r.weights = roof.TotalWeightBytes
	return r
}

// runner builds the decode runner for mode, shared or partitioned. A
// partitioned runner launches on a stream of the decode partition, which
// first runs cudagreen's SM probe unless CORUN_PROBE_FOREGROUND=0.
func (r *rig) runner(t *testing.T, ctx context.Context, mode string) *cudalayer.LlamaDecodeMegakernelGPU {
	t.Helper()
	var opts []cudalayer.DecodeOption
	if mode == "partitioned" {
		sms, err := partitionSMs(r.parts, r.fgPart)
		if err != nil {
			t.Fatal(err)
		}
		s, err := r.cdev.NewGreenStream(r.parts.GreenCtx(r.fgPart))
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { s.Close() })
		if os.Getenv("CORUN_PROBE_FOREGROUND") == "0" {
			t.Logf("device: foreground stream not probed (CORUN_PROBE_FOREGROUND=0)")
		} else {
			spread := verifyStream(t, r.parts.GreenCtx(r.fgPart), s, r.total, sms)
			t.Logf("device: foreground stream ran the SM probe's %d blocks on %d SMs, partition holds %d", spread.Blocks, len(spread.SMs), spread.Limit)
		}
		opts = append(opts, cudalayer.WithDecodeStream(s, sms))
	}
	runner, err := cudalayer.NewLlamaDecodeMegakernelGPUBenchmark(ctx, r.cdev, r.cfg, opts...)
	if err != nil {
		t.Fatalf("%s: %v", mode, err)
	}
	return runner
}

// tile opens bt in the tile partition and logs its SM probe.
func (r *rig) tile(t *testing.T, ctx context.Context, name string, bt mega.BackgroundTile) *mega.GreenTile {
	t.Helper()
	tile, err := mega.OpenGreenTile(ctx, r.dev, r.parts, r.bgPart, bt)
	if err != nil {
		t.Fatalf("%s: %v", name, err)
	}
	sp := tile.Spread()
	t.Logf("device: tile stream ran the SM probe's %d blocks on %d SMs, partition holds %d", sp.Blocks, len(sp.SMs), sp.Limit)
	return tile
}

// run co-runs runner beside tile under plan, which it closes, and
// returns the GPU's report. An arm that outlives CORUN_ARM_TIMEOUT_MIN
// minutes (default 5) leaves the process with status 3 and the count of
// completed steps, without freeing anything, since a stuck device would
// block every free.
func (r *rig) run(t *testing.T, ctx context.Context, name string, runner timing.Decoder, tile *mega.GreenTile, plan timing.CorunPlan) timing.GPUReport {
	t.Helper()
	dec := &countingDecoder{d: runner}
	gpu := timing.GPU{
		Name:       name,
		L2Bytes:    r.l2,
		Foreground: &timing.DecodeForeground{Decoder: dec, Weights: r.weights, Token: 1, Pos: 64},
		Background: tile.Background(1<<20, 200*time.Millisecond),
		YieldBound: tile.BlockTime().Time,
	}
	armCtx, cancel := context.WithTimeout(ctx, time.Duration(envInt(t, "CORUN_ARM_TIMEOUT_MIN", 5))*time.Minute)
	defer cancel()
	t.Logf("%s: starting", name)
	rep, err := timing.RunCorun(armCtx, plan, gpu)
	if armCtx.Err() != nil && ctx.Err() == nil {
		fmt.Fprintf(os.Stderr, "%s: hung after %d completed steps, last step started %v ago: %v\n",
			name, dec.done.Load(), time.Since(time.Unix(0, dec.started.Load())), err)
		os.Exit(3)
	}
	if cerr := tile.Close(); err == nil && cerr != nil {
		err = fmt.Errorf("close tile: %w", cerr)
	}
	if err != nil {
		t.Fatalf("%s: %v", name, err)
	}
	return rep.GPUs[0]
}

// verifyStream runs cudagreen's SM probe on s, a stream of green context
// g, and fails unless it stays on limit SMs. It restores the thread's
// context.
func verifyStream(t *testing.T, g driver.GreenCtx, s *cuda.Stream, total, limit int) graph.SMSpread {
	t.Helper()
	ctx, err := driver.CtxFromGreenCtx(g)
	if err != nil {
		t.Fatal(err)
	}
	if err := ctx.PushCurrent(); err != nil {
		t.Fatal(err)
	}
	defer driver.CtxPopCurrent()
	probe, err := graph.NewSMProbe(ctx, 4*total)
	if err != nil {
		t.Fatal(err)
	}
	defer probe.Close()
	if err := s.WithHandle(probe.Launch); err != nil {
		t.Fatal(err)
	}
	smids, err := probe.Read()
	if err != nil {
		t.Fatal(err)
	}
	spread, err := graph.CheckSMSpread(smids, limit)
	if err != nil {
		t.Fatalf("foreground stream: %v", err)
	}
	return spread
}

// A countingDecoder counts the decode steps that completed and when the
// last one started, so a hung run can say where it stopped.
type countingDecoder struct {
	d       timing.Decoder
	done    atomic.Int64
	started atomic.Int64 // unix nanoseconds
}

func (c *countingDecoder) StepDecode(ctx context.Context, tok int32, pos int) (int32, error) {
	c.started.Store(time.Now().UnixNano())
	out, err := c.d.StepDecode(ctx, tok, pos)
	if err == nil {
		c.done.Add(1)
	}
	return out, err
}

// partitionSMs returns the SM count that partition i's green context
// reports to the driver, not the count p's plan asked for.
func partitionSMs(p *graph.Partitions, i int) (int, error) {
	if i < 0 || i >= len(p.Plan.Partitions) {
		return 0, fmt.Errorf("corun: partition %d of %d", i, len(p.Plan.Partitions))
	}
	res, err := p.GreenCtx(i).DevResource(driver.DevResourceTypeSm)
	if err != nil {
		return 0, fmt.Errorf("corun: partition %d sm resource: %w", i, err)
	}
	return int(res.Sm().SmCount), nil
}
