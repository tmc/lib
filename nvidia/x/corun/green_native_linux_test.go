//go:build linux

package corun_test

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
	"github.com/tmc/lib/nvidia/x/corun"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudagreen"
	"github.com/tmc/lib/nvidia/x/cudalayer"
	"github.com/tmc/lib/nvidia/x/cudalock"
	"github.com/tmc/lib/nvidia/x/cudamega"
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

// verifyStream runs cudagreen's SM probe on s, a stream of green context
// g, and fails unless it stays on limit SMs. It restores the thread's
// context.
func verifyStream(t *testing.T, g driver.GreenCtx, s *cuda.Stream, total, limit int) cudagreen.SMSpread {
	t.Helper()
	ctx, err := driver.CtxFromGreenCtx(g)
	if err != nil {
		t.Fatal(err)
	}
	if err := ctx.PushCurrent(); err != nil {
		t.Fatal(err)
	}
	defer driver.CtxPopCurrent()
	probe, err := cudagreen.NewSMProbe(ctx, 4*total)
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
	spread, err := cudagreen.CheckSMSpread(smids, limit)
	if err != nil {
		t.Fatalf("foreground stream: %v", err)
	}
	return spread
}

// A countingDecoder counts the decode steps that completed and when the
// last one started, so a hung run can say where it stopped.
type countingDecoder struct {
	d       corun.Decoder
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

// TestNativeCorun co-runs a Llama 3.2 1B decode step, with benchmark
// weights, beside cudamega's background tile on a green context of about
// CORUN_BG_FRACTION_PCT percent (default 17) of the SMs. The foreground
// runs in two ways, chosen by CORUN_FOREGROUND (shared, partitioned or,
// by default, both):
//
//   - shared: in the primary context on every SM, the tile's included;
//   - partitioned: on a stream in a second green context, the rest of
//     the plan's SMs, with its persistent grid sized to them.
//
// Each way runs two arms: blocks of CORUN_BG_ITERS iterations (default
// 1024), sized from cudamega's TestNativeBackgroundBlockTime to stay under
// 20 µs (12.2 µs on GB10; 64 iters, 1.3 µs, spends the 1<<20 budget within
// an A/B block there), and blocks of CORUN_BG_LONG_ITERS (default 50
// times as many). The partitioned arms are logged.
//
// The shared arms are the negative control. The decode kernel's persistent
// grid barrier needs a CTA on every SM, and the tile holds its partition's
// SMs until it yields, which only Stop asks, so no step can finish beside
// it, whatever the block length. Each shared run therefore uses
// [corun.Plan.Patience]: a step still running at the deadline stops the
// tile, and three such steps end the segment. The test asserts the
// starvation directly: no together step ends while the tile is resident,
// so every one is late and attainment is 0; once the tile leaves, the
// rest of a step takes no longer than an alone step; and the median alone
// step of the same blocks stays under the deadline.
//
// Before the partitioned arms the foreground's green stream runs
// cudagreen's SM probe unless CORUN_PROBE_FOREGROUND=0. Each arm has its
// own deadline, CORUN_ARM_TIMEOUT_MIN minutes (default 5). An arm that
// outlives it leaves the process with status 3 and the count of completed
// steps, without freeing anything, since a stuck device would block every
// free.
//
// Each arm's block length must have a block time measured on the device
// (see cudamega.LookupBlockTime); cudamega.OpenGreenTile refuses others.
func TestNativeCorun(t *testing.T) {
	if os.Getenv("CORUN_NATIVE") != "1" {
		t.Skip("set CORUN_NATIVE=1 to co-run on device 0")
	}
	if _, err := cudalock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native gate open without inherited gpu lock: %v", err)
	}
	modes := []string{"shared", "partitioned"}
	switch m := os.Getenv("CORUN_FOREGROUND"); m {
	case "", "both":
	case "shared", "partitioned":
		modes = []string{m}
	default:
		t.Fatalf("CORUN_FOREGROUND=%q: want shared, partitioned or both", m)
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := driver.Init(0); err != nil {
		t.Fatal(err)
	}
	if err := nvrtc.Load(""); err != nil {
		t.Fatal(err)
	}
	if err := cudagreen.Supported(); err != nil {
		t.Fatal(err)
	}
	dev, err := driver.DeviceGet(0)
	if err != nil {
		t.Fatal(err)
	}
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatal(err)
	}
	arch := "sm_" + strconv.Itoa(major) + strconv.Itoa(minor)
	total, g, err := cudagreen.DeviceGranularity(dev)
	if err != nil {
		t.Fatal(err)
	}
	if g.Min == 0 || g.Alignment == 0 {
		if g, err = cudagreen.DefaultGranularity(arch); err != nil {
			t.Fatal(err)
		}
	}
	if g, err = cudagreen.DeviceSplit(dev, g); err != nil {
		t.Fatal(err)
	}
	frac := float64(envInt(t, "CORUN_BG_FRACTION_PCT", 17)) / 100
	plan, err := cudagreen.ComputePlan(arch, total, g, []cudagreen.Spec{
		{Role: cudagreen.RoleDecode, Fraction: 1 - frac},
		{Role: cudagreen.RoleMaintenance, Fraction: frac},
	})
	if err != nil {
		t.Fatal(err)
	}
	fgPart, bgPart := -1, -1
	for i, q := range plan.Partitions {
		switch q.Spec.Role {
		case cudagreen.RoleDecode:
			fgPart = i
		case cudagreen.RoleMaintenance:
			bgPart = i
		}
	}
	if fgPart < 0 || bgPart < 0 {
		t.Fatalf("plan %+v lacks a decode or maintenance partition", plan.Partitions)
	}
	parts, err := cudagreen.Open(dev, plan)
	if err != nil {
		t.Fatal(err)
	}
	defer parts.Close()
	l2, err := dev.Attribute(driver.DevAttrL2CacheSize)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%s: %d SMs; foreground partition %d SMs, tile partition %d SMs, %d unassigned",
		arch, total, plan.Partitions[fgPart].SMs, plan.Partitions[bgPart].SMs, plan.Unassigned)
	for _, i := range []int{fgPart, bgPart} {
		sms, err := corun.PartitionSMs(parts, i)
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("device: partition %d (%v) green context holds %d SMs", i, plan.Partitions[i].Spec.Role, sms)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 40*time.Minute)
	defer cancel()
	cdev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	defer cdev.Close()
	cfg := cudalayer.Llama32_1BConfig()
	// The default 512 threads per CTA asks more registers than an SM
	// holds (CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES on sm_121); use the
	// cudalayer native test's 256.
	cfg.ThreadsPerCTA = 256
	cfg.MaxSeqLen = 512
	roof, err := cfg.Roofline(1, 1, 1)
	if err != nil {
		t.Fatal(err)
	}
	iters := envInt(t, "CORUN_BG_ITERS", 1024)

	for _, mode := range modes {
		var opts []cudalayer.DecodeOption
		if mode == "partitioned" {
			sms, err := corun.PartitionSMs(parts, fgPart)
			if err != nil {
				t.Fatal(err)
			}
			s, err := cdev.NewGreenStream(parts.GreenCtx(fgPart))
			if err != nil {
				t.Fatal(err)
			}
			if os.Getenv("CORUN_PROBE_FOREGROUND") == "0" {
				t.Logf("device: foreground stream not probed (CORUN_PROBE_FOREGROUND=0)")
			} else {
				spread := verifyStream(t, parts.GreenCtx(fgPart), s, total, sms)
				t.Logf("device: foreground stream ran the SM probe's %d blocks on %d SMs, partition holds %d", spread.Blocks, len(spread.SMs), spread.Limit)
			}
			defer s.Close()
			opts = append(opts, cudalayer.WithDecodeStream(s, sms))
		}
		runner, err := cudalayer.NewLlamaDecodeMegakernelGPUBenchmark(ctx, cdev, cfg, opts...)
		if err != nil {
			t.Fatalf("%s: %v", mode, err)
		}
		attain := map[string]float64{}
		for _, arm := range []struct {
			name  string
			iters int
		}{
			{"short", iters},
			{"long", envInt(t, "CORUN_BG_LONG_ITERS", 50*iters)},
		} {
			tile, err := cudamega.OpenGreenTile(ctx, dev, parts, bgPart, cudamega.BackgroundTile{Iters: uint32(arm.iters)})
			if err != nil {
				runner.Close()
				t.Fatalf("%s/%s: %v", mode, arm.name, err)
			}
			sp := tile.Spread()
			t.Logf("device: tile stream ran the SM probe's %d blocks on %d SMs, partition holds %d", sp.Blocks, len(sp.SMs), sp.Limit)
			dec := &countingDecoder{d: runner}
			gpu := corun.GPU{
				Name:       arch + "/" + mode + "/" + arm.name,
				L2Bytes:    int64(l2),
				Foreground: &corun.DecodeForeground{Decoder: dec, Weights: roof.TotalWeightBytes, Token: 1, Pos: 64},
				Background: tile.Background(1<<20, 200*time.Millisecond),
				YieldBound: tile.BlockTime().Time,
			}
			plan := corun.Plan{Steps: 50, Warmup: 10, Blocks: 8}
			if mode == "shared" {
				plan.Patience, plan.Unit = 3, time.Microsecond
			}
			armCtx, armCancel := context.WithTimeout(ctx, time.Duration(envInt(t, "CORUN_ARM_TIMEOUT_MIN", 5))*time.Minute)
			t.Logf("%s/%s: starting", mode, arm.name)
			r, err := corun.Run(armCtx, plan, gpu)
			armCancel()
			if armCtx.Err() != nil && ctx.Err() == nil {
				// A step outlived the arm's deadline: the device is most
				// likely stuck, and freeing the tile would wait on it
				// forever, so leave without cleaning up.
				fmt.Fprintf(os.Stderr, "%s/%s: hung after %d completed steps, last step started %v ago: %v\n",
					mode, arm.name, dec.done.Load(), time.Since(time.Unix(0, dec.started.Load())), err)
				os.Exit(3)
			}
			tile.Close()
			if err != nil {
				runner.Close()
				t.Fatalf("%s/%s: %v", mode, arm.name, err)
			}
			t.Logf("%s foreground, %s blocks of %d iters\n%v", mode, arm.name, arm.iters, r)
			g := r.GPUs[0]
			attain[arm.name] = g.Attainment.Value
			if mode != "shared" {
				continue
			}
			segs := 2 * plan.Blocks
			if g.Late != g.Together.N || g.Cut != segs || g.Attainment.Value != 0 || g.Together.P50 < g.Deadline {
				t.Errorf("shared/%s: %d of %d together steps late, %d of %d segments cut, attainment %.3f, together p50 %.4g against deadline %.4g: want every step late and none before the deadline",
					arm.name, g.Late, g.Together.N, g.Cut, segs, g.Attainment.Value, g.Together.P50, g.Deadline)
			}
			if g.Resident != 0 {
				t.Errorf("shared/%s: %d together steps ended with the tile resident, want 0", arm.name, g.Resident)
			}
			if g.Tail.N != g.Late || !(g.Tail.P50 <= g.Alone.P99) {
				t.Errorf("shared/%s: tail %+v after the tile left, want %d steps with p50 at most the alone p99 %.4g", arm.name, g.Tail, g.Late, g.Alone.P99)
			}
			if g.Alone.N != segs*plan.Steps || !(g.Alone.P50 < g.Deadline) {
				t.Errorf("shared/%s: alone %+v, want %d steps with p50 under the deadline %.4g", arm.name, g.Alone, segs*plan.Steps, g.Deadline)
			}
		}
		if err := runner.Close(); err != nil {
			t.Errorf("%s: close runner: %v", mode, err)
		}
		if mode == "shared" && attain["long"] >= 0.5 {
			t.Errorf("shared foreground, long blocks: attainment %.3f, want under 0.5: the control did not collapse it", attain["long"])
		}
	}
}
