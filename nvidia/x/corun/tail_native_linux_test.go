//go:build linux

package corun_test

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/corun"
	"github.com/tmc/lib/nvidia/x/cudamega"
	"github.com/tmc/lib/nvidia/x/cuptipmsampling"
)

// tailTiles are the tiles TestNativeCorunTail can run beside the
// partitioned decode, each differing from compute in one demand.
var tailTiles = map[string]cudamega.BackgroundTile{
	"compute": {Iters: 1024},
	"long":    {Iters: 51200},
	"sleep":   {Traffic: cudamega.TrafficSleep, SleepNs: 12000},
	"l2":      {Traffic: cudamega.TrafficL2, Iters: 512, Footprint: 4 << 20, ReadBytes: 16 << 10},
	"dram1":   {Traffic: cudamega.TrafficDRAM, Iters: 512, Footprint: 3 << 29, ReadBytes: 16 << 10},
	"dram4":   {Traffic: cudamega.TrafficDRAM, Iters: 512, Footprint: 3 << 29, ReadBytes: 64 << 10},
}

// defaultTailArms runs compute without PM sampling first and last, to
// measure the sampling's cost, and every tile with it between.
const defaultTailArms = "compute,compute+pm,long+pm,sleep+pm,l2+pm,dram1+pm,dram4+pm,compute"

// defaultTailMetrics are PM metrics for the SM clock in Hz, L2 sectors
// accessed, and L2 sectors filled from device memory, which on GB10, with
// no dram__ unit and no L2 hit or miss counter in PM sampling, stand for
// L2 misses to DRAM.
const defaultTailMetrics = "sm__cycles_elapsed.avg.per_second,lts__t_sectors.sum,lts__d_sectors_fill_device.sum"

// TestNativeCorunTail attributes the p99 tail of the partitioned decode
// beside the tile (PREREG-corun.md, amendment 4). It runs the arms in
// CORUN_TAIL_ARMS, a comma-separated list of tailTiles names, each
// optionally suffixed +pm to sample CORUN_TAIL_PM_METRICS on the device
// every CORUN_TAIL_PM_US microseconds (default 2000) with
// cuptipmsampling, into an image that holds CORUN_TAIL_PM_ARM_S seconds
// (default 180) of samples. Every arm is the partitioned foreground beside the
// tile in corun.Run (Steps 50, Warmup 10, Blocks 8), and logs:
//
//   - the report;
//   - the tile's bandwidth beside the steps, for tiles that read;
//   - excess: the share of steps over the arm's alone p99, together and
//     alone, by step index in the segment (0, 1, 2-9, 10-49);
//   - with +pm, per-step means of each metric over the samples a step
//     overlaps, for alone steps, together steps at most the alone p99,
//     and together steps over it.
//
// With CORUN_TAIL_OUT set to a directory, each arm's steps and samples
// are written there as <arm>.json. Nothing is asserted beyond the run
// completing: the preregistration says how the logs are read.
func TestNativeCorunTail(t *testing.T) {
	if os.Getenv("CORUN_NATIVE") != "1" {
		t.Skip("set CORUN_NATIVE=1 to co-run on device 0")
	}
	arms := strings.Split(cmpOr(os.Getenv("CORUN_TAIL_ARMS"), defaultTailArms), ",")
	for _, a := range arms {
		if _, ok := tailTiles[strings.TrimSuffix(a, "+pm")]; !ok {
			t.Fatalf("CORUN_TAIL_ARMS: unknown arm %q", a)
		}
	}
	metrics := strings.Split(cmpOr(os.Getenv("CORUN_TAIL_PM_METRICS"), defaultTailMetrics), ",")
	interval := time.Duration(envInt(t, "CORUN_TAIL_PM_US", 2000)) * time.Microsecond
	armMax := time.Duration(envInt(t, "CORUN_TAIL_PM_ARM_S", 180)) * time.Second
	out := os.Getenv("CORUN_TAIL_OUT")

	r := openRig(t)
	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Minute)
	defer cancel()
	runner := r.runner(t, ctx, "partitioned")
	defer runner.Close()

	for i, a := range arms {
		name := strings.TrimSuffix(a, "+pm")
		pm := name != a
		bt := tailTiles[name]
		tile := r.tile(t, ctx, a, bt)
		bytes, flops := tile.BlockBytes(), tile.BlockFLOPs()
		plan := corun.Plan{Steps: 50, Warmup: 10, Blocks: 8, Stamp: func() int64 { return time.Now().UnixNano() }}
		var col *pmRun
		if pm {
			col = startPM(t, metrics, interval, armMax)
			plan.Stamp = col.stamp
		}
		g := r.run(t, ctx, fmt.Sprintf("%s/partitioned/%s", r.arch, a), runner, tile, plan)
		var samples []cuptipmsampling.Sample
		if pm {
			samples = col.stop(t)
		}
		t.Logf("arm %d %s: tile %+v, block %v\n%v", i, a, bt, g.YieldBound, g)
		if bytes > 0 {
			if flops == 0 {
				flops = 1
			}
			// Rate is units per µs, a unit a FLOP; a block is flops units.
			t.Logf("arm %s: tile read %.3g GB/s beside the steps", a, g.Rate/float64(flops)*float64(bytes)*1e6/1e9)
		}
		t.Logf("arm %s: excess over the alone p99 %.4g, by step index:\n%s", a, g.Alone.P99, excessTable(g))
		if pm {
			t.Logf("arm %s: %d PM samples; per-step metric means:\n%s", a, len(samples), pmTable(g, samples, metrics))
		}
		if out != "" {
			writeArm(t, filepath.Join(out, fmt.Sprintf("%02d-%s.json", i, a)), a, bt, g, samples)
		}
	}
}

func cmpOr(s, def string) string {
	if s == "" {
		return def
	}
	return s
}

// pmTable returns per-metric medians of the step means for alone steps,
// together steps at most the alone p99, and together steps over it.
func pmTable(g corun.GPUReport, samples []cuptipmsampling.Sample, metrics []string) string {
	var groups [3][][]float64 // per group, per metric, step means
	for i := range groups {
		groups[i] = make([][]float64, len(metrics))
	}
	for _, s := range g.Steps {
		j := 0
		if s.Together {
			j = 1
			if s.Time > g.Alone.P99 {
				j = 2
			}
		}
		for k, v := range stepMeans(s.Start, s.End, samples, metrics) {
			if !math.IsNaN(v) {
				groups[j][k] = append(groups[j][k], v)
			}
		}
	}
	var b strings.Builder
	fmt.Fprintf(&b, "    %-50s %14s %14s %14s\n", "metric (median of step means)", "alone", "together<=p99", "together>p99")
	for k, m := range metrics {
		fmt.Fprintf(&b, "    %-50s", m)
		for j := range groups {
			x := slices.Sorted(slices.Values(groups[j][k]))
			if len(x) == 0 {
				fmt.Fprintf(&b, " %14s", "-")
				continue
			}
			fmt.Fprintf(&b, " %8.4g (%3d)", x[len(x)/2], len(x))
		}
		b.WriteString("\n")
	}
	return b.String()
}

// A pmRun is a cuptipmsampling.Collector drained once a second while
// an arm runs. Its counter data image holds armMax of samples, since the
// collector does not reuse a full image.
type pmRun struct {
	c    *cuptipmsampling.Collector
	done chan struct{}
	wg   sync.WaitGroup
	mu   sync.Mutex
	err  error
}

func startPM(t *testing.T, metrics []string, interval, armMax time.Duration) *pmRun {
	t.Helper()
	c, err := cuptipmsampling.NewCollector(cuptipmsampling.CollectorConfig{
		Metrics:             metrics,
		Interval:            interval,
		ImageSamples:        uint32(armMax / interval),
		MaxCounterDataBytes: 4 << 30,
	})
	if err != nil {
		t.Fatalf("pm collector for %v: %v", metrics, err)
	}
	if err := c.Start(); err != nil {
		c.Close()
		t.Fatalf("start pm sampling: %v", err)
	}
	p := &pmRun{c: c, done: make(chan struct{})}
	p.wg.Add(1)
	go func() {
		defer p.wg.Done()
		tick := time.NewTicker(time.Second)
		defer tick.Stop()
		for {
			select {
			case <-p.done:
				return
			case <-tick.C:
				if err := c.Drain(); err != nil {
					p.mu.Lock()
					p.err = err
					p.mu.Unlock()
					return
				}
			}
		}
	}()
	return p
}

// stamp reads the CUPTI clock, the samples' clock; zero if it fails,
// which leaves the step out of every sample.
func (p *pmRun) stamp() int64 {
	ts, err := cuptipmsampling.Timestamp()
	if err != nil {
		return 0
	}
	return int64(ts)
}

func (p *pmRun) stop(t *testing.T) []cuptipmsampling.Sample {
	t.Helper()
	close(p.done)
	p.wg.Wait()
	samples, err := p.c.Stop()
	if cerr := p.c.Close(); err == nil {
		err = cerr
	}
	if p.err != nil {
		err = fmt.Errorf("drain: %w", p.err)
	}
	if err != nil {
		t.Fatalf("pm sampling: %v", err)
	}
	if len(samples) == 0 {
		t.Fatal("pm sampling: no samples")
	}
	return samples
}

// writeArm writes an arm's steps and samples as JSON. JSON has no NaN,
// so a sample's unwritten values are left out.
func writeArm(t *testing.T, path, arm string, bt cudamega.BackgroundTile, g corun.GPUReport, samples []cuptipmsampling.Sample) {
	t.Helper()
	type sample struct {
		Start, End uint64
		Values     map[string]float64
	}
	ss := make([]sample, len(samples))
	for i, s := range samples {
		ss[i] = sample{Start: s.StartTimestamp, End: s.EndTimestamp, Values: map[string]float64{}}
		for k, v := range s.Values {
			if !math.IsNaN(v) && !math.IsInf(v, 0) {
				ss[i].Values[k] = v
			}
		}
	}
	b, err := json.Marshal(struct {
		Arm             string
		Tile            cudamega.BackgroundTile
		YieldBound      time.Duration
		Alone, Together corun.Stats
		Attainment      float64
		Rate, SoloRate  float64
		Steps           []corun.StepRecord
		Samples         []sample
	}{arm, bt, g.YieldBound, g.Alone, g.Together, g.Attainment.Value, g.Rate, g.SoloRate, g.Steps, ss})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, b, 0o644); err != nil {
		t.Fatal(err)
	}
}
