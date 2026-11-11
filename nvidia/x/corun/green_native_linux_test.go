//go:build linux

package corun_test

import (
	"context"
	"os"
	"runtime"
	"strconv"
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

// TestNativeCorun co-runs a Llama 3.2 1B decode step, with benchmark
// weights, beside cudamega's background tile on a green context of about
// CORUN_BG_FRACTION_PCT percent (default 17) of the SMs, twice: with
// blocks of CORUN_BG_ITERS iterations (default 64), sized from
// cudamega's TestNativeBackgroundBlockTime to stay under 20 µs, and with
// blocks of CORUN_BG_LONG_ITERS (default 50 times as many), which as
// the paper's control must collapse attainment below 0.5.
//
// The decode runner runs in the primary context on every SM, the tile's
// SMs included: this measures sharing, not a partitioned foreground.
func TestNativeCorun(t *testing.T) {
	if os.Getenv("CORUN_NATIVE") != "1" {
		t.Skip("set CORUN_NATIVE=1 to co-run on device 0")
	}
	if _, err := cudalock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native gate open without inherited gpu lock: %v", err)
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
	plan, err := cudagreen.ComputePlan(arch, total, g, []cudagreen.Spec{{Role: cudagreen.RoleMaintenance, Fraction: frac}})
	if err != nil {
		t.Fatal(err)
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

	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Minute)
	defer cancel()
	cdev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	defer cdev.Close()
	cfg := cudalayer.Llama32_1BConfig()
	runner, err := cudalayer.NewLlamaDecodeMegakernelGPUBenchmark(ctx, cdev, cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer runner.Close()
	roof, err := cfg.Roofline(1, 1, 1)
	if err != nil {
		t.Fatal(err)
	}

	iters := envInt(t, "CORUN_BG_ITERS", 64)
	attain := map[string]float64{}
	for _, arm := range []struct {
		name  string
		iters int
	}{
		{"short", iters},
		{"long", envInt(t, "CORUN_BG_LONG_ITERS", 50*iters)},
	} {
		tile, err := corun.OpenTile(dev, parts, 0, cudamega.BackgroundTile{Iters: uint32(arm.iters)})
		if err != nil {
			t.Fatal(err)
		}
		gpu := corun.GPU{
			Name:       arch + "/" + arm.name,
			L2Bytes:    int64(l2),
			Foreground: &corun.DecodeForeground{Decoder: runner, Weights: roof.TotalWeightBytes, Token: 1, Pos: 64},
			Background: tile.Background(1<<20, 200*time.Millisecond),
		}
		r, err := corun.Run(ctx, corun.Plan{Steps: 50, Warmup: 10, Blocks: 8}, gpu)
		tile.Close()
		if err != nil {
			t.Fatalf("%s: %v", arm.name, err)
		}
		t.Logf("%s: %d SMs of %d for the tile, %d iters per block\n%v", arm.name, plan.Partitions[0].SMs, total, arm.iters, r)
		attain[arm.name] = r.GPUs[0].Attainment.Value
	}
	if attain["long"] >= 0.5 {
		t.Errorf("long blocks: attainment %.3f, want under 0.5: the control did not collapse it", attain["long"])
	}
}
