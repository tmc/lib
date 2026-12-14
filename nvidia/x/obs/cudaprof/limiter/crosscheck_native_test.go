//go:build linux

package limiter_test

import (
	"os"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
)

const crosscheckNativeEnv = "LIMITER_CROSSCHECK_NATIVE"

const copyKernelSource = `
extern "C" __global__ void copy_float4_posctrl(float4* __restrict__ dst, const float4* __restrict__ src, int n) {
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        dst[i] = src[i];
    }
}
`

// TestNativeCrossCheckPositiveControl validates the GB10 l2_miss_proxy
// hardware counter cross-check and occupancy inspector against a real
// streaming float4 copy kernel of known byte volume (128 MiB > GB10 L2):
//   - GREEN: declared 128 MiB copy reads within 10% of l2_miss_proxy.
//   - RED Mutation 1: halving declared bytes (64 MiB) triggers FlagBytesExceedAlg.
//   - RED Mutation 2: inflating declared FLOPs above peak triggers FlagOverCeilingTFLOPS.
//   - Occupancy: InspectKernelOccupancy + AnalyzeOccupancy reports 0 spills and 1.00 tail efficiency.
func TestNativeCrossCheckPositiveControl(t *testing.T) {
	if os.Getenv(crosscheckNativeEnv) != "1" {
		t.Skipf("native qualification pending: %s=1 required", crosscheckNativeEnv)
	}
	if _, err := lock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native gate open without inherited gpu lock: %v", err)
	}

	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()
	devName, _ := dev.Name()
	maj, min, _ := dev.ComputeCapability()
	t.Logf("device=%q sm_%d%d", devName, maj, min)

	cm, err := nvrtc.Compile(copyKernelSource, nvrtc.WithDeviceArch(dev), nvrtc.WithNoCache(), nvrtc.WithNoToolkitIncludes())
	if err != nil {
		t.Fatalf("nvrtc compile: %v", err)
	}
	mod, err := cm.Load(dev)
	if err != nil {
		t.Fatalf("load module: %v", err)
	}
	defer dev.WithContext(mod.Close)

	var fn driver.Function
	if err := dev.WithContext(func() (err error) { fn, err = mod.Function("copy_float4_posctrl"); return err }); err != nil {
		t.Fatalf("function: %v", err)
	}

	const blockThreads = 256
	res, err := limiter.InspectKernelOccupancy(dev, fn, blockThreads, 0)
	if err != nil {
		t.Fatalf("InspectKernelOccupancy: %v", err)
	}
	gridBlocks := res.SMs * res.ResidentBlocksPerSM * 4 // exact 4 full waves

	// 64 MiB read + 64 MiB write = 128 MiB = 134,217,728 bytes (well above GB10 L2).
	const elemCount = 4 << 20 // 4,194,304 float4 = 64 MiB per buffer
	const algBytes = float64(2 * elemCount * 16)

	src, err := cuda.Alloc[float32](dev, elemCount*4)
	if err != nil {
		t.Fatal(err)
	}
	defer src.Close()
	dst, err := cuda.Alloc[float32](dev, elemCount*4)
	if err != nil {
		t.Fatal(err)
	}
	defer dst.Close()

	k := limiter.Kernel{
		Name: "copy_float4_posctrl",
		Launch: limiter.Launch{
			Grid:               [3]int{gridBlocks, 1, 1},
			Block:              [3]int{blockThreads, 1, 1},
			RegistersPerThread: res.RegistersPerThread,
			SharedBytes:        res.StaticSharedBytes,
			SMs:                res.SMs,
		},
		Run: func() error {
			return cuda.RawKernel(fn).Grid(uint32(gridBlocks), 1, 1).Block(uint32(blockThreads), 1, 1).Launch(dst, src, int32(elemCount))
		},
	}

	in, err := limiter.Collect(dev, k, limiter.Options{Sampled: -1, Timed: 5})
	if err != nil {
		t.Fatalf("limiter.Collect: %v", err)
	}

	// 1. GREEN positive control: known 128 MiB copy within 10%.
	t.Run("GREEN_copy_known_bytes", func(t *testing.T) {
		rep, err := limiter.CrossCheck(limiter.CrossCheckInput{
			Kernel:              k.Name,
			AlgBytes:            algBytes,
			PeakTFLOPS:          88.46,
			ByteOvershootRatio:  1.10,
			ByteUndershootRatio: 0.90,
			Metrics:             in.Metrics,
		})
		if err != nil {
			t.Fatalf("CrossCheck: %v", err)
		}
		t.Logf("GREEN positive control: source=%s upper_bound=%v measured=%.0f B alg=%.0f B ratio=%.4f bw=%.2f GB/s dur=%.1f us tensor=%.2f%% (%s)",
			rep.ByteSource, rep.ByteUpperBound, rep.MeasuredBytes, rep.AlgBytes, rep.BytesRatio,
			rep.MeasuredGBs, rep.DurationNs/1e3, rep.TensorPipePct, rep.TensorMetricName)
		if !rep.Pass() {
			t.Fatalf("positive control failed: flags=%v ratio=%.4f", rep.Flags, rep.BytesRatio)
		}
	})

	// 2. RED Mutation 1: halve declared bytes -> must fail FlagBytesExceedAlg.
	t.Run("RED_mutant_halved_declared_bytes", func(t *testing.T) {
		rep, err := limiter.CrossCheck(limiter.CrossCheckInput{
			Kernel:              k.Name,
			AlgBytes:            algBytes / 2,
			PeakTFLOPS:          88.46,
			ByteOvershootRatio:  1.10,
			ByteUndershootRatio: 0.90,
			Metrics:             in.Metrics,
		})
		if err != nil {
			t.Fatalf("CrossCheck: %v", err)
		}
		if rep.Pass() || !slices.Contains(rep.Flags, limiter.FlagBytesExceedAlg) {
			t.Fatalf("halved bytes mutant did not turn RED: ratio=%.4f flags=%v", rep.BytesRatio, rep.Flags)
		}
		t.Logf("RED_CONFIRMED halved bytes: ratio=%.4f flags=%v", rep.BytesRatio, rep.Flags)
	})

	// 3. RED Mutation 2: inflated FLOPs above GB10 peak -> must fail FlagOverCeilingTFLOPS.
	t.Run("RED_mutant_over_ceiling_tflops", func(t *testing.T) {
		durNs := in.Metrics["gpu__time_duration.sum"]
		rep, err := limiter.CrossCheck(limiter.CrossCheckInput{
			Kernel:     k.Name,
			AlgBytes:   algBytes,
			AlgFLOPs:   200e12 * (durNs * 1e-9), // 200 TFLOP/s > 88.46 TFLOP/s
			DurationNs: durNs,
			PeakTFLOPS: 88.46,
			Metrics:    in.Metrics,
		})
		if err != nil {
			t.Fatalf("CrossCheck: %v", err)
		}
		if rep.Pass() || !slices.Contains(rep.Flags, limiter.FlagOverCeilingTFLOPS) {
			t.Fatalf("over-ceiling TFLOP/s mutant did not turn RED: achieved=%.2f flags=%v", rep.AchievedTFLOPS, rep.Flags)
		}
		t.Logf("RED_CONFIRMED over-ceiling TFLOP/s: achieved=%.2f > peak=%.2f flags=%v",
			rep.AchievedTFLOPS, rep.PeakTFLOPS, rep.Flags)
	})

	// 4. Occupancy inspection on GB10.
	t.Run("GREEN_occupancy_and_RED_tail_mutant", func(t *testing.T) {
		occ, err := limiter.AnalyzeOccupancy(limiter.OccupancyInput{
			Kernel:              k.Name,
			Launch:              k.Launch,
			LocalSpillBytes:     res.LocalSpillBytes,
			ResidentBlocksPerSM: res.ResidentBlocksPerSM,
			MaxWarpsPerSM:       res.MaxWarpsPerSM,
			WarpSize:            res.WarpSize,
			Metrics:             in.Metrics,
		})
		if err != nil {
			t.Fatalf("AnalyzeOccupancy: %v", err)
		}
		t.Logf("GREEN occupancy: sms=%d regs=%d smem=%dB spills=%dB resident=%d waves=%.2f tailEff=%.2f theo=%.1f%% ach=%.1f%% flags=%v",
			occ.SMs, occ.RegistersPerThread, occ.SharedBytes, occ.LocalSpillBytes,
			occ.ResidentBlocksPerSM, occ.Waves, occ.TailEfficiency, occ.TheoreticalOccupancyPct, occ.AchievedOccupancyPct, occ.Flags)
		if !occ.Pass() {
			t.Fatalf("expected clean occupancy on 4-wave copy kernel, got flags=%v", occ.Flags)
		}

		// RED tail mutation: 1 wave + 1 CTA.
		badLaunch := k.Launch
		badLaunch.Grid = [3]int{res.SMs*res.ResidentBlocksPerSM + 1, 1, 1}
		badOcc, err := limiter.AnalyzeOccupancy(limiter.OccupancyInput{
			Kernel:              k.Name,
			Launch:              badLaunch,
			LocalSpillBytes:     res.LocalSpillBytes,
			ResidentBlocksPerSM: res.ResidentBlocksPerSM,
			MaxWarpsPerSM:       res.MaxWarpsPerSM,
			WarpSize:            res.WarpSize,
			Metrics:             in.Metrics,
		})
		if err != nil {
			t.Fatalf("AnalyzeOccupancy mutant: %v", err)
		}
		if badOcc.Pass() || !slices.Contains(badOcc.Flags, limiter.FlagSevereTailEffect) {
			t.Fatalf("tail mutant did not turn RED: waves=%.2f tailEff=%.3f flags=%v", badOcc.Waves, badOcc.TailEfficiency, badOcc.Flags)
		}
		t.Logf("RED_CONFIRMED tail mutant: waves=%.3f tailEff=%.3f idleSMs=%d flags=%v",
			badOcc.Waves, badOcc.TailEfficiency, badOcc.IdleSMsInTail, badOcc.Flags)
	})
}
