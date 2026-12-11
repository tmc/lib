package main

import (
	"context"
	"errors"
	"fmt"
	"math"
	"runtime"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	rawnvrtc "github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/host/timing"
	"github.com/tmc/lib/nvidia/x/nn/attn"
)

// BenchConfig controls GPU execution in -mode bench.
type BenchConfig struct {
	Shape   attn.ResidualRMSNormShape
	BF16Out bool
	Arm     string // "all", "unfused", "fused"
	Warmup  int
	Rounds  int
	Verify  bool
}

// BenchReport holds GPU-measured CUDA-event timings from -mode bench.
type BenchReport struct {
	Evidence        string                    `json:"evidence"`
	DeviceName      string                    `json:"device_name"`
	Arch            string                    `json:"arch"`
	SMCount         int                       `json:"sm_count"`
	DriverVersion   int                       `json:"driver_version"`
	Shape           attn.ResidualRMSNormShape `json:"shape"`
	BF16Out         bool                      `json:"bf16_out"`
	Arm             string                    `json:"arm"`
	ParityVerified  bool                      `json:"parity_verified"`
	UnfusedMedianUs float64                   `json:"unfused_median_us,omitempty"`
	FusedMedianUs   float64                   `json:"fused_median_us,omitempty"`
	Speedup         float64                   `json:"speedup,omitempty"`
	Wins            int                       `json:"wins,omitempty"`
	Losses          int                       `json:"losses,omitempty"`
	SignP           float64                   `json:"sign_p,omitempty"`
	AARatio         float64                   `json:"aa_null_ratio,omitempty"`
	UnfusedEffGBps  float64                   `json:"unfused_effective_gbps,omitempty"`
	FusedEffGBps    float64                   `json:"fused_effective_gbps,omitempty"`
}

func fillBenchF32(n int, scale float32, seed int) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = float32(((i*37+seed*17)%101)-50) / 50.0 * scale
	}
	return out
}

// RunBench executes the unfused and/or fused ResidualAdd+RMSNorm kernels on a
// CUDA GPU under gpu-lock, using 64 MiB L2 scrubs and CUDA-event timing.
// On hosts without a CUDA driver (such as macOS), it refuses cleanly with an
// error wrapping [cuda.ErrHardwarePending].
func RunBench(cfg BenchConfig) (rep *BenchReport, retErr error) {
	if err := cfg.Shape.Validate(); err != nil {
		return nil, err
	}
	if cfg.Warmup < 0 || cfg.Rounds <= 0 {
		return nil, fmt.Errorf("rmsnorm-roofline: invalid warmup=%d rounds=%d", cfg.Warmup, cfg.Rounds)
	}
	switch cfg.Arm {
	case "", "all", "unfused", "fused":
		if cfg.Arm == "" {
			cfg.Arm = "all"
		}
	default:
		return nil, fmt.Errorf("rmsnorm-roofline: unknown -bench-arm %q (want all, unfused, or fused)", cfg.Arm)
	}

	if err := driver.Load(""); err != nil {
		return nil, fmt.Errorf("rmsnorm-roofline: bench mode unavailable on %s/%s (CUDA driver not loaded: %v): %w",
			runtime.GOOS, runtime.GOARCH, err, cuda.ErrHardwarePending)
	}
	lease, err := lock.Ensure(context.Background(), lock.WithLabel("rmsnorm-roofline"))
	if err != nil {
		return nil, fmt.Errorf("rmsnorm-roofline: acquire gpu lock: %w", err)
	}
	defer func() { retErr = errors.Join(retErr, lease.Close()) }()
	if err := rawnvrtc.Load(""); err != nil {
		return nil, fmt.Errorf("rmsnorm-roofline: load nvrtc: %w", err)
	}

	dev, err := cuda.NewDevice(0)
	if err != nil {
		return nil, fmt.Errorf("rmsnorm-roofline: open cuda device 0: %w", err)
	}
	defer func() { _ = dev.Close() }()

	devName, err := dev.Name()
	if err != nil {
		return nil, err
	}
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		return nil, err
	}
	sms, err := dev.MultiprocessorCount()
	if err != nil {
		return nil, err
	}
	driverVer, _ := driver.DriverGetVersion()

	src := attn.UnfusedResidualAddSource + "\n" + attn.UnfusedRMSNormSource + "\n" + attn.FusedResidualRMSNormSource
	compiled, err := nvrtc.Compile(src,
		nvrtc.WithName("residual_rmsnorm.cu"),
		nvrtc.WithPhysicalArch(major, minor),
		nvrtc.WithStandard("c++17"),
	)
	if err != nil {
		return nil, fmt.Errorf("rmsnorm-roofline: nvrtc compile: %w", err)
	}
	mod, err := compiled.LoadModule(dev)
	if err != nil {
		return nil, fmt.Errorf("rmsnorm-roofline: load module: %w", err)
	}
	defer func() { _ = mod.Close() }()

	fnAdd, err := mod.Function("residual_add_f32")
	if err != nil {
		return nil, err
	}
	unfusedName, fusedName := "rmsnorm_unfused_f32", "fused_residual_rmsnorm_f32"
	if cfg.BF16Out {
		unfusedName, fusedName = "rmsnorm_unfused_f32_to_bf16", "fused_residual_rmsnorm_bf16"
	}
	fnUnfused, err := mod.Function(unfusedName)
	if err != nil {
		return nil, err
	}
	fnFused, err := mod.Function(fusedName)
	if err != nil {
		return nil, err
	}

	n := cfg.Shape.Rows * cfg.Shape.Hidden
	const threads = attn.DefaultResidualRMSNormThreads
	smemBytes, smemFloats := attn.ResidualRMSNormSharedBytes(cfg.Shape.Hidden)
	rows32 := int32(cfg.Shape.Rows)
	hidden32 := int32(cfg.Shape.Hidden)
	total32 := int32(n)
	eps32 := cfg.Shape.Eps
	smem32 := int32(smemFloats)
	addGrid := uint32((n + threads - 1) / threads)
	if addGrid > 65535 {
		addGrid = 65535
	}

	hostX := fillBenchF32(n, 1.0, 3)
	hostR := fillBenchF32(n, 0.75, 7)
	hostW := fillBenchF32(cfg.Shape.Hidden, 0.4, 11)
	for i := range hostW {
		hostW[i] += 1.0
	}

	bufX, err := cuda.Alloc[float32](dev, n)
	if err != nil {
		return nil, err
	}
	defer func() { _ = bufX.Close() }()
	bufR, err := cuda.Alloc[float32](dev, n)
	if err != nil {
		return nil, err
	}
	defer func() { _ = bufR.Close() }()
	bufW, err := cuda.Alloc[float32](dev, cfg.Shape.Hidden)
	if err != nil {
		return nil, err
	}
	defer func() { _ = bufW.Close() }()

	if err := bufX.CopyFromHost(hostX); err != nil {
		return nil, err
	}
	if err := bufR.CopyFromHost(hostR); err != nil {
		return nil, err
	}
	if err := bufW.CopyFromHost(hostW); err != nil {
		return nil, err
	}

	var outPtr driver.DevicePtr
	var closeOut func()
	var copyOutF32 func([]float32) error
	var copyOutBF16 func([]uint16) error
	if cfg.BF16Out {
		b, err := cuda.Alloc[uint16](dev, n)
		if err != nil {
			return nil, err
		}
		outPtr = b.Ptr()
		closeOut = func() { _ = b.Close() }
		copyOutBF16 = b.CopyToHost
	} else {
		b, err := cuda.Alloc[float32](dev, n)
		if err != nil {
			return nil, err
		}
		outPtr = b.Ptr()
		closeOut = func() { _ = b.Close() }
		copyOutF32 = b.CopyToHost
	}
	defer closeOut()

	stream, err := dev.NewStream()
	if err != nil {
		return nil, err
	}
	defer func() { _ = stream.Close() }()
	timer, err := cuda.NewEventTimer(dev, []*cuda.Stream{stream})
	if err != nil {
		return nil, err
	}
	defer func() { _ = timer.Close() }()

	// 64 MiB L2 cache scrub buffer.
	const scrubWords = 16 * 1024 * 1024
	scrubBuf, err := cuda.Alloc[uint32](dev, scrubWords)
	if err != nil {
		return nil, err
	}
	defer func() { _ = scrubBuf.Close() }()
	var scrubSeed uint32
	scrubL2 := func() error {
		scrubSeed++
		return dev.WithContext(func() error {
			if err := scrubBuf.Ptr().MemsetD32Async(scrubSeed, scrubWords, stream.Raw()); err != nil {
				return err
			}
			return stream.Synchronize(nil)
		})
	}

	launchUnfused := func() error {
		return dev.WithContext(func() error {
			xPtr, rPtr, wPtr, oPtr := bufX.Ptr(), bufR.Ptr(), bufW.Ptr(), outPtr
			if err := fnAdd.LaunchRaw([3]uint32{addGrid, 1, 1}, [3]uint32{threads, 1, 1}, 0, stream.Raw(),
				[]unsafe.Pointer{unsafe.Pointer(&xPtr), unsafe.Pointer(&rPtr), unsafe.Pointer(&total32)}); err != nil {
				return err
			}
			return fnUnfused.LaunchRaw([3]uint32{uint32(cfg.Shape.Rows), 1, 1}, [3]uint32{threads, 1, 1}, 0, stream.Raw(),
				[]unsafe.Pointer{unsafe.Pointer(&rPtr), unsafe.Pointer(&wPtr), unsafe.Pointer(&oPtr), unsafe.Pointer(&rows32), unsafe.Pointer(&hidden32), unsafe.Pointer(&eps32)})
		})
	}
	launchFused := func() error {
		return dev.WithContext(func() error {
			xPtr, rPtr, wPtr, oPtr := bufX.Ptr(), bufR.Ptr(), bufW.Ptr(), outPtr
			return fnFused.LaunchRaw([3]uint32{uint32(cfg.Shape.Rows), 1, 1}, [3]uint32{threads, 1, 1}, uint32(smemBytes), stream.Raw(),
				[]unsafe.Pointer{unsafe.Pointer(&xPtr), unsafe.Pointer(&rPtr), unsafe.Pointer(&wPtr), unsafe.Pointer(&oPtr), unsafe.Pointer(&rows32), unsafe.Pointer(&hidden32), unsafe.Pointer(&eps32), unsafe.Pointer(&smem32)})
		})
	}

	report := &BenchReport{
		Evidence:      EvidenceMeasured,
		DeviceName:    devName,
		Arch:          fmt.Sprintf("sm_%d%d", major, minor),
		SMCount:       sms,
		DriverVersion: driverVer,
		Shape:         cfg.Shape,
		BF16Out:       cfg.BF16Out,
		Arm:           cfg.Arm,
	}

	if cfg.Verify {
		if err := bufR.CopyFromHost(hostR); err != nil {
			return nil, err
		}
		if err := launchFused(); err != nil {
			return nil, err
		}
		if err := stream.Synchronize(nil); err != nil {
			return nil, err
		}
		gotR := make([]float32, n)
		if err := bufR.CopyToHost(gotR); err != nil {
			return nil, err
		}
		if cfg.BF16Out {
			wantBF16, wantR, err := attn.ResidualRMSNormRefBF16(hostX, hostR, hostW, cfg.Shape)
			if err != nil {
				return nil, err
			}
			gotBF16 := make([]uint16, n)
			if err := copyOutBF16(gotBF16); err != nil {
				return nil, err
			}
			for i := range wantR {
				if math.Abs(float64(gotR[i]-wantR[i])) > 1e-5 {
					return nil, fmt.Errorf("rmsnorm-roofline: parity residual mismatch at %d", i)
				}
				d := int(gotBF16[i]) - int(wantBF16[i])
				if d < 0 {
					d = -d
				}
				if d > 1 {
					return nil, fmt.Errorf("rmsnorm-roofline: parity bf16 mismatch at %d: got 0x%04x want 0x%04x", i, gotBF16[i], wantBF16[i])
				}
			}
		} else {
			wantF32, wantR, err := attn.ResidualRMSNormRef(hostX, hostR, hostW, cfg.Shape)
			if err != nil {
				return nil, err
			}
			gotF32 := make([]float32, n)
			if err := copyOutF32(gotF32); err != nil {
				return nil, err
			}
			for i := range wantF32 {
				if math.Abs(float64(gotR[i]-wantR[i])) > 1e-5 {
					return nil, fmt.Errorf("rmsnorm-roofline: parity residual mismatch at %d", i)
				}
				if math.Abs(float64(gotF32[i]-wantF32[i])) > 2e-5*(1+math.Abs(float64(wantF32[i]))) {
					return nil, fmt.Errorf("rmsnorm-roofline: parity f32 mismatch at %d: got %g want %g", i, gotF32[i], wantF32[i])
				}
			}
		}
		report.ParityVerified = true
	}

	measure := func(fn func() error) (float64, error) {
		if err := scrubL2(); err != nil {
			return 0, err
		}
		d, err := timer.Measure(fn)
		return float64(d.Nanoseconds()), err
	}

	tm, err := attn.ResidualRMSNormTraffic(cfg.Shape, cfg.BF16Out)
	if err != nil {
		return nil, err
	}

	switch cfg.Arm {
	case "unfused":
		for i := 0; i < cfg.Warmup; i++ {
			if _, err := measure(launchUnfused); err != nil {
				return nil, err
			}
		}
		var sumNs float64
		for i := 0; i < cfg.Rounds; i++ {
			ns, err := measure(launchUnfused)
			if err != nil {
				return nil, err
			}
			sumNs += ns
		}
		avgNs := sumNs / float64(cfg.Rounds)
		report.UnfusedMedianUs = avgNs / 1e3
		report.UnfusedEffGBps = float64(tm.UnfusedBytes) / avgNs
		return report, nil

	case "fused":
		for i := 0; i < cfg.Warmup; i++ {
			if _, err := measure(launchFused); err != nil {
				return nil, err
			}
		}
		var sumNs float64
		for i := 0; i < cfg.Rounds; i++ {
			ns, err := measure(launchFused)
			if err != nil {
				return nil, err
			}
			sumNs += ns
		}
		avgNs := sumNs / float64(cfg.Rounds)
		report.FusedMedianUs = avgNs / 1e3
		report.FusedEffGBps = float64(tm.FusedBytes) / avgNs
		return report, nil

	default: // "all": ABBA interleaved timing + A/A null control.
		for i := 0; i < cfg.Warmup; i++ {
			if _, err := measure(launchUnfused); err != nil {
				return nil, err
			}
			if _, err := measure(launchFused); err != nil {
				return nil, err
			}
		}
		aaBlocks := make([]timing.Block, cfg.Rounds)
		for i := range aaBlocks {
			a1, err := measure(launchFused)
			if err != nil {
				return nil, err
			}
			b1, err := measure(launchFused)
			if err != nil {
				return nil, err
			}
			b2, err := measure(launchFused)
			if err != nil {
				return nil, err
			}
			a2, err := measure(launchFused)
			if err != nil {
				return nil, err
			}
			aaBlocks[i] = timing.Block{A1: a1, B1: b1, B2: b2, A2: a2}
		}
		aaSum, err := timing.Analyze(aaBlocks, 0)
		if err != nil {
			return nil, fmt.Errorf("rmsnorm-roofline: analyze A/A null control: %w", err)
		}
		report.AARatio = aaSum.Ratio

		abBlocks := make([]timing.Block, cfg.Rounds)
		for i := range abBlocks {
			a1, err := measure(launchUnfused)
			if err != nil {
				return nil, err
			}
			b1, err := measure(launchFused)
			if err != nil {
				return nil, err
			}
			b2, err := measure(launchFused)
			if err != nil {
				return nil, err
			}
			a2, err := measure(launchUnfused)
			if err != nil {
				return nil, err
			}
			abBlocks[i] = timing.Block{A1: a1, B1: b1, B2: b2, A2: a2}
		}
		abSum, err := timing.Analyze(abBlocks, 0)
		if err != nil {
			return nil, fmt.Errorf("rmsnorm-roofline: analyze ABBA blocks: %w", err)
		}
		report.UnfusedMedianUs = abSum.Baseline / 1e3
		report.FusedMedianUs = abSum.Candidate / 1e3
		report.Speedup = abSum.Ratio
		report.Wins = abSum.Wins
		report.Losses = abSum.Losses
		report.SignP = abSum.SignP
		report.UnfusedEffGBps = float64(tm.UnfusedBytes) / abSum.Baseline
		report.FusedEffGBps = float64(tm.FusedBytes) / abSum.Candidate
		return report, nil
	}
}
