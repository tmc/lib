package attn

import (
	"fmt"
	"math"
	"os"
	"strings"
	"testing"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	rawnvrtc "github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/host/timing"
)

// TestResidualRMSNormNative qualifies the unfused and fused ResidualAdd+RMSNorm
// CUDA kernels on a real NVIDIA GPU. It skips unless RMSNORM_NATIVE=1 is set
// and fails loudly if enabled without a valid inherited gpu-lock lease.
func TestResidualRMSNormNative(t *testing.T) {
	if os.Getenv("RMSNORM_NATIVE") != "1" {
		t.Skip("native qualification pending: RMSNORM_NATIVE=1 required")
	}
	if _, err := lock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native gate enabled but %v: run under gpu-lock", err)
	}
	cudatest.NVCC(t)

	if err := driver.Load(""); err != nil {
		t.Fatalf("driver.Load: %v", err)
	}
	if err := rawnvrtc.Load(""); err != nil {
		t.Fatalf("nvrtc.Load: %v", err)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatalf("cuda.NewDevice(0): %v", err)
	}
	defer func() { _ = dev.Close() }()

	devName, err := dev.Name()
	if err != nil {
		t.Fatalf("dev.Name: %v", err)
	}
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatalf("dev.ComputeCapability: %v", err)
	}
	sms, err := dev.MultiprocessorCount()
	if err != nil {
		t.Fatalf("dev.MultiprocessorCount: %v", err)
	}
	driverVer, _ := driver.DriverGetVersion()
	t.Logf("device=%q sm_%d%d sms=%d driver_version=%d", devName, major, minor, sms, driverVer)

	combinedSrc := UnfusedResidualAddSource + "\n" + UnfusedRMSNormSource + "\n" + FusedResidualRMSNormSource
	compiled, err := nvrtc.Compile(combinedSrc,
		nvrtc.WithName("residual_rmsnorm.cu"),
		nvrtc.WithPhysicalArch(major, minor),
		nvrtc.WithStandard("c++17"),
		nvrtc.WithNoCache(),
	)
	if err != nil {
		t.Fatalf("nvrtc.Compile residual_rmsnorm: %v", err)
	}
	mod, err := compiled.LoadModule(dev)
	if err != nil {
		t.Fatalf("LoadModule: %v", err)
	}
	defer func() { _ = mod.Close() }()

	fnAdd, err := mod.Function("residual_add_f32")
	if err != nil {
		t.Fatalf("Function(residual_add_f32): %v", err)
	}
	fnUnfusedF32, err := mod.Function("rmsnorm_unfused_f32")
	if err != nil {
		t.Fatalf("Function(rmsnorm_unfused_f32): %v", err)
	}
	fnUnfusedBF16, err := mod.Function("rmsnorm_unfused_f32_to_bf16")
	if err != nil {
		t.Fatalf("Function(rmsnorm_unfused_f32_to_bf16): %v", err)
	}
	fnFusedF32, err := mod.Function("fused_residual_rmsnorm_f32")
	if err != nil {
		t.Fatalf("Function(fused_residual_rmsnorm_f32): %v", err)
	}
	fnFusedBF16, err := mod.Function("fused_residual_rmsnorm_bf16")
	if err != nil {
		t.Fatalf("Function(fused_residual_rmsnorm_bf16): %v", err)
	}

	t.Run("parity", func(t *testing.T) {
		shapes := []ResidualRMSNormShape{
			{Rows: 1, Hidden: 2048, Eps: 1e-5},
			{Rows: 16, Hidden: 2048, Eps: 1e-5},
			{Rows: 256, Hidden: 4096, Eps: 1e-5},
			{Rows: 1024, Hidden: 4096, Eps: 1e-5},
			{Rows: 16, Hidden: 8192, Eps: 1e-5},
			{Rows: 7, Hidden: 129, Eps: 1e-5},
		}
		const threads = DefaultResidualRMSNormThreads
		for _, sh := range shapes {
			name := fmt.Sprintf("R%d_H%d", sh.Rows, sh.Hidden)
			t.Run(name, func(t *testing.T) {
				n := sh.Rows * sh.Hidden
				x := fillDeterministicF32(n, 1.25, sh.Hidden)
				res := fillDeterministicF32(n, 0.75, sh.Rows+5)
				w := fillDeterministicF32(sh.Hidden, 0.4, 17)
				for i := range w {
					w[i] += 1.0
				}
				wantF32, wantUpd, err := ResidualRMSNormRef(x, res, w, sh)
				if err != nil {
					t.Fatal(err)
				}
				wantBF16, _, err := ResidualRMSNormRefBF16(x, res, w, sh)
				if err != nil {
					t.Fatal(err)
				}

				bufX, err := cuda.Alloc[float32](dev, n)
				if err != nil {
					t.Fatal(err)
				}
				defer func() { _ = bufX.Close() }()
				bufR, err := cuda.Alloc[float32](dev, n)
				if err != nil {
					t.Fatal(err)
				}
				defer func() { _ = bufR.Close() }()
				bufW, err := cuda.Alloc[float32](dev, sh.Hidden)
				if err != nil {
					t.Fatal(err)
				}
				defer func() { _ = bufW.Close() }()
				bufOutF32, err := cuda.Alloc[float32](dev, n)
				if err != nil {
					t.Fatal(err)
				}
				defer func() { _ = bufOutF32.Close() }()
				bufOutBF16, err := cuda.Alloc[uint16](dev, n)
				if err != nil {
					t.Fatal(err)
				}
				defer func() { _ = bufOutBF16.Close() }()

				if err := bufX.CopyFromHost(x); err != nil {
					t.Fatal(err)
				}
				if err := bufW.CopyFromHost(w); err != nil {
					t.Fatal(err)
				}

				smemBytes, smemFloats := ResidualRMSNormSharedBytes(sh.Hidden)
				rows32 := int32(sh.Rows)
				hidden32 := int32(sh.Hidden)
				total32 := int32(n)
				eps32 := sh.Eps
				smem32 := int32(smemFloats)
				addGrid := uint32((n + threads - 1) / threads)
				if addGrid > 65535 {
					addGrid = 65535
				}

				gotUpd := make([]float32, n)
				gotF32 := make([]float32, n)
				gotBF16 := make([]uint16, n)

				// Unfused FP32.
				if err := bufR.CopyFromHost(res); err != nil {
					t.Fatal(err)
				}
				if err := dev.WithContext(func() error {
					xPtr, rPtr, wPtr, oPtr := bufX.Ptr(), bufR.Ptr(), bufW.Ptr(), bufOutF32.Ptr()
					if err := fnAdd.LaunchRaw([3]uint32{addGrid, 1, 1}, [3]uint32{threads, 1, 1}, 0, 0,
						[]unsafe.Pointer{unsafe.Pointer(&xPtr), unsafe.Pointer(&rPtr), unsafe.Pointer(&total32)}); err != nil {
						return err
					}
					if err := fnUnfusedF32.LaunchRaw([3]uint32{uint32(sh.Rows), 1, 1}, [3]uint32{threads, 1, 1}, 0, 0,
						[]unsafe.Pointer{unsafe.Pointer(&rPtr), unsafe.Pointer(&wPtr), unsafe.Pointer(&oPtr), unsafe.Pointer(&rows32), unsafe.Pointer(&hidden32), unsafe.Pointer(&eps32)}); err != nil {
						return err
					}
					return driver.CtxSynchronize()
				}); err != nil {
					t.Fatalf("unfused f32 launch: %v", err)
				}
				if err := bufR.CopyToHost(gotUpd); err != nil {
					t.Fatal(err)
				}
				if err := bufOutF32.CopyToHost(gotF32); err != nil {
					t.Fatal(err)
				}
				if absErr, _, idx := maxRelAbsDiffF32(gotUpd, wantUpd); absErr > 1e-5 {
					t.Fatalf("unfused f32 residual mismatch at %d: maxAbs=%g", idx, absErr)
				}
				if absErr, relErr, idx := maxRelAbsDiffF32(gotF32, wantF32); absErr > 2e-5 && relErr > 2e-5 {
					t.Fatalf("unfused f32 output mismatch at %d: maxAbs=%g maxRel=%g", idx, absErr, relErr)
				}

				// Fused FP32.
				if err := bufR.CopyFromHost(res); err != nil {
					t.Fatal(err)
				}
				if err := dev.WithContext(func() error {
					xPtr, rPtr, wPtr, oPtr := bufX.Ptr(), bufR.Ptr(), bufW.Ptr(), bufOutF32.Ptr()
					if err := fnFusedF32.LaunchRaw([3]uint32{uint32(sh.Rows), 1, 1}, [3]uint32{threads, 1, 1}, uint32(smemBytes), 0,
						[]unsafe.Pointer{unsafe.Pointer(&xPtr), unsafe.Pointer(&rPtr), unsafe.Pointer(&wPtr), unsafe.Pointer(&oPtr), unsafe.Pointer(&rows32), unsafe.Pointer(&hidden32), unsafe.Pointer(&eps32), unsafe.Pointer(&smem32)}); err != nil {
						return err
					}
					return driver.CtxSynchronize()
				}); err != nil {
					t.Fatalf("fused f32 launch: %v", err)
				}
				if err := bufR.CopyToHost(gotUpd); err != nil {
					t.Fatal(err)
				}
				if err := bufOutF32.CopyToHost(gotF32); err != nil {
					t.Fatal(err)
				}
				if absErr, _, idx := maxRelAbsDiffF32(gotUpd, wantUpd); absErr > 1e-5 {
					t.Fatalf("fused f32 residual mismatch at %d: maxAbs=%g", idx, absErr)
				}
				if absErr, relErr, idx := maxRelAbsDiffF32(gotF32, wantF32); absErr > 2e-5 && relErr > 2e-5 {
					t.Fatalf("fused f32 output mismatch at %d: maxAbs=%g maxRel=%g", idx, absErr, relErr)
				}

				// Fused BF16.
				if err := bufR.CopyFromHost(res); err != nil {
					t.Fatal(err)
				}
				if err := dev.WithContext(func() error {
					xPtr, rPtr, wPtr, oPtr := bufX.Ptr(), bufR.Ptr(), bufW.Ptr(), bufOutBF16.Ptr()
					if err := fnFusedBF16.LaunchRaw([3]uint32{uint32(sh.Rows), 1, 1}, [3]uint32{threads, 1, 1}, uint32(smemBytes), 0,
						[]unsafe.Pointer{unsafe.Pointer(&xPtr), unsafe.Pointer(&rPtr), unsafe.Pointer(&wPtr), unsafe.Pointer(&oPtr), unsafe.Pointer(&rows32), unsafe.Pointer(&hidden32), unsafe.Pointer(&eps32), unsafe.Pointer(&smem32)}); err != nil {
						return err
					}
					return driver.CtxSynchronize()
				}); err != nil {
					t.Fatalf("fused bf16 launch: %v", err)
				}
				if err := bufOutBF16.CopyToHost(gotBF16); err != nil {
					t.Fatal(err)
				}
				for i := range wantBF16 {
					d := int(gotBF16[i]) - int(wantBF16[i])
					if d < 0 {
						d = -d
					}
					if d > 1 {
						t.Fatalf("fused bf16 output mismatch at %d: got 0x%04x, want 0x%04x", i, gotBF16[i], wantBF16[i])
					}
				}

				// Unfused BF16.
				if err := bufR.CopyFromHost(res); err != nil {
					t.Fatal(err)
				}
				if err := dev.WithContext(func() error {
					xPtr, rPtr, wPtr, oPtr := bufX.Ptr(), bufR.Ptr(), bufW.Ptr(), bufOutBF16.Ptr()
					if err := fnAdd.LaunchRaw([3]uint32{addGrid, 1, 1}, [3]uint32{threads, 1, 1}, 0, 0,
						[]unsafe.Pointer{unsafe.Pointer(&xPtr), unsafe.Pointer(&rPtr), unsafe.Pointer(&total32)}); err != nil {
						return err
					}
					if err := fnUnfusedBF16.LaunchRaw([3]uint32{uint32(sh.Rows), 1, 1}, [3]uint32{threads, 1, 1}, 0, 0,
						[]unsafe.Pointer{unsafe.Pointer(&rPtr), unsafe.Pointer(&wPtr), unsafe.Pointer(&oPtr), unsafe.Pointer(&rows32), unsafe.Pointer(&hidden32), unsafe.Pointer(&eps32)}); err != nil {
						return err
					}
					return driver.CtxSynchronize()
				}); err != nil {
					t.Fatalf("unfused bf16 launch: %v", err)
				}
				if err := bufOutBF16.CopyToHost(gotBF16); err != nil {
					t.Fatal(err)
				}
				for i := range wantBF16 {
					d := int(gotBF16[i]) - int(wantBF16[i])
					if d < 0 {
						d = -d
					}
					if d > 1 {
						t.Fatalf("unfused bf16 output mismatch at %d: got 0x%04x, want 0x%04x", i, gotBF16[i], wantBF16[i])
					}
				}
			})
		}
	})

	t.Run("planted_device_mutant", func(t *testing.T) {
		mutSrc := strings.Replace(FusedResidualRMSNormSource, "+ eps)", "+ 0.0f)", 1)
		mutMod, err := nvrtc.Compile(mutSrc,
			nvrtc.WithName("residual_rmsnorm_mutant.cu"),
			nvrtc.WithPhysicalArch(major, minor),
			nvrtc.WithStandard("c++17"),
			nvrtc.WithNoCache(),
		)
		if err != nil {
			t.Fatalf("compile mutant: %v", err)
		}
		loaded, err := mutMod.LoadModule(dev)
		if err != nil {
			t.Fatalf("load mutant: %v", err)
		}
		defer func() { _ = loaded.Close() }()
		fnMut, err := loaded.Function("fused_residual_rmsnorm_f32")
		if err != nil {
			t.Fatal(err)
		}
		const hidden = 256
		zeros := make([]float32, hidden)
		ones := make([]float32, hidden)
		for i := range ones {
			ones[i] = 1
		}
		bufX, err := cuda.Alloc[float32](dev, hidden)
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = bufX.Close() }()
		bufR, err := cuda.Alloc[float32](dev, hidden)
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = bufR.Close() }()
		bufW, err := cuda.Alloc[float32](dev, hidden)
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = bufW.Close() }()
		bufO, err := cuda.Alloc[float32](dev, hidden)
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = bufO.Close() }()
		if err := bufX.CopyFromHost(zeros); err != nil {
			t.Fatal(err)
		}
		if err := bufR.CopyFromHost(zeros); err != nil {
			t.Fatal(err)
		}
		if err := bufW.CopyFromHost(ones); err != nil {
			t.Fatal(err)
		}
		smemBytes, smemFloats := ResidualRMSNormSharedBytes(hidden)
		rows32, hidden32, eps32, smem32 := int32(1), int32(hidden), float32(1e-5), int32(smemFloats)
		if err := dev.WithContext(func() error {
			xPtr, rPtr, wPtr, oPtr := bufX.Ptr(), bufR.Ptr(), bufW.Ptr(), bufO.Ptr()
			if err := fnMut.LaunchRaw([3]uint32{1, 1, 1}, [3]uint32{256, 1, 1}, uint32(smemBytes), 0,
				[]unsafe.Pointer{unsafe.Pointer(&xPtr), unsafe.Pointer(&rPtr), unsafe.Pointer(&wPtr), unsafe.Pointer(&oPtr), unsafe.Pointer(&rows32), unsafe.Pointer(&hidden32), unsafe.Pointer(&eps32), unsafe.Pointer(&smem32)}); err != nil {
				return err
			}
			return driver.CtxSynchronize()
		}); err != nil {
			t.Fatal(err)
		}
		got := make([]float32, hidden)
		if err := bufO.CopyToHost(got); err != nil {
			t.Fatal(err)
		}
		if !math.IsNaN(float64(got[0])) && !math.IsInf(float64(got[0]), 0) {
			t.Fatalf("device drop-eps mutant escaped: got[0]=%v, want NaN/Inf", got[0])
		}
	})

	t.Run("timing_abba_and_aa_null_control", func(t *testing.T) {
		const (
			rows    = 1024
			hidden  = 4096
			n       = rows * hidden
			threads = DefaultResidualRMSNormThreads
			blocksN = 12
		)
		stream, err := dev.NewStream()
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = stream.Close() }()
		timer, err := cuda.NewEventTimer(dev, []*cuda.Stream{stream})
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = timer.Close() }()

		// 64 MiB cold-L2 scrub buffer (> 24 MiB GB10 L2 and > 48 MiB L4 L2).
		const scrubWords = 16 * 1024 * 1024
		scrubBuf, err := cuda.Alloc[uint32](dev, scrubWords)
		if err != nil {
			t.Fatal(err)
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

		bufX, err := cuda.Alloc[float32](dev, n)
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = bufX.Close() }()
		bufR, err := cuda.Alloc[float32](dev, n)
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = bufR.Close() }()
		bufW, err := cuda.Alloc[float32](dev, hidden)
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = bufW.Close() }()
		bufOut, err := cuda.Alloc[float32](dev, n)
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = bufOut.Close() }()

		if err := bufX.CopyFromHost(fillDeterministicF32(n, 0.5, 1)); err != nil {
			t.Fatal(err)
		}
		if err := bufR.CopyFromHost(fillDeterministicF32(n, 0.5, 2)); err != nil {
			t.Fatal(err)
		}
		if err := bufW.CopyFromHost(fillDeterministicF32(hidden, 0.25, 3)); err != nil {
			t.Fatal(err)
		}

		smemBytes, smemFloats := ResidualRMSNormSharedBytes(hidden)
		rows32, hidden32, total32, eps32, smem32 := int32(rows), int32(hidden), int32(n), float32(1e-5), int32(smemFloats)
		addGrid := uint32((n + threads - 1) / threads)
		if addGrid > 65535 {
			addGrid = 65535
		}

		measureUnfused := func() (float64, error) {
			if err := scrubL2(); err != nil {
				return 0, err
			}
			d, err := timer.Measure(func() error {
				return dev.WithContext(func() error {
					xPtr, rPtr, wPtr, oPtr := bufX.Ptr(), bufR.Ptr(), bufW.Ptr(), bufOut.Ptr()
					if err := fnAdd.LaunchRaw([3]uint32{addGrid, 1, 1}, [3]uint32{threads, 1, 1}, 0, stream.Raw(),
						[]unsafe.Pointer{unsafe.Pointer(&xPtr), unsafe.Pointer(&rPtr), unsafe.Pointer(&total32)}); err != nil {
						return err
					}
					return fnUnfusedF32.LaunchRaw([3]uint32{uint32(rows), 1, 1}, [3]uint32{threads, 1, 1}, 0, stream.Raw(),
						[]unsafe.Pointer{unsafe.Pointer(&rPtr), unsafe.Pointer(&wPtr), unsafe.Pointer(&oPtr), unsafe.Pointer(&rows32), unsafe.Pointer(&hidden32), unsafe.Pointer(&eps32)})
				})
			})
			return float64(d.Nanoseconds()), err
		}

		measureFused := func() (float64, error) {
			if err := scrubL2(); err != nil {
				return 0, err
			}
			d, err := timer.Measure(func() error {
				return dev.WithContext(func() error {
					xPtr, rPtr, wPtr, oPtr := bufX.Ptr(), bufR.Ptr(), bufW.Ptr(), bufOut.Ptr()
					return fnFusedF32.LaunchRaw([3]uint32{uint32(rows), 1, 1}, [3]uint32{threads, 1, 1}, uint32(smemBytes), stream.Raw(),
						[]unsafe.Pointer{unsafe.Pointer(&xPtr), unsafe.Pointer(&rPtr), unsafe.Pointer(&wPtr), unsafe.Pointer(&oPtr), unsafe.Pointer(&rows32), unsafe.Pointer(&hidden32), unsafe.Pointer(&eps32), unsafe.Pointer(&smem32)})
				})
			})
			return float64(d.Nanoseconds()), err
		}

		// Warmup.
		for i := 0; i < 4; i++ {
			if _, err := measureUnfused(); err != nil {
				t.Fatal(err)
			}
			if _, err := measureFused(); err != nil {
				t.Fatal(err)
			}
		}

		// A/A null control (fused vs fused).
		aaBlocks := make([]timing.Block, blocksN)
		for i := range aaBlocks {
			a1, err := measureFused()
			if err != nil {
				t.Fatal(err)
			}
			b1, err := measureFused()
			if err != nil {
				t.Fatal(err)
			}
			b2, err := measureFused()
			if err != nil {
				t.Fatal(err)
			}
			a2, err := measureFused()
			if err != nil {
				t.Fatal(err)
			}
			aaBlocks[i] = timing.Block{A1: a1, B1: b1, B2: b2, A2: a2}
		}
		aaSummary, err := timing.Analyze(aaBlocks, 0)
		if err != nil {
			t.Fatalf("timing.Analyze(AA): %v", err)
		}
		t.Logf("A/A null control (fused vs fused, %dx%d): ratio=%.4f baseline=%.1fus sign_p=%.4f",
			rows, hidden, aaSummary.Ratio, aaSummary.Baseline/1e3, aaSummary.SignP)
		if aaSummary.Ratio < 0.85 || aaSummary.Ratio > 1.15 {
			t.Fatalf("A/A null control drifted outside [0.85, 1.15]: ratio=%.4f", aaSummary.Ratio)
		}

		// A/B interleaved ABBA timing (unfused vs fused).
		abBlocks := make([]timing.Block, blocksN)
		for i := range abBlocks {
			a1, err := measureUnfused()
			if err != nil {
				t.Fatal(err)
			}
			b1, err := measureFused()
			if err != nil {
				t.Fatal(err)
			}
			b2, err := measureFused()
			if err != nil {
				t.Fatal(err)
			}
			a2, err := measureUnfused()
			if err != nil {
				t.Fatal(err)
			}
			abBlocks[i] = timing.Block{A1: a1, B1: b1, B2: b2, A2: a2}
		}
		abSummary, err := timing.Analyze(abBlocks, 0)
		if err != nil {
			t.Fatalf("timing.Analyze(AB): %v", err)
		}
		tm, err := ResidualRMSNormTraffic(ResidualRMSNormShape{Rows: rows, Hidden: hidden, Eps: 1e-5}, false)
		if err != nil {
			t.Fatal(err)
		}
		unfusedGBps := float64(tm.UnfusedBytes) / abSummary.Baseline
		fusedGBps := float64(tm.FusedBytes) / abSummary.Candidate
		t.Logf("ABBA cold-L2 (%dx%d FP32): unfused=%.1fus (%.1f GB/s eff) fused=%.1fus (%.1f GB/s eff) speedup=%.3fx wins=%d/%d sign_p=%.4g",
			rows, hidden, abSummary.Baseline/1e3, unfusedGBps, abSummary.Candidate/1e3, fusedGBps,
			abSummary.Ratio, abSummary.Wins, abSummary.Wins+abSummary.Losses, abSummary.SignP)
	})
}
