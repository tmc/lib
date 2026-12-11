package kernelfuzz

import (
	"context"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/nn/hostemu"
	"github.com/tmc/lib/nvidia/x/obs/sanpatch"
)

func requireNativeRouteAGate(t *testing.T) {
	t.Helper()
	if os.Getenv("KERNELFUZZ_NATIVE_GPU") != "1" {
		t.Skip("native qualification pending: set KERNELFUZZ_NATIVE_GPU=1 under gpu-lock to run Route A GPU qualification")
	}
	h, err := lock.Ensure(t.Context(), lock.WithLabel(t.Name()))
	if err != nil {
		t.Fatalf("KERNELFUZZ_NATIVE_GPU=1 acquire gpu-lock: %v", err)
	}
	t.Cleanup(func() {
		if err := h.Close(); err != nil {
			t.Errorf("release gpu-lock: %v", err)
		}
	})
	t.Logf("gpu-lock: %s", h.Dir())
}

// routeACUDAShim adapts the shared hostemu calibration sources (K3, K4, K5, K7, K8)
// for nvcc --cubin compilation with extern "C" linkage.
const routeACUDAShim = `#include <cmath>
#include <cstdint>
extern "C" {
`

var cudaDeviceReplacer = strings.NewReplacer(
	"std::numeric_limits<float>::quiet_NaN()", "__int_as_float(0x7fc00000)",
	"std::ldexp(", "ldexpf(",
	"std::isnan(", "isnan(",
	"std::isinf(", "isinf(",
	"std::fabs(", "fabsf(",
	"std::nearbyint(", "nearbyintf(",
)

func compileRouteACubin(t *testing.T, nvcc, arch, dir, name, src string, defines ...string) []byte {
	t.Helper()
	gpuSrc := cudaDeviceReplacer.Replace(src)
	fullSrc := routeACUDAShim + gpuSrc + "\n}\n"
	srcPath := filepath.Join(dir, name+".cu")
	outPath := filepath.Join(dir, name+".cubin")
	if err := os.WriteFile(srcPath, []byte(fullSrc), 0o644); err != nil {
		t.Fatalf("write %s: %v", srcPath, err)
	}
	args := []string{"-std=c++20", "-arch=" + arch, "--cubin"}
	args = append(args, defines...)
	args = append(args, "-o", outPath, srcPath)
	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, nvcc, args...)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("nvcc %s (%s): %v\n%s", name, arch, err, out)
	}
	cubin, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatalf("read %s: %v", outPath, err)
	}
	return cubin
}

// TestRouteANativeK3RaggedOOBAndControls runs the end-to-end Route A oracle on
// real CUDA hardware (env-gated on KERNELFUZZ_NATIVE_GPU=1 + GPU_LOCK_HELD=1):
//   - Installs sanpatch.Oracle BEFORE first CUDA call with Control 0 + Rule 5 liveness.
//   - Positive control K3 (ragged tail): sanpatch catches buggy K3 OOB without
//     poisoning the context; fixed K3 passes with 0 violations and exact FP64;
//     exact same raw tape replays on CPU hostemu under ASan.
//   - Positive controls K5 (outlier quant), K7 (counter-bounded retry), and K8
//     (OCP FP8 E4M3FN): GPU execution matches hostemu replay 1:1 with 0 false
//     sanpatch violations on fixed kernels.
func TestRouteANativeK3RaggedOOBAndControls(t *testing.T) {
	requireNativeRouteAGate(t)

	nvcc, _ := cudatest.NVCC(t)
	arch := os.Getenv("KERNELFUZZ_GPU_ARCH")
	if arch == "" {
		arch = "sm_121a"
	}
	cudatest.SkipUnlessTarget(t, nvcc, arch)

	dir := t.TempDir()
	ctx, cancel := context.WithTimeout(context.Background(), 180*time.Second)
	defer cancel()

	patchCubin, info, err := sanpatch.CompilePatchCubin(ctx, nvcc, arch, dir)
	if err != nil {
		t.Fatalf("CompilePatchCubin(%s): %v", arch, err)
	}
	t.Logf("Route A Control 0 PASS: patch arch=sm_%d sym=%s count=%d", info.Arch, info.SymbolName, info.SymbolCount)

	k3BugCubin := compileRouteACubin(t, nvcc, arch, dir, "k3_bug", K3RaggedTileSrc, "-DKERNEL_FIXED=0")
	k3FixCubin := compileRouteACubin(t, nvcc, arch, dir, "k3_fix", K3RaggedTileSrc, "-DKERNEL_FIXED=1")
	k5BugCubin := compileRouteACubin(t, nvcc, arch, dir, "k5_bug", K5OutlierQuantSrc, "-DKERNEL_FIXED=0")
	k5FixCubin := compileRouteACubin(t, nvcc, arch, dir, "k5_fix", K5OutlierQuantSrc, "-DKERNEL_FIXED=1")
	k7Cubin := compileRouteACubin(t, nvcc, arch, dir, "k7", K7CounterBoundedRetrySrc)
	k8BugCubin := compileRouteACubin(t, nvcc, arch, dir, "k8_bug", K8FP8E4M3ReduceSrc, "-DKERNEL_FIXED=0")
	k8FixCubin := compileRouteACubin(t, nvcc, arch, dir, "k8_fix", K8FP8E4M3ReduceSrc, "-DKERNEL_FIXED=1")

	oracle, err := sanpatch.Install(sanpatch.Config{PatchCubin: patchCubin})
	if err != nil {
		t.Fatalf("sanpatch.Install: %v", err)
	}
	defer func() { _ = oracle.Close() }()

	if err := driver.Load(""); err != nil {
		t.Fatalf("driver.Load: %v", err)
	}
	if err := cuda.Init(); err != nil {
		t.Fatalf("cuda.Init: %v", err)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatalf("cuda.NewDevice(0): %v", err)
	}
	defer func() { _ = dev.Close() }()

	pctx, err := dev.PrimaryContext()
	if err != nil {
		t.Fatalf("PrimaryContext: %v", err)
	}
	rawCtx := pctx.Raw()
	stream := dev.DefaultStream()

	// 1. K3 ragged tail OOB caught by sanpatch non-poisoningly + replayed on hostemu ASan.
	t.Run("k3_ragged_oob_and_hostemu_replay", func(t *testing.T) {
		var raggedTape []byte
		var plan RouteAPlan
		for b1 := range 16 {
			tp := []byte{0, byte(b1), 0, 7, 11, 13, 17, 19}
			p := DecodeK3RouteAPlan(tp)
			if int(p.Scalars[0])%32 != 0 {
				raggedTape = tp
				plan = p
				break
			}
		}
		if raggedTape == nil {
			t.Fatal("no ragged K3 tape found")
		}
		if err := CheckPlanGPUSafety(plan, 48); err != nil {
			t.Fatalf("CheckPlanGPUSafety: %v", err)
		}

		n := int(plan.Scalars[0])
		scale := math.Float32frombits(uint32(plan.Scalars[1]))
		xHost := BytesToFloat32s(plan.Buffers[0])

		xDev, err := cuda.Alloc[float32](dev, n)
		if err != nil {
			t.Fatalf("Alloc(x): %v", err)
		}
		defer func() { _ = xDev.Close() }()
		yDev, err := cuda.Alloc[float32](dev, n)
		if err != nil {
			t.Fatalf("Alloc(y): %v", err)
		}
		defer func() { _ = yDev.Close() }()
		if err := xDev.CopyFromHost(xHost); err != nil {
			t.Fatalf("CopyFromHost(x): %v", err)
		}

		modBug, err := cuda.LoadModule(dev, k3BugCubin)
		if err != nil {
			t.Fatalf("LoadModule(k3_bug): %v", err)
		}
		defer func() { _ = modBug.Close() }()
		fnBug, err := modBug.Function("k3_ragged_tile")
		if err != nil {
			t.Fatalf("Function(k3_bug): %v", err)
		}

		modFix, err := cuda.LoadModule(dev, k3FixCubin)
		if err != nil {
			t.Fatalf("LoadModule(k3_fix): %v", err)
		}
		defer func() { _ = modFix.Close() }()
		fnFix, err := modFix.Function("k3_ragged_tile")
		if err != nil {
			t.Fatalf("Function(k3_fix): %v", err)
		}

		xBase, xBytes := xDev.Allocation()
		yBase, yBytes := yDev.Allocation()
		if err := oracle.SetRanges(
			sanpatch.Range{Lo: uint64(xBase), Hi: uint64(xBase) + xBytes},
			sanpatch.Range{Lo: uint64(yBase), Hi: uint64(yBase) + yBytes},
		); err != nil {
			t.Fatalf("SetRanges: %v", err)
		}

		// Buggy K3 launch: must detect OOB violations without poisoning context.
		if err := fnBug.Grid(uint32(plan.Grid.X), 1, 1).Block(uint32(plan.Block.X), 1, 1).On(stream).Launch(xDev, yDev, int32(n), scale); err != nil {
			t.Fatalf("k3_bug Launch: %v", err)
		}
		bugSnap, err := oracle.Snapshot(rawCtx, stream.Raw())
		if err != nil {
			t.Fatalf("k3_bug Snapshot: %v", err)
		}
		if err := sanpatch.CheckLiveness(oracle.Stats()); err != nil {
			t.Fatalf("CheckLiveness: %v", err)
		}
		if bugSnap.Violations == 0 {
			t.Fatalf("k3_bug missed ragged OOB (n=%d grid=%d): snap=%+v", n, plan.Grid.X, bugSnap)
		}
		v, _ := bugSnap.Violation()
		t.Logf("K3 GPU OOB caught: n=%d violations=%d first_pc=%#x first_addr=%#x size=%d", n, bugSnap.Violations, v.PC, v.Addr, v.Size)

		// Fixed K3 on the SAME context proves context remained unpoisoned + 0 violations + FP64 match.
		if err := fnFix.Grid(uint32(plan.Grid.X), 1, 1).Block(uint32(plan.Block.X), 1, 1).On(stream).Launch(xDev, yDev, int32(n), scale); err != nil {
			t.Fatalf("k3_fix Launch (context poisoned?): %v", err)
		}
		fixSnap, err := oracle.Snapshot(rawCtx, stream.Raw())
		if err != nil {
			t.Fatalf("k3_fix Snapshot: %v", err)
		}
		if fixSnap.Violations != 0 {
			t.Fatalf("k3_fix unexpected violations: %+v", fixSnap)
		}
		yHost := make([]float32, n)
		if err := yDev.CopyToHost(yHost); err != nil {
			t.Fatalf("CopyToHost(y): %v", err)
		}
		if err := CompareFP64(yHost, plan.WantFP64, plan.Tol); err != nil {
			t.Fatalf("k3_fix FP64 mismatch: %v", err)
		}

		// 1:1 replay of the exact same raw tape on CPU hostemu ASan.
		wBug := compileOrSkip(t, K3DetKernel(false, 4096, false, "-fsanitize=address"))
		if _, err := ReplayOnHostemu(ctx, wBug, plan); err == nil {
			t.Fatal("hostemu ASan replay of K3 failing tape unexpectedly succeeded")
		}
	})

	// 2. K5 outlier quant: select a tape confirmed to fail k5_bug on hostemu,
	// assert GPU FP64 catches k5_bug, and fixed passes with 0 violations.
	t.Run("k5_outlier_quant_gpu_control", func(t *testing.T) {
		wBug := compileOrSkip(t, K5DetKernel(false, 4096, false))
		var plan RouteAPlan
		found := false
		for b2 := range 32 {
			tp := []byte{2, 1, byte(b2), 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49}
			p := DecodeK5RouteAPlan(tp)
			o, err := ReplayOnHostemu(ctx, wBug, p)
			if err == nil && o.FP64Err != nil {
				plan = p
				found = true
				break
			}
		}
		if !found {
			t.Fatal("failed to find K5 catching tape on hostemu")
		}
		rows, cols := int(plan.Scalars[0]), int(plan.Scalars[1])
		n := rows * cols
		xDev, err := cuda.Alloc[float32](dev, n)
		if err != nil {
			t.Fatalf("Alloc(x): %v", err)
		}
		defer func() { _ = xDev.Close() }()
		yDev, err := cuda.Alloc[float32](dev, n)
		if err != nil {
			t.Fatalf("Alloc(y): %v", err)
		}
		defer func() { _ = yDev.Close() }()
		if err := xDev.CopyFromHost(BytesToFloat32s(plan.Buffers[0])); err != nil {
			t.Fatalf("CopyFromHost: %v", err)
		}
		xBase, xBytes := xDev.Allocation()
		yBase, yBytes := yDev.Allocation()
		if err := oracle.SetRanges(
			sanpatch.Range{Lo: uint64(xBase), Hi: uint64(xBase) + xBytes},
			sanpatch.Range{Lo: uint64(yBase), Hi: uint64(yBase) + yBytes},
		); err != nil {
			t.Fatalf("SetRanges: %v", err)
		}

		runK5 := func(cubin []byte) ([]float32, sanpatch.Tracker) {
			mod, err := cuda.LoadModule(dev, cubin)
			if err != nil {
				t.Fatalf("LoadModule: %v", err)
			}
			defer func() { _ = mod.Close() }()
			fn, err := mod.Function("k5_outlier_quant")
			if err != nil {
				t.Fatalf("Function: %v", err)
			}
			if err := fn.Grid(uint32(rows), 1, 1).Block(1, 1, 1).On(stream).Launch(xDev, yDev, int32(rows), int32(cols)); err != nil {
				t.Fatalf("Launch: %v", err)
			}
			snap, err := oracle.Snapshot(rawCtx, stream.Raw())
			if err != nil {
				t.Fatalf("Snapshot: %v", err)
			}
			got := make([]float32, n)
			if err := yDev.CopyToHost(got); err != nil {
				t.Fatalf("CopyToHost: %v", err)
			}
			return got, snap
		}

		gotBug, snapBug := runK5(k5BugCubin)
		if snapBug.Violations != 0 {
			t.Fatalf("k5_bug unexpected mem violations: %+v", snapBug)
		}
		if CompareFP64(gotBug, plan.WantFP64, plan.Tol) == nil {
			t.Fatalf("k5_bug unexpectedly matched FP64 on GPU (rows=%d cols=%d)", rows, cols)
		}
		gotFix, snapFix := runK5(k5FixCubin)
		if snapFix.Violations != 0 {
			t.Fatalf("k5_fix unexpected mem violations: %+v", snapFix)
		}
		if err := CompareFP64(gotFix, plan.WantFP64, plan.Tol); err != nil {
			t.Fatalf("k5_fix GPU FP64 mismatch: %v", err)
		}
	})

	// 3. K7 counter-bounded retry: live completion on GPU with 0 violations and exact FP64.
	t.Run("k7_counter_bounded_retry_gpu_control", func(t *testing.T) {
		cfg := K7Config{N: 32, MaxRetries: 1000, GridX: 2}
		plan := DecodeK7RouteAPlan(cfg, []byte{1, 2, 3, 4})
		xDev, err := cuda.Alloc[float32](dev, cfg.N)
		if err != nil {
			t.Fatalf("Alloc(x): %v", err)
		}
		defer func() { _ = xDev.Close() }()
		outDev, err := cuda.Alloc[float32](dev, 1)
		if err != nil {
			t.Fatalf("Alloc(out): %v", err)
		}
		defer func() { _ = outDev.Close() }()
		readyDev, err := cuda.Alloc[uint32](dev, 1)
		if err != nil {
			t.Fatalf("Alloc(ready): %v", err)
		}
		defer func() { _ = readyDev.Close() }()
		if err := xDev.CopyFromHost(BytesToFloat32s(plan.Buffers[0])); err != nil {
			t.Fatalf("CopyFromHost(x): %v", err)
		}
		if err := readyDev.CopyFromHost([]uint32{0}); err != nil {
			t.Fatalf("CopyFromHost(ready): %v", err)
		}

		xB, xS := xDev.Allocation()
		oB, oS := outDev.Allocation()
		rB, rS := readyDev.Allocation()
		if err := oracle.SetRanges(
			sanpatch.Range{Lo: uint64(xB), Hi: uint64(xB) + xS},
			sanpatch.Range{Lo: uint64(oB), Hi: uint64(oB) + oS},
			sanpatch.Range{Lo: uint64(rB), Hi: uint64(rB) + rS},
		); err != nil {
			t.Fatalf("SetRanges: %v", err)
		}

		mod, err := cuda.LoadModule(dev, k7Cubin)
		if err != nil {
			t.Fatalf("LoadModule(k7): %v", err)
		}
		defer func() { _ = mod.Close() }()
		fn, err := mod.Function("k7_counter_bounded_retry")
		if err != nil {
			t.Fatalf("Function(k7): %v", err)
		}
		if err := fn.Grid(uint32(cfg.GridX), 1, 1).Block(1, 1, 1).On(stream).Launch(xDev, outDev, readyDev, int32(cfg.N), int32(cfg.MaxRetries)); err != nil {
			t.Fatalf("Launch(k7): %v", err)
		}
		snap, err := oracle.Snapshot(rawCtx, stream.Raw())
		if err != nil {
			t.Fatalf("Snapshot(k7): %v", err)
		}
		if snap.Violations != 0 {
			t.Fatalf("k7 unexpected violations: %+v", snap)
		}
		got := make([]float32, 1)
		if err := outDev.CopyToHost(got); err != nil {
			t.Fatalf("CopyToHost(k7): %v", err)
		}
		if err := CompareFP64(got, plan.WantFP64, plan.Tol); err != nil {
			t.Fatalf("k7 GPU FP64 mismatch: %v", err)
		}
	})

	// 4. K8 OCP FP8 E4M3FN: GPU catches buggy decoder and replays 1:1 on hostemu.
	t.Run("k8_fp8_e4m3_gpu_and_hostemu_replay", func(t *testing.T) {
		wBug := compileOrSkip(t, K8DetKernel(false, 4096, false))
		var plan RouteAPlan
		found := false
		for b0 := range 32 {
			tp := []byte{byte(b0), 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20}
			p := DecodeK8RouteAPlan(tp)
			o, err := ReplayOnHostemu(ctx, wBug, p)
			if err == nil && o.FP64Err != nil {
				plan = p
				found = true
				break
			}
		}
		if !found {
			t.Fatal("failed to find K8 catching tape")
		}

		n := int(plan.Scalars[0])
		xDev, err := cuda.Alloc[uint8](dev, n)
		if err != nil {
			t.Fatalf("Alloc(x_fp8): %v", err)
		}
		defer func() { _ = xDev.Close() }()
		outDev, err := cuda.Alloc[float32](dev, 1)
		if err != nil {
			t.Fatalf("Alloc(out): %v", err)
		}
		defer func() { _ = outDev.Close() }()
		if err := xDev.CopyFromHost(plan.Buffers[0]); err != nil {
			t.Fatalf("CopyFromHost(x_fp8): %v", err)
		}

		xB, xS := xDev.Allocation()
		oB, oS := outDev.Allocation()
		if err := oracle.SetRanges(
			sanpatch.Range{Lo: uint64(xB), Hi: uint64(xB) + xS},
			sanpatch.Range{Lo: uint64(oB), Hi: uint64(oB) + oS},
		); err != nil {
			t.Fatalf("SetRanges: %v", err)
		}

		runK8 := func(cubin []byte) ([]float32, sanpatch.Tracker) {
			mod, err := cuda.LoadModule(dev, cubin)
			if err != nil {
				t.Fatalf("LoadModule(k8): %v", err)
			}
			defer func() { _ = mod.Close() }()
			fn, err := mod.Function("k8_fp8_e4m3_reduce")
			if err != nil {
				t.Fatalf("Function(k8): %v", err)
			}
			if err := fn.Grid(1, 1, 1).Block(1, 1, 1).On(stream).Launch(xDev, outDev, int32(n)); err != nil {
				t.Fatalf("Launch(k8): %v", err)
			}
			snap, err := oracle.Snapshot(rawCtx, stream.Raw())
			if err != nil {
				t.Fatalf("Snapshot(k8): %v", err)
			}
			got := make([]float32, 1)
			if err := outDev.CopyToHost(got); err != nil {
				t.Fatalf("CopyToHost(k8): %v", err)
			}
			return got, snap
		}

		gotBug, snapBug := runK8(k8BugCubin)
		if snapBug.Violations != 0 {
			t.Fatalf("k8_bug unexpected violations: %+v", snapBug)
		}
		if CompareFP64(gotBug, plan.WantFP64, plan.Tol) == nil {
			t.Fatalf("k8_bug unexpectedly matched FP64 on GPU (got=%v want=%v)", gotBug, plan.WantFP64)
		}

		gotFix, snapFix := runK8(k8FixCubin)
		if snapFix.Violations != 0 {
			t.Fatalf("k8_fix unexpected violations: %+v", snapFix)
		}
		if err := CompareFP64(gotFix, plan.WantFP64, plan.Tol); err != nil {
			t.Fatalf("k8_fix GPU FP64 mismatch: %v", err)
		}

		// Confirm fixed kernel also passes 1:1 on CPU hostemu.
		wFix := compileOrSkip(t, K8DetKernel(true, 4096, false))
		fixOut, err := ReplayOnHostemu(ctx, wFix, plan)
		if err != nil || fixOut.Status != hostemu.DetOK || fixOut.FP64Err != nil {
			t.Fatalf("k8_fix hostemu replay failed: err=%v out=%+v", err, fixOut)
		}
	})
}
