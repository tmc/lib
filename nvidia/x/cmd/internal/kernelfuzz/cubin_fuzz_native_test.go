package kernelfuzz

import (
	"context"
	"fmt"
	"os"
	"runtime"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/obs/sanpatch"
)

func parseCubinDTypeEnv(s string) (DType, error) {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "", "f32", "float32":
		return DTypeF32, nil
	case "f16", "float16":
		return DTypeF16, nil
	case "bf16", "bfloat16":
		return DTypeBF16, nil
	case "fp8_e4m3", "e4m3":
		return DTypeFP8E4M3, nil
	case "fp8_e5m2", "e5m2":
		return DTypeFP8E5M2, nil
	default:
		return DTypeF32, fmt.Errorf("unknown KERNELFUZZ_CUBIN_DTYPE %q", s)
	}
}

func parseCubinDim3Env(envName, s string) ([3]uint32, error) {
	s = strings.TrimSpace(s)
	if s == "" {
		return [3]uint32{}, nil
	}
	parts := strings.Split(s, ",")
	if len(parts) > 3 {
		return [3]uint32{}, fmt.Errorf("%s %q has >3 dims", envName, s)
	}
	var out [3]uint32
	for i, p := range parts {
		v, err := strconv.ParseUint(strings.TrimSpace(p), 10, 32)
		if err != nil || v == 0 {
			return [3]uint32{}, fmt.Errorf("invalid %s dim %q", envName, p)
		}
		out[i] = uint32(v)
	}
	return out, nil
}

// TestCubinFuzzNative inspects and fuzzes an external third-party cubin stored
// outside the repository under [sanpatch.Oracle] (in-process Compute Sanitizer
// bounds patching).
//
// Env-gated on:
//   - KERNELFUZZ_NATIVE_GPU=1
//   - KERNELFUZZ_CUBIN_PATH=<path to external .cubin outside the repo>
//   - GPU_LOCK_HELD (verified via lock.Inherited)
//
// Optional overrides:
//   - KERNELFUZZ_GPU_ARCH (default sm_121a)
//   - KERNELFUZZ_CUBIN_SYMBOL (default: first kernel/symbol in ELF)
//   - KERNELFUZZ_CUBIN_ARGS (comma-separated: ptr,n,n64,rows,cols,f32,i32,u64,zero:<N>)
//   - KERNELFUZZ_CUBIN_DTYPE (f32|f16|bf16|fp8_e4m3|fp8_e5m2; default f32)
//   - KERNELFUZZ_CUBIN_ITERS (default 16)
//   - KERNELFUZZ_CUBIN_BLOCK (e.g. "64" or "64,1,1")
//   - KERNELFUZZ_CUBIN_GRID (e.g. "4" or "4,1,1")
//   - KERNELFUZZ_CUBIN_SHMEM (dynamic shared memory bytes)
//   - KERNELFUZZ_CUBIN_EXPECT_CLEAN=1 (fail if any violation occurs)
//   - KERNELFUZZ_CUBIN_EXPECT_VIOLATION=1 (fail if zero violations occur)
func TestCubinFuzzNative(t *testing.T) {
	if os.Getenv("KERNELFUZZ_NATIVE_GPU") != "1" {
		t.Skip("native qualification pending: set KERNELFUZZ_NATIVE_GPU=1 and KERNELFUZZ_CUBIN_PATH under gpu-lock")
	}
	cubinPath := strings.TrimSpace(os.Getenv("KERNELFUZZ_CUBIN_PATH"))
	if cubinPath == "" {
		t.Skip("external cubin pending: set KERNELFUZZ_CUBIN_PATH to an external .cubin outside the repository")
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

	extPath, err := CheckExternalCubinPath(cubinPath, "")
	if err != nil {
		t.Fatalf("external cubin boundary check failed: %v", err)
	}
	info, err := InspectCubin(extPath)
	if err != nil {
		t.Fatalf("InspectCubin(%q): %v", extPath, err)
	}
	t.Logf("inspected external cubin: sha256=%s size=%d arch=sm_%d abi=%d symbols=%v kernels=%d",
		info.SHA256, info.Size, info.Arch, info.ABIVer, info.Symbols, len(info.Kernels))

	dtype, err := parseCubinDTypeEnv(os.Getenv("KERNELFUZZ_CUBIN_DTYPE"))
	if err != nil {
		t.Fatal(err)
	}
	blockOverride, err := parseCubinDim3Env("KERNELFUZZ_CUBIN_BLOCK", os.Getenv("KERNELFUZZ_CUBIN_BLOCK"))
	if err != nil {
		t.Fatal(err)
	}
	gridOverride, err := parseCubinDim3Env("KERNELFUZZ_CUBIN_GRID", os.Getenv("KERNELFUZZ_CUBIN_GRID"))
	if err != nil {
		t.Fatal(err)
	}
	iters := 16
	if raw := strings.TrimSpace(os.Getenv("KERNELFUZZ_CUBIN_ITERS")); raw != "" {
		v, err := strconv.Atoi(raw)
		if err != nil || v <= 0 {
			t.Fatalf("invalid KERNELFUZZ_CUBIN_ITERS %q", raw)
		}
		iters = v
	}
	var shmem uint32
	if raw := strings.TrimSpace(os.Getenv("KERNELFUZZ_CUBIN_SHMEM")); raw != "" {
		v, err := strconv.ParseUint(raw, 10, 32)
		if err != nil {
			t.Fatalf("invalid KERNELFUZZ_CUBIN_SHMEM %q", raw)
		}
		shmem = uint32(v)
	}
	var paramSpecs []CubinParamSpec
	if raw := strings.TrimSpace(os.Getenv("KERNELFUZZ_CUBIN_ARGS")); raw != "" {
		paramSpecs, err = ParseCubinParamSpecs(raw)
		if err != nil {
			t.Fatalf("KERNELFUZZ_CUBIN_ARGS: %v", err)
		}
	}

	cfg := CubinFuzzConfig{
		CubinPath:          extPath,
		Symbol:             strings.TrimSpace(os.Getenv("KERNELFUZZ_CUBIN_SYMBOL")),
		DType:              dtype,
		MaxRows:            4,
		MaxCols:            64,
		Tile:               16,
		Block:              blockOverride,
		Grid:               gridOverride,
		MaxGridX:           64,
		DynamicSharedBytes: shmem,
		ParamSpecs:         paramSpecs,
	}

	nvcc, _ := cudatest.NVCC(t)
	arch := os.Getenv("KERNELFUZZ_GPU_ARCH")
	if arch == "" {
		arch = "sm_121a"
	}
	cudatest.SkipUnlessTarget(t, nvcc, arch)

	ctx, cancel := context.WithTimeout(context.Background(), 180*time.Second)
	defer cancel()

	patchCubin, patchInfo, err := sanpatch.CompilePatchCubin(ctx, nvcc, arch, t.TempDir())
	if err != nil {
		t.Fatalf("CompilePatchCubin(%s): %v", arch, err)
	}
	t.Logf("sanpatch Control 0 PASS: arch=sm_%d sym=%s count=%d", patchInfo.Arch, patchInfo.SymbolName, patchInfo.SymbolCount)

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

	cubinBytes, err := os.ReadFile(extPath)
	if err != nil {
		t.Fatalf("read external cubin: %v", err)
	}
	mod, err := cuda.LoadModule(dev, cubinBytes)
	if err != nil {
		t.Fatalf("cuda.LoadModule(external sm_%d): %v", info.Arch, err)
	}
	defer func() { _ = mod.Close() }()

	symbol, _, err := SelectCubinSymbol(info, cfg)
	if err != nil {
		t.Fatalf("SelectCubinSymbol: %v", err)
	}
	fn, err := mod.Function(symbol)
	if err != nil {
		t.Fatalf("mod.Function(%q): %v", symbol, err)
	}

	execOne := func(_ context.Context, _ *CubinInfo, _ string, in CubinInput) (CubinLaunchStats, error) {
		var devBufs []cuda.Slice[uint8]
		defer func() {
			for i := range devBufs {
				_ = devBufs[i].Close()
			}
		}()

		var ranges []sanpatch.Range
		var argVals []any
		var zeroKeep [][]uint64

		for i, a := range in.Args {
			switch a.Kind {
			case ParamDevicePtr:
				buf, err := cuda.Alloc[uint8](dev, len(a.Bytes))
				if err != nil {
					return CubinLaunchStats{}, fmt.Errorf("alloc arg[%d] (%dB): %w", i, len(a.Bytes), err)
				}
				devBufs = append(devBufs, buf)
				if err := buf.CopyFromHost(a.Bytes); err != nil {
					return CubinLaunchStats{}, fmt.Errorf("copy arg[%d]: %w", i, err)
				}
				base, sz := buf.Allocation()
				ranges = append(ranges, sanpatch.Range{Lo: uint64(base), Hi: uint64(base) + sz})
				argVals = append(argVals, buf)
			case ParamElemCount, ParamRows, ParamCols, ParamScalarI32:
				argVals = append(argVals, a.I32)
			case ParamElemCount64:
				argVals = append(argVals, a.I64)
			case ParamScalarF32:
				argVals = append(argVals, a.F32)
			case ParamScalarU64:
				argVals = append(argVals, a.U64)
			case ParamZeroBytes:
				words := make([]uint64, (len(a.Bytes)+7)/8)
				if len(words) == 0 {
					words = make([]uint64, 1)
				}
				zeroKeep = append(zeroKeep, words)
				argVals = append(argVals, &words[0])
			default:
				return CubinLaunchStats{}, fmt.Errorf("unsupported arg[%d] kind %v", i, a.Kind)
			}
		}

		if err := oracle.SetRanges(ranges...); err != nil {
			return CubinLaunchStats{}, fmt.Errorf("oracle.SetRanges: %w", err)
		}
		launcher := fn.Grid(in.Grid[0], in.Grid[1], in.Grid[2]).
			Block(in.Block[0], in.Block[1], in.Block[2]).
			On(stream)
		if cfg.DynamicSharedBytes > 0 {
			launcher = launcher.SharedMem(cfg.DynamicSharedBytes)
			if err := launcher.PrepareSharedMem(dev); err != nil {
				return CubinLaunchStats{}, fmt.Errorf("PrepareSharedMem(%d): %w", cfg.DynamicSharedBytes, err)
			}
		}
		if err := launcher.Launch(argVals...); err != nil {
			return CubinLaunchStats{}, fmt.Errorf("launch %s: %w", symbol, err)
		}
		runtime.KeepAlive(zeroKeep)

		snap, err := oracle.Snapshot(rawCtx, stream.Raw())
		if err != nil {
			return CubinLaunchStats{}, fmt.Errorf("oracle.Snapshot: %w", err)
		}
		v, ok := snap.Violation()
		return CubinLaunchStats{
			Accesses:       snap.Accesses,
			Violations:     snap.Violations,
			FirstViolation: v,
			HasViolation:   ok,
		}, nil
	}

	seeds := DefaultCubinSeeds(iters)
	res, err := FuzzCubinInputs(ctx, cfg, seeds, execOne)
	if err != nil {
		t.Fatalf("FuzzCubinInputs: %v", err)
	}

	st := oracle.Stats()
	st.Accesses = res.TotalAccesses
	st.Violations = res.TotalViolations
	if err := sanpatch.CheckLiveness(st); err != nil {
		t.Fatalf("sanpatch.CheckLiveness failed (stats=%+v): %v", st, err)
	}

	t.Logf("CUBIN_FUZZ_NATIVE sha256=%s arch=sm_%d symbol=%s execs=%d ragged=%d modules_patched=%d accesses=%d violations=%d first_fail_seed=%d first_pc=%#x first_addr=%#x first_size=%d",
		res.Info.SHA256, res.Info.Arch, res.Symbol, res.ExecCount, res.RaggedCount,
		st.ModulesPatched, res.TotalAccesses, res.TotalViolations,
		res.FirstFailSeed, res.FirstViolation.PC, res.FirstViolation.Addr, res.FirstViolation.Size)

	if os.Getenv("KERNELFUZZ_CUBIN_EXPECT_CLEAN") == "1" && res.TotalViolations != 0 {
		t.Fatalf("KERNELFUZZ_CUBIN_EXPECT_CLEAN=1 but observed %d violations (first seed=%d pc=%#x addr=%#x size=%d)",
			res.TotalViolations, res.FirstFailSeed, res.FirstViolation.PC, res.FirstViolation.Addr, res.FirstViolation.Size)
	}
	if os.Getenv("KERNELFUZZ_CUBIN_EXPECT_VIOLATION") == "1" && res.TotalViolations == 0 {
		t.Fatalf("KERNELFUZZ_CUBIN_EXPECT_VIOLATION=1 but observed 0 violations across %d execs", res.ExecCount)
	}
}
