package kernelcheck

import (
	"bytes"
	"context"
	cryptorand "crypto/rand"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"slices"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nvml"
	"github.com/tmc/lib/nvidia/x/cuda"
	cudalock "github.com/tmc/lib/nvidia/x/cuda/lock"
	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/host/receipt"
)

// Workload and input generator identifiers for v0 float32 vector addition.
const (
	WorkloadVectorAddF32  = "vector_add_f32"
	ReferenceFloat32Sum   = "ieee754_float32_sum"
	GeneratorModularF32V1 = "modular_linear_f32_v1"
)

// ErrParityMismatch reports that a kernel executed on the device and produced
// an output differing from the IEEE-754 float32 reference sum.
var ErrParityMismatch = errors.New("parity mismatch")

// DeviceInfo describes the GPU and driver versions observed during a live run.
type DeviceInfo struct {
	Name              string
	DriverVersion     string
	CUDADriverVersion string
}

// GenerateVectorAddInputs produces deterministic exact-dyadic float32 input
// vectors of length n for [GeneratorModularF32V1].
//
// For i in 0..n-1 with k = uint64(i) + seed:
//
//	a[i] = float32(k%4096)*0.25 + 1.0
//	b[i] = float32(k%8192)*0.5 - 3.0
func GenerateVectorAddInputs(n int64, seed uint64) (a, b []float32) {
	a = make([]float32, n)
	b = make([]float32, n)
	for i := range n {
		k := uint64(i) + seed
		a[i] = float32(k%4096)*0.25 + 1.0
		b[i] = float32(k%8192)*0.5 - 3.0
	}
	return a, b
}

func openLockedDevice(ctx context.Context, opts ...cudalock.Option) (*cuda.Device, DeviceInfo, func(), error) {
	lease, err := cudalock.Ensure(ctx, opts...)
	if err != nil {
		return nil, DeviceInfo{}, nil, fmt.Errorf("acquire gpu-lock lease: %w", err)
	}
	release := func() { _ = lease.Close() }
	if err := driver.Load(""); err != nil {
		release()
		return nil, DeviceInfo{}, nil, fmt.Errorf("load CUDA driver: %w", err)
	}
	if err := driver.Init(0); err != nil {
		release()
		return nil, DeviceInfo{}, nil, fmt.Errorf("cuInit: %w", err)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		release()
		return nil, DeviceInfo{}, nil, err
	}

	var info DeviceInfo
	info.Name, _ = dev.Name()
	if info.Name == "" {
		info.Name = "unknown-cuda-device"
	}
	if v, err := driver.DriverGetVersion(); err == nil && v > 0 {
		info.CUDADriverVersion = fmt.Sprintf("%d.%d", v/1000, (v%1000)/10)
	}
	if err := nvml.Load(""); err == nil {
		if err := nvml.Init(); err == nil {
			if dv, err := nvml.SystemGetDriverVersion(); err == nil && dv != "" {
				info.DriverVersion = dv
			}
		}
	}
	if info.DriverVersion == "" {
		if info.CUDADriverVersion != "" {
			info.DriverVersion = "cuda-" + info.CUDADriverVersion
		} else {
			info.DriverVersion = "unknown"
		}
	}
	return dev, info, func() {
		_ = dev.Close()
		release()
	}, nil
}

func readKernelParamABI(cubin []byte, kernel string) ([]elfinspect.Param, error) {
	ef, err := elfinspect.OpenCubin(bytes.NewReader(cubin))
	if err != nil {
		return nil, fmt.Errorf("open cubin: %w", err)
	}
	defer ef.Close()
	ks, err := elfinspect.Kernels(ef)
	if err != nil {
		return nil, fmt.Errorf("read .nv.info: %w", err)
	}
	for _, k := range ks {
		if kernel == "" || k.Name == kernel {
			if len(k.Params) < 4 {
				return nil, fmt.Errorf("kernel %s has %d parameters, want at least 4 for vector_add_f32", k.Name, len(k.Params))
			}
			return k.Params, nil
		}
	}
	return nil, fmt.Errorf("kernel %q not found in cubin", kernel)
}

func buildVectorAddArgs(params []elfinspect.Param, aPtr driver.DevicePtr, b, out cuda.Slice[float32], n int64, scratch cuda.Slice[uint8]) ([]any, error) {
	args := make([]any, 0, len(params))
	args = append(args, aPtr, b, out)
	switch params[3].Size {
	case 4:
		if n > math.MaxInt32 {
			return nil, fmt.Errorf("n=%d exceeds int32 parameter limit", n)
		}
		args = append(args, int32(n))
	case 8:
		args = append(args, n)
	default:
		return nil, fmt.Errorf("unsupported param 3 scalar size %dB", params[3].Size)
	}
	for _, p := range params[4:] {
		if p.Size != 8 {
			return nil, fmt.Errorf("unsupported trailing param %d size %dB (expected 8B scratch pointer)", p.Ordinal, p.Size)
		}
		args = append(args, scratch)
	}
	return args, nil
}

func float32ErrorMetrics(got, want float32) (mismatch bool, ulp uint64, absDiff float64) {
	gb := math.Float32bits(got)
	wb := math.Float32bits(want)
	if gb == wb {
		return false, 0, 0
	}
	if math.IsNaN(float64(got)) || math.IsNaN(float64(want)) || math.IsInf(float64(got), 0) || math.IsInf(float64(want), 0) {
		return true, math.MaxUint32, math.MaxFloat32
	}
	diff := math.Abs(float64(got) - float64(want))
	if math.IsNaN(diff) || math.IsInf(diff, 0) || diff > math.MaxFloat32 {
		diff = math.MaxFloat32
	}
	ord := func(u uint32) uint64 {
		if u&0x80000000 != 0 {
			return uint64(0x80000000 - (u & 0x7fffffff))
		}
		return uint64(u) + 0x80000000
	}
	og, ow := ord(gb), ord(wb)
	var u uint64
	if og >= ow {
		u = og - ow
	} else {
		u = ow - og
	}
	if u == 0 {
		// -0.0 vs +0.0 differs in sign bit under bit_exact.
		u = 1
	}
	return true, u, diff
}

func compareFloat32Sums(got, hostA, hostB []float32) (mismatches int64, maxULP uint64, maxAbsDiff float64, firstDetail string) {
	for i := range hostA {
		want := hostA[i] + hostB[i]
		bad, ulp, diff := float32ErrorMetrics(got[i], want)
		if !bad {
			continue
		}
		if mismatches == 0 {
			firstDetail = fmt.Sprintf("mismatch at [%d]: got %v (%#08x), want %v (%#08x)",
				i, got[i], math.Float32bits(got[i]), want, math.Float32bits(want))
		}
		mismatches++
		if ulp > maxULP {
			maxULP = ulp
		}
		if diff > maxAbsDiff {
			maxAbsDiff = diff
		}
	}
	return mismatches, maxULP, maxAbsDiff, firstDetail
}

// CheckDeviceParity executes cubin on the GPU under an inherited gpu-lock
// lease, pre-filling the output buffer with NaN before launching and comparing
// every output element against [ReferenceFloat32Sum].
//
// Only [receipt.ToleranceBitExact] is executed in v0; other tolerance modes
// wrap [cuda.ErrUnsupported].
func CheckDeviceParity(ctx context.Context, cubin []byte, kernel string, launch receipt.LaunchContract, input receipt.InputSpec, tol receipt.Tolerance) (*receipt.Correctness, DeviceInfo, error) {
	if tol.Mode != receipt.ToleranceBitExact {
		return nil, DeviceInfo{}, fmt.Errorf("tolerance mode %q: %w", tol.Mode, cuda.ErrUnsupported)
	}
	if input.N <= 0 {
		return nil, DeviceInfo{}, fmt.Errorf("input.n=%d must be positive", input.N)
	}
	if input.Generator != "" && input.Generator != GeneratorModularF32V1 {
		return nil, DeviceInfo{}, fmt.Errorf("input generator %q: %w", input.Generator, cuda.ErrUnsupported)
	}
	if err := launch.Validate(); err != nil {
		return nil, DeviceInfo{}, fmt.Errorf("launch contract: %w", err)
	}
	grid, err := resolveGrid(launch.Grid, input.N)
	if err != nil {
		return nil, DeviceInfo{}, err
	}
	params, err := readKernelParamABI(cubin, kernel)
	if err != nil {
		return nil, DeviceInfo{}, err
	}
	if launch.ParamOffset%4 != 0 {
		return nil, DeviceInfo{}, fmt.Errorf("param_offset %d is not a multiple of 4B float32 element size", launch.ParamOffset)
	}

	dev, devInfo, closeDev, err := openLockedDevice(ctx, cudalock.WithLabel("kernelcheck"))
	if err != nil {
		return nil, DeviceInfo{}, err
	}
	defer closeDev()

	n := int(input.N)
	extraElems := launch.ParamOffset / 4
	hostA, hostB := GenerateVectorAddInputs(input.N, input.Seed)
	paddedA := hostA
	if extraElems > 0 {
		paddedA = make([]float32, extraElems+n)
		copy(paddedA[extraElems:], hostA)
	}
	nanFill := make([]float32, n)
	nanVal := math.Float32frombits(0x7fc00000)
	for i := range nanFill {
		nanFill[i] = nanVal
	}

	a, err := cuda.Alloc[float32](dev, len(paddedA))
	defer func() { _ = a.Close() }()
	if err != nil {
		return nil, devInfo, err
	}
	b, err := cuda.Alloc[float32](dev, n)
	defer func() { _ = b.Close() }()
	if err != nil {
		return nil, devInfo, err
	}
	out, err := cuda.Alloc[float32](dev, n)
	defer func() { _ = out.Close() }()
	if err != nil {
		return nil, devInfo, err
	}
	scratch, err := allocScratch(dev)
	defer func() { _ = scratch.Close() }()
	if err != nil {
		return nil, devInfo, err
	}

	if err := a.CopyFromHost(paddedA); err != nil {
		return nil, devInfo, err
	}
	if err := b.CopyFromHost(hostB); err != nil {
		return nil, devInfo, err
	}
	if err := out.CopyFromHost(nanFill); err != nil {
		return nil, devInfo, err
	}

	mod, err := cuda.LoadModule(dev, cubin)
	if err != nil {
		return nil, devInfo, err
	}
	defer func() { _ = mod.Close() }()

	fn, err := mod.Function(kernel)
	if err != nil {
		return nil, devInfo, err
	}
	stream, err := dev.NewStream()
	if err != nil {
		return nil, devInfo, err
	}
	defer func() { _ = stream.Close() }()

	aPtr := driver.DevicePtr(uintptr(a.Ptr()) + uintptr(launch.ParamOffset))
	launchArgs, err := buildVectorAddArgs(params, aPtr, b, out, input.N, scratch)
	if err != nil {
		return nil, devInfo, err
	}
	if err := dev.WithContext(func() error {
		return cuda.RawKernel(fn.Raw()).
			Grid(grid[0], grid[1], grid[2]).
			Block(launch.Block[0], launch.Block[1], launch.Block[2]).
			SharedMem(launch.SharedMemBytes).
			On(stream).
			Launch(launchArgs...)
	}); err != nil {
		return nil, devInfo, err
	}
	if err := stream.Synchronize(ctx); err != nil {
		return nil, devInfo, err
	}

	got := make([]float32, n)
	if err := out.CopyToHost(got); err != nil {
		return nil, devInfo, err
	}

	mismatches, maxULP, maxAbsDiff, detail := compareFloat32Sums(got, hostA, hostB)
	verdict := receipt.Pass
	if mismatches > 0 {
		verdict = receipt.Fail
	}
	genName := input.Generator
	if genName == "" {
		genName = GeneratorModularF32V1
	}
	dtype := input.DType
	if dtype == "" {
		dtype = "f32"
	}
	return &receipt.Correctness{
		Workload:  WorkloadVectorAddF32,
		Reference: ReferenceFloat32Sum,
		Input: receipt.InputSpec{
			Generator: genName,
			Seed:      input.Seed,
			N:         input.N,
			Dims:      input.Dims,
			DType:     dtype,
		},
		Tolerance:  tol,
		MaxAbsDiff: maxAbsDiff,
		MaxULP:     maxULP,
		Mismatches: mismatches,
		Verdict:    verdict,
		Detail:     detail,
	}, devInfo, nil
}

// PairedTimingConfig configures [MeasurePaired].
//
// Seed generates the inputs. OrderSeed seeds the interleaving and the
// bootstrap; zero means Seed, as in a gate-version-2 receipt, whose one seed
// served both. L2 selects the cache mode, [receipt.L2Warm] (the default when
// empty) or [receipt.L2Flushed].
type PairedTimingConfig struct {
	Kernel     string
	BaseKernel string
	N          int64
	Warmup     int
	Rounds     int
	Seed       uint64
	OrderSeed  uint64
	MinSpeedup float64
	BaseLaunch receipt.LaunchContract
	CandLaunch receipt.LaunchContract
	L2         string

	// Test hooks. plantPersistingL2 raises the persisting L2 limit to the
	// device maximum before warmup, as a host harness with a persisting pool
	// would; keepPersistence skips the persistence reset.
	plantPersistingL2 bool
	keepPersistence   bool
}

// PairedTimingResult holds the parity and paired-timing evidence returned by
// [MeasurePaired].
type PairedTimingResult struct {
	Correctness receipt.Correctness
	Timing      receipt.Timing
	Device      DeviceInfo
	// PostParity is set once timing ran, including when a post-timing
	// parity check failed. Timing then records only what ran: the
	// configuration, the L2 mode and its evidence, the persistence reset
	// and PostParity, with no statistics and a FAIL verdict.
	PostParity *receipt.PostParity
	BaseGBps   float64
	CandGBps   float64
	Reason     string
}

// MeasurePaired checks bit-exact float32 parity of both baseCubin and candCubin
// over cfg.N elements (pre-filling output with NaN before each kernel), and,
// when both are bit-exact, executes cfg.Warmup untimed launches and cfg.Rounds
// randomly interleaved CUDA-event timed pairs using [receipt.NewPCG].
//
// Before every timed launch, of either side, MeasurePaired resets persisting
// L2 lines (cuCtxResetPersistingL2Cache) and holds the persisting L2 limit at
// 0, so no launch inherits lines another marked persisting. In flushed mode
// it then writes a buffer of four times the L2 size, outside the timed
// interval. The kernelcheck stream carries no access-policy window, and
// launches carry no launch attributes.
func MeasurePaired(ctx context.Context, baseCubin, candCubin []byte, cfg PairedTimingConfig) (*PairedTimingResult, error) {
	if cfg.N <= 0 || cfg.Rounds < 10 || cfg.Warmup < 0 || cfg.MinSpeedup <= 0 {
		return nil, fmt.Errorf("invalid paired timing config (n=%d, rounds=%d, warmup=%d, min_speedup=%v)",
			cfg.N, cfg.Rounds, cfg.Warmup, cfg.MinSpeedup)
	}
	l2Mode := cfg.L2
	if l2Mode == "" {
		l2Mode = receipt.L2Warm
	}
	if l2Mode != receipt.L2Warm && l2Mode != receipt.L2Flushed {
		return nil, fmt.Errorf("invalid paired timing L2 mode %q, want %q or %q", cfg.L2, receipt.L2Warm, receipt.L2Flushed)
	}
	if err := cfg.BaseLaunch.Validate(); err != nil {
		return nil, fmt.Errorf("baseline launch: %w", err)
	}
	if err := cfg.CandLaunch.Validate(); err != nil {
		return nil, fmt.Errorf("candidate launch: %w", err)
	}
	baseGrid, err := resolveGrid(cfg.BaseLaunch.Grid, cfg.N)
	if err != nil {
		return nil, fmt.Errorf("baseline grid: %w", err)
	}
	candGrid, err := resolveGrid(cfg.CandLaunch.Grid, cfg.N)
	if err != nil {
		return nil, fmt.Errorf("candidate grid: %w", err)
	}
	baseKernel := cfg.BaseKernel
	if baseKernel == "" {
		baseKernel = cfg.Kernel
	}
	baseParams, err := readKernelParamABI(baseCubin, baseKernel)
	if err != nil {
		return nil, fmt.Errorf("baseline cubin: %w", err)
	}
	candParams, err := readKernelParamABI(candCubin, cfg.Kernel)
	if err != nil {
		return nil, fmt.Errorf("candidate cubin: %w", err)
	}
	if cfg.BaseLaunch.ParamOffset%4 != 0 || cfg.CandLaunch.ParamOffset%4 != 0 {
		return nil, errors.New("param_offset must be a multiple of 4B float32 element size")
	}

	dev, devInfo, closeDev, err := openLockedDevice(ctx, cudalock.WithHostExclusive(), cudalock.WithLabel("kernelcheck-timing"))
	if err != nil {
		return nil, err
	}
	defer closeDev()

	n := int(cfg.N)
	maxOffElems := max(cfg.BaseLaunch.ParamOffset, cfg.CandLaunch.ParamOffset) / 4
	hostA, hostB := GenerateVectorAddInputs(cfg.N, cfg.Seed)
	paddedA := hostA
	if maxOffElems > 0 {
		paddedA = make([]float32, maxOffElems+n)
		copy(paddedA[maxOffElems:], hostA)
	}

	a, err := cuda.Alloc[float32](dev, len(paddedA))
	defer func() { _ = a.Close() }()
	if err != nil {
		return nil, err
	}
	b, err := cuda.Alloc[float32](dev, n)
	defer func() { _ = b.Close() }()
	if err != nil {
		return nil, err
	}
	out, err := cuda.Alloc[float32](dev, n)
	defer func() { _ = out.Close() }()
	if err != nil {
		return nil, err
	}
	// Each side gets its own scratch, zeroed before every launch, so no
	// launch can see state an earlier launch left there.
	baseScratch, err := allocScratch(dev)
	defer func() { _ = baseScratch.Close() }()
	if err != nil {
		return nil, err
	}
	candScratch, err := allocScratch(dev)
	defer func() { _ = candScratch.Close() }()
	if err != nil {
		return nil, err
	}
	if err := a.CopyFromHost(paddedA); err != nil {
		return nil, err
	}
	if err := b.CopyFromHost(hostB); err != nil {
		return nil, err
	}

	baseMod, err := cuda.LoadModule(dev, baseCubin)
	if err != nil {
		return nil, fmt.Errorf("load baseline cubin: %w", err)
	}
	defer func() { _ = baseMod.Close() }()
	baseFn, err := baseMod.Function(baseKernel)
	if err != nil {
		return nil, fmt.Errorf("baseline %s: %w", baseKernel, err)
	}

	candMod, err := cuda.LoadModule(dev, candCubin)
	if err != nil {
		return nil, fmt.Errorf("load candidate cubin: %w", err)
	}
	defer func() { _ = candMod.Close() }()
	candFn, err := candMod.Function(cfg.Kernel)
	if err != nil {
		return nil, fmt.Errorf("candidate %s: %w", cfg.Kernel, err)
	}

	stream, err := dev.NewStream()
	if err != nil {
		return nil, err
	}
	defer func() { _ = stream.Close() }()

	baseAPtr := driver.DevicePtr(uintptr(a.Ptr()) + uintptr(maxOffElems*4-cfg.BaseLaunch.ParamOffset+cfg.BaseLaunch.ParamOffset))
	if maxOffElems > 0 {
		baseAPtr = driver.DevicePtr(uintptr(a.Ptr()) + uintptr(maxOffElems*4))
	}
	candAPtr := baseAPtr
	if cfg.BaseLaunch.ParamOffset != 0 || cfg.CandLaunch.ParamOffset != 0 {
		// Preserve exact alignment mod page/16B by placing offset-0 at a.Ptr() when offset==0.
		if maxOffElems == 0 {
			baseAPtr = a.Ptr()
			candAPtr = a.Ptr()
		} else {
			// When testing misaligned offsets, copy from start + paramOffset directly.
			if err := a.CopyFromHost(append(make([]float32, cfg.CandLaunch.ParamOffset/4), hostA...)[:len(paddedA)]); err != nil {
				return nil, err
			}
			baseAPtr = driver.DevicePtr(uintptr(a.Ptr()) + uintptr(cfg.BaseLaunch.ParamOffset))
			candAPtr = driver.DevicePtr(uintptr(a.Ptr()) + uintptr(cfg.CandLaunch.ParamOffset))
		}
	}

	baseArgs, err := buildVectorAddArgs(baseParams, baseAPtr, b, out, cfg.N, baseScratch)
	if err != nil {
		return nil, fmt.Errorf("baseline args: %w", err)
	}
	candArgs, err := buildVectorAddArgs(candParams, candAPtr, b, out, cfg.N, candScratch)
	if err != nil {
		return nil, fmt.Errorf("candidate args: %w", err)
	}

	launchSide := func(fn driver.Function, grid [3]uint32, lc receipt.LaunchContract, args []any) error {
		return dev.WithContext(func() error {
			return cuda.RawKernel(fn).
				Grid(grid[0], grid[1], grid[2]).
				Block(lc.Block[0], lc.Block[1], lc.Block[2]).
				SharedMem(lc.SharedMemBytes).
				On(stream).
				Launch(args...)
		})
	}

	// 1. Verify numerical parity on both baseline and candidate before timing.
	nanFill := make([]float32, n)
	nanVal := math.Float32frombits(0x7fc00000)
	for i := range nanFill {
		nanFill[i] = nanVal
	}
	got := make([]float32, n)

	// Baseline must be bit-exact; a broken baseline is a setup error.
	if err := out.CopyFromHost(nanFill); err != nil {
		return nil, err
	}
	if err := launchSide(baseFn.Raw(), baseGrid, cfg.BaseLaunch, baseArgs); err != nil {
		return nil, fmt.Errorf("launch baseline: %w", err)
	}
	if err := stream.Synchronize(ctx); err != nil {
		return nil, err
	}
	if err := out.CopyToHost(got); err != nil {
		return nil, err
	}
	if bm, _, _, bDetail := compareFloat32Sums(got, hostA, hostB); bm > 0 {
		return nil, fmt.Errorf("baseline failed reference parity (%s)", bDetail)
	}

	// Candidate parity produces the Correctness verdict.
	if err := out.CopyFromHost(nanFill); err != nil {
		return nil, err
	}
	if err := launchSide(candFn.Raw(), candGrid, cfg.CandLaunch, candArgs); err != nil {
		return nil, fmt.Errorf("launch candidate: %w", err)
	}
	if err := stream.Synchronize(ctx); err != nil {
		return nil, err
	}
	if err := out.CopyToHost(got); err != nil {
		return nil, err
	}
	mismatches, maxULP, maxAbsDiff, cDetail := compareFloat32Sums(got, hostA, hostB)

	corr := receipt.Correctness{
		Workload:  WorkloadVectorAddF32,
		Reference: ReferenceFloat32Sum,
		Input: receipt.InputSpec{
			Generator: GeneratorModularF32V1,
			Seed:      cfg.Seed,
			N:         cfg.N,
			DType:     "f32",
		},
		Tolerance:  receipt.Tolerance{Mode: receipt.ToleranceBitExact},
		MaxAbsDiff: maxAbsDiff,
		MaxULP:     maxULP,
		Mismatches: mismatches,
		Verdict:    receipt.Pass,
		Detail:     cDetail,
	}
	if mismatches > 0 {
		corr.Verdict = receipt.Fail
		return &PairedTimingResult{
			Correctness: corr,
			Device:      devInfo,
			Reason:      "cand: " + cDetail,
		}, nil
	}

	if cfg.plantPersistingL2 {
		maxPersist, err := dev.Attribute(driver.DevAttrMaxPersistingL2CacheSize)
		if err != nil {
			return nil, err
		}
		if err := dev.WithContext(func() error {
			return driver.CtxSetLimit(driver.LimitPersistingL2CacheSize, uint(maxPersist))
		}); err != nil {
			return nil, fmt.Errorf("plant persisting L2 limit: %w", err)
		}
	}

	// 2. Warmup launches.
	for range cfg.Warmup {
		if err := launchSide(baseFn.Raw(), baseGrid, cfg.BaseLaunch, baseArgs); err != nil {
			return nil, err
		}
		if err := launchSide(candFn.Raw(), candGrid, cfg.CandLaunch, candArgs); err != nil {
			return nil, err
		}
	}
	if err := stream.Synchronize(ctx); err != nil {
		return nil, err
	}

	// 3. Interleaved CUDA-event paired timing rounds, each launch prepared
	// by prepareLaunch outside the timed interval.
	l2Size, err := dev.Attribute(driver.DevAttrL2CacheSize)
	if err != nil {
		return nil, err
	}
	l2Bytes := int64(l2Size)
	var scrubBytes int64
	var scrub cuda.Slice[uint8]
	if l2Mode == receipt.L2Flushed {
		if l2Bytes <= 0 {
			return nil, fmt.Errorf("flushed L2 timing: device reports L2 size %d", l2Bytes)
		}
		scrubBytes = 4 * l2Bytes
		scrub, err = cuda.Alloc[uint8](dev, int(scrubBytes))
		defer func() { _ = scrub.Close() }()
		if err != nil {
			return nil, fmt.Errorf("flushed L2 timing: allocate scrub buffer: %w", err)
		}
	}
	scrubs := 0
	// prepareLaunch readies one timed launch outside the timed interval:
	// it zeroes that side's scratch and, when fill is set, NaN-fills out.
	// Every launch of both sides fills out, so a kernel cannot tell a
	// parity-checked launch from any other by looking at out, and both
	// sides see the same memory traffic.
	prepareLaunch := func(scratch cuda.Slice[uint8], fill bool) error {
		if err := scratch.MemsetAsync(0, stream); err != nil {
			return err
		}
		if fill {
			if err := dev.WithContext(func() error {
				return out.Ptr().MemsetD32Async(0x7fc00000, uint(n), stream.Raw())
			}); err != nil {
				return fmt.Errorf("NaN-fill out: %w", err)
			}
		}
		if !cfg.keepPersistence {
			if err := resetL2Persistence(dev); err != nil {
				return err
			}
		}
		if l2Mode != receipt.L2Flushed {
			return nil
		}
		scrubs++
		return scrub.MemsetAsync(byte(scrubs), stream)
	}

	startEv, err := dev.NewEvent()
	if err != nil {
		return nil, err
	}
	defer func() { _ = startEv.Close() }()
	endEv, err := dev.NewEvent()
	if err != nil {
		return nil, err
	}
	defer func() { _ = endEv.Close() }()

	timeOne := func(fn driver.Function, grid [3]uint32, lc receipt.LaunchContract, args []any, scratch cuda.Slice[uint8], fill bool) (time.Duration, error) {
		if err := prepareLaunch(scratch, fill); err != nil {
			return 0, err
		}
		if err := startEv.Record(stream); err != nil {
			return 0, err
		}
		if err := launchSide(fn, grid, lc, args); err != nil {
			return 0, err
		}
		if err := endEv.Record(stream); err != nil {
			return 0, err
		}
		if err := stream.Synchronize(ctx); err != nil {
			return 0, err
		}
		return endEv.ElapsedSince(startEv)
	}

	// Post-timing parity: out is NaN-filled before every timed launch, and
	// after randomly chosen timed candidate launches it is compared with the
	// reference. The choice is drawn from crypto/rand, not from the seed,
	// and checked launches are prepared exactly as the others, so a kernel
	// cannot know which launches are checked; a candidate that computes
	// correctly only on some launches is caught on each checked launch it
	// skips.
	checkAt, err := postParityLaunches(cfg.Rounds)
	if err != nil {
		return nil, err
	}
	var post receipt.PostParity
	for _, c := range checkAt {
		if c {
			post.Checked++
		}
	}
	var postFail parityFailure
	timeCand := func(i int) (time.Duration, error) {
		d, err := timeOne(candFn.Raw(), candGrid, cfg.CandLaunch, candArgs, candScratch, true)
		if err != nil || !checkAt[i] {
			return d, err
		}
		if err := out.CopyToHost(got); err != nil {
			return 0, err
		}
		m, ulp, abs, detail := compareFloat32Sums(got, hostA, hostB)
		if m == 0 {
			post.Passed++
		} else if postFail.mismatches == 0 {
			postFail = parityFailure{mismatches: m, maxULP: ulp, maxAbsDiff: abs,
				detail: fmt.Sprintf("timed candidate launch %d of %d: %s", i+1, cfg.Rounds, detail)}
		}
		return d, nil
	}

	orderSeed := cfg.OrderSeed
	if orderSeed == 0 {
		orderSeed = cfg.Seed
	}
	rng := receipt.NewPCG(orderSeed)
	tb := make([]float64, cfg.Rounds)
	tc := make([]float64, cfg.Rounds)
	for i := range cfg.Rounds {
		var db, dc time.Duration
		if rng.IntN(2) == 0 {
			if db, err = timeOne(baseFn.Raw(), baseGrid, cfg.BaseLaunch, baseArgs, baseScratch, true); err == nil {
				dc, err = timeCand(i)
			}
		} else {
			if dc, err = timeCand(i); err == nil {
				db, err = timeOne(baseFn.Raw(), baseGrid, cfg.BaseLaunch, baseArgs, baseScratch, true)
			}
		}
		if err != nil {
			return nil, fmt.Errorf("round %d: %w", i, err)
		}
		if db <= 0 || dc <= 0 {
			return nil, fmt.Errorf("round %d: non-positive CUDA event duration (base %v, cand %v)", i, db, dc)
		}
		tb[i] = float64(db) / 1e3
		tc[i] = float64(dc) / 1e3
	}

	if post.Passed != post.Checked {
		// The candidate computed a wrong result on a timed launch after
		// passing the first parity check: a correctness failure, reported
		// with no timing section.
		corr.Verdict = receipt.Fail
		corr.Mismatches, corr.MaxULP, corr.MaxAbsDiff = postFail.mismatches, postFail.maxULP, postFail.maxAbsDiff
		corr.Detail = fmt.Sprintf("post-timing parity: %d of %d checked timed launches failed; first: %s",
			post.Checked-post.Passed, post.Checked, postFail.detail)
		tim := receipt.Timing{
			N:                cfg.N,
			Warmup:           cfg.Warmup,
			Rounds:           cfg.Rounds,
			Seed:             cfg.Seed,
			Threshold:        cfg.MinSpeedup,
			DeviceName:       devInfo.Name,
			DriverVersion:    devInfo.DriverVersion,
			PersistenceReset: !cfg.keepPersistence,
			PostParity:       &post,
			Verdict:          receipt.Fail,
			Detail:           corr.Detail,
		}
		if l2Mode == receipt.L2Flushed {
			tim.L2, tim.L2Bytes, tim.L2ScrubBytes = receipt.L2Flushed, l2Bytes, scrubBytes
		}
		return &PairedTimingResult{
			Correctness: corr,
			Timing:      tim,
			Device:      devInfo,
			PostParity:  &post,
			Reason:      "cand: " + corr.Detail,
		}, nil
	}

	baseMed, candMed, medSpeedup, ci95, timVerdict, err := receipt.SummarizePairedTiming(
		tb, tc, receipt.DefaultBootstrapResamples, cfg.MinSpeedup, rng,
	)
	if err != nil {
		return nil, err
	}

	bytesMoved := float64(12 * cfg.N)
	baseGBps := bytesMoved / (baseMed * 1e3)
	candGBps := bytesMoved / (candMed * 1e3)
	reason := ""
	if timVerdict != receipt.Pass {
		reason = fmt.Sprintf("95%% interval lower bound %.4f below %.4f", ci95[0], cfg.MinSpeedup)
	}

	tim := receipt.Timing{
		N:                  cfg.N,
		Warmup:             cfg.Warmup,
		Rounds:             cfg.Rounds,
		Seed:               cfg.Seed,
		OrderRandomization: receipt.OrderInterleavedPCG64,
		BootstrapResamples: receipt.DefaultBootstrapResamples,
		BaselineMedianUs:   baseMed,
		CandidateMedianUs:  candMed,
		MedianSpeedup:      medSpeedup,
		CI95:               ci95,
		Threshold:          cfg.MinSpeedup,
		DeviceName:         devInfo.Name,
		DriverVersion:      devInfo.DriverVersion,
		PersistenceReset:   !cfg.keepPersistence,
		PostParity:         &post,
		Verdict:            timVerdict,
		Detail:             reason,
	}
	if l2Mode == receipt.L2Flushed {
		tim.L2, tim.L2Bytes, tim.L2ScrubBytes = receipt.L2Flushed, l2Bytes, scrubBytes
	}

	return &PairedTimingResult{
		Correctness: corr,
		Timing:      tim,
		Device:      devInfo,
		PostParity:  &post,
		BaseGBps:    baseGBps,
		CandGBps:    candGBps,
		Reason:      reason,
	}, nil
}

// allocScratch allocates the 64-byte scratch buffer passed to trailing
// kernel parameters, zeroed.
func allocScratch(dev *cuda.Device) (cuda.Slice[uint8], error) {
	s, err := cuda.Alloc[uint8](dev, 64)
	if err != nil {
		return s, err
	}
	return s, s.CopyFromHost(make([]uint8, 64))
}

// postParityLaunches chooses which of rounds timed candidate launches are
// parity-checked: max(4, rounds/8) of them, capped at rounds, uniformly at
// random from a crypto/rand seed.
func postParityLaunches(rounds int) ([]bool, error) {
	var seed [32]byte
	if _, err := cryptorand.Read(seed[:]); err != nil {
		return nil, fmt.Errorf("post-timing parity: %w", err)
	}
	rng := rand.New(rand.NewChaCha8(seed))
	k := min(max(4, rounds/8), rounds)
	at := make([]bool, rounds)
	for _, i := range rng.Perm(rounds)[:k] {
		at[i] = true
	}
	return at, nil
}

// parityFailure holds the metrics of the first failed post-timing parity
// check.
type parityFailure struct {
	mismatches int64
	maxULP     uint64
	maxAbsDiff float64
	detail     string
}

// resetL2Persistence returns every persisting L2 line to normal and holds
// the persisting L2 limit at 0. Lowering the limit alone does not demote
// lines already marked persisting; on a GB10 they stay resident across a
// write of ten times the L2 size until the reset.
func resetL2Persistence(dev *cuda.Device) error {
	return dev.WithContext(func() error {
		if err := driver.CtxResetPersistingL2Cache(); err != nil {
			return fmt.Errorf("reset persisting L2 lines: %w", err)
		}
		limit, err := driver.CtxGetLimit(driver.LimitPersistingL2CacheSize)
		if err != nil {
			return fmt.Errorf("get persisting L2 limit: %w", err)
		}
		if limit != 0 {
			if err := driver.CtxSetLimit(driver.LimitPersistingL2CacheSize, 0); err != nil {
				return fmt.Errorf("set persisting L2 limit to 0: %w", err)
			}
		}
		return nil
	})
}

// ReceiptConfig configures [BuildReceipt].
type ReceiptConfig struct {
	BasePath   string
	CandPath   string
	BaseSASS   string
	CandSASS   string
	BaseLaunch LaunchParams
	CandLaunch LaunchParams
	Kernel     string
	N          int64
	Warmup     int
	Rounds     int
	MinSpeedup float64
	Seed       uint64
	ToolName   string
	ToolPath   string

	// Static runs the static checks; its zero value uses the default
	// tool output budget.
	Static Checker
	// L2 is the paired-timing L2 mode, [receipt.L2Warm] when empty.
	L2 string
	// Runs is the number of independent timing runs, at least
	// [receipt.MinTimingRuns]; zero means that minimum.
	Runs int
	// Assumes are the shape assumptions both launch contracts state. The
	// shape-assumptions probes judge each kernel against them.
	Assumes []receipt.ShapeAssumption
}

func resolveToolIdentity(toolName, toolPath string) (string, string, error) {
	name := receipt.SanitizeSourceHint(toolName)
	if name == "" {
		name = "cudabin"
	}
	d, err := receipt.ToolDigest(toolPath)
	if err != nil {
		return "", "", err
	}
	return name, d, nil
}

// BuildReceipt runs static ELF/SASS contract checks on both cubins and, when
// the candidate passes static checks, executes live float32 parity and paired
// CUDA-event timing under gpu-lock, returning a validated [receipt.Receipt].
func BuildReceipt(ctx context.Context, cfg ReceiptConfig) (*receipt.Receipt, error) {
	if cfg.Kernel == "" {
		cfg.Kernel = "add_kernel"
	}
	if cfg.N <= 0 || cfg.Rounds < 10 || cfg.Warmup < 0 || cfg.MinSpeedup <= 0 {
		return nil, fmt.Errorf("invalid receipt config (n=%d, rounds=%d, warmup=%d, min_speedup=%v)",
			cfg.N, cfg.Rounds, cfg.Warmup, cfg.MinSpeedup)
	}
	if cfg.Seed > receipt.MaxSeed {
		return nil, fmt.Errorf("invalid receipt config: seed %d above %d, which a JSON reader that parses numbers as float64 cannot hold", cfg.Seed, uint64(receipt.MaxSeed))
	}
	toolName, toolHash, err := resolveToolIdentity(cfg.ToolName, cfg.ToolPath)
	if err != nil {
		return nil, err
	}

	baseLC := cfg.BaseLaunch.LaunchContract()
	candLC := cfg.CandLaunch.LaunchContract()
	baseLC.Assumes = slices.Clone(cfg.Assumes)
	candLC.Assumes = slices.Clone(cfg.Assumes)

	baseCubin, baseStatic, err := cfg.Static.CheckStaticFiles(cfg.BasePath, cfg.BaseSASS, cfg.Kernel, baseLC)
	if err != nil {
		return nil, fmt.Errorf("baseline static check: %w", err)
	}
	if !baseStatic.Facts.LaunchOK {
		return nil, fmt.Errorf("baseline cubin failed static contract: %v", baseStatic.Diagnostics)
	}
	baseLC.Args = baseStatic.Args

	candCubin, candStatic, err := cfg.Static.CheckStaticFiles(cfg.CandPath, cfg.CandSASS, cfg.Kernel, candLC)
	if err != nil {
		return nil, fmt.Errorf("candidate static check: %w", err)
	}
	candLC.Args = candStatic.Args

	smTarget := candStatic.Target
	if smTarget == "" {
		smTarget = baseStatic.Target
	}
	if smTarget == "" {
		smTarget = "unknown"
	}

	r := &receipt.Receipt{
		Format:    receipt.FormatVersion,
		CreatedAt: time.Now().UTC().Truncate(time.Second).Format(time.RFC3339),
		Verdict:   receipt.Fail,
		Scope:     receipt.ScopeIsolatedKernel,
		Baseline: receipt.KernelArtifact{
			SHA256:     receipt.DigestBytes(baseCubin),
			SourceHint: receipt.SanitizeSourceHint(cfg.BasePath),
			Kernel:     baseStatic.Kernel,
			Launch:     baseLC,
		},
		Candidate: receipt.KernelArtifact{
			SHA256:     receipt.DigestBytes(candCubin),
			SourceHint: receipt.SanitizeSourceHint(cfg.CandPath),
			Kernel:     candStatic.Kernel,
			Launch:     candLC,
		},
		Extensions: receipt.Extensions{
			NVIDIA: &receipt.NVIDIAExtension{
				SMTarget:  smTarget,
				Baseline:  baseStatic.Facts,
				Candidate: candStatic.Facts,
			},
		},
	}

	// Gate 1: static-contract. If the candidate violates its static launch ABI,
	// return a valid FAIL receipt immediately without launching broken code on the GPU.
	staticVerdict := receipt.Pass
	staticDetail := cfg.Static.staticScope()
	if !candStatic.Facts.LaunchOK {
		staticVerdict = receipt.Fail
		staticDetail = joinDiagnostics(candStatic.Diagnostics)
	}
	r.Checks = append(r.Checks, receipt.Check{
		Name:             receipt.CheckStaticContract,
		DefinitionDigest: receipt.StaticContractGateDigest(),
		Tool:             toolName,
		ToolSHA256:       toolHash,
		Verdict:          staticVerdict,
		Detail:           staticDetail,
	})
	if staticVerdict == receipt.Fail {
		if err := r.Validate(); err != nil {
			return nil, fmt.Errorf("internal receipt validation error: %w", err)
		}
		return r, nil
	}

	// Gate 2: device-parity. A broken baseline is a setup error.
	baseCorr, _, err := CheckDeviceParity(ctx, baseCubin, baseStatic.Kernel, baseLC,
		receipt.InputSpec{Generator: GeneratorModularF32V1, Seed: cfg.Seed, N: cfg.N, DType: "f32"},
		receipt.Tolerance{Mode: receipt.ToleranceBitExact})
	if err != nil {
		return nil, fmt.Errorf("baseline parity: %w", err)
	}
	if baseCorr.Verdict != receipt.Pass {
		return nil, fmt.Errorf("baseline failed reference parity (%s)", baseCorr.Detail)
	}
	candCorr, _, err := CheckDeviceParity(ctx, candCubin, candStatic.Kernel, candLC,
		receipt.InputSpec{Generator: GeneratorModularF32V1, Seed: cfg.Seed, N: cfg.N, DType: "f32"},
		receipt.Tolerance{Mode: receipt.ToleranceBitExact})
	if err != nil {
		return nil, fmt.Errorf("candidate parity: %w", err)
	}
	if candCorr.Verdict == receipt.Fail {
		return finishFail(r, *candCorr, toolName, toolHash)
	}

	// Gate 3: shape-assumptions. Both artifacts run parity at every probe,
	// whatever their contracts state; a failing probe must violate an
	// assumption its own contract states.
	asm, err := probeAssumptions(ctx, r, baseCubin, candCubin, cfg.N, cfg.Seed)
	if err != nil {
		return nil, err
	}
	if asm.Verdict == receipt.Fail {
		r.AssumptionsCheck = asm
		return finishFail(r, *candCorr, toolName, toolHash)
	}

	// Gate 4: paired-timing under gpu-lock, in independent runs.
	runs := cfg.Runs
	if runs == 0 {
		runs = receipt.MinTimingRuns
	}
	pt, err := MeasureRuns(ctx, baseCubin, candCubin, PairedTimingConfig{
		Kernel:     cfg.Kernel,
		N:          cfg.N,
		Warmup:     cfg.Warmup,
		Rounds:     cfg.Rounds,
		Seed:       cfg.Seed,
		MinSpeedup: cfg.MinSpeedup,
		BaseLaunch: baseLC,
		CandLaunch: candLC,
		L2:         cfg.L2,
	}, runs)
	if err != nil {
		return nil, err
	}
	r.Extensions.NVIDIA.CUDADriverVersion = pt.Device.CUDADriverVersion

	if pt.Correctness.Verdict == receipt.Fail {
		// Post-timing parity failed: the candidate is wrong, not slow.
		r.AssumptionsCheck = asm
		return finishFail(r, pt.Correctness, toolName, toolHash)
	}
	corr := pt.Correctness
	r.Correctness = &corr
	r.Checks = append(r.Checks, receipt.Check{
		Name:             receipt.CheckDeviceParity,
		DefinitionDigest: receipt.DeviceParityGateDigest(corr),
		Tool:             toolName,
		ToolSHA256:       toolHash,
		Verdict:          corr.Verdict,
		Detail:           corr.Detail,
	})
	r.AssumptionsCheck = asm
	r.Checks = append(r.Checks, assumptionsCheckEntry(asm, toolName, toolHash))

	tim := pt.Timing
	r.Timing = &tim
	r.Checks = append(r.Checks, receipt.Check{
		Name:             receipt.CheckPairedTiming,
		DefinitionDigest: receipt.PairedTimingGateDigest(tim),
		Tool:             toolName,
		ToolSHA256:       toolHash,
		Verdict:          tim.Verdict,
		Detail:           tim.Detail,
	})
	r.Verdict = tim.Verdict

	if err := r.Validate(); err != nil {
		return nil, fmt.Errorf("internal receipt validation error: %w", err)
	}
	return r, nil
}

// finishFail completes r as a FAIL receipt at device-parity, or at
// shape-assumptions when r.AssumptionsCheck is set and failed, with no
// timing section.
func finishFail(r *receipt.Receipt, corr receipt.Correctness, toolName, toolHash string) (*receipt.Receipt, error) {
	r.Correctness = &corr
	r.Checks = append(r.Checks, receipt.Check{
		Name:             receipt.CheckDeviceParity,
		DefinitionDigest: receipt.DeviceParityGateDigest(corr),
		Tool:             toolName,
		ToolSHA256:       toolHash,
		Verdict:          corr.Verdict,
		Detail:           corr.Detail,
	})
	if corr.Verdict == receipt.Pass && r.AssumptionsCheck != nil {
		r.Checks = append(r.Checks, assumptionsCheckEntry(r.AssumptionsCheck, toolName, toolHash))
	} else {
		r.AssumptionsCheck = nil
	}
	r.Verdict = receipt.Fail
	if err := r.Validate(); err != nil {
		return nil, fmt.Errorf("internal receipt validation error: %w", err)
	}
	return r, nil
}

func assumptionsCheckEntry(a *receipt.AssumptionsCheck, toolName, toolHash string) receipt.Check {
	return receipt.Check{
		Name:             receipt.CheckShapeAssumptions,
		DefinitionDigest: receipt.ShapeAssumptionsGateDigest(*a),
		Tool:             toolName,
		ToolSHA256:       toolHash,
		Verdict:          a.Verdict,
		Detail:           a.Detail,
	}
}

// probeAssumptions runs [CheckProbes] for both artifacts of r at
// [receipt.ProbeSet](n0) and applies [receipt.AssumptionsVerdict].
func probeAssumptions(ctx context.Context, r *receipt.Receipt, baseCubin, candCubin []byte, n0 int64, seed uint64) (*receipt.AssumptionsCheck, error) {
	res, err := runProbes(ctx, r, baseCubin, candCubin, receipt.ProbeSet(n0), seed)
	if err != nil {
		return nil, err
	}
	a := &receipt.AssumptionsCheck{
		Method:  receipt.ProbeParityV1,
		N0:      n0,
		Probes:  receipt.ProbeSet(n0),
		Results: *res,
	}
	a.Verdict, a.Detail = receipt.AssumptionsVerdict(r, *res)
	return a, nil
}

func runProbes(ctx context.Context, r *receipt.Receipt, baseCubin, candCubin []byte, probes []int64, seed uint64) (*receipt.AssumptionsResults, error) {
	baseFail, err := CheckProbes(ctx, baseCubin, r.Baseline.Kernel, r.Baseline.Launch, probes, seed)
	if err != nil {
		return nil, fmt.Errorf("baseline probes: %w", err)
	}
	candFail, err := CheckProbes(ctx, candCubin, r.Candidate.Kernel, r.Candidate.Launch, probes, seed)
	if err != nil {
		return nil, fmt.Errorf("candidate probes: %w", err)
	}
	return &receipt.AssumptionsResults{
		Baseline:  receipt.ProbeResult{Failing: baseFail},
		Candidate: receipt.ProbeResult{Failing: candFail},
	}, nil
}

func joinDiagnostics(diags []string) string {
	var b bytes.Buffer
	for i, d := range diags {
		if i > 0 {
			b.WriteString("; ")
		}
		b.WriteString(d)
	}
	return b.String()
}

// VerifierRunner implements [receipt.Runner] using [CheckStatic],
// [CheckDeviceParity], and [MeasurePaired].
//
// TimingRuns sets the number of independent runs a re-timing performs, at
// least [receipt.MinTimingRuns]. Zero means the recorded number: the runs of
// a gate-version-3 receipt, or one in-process run for gate version 2.
type VerifierRunner struct {
	StaticOnly bool
	BaseSASS   string
	CandSASS   string

	// Static runs the static checks; its zero value uses the default
	// tool output budget.
	Static     Checker
	TimingRuns int
}

// RunStatic re-evaluates static ELF/SASS contracts on baseCubin and candCubin.
func (vr VerifierRunner) RunStatic(_ context.Context, r *receipt.Receipt, baseCubin, candCubin []byte) (*receipt.StaticObservation, error) {
	var baseText, candText string
	if vr.BaseSASS != "" {
		raw, err := os.ReadFile(vr.BaseSASS)
		if err != nil {
			return nil, fmt.Errorf("read baseline sass: %w", err)
		}
		baseText = string(raw)
	}
	if vr.CandSASS != "" {
		raw, err := os.ReadFile(vr.CandSASS)
		if err != nil {
			return nil, fmt.Errorf("read candidate sass: %w", err)
		}
		candText = string(raw)
	}

	baseRes, err := vr.Static.CheckStatic(baseCubin, baseText, r.Baseline.Kernel, r.Baseline.Launch)
	if err != nil {
		return nil, fmt.Errorf("baseline static check: %w", err)
	}
	candRes, err := vr.Static.CheckStatic(candCubin, candText, r.Candidate.Kernel, r.Candidate.Launch)
	if err != nil {
		return nil, fmt.Errorf("candidate static check: %w", err)
	}

	verdict := receipt.Pass
	diags := []string{vr.Static.staticScope()}
	if !baseRes.Facts.LaunchOK {
		verdict = receipt.Fail
		diags = append(diags, baseRes.Diagnostics...)
	}
	if !candRes.Facts.LaunchOK {
		verdict = receipt.Fail
		diags = append(diags, candRes.Diagnostics...)
	}
	smTarget := candRes.Target
	if smTarget == "" {
		smTarget = baseRes.Target
	}
	return &receipt.StaticObservation{
		Verdict: verdict,
		Detail:  joinDiagnostics(diags),
		NVIDIA: &receipt.NVIDIAExtension{
			SMTarget:  smTarget,
			Baseline:  baseRes.Facts,
			Candidate: candRes.Facts,
		},
	}, nil
}

// RunCorrectness re-runs live GPU parity unless vr.StaticOnly is true.
func (vr VerifierRunner) RunCorrectness(ctx context.Context, r *receipt.Receipt, baseCubin, candCubin []byte) (*receipt.Correctness, error) {
	if vr.StaticOnly {
		return nil, receipt.ErrSkipCheck
	}
	if r.Correctness == nil {
		return nil, errors.New("receipt has no correctness specification")
	}
	baseCorr, _, err := CheckDeviceParity(ctx, baseCubin, r.Baseline.Kernel, r.Baseline.Launch, r.Correctness.Input, r.Correctness.Tolerance)
	if err != nil {
		return nil, fmt.Errorf("baseline parity: %w", err)
	}
	if baseCorr.Verdict != receipt.Pass {
		return nil, fmt.Errorf("baseline failed reference parity: %s", baseCorr.Detail)
	}
	candCorr, _, err := CheckDeviceParity(ctx, candCubin, r.Candidate.Kernel, r.Candidate.Launch, r.Correctness.Input, r.Correctness.Tolerance)
	if err != nil {
		return nil, fmt.Errorf("candidate parity: %w", err)
	}
	return candCorr, nil
}

// RunAssumptions re-runs the shape-assumptions probes recorded in r unless
// vr.StaticOnly is true.
func (vr VerifierRunner) RunAssumptions(ctx context.Context, r *receipt.Receipt, baseCubin, candCubin []byte) (*receipt.AssumptionsResults, error) {
	if vr.StaticOnly {
		return nil, receipt.ErrSkipCheck
	}
	if r.AssumptionsCheck == nil || r.Correctness == nil {
		return nil, errors.New("receipt has no assumptions_check or correctness specification")
	}
	return runProbes(ctx, r, baseCubin, candCubin, r.AssumptionsCheck.Probes, r.Correctness.Input.Seed)
}

// RunTiming re-runs live interleaved CUDA-event paired timing unless
// vr.StaticOnly is true.
func (vr VerifierRunner) RunTiming(ctx context.Context, r *receipt.Receipt, baseCubin, candCubin []byte) (*receipt.Timing, error) {
	if vr.StaticOnly {
		return nil, receipt.ErrSkipCheck
	}
	if r.Timing == nil {
		return nil, errors.New("receipt has no timing specification")
	}
	cfg := PairedTimingConfig{
		Kernel:     r.Candidate.Kernel,
		BaseKernel: r.Baseline.Kernel,
		N:          r.Timing.N,
		Warmup:     r.Timing.Warmup,
		Rounds:     r.Timing.Rounds,
		Seed:       r.Timing.Seed,
		MinSpeedup: r.Timing.Threshold,
		BaseLaunch: r.Baseline.Launch,
		CandLaunch: r.Candidate.Launch,
		L2:         r.Timing.L2Mode(),
	}
	var pt *PairedTimingResult
	var err error
	if runs := vr.TimingRuns; runs != 0 || r.Timing.GateVersion() == 3 {
		if runs == 0 {
			runs = len(r.Timing.Runs)
		}
		pt, err = MeasureRuns(ctx, baseCubin, candCubin, cfg, runs)
	} else {
		pt, err = MeasurePaired(ctx, baseCubin, candCubin, cfg)
	}
	if err != nil {
		return nil, err
	}
	return timingObservation(pt)
}

// errNotTimed reports a re-timing that never started because the candidate
// failed parity before timing.
var errNotTimed = errors.New("re-timing not run: candidate failed parity before timing")

// timingObservation returns the timing evidence of pt for [receipt.Verify].
// A candidate that failed parity before timing has no timing evidence, so
// it returns an error wrapping errNotTimed; one that failed post-timing
// parity returns what ran, whose failed PostParity makes Verify disagree.
// It never returns a zero Timing.
func timingObservation(pt *PairedTimingResult) (*receipt.Timing, error) {
	if pt.PostParity == nil {
		if pt.Correctness.Verdict != receipt.Pass {
			return nil, fmt.Errorf("%w: %s", errNotTimed, pt.Reason)
		}
		return nil, errors.New("re-timing returned no post-timing parity")
	}
	t := pt.Timing
	return &t, nil
}
