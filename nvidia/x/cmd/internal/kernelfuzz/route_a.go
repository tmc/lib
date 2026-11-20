package kernelfuzz

import (
	"context"
	"errors"
	"fmt"
	"math"
	"time"

	"github.com/tmc/fuzztape"
	"github.com/tmc/lib/nvidia/x/nn/hostemu"
	"github.com/tmc/lib/nvidia/x/obs/sanpatch"
)

// ErrUnsafeGPUPlan is returned by [CheckPlanGPUSafety] when a decoded launch
// plan would deadlock or oversubscribe a shared physical GPU.
var ErrUnsafeGPUPlan = errors.New("kernelfuzz: unsafe GPU launch plan")

// RouteAPlan is a single fuzz-tape decode shared 1:1 between Route A (real GPU
// execution under [sanpatch.Oracle]) and Route E (deterministic CPU fiber
// replay on [hostemu.DetWorker]).
//
// Hardware GPU launches ignore ScheduleTape, while CPU replay feeds
// ScheduleTape directly into hostemu's deterministic fiber scheduler so any
// corpus entry caught on GPU replays byte-for-byte on CPU without translation.
type RouteAPlan struct {
	KernelName   string
	Grid         hostemu.Dim3
	Block        hostemu.Dim3
	SMCount      int
	SharedBytes  int
	MaxSteps     int
	Buffers      [][]byte
	Scalars      []uint64
	ScheduleTape []byte
	WantFP64     []float64
	Tol          Tolerance
	OutBufIndex  int
	// Cooperative marks persistent or cross-CTA spinning kernels whose Grid.X
	// must not exceed the GPU's resident block capacity.
	Cooperative bool
	// GPUSafe is false when the kernel configuration intentionally hangs or
	// deadlocks hardware (for example K4 with SM_SPIN_HANG=1 and grid < 64).
	GPUSafe bool
	RawTape []byte
}

// RouteAReplayResult pairs a Route A GPU verdict with its 1:1 CPU hostemu
// replay outcome for the exact same raw fuzz tape bytes.
type RouteAReplayResult struct {
	Tape              []byte
	GPUAccesses       uint64
	GPUViolations     uint64
	GPUFirstViolation sanpatch.Violation
	GPUFP64Err        error
	HostOutcome       *EvalOutcome
}

// CheckPlanGPUSafety refuses plans that are marked unsafe for hardware or
// exceed residentBlocks for a cooperative/persistent kernel.
func CheckPlanGPUSafety(plan RouteAPlan, residentBlocks int) error {
	if !plan.GPUSafe {
		return fmt.Errorf("%w: kernel %q marked unsafe for shared GPU execution", ErrUnsafeGPUPlan, plan.KernelName)
	}
	if plan.Grid.X <= 0 || plan.Block.X <= 0 {
		return fmt.Errorf("%w: kernel %q invalid launch dims grid=%+v block=%+v", ErrUnsafeGPUPlan, plan.KernelName, plan.Grid, plan.Block)
	}
	if plan.Cooperative {
		if residentBlocks <= 0 {
			return fmt.Errorf("%w: kernel %q requires positive residentBlocks limit", ErrUnsafeGPUPlan, plan.KernelName)
		}
		if plan.Grid.X > residentBlocks {
			return fmt.Errorf("%w: cooperative kernel %q grid.x=%d exceeds resident_blocks=%d",
				ErrUnsafeGPUPlan, plan.KernelName, plan.Grid.X, residentBlocks)
		}
	}
	return nil
}

// K3DetKernel builds a hostemu.DetKernel spec for K3 (k3_ragged_tile),
// optionally forwarding extra compiler flags such as -fsanitize=address.
func K3DetKernel(fixed bool, l2Counters int, sanCov bool, extraFlags ...string) hostemu.DetKernel {
	flag := "-DKERNEL_FIXED=0"
	if fixed {
		flag = "-DKERNEL_FIXED=1"
	}
	flags := append([]string{flag}, extraFlags...)
	return hostemu.DetKernel{
		Source:     K3RaggedTileSrc,
		KernelName: "k3_ragged_tile",
		Buffers: []hostemu.DetBufferSpec{
			{Name: "x", CType: "const float"},
			{Name: "y", CType: "float"},
		},
		Scalars: []hostemu.DetScalarSpec{
			{Name: "n", CType: "int"},
			{Name: "scale", CType: "float"},
		},
		Flags:      flags,
		L2Counters: l2Counters,
		SanCov:     sanCov,
	}
}

// DecodeK3RouteAPlan decodes a ragged-tile K3 launch plan (tile=32) from raw.
func DecodeK3RouteAPlan(raw []byte) RouteAPlan {
	const tile = 32
	const scale float32 = 2.5
	t := fuzztape.New(raw)
	sh := DecodeShape(t, 1, 96, tile)
	n := sh.Cols
	x, _ := DecodeFloat32s(t, n, n, false)
	sched := remainingSubTape(t, raw)
	gridX := (n + tile - 1) / tile
	return RouteAPlan{
		KernelName: "k3_ragged_tile",
		Grid:       hostemu.Dim3{X: gridX, Y: 1, Z: 1},
		Block:      hostemu.Dim3{X: tile, Y: 1, Z: 1},
		SMCount:    48,
		MaxSteps:   50000,
		Buffers: [][]byte{
			Float32sToBytes(x),
			hostemu.Poison(4 * n),
		},
		Scalars:      []uint64{uint64(n), uint64(math.Float32bits(scale))},
		ScheduleTape: sched,
		WantFP64:     RefTiledScaleFP64(x, float64(scale)),
		Tol:          Tolerance{Atol: 1e-4, Rtol: 1e-4},
		OutBufIndex:  1,
		GPUSafe:      true,
		RawTape:      append([]byte(nil), raw...),
	}
}

// DecodeK4RouteAPlan decodes a K4 SM-mapping launch plan using the exact same
// fuzztape draws as [EvalK4WithConfig]. When spinHang is true, GPUSafe is set
// to false if grid.x < 64 (would spin forever) or exceeds residentBlocks.
func DecodeK4RouteAPlan(raw []byte, spinHang bool, residentBlocks int) RouteAPlan {
	const partitions = 128
	t := fuzztape.New(raw)
	lc := DecodeLaunch(t, []int{1}, []int{1}, []int{188, 48})
	x, _ := DecodeFloat32s(t, partitions, 16, false)
	sched := remainingSubTape(t, raw)

	gpuSafe := true
	if spinHang && (lc.SMCount < 64 || (residentBlocks > 0 && lc.SMCount > residentBlocks)) {
		gpuSafe = false
	}
	return RouteAPlan{
		KernelName: "k4_sm_map",
		Grid:       hostemu.Dim3{X: lc.SMCount, Y: 1, Z: 1},
		Block:      hostemu.Dim3{X: 1, Y: 1, Z: 1},
		SMCount:    lc.SMCount,
		MaxSteps:   40000,
		Buffers: [][]byte{
			Float32sToBytes(x),
			hostemu.Poison(4 * partitions),
			make([]byte, 4), // *arrived
		},
		Scalars:      []uint64{partitions},
		ScheduleTape: sched,
		WantFP64:     RefSMPartitionFP64(x, partitions),
		Tol:          Tolerance{Atol: 1e-4, Rtol: 1e-4},
		OutBufIndex:  1,
		Cooperative:  spinHang,
		GPUSafe:      gpuSafe,
		RawTape:      append([]byte(nil), raw...),
	}
}

// DecodeK5RouteAPlan decodes a K5 outlier-quant launch plan using the exact
// same fuzztape draws as [EvalK5].
func DecodeK5RouteAPlan(raw []byte) RouteAPlan {
	t := fuzztape.New(raw)
	sh := DecodeShape(t, 4, 33, 16)
	n := sh.Rows * sh.Cols
	x, _ := DecodeFloat32s(t, n, sh.Cols, true)
	sched := remainingSubTape(t, raw)
	return RouteAPlan{
		KernelName: "k5_outlier_quant",
		Grid:       hostemu.Dim3{X: sh.Rows, Y: 1, Z: 1},
		Block:      hostemu.Dim3{X: 1, Y: 1, Z: 1},
		SMCount:    48,
		MaxSteps:   50000,
		Buffers: [][]byte{
			Float32sToBytes(x),
			hostemu.Poison(4 * n),
		},
		Scalars:      []uint64{uint64(sh.Rows), uint64(sh.Cols)},
		ScheduleTape: sched,
		WantFP64:     RefRowQuantFP64(x, sh.Rows, sh.Cols),
		Tol:          Tolerance{Atol: 1e-2, Rtol: 2e-2},
		OutBufIndex:  1,
		GPUSafe:      true,
		RawTape:      append([]byte(nil), raw...),
	}
}

// DecodeK7RouteAPlan decodes a K7 counter-bounded retry launch plan using the
// exact same fuzztape draws as [EvalK7CounterBoundedRetry].
func DecodeK7RouteAPlan(cfg K7Config, raw []byte) RouteAPlan {
	if cfg.N <= 0 {
		cfg.N = 32
	}
	if cfg.MaxRetries <= 0 {
		cfg.MaxRetries = 1000
	}
	if cfg.GridX <= 0 {
		cfg.GridX = 2
	}
	if cfg.MaxSteps <= 0 {
		cfg.MaxSteps = 200000
	}
	t := fuzztape.New(raw)
	x := make([]float32, cfg.N)
	for i := range x {
		x[i] = float32((i%7)+1) * 0.5
	}
	sched := remainingSubTape(t, raw)
	return RouteAPlan{
		KernelName: "k7_counter_bounded_retry",
		Grid:       hostemu.Dim3{X: cfg.GridX, Y: 1, Z: 1},
		Block:      hostemu.Dim3{X: 1, Y: 1, Z: 1},
		SMCount:    48,
		MaxSteps:   cfg.MaxSteps,
		Buffers: [][]byte{
			Float32sToBytes(x),
			hostemu.Poison(4),
			make([]byte, 4), // *ready = 0
		},
		Scalars:      []uint64{uint64(cfg.N), uint64(cfg.MaxRetries)},
		ScheduleTape: sched,
		WantFP64:     RefSumSqFP64(x),
		Tol:          Tolerance{Atol: 1e-3, Rtol: 1e-4},
		OutBufIndex:  1,
		GPUSafe:      true,
		RawTape:      append([]byte(nil), raw...),
	}
}

// DecodeK8RouteAPlan decodes a K8 OCP FP8 E4M3FN reduction launch plan using
// the exact same fuzztape draws as [EvalK8FP8E4M3].
func DecodeK8RouteAPlan(raw []byte) RouteAPlan {
	const n = 32
	t := fuzztape.New(raw)
	packed, f64, _ := DecodeTensor(t, DTypeFP8E4M3, n, 8, true)
	sched := remainingSubTape(t, raw)
	return RouteAPlan{
		KernelName: "k8_fp8_e4m3_reduce",
		Grid:       hostemu.Dim3{X: 1, Y: 1, Z: 1},
		Block:      hostemu.Dim3{X: 1, Y: 1, Z: 1},
		SMCount:    48,
		MaxSteps:   50000,
		Buffers: [][]byte{
			packed,
			hostemu.Poison(4),
		},
		Scalars:      []uint64{n},
		ScheduleTape: sched,
		WantFP64:     RefSumFP64(f64),
		Tol:          Tolerance{Atol: 1e-4, Rtol: 1e-4},
		OutBufIndex:  1,
		GPUSafe:      true,
		RawTape:      append([]byte(nil), raw...),
	}
}

// ReplayOnHostemu executes a decoded [RouteAPlan] on a deterministic CPU
// [hostemu.DetWorker] and evaluates its output buffer against plan.WantFP64.
func ReplayOnHostemu(ctx context.Context, w *hostemu.DetWorker, plan RouteAPlan) (*EvalOutcome, error) {
	if w == nil {
		return nil, fmt.Errorf("kernelfuzz: replay on hostemu: nil worker")
	}
	if plan.OutBufIndex < 0 || plan.OutBufIndex >= len(plan.Buffers) {
		return nil, fmt.Errorf("kernelfuzz: replay on hostemu: out buffer index %d out of range [0,%d)",
			plan.OutBufIndex, len(plan.Buffers))
	}

	bufs := make([][]byte, len(plan.Buffers))
	for i, b := range plan.Buffers {
		bufs[i] = append([]byte(nil), b...)
	}

	rctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	res, err := w.Run(rctx, hostemu.DetLaunch{
		Grid:        plan.Grid,
		Block:       plan.Block,
		SMCount:     plan.SMCount,
		SharedBytes: plan.SharedBytes,
		MaxSteps:    plan.MaxSteps,
		Tape:        plan.ScheduleTape,
		Scalars:     plan.Scalars,
		Buffers:     bufs,
	})
	if err != nil {
		return nil, err
	}

	out := &EvalOutcome{
		Status:       res.Status,
		Diagnostic:   res.Diagnostic,
		Hazards:      res.Hazards,
		ScheduleHash: res.ScheduleHash,
		Steps:        res.Steps,
		TapeUsed:     res.TapeUsed,
		TapeOverrun:  res.TapeOverrun,
		L1:           res.L1,
		L2:           res.L2,
		SMCount:      plan.SMCount,
		GridX:        plan.Grid.X,
	}
	if res.Status != hostemu.DetOK {
		out.FP64Err = fmt.Errorf("launch status %v", res.Status)
		return out, nil
	}
	got := BytesToFloat32s(res.Buffers[plan.OutBufIndex])
	out.FP64Err = CompareFP64(got, plan.WantFP64, plan.Tol)
	return out, nil
}
