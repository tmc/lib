package kernelfuzz

import (
	"context"
	"fmt"
	"math"
	"time"

	"github.com/tmc/fuzztape"
	"github.com/tmc/fuzztape/model"
	"github.com/tmc/lib/nvidia/x/nn/hostemu"
)

// EvalOutcome records both the FP64 output oracle verdict and the separate
// vector-clock race oracle, plus coverage counters and schedule determinism
// metadata from a single tape execution.
type EvalOutcome struct {
	FP64Err      error
	Status       hostemu.DetStatus
	Diagnostic   string
	Hazards      []hostemu.DetHazard
	ScheduleHash uint64
	Steps        uint64
	TapeUsed     int
	TapeOverrun  bool
	L1           []byte
	L2           []byte
	SMCount      int
	GridX        int
}

// K1Config configures evaluation of the K1 grid-reset kernel.
type K1Config struct {
	GridX    int
	BlockX   int
	PerBlock int
	Eps      float32
	MaxSteps int
	Timeout  time.Duration
}

// EvalK1 runs one tape against a compiled K1 worker and compares its output to
// RefRMSNormGridFP64. The tape decodes input values (with ragged/outlier/special
// draws) and passes the remaining bytes as the fiber schedule sub-tape.
func EvalK1(ctx context.Context, w *hostemu.DetWorker, cfg K1Config, raw []byte) (*EvalOutcome, error) {
	if cfg.GridX <= 0 {
		cfg.GridX = 8
	}
	if cfg.BlockX <= 0 {
		cfg.BlockX = 1
	}
	if cfg.PerBlock <= 0 {
		cfg.PerBlock = 4
	}
	if cfg.Eps == 0 {
		cfg.Eps = 1e-6
	}
	if cfg.Timeout <= 0 {
		cfg.Timeout = 5 * time.Second
	}

	t := fuzztape.New(raw)
	totalN := cfg.GridX * cfg.PerBlock
	// Keep K1 inputs finite so the FP64 RMS-norm reference is well-defined and
	// reset-to-zero produces a clear numerical mismatch (inv_rms -> 1000).
	x := make([]float32, totalN)
	for i := range x {
		x[i] = float32((i%7)+1) * 0.5
	}
	sched := remainingSubTape(t, raw)

	rctx, cancel := context.WithTimeout(ctx, cfg.Timeout)
	defer cancel()
	res, err := w.Run(rctx, hostemu.DetLaunch{
		Grid:     hostemu.Dim3{X: cfg.GridX, Y: 1, Z: 1},
		Block:    hostemu.Dim3{X: cfg.BlockX, Y: 1, Z: 1},
		SMCount:  max(48, cfg.GridX),
		MaxSteps: cfg.MaxSteps,
		Tape:     sched,
		Scalars:  []uint64{uint64(cfg.PerBlock), uint64(math.Float32bits(cfg.Eps))},
		Buffers: [][]byte{
			Float32sToBytes(x),
			hostemu.Poison(4 * totalN),
			make([]byte, 4), // *acc = 0.0f
		},
	})
	if err != nil {
		return nil, err
	}
	advanceSubTape(t, res.TapeUsed, res.TapeOverrun)

	out := &EvalOutcome{
		Status:       res.Status,
		Hazards:      res.Hazards,
		ScheduleHash: res.ScheduleHash,
		TapeUsed:     res.TapeUsed,
		TapeOverrun:  res.TapeOverrun,
		L1:           res.L1,
		L2:           res.L2,
		SMCount:      max(48, cfg.GridX),
		GridX:        cfg.GridX,
	}
	if res.Status != hostemu.DetOK {
		out.FP64Err = fmt.Errorf("launch status %v", res.Status)
		return out, nil
	}
	got := BytesToFloat32s(res.Buffers[1])
	want := RefRMSNormGridFP64(x, float64(cfg.Eps))
	out.FP64Err = CompareFP64(got, want, Tolerance{Atol: 1e-4, Rtol: 1e-4})
	return out, nil
}

// K2Config configures evaluation of the K2 partially-ordered release/acquire
// grid-reset kernel.
type K2Config struct {
	GridX    int
	BlockX   int
	OrderedK int
	PerBlock int
	Eps      float32
	MaxSteps int
	Timeout  time.Duration
}

// EvalK2 runs one tape against a compiled K2 worker and compares its output to
// RefRMSNormGridFP64.
func EvalK2(ctx context.Context, w *hostemu.DetWorker, cfg K2Config, raw []byte) (*EvalOutcome, error) {
	if cfg.GridX <= 0 {
		cfg.GridX = 8
	}
	if cfg.BlockX <= 0 {
		cfg.BlockX = 1
	}
	if cfg.OrderedK <= 0 {
		cfg.OrderedK = cfg.GridX - 2
	}
	if cfg.PerBlock <= 0 {
		cfg.PerBlock = 4
	}
	if cfg.Eps == 0 {
		cfg.Eps = 1e-6
	}
	if cfg.Timeout <= 0 {
		cfg.Timeout = 5 * time.Second
	}

	t := fuzztape.New(raw)
	totalN := cfg.GridX * cfg.PerBlock
	x := make([]float32, totalN)
	for i := range x {
		x[i] = float32((i%7)+1) * 0.5
	}
	sched := remainingSubTape(t, raw)

	rctx, cancel := context.WithTimeout(ctx, cfg.Timeout)
	defer cancel()
	res, err := w.Run(rctx, hostemu.DetLaunch{
		Grid:     hostemu.Dim3{X: cfg.GridX, Y: 1, Z: 1},
		Block:    hostemu.Dim3{X: cfg.BlockX, Y: 1, Z: 1},
		SMCount:  max(48, cfg.GridX),
		MaxSteps: cfg.MaxSteps,
		Tape:     sched,
		Scalars:  []uint64{uint64(cfg.PerBlock), uint64(cfg.OrderedK), uint64(math.Float32bits(cfg.Eps))},
		Buffers: [][]byte{
			Float32sToBytes(x),
			hostemu.Poison(4 * totalN),
			make([]byte, 4), // *acc = 0.0f
			make([]byte, 4), // *reads = 0
		},
	})
	if err != nil {
		return nil, err
	}
	advanceSubTape(t, res.TapeUsed, res.TapeOverrun)

	out := &EvalOutcome{
		Status:       res.Status,
		Hazards:      res.Hazards,
		ScheduleHash: res.ScheduleHash,
		TapeUsed:     res.TapeUsed,
		TapeOverrun:  res.TapeOverrun,
		L1:           res.L1,
		L2:           res.L2,
		SMCount:      max(48, cfg.GridX),
		GridX:        cfg.GridX,
	}
	if res.Status != hostemu.DetOK {
		out.FP64Err = fmt.Errorf("launch status %v", res.Status)
		return out, nil
	}
	got := BytesToFloat32s(res.Buffers[1])
	want := RefRMSNormGridFP64(x, float64(cfg.Eps))
	out.FP64Err = CompareFP64(got, want, Tolerance{Atol: 1e-4, Rtol: 1e-4})
	return out, nil
}

// K4Config configures evaluation of K4 SM-mapping kernels (including MaxSteps
// invariance checks for S2 eg_det_spin_until).
type K4Config struct {
	MaxSteps int
	Timeout  time.Duration
}

// EvalK4 runs one tape against a compiled K4 SM-mapping worker. The tape picks
// SMCount from {188, 48} (starting at 188 on zero tape so the bug at 48 must be
// discovered by decoding the launch config!) and runs grid.x = SMCount.
func EvalK4(ctx context.Context, w *hostemu.DetWorker, raw []byte) (*EvalOutcome, error) {
	return EvalK4WithConfig(ctx, w, K4Config{MaxSteps: 40000}, raw)
}

// EvalK4WithConfig runs K4 with explicit watchdog and timeout settings.
func EvalK4WithConfig(ctx context.Context, w *hostemu.DetWorker, cfg K4Config, raw []byte) (*EvalOutcome, error) {
	const partitions = 128
	if cfg.MaxSteps <= 0 {
		cfg.MaxSteps = 40000
	}
	if cfg.Timeout <= 0 {
		cfg.Timeout = 5 * time.Second
	}
	t := fuzztape.New(raw)
	// Put 188 first so a zero tape lands on the passing datacenter SM count and
	// the fuzzer must explore SMCount=48 (GB10) to trigger the bid<128 bug.
	lc := DecodeLaunch(t, []int{1}, []int{1}, []int{188, 48})
	x, _ := DecodeFloat32s(t, partitions, 16, false)
	sched := remainingSubTape(t, raw)

	rctx, cancel := context.WithTimeout(ctx, cfg.Timeout)
	defer cancel()
	res, err := w.Run(rctx, hostemu.DetLaunch{
		Grid:     hostemu.Dim3{X: lc.SMCount, Y: 1, Z: 1},
		Block:    hostemu.Dim3{X: 1, Y: 1, Z: 1},
		SMCount:  lc.SMCount,
		MaxSteps: cfg.MaxSteps,
		Tape:     sched,
		Scalars:  []uint64{partitions},
		Buffers: [][]byte{
			Float32sToBytes(x),
			hostemu.Poison(4 * partitions),
			make([]byte, 4), // *arrived
		},
	})
	if err != nil {
		return nil, err
	}
	advanceSubTape(t, res.TapeUsed, res.TapeOverrun)

	out := &EvalOutcome{
		Status:       res.Status,
		Hazards:      res.Hazards,
		ScheduleHash: res.ScheduleHash,
		Steps:        res.Steps,
		TapeUsed:     res.TapeUsed,
		TapeOverrun:  res.TapeOverrun,
		L1:           res.L1,
		L2:           res.L2,
		SMCount:      lc.SMCount,
		GridX:        lc.SMCount,
	}
	if res.Status != hostemu.DetOK {
		out.FP64Err = fmt.Errorf("launch status %v (sm_count=%d)", res.Status, lc.SMCount)
		return out, nil
	}
	got := BytesToFloat32s(res.Buffers[1])
	want := RefSMPartitionFP64(x, partitions)
	out.FP64Err = CompareFP64(got, want, Tolerance{Atol: 1e-4, Rtol: 1e-4})
	return out, nil
}

// EvalK5 runs one tape against a compiled K5 outlier/special-value worker.
func EvalK5(ctx context.Context, w *hostemu.DetWorker, raw []byte) (*EvalOutcome, error) {
	t := fuzztape.New(raw)
	sh := DecodeShape(t, 4, 33, 16)
	n := sh.Rows * sh.Cols
	x, _ := DecodeFloat32s(t, n, sh.Cols, true)
	sched := remainingSubTape(t, raw)

	rctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	res, err := w.Run(rctx, hostemu.DetLaunch{
		Grid:     hostemu.Dim3{X: sh.Rows, Y: 1, Z: 1},
		Block:    hostemu.Dim3{X: 1, Y: 1, Z: 1},
		SMCount:  48,
		MaxSteps: 50000,
		Tape:     sched,
		Scalars:  []uint64{uint64(sh.Rows), uint64(sh.Cols)},
		Buffers: [][]byte{
			Float32sToBytes(x),
			hostemu.Poison(4 * n),
		},
	})
	if err != nil {
		return nil, err
	}
	advanceSubTape(t, res.TapeUsed, res.TapeOverrun)

	out := &EvalOutcome{
		Status:       res.Status,
		Hazards:      res.Hazards,
		ScheduleHash: res.ScheduleHash,
		TapeUsed:     res.TapeUsed,
		TapeOverrun:  res.TapeOverrun,
		L1:           res.L1,
		L2:           res.L2,
		SMCount:      48,
		GridX:        sh.Rows,
	}
	if res.Status != hostemu.DetOK {
		out.FP64Err = fmt.Errorf("launch status %v", res.Status)
		return out, nil
	}
	got := BytesToFloat32s(res.Buffers[1])
	want := RefRowQuantFP64(x, sh.Rows, sh.Cols)
	// Per-row symmetric int8 dequant matches FP64 reference closely; narrow-scale
	// outlier shortcut clips at +-1.0 and diverges by orders of magnitude.
	out.FP64Err = CompareFP64(got, want, Tolerance{Atol: 1e-2, Rtol: 2e-2})
	return out, nil
}

// S1Config configures evaluation of the S1 timeout_fallback kernel.
type S1Config struct {
	HalfN       int
	BudgetNS    uint64
	FrozenClock bool
	MaxSteps    int
	Timeout     time.Duration
}

// EvalTimeoutFallback runs one tape against a compiled S1 timeout_fallback
// worker and compares its scalar sum-of-squares output against RefSumSqFP64.
func EvalTimeoutFallback(ctx context.Context, w *hostemu.DetWorker, cfg S1Config, raw []byte) (*EvalOutcome, error) {
	if cfg.HalfN <= 0 {
		cfg.HalfN = 16
	}
	if cfg.BudgetNS == 0 {
		cfg.BudgetNS = 1_000_000_000 // 1s in ns; minimal 1ns steps never trip it
	}
	if cfg.MaxSteps <= 0 {
		cfg.MaxSteps = 200000
	}
	if cfg.Timeout <= 0 {
		cfg.Timeout = 5 * time.Second
	}

	t := fuzztape.New(raw)
	totalN := 2 * cfg.HalfN
	x := make([]float32, totalN)
	for i := range x {
		x[i] = float32((i%7)+1) * 0.5
	}
	sched := remainingSubTape(t, raw)
	// Bound schedule sub-tape length so a frozen-clock spin tape cannot exhaust
	// MaxSteps before falling back to FIFO and completing block 1.
	if len(sched) > 4096 {
		sched = sched[:4096]
	}

	rctx, cancel := context.WithTimeout(ctx, cfg.Timeout)
	defer cancel()
	res, err := w.Run(rctx, hostemu.DetLaunch{
		Grid:        hostemu.Dim3{X: 2, Y: 1, Z: 1},
		Block:       hostemu.Dim3{X: 1, Y: 1, Z: 1},
		SMCount:     48,
		MaxSteps:    cfg.MaxSteps,
		Tape:        sched,
		FrozenClock: cfg.FrozenClock,
		Scalars:     []uint64{uint64(cfg.HalfN), cfg.BudgetNS},
		Buffers: [][]byte{
			Float32sToBytes(x),
			hostemu.Poison(4), // *out
			make([]byte, 4),   // *peer_sum
			make([]byte, 4),   // *ready = 0
		},
	})
	if err != nil {
		return nil, err
	}
	advanceSubTape(t, res.TapeUsed, res.TapeOverrun)

	out := &EvalOutcome{
		Status:       res.Status,
		Hazards:      res.Hazards,
		ScheduleHash: res.ScheduleHash,
		Steps:        res.Steps,
		TapeUsed:     res.TapeUsed,
		TapeOverrun:  res.TapeOverrun,
		L1:           res.L1,
		L2:           res.L2,
		SMCount:      48,
		GridX:        2,
	}
	if res.Status != hostemu.DetOK {
		out.FP64Err = fmt.Errorf("launch status %v", res.Status)
		return out, nil
	}
	got := BytesToFloat32s(res.Buffers[1])
	want := RefSumSqFP64(x)
	out.FP64Err = CompareFP64(got, want, Tolerance{Atol: 1e-3, Rtol: 1e-4})
	return out, nil
}

// K6Config configures evaluation of the K6 long_but_live kernel (S2).
type K6Config struct {
	TargetIters uint32
	MaxSteps    int
	Timeout     time.Duration
}

// EvalK6LongButLive runs one tape against a compiled K6 long_but_live worker
// and verifies that block 0 observes out[0] == cfg.TargetIters.
func EvalK6LongButLive(ctx context.Context, w *hostemu.DetWorker, cfg K6Config, raw []byte) (*EvalOutcome, uint32, error) {
	if cfg.TargetIters == 0 {
		cfg.TargetIters = 50000
	}
	if cfg.MaxSteps <= 0 {
		cfg.MaxSteps = 120000
	}
	if cfg.Timeout <= 0 {
		cfg.Timeout = 10 * time.Second
	}

	t := fuzztape.New(raw)
	sched := remainingSubTape(t, raw)

	rctx, cancel := context.WithTimeout(ctx, cfg.Timeout)
	defer cancel()
	res, err := w.Run(rctx, hostemu.DetLaunch{
		Grid:     hostemu.Dim3{X: 2, Y: 1, Z: 1},
		Block:    hostemu.Dim3{X: 1, Y: 1, Z: 1},
		SMCount:  48,
		MaxSteps: cfg.MaxSteps,
		Tape:     sched,
		Scalars:  []uint64{uint64(cfg.TargetIters)},
		Buffers: [][]byte{
			make([]byte, 4), // *flag = 0
			make([]byte, 4), // *out = 0
		},
	})
	if err != nil {
		return nil, 0, err
	}
	advanceSubTape(t, res.TapeUsed, res.TapeOverrun)

	out := &EvalOutcome{
		Status:       res.Status,
		Hazards:      res.Hazards,
		ScheduleHash: res.ScheduleHash,
		Steps:        res.Steps,
		TapeUsed:     res.TapeUsed,
		TapeOverrun:  res.TapeOverrun,
		L1:           res.L1,
		L2:           res.L2,
		SMCount:      48,
		GridX:        2,
	}
	if res.Status != hostemu.DetOK {
		out.FP64Err = fmt.Errorf("launch status %v", res.Status)
		return out, 0, nil
	}
	got := BytesToUint32s(res.Buffers[1])[0]
	if got != cfg.TargetIters {
		out.FP64Err = fmt.Errorf("k6 output mismatch: got %d want %d", got, cfg.TargetIters)
	}
	return out, got, nil
}

// K7Config configures evaluation of the K7 counter-bounded retry kernel (S3
// negative control).
type K7Config struct {
	N          int
	MaxRetries int
	GridX      int
	MaxSteps   int
	Timeout    time.Duration
}

// EvalK7CounterBoundedRetry runs one tape against a compiled K7 worker and
// compares its fallback sum-of-squares output against RefSumSqFP64.
func EvalK7CounterBoundedRetry(ctx context.Context, w *hostemu.DetWorker, cfg K7Config, raw []byte) (*EvalOutcome, error) {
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
	if cfg.Timeout <= 0 {
		cfg.Timeout = 10 * time.Second
	}

	t := fuzztape.New(raw)
	x := make([]float32, cfg.N)
	for i := range x {
		x[i] = float32((i%7)+1) * 0.5
	}
	sched := remainingSubTape(t, raw)

	rctx, cancel := context.WithTimeout(ctx, cfg.Timeout)
	defer cancel()
	res, err := w.Run(rctx, hostemu.DetLaunch{
		Grid:     hostemu.Dim3{X: cfg.GridX, Y: 1, Z: 1},
		Block:    hostemu.Dim3{X: 1, Y: 1, Z: 1},
		SMCount:  48,
		MaxSteps: cfg.MaxSteps,
		Tape:     sched,
		Scalars:  []uint64{uint64(cfg.N), uint64(cfg.MaxRetries)},
		Buffers: [][]byte{
			Float32sToBytes(x),
			hostemu.Poison(4), // *out
			make([]byte, 4),   // *ready = 0 (never set)
		},
	})
	if err != nil {
		return nil, err
	}
	advanceSubTape(t, res.TapeUsed, res.TapeOverrun)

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
		SMCount:      48,
		GridX:        cfg.GridX,
	}
	if res.Status != hostemu.DetOK {
		out.FP64Err = fmt.Errorf("launch status %v", res.Status)
		return out, nil
	}
	got := BytesToFloat32s(res.Buffers[1])
	want := RefSumSqFP64(x)
	out.FP64Err = CompareFP64(got, want, Tolerance{Atol: 1e-3, Rtol: 1e-4})
	return out, nil
}

// EvalK8FP8E4M3 runs one tape against a compiled K8 FP8 E4M3FN worker,
// decoding inputs via DecodeTensor(DTypeFP8E4M3) and comparing the kernel sum
// against RefSumFP64.
func EvalK8FP8E4M3(ctx context.Context, w *hostemu.DetWorker, raw []byte) (*EvalOutcome, error) {
	const n = 32
	t := fuzztape.New(raw)
	packed, f64, _ := DecodeTensor(t, DTypeFP8E4M3, n, 8, true)
	sched := remainingSubTape(t, raw)

	rctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	res, err := w.Run(rctx, hostemu.DetLaunch{
		Grid:     hostemu.Dim3{X: 1, Y: 1, Z: 1},
		Block:    hostemu.Dim3{X: 1, Y: 1, Z: 1},
		SMCount:  48,
		MaxSteps: 50000,
		Tape:     sched,
		Scalars:  []uint64{n},
		Buffers: [][]byte{
			packed,
			hostemu.Poison(4), // *out
		},
	})
	if err != nil {
		return nil, err
	}
	advanceSubTape(t, res.TapeUsed, res.TapeOverrun)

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
		SMCount:      48,
		GridX:        1,
	}
	if res.Status != hostemu.DetOK {
		out.FP64Err = fmt.Errorf("launch status %v", res.Status)
		return out, nil
	}
	got := BytesToFloat32s(res.Buffers[1])
	want := RefSumFP64(f64)
	out.FP64Err = CompareFP64(got, want, Tolerance{Atol: 1e-4, Rtol: 1e-4})
	return out, nil
}

// StatefulSUT and StatefulRef demonstrate fuzztape/model differential checking
// across sequences of kernel launches (e.g. persistent accumulator reuse across
// back-to-back launches, where a missing reset or race corrupts the next step).
type StatefulSUT struct {
	w        *hostemu.DetWorker
	cfg      K1Config
	lastL1   []byte
	lastL2   []byte
	lastHash uint64
	lastErr  error
	hazards  []hostemu.DetHazard
}

type StatefulRef struct {
	eps float64
}

type launchArg struct {
	x     []float32
	sched []byte
}

// NewK1ModelMachine returns a fuzztape.Machine using fuzztape/model.Pair to
// differentially compare K1 launches against the FP64 reference. If onStep is
// non-nil, it is registered as a fuzztape.T cleanup in Init so external
// coverage feeds before the fuzz callback returns.
func NewK1ModelMachine(w *hostemu.DetWorker, cfg K1Config, onFeed func(l1, l2 []byte) error) fuzztape.Machine[model.Pair[*StatefulSUT, *StatefulRef]] {
	if cfg.GridX <= 0 {
		cfg.GridX = 8
	}
	if cfg.BlockX <= 0 {
		cfg.BlockX = 1
	}
	if cfg.PerBlock <= 0 {
		cfg.PerBlock = 4
	}
	if cfg.Eps == 0 {
		cfg.Eps = 1e-6
	}
	if cfg.Timeout <= 0 {
		cfg.Timeout = 5 * time.Second
	}
	type pair = model.Pair[*StatefulSUT, *StatefulRef]
	return fuzztape.Machine[pair]{
		Name:   "K1ModelMachine",
		MaxOps: 2,
		Init: model.Init(
			func(t *fuzztape.T) *StatefulSUT {
				s := &StatefulSUT{w: w, cfg: cfg}
				if onFeed != nil {
					// Register on fuzztape.T (NOT testing.T!) so Feed runs
					// inside Machine.Exec before testing.F snapshots coverage.
					t.Cleanup(func() {
						if len(s.lastL1) > 0 || len(s.lastL2) > 0 {
							if err := onFeed(s.lastL1, s.lastL2); err != nil {
								t.Fatalf("extcoverage feed: %v", err)
							}
						}
					})
				}
				return s
			},
			func(_ *fuzztape.T) *StatefulRef {
				return &StatefulRef{eps: float64(cfg.Eps)}
			},
		),
		Ops: []fuzztape.Op[pair]{
			{
				Name: "launch",
				Apply: func(t *fuzztape.T, p pair) {
					totalN := cfg.GridX * cfg.PerBlock
					x := make([]float32, totalN)
					for i := range x {
						x[i] = float32((i%7)+1) * 0.5
					}
					sched := t.Bytes(128)
					rctx, cancel := context.WithTimeout(context.Background(), cfg.Timeout)
					defer cancel()
					res, err := p.SUT.w.Run(rctx, hostemu.DetLaunch{
						Grid:     hostemu.Dim3{X: cfg.GridX, Y: 1, Z: 1},
						Block:    hostemu.Dim3{X: cfg.BlockX, Y: 1, Z: 1},
						SMCount:  max(48, cfg.GridX),
						MaxSteps: cfg.MaxSteps,
						Tape:     sched,
						Scalars:  []uint64{uint64(cfg.PerBlock), uint64(math.Float32bits(cfg.Eps))},
						Buffers: [][]byte{
							Float32sToBytes(x),
							hostemu.Poison(4 * totalN),
							make([]byte, 4),
						},
					})
					if err != nil {
						t.Fatalf("worker run: %v", err)
					}
					p.SUT.lastL1 = res.L1
					p.SUT.lastL2 = res.L2
					p.SUT.lastHash = res.ScheduleHash
					p.SUT.hazards = res.Hazards
					if res.Status != hostemu.DetOK {
						p.SUT.lastErr = fmt.Errorf("status %v", res.Status)
						return
					}
					got := BytesToFloat32s(res.Buffers[1])
					want := RefRMSNormGridFP64(x, p.Model.eps)
					p.SUT.lastErr = CompareFP64(got, want, Tolerance{Atol: 1e-4, Rtol: 1e-4})
				},
			},
		},
		Check: func(t *fuzztape.T, p pair) {
			if p.SUT.lastErr != nil {
				t.Fatalf("FP64 mismatch: %v", p.SUT.lastErr)
			}
		},
	}
}
