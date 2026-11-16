package gemmrate

import (
	"context"
	"errors"
	"fmt"
	"runtime"
	"unsafe"

	"github.com/tmc/lib/nvidia/cublaslt"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	cublasltx "github.com/tmc/lib/nvidia/x/cuda/cublaslt"
)

// workspaceBytes is the cuBLASLt workspace offered to the heuristic.
const workspaceBytes = 32 << 20

// gateM, gateN and gateK are the shape of the product checked exactly before
// timing. With [pattern] inputs its sums are at most 4*gateK = 256 in
// magnitude, integers that BF16 output holds exactly.
const gateM, gateN, gateK = 64, 64, 64

// timedULPs is the tolerance of the check of the timed product, in BF16
// units in the last place. Its inputs are [pattern] integers, so every
// partial sum is an integer of magnitude at most 4K, exact in an FP32
// accumulator, and BF16 rounding of the exact sum is off by at most half a
// unit. The second half unit admits an accumulator narrower than FP32, as
// FP8 tensor-core accumulation can be. A wrong row, stride, operand or
// ring slot moves a sum of K random terms by far more than one unit.
const timedULPs = 1

// Run measures cfg on dev and returns the rates of its timed calls. It
// returns an error wrapping [ErrUnsupported] if the device or cuBLASLt
// cannot run the product, and an error if either correctness check fails.
func Run(dev *cuda.Device, cfg Config) (Result, error) {
	if dev == nil {
		return Result{}, errors.New("gemmrate: nil device")
	}
	if err := cfg.validate(); err != nil {
		return Result{}, fmt.Errorf("gemmrate: %w", err)
	}
	var res Result
	err := dev.WithContext(func() error {
		var err error
		res, err = run(dev, cfg)
		return err
	})
	if err != nil {
		return Result{}, fmt.Errorf("gemmrate: %s %dx%dx%d: %w", cfg.Precision, cfg.M, cfg.N, cfg.K, err)
	}
	return res, nil
}

func run(dev *cuda.Device, cfg Config) (res Result, err error) {
	if cfg.Precision == FP8 {
		major, minor, err := dev.ComputeCapability()
		if err != nil {
			return Result{}, fmt.Errorf("compute capability: %w", err)
		}
		if major*10+minor < 89 {
			return Result{}, fmt.Errorf("%w: fp8 needs sm_89 or later, device is sm_%d%d", ErrUnsupported, major, minor)
		}
	}
	name, err := dev.Name()
	if err != nil {
		return Result{}, fmt.Errorf("device name: %w", err)
	}

	var bufs []cuda.Slice[byte]
	alloc := func(n int) (cuda.Slice[byte], error) {
		s, err := cuda.Alloc[byte](dev, n)
		if err != nil {
			return s, fmt.Errorf("allocate %d bytes: %w", n, err)
		}
		bufs = append(bufs, s)
		return s, nil
	}
	upload := func(data []byte) (cuda.Slice[byte], error) {
		s, err := alloc(len(data))
		if err != nil {
			return s, err
		}
		if err := s.CopyFromHost(data); err != nil {
			return s, fmt.Errorf("copy %d bytes to device: %w", len(data), err)
		}
		return s, nil
	}
	defer func() {
		for _, b := range bufs {
			if ferr := b.Close(); ferr != nil {
				err = errors.Join(err, fmt.Errorf("free device buffer: %w", ferr))
			}
		}
	}()

	stream, err := dev.NewStream()
	if err != nil {
		return Result{}, fmt.Errorf("create stream: %w", err)
	}
	defer func() {
		if cerr := stream.Close(); cerr != nil {
			err = errors.Join(err, fmt.Errorf("close stream: %w", cerr))
		}
	}()
	h, err := cublaslt.Create()
	if err != nil {
		return Result{}, fmt.Errorf("create cublaslt handle: %w", err)
	}
	defer func() {
		if cerr := h.Close(); cerr != nil {
			err = errors.Join(err, fmt.Errorf("destroy cublaslt handle: %w", cerr))
		}
	}()
	ws, err := alloc(workspaceBytes)
	if err != nil {
		return Result{}, err
	}
	sync := func() error {
		if err := stream.Synchronize(context.Background()); err != nil {
			return fmt.Errorf("synchronize stream: %w", err)
		}
		return nil
	}

	// The gate: a small product checked exactly before anything is timed.
	gp, err := newPlan(h, ws, cfg.Precision, gateM, gateN, gateK)
	if err != nil {
		return Result{}, fmt.Errorf("plan %dx%dx%d gate: %w", gateM, gateN, gateK, err)
	}
	defer func() { err = errors.Join(err, gp.close()) }()
	ga, gb := pattern(gateK*gateM, 1), pattern(gateK*gateN, 2)
	gd, err := checkedProduct(gp, stream, upload, cfg.Precision, ga, gb, sync)
	if err != nil {
		return Result{}, err
	}
	if err := compare(gd, refGEMM(ga, gb, gateM, gateN, gateK), 0); err != nil {
		return Result{}, fmt.Errorf("gate %dx%dx%d product: %w", gateM, gateN, gateK, err)
	}

	p, err := newPlan(h, ws, cfg.Precision, cfg.M, cfg.N, cfg.K)
	if err != nil {
		return Result{}, err
	}
	defer func() { err = errors.Join(err, p.close()) }()

	type slot struct{ a, b driver.DevicePtr }
	ring := make([]slot, cfg.Ring)
	for i := range ring {
		a, b := ringInputs(cfg, i)
		da, err := encodeUpload(upload, cfg.Precision, a)
		if err != nil {
			return Result{}, fmt.Errorf("ring slot %d A: %w", i, err)
		}
		db, err := encodeUpload(upload, cfg.Precision, b)
		if err != nil {
			return Result{}, fmt.Errorf("ring slot %d B: %w", i, err)
		}
		ring[i] = slot{da.Ptr(), db.Ptr()}
	}
	d, err := upload(sentinel(2 * cfg.M * cfg.N))
	if err != nil {
		return Result{}, err
	}

	starts := make([]*cuda.Event, cfg.Runs)
	stops := make([]*cuda.Event, cfg.Runs)
	defer func() {
		for _, e := range append(starts, stops...) {
			if e == nil {
				continue
			}
			if cerr := e.Close(); cerr != nil {
				err = errors.Join(err, fmt.Errorf("destroy event: %w", cerr))
			}
		}
	}()
	for i := range cfg.Runs {
		if starts[i], err = dev.NewEvent(); err != nil {
			return Result{}, fmt.Errorf("create event: %w", err)
		}
		if stops[i], err = dev.NewEvent(); err != nil {
			return Result{}, fmt.Errorf("create event: %w", err)
		}
	}

	calls := cfg.Warmup + cfg.Runs
	for c := range calls {
		s := ring[c%cfg.Ring]
		t := c - cfg.Warmup
		if t >= 0 {
			if err := starts[t].Record(stream); err != nil {
				return Result{}, err
			}
		}
		if err := p.matmul(stream, s.a, s.b, d.Ptr()); err != nil {
			return Result{}, fmt.Errorf("call %d: %w", c, err)
		}
		if t >= 0 {
			if err := stops[t].Record(stream); err != nil {
				return Result{}, err
			}
		}
	}
	if err := sync(); err != nil {
		return Result{}, err
	}
	rates := make([]float64, cfg.Runs)
	for i := range rates {
		dt, err := stops[i].ElapsedSince(starts[i])
		if err != nil {
			return Result{}, fmt.Errorf("run %d: %w", i, err)
		}
		rates[i] = cfg.flops() / dt.Seconds() / 1e12
	}

	// D holds the last call's product; check two rows of it.
	out := make([]byte, 2*cfg.M*cfg.N)
	if err := d.CopyToHost(out); err != nil {
		return Result{}, fmt.Errorf("copy product to host: %w", err)
	}
	got := decodeBF16s(out)
	last := (calls - 1) % cfg.Ring
	a, b := ringInputs(cfg, last)
	for _, i := range []int{0, cfg.M - 1} {
		row := make([]float32, cfg.N)
		for j := range row {
			row[j] = got[i+j*cfg.M]
		}
		if err := compare(row, refRow(a, b, cfg.N, cfg.K, i), timedULPs); err != nil {
			return Result{}, fmt.Errorf("timed product row %d (ring slot %d): %w", i, last, err)
		}
	}

	med, lo, hi, err := Summarize(rates)
	if err != nil {
		return Result{}, err
	}
	res = Result{
		Config:    cfg,
		Device:    name,
		Method:    method(cfg, libVersion()),
		TFLOPS:    rates,
		Median:    med,
		Min:       lo,
		Max:       hi,
		Algorithm: p.info,
	}
	if khz, err := dev.Attribute(driver.DevAttrClockRate); err == nil {
		res.SMClockNote = fmt.Sprintf("CU_DEVICE_ATTRIBUTE_CLOCK_RATE %d MHz; the SM clock was not sampled during the runs", khz/1000)
	}
	return res, nil
}

// ringInputs returns the A and B of ring slot i, each slot distinct so
// that the check of the timed product also checks which slot it read.
func ringInputs(cfg Config, i int) (a, b []float32) {
	s := uint32(100 + 2*i)
	return pattern(cfg.K*cfg.M, s), pattern(cfg.K*cfg.N, s+1)
}

func encodeUpload(upload func([]byte) (cuda.Slice[byte], error), precision string, xs []float32) (cuda.Slice[byte], error) {
	data, err := encode(precision, xs)
	if err != nil {
		return cuda.Slice[byte]{}, err
	}
	return upload(data)
}

// sentinel returns n bytes of 0xff, BF16 NaN, so an output the kernel did
// not write fails any comparison.
func sentinel(n int) []byte {
	b := make([]byte, n)
	for i := range b {
		b[i] = 0xff
	}
	return b
}

// checkedProduct runs p once on a and b and returns D.
func checkedProduct(p *plan, s *cuda.Stream, upload func([]byte) (cuda.Slice[byte], error), precision string, a, b []float32, sync func() error) ([]float32, error) {
	da, err := encodeUpload(upload, precision, a)
	if err != nil {
		return nil, err
	}
	db, err := encodeUpload(upload, precision, b)
	if err != nil {
		return nil, err
	}
	dd, err := upload(sentinel(2 * p.m * p.n))
	if err != nil {
		return nil, err
	}
	if err := p.matmul(s, da.Ptr(), db.Ptr(), dd.Ptr()); err != nil {
		return nil, err
	}
	if err := sync(); err != nil {
		return nil, err
	}
	out := make([]byte, 2*p.m*p.n)
	if err := dd.CopyToHost(out); err != nil {
		return nil, fmt.Errorf("copy product to host: %w", err)
	}
	return decodeBF16s(out), nil
}

// method describes the measurement of cfg with library lib.
func method(cfg Config, lib string) string {
	in := "BF16"
	if cfg.Precision == FP8 {
		in = "FP8 E4M3 (no scale pointers, scale 1)"
	}
	ringMiB := cfg.Ring * cfg.elemBytes() * cfg.K * (cfg.M + cfg.N) >> 20
	return fmt.Sprintf("%s matmul TN, %s inputs, CUBLAS_COMPUTE_32F, FP32 scale, BF16 C=D, alpha 1 beta 0, heuristic's first algorithm, %d MiB workspace; "+
		"device time of each call between two CUDA events on one stream, after %d untimed calls; inputs cycled over %d A/B pairs (%d MiB)",
		lib, in, workspaceBytes>>20, cfg.Warmup, cfg.Ring, ringMiB)
}

func libVersion() string {
	major, minor, patch, err := cublasltx.Version()
	if err != nil {
		return "cuBLASLt"
	}
	return fmt.Sprintf("cuBLASLt %d.%d.%d", major, minor, patch)
}

// A plan is a cuBLASLt product of one shape with its chosen algorithm.
type plan struct {
	m, n    int
	h       cublaslt.Handle
	ws      cuda.Slice[byte]
	desc    cublaslt.MatmulDesc
	a, b, d cublaslt.MatrixLayout
	algo    cublaslt.MatmulAlgo
	info    string
}

// newPlan describes D = A^T*B with A K by M, B K by N and D M by N, all
// column-major, and asks the heuristic for an algorithm.
func newPlan(h cublaslt.Handle, ws cuda.Slice[byte], precision string, m, n, k int) (_ *plan, err error) {
	in := cublaslt.R16BF
	if precision == FP8 {
		in = cublaslt.R8F_E4M3
	}
	p := &plan{m: m, n: n, h: h, ws: ws}
	defer func() {
		if err != nil {
			err = errors.Join(err, p.close())
		}
	}()
	var pin runtime.Pinner
	defer pin.Unpin()

	if p.desc, err = cublaslt.NewMatmulDesc(cublaslt.Compute32F, cublaslt.R32F); err != nil {
		return nil, fmt.Errorf("create matmul desc: %w", err)
	}
	op := cublaslt.CublasOpT
	pin.Pin(&op)
	if err := p.desc.SetAttribute(cublaslt.MatmulDescTransa, unsafe.Pointer(&op), uint(unsafe.Sizeof(op))); err != nil {
		return nil, fmt.Errorf("set transa: %w", err)
	}
	if p.a, err = cublaslt.NewMatrixLayout(in, uint64(k), uint64(m), int64(k)); err != nil {
		return nil, fmt.Errorf("create layout A: %w", err)
	}
	if p.b, err = cublaslt.NewMatrixLayout(in, uint64(k), uint64(n), int64(k)); err != nil {
		return nil, fmt.Errorf("create layout B: %w", err)
	}
	if p.d, err = cublaslt.NewMatrixLayout(cublaslt.R16BF, uint64(m), uint64(n), int64(m)); err != nil {
		return nil, fmt.Errorf("create layout D: %w", err)
	}

	pref, err := cublaslt.NewMatmulPreference()
	if err != nil {
		return nil, fmt.Errorf("create matmul preference: %w", err)
	}
	defer pref.Close()
	wsBytes := uint64(ws.Len())
	pin.Pin(&wsBytes)
	if err := pref.SetAttribute(cublaslt.MatmulPrefMaxWorkspaceBytes, unsafe.Pointer(&wsBytes), uint(unsafe.Sizeof(wsBytes))); err != nil {
		return nil, fmt.Errorf("set max workspace: %w", err)
	}
	cands, err := cublasltx.Heuristic(h, p.desc, p.a, p.b, p.d, p.d, pref, 1)
	if errors.Is(err, cublaslt.ErrNotSupported) {
		return nil, fmt.Errorf("%w: %w", ErrUnsupported, err)
	}
	if err != nil {
		return nil, err
	}
	if len(cands) == 0 || cands[0].State != cublaslt.Success {
		return nil, fmt.Errorf("%w: cublaslt heuristic found no algorithm", ErrUnsupported)
	}
	p.algo = cands[0].Algo
	p.info = fmt.Sprintf("heuristic first of 1, waves %.3g, workspace %d", cands[0].WavesCount, cands[0].WorkspaceSize)
	if c, err := cublasltx.AlgoConfigOf(&p.algo); err == nil {
		p.info = fmt.Sprintf("id %d tile %d stages %d splitk %d reduction %d custom %d; %s",
			c.ID, c.Tile, c.Stages, c.SplitK, c.ReductionScheme, c.CustomOption, p.info)
	}
	return p, nil
}

func (p *plan) matmul(s *cuda.Stream, a, b, d driver.DevicePtr) error {
	return s.WithHandle(func(raw driver.Stream) error {
		err := p.h.Matmul(p.desc,
			cublaslt.Float32Scalar(1), a, p.a, b, p.b,
			cublaslt.Float32Scalar(0), d, p.d, d, p.d,
			&p.algo, p.ws.Ptr(), uint(p.ws.Len()), raw)
		if err != nil {
			return fmt.Errorf("cublaslt matmul: %w", err)
		}
		return nil
	})
}

func (p *plan) close() error {
	var errs []error
	for _, l := range []cublaslt.MatrixLayout{p.a, p.b, p.d} {
		if l != 0 {
			if err := l.Close(); err != nil {
				errs = append(errs, fmt.Errorf("destroy layout: %w", err))
			}
		}
	}
	if p.desc != 0 {
		if err := p.desc.Close(); err != nil {
			errs = append(errs, fmt.Errorf("destroy matmul desc: %w", err))
		}
	}
	*p = plan{}
	return errors.Join(errs...)
}
