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
// timing, on [gateInputs].
const gateM, gateN, gateK = 64, 64, 64

// timedULPs is the tolerance of the check of the timed product, in BF16
// units in the last place. Its inputs are [pattern] integers, so every
// partial sum is an integer of magnitude at most 4K, exact in an FP32
// accumulator, and BF16 rounding of the exact sum is off by at most half a
// unit. The second half unit admits an accumulator narrower than FP32, as
// FP8 tensor-core accumulation can be. NVFP4 block scales are all 1.0, so
// they leave every product unchanged. A wrong row, stride, operand or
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
	if need := map[string]int{FP8: 89, NVFP4: 100}[cfg.Precision]; need > 0 {
		major, minor, err := dev.ComputeCapability()
		if err != nil {
			return Result{}, fmt.Errorf("compute capability: %w", err)
		}
		if major*10+minor < need {
			return Result{}, fmt.Errorf("%w: %s needs sm_%d or later, device is sm_%d%d", ErrUnsupported, cfg.Precision, need, major, minor)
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

	// The gates: small products checked exactly before anything is timed.
	g := gate{h: h, ws: ws, stream: stream, upload: upload, sync: sync, precision: cfg.Precision}
	ga, gb := gateInputs(gateM, gateN, gateK)
	if err := g.check(ga, gb, gateM, gateN, gateK, unitScale, unitScale, kTilesFastest); err != nil {
		return Result{}, fmt.Errorf("gate %dx%dx%d: %w", gateM, gateN, gateK, err)
	}
	if cfg.Precision == NVFP4 {
		if err := g.scaleLayout(); err != nil {
			return Result{}, fmt.Errorf("scale gate %dx%dx%d: %w", scaleGateM, scaleGateN, scaleGateK, err)
		}
	}

	type slot struct{ a, b operand }
	ring := make([]slot, cfg.Ring)
	for i := range ring {
		a, b := ringInputs(cfg, i)
		var err error
		if ring[i].a, err = uploadOperand(upload, cfg.Precision, a, cfg.M, cfg.K, unitScale, kTilesFastest); err != nil {
			return Result{}, fmt.Errorf("ring slot %d A: %w", i, err)
		}
		if ring[i].b, err = uploadOperand(upload, cfg.Precision, b, cfg.N, cfg.K, unitScale, kTilesFastest); err != nil {
			return Result{}, fmt.Errorf("ring slot %d B: %w", i, err)
		}
	}
	p, err := newPlan(h, ws, cfg.Precision, cfg.M, cfg.N, cfg.K, ring[0].a, ring[0].b)
	if err != nil {
		return Result{}, err
	}
	defer func() { err = errors.Join(err, p.close()) }()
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
	return pattern(cfg.K*cfg.M, s, 2), pattern(cfg.K*cfg.N, s+1, 2)
}

// An operand is an input matrix on the device and, for NVFP4, its block
// scales.
type operand struct{ data, scale driver.DevicePtr }

// uploadOperand encodes xs, a rows by k operand stored k-major, and
// uploads it. For NVFP4 it also uploads the block scales s, laid out in
// order; other precisions ignore s.
func uploadOperand(upload func([]byte) (cuda.Slice[byte], error), precision string, xs []float32, rows, k int, s scaleFunc, order tileOrder) (operand, error) {
	data, err := encode(precision, xs)
	if err != nil {
		return operand{}, err
	}
	d, err := upload(data)
	if err != nil {
		return operand{}, err
	}
	op := operand{data: d.Ptr()}
	if precision == NVFP4 {
		scales, err := encodeScales(rows, k, s, order)
		if err != nil {
			return operand{}, err
		}
		sd, err := upload(scales)
		if err != nil {
			return operand{}, err
		}
		op.scale = sd.Ptr()
	}
	return op, nil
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

// A gate runs small products and checks them exactly.
type gate struct {
	h         cublaslt.Handle
	ws        cuda.Slice[byte]
	stream    *cuda.Stream
	upload    func([]byte) (cuda.Slice[byte], error)
	sync      func() error
	precision string
}

// check runs D = op(A)*B with A k by m and B k by n, block scales sa and
// sb laid out in order (NVFP4 only), and compares D exactly with the
// reference.
func (g gate) check(a, b []float32, m, n, k int, sa, sb scaleFunc, order tileOrder) (err error) {
	da, err := uploadOperand(g.upload, g.precision, a, m, k, sa, order)
	if err != nil {
		return fmt.Errorf("A: %w", err)
	}
	db, err := uploadOperand(g.upload, g.precision, b, n, k, sb, order)
	if err != nil {
		return fmt.Errorf("B: %w", err)
	}
	dd, err := g.upload(sentinel(2 * m * n))
	if err != nil {
		return err
	}
	p, err := newPlan(g.h, g.ws, g.precision, m, n, k, da, db)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, p.close()) }()
	if err := p.matmul(g.stream, da, db, dd.Ptr()); err != nil {
		return err
	}
	if err := g.sync(); err != nil {
		return err
	}
	out := make([]byte, 2*m*n)
	if err := dd.CopyToHost(out); err != nil {
		return fmt.Errorf("copy product to host: %w", err)
	}
	if g.precision != NVFP4 {
		sa, sb = unitScale, unitScale
	}
	return compare(decodeBF16s(out), refGEMMScaled(a, b, m, n, k, sa, sb), 0)
}

// scaleLayout checks the NVFP4 block scale layout on [scaleGateInputs]
// with scales that differ by row, block and tile. If the documented
// layout fails, it also tries the other tile order, so that the error says
// which order the device matched, but it fails either way.
func (g gate) scaleLayout() error {
	a, b := scaleGateInputs(scaleGateM, scaleGateN, scaleGateK)
	sa, sb := gateScale(1), gateScale(2)
	check := func(order tileOrder) error {
		return g.check(a, b, scaleGateM, scaleGateN, scaleGateK, sa, sb, order)
	}
	err := check(kTilesFastest)
	if err == nil || errors.Is(err, ErrUnsupported) {
		return err
	}
	if alt := check(rowTilesFastest); alt != nil {
		return fmt.Errorf("%v: %w; %v: %v; neither order matched", kTilesFastest, err, rowTilesFastest, alt)
	}
	return fmt.Errorf("%v: %w; %v matched", kTilesFastest, err, rowTilesFastest)
}

// method describes the measurement of cfg with library lib.
func method(cfg Config, lib string) string {
	in := map[string]string{
		BF16:  "BF16",
		FP8:   "FP8 E4M3 (no scale pointers, scale 1)",
		NVFP4: "NVFP4 (E2M1, VEC16 UE4M3 block scales all 1.0, one scale buffer per ring slot)",
	}[cfg.Precision]
	ringMiB := cfg.Ring * cfg.inputBytes() >> 20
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
	precision string
	m, n      int
	h         cublaslt.Handle
	ws        cuda.Slice[byte]
	desc      cublaslt.MatmulDesc
	a, b, d   cublaslt.MatrixLayout
	algo      cublaslt.MatmulAlgo
	info      string
}

// newPlan describes D = A^T*B with A K by M, B K by N and D M by N, all
// column-major, and asks the heuristic for an algorithm. For NVFP4 the
// descriptor points at the block scales of a and b before the heuristic
// runs, so the heuristic sees a complete setup.
func newPlan(h cublaslt.Handle, ws cuda.Slice[byte], precision string, m, n, k int, a, b operand) (_ *plan, err error) {
	in := map[string]cublaslt.DataType{BF16: cublaslt.R16BF, FP8: cublaslt.R8F_E4M3, NVFP4: cublaslt.R4F_E2M1}[precision]
	p := &plan{precision: precision, m: m, n: n, h: h, ws: ws}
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
	if precision == NVFP4 {
		mode := cublaslt.MatmulMatrixScaleVec16Ue4m3
		pin.Pin(&mode)
		for _, attr := range []cublaslt.MatmulDescAttributes{cublaslt.MatmulDescAScaleMode, cublaslt.MatmulDescBScaleMode} {
			if err := p.desc.SetAttribute(attr, unsafe.Pointer(&mode), uint(unsafe.Sizeof(mode))); err != nil {
				return nil, fmt.Errorf("%w: set %v: %w", ErrUnsupported, attr, err)
			}
		}
		if err := p.setScales(a, b); err != nil {
			return nil, err
		}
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
	if len(cands) == 0 {
		return nil, fmt.Errorf("%w: cublaslt heuristic found no algorithm", ErrUnsupported)
	}
	if st := cands[0].State; st != cublaslt.Success {
		return nil, fmt.Errorf("%w: cublaslt heuristic algorithm state: %w", ErrUnsupported, st)
	}
	p.algo = cands[0].Algo
	p.info = fmt.Sprintf("heuristic first of 1, waves %.3g, workspace %d", cands[0].WavesCount, cands[0].WorkspaceSize)
	if c, err := cublasltx.AlgoConfigOf(&p.algo); err == nil {
		p.info = fmt.Sprintf("id %d tile %d stages %d splitk %d reduction %d custom %d; %s",
			c.ID, c.Tile, c.Stages, c.SplitK, c.ReductionScheme, c.CustomOption, p.info)
	}
	return p, nil
}

// matmul enqueues D = A^T*B on s. For NVFP4 it first points the
// descriptor at the block scales of a and b.
func (p *plan) matmul(s *cuda.Stream, a, b operand, d driver.DevicePtr) error {
	if p.precision == NVFP4 {
		if err := p.setScales(a, b); err != nil {
			return err
		}
	}
	return s.WithHandle(func(raw driver.Stream) error {
		err := p.h.Matmul(p.desc,
			cublaslt.Float32Scalar(1), a.data, p.a, b.data, p.b,
			cublaslt.Float32Scalar(0), d, p.d, d, p.d,
			&p.algo, p.ws.Ptr(), uint(p.ws.Len()), raw)
		if err != nil {
			return fmt.Errorf("cublaslt matmul: %w", err)
		}
		return nil
	})
}

// setScales points the descriptor at the block scales of a and b.
func (p *plan) setScales(a, b operand) error {
	var pin runtime.Pinner
	defer pin.Unpin()
	for _, sc := range []struct {
		attr cublaslt.MatmulDescAttributes
		ptr  driver.DevicePtr
	}{{cublaslt.MatmulDescAScalePointer, a.scale}, {cublaslt.MatmulDescBScalePointer, b.scale}} {
		ptr := sc.ptr
		pin.Pin(&ptr)
		if err := p.desc.SetAttribute(sc.attr, unsafe.Pointer(&ptr), uint(unsafe.Sizeof(ptr))); err != nil {
			return fmt.Errorf("set %v: %w", sc.attr, err)
		}
	}
	return nil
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
