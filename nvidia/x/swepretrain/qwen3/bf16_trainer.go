package qwen3

import (
	"context"
	"errors"
	"fmt"
	"math"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/cublas"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/graph"
)

// DefaultMaxVRAMBytes is the hard per-trainer GPU allocation ceiling (36 GiB)
// enforced before cuda.Alloc calls to prevent unified-memory thrashing on GB10.
const DefaultMaxVRAMBytes int64 = 36 << 30

// BF16Trainer executes Qwen3 forward, backward, and MuonH/AdamH/Adam
// optimization on a CUDA GPU using BF16 Tensor Core GEMMs (FP32 accumulation),
// tiled FlashAttention-2 varlen kernels (hd=64), chunked FP32 cross-entropy,
// and FP32 master weights and optimizer state.
type BF16Trainer struct {
	dev        *cuda.Device
	stream     *cuda.Stream
	greenParts *graph.Partitions
	blas       cublas.Handle
	fp8Eng     *FP8LinearEngine
	mod        *cuda.Module
	fn         map[string]*cuda.Kernel

	cfg Config
	opt OptimizerConfig
	mut Mutation

	specs []TensorSpec

	// GPU allocation accounting and hard memory guard.
	maxVRAMBytes   int64
	allocatedBytes int64

	// Persistent GPU buffers: FP32 master weights, grads, optimizer state,
	// plus BF16 shadow weights cast once per optimizer step.
	params     map[string]cuda.Slice[float32]
	paramsBF16 map[string]cuda.Slice[uint16]
	grads      map[string]cuda.Slice[float32]
	muonBuf    map[string]cuda.Slice[float32]
	headMu     cuda.Slice[float32]
	headNu     cuda.Slice[float32]
	adamM      map[string]cuda.Slice[float32]
	adamV      map[string]cuda.Slice[float32]
	scalarD    cuda.Slice[float64] // 3-element device scalar scratch (loss, p_sq, u_sq/np_sq)

	// Pre-allocated optimizer scratch (zero per-step allocations).
	optUpd   cuda.Slice[float32]
	optX     cuda.Slice[float32]
	optPwork cuda.Slice[float32]
	optA     cuda.Slice[float32]
	optAA    cuda.Slice[float32]
	optBmat  cuda.Slice[float32]
	optBX    cuda.Slice[float32]
	optHeadU cuda.Slice[float32]

	// RoPE tables on GPU (FP32).
	ropeCos cuda.Slice[float32]
	ropeSin cuda.Slice[float32]
	ropeLen int

	// Cached microbatch scratch buffers sized for (allocMB, allocT).
	allocMB  int
	allocT   int
	scratch  *bf16Scratch
	evalBufs *bf16EvalBufs

	// Reusable host staging buffers for microbatch metadata.
	hostTgt      []int32
	hostDocStart []int32
	hostDocEnd   []int32
	hostTileQ    []int32
	hostTileQDS  []int32
	hostTileQDE  []int32

	// Optional CUDA event phase profiler (zero overhead when disabled).
	profRec     *profRecorder
	lastProfile StepProfile

	step   int
	closed bool
}

// SetProfile enables or disables per-phase CUDA event profiling inside StepAccum.
func (t *BF16Trainer) SetProfile(enabled bool) {
	if enabled && t.profRec == nil {
		t.profRec = newProfRecorder(t.dev)
	} else if !enabled && t.profRec != nil {
		t.profRec.close()
		t.profRec = nil
	}
}

// LastProfile returns the phase breakdown from the most recent profiled step.
func (t *BF16Trainer) LastProfile() StepProfile { return t.lastProfile }

type bf16LayerActs struct {
	xIn     cuda.Slice[uint16]
	h1      cuda.Slice[uint16]
	h1Rstd  cuda.Slice[float32]
	qRaw    cuda.Slice[uint16]
	kRaw    cuda.Slice[uint16]
	v       cuda.Slice[uint16]
	qRstd   cuda.Slice[float32]
	kRstd   cuda.Slice[float32]
	qRot    cuda.Slice[uint16]
	kRot    cuda.Slice[uint16]
	attnOut cuda.Slice[uint16]
	attnLSE cuda.Slice[float32]
	a       cuda.Slice[uint16]
	aRstd   cuda.Slice[float32]
	x1      cuda.Slice[uint16]
	h2      cuda.Slice[uint16]
	h2Rstd  cuda.Slice[float32]
	gate    cuda.Slice[uint16]
	up      cuda.Slice[uint16]
	act     cuda.Slice[uint16]
	m       cuda.Slice[uint16]
	mRstd   cuda.Slice[float32]
}

type bf16Scratch struct {
	ids        cuda.Slice[int32]
	tgt        cuda.Slice[int32]
	wMask      cuda.Slice[float32]
	docStart   cuda.Slice[int32]
	docEnd     cuda.Slice[int32]
	tileQStart cuda.Slice[int32]
	tileQDocS  cuda.Slice[int32]
	tileQDocE  cuda.Slice[int32]
	numQTiles  int

	layers     []bf16LayerActs
	xFinal     cuda.Slice[uint16]
	hFinal     cuda.Slice[uint16]
	finalRstd  cuda.Slice[float32]
	cceLSE     cuda.Slice[float32]
	logitsBF16 cuda.Slice[uint16]
	gh         cuda.Slice[uint16]

	// Backward temporaries (reused across layers).
	dx         cuda.Slice[uint16]
	dxNext     cuda.Slice[uint16]
	dm         cuda.Slice[uint16]
	dact       cuda.Slice[uint16]
	dgate      cuda.Slice[uint16]
	dup        cuda.Slice[uint16]
	dh2        cuda.Slice[uint16]
	da         cuda.Slice[uint16]
	dAttnOut   cuda.Slice[uint16]
	attnD      cuda.Slice[float32]
	dqAccumF32 cuda.Slice[float32]
	dqRot      cuda.Slice[uint16]
	dkRot      cuda.Slice[uint16]
	dv         cuda.Slice[uint16]
	dqRaw      cuda.Slice[uint16]
	dkRaw      cuda.Slice[uint16]
	dh1        cuda.Slice[uint16]
}

// NewBF16Trainer compiles the BF16 + FlashAttention-2 CUDA kernels for dev,
// initializes cuBLAS, uploads FP32 master weights w, and casts BF16 shadow
// weights. The CUDA attention kernels support head dimensions up to 256.
func NewBF16Trainer(dev *cuda.Device, cfg Config, opt OptimizerConfig, w *Weights, mut Mutation) (*BF16Trainer, error) {
	if dev == nil {
		return nil, errors.New("qwen3: nil cuda device")
	}
	if err := cfg.validateCUDA(); err != nil {
		return nil, err
	}
	if w == nil || w.Config != cfg {
		return nil, errors.New("qwen3: nil or mismatched weights")
	}
	if opt.NSSteps <= 0 {
		opt.NSSteps = 5
	}
	if opt.CEChunk <= 0 {
		opt.CEChunk = 4096
	}

	stream, greenParts, err := openStreamForSMLimit(dev, opt.SMLimit)
	if err != nil {
		return nil, fmt.Errorf("qwen3: new stream: %w", err)
	}
	closeStreamAndGreen := func() {
		_ = stream.Close()
		if greenParts != nil {
			_ = greenParts.Close()
		}
	}

	var blas cublas.Handle
	if err := dev.WithContext(func() error {
		var cerr error
		blas, cerr = cublas.Create()
		if cerr != nil {
			return cerr
		}
		if cerr := blas.SetStream(stream.Raw()); cerr != nil {
			_ = blas.Close()
			return cerr
		}
		if cerr := blas.SetMathMode(cublas.DefaultMath); cerr != nil {
			_ = blas.Close()
			return cerr
		}
		return nil
	}); err != nil {
		closeStreamAndGreen()
		return nil, fmt.Errorf("qwen3: init cublas: %w", err)
	}

	major, minor, err := dev.ComputeCapability()
	if err != nil {
		_ = blas.Close()
		closeStreamAndGreen()
		return nil, fmt.Errorf("qwen3: compute capability: %w", err)
	}
	src := bf16KernelSource + "\n" + bf16FlashAttnKernelSource + "\n" + bf16CCEKernelSource + "\n" + bf16EvalKernelSource
	cm, err := nvrtc.Compile(
		src,
		nvrtc.WithPhysicalArch(major, minor),
		nvrtc.WithNoToolkitIncludes(),
	)
	if err != nil {
		_ = blas.Close()
		closeStreamAndGreen()
		return nil, fmt.Errorf("qwen3: bf16 nvrtc compile: %w", err)
	}
	mod, err := cm.LoadModule(dev)
	if err != nil {
		_ = blas.Close()
		closeStreamAndGreen()
		return nil, fmt.Errorf("qwen3: load bf16 module: %w", err)
	}
	fns := make(map[string]*cuda.Kernel, len(bf16KernelNames))
	for _, name := range bf16KernelNames {
		k, ferr := mod.Function(name)
		if ferr != nil {
			_ = mod.Close()
			_ = blas.Close()
			closeStreamAndGreen()
			return nil, fmt.Errorf("qwen3: bf16 function %s: %w", name, ferr)
		}
		fns[name] = k
	}
	for _, cceName := range []string{"qwen3_bf16_cce_fwd_lse_dh", "qwen3_bf16_cce_bwd_dw"} {
		if err := fns[cceName].SetAttribute(driver.FuncAttributeMaxDynamicSharedSizeBytes, 98304); err != nil {
			_ = mod.Close()
			_ = blas.Close()
			closeStreamAndGreen()
			return nil, fmt.Errorf("qwen3: %s set max dynamic smem: %w", cceName, err)
		}
	}
	if err := fns["qwen3_bf16_cce_fwd_bits"].SetAttribute(driver.FuncAttributeMaxDynamicSharedSizeBytes, bf16EvalCCESmemBytes); err != nil {
		_ = mod.Close()
		_ = blas.Close()
		closeStreamAndGreen()
		return nil, fmt.Errorf("qwen3: qwen3_bf16_cce_fwd_bits set max dynamic smem: %w", err)
	}
	if err := fns["qwen3_fa2_bf16_hd64_bwd_fused_v2"].SetAttribute(driver.FuncAttributeMaxDynamicSharedSizeBytes, 66560); err != nil {
		_ = mod.Close()
		_ = blas.Close()
		closeStreamAndGreen()
		return nil, fmt.Errorf("qwen3: qwen3_fa2_bf16_hd64_bwd_fused_v2 set max dynamic smem: %w", err)
	}

	var fp8Eng *FP8LinearEngine
	if opt.LinearPrecision != "" && opt.LinearPrecision != PrecisionBF16 {
		if _, perr := ParseLinearPrecision(string(opt.LinearPrecision)); perr != nil {
			_ = mod.Close()
			_ = blas.Close()
			closeStreamAndGreen()
			return nil, perr
		}
		var ferr error
		fp8Eng, ferr = NewFP8LinearEngine(dev, stream)
		if ferr != nil {
			_ = mod.Close()
			_ = blas.Close()
			closeStreamAndGreen()
			return nil, fmt.Errorf("qwen3: init fp8/nvfp4 engine: %w", ferr)
		}
	}

	t := &BF16Trainer{
		dev:          dev,
		stream:       stream,
		greenParts:   greenParts,
		blas:         blas,
		fp8Eng:       fp8Eng,
		mod:          mod,
		fn:           fns,
		cfg:          cfg,
		opt:          opt,
		mut:          mut,
		specs:        TensorSpecs(cfg),
		maxVRAMBytes: DefaultMaxVRAMBytes,
		params:       make(map[string]cuda.Slice[float32]),
		paramsBF16:   make(map[string]cuda.Slice[uint16]),
		grads:        make(map[string]cuda.Slice[float32]),
		muonBuf:      make(map[string]cuda.Slice[float32]),
		adamM:        make(map[string]cuda.Slice[float32]),
		adamV:        make(map[string]cuda.Slice[float32]),
	}
	cleanupOnErr := func() { _ = t.Close() }

	t.scalarD, err = cuda.Alloc[float64](dev, 3)
	if err != nil {
		cleanupOnErr()
		return nil, fmt.Errorf("qwen3: alloc scalar: %w", err)
	}
	t.allocatedBytes += 3 * 8

	maxMuonNumel := 1
	maxMuonMinDim := 1
	for _, s := range t.specs {
		n := s.Numel()
		p, err := cuda.Alloc[float32](dev, n)
		if err != nil {
			cleanupOnErr()
			return nil, fmt.Errorf("qwen3: alloc param %s: %w", s.Name, err)
		}
		t.allocatedBytes += int64(n) * 4
		hostP, _ := w.Tensor(s.Name)
		if err := p.CopyFromHost(hostP); err != nil {
			_ = p.Close()
			cleanupOnErr()
			return nil, fmt.Errorf("qwen3: upload param %s: %w", s.Name, err)
		}
		t.params[s.Name] = p

		// Allocate BF16 shadow weights for all 2D weight matrices (embed, projections, lm_head).
		if s.NDim == 2 {
			p16, err := cuda.Alloc[uint16](dev, n)
			if err != nil {
				cleanupOnErr()
				return nil, fmt.Errorf("qwen3: alloc bf16 param %s: %w", s.Name, err)
			}
			t.allocatedBytes += int64(n) * 2
			t.paramsBF16[s.Name] = p16
		}

		g, err := cuda.Alloc[float32](dev, n)
		if err != nil {
			cleanupOnErr()
			return nil, fmt.Errorf("qwen3: alloc grad %s: %w", s.Name, err)
		}
		t.allocatedBytes += int64(n) * 4
		t.grads[s.Name] = g

		switch s.Group {
		case GroupMuon:
			if n > maxMuonNumel {
				maxMuonNumel = n
			}
			md := min(s.Rows, s.Cols)
			if md > maxMuonMinDim {
				maxMuonMinDim = md
			}
			b, err := allocZeroF32(dev, stream, n)
			if err != nil {
				cleanupOnErr()
				return nil, fmt.Errorf("qwen3: alloc muon buf %s: %w", s.Name, err)
			}
			t.allocatedBytes += int64(n) * 4
			t.muonBuf[s.Name] = b
		case GroupHead:
			t.headMu, err = allocZeroF32(dev, stream, n)
			if err != nil {
				cleanupOnErr()
				return nil, fmt.Errorf("qwen3: alloc headMu: %w", err)
			}
			t.headNu, err = allocZeroF32(dev, stream, n)
			if err != nil {
				cleanupOnErr()
				return nil, fmt.Errorf("qwen3: alloc headNu: %w", err)
			}
			t.optHeadU, err = cuda.Alloc[float32](dev, n)
			if err != nil {
				cleanupOnErr()
				return nil, fmt.Errorf("qwen3: alloc optHeadU: %w", err)
			}
			t.allocatedBytes += int64(n) * 4 * 3
		case GroupAdam:
			m, err := allocZeroF32(dev, stream, n)
			if err != nil {
				cleanupOnErr()
				return nil, fmt.Errorf("qwen3: alloc adamM %s: %w", s.Name, err)
			}
			v, err := allocZeroF32(dev, stream, n)
			if err != nil {
				_ = m.Close()
				cleanupOnErr()
				return nil, fmt.Errorf("qwen3: alloc adamV %s: %w", s.Name, err)
			}
			t.allocatedBytes += int64(n) * 4 * 2
			t.adamM[s.Name] = m
			t.adamV[s.Name] = v
		}
	}

	// Pre-allocate MuonH Newton-Schulz scratch.
	allocOpt := func(n int) (cuda.Slice[float32], error) {
		if err := t.checkVRAMBudget(int64(n) * 4); err != nil {
			return cuda.Slice[float32]{}, err
		}
		s, err := cuda.Alloc[float32](dev, n)
		if err == nil {
			t.allocatedBytes += int64(n) * 4
		}
		return s, err
	}
	if t.optUpd, err = allocOpt(maxMuonNumel); err != nil {
		cleanupOnErr()
		return nil, err
	}
	if t.optX, err = allocOpt(maxMuonNumel); err != nil {
		cleanupOnErr()
		return nil, err
	}
	if t.optPwork, err = allocOpt(maxMuonNumel); err != nil {
		cleanupOnErr()
		return nil, err
	}
	if t.optA, err = allocOpt(maxMuonMinDim * maxMuonMinDim); err != nil {
		cleanupOnErr()
		return nil, err
	}
	if t.optAA, err = allocOpt(maxMuonMinDim * maxMuonMinDim); err != nil {
		cleanupOnErr()
		return nil, err
	}
	if t.optBmat, err = allocOpt(maxMuonMinDim * maxMuonMinDim); err != nil {
		cleanupOnErr()
		return nil, err
	}
	if t.optBX, err = allocOpt(maxMuonNumel); err != nil {
		cleanupOnErr()
		return nil, err
	}

	if err := t.syncParamsToBF16(); err != nil {
		cleanupOnErr()
		return nil, fmt.Errorf("qwen3: initial bf16 cast: %w", err)
	}
	if err := t.stream.Synchronize(context.Background()); err != nil {
		cleanupOnErr()
		return nil, fmt.Errorf("qwen3: init sync: %w", err)
	}
	return t, nil
}

// Close releases all GPU resources owned by t.
func (t *BF16Trainer) Close() error {
	if t.closed {
		return nil
	}
	t.closed = true
	var errs []error
	closeF32 := func(s cuda.Slice[float32]) {
		if s.Len() > 0 {
			if err := s.Close(); err != nil {
				errs = append(errs, err)
			}
		}
	}
	closeU16 := func(s cuda.Slice[uint16]) {
		if s.Len() > 0 {
			if err := s.Close(); err != nil {
				errs = append(errs, err)
			}
		}
	}
	closeI32 := func(s cuda.Slice[int32]) {
		if s.Len() > 0 {
			if err := s.Close(); err != nil {
				errs = append(errs, err)
			}
		}
	}
	if t.profRec != nil {
		t.profRec.close()
		t.profRec = nil
	}
	t.freeEvalBufs()
	t.freeScratch(closeF32, closeU16, closeI32)
	closeF32(t.ropeCos)
	closeF32(t.ropeSin)
	closeF32(t.headMu)
	closeF32(t.headNu)
	closeF32(t.optUpd)
	closeF32(t.optX)
	closeF32(t.optPwork)
	closeF32(t.optA)
	closeF32(t.optAA)
	closeF32(t.optBmat)
	closeF32(t.optBX)
	closeF32(t.optHeadU)
	if t.scalarD.Len() > 0 {
		if err := t.scalarD.Close(); err != nil {
			errs = append(errs, err)
		}
	}
	for _, s := range t.params {
		closeF32(s)
	}
	for _, s := range t.paramsBF16 {
		closeU16(s)
	}
	for _, s := range t.grads {
		closeF32(s)
	}
	for _, s := range t.muonBuf {
		closeF32(s)
	}
	for _, s := range t.adamM {
		closeF32(s)
	}
	for _, s := range t.adamV {
		closeF32(s)
	}
	if t.fp8Eng != nil {
		if err := t.fp8Eng.Close(); err != nil {
			errs = append(errs, err)
		}
		t.fp8Eng = nil
	}
	if t.mod != nil {
		if err := t.mod.Close(); err != nil {
			errs = append(errs, err)
		}
	}
	if t.blas != 0 {
		if err := t.blas.Close(); err != nil {
			errs = append(errs, err)
		}
	}
	if t.stream != nil {
		if err := t.stream.Close(); err != nil {
			errs = append(errs, err)
		}
	}
	if t.greenParts != nil {
		if err := t.greenParts.Close(); err != nil {
			errs = append(errs, err)
		}
		t.greenParts = nil
	}
	return errors.Join(errs...)
}

func (t *BF16Trainer) freeScratch(closeF32 func(cuda.Slice[float32]), closeU16 func(cuda.Slice[uint16]), closeI32 func(cuda.Slice[int32])) {
	if t.scratch == nil {
		return
	}
	sc := t.scratch
	closeI32(sc.ids)
	closeI32(sc.tgt)
	closeF32(sc.wMask)
	closeI32(sc.docStart)
	closeI32(sc.docEnd)
	closeI32(sc.tileQStart)
	closeI32(sc.tileQDocS)
	closeI32(sc.tileQDocE)
	for _, la := range sc.layers {
		closeU16(la.xIn)
		closeU16(la.h1)
		closeF32(la.h1Rstd)
		closeU16(la.qRaw)
		closeU16(la.kRaw)
		closeU16(la.v)
		closeF32(la.qRstd)
		closeF32(la.kRstd)
		closeU16(la.qRot)
		closeU16(la.kRot)
		closeU16(la.attnOut)
		closeF32(la.attnLSE)
		closeU16(la.a)
		closeF32(la.aRstd)
		closeU16(la.x1)
		closeU16(la.h2)
		closeF32(la.h2Rstd)
		closeU16(la.gate)
		closeU16(la.up)
		closeU16(la.act)
		closeU16(la.m)
		closeF32(la.mRstd)
	}
	closeU16(sc.xFinal)
	closeU16(sc.hFinal)
	closeF32(sc.finalRstd)
	closeF32(sc.cceLSE)
	closeU16(sc.logitsBF16)
	closeU16(sc.gh)
	closeU16(sc.dx)
	closeU16(sc.dxNext)
	closeU16(sc.dm)
	closeU16(sc.dact)
	closeU16(sc.dgate)
	closeU16(sc.dup)
	closeU16(sc.dh2)
	closeU16(sc.da)
	closeU16(sc.dAttnOut)
	closeF32(sc.attnD)
	closeF32(sc.dqAccumF32)
	closeU16(sc.dqRot)
	closeU16(sc.dkRot)
	closeU16(sc.dv)
	closeU16(sc.dqRaw)
	closeU16(sc.dkRaw)
	closeU16(sc.dh1)
	t.scratch = nil
	t.allocMB = 0
	t.allocT = 0
}

func (t *BF16Trainer) ensureRoPE(T int) error {
	if t.ropeLen >= T {
		return nil
	}
	if t.ropeCos.Len() > 0 {
		_ = t.ropeCos.Close()
		_ = t.ropeSin.Close()
	}
	cosH, sinH := RoPETables(T, t.cfg.HeadDim, t.cfg.RoPETheta)
	var err error
	t.ropeCos, err = cuda.Alloc[float32](t.dev, len(cosH))
	if err != nil {
		return err
	}
	if err := t.ropeCos.CopyFromHost(cosH); err != nil {
		return err
	}
	t.ropeSin, err = cuda.Alloc[float32](t.dev, len(sinH))
	if err != nil {
		return err
	}
	if err := t.ropeSin.CopyFromHost(sinH); err != nil {
		return err
	}
	t.ropeLen = T
	return nil
}

func (t *BF16Trainer) ensureScratch(mb, T int) error {
	if t.scratch != nil && t.allocMB == mb && t.allocT == T {
		return nil
	}
	t.freeScratch(
		func(s cuda.Slice[float32]) {
			if s.Len() > 0 {
				t.allocatedBytes -= int64(s.Len()) * 4
				_ = s.Close()
			}
		},
		func(s cuda.Slice[uint16]) {
			if s.Len() > 0 {
				t.allocatedBytes -= int64(s.Len()) * 2
				_ = s.Close()
			}
		},
		func(s cuda.Slice[int32]) {
			if s.Len() > 0 {
				t.allocatedBytes -= int64(s.Len()) * 4
				_ = s.Close()
			}
		},
	)
	N := mb * T
	D := t.cfg.Hidden
	I := t.cfg.Inter
	H := t.cfg.Heads
	KV := t.cfg.KVHeads
	hd := t.cfg.HeadDim
	qDim := H * hd
	kvDim := KV * hd
	V := t.cfg.Vocab
	chunk := t.opt.CEChunk
	if chunk > N {
		chunk = N
	}

	var err error
	allocF := func(n int) cuda.Slice[float32] {
		if err != nil {
			return cuda.Slice[float32]{}
		}
		if err = t.checkVRAMBudget(int64(n) * 4); err != nil {
			return cuda.Slice[float32]{}
		}
		var s cuda.Slice[float32]
		s, err = cuda.Alloc[float32](t.dev, n)
		if err == nil {
			t.allocatedBytes += int64(n) * 4
		}
		return s
	}
	allocU16 := func(n int) cuda.Slice[uint16] {
		if err != nil {
			return cuda.Slice[uint16]{}
		}
		if err = t.checkVRAMBudget(int64(n) * 2); err != nil {
			return cuda.Slice[uint16]{}
		}
		var s cuda.Slice[uint16]
		s, err = cuda.Alloc[uint16](t.dev, n)
		if err == nil {
			t.allocatedBytes += int64(n) * 2
		}
		return s
	}
	allocI := func(n int) cuda.Slice[int32] {
		if err != nil {
			return cuda.Slice[int32]{}
		}
		if err = t.checkVRAMBudget(int64(n) * 4); err != nil {
			return cuda.Slice[int32]{}
		}
		var s cuda.Slice[int32]
		s, err = cuda.Alloc[int32](t.dev, n)
		if err == nil {
			t.allocatedBytes += int64(n) * 4
		}
		return s
	}

	sc := &bf16Scratch{
		ids:        allocI(N),
		tgt:        allocI(N),
		wMask:      allocF(N),
		docStart:   allocI(N),
		docEnd:     allocI(N),
		tileQStart: allocI(N),
		tileQDocS:  allocI(N),
		tileQDocE:  allocI(N),
		layers:     make([]bf16LayerActs, t.cfg.Layers),
		xFinal:     allocU16(N * D),
		hFinal:     allocU16(N * D),
		finalRstd:  allocF(N),
		cceLSE:     allocF(N),
		logitsBF16: allocU16(chunk * V),
		gh:         allocU16(N * D),
		dx:         allocU16(N * D),
		dxNext:     allocU16(N * D),
		dm:         allocU16(N * D),
		dact:       allocU16(N * I),
		dgate:      allocU16(N * I),
		dup:        allocU16(N * I),
		dh2:        allocU16(N * D),
		da:         allocU16(N * D),
		dAttnOut:   allocU16(N * qDim),
		attnD:      allocF(N * H),
		dqAccumF32: allocF(N * qDim),
		dqRot:      allocU16(N * qDim),
		dkRot:      allocU16(N * kvDim),
		dv:         allocU16(N * kvDim),
		dqRaw:      allocU16(N * qDim),
		dkRaw:      allocU16(N * kvDim),
		dh1:        allocU16(N * D),
	}
	for l := 0; l < t.cfg.Layers; l++ {
		sc.layers[l] = bf16LayerActs{
			xIn:     allocU16(N * D),
			h1:      allocU16(N * D),
			h1Rstd:  allocF(N),
			qRaw:    allocU16(N * qDim),
			kRaw:    allocU16(N * kvDim),
			v:       allocU16(N * kvDim),
			qRstd:   allocF(N * H),
			kRstd:   allocF(N * KV),
			qRot:    allocU16(N * qDim),
			kRot:    allocU16(N * kvDim),
			attnOut: allocU16(N * qDim),
			attnLSE: allocF(N * H),
			a:       allocU16(N * D),
			aRstd:   allocF(N),
			x1:      allocU16(N * D),
			h2:      allocU16(N * D),
			h2Rstd:  allocF(N),
			gate:    allocU16(N * I),
			up:      allocU16(N * I),
			act:     allocU16(N * I),
			m:       allocU16(N * D),
			mRstd:   allocF(N),
		}
	}
	t.scratch = sc
	t.allocMB = mb
	t.allocT = T
	if err != nil {
		t.freeScratch(
			func(s cuda.Slice[float32]) {
				if s.Len() > 0 {
					_ = s.Close()
				}
			},
			func(s cuda.Slice[uint16]) {
				if s.Len() > 0 {
					_ = s.Close()
				}
			},
			func(s cuda.Slice[int32]) {
				if s.Len() > 0 {
					_ = s.Close()
				}
			},
		)
		return fmt.Errorf("qwen3: alloc bf16 scratch: %w", err)
	}

	// Upload constant wMask once per (mb, T) shape.
	wMask := make([]float32, N)
	for b := 0; b < mb; b++ {
		base := b * T
		for pos := 0; pos < T-1; pos++ {
			wMask[base+pos] = 1.0
		}
		wMask[base+T-1] = 0.0
	}
	if err := sc.wMask.CopyFromHost(wMask); err != nil {
		return err
	}

	t.hostTgt = make([]int32, N)
	t.hostDocStart = make([]int32, N)
	t.hostDocEnd = make([]int32, N)
	t.hostTileQ = make([]int32, 0, N)
	t.hostTileQDS = make([]int32, 0, N)
	t.hostTileQDE = make([]int32, 0, N)
	return nil
}

// syncParamsToBF16 casts all 2D FP32 master weights to BF16 shadow weights.
func (t *BF16Trainer) syncParamsToBF16() error {
	t.invalidateEvalCache()
	for _, s := range t.specs {
		if s.NDim != 2 {
			continue
		}
		p32 := t.params[s.Name]
		p16 := t.paramsBF16[s.Name]
		n := p32.Len()
		n2 := (n + 1) / 2
		const block = 256
		grid := uint32((n2 + block - 1) / block)
		if err := t.launch1D("qwen3_f32_to_bf16", grid, block, p16.Ptr(), p32.Ptr(), int32(n)); err != nil {
			return err
		}
	}
	return nil
}

// AllocatedBytes returns the total GPU bytes currently allocated by t.
func (t *BF16Trainer) AllocatedBytes() int64 { return t.allocatedBytes }

func (t *BF16Trainer) checkVRAMBudget(addBytes int64) error {
	if t.maxVRAMBytes > 0 && t.allocatedBytes+addBytes > t.maxVRAMBytes {
		return fmt.Errorf("qwen3: GPU allocation %d MiB + %d MiB exceeds hard cap %d MiB",
			t.allocatedBytes>>20, addBytes>>20, t.maxVRAMBytes>>20)
	}
	return nil
}

// StepCount returns the number of optimizer steps completed so far.
func (t *BF16Trainer) StepCount() int { return t.step }

// SetStepCount sets the optimizer step counter (used when resuming from a checkpoint).
func (t *BF16Trainer) SetStepCount(step int) { t.step = step }

// SyncWeightsToHost downloads all current FP32 master weights from GPU.
func (t *BF16Trainer) SyncWeightsToHost() (*Weights, error) {
	if err := t.stream.Synchronize(context.Background()); err != nil {
		return nil, err
	}
	w, err := NewWeights(t.cfg)
	if err != nil {
		return nil, err
	}
	for _, s := range t.specs {
		dst, _ := w.Tensor(s.Name)
		if err := t.params[s.Name].CopyToHost(dst); err != nil {
			return nil, fmt.Errorf("qwen3: download %s: %w", s.Name, err)
		}
	}
	return w, nil
}

// OptimizerState holds host copies of all FP32 optimizer buffers for checkpointing.
type OptimizerState struct {
	Step    int
	MuonBuf map[string][]float32
	HeadMu  []float32
	HeadNu  []float32
	AdamM   map[string][]float32
	AdamV   map[string][]float32
}

// DownloadOptimizerState copies all FP32 optimizer state buffers to host.
func (t *BF16Trainer) DownloadOptimizerState() (*OptimizerState, error) {
	if err := t.stream.Synchronize(context.Background()); err != nil {
		return nil, err
	}
	st := &OptimizerState{
		Step:    t.step,
		MuonBuf: make(map[string][]float32, len(t.muonBuf)),
		AdamM:   make(map[string][]float32, len(t.adamM)),
		AdamV:   make(map[string][]float32, len(t.adamV)),
	}
	for name, s := range t.muonBuf {
		buf := make([]float32, s.Len())
		if err := s.CopyToHost(buf); err != nil {
			return nil, err
		}
		st.MuonBuf[name] = buf
	}
	st.HeadMu = make([]float32, t.headMu.Len())
	if err := t.headMu.CopyToHost(st.HeadMu); err != nil {
		return nil, err
	}
	st.HeadNu = make([]float32, t.headNu.Len())
	if err := t.headNu.CopyToHost(st.HeadNu); err != nil {
		return nil, err
	}
	for name, s := range t.adamM {
		buf := make([]float32, s.Len())
		if err := s.CopyToHost(buf); err != nil {
			return nil, err
		}
		st.AdamM[name] = buf
	}
	for name, s := range t.adamV {
		buf := make([]float32, s.Len())
		if err := s.CopyToHost(buf); err != nil {
			return nil, err
		}
		st.AdamV[name] = buf
	}
	return st, nil
}

// UploadOptimizerState restores FP32 optimizer state buffers from host.
func (t *BF16Trainer) UploadOptimizerState(st *OptimizerState) error {
	if st == nil {
		return errors.New("qwen3: nil optimizer state")
	}
	t.step = st.Step
	for name, s := range t.muonBuf {
		buf, ok := st.MuonBuf[name]
		if !ok || len(buf) != s.Len() {
			return fmt.Errorf("qwen3: missing or mismatched muonBuf %s", name)
		}
		if err := s.CopyFromHost(buf); err != nil {
			return err
		}
	}
	if len(st.HeadMu) != t.headMu.Len() || len(st.HeadNu) != t.headNu.Len() {
		return fmt.Errorf("qwen3: mismatched head optimizer state")
	}
	if err := t.headMu.CopyFromHost(st.HeadMu); err != nil {
		return err
	}
	if err := t.headNu.CopyFromHost(st.HeadNu); err != nil {
		return err
	}
	for name, s := range t.adamM {
		buf, ok := st.AdamM[name]
		if !ok || len(buf) != s.Len() {
			return fmt.Errorf("qwen3: missing or mismatched adamM %s", name)
		}
		if err := s.CopyFromHost(buf); err != nil {
			return err
		}
	}
	for name, s := range t.adamV {
		buf, ok := st.AdamV[name]
		if !ok || len(buf) != s.Len() {
			return fmt.Errorf("qwen3: missing or mismatched adamV %s", name)
		}
		if err := s.CopyFromHost(buf); err != nil {
			return err
		}
	}
	return t.stream.Synchronize(context.Background())
}

// Step executes one full forward + backward + optimizer step with microbatch = B.
func (t *BF16Trainer) Step(ids []int32, B, T int, lr, adamLR float32) (StepStats, error) {
	return t.StepAccum(ids, B, B, T, lr, adamLR)
}

// StepAccum executes one full optimizer step over B sequences of length T,
// accumulated across B/mb microbatches of size mb with zero mid-step host syncs.
func (t *BF16Trainer) StepAccum(ids []int32, B, mb, T int, lr, adamLR float32) (StepStats, error) {
	if B <= 0 || mb <= 0 || T <= 0 || B%mb != 0 || len(ids) != B*T {
		return StepStats{}, fmt.Errorf("qwen3: invalid ids len %d for B=%d mb=%d T=%d", len(ids), B, mb, T)
	}
	if err := t.ensureRoPE(T); err != nil {
		return StepStats{}, err
	}
	if err := t.ensureScratch(mb, T); err != nil {
		return StepStats{}, err
	}

	ga := B / mb
	N := mb * T
	D := t.cfg.Hidden
	V := t.cfg.Vocab
	sc := t.scratch

	// Zero all FP32 parameter gradients and loss accumulator once per step.
	for _, s := range t.specs {
		if err := t.grads[s.Name].MemsetAsync(0, t.stream); err != nil {
			return StepStats{}, err
		}
	}
	if err := t.scalarD.Slice(0, 1).MemsetAsync(0, t.stream); err != nil {
		return StepStats{}, err
	}

	wSum := float64(B * (T - 1))
	if wSum < 1.0 {
		wSum = 1.0
	}
	invN := float32(1.0 / wSum)

	chunk := t.opt.CEChunk
	if chunk > N {
		chunk = N
	}
	wHead16 := t.paramsBF16["lm_head.weight"]
	gHead32 := t.grads["lm_head.weight"]

	var prof StepProfile
	tStepStart := time.Now()
	pr := t.profRec

	normBlock := uint32(256)
	if D == 512 {
		normBlock = 128
	}

	for k := 0; k < ga; k++ {
		microIDs := ids[k*N : (k+1)*N]
		if err := t.uploadMicrobatchMeta(microIDs, mb, T); err != nil {
			return StepStats{}, err
		}
		if err := t.forwardHidden(mb, T); err != nil {
			return StepStats{}, err
		}

		// LM head + Cross-Entropy forward + backward.
		// For D == 512, use zero-atomic fused CCE kernels (zero [chunk, V] logit DRAM).
		pr.begin(t.stream, bucketLMHeadCE)
		if D == 512 {
			if err := t.launch1DSmem("qwen3_bf16_cce_fwd_lse_dh", uint32((N+63)/64), 256, 98304,
				t.scalarD.Slice(0, 1).Ptr(), sc.cceLSE.Ptr(), sc.gh.Ptr(),
				sc.hFinal.Ptr(), wHead16.Ptr(), sc.tgt.Ptr(), sc.wMask.Ptr(),
				int32(N), int32(V), invN); err != nil {
				return StepStats{}, err
			}
			if err := t.launch1DSmem("qwen3_bf16_cce_bwd_dw", uint32((V+63)/64), 256, 98304,
				gHead32.Ptr(), wHead16.Ptr(), sc.hFinal.Ptr(),
				sc.cceLSE.Ptr(), sc.tgt.Ptr(), sc.wMask.Ptr(),
				int32(N), int32(V), invN); err != nil {
				return StepStats{}, err
			}
		} else {
			for i := 0; i < N; i += chunk {
				end := i + chunk
				if end > N {
					end = N
				}
				m := end - i
				hSlice := sc.hFinal.Slice(i*D, end*D)
				lgSlice := sc.logitsBF16.Slice(0, m*V)
				tgtSlice := sc.tgt.Slice(i, end)
				wmSlice := sc.wMask.Slice(i, end)
				ghSlice := sc.gh.Slice(i*D, end*D)

				// logitsBF16[m, V] = hSlice[m, D] @ wHead16[V, D]^T
				if err := t.gemmNT_BF16(lgSlice.Ptr(), hSlice.Ptr(), wHead16.Ptr(), m, V, D, 1.0, 0.0); err != nil {
					return StepStats{}, err
				}
				// In-place: reads BF16 logits, writes BF16 dlogits to same buffer (zero write-allocate misses).
				if err := t.launch1D("qwen3_bf16_ce_chunk_fwd_bwd", uint32(m), 256,
					lgSlice.Ptr(), t.scalarD.Slice(0, 1).Ptr(), lgSlice.Ptr(), tgtSlice.Ptr(), wmSlice.Ptr(),
					int32(m), int32(V), invN); err != nil {
					return StepStats{}, err
				}
				// gHead32[V, D] += dlSlice[m, V]^T @ hSlice[m, D]
				if err := t.gemmTN_BF16_F32(gHead32.Ptr(), lgSlice.Ptr(), hSlice.Ptr(), V, D, m, 1.0, 1.0); err != nil {
					return StepStats{}, err
				}
				// ghSlice[m, D] = dlSlice[m, V] @ wHead16[V, D]
				if err := t.gemmNN_BF16(ghSlice.Ptr(), lgSlice.Ptr(), wHead16.Ptr(), m, D, V, 1.0, 0.0); err != nil {
					return StepStats{}, err
				}
			}
		}
		pr.end(t.stream)

		// Backward through final RMSNorm, layers, and embedding.
		pr.begin(t.stream, bucketElem)
		normGrid := uint32(min(N, 256))
		if D == 512 && t.cfg.Layers > 0 {
			last := t.cfg.Layers - 1
			laLast := &sc.layers[last]
			pfxLast := fmt.Sprintf("layers.%d.", last)
			if err := t.launch1D("qwen3_bf16_rmsnorm_bwd_dual", normGrid, 128,
				sc.dx.Ptr(), t.grads["norm"].Ptr(),
				sc.dm.Ptr(), t.grads[pfxLast+"post_mlp_layernorm"].Ptr(),
				sc.gh.Ptr(), sc.xFinal.Ptr(), t.params["norm"].Ptr(), sc.finalRstd.Ptr(),
				driver.DevicePtr(0), int32(0),
				laLast.m.Ptr(), t.params[pfxLast+"post_mlp_layernorm"].Ptr(), laLast.mRstd.Ptr(),
				int32(N)); err != nil {
				return StepStats{}, err
			}
		} else {
			if err := t.launch1D("qwen3_bf16_rmsnorm_bwd", normGrid, normBlock,
				sc.dx.Ptr(), t.grads["norm"].Ptr(), sc.gh.Ptr(), sc.xFinal.Ptr(), t.params["norm"].Ptr(),
				sc.finalRstd.Ptr(), driver.DevicePtr(0), int32(0), int32(N), int32(D)); err != nil {
				return StepStats{}, err
			}
		}
		pr.end(t.stream)

		// Backward through layers in reverse.
		for l := t.cfg.Layers - 1; l >= 0; l-- {
			if err := t.blockBwdGPU(l, mb, T); err != nil {
				return StepStats{}, err
			}
		}

		// Backward through embedding (accumulates into FP32 embed grad).
		pr.begin(t.stream, bucketEmbed)
		if err := t.launchElem("qwen3_bf16_embed_bwd", N*D,
			t.grads["embed.weight"].Ptr(), sc.dx.Ptr(), sc.ids.Ptr(), int32(N), int32(D)); err != nil {
			return StepStats{}, err
		}
		pr.end(t.stream)
		pr.flush(t.stream, &prof)
	}

	var lossSumHost [1]float64
	if err := t.stream.Synchronize(context.Background()); err != nil {
		return StepStats{}, err
	}
	if err := t.scalarD.Slice(0, 1).CopyToHost(lossSumHost[:]); err != nil {
		return StepStats{}, err
	}
	loss := float32(lossSumHost[0]) * invN

	// Optimizer step on FP32 master weights, then cast updated weights to BF16.
	t.step++
	pr.begin(t.stream, bucketOpt)
	gnMuon, gnHead, gnAdam, err := t.optimizerStepGPU(lr, adamLR)
	if err != nil {
		return StepStats{}, err
	}
	if err := t.syncParamsToBF16(); err != nil {
		return StepStats{}, err
	}
	pr.end(t.stream)
	pr.flush(t.stream, &prof)
	if err := t.stream.Synchronize(context.Background()); err != nil {
		return StepStats{}, err
	}
	if pr != nil {
		prof.WallMS = float64(time.Since(tStepStart).Nanoseconds()) / 1e6
		prof.HostGapsMS = prof.WallMS - prof.SumDeviceMS()
		t.lastProfile = prof
	}

	return StepStats{
		Step:      t.step,
		Loss:      loss,
		GNormMuon: gnMuon,
		GNormHead: gnHead,
		GNormAdam: gnAdam,
		LR:        lr,
		AdamLR:    adamLR,
	}, nil
}

func (t *BF16Trainer) uploadMicrobatchMeta(ids []int32, mb, T int) error {
	sc := t.scratch
	cu, _ := DocBoundariesWithEOS(ids, mb, T, t.cfg.EffectiveEOSID(), t.mut.DisableDocBoundaryReset)

	for b := 0; b < mb; b++ {
		base := b * T
		for pos := 0; pos < T-1; pos++ {
			t.hostTgt[base+pos] = ids[base+pos+1]
		}
		t.hostTgt[base+T-1] = ids[base]
	}

	// A green-context stream is created with StreamNonBlocking, so legacy-stream
	// CopyFromHost (cuMemcpyHtoD) does not implicitly wait for prior microbatch
	// kernels on t.stream. Drain t.stream before overwriting metadata buffers.
	if t.greenParts != nil {
		if err := t.stream.Synchronize(context.Background()); err != nil {
			return err
		}
	}

	N := mb * T
	if err := sc.ids.Slice(0, N).CopyFromHost(ids); err != nil {
		return err
	}
	if err := sc.tgt.Slice(0, N).CopyFromHost(t.hostTgt[:N]); err != nil {
		return err
	}

	if t.cfg.HeadDim == 64 {
		t.hostTileQ = t.hostTileQ[:0]
		t.hostTileQDS = t.hostTileQDS[:0]
		t.hostTileQDE = t.hostTileQDE[:0]
		for s := 0; s+1 < len(cu); s++ {
			st, en := cu[s], cu[s+1]
			for pos := st; pos < en; pos += 128 {
				t.hostTileQ = append(t.hostTileQ, pos)
				t.hostTileQDS = append(t.hostTileQDS, st)
				t.hostTileQDE = append(t.hostTileQDE, en)
			}
		}
		nq := len(t.hostTileQ)
		sc.numQTiles = nq
		if nq > 0 {
			if err := sc.tileQStart.Slice(0, nq).CopyFromHost(t.hostTileQ); err != nil {
				return err
			}
			if err := sc.tileQDocS.Slice(0, nq).CopyFromHost(t.hostTileQDS); err != nil {
				return err
			}
			if err := sc.tileQDocE.Slice(0, nq).CopyFromHost(t.hostTileQDE); err != nil {
				return err
			}
		}
	} else {
		for s := 0; s+1 < len(cu); s++ {
			st, en := cu[s], cu[s+1]
			for tok := st; tok < en; tok++ {
				t.hostDocStart[tok] = st
				t.hostDocEnd[tok] = en
			}
		}
		if err := sc.docStart.Slice(0, N).CopyFromHost(t.hostDocStart[:N]); err != nil {
			return err
		}
		if err := sc.docEnd.Slice(0, N).CopyFromHost(t.hostDocEnd[:N]); err != nil {
			return err
		}
	}
	return nil
}

func (t *BF16Trainer) forwardHidden(mb, T int) error {
	N := mb * T
	D := t.cfg.Hidden
	I := t.cfg.Inter
	H := t.cfg.Heads
	KV := t.cfg.KVHeads
	hd := t.cfg.HeadDim
	qDim := H * hd
	kvDim := KV * hd
	scale := float32(1.0 / math.Sqrt(float64(hd)))
	sc := t.scratch

	ropeSign := float32(1.0)
	if t.mut.NegateRoPESin {
		ropeSign = -1.0
	}
	disableQNorm := int32(0)
	if t.mut.DisableQNorm {
		disableQNorm = 1
	}

	pr := t.profRec
	pr.begin(t.stream, bucketEmbed)
	if err := t.launchElem("qwen3_bf16_embed_fwd", N*D,
		sc.layers[0].xIn.Ptr(), t.paramsBF16["embed.weight"].Ptr(), sc.ids.Ptr(), int32(N), int32(D)); err != nil {
		return err
	}
	pr.end(t.stream)

	qNormGrid := uint32((N*H + 7) / 8)
	kNormGrid := uint32((N*KV + 7) / 8)
	normBlock := uint32(256)
	if D == 512 {
		normBlock = 128
	}

	for l := 0; l < t.cfg.Layers; l++ {
		la := &sc.layers[l]
		pfx := fmt.Sprintf("layers.%d.", l)

		// Layer 0 input_layernorm (layers > 0 already fused with previous layer's post_mlp_layernorm when D == 512).
		if l == 0 || D != 512 {
			pr.begin(t.stream, bucketElem)
			if err := t.launch1D("qwen3_bf16_rmsnorm_fwd", uint32(N), normBlock,
				la.h1.Ptr(), la.h1Rstd.Ptr(), la.xIn.Ptr(), t.params[pfx+"input_layernorm"].Ptr(),
				int32(N), int32(D), t.cfg.Eps); err != nil {
				return err
			}
			pr.end(t.stream)
		}

		pr.begin(t.stream, bucketProjGEMM)
		if err := t.gemmNT_BF16(la.qRaw.Ptr(), la.h1.Ptr(), t.paramsBF16[pfx+"q_proj.weight"].Ptr(), N, qDim, D, 1.0, 0.0); err != nil {
			return err
		}
		if err := t.gemmNT_BF16(la.kRaw.Ptr(), la.h1.Ptr(), t.paramsBF16[pfx+"k_proj.weight"].Ptr(), N, kvDim, D, 1.0, 0.0); err != nil {
			return err
		}
		if err := t.gemmNT_BF16(la.v.Ptr(), la.h1.Ptr(), t.paramsBF16[pfx+"v_proj.weight"].Ptr(), N, kvDim, D, 1.0, 0.0); err != nil {
			return err
		}
		pr.end(t.stream)

		// Fused per-head Q/K RMSNorm + RoPE.
		pr.begin(t.stream, bucketElem)
		if err := t.launch1D("qwen3_bf16_qk_norm_rope_fwd", qNormGrid, 256,
			la.qRot.Ptr(), la.qRstd.Ptr(), la.qRaw.Ptr(), t.params[pfx+"q_norm"].Ptr(),
			t.ropeCos.Ptr(), t.ropeSin.Ptr(),
			int32(N), int32(T), int32(H), int32(hd), t.cfg.Eps, ropeSign, disableQNorm); err != nil {
			return err
		}
		if err := t.launch1D("qwen3_bf16_qk_norm_rope_fwd", kNormGrid, 256,
			la.kRot.Ptr(), la.kRstd.Ptr(), la.kRaw.Ptr(), t.params[pfx+"k_norm"].Ptr(),
			t.ropeCos.Ptr(), t.ropeSin.Ptr(),
			int32(N), int32(T), int32(KV), int32(hd), t.cfg.Eps, ropeSign, int32(0)); err != nil {
			return err
		}
		pr.end(t.stream)

		// Varlen causal GQA attention forward.
		pr.begin(t.stream, bucketAttnFwd)
		winSize := int32(t.cfg.WindowSize(l))
		if hd == 64 {
			if err := t.launch2D("qwen3_fa2_bf16_hd64_fwd", uint32(sc.numQTiles), uint32(H), 256,
				la.attnOut.Ptr(), la.attnLSE.Ptr(), la.qRot.Ptr(), la.kRot.Ptr(), la.v.Ptr(),
				sc.tileQStart.Ptr(), sc.tileQDocS.Ptr(), sc.tileQDocE.Ptr(),
				int32(sc.numQTiles), int32(H), int32(KV), scale, winSize); err != nil {
				return err
			}
		} else {
			if err := t.launch2D("qwen3_bf16_attn_varlen_fwd_fallback", uint32(N), uint32(H), 64,
				la.attnOut.Ptr(), la.attnLSE.Ptr(), la.qRot.Ptr(), la.kRot.Ptr(), la.v.Ptr(), sc.docStart.Ptr(),
				int32(N), int32(H), int32(KV), int32(hd), scale, winSize); err != nil {
				return err
			}
		}
		pr.end(t.stream)

		// O projection + fused post_attn_layernorm + residual add -> x1.
		pr.begin(t.stream, bucketProjGEMM)
		if err := t.gemmNT_BF16(la.a.Ptr(), la.attnOut.Ptr(), t.paramsBF16[pfx+"o_proj.weight"].Ptr(), N, D, qDim, 1.0, 0.0); err != nil {
			return err
		}
		pr.end(t.stream)

		pr.begin(t.stream, bucketElem)
		if D == 512 {
			if err := t.launch1D("qwen3_bf16_res_rmsnorm_dual_fwd", uint32(N), 128,
				la.x1.Ptr(), la.aRstd.Ptr(), la.h2.Ptr(), la.h2Rstd.Ptr(),
				la.xIn.Ptr(), la.a.Ptr(),
				t.params[pfx+"post_attn_layernorm"].Ptr(), t.params[pfx+"post_attention_layernorm"].Ptr(),
				int32(N), t.cfg.Eps); err != nil {
				return err
			}
		} else {
			if err := t.launch1D("qwen3_bf16_res_rmsnorm_fwd", uint32(N), normBlock,
				la.x1.Ptr(), la.aRstd.Ptr(), la.xIn.Ptr(), la.a.Ptr(), t.params[pfx+"post_attn_layernorm"].Ptr(),
				int32(N), int32(D), t.cfg.Eps); err != nil {
				return err
			}

			// MLP: pre-norm -> gate/up -> SwiGLU -> down -> fused post_mlp_layernorm + residual add.
			if err := t.launch1D("qwen3_bf16_rmsnorm_fwd", uint32(N), normBlock,
				la.h2.Ptr(), la.h2Rstd.Ptr(), la.x1.Ptr(), t.params[pfx+"post_attention_layernorm"].Ptr(),
				int32(N), int32(D), t.cfg.Eps); err != nil {
				return err
			}
		}
		pr.end(t.stream)

		pr.begin(t.stream, bucketProjGEMM)
		if err := t.gemmNT_BF16(la.gate.Ptr(), la.h2.Ptr(), t.paramsBF16[pfx+"gate_proj.weight"].Ptr(), N, I, D, 1.0, 0.0); err != nil {
			return err
		}
		if err := t.gemmNT_BF16(la.up.Ptr(), la.h2.Ptr(), t.paramsBF16[pfx+"up_proj.weight"].Ptr(), N, I, D, 1.0, 0.0); err != nil {
			return err
		}
		pr.end(t.stream)

		pr.begin(t.stream, bucketElem)
		if err := t.launchElem("qwen3_bf16_swiglu_fwd", (N*I+7)/8, la.act.Ptr(), la.gate.Ptr(), la.up.Ptr(), int32(N*I)); err != nil {
			return err
		}
		pr.end(t.stream)

		pr.begin(t.stream, bucketProjGEMM)
		if err := t.gemmNT_BF16(la.m.Ptr(), la.act.Ptr(), t.paramsBF16[pfx+"down_proj.weight"].Ptr(), N, D, I, 1.0, 0.0); err != nil {
			return err
		}
		pr.end(t.stream)

		nextX := sc.xFinal
		nextH := sc.hFinal
		nextRstd := sc.finalRstd
		nextW := t.params["norm"]
		if l+1 < t.cfg.Layers {
			nextX = sc.layers[l+1].xIn
			nextH = sc.layers[l+1].h1
			nextRstd = sc.layers[l+1].h1Rstd
			nextW = t.params[fmt.Sprintf("layers.%d.input_layernorm", l+1)]
		}
		pr.begin(t.stream, bucketElem)
		if D == 512 {
			if err := t.launch1D("qwen3_bf16_res_rmsnorm_dual_fwd", uint32(N), 128,
				nextX.Ptr(), la.mRstd.Ptr(), nextH.Ptr(), nextRstd.Ptr(),
				la.x1.Ptr(), la.m.Ptr(),
				t.params[pfx+"post_mlp_layernorm"].Ptr(), nextW.Ptr(),
				int32(N), t.cfg.Eps); err != nil {
				return err
			}
		} else {
			if err := t.launch1D("qwen3_bf16_res_rmsnorm_fwd", uint32(N), normBlock,
				nextX.Ptr(), la.mRstd.Ptr(), la.x1.Ptr(), la.m.Ptr(), t.params[pfx+"post_mlp_layernorm"].Ptr(),
				int32(N), int32(D), t.cfg.Eps); err != nil {
				return err
			}
		}
		pr.end(t.stream)
	}

	if D != 512 || t.cfg.Layers == 0 {
		pr.begin(t.stream, bucketElem)
		if err := t.launch1D("qwen3_bf16_rmsnorm_fwd", uint32(N), normBlock,
			sc.hFinal.Ptr(), sc.finalRstd.Ptr(), sc.xFinal.Ptr(), t.params["norm"].Ptr(),
			int32(N), int32(D), t.cfg.Eps); err != nil {
			return err
		}
		pr.end(t.stream)
	}
	return nil
}

func (t *BF16Trainer) blockBwdGPU(l, mb, T int) error {
	N := mb * T
	D := t.cfg.Hidden
	I := t.cfg.Inter
	H := t.cfg.Heads
	KV := t.cfg.KVHeads
	hd := t.cfg.HeadDim
	qDim := H * hd
	kvDim := KV * hd
	scale := float32(1.0 / math.Sqrt(float64(hd)))
	sc := t.scratch
	la := &sc.layers[l]
	pfx := fmt.Sprintf("layers.%d.", l)

	ropeBwdSign := float32(-1.0)
	if t.mut.NegateRoPESin {
		ropeBwdSign = 1.0
	}
	disableQNorm := int32(0)
	if t.mut.DisableQNorm {
		disableQNorm = 1
	}

	pr := t.profRec
	normGrid := uint32(min(N, 256))
	normBlock := uint32(256)
	if D == 512 {
		normBlock = 128
	}

	// post_mlp_layernorm backward: sc.dx -> sc.dm (already fused with final norm or next layer's input_layernorm when D == 512).
	if D != 512 {
		pr.begin(t.stream, bucketElem)
		if err := t.launch1D("qwen3_bf16_rmsnorm_bwd", normGrid, normBlock,
			sc.dm.Ptr(), t.grads[pfx+"post_mlp_layernorm"].Ptr(), sc.dx.Ptr(), la.m.Ptr(),
			t.params[pfx+"post_mlp_layernorm"].Ptr(), la.mRstd.Ptr(), driver.DevicePtr(0), int32(0), int32(N), int32(D)); err != nil {
			return err
		}
		pr.end(t.stream)
	}

	// down_proj backward (accumulate dW directly into FP32 grad)
	pr.begin(t.stream, bucketProjGEMM)
	if err := t.gemmTN_BF16_F32(t.grads[pfx+"down_proj.weight"].Ptr(), sc.dm.Ptr(), la.act.Ptr(), D, I, N, 1.0, 1.0); err != nil {
		return err
	}
	if err := t.gemmNN_BF16(sc.dact.Ptr(), sc.dm.Ptr(), t.paramsBF16[pfx+"down_proj.weight"].Ptr(), N, I, D, 1.0, 0.0); err != nil {
		return err
	}
	pr.end(t.stream)

	// SwiGLU backward (vectorized 8 bf16/thread)
	pr.begin(t.stream, bucketElem)
	if err := t.launchElem("qwen3_bf16_swiglu_bwd", (N*I+7)/8,
		sc.dgate.Ptr(), sc.dup.Ptr(), sc.dact.Ptr(), la.gate.Ptr(), la.up.Ptr(), int32(N*I)); err != nil {
		return err
	}
	pr.end(t.stream)

	// gate_proj & up_proj backward
	pr.begin(t.stream, bucketProjGEMM)
	if err := t.gemmTN_BF16_F32(t.grads[pfx+"gate_proj.weight"].Ptr(), sc.dgate.Ptr(), la.h2.Ptr(), I, D, N, 1.0, 1.0); err != nil {
		return err
	}
	if err := t.gemmTN_BF16_F32(t.grads[pfx+"up_proj.weight"].Ptr(), sc.dup.Ptr(), la.h2.Ptr(), I, D, N, 1.0, 1.0); err != nil {
		return err
	}
	if err := t.gemmNN_BF16(sc.dh2.Ptr(), sc.dgate.Ptr(), t.paramsBF16[pfx+"gate_proj.weight"].Ptr(), N, D, I, 1.0, 0.0); err != nil {
		return err
	}
	if err := t.gemmNN_BF16(sc.dh2.Ptr(), sc.dup.Ptr(), t.paramsBF16[pfx+"up_proj.weight"].Ptr(), N, D, I, 1.0, 1.0); err != nil {
		return err
	}
	pr.end(t.stream)

	// post_attention_layernorm backward + fused residual add -> post_attn_layernorm backward.
	pr.begin(t.stream, bucketElem)
	if D == 512 {
		if err := t.launch1D("qwen3_bf16_rmsnorm_bwd_dual", normGrid, 128,
			sc.dxNext.Ptr(), t.grads[pfx+"post_attention_layernorm"].Ptr(),
			sc.da.Ptr(), t.grads[pfx+"post_attn_layernorm"].Ptr(),
			sc.dh2.Ptr(), la.x1.Ptr(), t.params[pfx+"post_attention_layernorm"].Ptr(), la.h2Rstd.Ptr(),
			sc.dx.Ptr(), int32(1),
			la.a.Ptr(), t.params[pfx+"post_attn_layernorm"].Ptr(), la.aRstd.Ptr(),
			int32(N)); err != nil {
			return err
		}
	} else {
		if err := t.launch1D("qwen3_bf16_rmsnorm_bwd", normGrid, normBlock,
			sc.dxNext.Ptr(), t.grads[pfx+"post_attention_layernorm"].Ptr(), sc.dh2.Ptr(), la.x1.Ptr(),
			t.params[pfx+"post_attention_layernorm"].Ptr(), la.h2Rstd.Ptr(), sc.dx.Ptr(), int32(1), int32(N), int32(D)); err != nil {
			return err
		}

		// post_attn_layernorm backward: dx1 (sc.dxNext) -> sc.da
		if err := t.launch1D("qwen3_bf16_rmsnorm_bwd", normGrid, normBlock,
			sc.da.Ptr(), t.grads[pfx+"post_attn_layernorm"].Ptr(), sc.dxNext.Ptr(), la.a.Ptr(),
			t.params[pfx+"post_attn_layernorm"].Ptr(), la.aRstd.Ptr(), driver.DevicePtr(0), int32(0), int32(N), int32(D)); err != nil {
			return err
		}
	}
	pr.end(t.stream)

	// o_proj backward
	pr.begin(t.stream, bucketProjGEMM)
	if err := t.gemmTN_BF16_F32(t.grads[pfx+"o_proj.weight"].Ptr(), sc.da.Ptr(), la.attnOut.Ptr(), D, qDim, N, 1.0, 1.0); err != nil {
		return err
	}
	if err := t.gemmNN_BF16(sc.dAttnOut.Ptr(), sc.da.Ptr(), t.paramsBF16[pfx+"o_proj.weight"].Ptr(), N, qDim, D, 1.0, 0.0); err != nil {
		return err
	}
	pr.end(t.stream)

	// Attention backward: D, dQ, dKV
	pr.begin(t.stream, bucketAttnBwd)
	dGrid := uint32((N*H + 7) / 8)
	if err := t.launch1D("qwen3_bf16_attn_varlen_bwd_d", dGrid, 256,
		sc.attnD.Ptr(), sc.dAttnOut.Ptr(), la.attnOut.Ptr(), int32(N), int32(H), int32(hd)); err != nil {
		return err
	}
	winSize := int32(t.cfg.WindowSize(l))
	if hd == 64 {
		if err := sc.dqAccumF32.MemsetAsync(0, t.stream); err != nil {
			return err
		}
		if err := t.launch2DSmem("qwen3_fa2_bf16_hd64_bwd_fused_v2", uint32(sc.numQTiles), uint32(KV), 256, 66560,
			sc.dqAccumF32.Ptr(), sc.dkRot.Ptr(), sc.dv.Ptr(), sc.dAttnOut.Ptr(), la.qRot.Ptr(), la.kRot.Ptr(), la.v.Ptr(),
			la.attnLSE.Ptr(), sc.attnD.Ptr(),
			sc.tileQStart.Ptr(), sc.tileQDocE.Ptr(),
			int32(sc.numQTiles), int32(H), int32(KV), scale, winSize); err != nil {
			return err
		}
		nQ := N * qDim
		nQ2 := (nQ + 1) / 2
		if err := t.launch1D("qwen3_f32_to_bf16", uint32((nQ2+255)/256), 256,
			sc.dqRot.Ptr(), sc.dqAccumF32.Ptr(), int32(nQ)); err != nil {
			return err
		}
	} else {
		if err := t.launch2D("qwen3_bf16_attn_varlen_bwd_dq_fallback", uint32(N), uint32(H), 64,
			sc.dqRot.Ptr(), sc.dAttnOut.Ptr(), la.qRot.Ptr(), la.kRot.Ptr(), la.v.Ptr(),
			la.attnLSE.Ptr(), sc.attnD.Ptr(), sc.docStart.Ptr(),
			int32(N), int32(H), int32(KV), int32(hd), scale, winSize); err != nil {
			return err
		}
		if err := t.launch2D("qwen3_bf16_attn_varlen_bwd_dkv_fallback", uint32(N), uint32(KV), 64,
			sc.dkRot.Ptr(), sc.dv.Ptr(), sc.dAttnOut.Ptr(), la.qRot.Ptr(), la.kRot.Ptr(), la.v.Ptr(),
			la.attnLSE.Ptr(), sc.attnD.Ptr(), sc.docEnd.Ptr(),
			int32(N), int32(H), int32(KV), int32(hd), scale, winSize); err != nil {
			return err
		}
	}
	pr.end(t.stream)

	// Fused inverse RoPE + per-head Q/K RMSNorm backward.
	pr.begin(t.stream, bucketElem)
	qBwdGrid := uint32(min((N*H+7)/8, 256))
	kBwdGrid := uint32(min((N*KV+7)/8, 256))
	if err := t.launch1D("qwen3_bf16_qk_norm_rope_bwd", qBwdGrid, 256,
		sc.dqRaw.Ptr(), t.grads[pfx+"q_norm"].Ptr(), sc.dqRot.Ptr(), la.qRaw.Ptr(),
		t.params[pfx+"q_norm"].Ptr(), la.qRstd.Ptr(), t.ropeCos.Ptr(), t.ropeSin.Ptr(),
		int32(N), int32(T), int32(H), int32(hd), ropeBwdSign, disableQNorm); err != nil {
		return err
	}
	if err := t.launch1D("qwen3_bf16_qk_norm_rope_bwd", kBwdGrid, 256,
		sc.dkRaw.Ptr(), t.grads[pfx+"k_norm"].Ptr(), sc.dkRot.Ptr(), la.kRaw.Ptr(),
		t.params[pfx+"k_norm"].Ptr(), la.kRstd.Ptr(), t.ropeCos.Ptr(), t.ropeSin.Ptr(),
		int32(N), int32(T), int32(KV), int32(hd), ropeBwdSign, int32(0)); err != nil {
		return err
	}
	pr.end(t.stream)

	// Q/K/V projections backward.
	pr.begin(t.stream, bucketProjGEMM)
	if err := t.gemmTN_BF16_F32(t.grads[pfx+"q_proj.weight"].Ptr(), sc.dqRaw.Ptr(), la.h1.Ptr(), qDim, D, N, 1.0, 1.0); err != nil {
		return err
	}
	if err := t.gemmTN_BF16_F32(t.grads[pfx+"k_proj.weight"].Ptr(), sc.dkRaw.Ptr(), la.h1.Ptr(), kvDim, D, N, 1.0, 1.0); err != nil {
		return err
	}
	if err := t.gemmTN_BF16_F32(t.grads[pfx+"v_proj.weight"].Ptr(), sc.dv.Ptr(), la.h1.Ptr(), kvDim, D, N, 1.0, 1.0); err != nil {
		return err
	}
	if err := t.gemmNN_BF16(sc.dh1.Ptr(), sc.dqRaw.Ptr(), t.paramsBF16[pfx+"q_proj.weight"].Ptr(), N, D, qDim, 1.0, 0.0); err != nil {
		return err
	}
	if err := t.gemmNN_BF16(sc.dh1.Ptr(), sc.dkRaw.Ptr(), t.paramsBF16[pfx+"k_proj.weight"].Ptr(), N, D, kvDim, 1.0, 1.0); err != nil {
		return err
	}
	if err := t.gemmNN_BF16(sc.dh1.Ptr(), sc.dv.Ptr(), t.paramsBF16[pfx+"v_proj.weight"].Ptr(), N, D, kvDim, 1.0, 1.0); err != nil {
		return err
	}
	pr.end(t.stream)

	// input_layernorm backward + fused residual add dx1 (sc.dxNext) -> sc.dx
	// (and when D == 512 && l > 0, fuse immediately into layer l-1's post_mlp_layernorm backward -> sc.dm).
	pr.begin(t.stream, bucketElem)
	if D == 512 && l > 0 {
		prev := l - 1
		laPrev := &sc.layers[prev]
		pfxPrev := fmt.Sprintf("layers.%d.", prev)
		if err := t.launch1D("qwen3_bf16_rmsnorm_bwd_dual", normGrid, 128,
			sc.dx.Ptr(), t.grads[pfx+"input_layernorm"].Ptr(),
			sc.dm.Ptr(), t.grads[pfxPrev+"post_mlp_layernorm"].Ptr(),
			sc.dh1.Ptr(), la.xIn.Ptr(), t.params[pfx+"input_layernorm"].Ptr(), la.h1Rstd.Ptr(),
			sc.dxNext.Ptr(), int32(1),
			laPrev.m.Ptr(), t.params[pfxPrev+"post_mlp_layernorm"].Ptr(), laPrev.mRstd.Ptr(),
			int32(N)); err != nil {
			return err
		}
	} else {
		if err := t.launch1D("qwen3_bf16_rmsnorm_bwd", normGrid, normBlock,
			sc.dx.Ptr(), t.grads[pfx+"input_layernorm"].Ptr(), sc.dh1.Ptr(), la.xIn.Ptr(),
			t.params[pfx+"input_layernorm"].Ptr(), la.h1Rstd.Ptr(), sc.dxNext.Ptr(), int32(1), int32(N), int32(D)); err != nil {
			return err
		}
	}
	pr.end(t.stream)
	return nil
}

func (t *BF16Trainer) optimizerStepGPU(lr, adamLR float32) (gnMuon, gnHead, gnAdam float32, err error) {
	// 1. MuonH on 2D block weights.
	gnMuon, err = t.clipGroupGPU(GroupMuon)
	if err != nil {
		return 0, 0, 0, err
	}
	nsSteps := t.opt.NSSteps
	if t.mut.NewtonSchulzSteps > 0 {
		nsSteps = t.mut.NewtonSchulzSteps
	}
	for _, s := range t.specs {
		if s.Group != GroupMuon {
			continue
		}
		if err := t.muonStepOneGPU(s, lr, nsSteps); err != nil {
			return 0, 0, 0, err
		}
	}

	// 2. AdamH on lm_head.weight.
	gnHead, err = t.clipGroupGPU(GroupHead)
	if err != nil {
		return 0, 0, 0, err
	}
	bc1 := float32(1.0 - math.Pow(float64(t.opt.Beta1), float64(t.step)))
	bc2 := float32(1.0 - math.Pow(float64(t.opt.Beta2), float64(t.step)))
	wHead := t.params["lm_head.weight"]
	gHead := t.grads["lm_head.weight"]
	nHead := wHead.Len()
	if err := t.launchElem("qwen3_bf16_adamh_dir_f32", nHead,
		t.headMu.Ptr(), t.headNu.Ptr(), t.optHeadU.Ptr(), gHead.Ptr(),
		int32(nHead), t.opt.Beta1, t.opt.Beta2, bc1, bc2, t.opt.Eps); err != nil {
		return 0, 0, 0, err
	}
	if err := t.normPreservingInPlaceGPU(wHead, t.optHeadU, lr); err != nil {
		return 0, 0, 0, err
	}

	// 3. Adam on embed + 1D norms.
	gnAdam, err = t.clipGroupGPU(GroupAdam)
	if err != nil {
		return 0, 0, 0, err
	}
	for _, s := range t.specs {
		if s.Group != GroupAdam {
			continue
		}
		p := t.params[s.Name]
		g := t.grads[s.Name]
		m := t.adamM[s.Name]
		v := t.adamV[s.Name]
		n := p.Len()
		eps := t.opt.Eps
		if s.Name == "embed.weight" {
			eps = t.opt.EffectiveEmbedEps()
		}
		if err := t.launchElem("qwen3_bf16_adam_step_f32", n,
			p.Ptr(), m.Ptr(), v.Ptr(), g.Ptr(),
			int32(n), adamLR, t.opt.Beta1, t.opt.Beta2, bc1, bc2, eps); err != nil {
			return 0, 0, 0, err
		}
	}
	return gnMuon, gnHead, gnAdam, nil
}

func (t *BF16Trainer) clipGroupGPU(group ParamGroup) (float32, error) {
	s0 := t.scalarD.Slice(0, 1)
	if err := s0.MemsetAsync(0, t.stream); err != nil {
		return 0, err
	}
	for _, s := range t.specs {
		if s.Group != group {
			continue
		}
		g := t.grads[s.Name]
		blocks := min(256, (g.Len()+255)/256)
		if blocks < 1 {
			blocks = 1
		}
		if err := t.launch1D("qwen3_bf16_sum_sq_f32", uint32(blocks), 256, s0.Ptr(), g.Ptr(), int32(g.Len())); err != nil {
			return 0, err
		}
	}
	var hostSq [1]float64
	if err := t.stream.Synchronize(context.Background()); err != nil {
		return 0, err
	}
	if err := s0.CopyToHost(hostSq[:]); err != nil {
		return 0, err
	}
	norm := float32(math.Sqrt(hostSq[0]))
	if t.opt.MaxGradNorm > 0 && norm > t.opt.MaxGradNorm {
		scale := t.opt.MaxGradNorm / norm
		for _, s := range t.specs {
			if s.Group != group {
				continue
			}
			g := t.grads[s.Name]
			if err := t.launchElem("qwen3_bf16_scale_f32", g.Len(), g.Ptr(), int32(g.Len()), scale); err != nil {
				return 0, err
			}
		}
	}
	return norm, nil
}

func (t *BF16Trainer) frobNormSqAsync(dst cuda.Slice[float64], x cuda.Slice[float32]) error {
	if err := dst.MemsetAsync(0, t.stream); err != nil {
		return err
	}
	blocks := min(256, (x.Len()+255)/256)
	if blocks < 1 {
		blocks = 1
	}
	return t.launch1D("qwen3_bf16_sum_sq_f32", uint32(blocks), 256, dst.Ptr(), x.Ptr(), int32(x.Len()))
}

func (t *BF16Trainer) normPreservingInPlaceGPU(p, u cuda.Slice[float32], lr float32) error {
	pSq := t.scalarD.Slice(0, 1)
	uSq := t.scalarD.Slice(1, 2)
	npSq := t.scalarD.Slice(2, 3)
	if err := t.frobNormSqAsync(pSq, p); err != nil {
		return err
	}
	if err := t.frobNormSqAsync(uSq, u); err != nil {
		return err
	}
	if err := t.launchElem("qwen3_bf16_norm_preserving_step_dev_f32", p.Len(),
		p.Ptr(), u.Ptr(), pSq.Ptr(), uSq.Ptr(), int32(p.Len()), lr); err != nil {
		return err
	}
	if err := t.frobNormSqAsync(npSq, p); err != nil {
		return err
	}
	return t.launchElem("qwen3_bf16_renorm_dev_f32", p.Len(), p.Ptr(), pSq.Ptr(), npSq.Ptr(), int32(p.Len()))
}

func (t *BF16Trainer) muonStepOneGPU(s TensorSpec, lr float32, nsSteps int) error {
	p := t.params[s.Name]
	g := t.grads[s.Name]
	buf := t.muonBuf[s.Name]
	n := p.Len()
	rows, cols := s.Rows, s.Cols
	trans := rows > cols

	upd := t.optUpd.Slice(0, n)
	if err := t.launchElem("qwen3_bf16_muon_nesterov_f32", n, buf.Ptr(), upd.Ptr(), g.Ptr(), int32(n), t.opt.Momentum); err != nil {
		return err
	}

	var X, Pwork cuda.Slice[float32]
	if trans {
		X = t.optX.Slice(0, n)
		Pwork = t.optPwork.Slice(0, n)
		if err := t.launchElem("qwen3_bf16_transpose_f32", n, X.Ptr(), upd.Ptr(), int32(rows), int32(cols)); err != nil {
			return err
		}
		if err := t.launchElem("qwen3_bf16_transpose_f32", n, Pwork.Ptr(), p.Ptr(), int32(rows), int32(cols)); err != nil {
			return err
		}
		rows, cols = cols, rows
	} else {
		X = upd
		Pwork = p
	}

	gnSq := t.scalarD.Slice(0, 1)
	if err := t.frobNormSqAsync(gnSq, X); err != nil {
		return err
	}
	if err := t.launchElem("qwen3_bf16_scale_inv_norm_f32", n, X.Ptr(), gnSq.Ptr(), int32(n), t.opt.NSEps); err != nil {
		return err
	}

	A := t.optA.Slice(0, rows*rows)
	AA := t.optAA.Slice(0, rows*rows)
	Bmat := t.optBmat.Slice(0, rows*rows)
	BX := t.optBX.Slice(0, n)

	for iter := 0; iter < nsSteps; iter++ {
		if err := t.gemmNT_TF32(A.Ptr(), X.Ptr(), X.Ptr(), rows, rows, cols, 1.0, 0.0); err != nil {
			return err
		}
		if err := t.gemmNN_TF32(AA.Ptr(), A.Ptr(), A.Ptr(), rows, rows, rows, 1.0, 0.0); err != nil {
			return err
		}
		if err := t.launchElem("qwen3_bf16_lincomb_f32", rows*rows, Bmat.Ptr(), A.Ptr(), NSCoeffB, AA.Ptr(), NSCoeffC, int32(rows*rows)); err != nil {
			return err
		}
		if err := t.gemmNN_TF32(BX.Ptr(), Bmat.Ptr(), X.Ptr(), rows, cols, rows, 1.0, 0.0); err != nil {
			return err
		}
		if err := t.launchElem("qwen3_bf16_lincomb_f32", n, X.Ptr(), X.Ptr(), NSCoeffA, BX.Ptr(), float32(1.0), int32(n)); err != nil {
			return err
		}
	}

	if err := t.normPreservingInPlaceGPU(Pwork, X, lr); err != nil {
		return err
	}
	if trans {
		if err := t.launchElem("qwen3_bf16_transpose_f32", n, p.Ptr(), Pwork.Ptr(), int32(rows), int32(cols)); err != nil {
			return err
		}
	}
	return nil
}

// --- cuBLAS GemmEx wrappers (row-major) ---

// gemmNT_BF16 computes row-major BF16 C[M, N] = alpha * A[M, K] @ B[N, K]^T + beta * C.
func (t *BF16Trainer) gemmNT_BF16(C, A, B driver.DevicePtr, M, N, K int, alpha, beta float32) error {
	if t.fp8Eng != nil && alpha == 1.0 && beta == 0.0 && M%16 == 0 && N%16 == 0 && K%32 == 0 {
		return t.fp8Eng.LinearNT(t.opt.LinearPrecision, C, A, B, M, N, K)
	}
	return t.dev.WithContext(func() error {
		return t.blas.GemmEx(cublas.OpT, cublas.OpN, int32(N), int32(M), int32(K),
			cublas.Float32Scalar(alpha), B, cublas.R16BF, int32(K),
			A, cublas.R16BF, int32(K), cublas.Float32Scalar(beta),
			C, cublas.R16BF, int32(N), cublas.Compute32F, cublas.GemmDfalt)
	})
}

// gemmNT_BF16_F32 computes row-major FP32 C[M, N] = alpha * A_bf16[M, K] @ B_bf16[N, K]^T + beta * C_f32.
func (t *BF16Trainer) gemmNT_BF16_F32(C, A, B driver.DevicePtr, M, N, K int, alpha, beta float32) error {
	return t.dev.WithContext(func() error {
		return t.blas.GemmEx(cublas.OpT, cublas.OpN, int32(N), int32(M), int32(K),
			cublas.Float32Scalar(alpha), B, cublas.R16BF, int32(K),
			A, cublas.R16BF, int32(K), cublas.Float32Scalar(beta),
			C, cublas.R32F, int32(N), cublas.Compute32F, cublas.GemmDfalt)
	})
}

// gemmNN_BF16 computes row-major BF16 C[M, N] = alpha * A[M, K] @ B[K, N] + beta * C.
func (t *BF16Trainer) gemmNN_BF16(C, A, B driver.DevicePtr, M, N, K int, alpha, beta float32) error {
	return t.dev.WithContext(func() error {
		return t.blas.GemmEx(cublas.OpN, cublas.OpN, int32(N), int32(M), int32(K),
			cublas.Float32Scalar(alpha), B, cublas.R16BF, int32(N),
			A, cublas.R16BF, int32(K), cublas.Float32Scalar(beta),
			C, cublas.R16BF, int32(N), cublas.Compute32F, cublas.GemmDfalt)
	})
}

// gemmTN_BF16_F32 computes row-major FP32 C[M, N] = alpha * A_bf16[K, M]^T @ B_bf16[K, N] + beta * C_f32.
func (t *BF16Trainer) gemmTN_BF16_F32(C, A, B driver.DevicePtr, M, N, K int, alpha, beta float32) error {
	return t.dev.WithContext(func() error {
		return t.blas.GemmEx(cublas.OpN, cublas.OpT, int32(N), int32(M), int32(K),
			cublas.Float32Scalar(alpha), B, cublas.R16BF, int32(N),
			A, cublas.R16BF, int32(M), cublas.Float32Scalar(beta),
			C, cublas.R32F, int32(N), cublas.Compute32F, cublas.GemmDfalt)
	})
}

// gemmNT_TF32 computes row-major FP32 C[M, N] = alpha * A[M, K] @ B[N, K]^T + beta * C using TF32.
func (t *BF16Trainer) gemmNT_TF32(C, A, B driver.DevicePtr, M, N, K int, alpha, beta float32) error {
	return t.dev.WithContext(func() error {
		return t.blas.GemmEx(cublas.OpT, cublas.OpN, int32(N), int32(M), int32(K),
			cublas.Float32Scalar(alpha), B, cublas.R32F, int32(K),
			A, cublas.R32F, int32(K), cublas.Float32Scalar(beta),
			C, cublas.R32F, int32(N), cublas.Compute32FFastTF32, cublas.GemmDfalt)
	})
}

// gemmNN_TF32 computes row-major FP32 C[M, N] = alpha * A[M, K] @ B[K, N] + beta * C using TF32.
func (t *BF16Trainer) gemmNN_TF32(C, A, B driver.DevicePtr, M, N, K int, alpha, beta float32) error {
	return t.dev.WithContext(func() error {
		return t.blas.GemmEx(cublas.OpN, cublas.OpN, int32(N), int32(M), int32(K),
			cublas.Float32Scalar(alpha), B, cublas.R32F, int32(N),
			A, cublas.R32F, int32(K), cublas.Float32Scalar(beta),
			C, cublas.R32F, int32(N), cublas.Compute32FFastTF32, cublas.GemmDfalt)
	})
}

// --- Kernel launch helpers ---

func (t *BF16Trainer) launchElem(name string, n int, args ...any) error {
	if n <= 0 {
		return nil
	}
	const block = 256
	grid := uint32((n + block - 1) / block)
	return t.launch1D(name, grid, block, args...)
}

func (t *BF16Trainer) launch1D(name string, gridX, blockX uint32, args ...any) error {
	return t.launch2D(name, gridX, 1, blockX, args...)
}

func (t *BF16Trainer) launch1DSmem(name string, gridX, blockX, smemBytes uint32, args ...any) error {
	return t.launch2DSmem(name, gridX, 1, blockX, smemBytes, args...)
}

func (t *BF16Trainer) launch2DSmem(name string, gridX, gridY, blockX, smemBytes uint32, args ...any) error {
	k, ok := t.fn[name]
	if !ok {
		return fmt.Errorf("qwen3: unknown bf16 kernel %s", name)
	}
	ptrs, err := packKernelArgs(args)
	if err != nil {
		return fmt.Errorf("qwen3: %s: %w", name, err)
	}
	return k.LaunchRaw([3]uint32{gridX, gridY, 1}, [3]uint32{blockX, 1, 1}, smemBytes, t.stream.Raw(), ptrs)
}

func (t *BF16Trainer) launch2D(name string, gridX, gridY, blockX uint32, args ...any) error {
	k, ok := t.fn[name]
	if !ok {
		return fmt.Errorf("qwen3: unknown bf16 kernel %s", name)
	}
	ptrs, err := packKernelArgs(args)
	if err != nil {
		return fmt.Errorf("qwen3: %s: %w", name, err)
	}
	return k.LaunchRaw([3]uint32{gridX, gridY, 1}, [3]uint32{blockX, 1, 1}, 0, t.stream.Raw(), ptrs)
}

// WindowBits computes per-token cross-entropy in bits on the GPU in chunks
// using BF16 Tensor Core GEMMs and FlashAttention-2, copying only len(targets)
// float64 values to the host. Matches the score.BitsScorer optional interface.
func (t *BF16Trainer) WindowBits(x []int32, posStart int, targets []int32) ([]float64, error) {
	T := len(x)
	if T == 0 {
		return nil, fmt.Errorf("qwen3: empty input x")
	}
	M := len(targets)
	if posStart < 0 || posStart+M > T {
		return nil, fmt.Errorf("qwen3: invalid posStart=%d len(targets)=%d for T=%d", posStart, M, T)
	}
	if M == 0 {
		return nil, nil
	}
	if err := t.ensureRoPE(max(T, t.cfg.SeqLen)); err != nil {
		return nil, err
	}
	if err := t.ensureEvalScratch(T); err != nil {
		return nil, err
	}
	if err := t.ensureEvalBufs(max(T, M)); err != nil {
		return nil, err
	}
	if err := t.uploadMicrobatchMeta(x, 1, T); err != nil {
		return nil, err
	}
	if err := t.forwardHidden(1, T); err != nil {
		return nil, err
	}

	D := t.cfg.Hidden
	V := t.cfg.Vocab
	sc := t.scratch
	eb := t.evalBufs
	wHead16 := t.paramsBF16["lm_head.weight"]

	if err := eb.dBad.MemsetAsync(0, t.stream); err != nil {
		return nil, err
	}

	var bits []float64
	if D == 512 {
		if err := eb.dTargets.Slice(0, M).CopyFromHost(targets); err != nil {
			return nil, err
		}
		hSlice := sc.hFinal.Slice(posStart*D, (posStart+M)*D)
		if err := t.launch1DSmem("qwen3_bf16_cce_fwd_bits", uint32((M+63)/64), 256, bf16EvalCCESmemBytes,
			eb.dBits.Ptr(), eb.dBad.Ptr(), hSlice.Ptr(), wHead16.Ptr(), eb.dTargets.Ptr(),
			int32(M), int32(V)); err != nil {
			return nil, err
		}
		if err := t.stream.Synchronize(context.Background()); err != nil {
			return nil, err
		}
		bits = make([]float64, M)
		if err := eb.dBits.Slice(0, M).CopyToHost(bits); err != nil {
			return nil, err
		}
	} else {
		var err error
		bits, err = t.windowBitsMaterialized(posStart, targets)
		if err != nil {
			return nil, err
		}
	}
	var bad [1]int32
	if err := eb.dBad.CopyToHost(bad[:]); err != nil {
		return nil, err
	}
	if bad[0] != 0 {
		return nil, fmt.Errorf("qwen3: non-finite logit detected during BF16 WindowBits")
	}
	return bits, nil
}

// MaxLogitDiff computes max_{0 <= t < prefixLen, 0 <= v < V} |logits(x2)[t,v] - logits(x1)[t,v]|
// on the GPU. Caches h(x1) across calls with identical x1 and fast-paths when
// the BF16 hidden states match bit-for-bit over [0:prefixLen]. Matches the
// score.CausalChecker optional interface.
func (t *BF16Trainer) MaxLogitDiff(x1, x2 []int32, prefixLen int) (float64, error) {
	if prefixLen <= 0 || prefixLen > len(x1) || prefixLen > len(x2) {
		return 0, fmt.Errorf("qwen3: invalid prefixLen=%d for len(x1)=%d len(x2)=%d", prefixLen, len(x1), len(x2))
	}
	D := t.cfg.Hidden
	V := t.cfg.Vocab
	maxT := max(len(x1), len(x2))

	if err := t.ensureRoPE(max(maxT, t.cfg.SeqLen)); err != nil {
		return 0, err
	}
	if err := t.ensureEvalScratch(maxT); err != nil {
		return 0, err
	}
	if err := t.ensureEvalBufs(maxT); err != nil {
		return 0, err
	}
	eb := t.evalBufs

	if !t.evalCacheMatches(x1) {
		if err := t.uploadMicrobatchMeta(x1, 1, len(x1)); err != nil {
			return 0, err
		}
		if err := t.forwardHidden(1, len(x1)); err != nil {
			return 0, err
		}
		if err := eb.h1Cache.Slice(0, len(x1)*D).CopyDeviceToDeviceAsync(t.scratch.hFinal.Slice(0, len(x1)*D), t.stream); err != nil {
			return 0, err
		}
		if err := t.stream.Synchronize(context.Background()); err != nil {
			return 0, err
		}
		t.setEvalCache(x1)
	}

	if err := t.uploadMicrobatchMeta(x2, 1, len(x2)); err != nil {
		return 0, err
	}
	if err := t.forwardHidden(1, len(x2)); err != nil {
		return 0, err
	}

	// Fast path: if BF16 hidden states over [0:prefixLen] are bit-identical,
	// logits(x1) and logits(x2) are necessarily identical without [chunk, V] GEMMs.
	if err := eb.dMaxBits.MemsetAsync(0, t.stream); err != nil {
		return 0, err
	}
	nHidden := prefixLen * D
	blocks := min(256, (nHidden+255)/256)
	if err := t.launch1D("qwen3_bf16_max_abs_diff_u16", uint32(blocks), 256,
		eb.dMaxBits.Ptr(), eb.h1Cache.Ptr(), t.scratch.hFinal.Ptr(), int32(nHidden)); err != nil {
		return 0, err
	}
	if err := t.stream.Synchronize(context.Background()); err != nil {
		return 0, err
	}
	var hostBits [1]uint32
	if err := eb.dMaxBits.CopyToHost(hostBits[:]); err != nil {
		return 0, err
	}
	if hostBits[0] == 0 {
		return 0.0, nil
	}

	// Hidden states differ: compute exact max logit diff over [0:prefixLen].
	if err := eb.dMaxBits.MemsetAsync(0, t.stream); err != nil {
		return 0, err
	}
	sc := t.scratch
	wHead16 := t.paramsBF16["lm_head.weight"]
	chunk := min(t.opt.CEChunk, prefixLen)
	lg1Buf, err := cuda.Alloc[float32](t.dev, chunk*V)
	if err != nil {
		return 0, err
	}
	defer lg1Buf.Close()
	lg2Buf, err := cuda.Alloc[float32](t.dev, chunk*V)
	if err != nil {
		return 0, err
	}
	defer lg2Buf.Close()

	for i := 0; i < prefixLen; i += chunk {
		end := min(i+chunk, prefixLen)
		m := end - i
		lg1 := lg1Buf.Slice(0, m*V)
		lg2 := lg2Buf.Slice(0, m*V)
		if err := t.gemmNT_BF16_F32(lg1.Ptr(), eb.h1Cache.Slice(i*D, end*D).Ptr(), wHead16.Ptr(), m, V, D, 1.0, 0.0); err != nil {
			return 0, err
		}
		if err := t.gemmNT_BF16_F32(lg2.Ptr(), sc.hFinal.Slice(i*D, end*D).Ptr(), wHead16.Ptr(), m, V, D, 1.0, 0.0); err != nil {
			return 0, err
		}
		n := m * V
		lBlocks := min(256, (n+255)/256)
		if err := t.launch1D("qwen3_bf16_max_abs_diff_f32", uint32(lBlocks), 256,
			eb.dMaxBits.Ptr(), lg1.Ptr(), lg2.Ptr(), int32(n)); err != nil {
			return 0, err
		}
	}
	if err := t.stream.Synchronize(context.Background()); err != nil {
		return 0, err
	}
	if err := eb.dMaxBits.CopyToHost(hostBits[:]); err != nil {
		return 0, err
	}
	return float64(math.Float32frombits(hostBits[0])), nil
}

// Keep unsafe referenced for potential future pointer helpers.
var _ = unsafe.Pointer(nil)
