package qwen3

import (
	"context"
	"errors"
	"fmt"
	"math"
	"unsafe"

	"github.com/tmc/lib/nvidia/cublas"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/graph"
)

// CUDATrainer executes Qwen3 forward, backward, and MuonH/AdamH/Adam
// optimization on a CUDA GPU in FP32 using cuBLAS and NVRTC kernels.
type CUDATrainer struct {
	dev        *cuda.Device
	stream     *cuda.Stream
	greenParts *graph.Partitions
	blas       cublas.Handle
	mod        *cuda.Module
	fn         map[string]*cuda.Kernel

	cfg Config
	opt OptimizerConfig
	mut Mutation

	specs []TensorSpec

	// Persistent GPU buffers (weights, grads, optimizer state).
	params  map[string]cuda.Slice[float32]
	grads   map[string]cuda.Slice[float32]
	muonBuf map[string]cuda.Slice[float32]
	headMu  cuda.Slice[float32]
	headNu  cuda.Slice[float32]
	adamM   map[string]cuda.Slice[float32]
	adamV   map[string]cuda.Slice[float32]
	scalarD cuda.Slice[float64] // 1-element double accumulator for norms & loss

	// RoPE tables on GPU.
	ropeCos cuda.Slice[float32]
	ropeSin cuda.Slice[float32]
	ropeLen int

	// Cached scratch buffers sized for (allocB, allocT).
	allocB  int
	allocT  int
	scratch *cudaScratch

	step   int
	closed bool
}

type cudaLayerActs struct {
	xIn     cuda.Slice[float32]
	h1      cuda.Slice[float32]
	h1Rstd  cuda.Slice[float32]
	qRaw    cuda.Slice[float32]
	kRaw    cuda.Slice[float32]
	v       cuda.Slice[float32]
	qRstd   cuda.Slice[float32]
	kRstd   cuda.Slice[float32]
	qNormed cuda.Slice[float32]
	kNormed cuda.Slice[float32]
	qRot    cuda.Slice[float32]
	kRot    cuda.Slice[float32]
	attnOut cuda.Slice[float32]
	attnLSE cuda.Slice[float32]
	a       cuda.Slice[float32]
	aRstd   cuda.Slice[float32]
	x1      cuda.Slice[float32]
	h2      cuda.Slice[float32]
	h2Rstd  cuda.Slice[float32]
	gate    cuda.Slice[float32]
	up      cuda.Slice[float32]
	act     cuda.Slice[float32]
	m       cuda.Slice[float32]
	mRstd   cuda.Slice[float32]
}

type cudaScratch struct {
	ids       cuda.Slice[int32]
	tgt       cuda.Slice[int32]
	wMask     cuda.Slice[float32]
	docStart  cuda.Slice[int32]
	docEnd    cuda.Slice[int32]
	layers    []cudaLayerActs
	xFinal    cuda.Slice[float32]
	hFinal    cuda.Slice[float32]
	finalRstd cuda.Slice[float32]
	logits    cuda.Slice[float32]
	dlogits   cuda.Slice[float32]
	gh        cuda.Slice[float32]
	// Backward temporaries (reused across layers).
	dx       cuda.Slice[float32]
	dxNext   cuda.Slice[float32]
	dm       cuda.Slice[float32]
	dact     cuda.Slice[float32]
	dgate    cuda.Slice[float32]
	dup      cuda.Slice[float32]
	dh2      cuda.Slice[float32]
	da       cuda.Slice[float32]
	dAttnOut cuda.Slice[float32]
	attnD    cuda.Slice[float32]
	dqRot    cuda.Slice[float32]
	dkRot    cuda.Slice[float32]
	dv       cuda.Slice[float32]
	dqNormed cuda.Slice[float32]
	dkNormed cuda.Slice[float32]
	dqRaw    cuda.Slice[float32]
	dkRaw    cuda.Slice[float32]
	dh1      cuda.Slice[float32]
	tmpNorm  cuda.Slice[float32]
}

// Both CUDA attention implementations use 64 threads with four
// elements per thread for the variable-length attention kernels.
func (c Config) validateCUDA() error {
	if err := c.Validate(); err != nil {
		return err
	}
	if c.HeadDim > 256 {
		return fmt.Errorf("qwen3: CUDA attention supports head_dim up to 256, got %d", c.HeadDim)
	}
	return nil
}

// NewCUDATrainer compiles the Qwen3 CUDA kernels for dev, initializes cuBLAS
// in strict FP32 (DefaultMath, no TF32), and uploads w to the GPU.
// The CUDA attention kernels support head dimensions up to 256.
func NewCUDATrainer(dev *cuda.Device, cfg Config, opt OptimizerConfig, w *Weights, mut Mutation) (*CUDATrainer, error) {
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
		// DefaultMath disables TF32 tensor core rounding for exact FP32 Tier 1 match.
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
	cm, err := nvrtc.Compile(
		cudaKernelSource,
		nvrtc.WithPhysicalArch(major, minor),
		nvrtc.WithNoToolkitIncludes(),
	)
	if err != nil {
		_ = blas.Close()
		closeStreamAndGreen()
		return nil, fmt.Errorf("qwen3: nvrtc compile: %w", err)
	}
	mod, err := cm.LoadModule(dev)
	if err != nil {
		_ = blas.Close()
		closeStreamAndGreen()
		return nil, fmt.Errorf("qwen3: load module: %w", err)
	}
	fns := make(map[string]*cuda.Kernel, len(cudaKernelNames))
	for _, name := range cudaKernelNames {
		k, ferr := mod.Function(name)
		if ferr != nil {
			_ = mod.Close()
			_ = blas.Close()
			closeStreamAndGreen()
			return nil, fmt.Errorf("qwen3: function %s: %w", name, ferr)
		}
		fns[name] = k
	}

	t := &CUDATrainer{
		dev:        dev,
		stream:     stream,
		greenParts: greenParts,
		blas:       blas,
		mod:        mod,
		fn:         fns,
		cfg:        cfg,
		opt:        opt,
		mut:        mut,
		specs:      TensorSpecs(cfg),
		params:     make(map[string]cuda.Slice[float32]),
		grads:      make(map[string]cuda.Slice[float32]),
		muonBuf:    make(map[string]cuda.Slice[float32]),
		adamM:      make(map[string]cuda.Slice[float32]),
		adamV:      make(map[string]cuda.Slice[float32]),
	}

	cleanupOnErr := func() { _ = t.Close() }

	t.scalarD, err = cuda.Alloc[float64](dev, 1)
	if err != nil {
		cleanupOnErr()
		return nil, fmt.Errorf("qwen3: alloc scalar: %w", err)
	}

	for _, s := range t.specs {
		n := s.Numel()
		p, err := cuda.Alloc[float32](dev, n)
		if err != nil {
			cleanupOnErr()
			return nil, fmt.Errorf("qwen3: alloc param %s: %w", s.Name, err)
		}
		hostP, _ := w.Tensor(s.Name)
		if err := p.CopyFromHost(hostP); err != nil {
			_ = p.Close()
			cleanupOnErr()
			return nil, fmt.Errorf("qwen3: upload param %s: %w", s.Name, err)
		}
		t.params[s.Name] = p

		g, err := cuda.Alloc[float32](dev, n)
		if err != nil {
			cleanupOnErr()
			return nil, fmt.Errorf("qwen3: alloc grad %s: %w", s.Name, err)
		}
		t.grads[s.Name] = g

		switch s.Group {
		case GroupMuon:
			b, err := allocZeroF32(dev, stream, n)
			if err != nil {
				cleanupOnErr()
				return nil, fmt.Errorf("qwen3: alloc muon buf %s: %w", s.Name, err)
			}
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
			t.adamM[s.Name] = m
			t.adamV[s.Name] = v
		}
	}

	if err := t.stream.Synchronize(context.Background()); err != nil {
		cleanupOnErr()
		return nil, fmt.Errorf("qwen3: init sync: %w", err)
	}
	return t, nil
}

// Close releases all GPU memory, cuBLAS handle, module, and stream owned by t.
func (t *CUDATrainer) Close() error {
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
	closeI32 := func(s cuda.Slice[int32]) {
		if s.Len() > 0 {
			if err := s.Close(); err != nil {
				errs = append(errs, err)
			}
		}
	}
	t.freeScratch(closeF32, closeI32)
	closeF32(t.ropeCos)
	closeF32(t.ropeSin)
	closeF32(t.headMu)
	closeF32(t.headNu)
	if t.scalarD.Len() > 0 {
		if err := t.scalarD.Close(); err != nil {
			errs = append(errs, err)
		}
	}
	for _, s := range t.params {
		closeF32(s)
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

func (t *CUDATrainer) freeScratch(closeF32 func(cuda.Slice[float32]), closeI32 func(cuda.Slice[int32])) {
	if t.scratch == nil {
		return
	}
	sc := t.scratch
	closeI32(sc.ids)
	closeI32(sc.tgt)
	closeF32(sc.wMask)
	closeI32(sc.docStart)
	closeI32(sc.docEnd)
	for _, la := range sc.layers {
		closeF32(la.xIn)
		closeF32(la.h1)
		closeF32(la.h1Rstd)
		closeF32(la.qRaw)
		closeF32(la.kRaw)
		closeF32(la.v)
		closeF32(la.qRstd)
		closeF32(la.kRstd)
		closeF32(la.qNormed)
		closeF32(la.kNormed)
		closeF32(la.qRot)
		closeF32(la.kRot)
		closeF32(la.attnOut)
		closeF32(la.attnLSE)
		closeF32(la.a)
		closeF32(la.aRstd)
		closeF32(la.x1)
		closeF32(la.h2)
		closeF32(la.h2Rstd)
		closeF32(la.gate)
		closeF32(la.up)
		closeF32(la.act)
		closeF32(la.m)
		closeF32(la.mRstd)
	}
	closeF32(sc.xFinal)
	closeF32(sc.hFinal)
	closeF32(sc.finalRstd)
	closeF32(sc.logits)
	closeF32(sc.dlogits)
	closeF32(sc.gh)
	closeF32(sc.dx)
	closeF32(sc.dxNext)
	closeF32(sc.dm)
	closeF32(sc.dact)
	closeF32(sc.dgate)
	closeF32(sc.dup)
	closeF32(sc.dh2)
	closeF32(sc.da)
	closeF32(sc.dAttnOut)
	closeF32(sc.attnD)
	closeF32(sc.dqRot)
	closeF32(sc.dkRot)
	closeF32(sc.dv)
	closeF32(sc.dqNormed)
	closeF32(sc.dkNormed)
	closeF32(sc.dqRaw)
	closeF32(sc.dkRaw)
	closeF32(sc.dh1)
	closeF32(sc.tmpNorm)
	t.scratch = nil
	t.allocB = 0
	t.allocT = 0
}

func (t *CUDATrainer) ensureRoPE(T int) error {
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

func (t *CUDATrainer) ensureScratch(B, T int) error {
	if t.scratch != nil && t.allocB == B && t.allocT == T {
		return nil
	}
	t.freeScratch(
		func(s cuda.Slice[float32]) {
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
	N := B * T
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
		var s cuda.Slice[float32]
		s, err = cuda.Alloc[float32](t.dev, n)
		return s
	}
	allocI := func(n int) cuda.Slice[int32] {
		if err != nil {
			return cuda.Slice[int32]{}
		}
		var s cuda.Slice[int32]
		s, err = cuda.Alloc[int32](t.dev, n)
		return s
	}

	sc := &cudaScratch{
		ids:       allocI(N),
		tgt:       allocI(N),
		wMask:     allocF(N),
		docStart:  allocI(N),
		docEnd:    allocI(N),
		layers:    make([]cudaLayerActs, t.cfg.Layers),
		xFinal:    allocF(N * D),
		hFinal:    allocF(N * D),
		finalRstd: allocF(N),
		logits:    allocF(chunk * V),
		dlogits:   allocF(chunk * V),
		gh:        allocF(N * D),
		dx:        allocF(N * D),
		dxNext:    allocF(N * D),
		dm:        allocF(N * D),
		dact:      allocF(N * I),
		dgate:     allocF(N * I),
		dup:       allocF(N * I),
		dh2:       allocF(N * D),
		da:        allocF(N * D),
		dAttnOut:  allocF(N * qDim),
		attnD:     allocF(N * H),
		dqRot:     allocF(N * qDim),
		dkRot:     allocF(N * kvDim),
		dv:        allocF(N * kvDim),
		dqNormed:  allocF(N * qDim),
		dkNormed:  allocF(N * kvDim),
		dqRaw:     allocF(N * qDim),
		dkRaw:     allocF(N * kvDim),
		dh1:       allocF(N * D),
		tmpNorm:   allocF(N * D),
	}
	for l := 0; l < t.cfg.Layers; l++ {
		sc.layers[l] = cudaLayerActs{
			xIn:     allocF(N * D),
			h1:      allocF(N * D),
			h1Rstd:  allocF(N),
			qRaw:    allocF(N * qDim),
			kRaw:    allocF(N * kvDim),
			v:       allocF(N * kvDim),
			qRstd:   allocF(N * H),
			kRstd:   allocF(N * KV),
			qNormed: allocF(N * qDim),
			kNormed: allocF(N * kvDim),
			qRot:    allocF(N * qDim),
			kRot:    allocF(N * kvDim),
			attnOut: allocF(N * qDim),
			attnLSE: allocF(N * H),
			a:       allocF(N * D),
			aRstd:   allocF(N),
			x1:      allocF(N * D),
			h2:      allocF(N * D),
			h2Rstd:  allocF(N),
			gate:    allocF(N * I),
			up:      allocF(N * I),
			act:     allocF(N * I),
			m:       allocF(N * D),
			mRstd:   allocF(N),
		}
	}
	t.scratch = sc
	t.allocB = B
	t.allocT = T
	if err != nil {
		t.freeScratch(
			func(s cuda.Slice[float32]) {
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
		return fmt.Errorf("qwen3: alloc scratch: %w", err)
	}
	return nil
}

// SyncWeightsToHost downloads all current GPU weights into a new host Weights.
func (t *CUDATrainer) SyncWeightsToHost() (*Weights, error) {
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

// Logits computes FP32 next-token logits [B*T, Vocab] on the GPU.
func (t *CUDATrainer) Logits(ids []int32, B, T int) ([]float32, error) {
	if B <= 0 || T <= 0 || len(ids) != B*T {
		return nil, fmt.Errorf("qwen3: invalid ids len %d for B=%d T=%d", len(ids), B, T)
	}
	if err := t.ensureRoPE(T); err != nil {
		return nil, err
	}
	if err := t.ensureScratch(B, T); err != nil {
		return nil, err
	}
	N := B * T
	D := t.cfg.Hidden
	V := t.cfg.Vocab
	sc := t.scratch

	if err := t.uploadBatchMeta(ids, B, T); err != nil {
		return nil, err
	}
	if err := t.forwardHidden(B, T); err != nil {
		return nil, err
	}

	out := make([]float32, N*V)
	chunk := t.opt.CEChunk
	if chunk > N {
		chunk = N
	}
	wHead := t.params["lm_head.weight"]
	for i := 0; i < N; i += chunk {
		end := i + chunk
		if end > N {
			end = N
		}
		m := end - i
		hSlice := sc.hFinal.Slice(i*D, end*D)
		lgSlice := sc.logits.Slice(0, m*V)
		if err := t.gemmNT(lgSlice.Ptr(), hSlice.Ptr(), wHead.Ptr(), m, V, D, 1.0, 0.0); err != nil {
			return nil, err
		}
		if err := t.stream.Synchronize(context.Background()); err != nil {
			return nil, err
		}
		if err := lgSlice.CopyToHost(out[i*V : end*V]); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// Step executes one full forward + backward + MuonH/AdamH/Adam optimizer step
// on the GPU and returns scalar diagnostics.
func (t *CUDATrainer) Step(ids []int32, B, T int, lr, adamLR float32) (StepStats, error) {
	if B <= 0 || T <= 0 || len(ids) != B*T {
		return StepStats{}, fmt.Errorf("qwen3: invalid ids len %d for B=%d T=%d", len(ids), B, T)
	}
	if err := t.ensureRoPE(T); err != nil {
		return StepStats{}, err
	}
	if err := t.ensureScratch(B, T); err != nil {
		return StepStats{}, err
	}
	N := B * T
	D := t.cfg.Hidden
	V := t.cfg.Vocab
	sc := t.scratch

	if err := t.uploadBatchMeta(ids, B, T); err != nil {
		return StepStats{}, err
	}
	// Zero all parameter gradients.
	for _, s := range t.specs {
		if err := t.grads[s.Name].MemsetAsync(0, t.stream); err != nil {
			return StepStats{}, err
		}
	}

	// Forward through embed + layers + final RMSNorm.
	if err := t.forwardHidden(B, T); err != nil {
		return StepStats{}, err
	}

	// Chunked cross-entropy forward + backward.
	if err := t.scalarD.MemsetAsync(0, t.stream); err != nil {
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
	wHead := t.params["lm_head.weight"]
	gHead := t.grads["lm_head.weight"]
	for i := 0; i < N; i += chunk {
		end := i + chunk
		if end > N {
			end = N
		}
		m := end - i
		hSlice := sc.hFinal.Slice(i*D, end*D)
		lgSlice := sc.logits.Slice(0, m*V)
		dlSlice := sc.dlogits.Slice(0, m*V)
		tgtSlice := sc.tgt.Slice(i, end)
		wmSlice := sc.wMask.Slice(i, end)
		ghSlice := sc.gh.Slice(i*D, end*D)

		if err := t.gemmNT(lgSlice.Ptr(), hSlice.Ptr(), wHead.Ptr(), m, V, D, 1.0, 0.0); err != nil {
			return StepStats{}, err
		}
		if err := t.launch1D("qwen3_ce_chunk_fwd_bwd", uint32(m), 256,
			dlSlice.Ptr(), t.scalarD.Ptr(), lgSlice.Ptr(), tgtSlice.Ptr(), wmSlice.Ptr(),
			int32(m), int32(V), invN); err != nil {
			return StepStats{}, err
		}
		// gHead += dl^T @ hSlice ([V, m] @ [m, D] -> [V, D])
		if err := t.gemmTN(gHead.Ptr(), dlSlice.Ptr(), hSlice.Ptr(), V, D, m, 1.0, 1.0); err != nil {
			return StepStats{}, err
		}
		// ghSlice = dl @ wHead ([m, V] @ [V, D] -> [m, D])
		if err := t.gemmNN(ghSlice.Ptr(), dlSlice.Ptr(), wHead.Ptr(), m, D, V, 1.0, 0.0); err != nil {
			return StepStats{}, err
		}
	}

	var lossSumHost [1]float64
	if err := t.stream.Synchronize(context.Background()); err != nil {
		return StepStats{}, err
	}
	if err := t.scalarD.CopyToHost(lossSumHost[:]); err != nil {
		return StepStats{}, err
	}
	loss := float32(lossSumHost[0]) * invN

	// Backward through final RMSNorm.
	if err := t.launch1D("qwen3_rmsnorm_bwd", uint32(N), 256,
		sc.dx.Ptr(), t.grads["norm"].Ptr(), sc.gh.Ptr(), sc.xFinal.Ptr(), t.params["norm"].Ptr(), sc.finalRstd.Ptr(),
		int32(N), int32(D)); err != nil {
		return StepStats{}, err
	}

	// Backward through layers in reverse.
	for l := t.cfg.Layers - 1; l >= 0; l-- {
		if err := t.blockBwdGPU(l, B, T); err != nil {
			return StepStats{}, err
		}
	}

	// Backward through embedding.
	if err := t.launchElem("qwen3_embed_bwd", N*D,
		t.grads["embed.weight"].Ptr(), sc.dx.Ptr(), sc.ids.Ptr(), int32(N), int32(D)); err != nil {
		return StepStats{}, err
	}

	// Optimizer step.
	t.step++
	gnMuon, gnHead, gnAdam, err := t.optimizerStepGPU(lr, adamLR)
	if err != nil {
		return StepStats{}, err
	}
	if err := t.stream.Synchronize(context.Background()); err != nil {
		return StepStats{}, err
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

func (t *CUDATrainer) uploadBatchMeta(ids []int32, B, T int) error {
	N := B * T
	sc := t.scratch
	cu, _ := DocBoundariesWithEOS(ids, B, T, t.cfg.EffectiveEOSID(), t.mut.DisableDocBoundaryReset)

	docStart := make([]int32, N)
	docEnd := make([]int32, N)
	for s := 0; s+1 < len(cu); s++ {
		st, en := cu[s], cu[s+1]
		for tok := st; tok < en; tok++ {
			docStart[tok] = st
			docEnd[tok] = en
		}
	}

	tgt := make([]int32, N)
	wMask := make([]float32, N)
	for b := 0; b < B; b++ {
		base := b * T
		for pos := 0; pos < T; pos++ {
			if pos+1 < T {
				tgt[base+pos] = ids[base+pos+1]
				wMask[base+pos] = 1.0
			} else {
				tgt[base+pos] = ids[base]
				wMask[base+pos] = 0.0
			}
		}
	}

	// A green-context stream is created with StreamNonBlocking, so legacy-stream
	// CopyFromHost (cuMemcpyHtoD) does not implicitly wait for prior kernels on
	// t.stream. Drain t.stream before overwriting metadata buffers.
	if t.greenParts != nil {
		if err := t.stream.Synchronize(context.Background()); err != nil {
			return err
		}
	}

	if err := sc.ids.CopyFromHost(ids); err != nil {
		return err
	}
	if err := sc.tgt.CopyFromHost(tgt); err != nil {
		return err
	}
	if err := sc.wMask.CopyFromHost(wMask); err != nil {
		return err
	}
	if err := sc.docStart.CopyFromHost(docStart); err != nil {
		return err
	}
	if err := sc.docEnd.CopyFromHost(docEnd); err != nil {
		return err
	}
	return nil
}

func (t *CUDATrainer) forwardHidden(B, T int) error {
	N := B * T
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

	// Embed -> layers[0].xIn
	if err := t.launchElem("qwen3_embed_fwd", N*D,
		sc.layers[0].xIn.Ptr(), t.params["embed.weight"].Ptr(), sc.ids.Ptr(), int32(N), int32(D)); err != nil {
		return err
	}

	for l := 0; l < t.cfg.Layers; l++ {
		la := &sc.layers[l]
		pfx := fmt.Sprintf("layers.%d.", l)

		if err := t.launch1D("qwen3_rmsnorm_fwd", uint32(N), 256,
			la.h1.Ptr(), la.h1Rstd.Ptr(), la.xIn.Ptr(), t.params[pfx+"input_layernorm"].Ptr(),
			int32(N), int32(D), t.cfg.Eps); err != nil {
			return err
		}
		if err := t.gemmNT(la.qRaw.Ptr(), la.h1.Ptr(), t.params[pfx+"q_proj.weight"].Ptr(), N, qDim, D, 1.0, 0.0); err != nil {
			return err
		}
		if err := t.gemmNT(la.kRaw.Ptr(), la.h1.Ptr(), t.params[pfx+"k_proj.weight"].Ptr(), N, kvDim, D, 1.0, 0.0); err != nil {
			return err
		}
		if err := t.gemmNT(la.v.Ptr(), la.h1.Ptr(), t.params[pfx+"v_proj.weight"].Ptr(), N, kvDim, D, 1.0, 0.0); err != nil {
			return err
		}

		if t.mut.DisableQNorm {
			if err := la.qNormed.CopyDeviceToDeviceAsync(la.qRaw, t.stream); err != nil {
				return err
			}
		} else {
			if err := t.launch1D("qwen3_rmsnorm_fwd", uint32(N*H), 256,
				la.qNormed.Ptr(), la.qRstd.Ptr(), la.qRaw.Ptr(), t.params[pfx+"q_norm"].Ptr(),
				int32(N*H), int32(hd), t.cfg.Eps); err != nil {
				return err
			}
		}
		if err := t.launch1D("qwen3_rmsnorm_fwd", uint32(N*KV), 256,
			la.kNormed.Ptr(), la.kRstd.Ptr(), la.kRaw.Ptr(), t.params[pfx+"k_norm"].Ptr(),
			int32(N*KV), int32(hd), t.cfg.Eps); err != nil {
			return err
		}

		if err := t.launchElem("qwen3_rope_apply", N*H*(hd/2),
			la.qRot.Ptr(), la.qNormed.Ptr(), t.ropeCos.Ptr(), t.ropeSin.Ptr(),
			int32(N), int32(T), int32(H), int32(hd), ropeSign); err != nil {
			return err
		}
		if err := t.launchElem("qwen3_rope_apply", N*KV*(hd/2),
			la.kRot.Ptr(), la.kNormed.Ptr(), t.ropeCos.Ptr(), t.ropeSin.Ptr(),
			int32(N), int32(T), int32(KV), int32(hd), ropeSign); err != nil {
			return err
		}

		if err := t.launch2D("qwen3_attn_varlen_fwd", uint32(N), uint32(H), 64,
			la.attnOut.Ptr(), la.attnLSE.Ptr(), la.qRot.Ptr(), la.kRot.Ptr(), la.v.Ptr(), sc.docStart.Ptr(),
			int32(N), int32(H), int32(KV), int32(hd), scale); err != nil {
			return err
		}

		if err := t.gemmNT(la.a.Ptr(), la.attnOut.Ptr(), t.params[pfx+"o_proj.weight"].Ptr(), N, D, qDim, 1.0, 0.0); err != nil {
			return err
		}
		if err := t.launch1D("qwen3_rmsnorm_fwd", uint32(N), 256,
			sc.tmpNorm.Ptr(), la.aRstd.Ptr(), la.a.Ptr(), t.params[pfx+"post_attn_layernorm"].Ptr(),
			int32(N), int32(D), t.cfg.Eps); err != nil {
			return err
		}
		if err := t.launchElem("qwen3_add_f32", N*D, la.x1.Ptr(), la.xIn.Ptr(), sc.tmpNorm.Ptr(), int32(N*D)); err != nil {
			return err
		}

		if err := t.launch1D("qwen3_rmsnorm_fwd", uint32(N), 256,
			la.h2.Ptr(), la.h2Rstd.Ptr(), la.x1.Ptr(), t.params[pfx+"post_attention_layernorm"].Ptr(),
			int32(N), int32(D), t.cfg.Eps); err != nil {
			return err
		}
		if err := t.gemmNT(la.gate.Ptr(), la.h2.Ptr(), t.params[pfx+"gate_proj.weight"].Ptr(), N, I, D, 1.0, 0.0); err != nil {
			return err
		}
		if err := t.gemmNT(la.up.Ptr(), la.h2.Ptr(), t.params[pfx+"up_proj.weight"].Ptr(), N, I, D, 1.0, 0.0); err != nil {
			return err
		}
		if err := t.launchElem("qwen3_swiglu_fwd", N*I, la.act.Ptr(), la.gate.Ptr(), la.up.Ptr(), int32(N*I)); err != nil {
			return err
		}
		if err := t.gemmNT(la.m.Ptr(), la.act.Ptr(), t.params[pfx+"down_proj.weight"].Ptr(), N, D, I, 1.0, 0.0); err != nil {
			return err
		}
		if err := t.launch1D("qwen3_rmsnorm_fwd", uint32(N), 256,
			sc.tmpNorm.Ptr(), la.mRstd.Ptr(), la.m.Ptr(), t.params[pfx+"post_mlp_layernorm"].Ptr(),
			int32(N), int32(D), t.cfg.Eps); err != nil {
			return err
		}

		nextX := sc.xFinal
		if l+1 < t.cfg.Layers {
			nextX = sc.layers[l+1].xIn
		}
		if err := t.launchElem("qwen3_add_f32", N*D, nextX.Ptr(), la.x1.Ptr(), sc.tmpNorm.Ptr(), int32(N*D)); err != nil {
			return err
		}
	}

	// Final RMSNorm.
	return t.launch1D("qwen3_rmsnorm_fwd", uint32(N), 256,
		sc.hFinal.Ptr(), sc.finalRstd.Ptr(), sc.xFinal.Ptr(), t.params["norm"].Ptr(),
		int32(N), int32(D), t.cfg.Eps)
}

func (t *CUDATrainer) blockBwdGPU(l, B, T int) error {
	N := B * T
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

	// post_mlp_layernorm backward: sc.dx -> sc.dm
	if err := t.launch1D("qwen3_rmsnorm_bwd", uint32(N), 256,
		sc.dm.Ptr(), t.grads[pfx+"post_mlp_layernorm"].Ptr(), sc.dx.Ptr(), la.m.Ptr(),
		t.params[pfx+"post_mlp_layernorm"].Ptr(), la.mRstd.Ptr(), int32(N), int32(D)); err != nil {
		return err
	}
	// down_proj backward
	if err := t.gemmTN(t.grads[pfx+"down_proj.weight"].Ptr(), sc.dm.Ptr(), la.act.Ptr(), D, I, N, 1.0, 1.0); err != nil {
		return err
	}
	if err := t.gemmNN(sc.dact.Ptr(), sc.dm.Ptr(), t.params[pfx+"down_proj.weight"].Ptr(), N, I, D, 1.0, 0.0); err != nil {
		return err
	}
	// SwiGLU backward
	if err := t.launchElem("qwen3_swiglu_bwd", N*I,
		sc.dgate.Ptr(), sc.dup.Ptr(), sc.dact.Ptr(), la.gate.Ptr(), la.up.Ptr(), int32(N*I)); err != nil {
		return err
	}
	// gate_proj & up_proj backward
	if err := t.gemmTN(t.grads[pfx+"gate_proj.weight"].Ptr(), sc.dgate.Ptr(), la.h2.Ptr(), I, D, N, 1.0, 1.0); err != nil {
		return err
	}
	if err := t.gemmTN(t.grads[pfx+"up_proj.weight"].Ptr(), sc.dup.Ptr(), la.h2.Ptr(), I, D, N, 1.0, 1.0); err != nil {
		return err
	}
	if err := t.gemmNN(sc.dh2.Ptr(), sc.dgate.Ptr(), t.params[pfx+"gate_proj.weight"].Ptr(), N, D, I, 1.0, 0.0); err != nil {
		return err
	}
	if err := t.gemmNN(sc.dh2.Ptr(), sc.dup.Ptr(), t.params[pfx+"up_proj.weight"].Ptr(), N, D, I, 1.0, 1.0); err != nil {
		return err
	}
	// post_attention_layernorm backward -> sc.dxNext, then add residual sc.dx -> dx1 (in sc.dxNext)
	if err := t.launch1D("qwen3_rmsnorm_bwd", uint32(N), 256,
		sc.dxNext.Ptr(), t.grads[pfx+"post_attention_layernorm"].Ptr(), sc.dh2.Ptr(), la.x1.Ptr(),
		t.params[pfx+"post_attention_layernorm"].Ptr(), la.h2Rstd.Ptr(), int32(N), int32(D)); err != nil {
		return err
	}
	if err := t.launchElem("qwen3_add_inplace_f32", N*D, sc.dxNext.Ptr(), sc.dx.Ptr(), int32(N*D)); err != nil {
		return err
	}

	// post_attn_layernorm backward: dx1 (sc.dxNext) -> sc.da
	if err := t.launch1D("qwen3_rmsnorm_bwd", uint32(N), 256,
		sc.da.Ptr(), t.grads[pfx+"post_attn_layernorm"].Ptr(), sc.dxNext.Ptr(), la.a.Ptr(),
		t.params[pfx+"post_attn_layernorm"].Ptr(), la.aRstd.Ptr(), int32(N), int32(D)); err != nil {
		return err
	}
	// o_proj backward
	if err := t.gemmTN(t.grads[pfx+"o_proj.weight"].Ptr(), sc.da.Ptr(), la.attnOut.Ptr(), D, qDim, N, 1.0, 1.0); err != nil {
		return err
	}
	if err := t.gemmNN(sc.dAttnOut.Ptr(), sc.da.Ptr(), t.params[pfx+"o_proj.weight"].Ptr(), N, qDim, D, 1.0, 0.0); err != nil {
		return err
	}

	// Attention backward: D, dQ, dKV
	if err := t.launch2D("qwen3_attn_varlen_bwd_d", uint32(N), uint32(H), 64,
		sc.attnD.Ptr(), sc.dAttnOut.Ptr(), la.attnOut.Ptr(), int32(N), int32(H), int32(hd)); err != nil {
		return err
	}
	if err := t.launch2D("qwen3_attn_varlen_bwd_dq", uint32(N), uint32(H), 64,
		sc.dqRot.Ptr(), sc.dAttnOut.Ptr(), la.qRot.Ptr(), la.kRot.Ptr(), la.v.Ptr(),
		la.attnLSE.Ptr(), sc.attnD.Ptr(), sc.docStart.Ptr(),
		int32(N), int32(H), int32(KV), int32(hd), scale); err != nil {
		return err
	}
	if err := t.launch2D("qwen3_attn_varlen_bwd_dkv", uint32(N), uint32(KV), 64,
		sc.dkRot.Ptr(), sc.dv.Ptr(), sc.dAttnOut.Ptr(), la.qRot.Ptr(), la.kRot.Ptr(), la.v.Ptr(),
		la.attnLSE.Ptr(), sc.attnD.Ptr(), sc.docEnd.Ptr(),
		int32(N), int32(H), int32(KV), int32(hd), scale); err != nil {
		return err
	}

	// RoPE backward
	if err := t.launchElem("qwen3_rope_apply", N*H*(hd/2),
		sc.dqNormed.Ptr(), sc.dqRot.Ptr(), t.ropeCos.Ptr(), t.ropeSin.Ptr(),
		int32(N), int32(T), int32(H), int32(hd), ropeBwdSign); err != nil {
		return err
	}
	if err := t.launchElem("qwen3_rope_apply", N*KV*(hd/2),
		sc.dkNormed.Ptr(), sc.dkRot.Ptr(), t.ropeCos.Ptr(), t.ropeSin.Ptr(),
		int32(N), int32(T), int32(KV), int32(hd), ropeBwdSign); err != nil {
		return err
	}

	// Q/K per-head RMSNorm backward
	if t.mut.DisableQNorm {
		if err := sc.dqRaw.CopyDeviceToDeviceAsync(sc.dqNormed, t.stream); err != nil {
			return err
		}
	} else {
		if err := t.launch1D("qwen3_rmsnorm_bwd", uint32(N*H), 256,
			sc.dqRaw.Ptr(), t.grads[pfx+"q_norm"].Ptr(), sc.dqNormed.Ptr(), la.qRaw.Ptr(),
			t.params[pfx+"q_norm"].Ptr(), la.qRstd.Ptr(), int32(N*H), int32(hd)); err != nil {
			return err
		}
	}
	if err := t.launch1D("qwen3_rmsnorm_bwd", uint32(N*KV), 256,
		sc.dkRaw.Ptr(), t.grads[pfx+"k_norm"].Ptr(), sc.dkNormed.Ptr(), la.kRaw.Ptr(),
		t.params[pfx+"k_norm"].Ptr(), la.kRstd.Ptr(), int32(N*KV), int32(hd)); err != nil {
		return err
	}

	// Q/K/V projections backward
	if err := t.gemmTN(t.grads[pfx+"q_proj.weight"].Ptr(), sc.dqRaw.Ptr(), la.h1.Ptr(), qDim, D, N, 1.0, 1.0); err != nil {
		return err
	}
	if err := t.gemmTN(t.grads[pfx+"k_proj.weight"].Ptr(), sc.dkRaw.Ptr(), la.h1.Ptr(), kvDim, D, N, 1.0, 1.0); err != nil {
		return err
	}
	if err := t.gemmTN(t.grads[pfx+"v_proj.weight"].Ptr(), sc.dv.Ptr(), la.h1.Ptr(), kvDim, D, N, 1.0, 1.0); err != nil {
		return err
	}
	if err := t.gemmNN(sc.dh1.Ptr(), sc.dqRaw.Ptr(), t.params[pfx+"q_proj.weight"].Ptr(), N, D, qDim, 1.0, 0.0); err != nil {
		return err
	}
	if err := t.gemmNN(sc.dh1.Ptr(), sc.dkRaw.Ptr(), t.params[pfx+"k_proj.weight"].Ptr(), N, D, kvDim, 1.0, 1.0); err != nil {
		return err
	}
	if err := t.gemmNN(sc.dh1.Ptr(), sc.dv.Ptr(), t.params[pfx+"v_proj.weight"].Ptr(), N, D, kvDim, 1.0, 1.0); err != nil {
		return err
	}

	// input_layernorm backward -> sc.dx, then add residual dx1 (sc.dxNext)
	if err := t.launch1D("qwen3_rmsnorm_bwd", uint32(N), 256,
		sc.dx.Ptr(), t.grads[pfx+"input_layernorm"].Ptr(), sc.dh1.Ptr(), la.xIn.Ptr(),
		t.params[pfx+"input_layernorm"].Ptr(), la.h1Rstd.Ptr(), int32(N), int32(D)); err != nil {
		return err
	}
	return t.launchElem("qwen3_add_inplace_f32", N*D, sc.dx.Ptr(), sc.dxNext.Ptr(), int32(N*D))
}

func (t *CUDATrainer) optimizerStepGPU(lr, adamLR float32) (gnMuon, gnHead, gnAdam float32, err error) {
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
	uHead, err := cuda.Alloc[float32](t.dev, nHead)
	if err != nil {
		return 0, 0, 0, err
	}
	defer uHead.Close()
	if err := t.launchElem("qwen3_adamh_dir_f32", nHead,
		t.headMu.Ptr(), t.headNu.Ptr(), uHead.Ptr(), gHead.Ptr(),
		int32(nHead), t.opt.Beta1, t.opt.Beta2, bc1, bc2, t.opt.Eps); err != nil {
		return 0, 0, 0, err
	}
	if err := t.normPreservingInPlaceGPU(wHead, uHead, lr); err != nil {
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
		if err := t.launchElem("qwen3_adam_step_f32", n,
			p.Ptr(), m.Ptr(), v.Ptr(), g.Ptr(),
			int32(n), adamLR, t.opt.Beta1, t.opt.Beta2, bc1, bc2, t.opt.Eps); err != nil {
			return 0, 0, 0, err
		}
	}
	return gnMuon, gnHead, gnAdam, nil
}

func (t *CUDATrainer) clipGroupGPU(group ParamGroup) (float32, error) {
	if err := t.scalarD.MemsetAsync(0, t.stream); err != nil {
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
		if err := t.launch1D("qwen3_sum_sq_f32", uint32(blocks), 256, t.scalarD.Ptr(), g.Ptr(), int32(g.Len())); err != nil {
			return 0, err
		}
	}
	var hostSq [1]float64
	if err := t.stream.Synchronize(context.Background()); err != nil {
		return 0, err
	}
	if err := t.scalarD.CopyToHost(hostSq[:]); err != nil {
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
			if err := t.launchElem("qwen3_scale_f32", g.Len(), g.Ptr(), int32(g.Len()), scale); err != nil {
				return 0, err
			}
		}
	}
	return norm, nil
}

func (t *CUDATrainer) frobNormGPU(x cuda.Slice[float32]) (float32, error) {
	if err := t.scalarD.MemsetAsync(0, t.stream); err != nil {
		return 0, err
	}
	blocks := min(256, (x.Len()+255)/256)
	if blocks < 1 {
		blocks = 1
	}
	if err := t.launch1D("qwen3_sum_sq_f32", uint32(blocks), 256, t.scalarD.Ptr(), x.Ptr(), int32(x.Len())); err != nil {
		return 0, err
	}
	var hostSq [1]float64
	if err := t.stream.Synchronize(context.Background()); err != nil {
		return 0, err
	}
	if err := t.scalarD.CopyToHost(hostSq[:]); err != nil {
		return 0, err
	}
	return float32(math.Sqrt(hostSq[0])), nil
}

func (t *CUDATrainer) normPreservingInPlaceGPU(p, u cuda.Slice[float32], lr float32) error {
	pn, err := t.frobNormGPU(p)
	if err != nil {
		return err
	}
	un, err := t.frobNormGPU(u)
	if err != nil {
		return err
	}
	if un < 1e-10 {
		un = 1e-10
	}
	scale := lr * pn / un
	if err := t.launchElem("qwen3_norm_preserving_step_f32", p.Len(), p.Ptr(), p.Ptr(), u.Ptr(), int32(p.Len()), scale); err != nil {
		return err
	}
	npn, err := t.frobNormGPU(p)
	if err != nil {
		return err
	}
	if npn < 1e-10 {
		npn = 1e-10
	}
	return t.launchElem("qwen3_scale_f32", p.Len(), p.Ptr(), int32(p.Len()), pn/npn)
}

func (t *CUDATrainer) muonStepOneGPU(s TensorSpec, lr float32, nsSteps int) error {
	p := t.params[s.Name]
	g := t.grads[s.Name]
	buf := t.muonBuf[s.Name]
	n := p.Len()
	rows, cols := s.Rows, s.Cols
	trans := rows > cols

	upd, err := cuda.Alloc[float32](t.dev, n)
	if err != nil {
		return err
	}
	defer upd.Close()
	if err := t.launchElem("qwen3_muon_nesterov_f32", n, buf.Ptr(), upd.Ptr(), g.Ptr(), int32(n), t.opt.Momentum); err != nil {
		return err
	}

	var X, Pwork cuda.Slice[float32]
	if trans {
		X, err = cuda.Alloc[float32](t.dev, n)
		if err != nil {
			return err
		}
		defer X.Close()
		Pwork, err = cuda.Alloc[float32](t.dev, n)
		if err != nil {
			return err
		}
		defer Pwork.Close()
		if err := t.launchElem("qwen3_transpose_f32", n, X.Ptr(), upd.Ptr(), int32(rows), int32(cols)); err != nil {
			return err
		}
		if err := t.launchElem("qwen3_transpose_f32", n, Pwork.Ptr(), p.Ptr(), int32(rows), int32(cols)); err != nil {
			return err
		}
		rows, cols = cols, rows
	} else {
		X = upd
		Pwork = p
	}

	// Newton-Schulz orthogonalization on X [rows, cols] with rows <= cols.
	gn, err := t.frobNormGPU(X)
	if err != nil {
		return err
	}
	if err := t.launchElem("qwen3_scale_f32", n, X.Ptr(), int32(n), 1.0/(gn+t.opt.NSEps)); err != nil {
		return err
	}

	A, err := cuda.Alloc[float32](t.dev, rows*rows)
	if err != nil {
		return err
	}
	defer A.Close()
	AA, err := cuda.Alloc[float32](t.dev, rows*rows)
	if err != nil {
		return err
	}
	defer AA.Close()
	Bmat, err := cuda.Alloc[float32](t.dev, rows*rows)
	if err != nil {
		return err
	}
	defer Bmat.Close()
	BX, err := cuda.Alloc[float32](t.dev, n)
	if err != nil {
		return err
	}
	defer BX.Close()

	for iter := 0; iter < nsSteps; iter++ {
		// A = X @ X^T
		if err := t.gemmNT(A.Ptr(), X.Ptr(), X.Ptr(), rows, rows, cols, 1.0, 0.0); err != nil {
			return err
		}
		// AA = A @ A
		if err := t.gemmNN(AA.Ptr(), A.Ptr(), A.Ptr(), rows, rows, rows, 1.0, 0.0); err != nil {
			return err
		}
		// B = b*A + c*AA
		if err := t.launchElem("qwen3_lincomb_f32", rows*rows, Bmat.Ptr(), A.Ptr(), NSCoeffB, AA.Ptr(), NSCoeffC, int32(rows*rows)); err != nil {
			return err
		}
		// BX = B @ X
		if err := t.gemmNN(BX.Ptr(), Bmat.Ptr(), X.Ptr(), rows, cols, rows, 1.0, 0.0); err != nil {
			return err
		}
		// X = a*X + 1.0*BX
		if err := t.launchElem("qwen3_lincomb_f32", n, X.Ptr(), X.Ptr(), NSCoeffA, BX.Ptr(), float32(1.0), int32(n)); err != nil {
			return err
		}
	}

	if err := t.normPreservingInPlaceGPU(Pwork, X, lr); err != nil {
		return err
	}
	if trans {
		if err := t.launchElem("qwen3_transpose_f32", n, p.Ptr(), Pwork.Ptr(), int32(rows), int32(cols)); err != nil {
			return err
		}
	}
	// Synchronize before deferred Close() releases temporary GPU buffers.
	return t.stream.Synchronize(context.Background())
}

// --- cuBLAS row-major GEMM wrappers ---

// gemmNT computes row-major C[M, N] = alpha * A[M, K] @ B[N, K]^T + beta * C.
func (t *CUDATrainer) gemmNT(C, A, B driver.DevicePtr, M, N, K int, alpha, beta float32) error {
	return t.dev.WithContext(func() error {
		return t.blas.Sgemm(cublas.OpT, cublas.OpN, int32(N), int32(M), int32(K),
			&alpha, B, int32(K), A, int32(K), &beta, C, int32(N))
	})
}

// gemmNN computes row-major C[M, N] = alpha * A[M, K] @ B[K, N] + beta * C.
func (t *CUDATrainer) gemmNN(C, A, B driver.DevicePtr, M, N, K int, alpha, beta float32) error {
	return t.dev.WithContext(func() error {
		return t.blas.Sgemm(cublas.OpN, cublas.OpN, int32(N), int32(M), int32(K),
			&alpha, B, int32(N), A, int32(K), &beta, C, int32(N))
	})
}

// gemmTN computes row-major C[M, N] = alpha * A[K, M]^T @ B[K, N] + beta * C.
func (t *CUDATrainer) gemmTN(C, A, B driver.DevicePtr, M, N, K int, alpha, beta float32) error {
	return t.dev.WithContext(func() error {
		return t.blas.Sgemm(cublas.OpN, cublas.OpT, int32(N), int32(M), int32(K),
			&alpha, B, int32(N), A, int32(M), &beta, C, int32(N))
	})
}

// --- Kernel launch helpers ---

func (t *CUDATrainer) launchElem(name string, n int, args ...any) error {
	if n <= 0 {
		return nil
	}
	const block = 256
	grid := uint32((n + block - 1) / block)
	return t.launch1D(name, grid, block, args...)
}

func (t *CUDATrainer) launch1D(name string, gridX, blockX uint32, args ...any) error {
	return t.launch2D(name, gridX, 1, blockX, args...)
}

func (t *CUDATrainer) launch2D(name string, gridX, gridY, blockX uint32, args ...any) error {
	k, ok := t.fn[name]
	if !ok {
		return fmt.Errorf("qwen3: unknown kernel %s", name)
	}
	ptrs, err := packKernelArgs(args)
	if err != nil {
		return fmt.Errorf("qwen3: %s: %w", name, err)
	}
	return k.LaunchRaw([3]uint32{gridX, gridY, 1}, [3]uint32{blockX, 1, 1}, 0, t.stream.Raw(), ptrs)
}

func packKernelArgs(args []any) ([]unsafe.Pointer, error) {
	ptrs := make([]unsafe.Pointer, len(args))
	for i, a := range args {
		switch v := a.(type) {
		case driver.DevicePtr:
			p := v
			ptrs[i] = unsafe.Pointer(&p)
		case int32:
			val := v
			ptrs[i] = unsafe.Pointer(&val)
		case float32:
			val := v
			ptrs[i] = unsafe.Pointer(&val)
		default:
			return nil, fmt.Errorf("unsupported kernel arg %d type %T", i, a)
		}
	}
	return ptrs, nil
}

func allocZeroF32(dev *cuda.Device, stream *cuda.Stream, n int) (cuda.Slice[float32], error) {
	s, err := cuda.Alloc[float32](dev, n)
	if err != nil {
		return cuda.Slice[float32]{}, err
	}
	if err := s.MemsetAsync(0, stream); err != nil {
		_ = s.Close()
		return cuda.Slice[float32]{}, err
	}
	return s, nil
}
