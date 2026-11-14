package main

import (
	"context"
	"errors"
	"fmt"
	"math"
	"strings"
	"unsafe"

	"github.com/tmc/lib/nvidia/cublas"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudadtype"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudaoptim"
	"github.com/tmc/lib/nvidia/x/egraph/train"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

// cudaTrainer runs [trainServe]'s training step on the GPU in float32. The
// master weights, their gradient and the AdamW moments stay in device
// memory in [llamaF64]'s flat layout. GEMMs run in cuBLAS, the other
// operations in egraph/train kernels, and the update in [cudaoptim.AdamW].
// After each step the weights and moments are copied back to s and the
// weights published as the next epoch.
type cudaTrainer struct {
	s      *trainServe
	dev    *cuda.Device
	stream *cuda.Stream
	blas   cublas.Handle
	mod    *cuda.Module
	k      map[string]*cuda.Kernel
	opt    *cudaoptim.AdamW
	arena  *cudamem.Arena

	params, grads, m, v cudamem.Slice[float32]
	ones, invFreq       cudamem.Slice[float32]
	ids, targets        cudamem.Slice[int32]
	dloss, losses       cudamem.Slice[float32]
	xs                  []cudamem.Slice[float32] // residual stream into each layer, then the final one
	layers              []cudaLayerActs
	f, logits, dlogits  cudamem.Slice[float32]
	// Backward scratch.
	dx, dy, dh, da, dact, dgu, do_, dq, dk, dv cudamem.Slice[float32]
}

// cudaLayerActs holds one layer's forward activations, which backward reads.
type cudaLayerActs struct {
	a, q, k, v, o, lse, y, b, gu, act cudamem.Slice[float32]
}

// cudaTrainerKernels lists the kernels of [cudaTrainerSource].
var cudaTrainerKernels = []string{
	"llama_embed", "llama_embed_bwd", "llama_rmsnorm", "llama_rmsnorm_bwd",
	"llama_rope_q", "llama_rope_k", "llama_attn", "llama_attn_bwd_dq", "llama_attn_bwd_dkv",
	"llama_swiglu", "llama_swiglu_bwd", "llama_ce",
}

// cudaTrainerSource returns the CUDA translation unit with the kernels a
// training step of cfg launches, forwards before backwards.
func cudaTrainerSource(cfg *ModelConfig) (string, error) {
	h, hd := cfg.HiddenSize, cfg.HeadDim()
	attn := train.CausalGQAAttention{Name: "llama_attn", Heads: cfg.NumAttentionHeads, KVHeads: cfg.NumKeyValueHeads, HeadDim: hd, MaxSeq: cfg.MaxSeqLen}
	attnBwd := train.CausalGQAAttentionBackward(attn)
	attnBwd.Name = "llama_attn_bwd"
	var b strings.Builder
	b.WriteString(train.Prelude)
	for _, k := range []interface{ CUDA() (string, error) }{
		train.Embedding{Name: "llama_embed", Cols: h},
		train.RMSNorm{Name: "llama_rmsnorm", Cols: h, Eps: cfg.RmsNormEps, DType: cudadtype.F32},
		train.RoPE{Name: "llama_rope_q", Heads: cfg.NumAttentionHeads, HeadDim: hd},
		train.RoPE{Name: "llama_rope_k", Heads: cfg.NumKeyValueHeads, HeadDim: hd},
		attn,
		train.SwiGLU{Name: "llama_swiglu", Cols: cfg.IntermediateSize, DType: cudadtype.F32},
		train.CrossEntropySoftcapBackward{Name: "llama_ce", Vocab: cfg.VocabSize, DType: cudadtype.F32},
		attnBwd,
		train.SwiGLUBackward{Name: "llama_swiglu_bwd", Cols: cfg.IntermediateSize, DType: cudadtype.F32},
		train.RMSNormBackward{Name: "llama_rmsnorm_bwd", Cols: h, Eps: cfg.RmsNormEps, DType: cudadtype.F32},
		train.EmbeddingBackward{Name: "llama_embed_bwd", Cols: h},
	} {
		src, err := k.CUDA()
		if err != nil {
			return "", err
		}
		b.WriteString("\n")
		b.WriteString(src)
	}
	return b.String(), nil
}

// newCUDATrainer compiles the training kernels for dev and uploads s's
// master weights, moments and step count.
func newCUDATrainer(dev *cuda.Device, s *trainServe) (*cudaTrainer, error) {
	src, err := cudaTrainerSource(s.cfg)
	if err != nil {
		return nil, fmt.Errorf("cuda trainer: %w", err)
	}
	return newCUDATrainerFromSource(dev, s, src)
}

func newCUDATrainerFromSource(dev *cuda.Device, s *trainServe, src string) (_ *cudaTrainer, err error) {
	cfg := s.cfg
	cm, err := nvrtcx.Compile(src, nvrtcx.WithName("llama_train.cu"), nvrtcx.WithDeviceArch(dev),
		nvrtcx.WithNameExpressions(cudaTrainerKernels...))
	if err != nil {
		return nil, fmt.Errorf("cuda trainer: compile: %w", releaseErrorOwner(err))
	}
	c := &cudaTrainer{s: s, dev: dev, k: make(map[string]*cuda.Kernel)}
	defer func() {
		if err != nil {
			err = errors.Join(err, c.Close())
		}
	}()
	c.mod, err = cm.LoadModule(dev)
	if err != nil {
		return nil, fmt.Errorf("cuda trainer: load: %w", releaseErrorOwner(err))
	}
	for _, n := range cudaTrainerKernels {
		lowered, ok := cm.LoweredName(n)
		if !ok {
			return nil, fmt.Errorf("cuda trainer: no lowered name for %s", n)
		}
		if c.k[n], err = c.mod.Function(lowered); err != nil {
			return nil, fmt.Errorf("cuda trainer: %w", err)
		}
	}
	if c.stream, err = dev.NewStream(); err != nil {
		return nil, fmt.Errorf("cuda trainer: %w", err)
	}
	if err := dev.WithContext(func() error {
		var err error
		if c.blas, err = cublas.Create(); err != nil {
			return err
		}
		if err := c.blas.SetStream(c.stream.Raw()); err != nil {
			return err
		}
		// Pedantic math keeps the GEMMs in IEEE float32: no TF32.
		return c.blas.SetMathMode(cublas.PedanticMath)
	}); err != nil {
		return nil, fmt.Errorf("cuda trainer: cublas: %w", err)
	}

	n, h, hd, inter := cfg.MaxSeqLen, cfg.HiddenSize, cfg.HeadDim(), cfg.IntermediateSize
	qd, kvd := cfg.NumAttentionHeads*hd, cfg.NumKeyValueHeads*hd
	a := cudamem.NewArena(dev)
	c.arena = a
	f32 := func(name string, k int) cudamem.Slice[float32] { return cudamem.AllocIn[float32](a, name, k) }
	size := s.model.size
	c.params, c.grads, c.m, c.v = f32("params", size), f32("grads", size), f32("m", size), f32("v", size)
	c.ones, c.invFreq = f32("ones", n), f32("inv freq", hd/2)
	c.ids, c.targets = cudamem.AllocIn[int32](a, "ids", n), cudamem.AllocIn[int32](a, "targets", n)
	c.dloss, c.losses = f32("dloss", n), f32("losses", n)
	for range cfg.NumHiddenLayers + 1 {
		c.xs = append(c.xs, f32("x", n*h))
	}
	for range cfg.NumHiddenLayers {
		c.layers = append(c.layers, cudaLayerActs{
			a: f32("a", n*h), q: f32("q", n*qd), k: f32("k", n*kvd), v: f32("v", n*kvd), o: f32("o", n*qd),
			lse: f32("lse", n*cfg.NumAttentionHeads), y: f32("y", n*h), b: f32("b", n*h), gu: f32("gu", n*2*inter), act: f32("act", n*inter),
		})
	}
	c.f, c.logits, c.dlogits = f32("f", n*h), f32("logits", n*cfg.VocabSize), f32("dlogits", n*cfg.VocabSize)
	c.dx, c.dy, c.dh, c.da = f32("dx", n*h), f32("dy", n*h), f32("dh", n*h), f32("da", n*h)
	c.dact, c.dgu, c.do_ = f32("dact", n*inter), f32("dgu", n*2*inter), f32("do", n*qd)
	c.dq, c.dk, c.dv = f32("dq", n*qd), f32("dk", n*kvd), f32("dv", n*kvd)
	if err := a.Err(); err != nil {
		return nil, fmt.Errorf("cuda trainer: %w", err)
	}
	// NaN everywhere, so a read of a value no kernel wrote shows in the loss.
	if err := a.Fill(math.Float32bits(float32(math.NaN()))); err != nil {
		return nil, fmt.Errorf("cuda trainer: %w", err)
	}
	ones := make([]float32, n)
	for i := range ones {
		ones[i] = 1
	}
	freq := make([]float32, hd/2)
	for d := range freq {
		freq[d] = ropeInvFreq(d, hd, cfg.RopeTheta, cfg.RoPEScaling)
	}
	if err := errors.Join(c.params.CopyFromHost(s.master), c.m.CopyFromHost(s.m), c.v.CopyFromHost(s.v),
		c.ones.CopyFromHost(ones), c.invFreq.CopyFromHost(freq)); err != nil {
		return nil, fmt.Errorf("cuda trainer: upload: %w", err)
	}
	c.opt, err = cudaoptim.NewAdamW(dev, []cudaoptim.Group{{
		Tensors: []cudaoptim.Tensor{{Param: c.params, Grad: c.grads, M: c.m, V: c.v}},
		LRScale: 1, WeightDecay: s.opt.WeightDecay,
	}}, s.opt)
	if err != nil {
		return nil, fmt.Errorf("cuda trainer: %w", err)
	}
	// Continue s's step count, so the bias corrections agree with the host.
	st := []cudaoptim.State{{Step: int32(s.step), LR: s.opt.LR, ClipScale: 1}}
	if err := c.opt.State().CopyFromHost(st); err != nil {
		return nil, fmt.Errorf("cuda trainer: %w", err)
	}
	return c, nil
}

// Close frees the trainer's device memory and handles.
func (c *cudaTrainer) Close() error {
	var errs []error
	if c.stream != nil {
		errs = append(errs, c.sync())
	}
	if c.opt != nil {
		errs = append(errs, c.opt.Close())
	}
	if c.arena != nil {
		errs = append(errs, c.arena.Free())
	}
	if c.blas != 0 {
		errs = append(errs, c.dev.WithContext(c.blas.Close))
	}
	if c.mod != nil {
		errs = append(errs, c.mod.Close())
	}
	if c.stream != nil {
		errs = append(errs, c.stream.Close())
	}
	return errors.Join(errs...)
}

func (c *cudaTrainer) sync() error {
	return c.stream.Synchronize(context.Background())
}

// step takes one AdamW step on the device, as [trainServe.trainStep] does
// on the host, and publishes the result.
func (c *cudaTrainer) step(tokens, targets []int) (epoch uint32, loss float64, err error) {
	s := c.s
	s.mu.Lock()
	defer s.mu.Unlock()
	if loss, err = c.lossAndGrad(tokens, targets); err != nil {
		return 0, 0, err
	}
	if err := c.opt.Step(c.stream); err != nil {
		return 0, loss, fmt.Errorf("cuda trainer: %w", err)
	}
	if err := c.sync(); err != nil {
		return 0, loss, fmt.Errorf("cuda trainer: %w", err)
	}
	st, err := c.opt.ReadState()
	if err != nil {
		return 0, loss, fmt.Errorf("cuda trainer: %w", err)
	}
	if st.Nonfinite != 0 {
		// The step changed nothing; let the next one run.
		err := errors.Join(c.opt.ClearNonfinite(c.stream), c.sync())
		return 0, loss, errors.Join(fmt.Errorf("cuda trainer: gradient norm is %v", st.Norm), err)
	}
	master, m, v := make([]float32, len(s.master)), make([]float32, len(s.m)), make([]float32, len(s.v))
	if err := errors.Join(c.params.CopyToHost(master), c.m.CopyToHost(m), c.v.CopyToHost(v)); err != nil {
		return 0, loss, fmt.Errorf("cuda trainer: %w", err)
	}
	if epoch, _, err = s.ring.PublishStep(master); err != nil {
		return 0, loss, fmt.Errorf("cuda trainer: %w", err)
	}
	s.master, s.m, s.v = master, m, v
	s.step++
	return epoch, loss, nil
}

// grad returns the loss of tokens against targets and its gradient at the
// device's weights.
func (c *cudaTrainer) grad(tokens, targets []int) (float64, []float32, error) {
	c.s.mu.Lock()
	defer c.s.mu.Unlock()
	loss, err := c.lossAndGrad(tokens, targets)
	if err != nil {
		return 0, nil, err
	}
	g := make([]float32, c.grads.Len())
	if err := c.grads.CopyToHost(g); err != nil {
		return 0, nil, fmt.Errorf("cuda trainer: %w", err)
	}
	return loss, g, nil
}

// lossAndGrad runs the forward and backward of tokens against targets,
// leaving the gradient in c.grads, and returns the mean loss.
func (c *cudaTrainer) lossAndGrad(tokens, targets []int) (float64, error) {
	cfg := c.s.cfg
	n := len(tokens)
	if n == 0 || n > cfg.MaxSeqLen || len(targets) != n {
		return 0, fmt.Errorf("cuda trainer: %d tokens and %d targets, max %d", n, len(targets), cfg.MaxSeqLen)
	}
	ids, tgt := make([]int32, n), make([]int32, n)
	scored := 0
	for i := range n {
		if tokens[i] < 0 || tokens[i] >= cfg.VocabSize || targets[i] >= cfg.VocabSize {
			return 0, fmt.Errorf("cuda trainer: token %d or target %d at %d outside [0, %d)", tokens[i], targets[i], i, cfg.VocabSize)
		}
		ids[i], tgt[i] = int32(tokens[i]), int32(max(targets[i], -1))
		if targets[i] >= 0 {
			scored++
		}
	}
	if scored == 0 {
		return 0, errors.New("cuda trainer: no scored targets")
	}
	dloss := make([]float32, n)
	for i := range dloss {
		dloss[i] = 1 / float32(scored)
	}
	if err := errors.Join(c.ids.CopyFromHost(ids), c.targets.CopyFromHost(tgt), c.dloss.CopyFromHost(dloss)); err != nil {
		return 0, fmt.Errorf("cuda trainer: %w", err)
	}
	if err := c.dev.WithContext(func() error {
		if err := c.grads.MemsetAsync(0, c.stream); err != nil {
			return err
		}
		if err := c.forward(n); err != nil {
			return err
		}
		return c.backward(n)
	}); err != nil {
		return 0, fmt.Errorf("cuda trainer: %w", err)
	}
	if err := c.sync(); err != nil {
		return 0, fmt.Errorf("cuda trainer: %w", err)
	}
	losses := make([]float32, n)
	if err := c.losses.Slice(0, n).CopyToHost(losses); err != nil {
		return 0, fmt.Errorf("cuda trainer: %w", err)
	}
	var sum float64
	for _, l := range losses {
		sum += float64(l)
	}
	return sum / float64(scored), nil
}

// p and g return the device address of a parameter's span and its gradient.
func (c *cudaTrainer) p(s span) driver.DevicePtr {
	return c.params.Ptr() + driver.DevicePtr(4*s.off)
}

func (c *cudaTrainer) g(s span) driver.DevicePtr {
	return c.grads.Ptr() + driver.DevicePtr(4*s.off)
}

func (c *cudaTrainer) forward(n int) error {
	cfg, m := c.s.cfg, c.s.model
	h, hd, inter := cfg.HiddenSize, cfg.HeadDim(), cfg.IntermediateSize
	qd, kvd := cfg.NumAttentionHeads*hd, cfg.NumKeyValueHeads*hd
	rows := int32(n)
	err := c.launch("llama_embed", n, 1, c.xs[0].Ptr(), c.p(m.embed), c.ids.Ptr(), rows, int32(cfg.VocabSize))
	for li, l := range m.layers {
		if err != nil {
			return err
		}
		x, la := c.xs[li], &c.layers[li]
		err = errors.Join(
			c.launch("llama_rmsnorm", n, 1, la.a.Ptr(), x.Ptr(), c.p(l.inNorm), rows),
			c.linear(la.q.Ptr(), la.a.Ptr(), c.p(l.wq), n, h, qd),
			c.linear(la.k.Ptr(), la.a.Ptr(), c.p(l.wk), n, h, kvd),
			c.linear(la.v.Ptr(), la.a.Ptr(), c.p(l.wv), n, h, kvd))
		if err == nil && m.bias {
			err = errors.Join(
				c.addBias(la.q.Ptr(), c.p(l.qb), n, qd),
				c.addBias(la.k.Ptr(), c.p(l.kb), n, kvd),
				c.addBias(la.v.Ptr(), c.p(l.vb), n, kvd))
		}
		if err != nil {
			return err
		}
		err = errors.Join(
			c.launch("llama_rope_q", n, 1, la.q.Ptr(), c.invFreq.Ptr(), rows, float32(1)),
			c.launch("llama_rope_k", n, 1, la.k.Ptr(), c.invFreq.Ptr(), rows, float32(1)),
			c.launch("llama_attn", n, cfg.NumAttentionHeads, la.o.Ptr(), la.lse.Ptr(), la.q.Ptr(), la.k.Ptr(), la.v.Ptr(), rows),
			// y = x + Wo o
			c.copy(la.y, x, n*h),
			c.gemm(cublas.OpT, cublas.OpN, h, n, qd, c.p(l.wo), qd, la.o.Ptr(), qd, 1, la.y.Ptr(), h),
			c.launch("llama_rmsnorm", n, 1, la.b.Ptr(), la.y.Ptr(), c.p(l.postNorm), rows),
			// wg and wu are adjacent, one [2*inter, h] matrix.
			c.linear(la.gu.Ptr(), la.b.Ptr(), c.p(l.wg), n, h, 2*inter),
			c.launch("llama_swiglu", n, 1, la.act.Ptr(), la.gu.Ptr(), rows),
			// x' = y + Wd act
			c.copy(c.xs[li+1], la.y, n*h),
			c.gemm(cublas.OpT, cublas.OpN, h, n, inter, c.p(l.wd), inter, la.act.Ptr(), inter, 1, c.xs[li+1].Ptr(), h))
	}
	if err != nil {
		return err
	}
	last := c.xs[len(m.layers)]
	return errors.Join(
		c.launch("llama_rmsnorm", n, 1, c.f.Ptr(), last.Ptr(), c.p(m.norm), rows),
		c.linear(c.logits.Ptr(), c.f.Ptr(), c.p(m.head), n, h, cfg.VocabSize),
		c.launch("llama_ce", n, 1, c.dlogits.Ptr(), c.losses.Ptr(), c.dloss.Ptr(), c.logits.Ptr(), c.targets.Ptr(), rows))
}

func (c *cudaTrainer) backward(n int) error {
	cfg, m := c.s.cfg, c.s.model
	h, hd, inter := cfg.HiddenSize, cfg.HeadDim(), cfg.IntermediateSize
	qd, kvd := cfg.NumAttentionHeads*hd, cfg.NumKeyValueHeads*hd
	rows := int32(n)
	last := c.xs[len(m.layers)]
	err := errors.Join(
		c.linearDX(c.dh.Ptr(), c.dlogits.Ptr(), c.p(m.head), n, h, cfg.VocabSize, 0),
		c.linearDW(c.g(m.head), c.dlogits.Ptr(), c.f.Ptr(), n, h, cfg.VocabSize),
		c.launch("llama_rmsnorm_bwd", n, 1, c.dx.Ptr(), c.g(m.norm), c.dh.Ptr(), last.Ptr(), c.p(m.norm), rows))
	for li := len(m.layers) - 1; li >= 0 && err == nil; li-- {
		l, la, x := m.layers[li], &c.layers[li], c.xs[li]
		err = errors.Join(
			// x' = y + Wd act
			c.linearDX(c.dact.Ptr(), c.dx.Ptr(), c.p(l.wd), n, inter, h, 0),
			c.linearDW(c.g(l.wd), c.dx.Ptr(), la.act.Ptr(), n, inter, h),
			c.launch("llama_swiglu_bwd", n, 1, c.dgu.Ptr(), c.dact.Ptr(), la.gu.Ptr(), rows),
			c.linearDX(c.dh.Ptr(), c.dgu.Ptr(), c.p(l.wg), n, h, 2*inter, 0),
			c.linearDW(c.g(l.wg), c.dgu.Ptr(), la.b.Ptr(), n, h, 2*inter),
			c.launch("llama_rmsnorm_bwd", n, 1, c.dy.Ptr(), c.g(l.postNorm), c.dh.Ptr(), la.y.Ptr(), c.p(l.postNorm), rows),
			c.axpy(c.dy.Ptr(), c.dx.Ptr(), n*h),
			// y = x + Wo o
			c.linearDX(c.do_.Ptr(), c.dy.Ptr(), c.p(l.wo), n, qd, h, 0),
			c.linearDW(c.g(l.wo), c.dy.Ptr(), la.o.Ptr(), n, qd, h),
			c.launch("llama_attn_bwd_dq", n, cfg.NumAttentionHeads, c.dq.Ptr(),
				la.q.Ptr(), la.k.Ptr(), la.v.Ptr(), la.o.Ptr(), la.lse.Ptr(), c.do_.Ptr(), rows),
			c.launch("llama_attn_bwd_dkv", n, cfg.NumKeyValueHeads, c.dk.Ptr(), c.dv.Ptr(),
				la.q.Ptr(), la.k.Ptr(), la.v.Ptr(), la.o.Ptr(), la.lse.Ptr(), c.do_.Ptr(), rows),
			c.launch("llama_rope_q", n, 1, c.dq.Ptr(), c.invFreq.Ptr(), rows, float32(-1)),
			c.launch("llama_rope_k", n, 1, c.dk.Ptr(), c.invFreq.Ptr(), rows, float32(-1)))
		if err == nil && m.bias {
			err = errors.Join(
				c.biasGrad(c.g(l.qb), c.dq.Ptr(), n, qd),
				c.biasGrad(c.g(l.kb), c.dk.Ptr(), n, kvd),
				c.biasGrad(c.g(l.vb), c.dv.Ptr(), n, kvd))
		}
		if err != nil {
			break
		}
		err = errors.Join(
			c.linearDX(c.da.Ptr(), c.dq.Ptr(), c.p(l.wq), n, h, qd, 0),
			c.linearDX(c.da.Ptr(), c.dk.Ptr(), c.p(l.wk), n, h, kvd, 1),
			c.linearDX(c.da.Ptr(), c.dv.Ptr(), c.p(l.wv), n, h, kvd, 1),
			c.linearDW(c.g(l.wq), c.dq.Ptr(), la.a.Ptr(), n, h, qd),
			c.linearDW(c.g(l.wk), c.dk.Ptr(), la.a.Ptr(), n, h, kvd),
			c.linearDW(c.g(l.wv), c.dv.Ptr(), la.a.Ptr(), n, h, kvd),
			c.launch("llama_rmsnorm_bwd", n, 1, c.dx.Ptr(), c.g(l.inNorm), c.da.Ptr(), x.Ptr(), c.p(l.inNorm), rows),
			c.axpy(c.dx.Ptr(), c.dy.Ptr(), n*h))
	}
	if err != nil {
		return err
	}
	return c.launch("llama_embed_bwd", n, 1, c.g(m.embed), c.dx.Ptr(), c.ids.Ptr(), rows, int32(cfg.VocabSize))
}

// The GEMM helpers take row-major matrices: activations [rows, in] or
// [rows, out] and weights [out, in], as cuBLAS sees their column-major
// transposes.

// gemm is cublasSgemm with alpha 1.
func (c *cudaTrainer) gemm(ta, tb cublas.Operation, m, n, k int, a driver.DevicePtr, lda int, b driver.DevicePtr, ldb int, beta float32, y driver.DevicePtr, ldy int) error {
	one := float32(1)
	return c.blas.Sgemm(ta, tb, int32(m), int32(n), int32(k), &one, a, int32(lda), b, int32(ldb), &beta, y, int32(ldy))
}

// linear sets y = x wᵀ.
func (c *cudaTrainer) linear(y, x, w driver.DevicePtr, rows, in, out int) error {
	return c.gemm(cublas.OpT, cublas.OpN, out, rows, in, w, in, x, in, 0, y, out)
}

// linearDX sets dx = dy w + beta dx.
func (c *cudaTrainer) linearDX(dx, dy, w driver.DevicePtr, rows, in, out int, beta float32) error {
	return c.gemm(cublas.OpN, cublas.OpN, in, rows, out, w, in, dy, out, beta, dx, in)
}

// linearDW adds dyᵀ x to dw.
func (c *cudaTrainer) linearDW(dw, dy, x driver.DevicePtr, rows, in, out int) error {
	return c.gemm(cublas.OpN, cublas.OpT, in, out, rows, x, in, dy, out, 1, dw, in)
}

// addBias adds b to every row of y.
func (c *cudaTrainer) addBias(y, b driver.DevicePtr, rows, out int) error {
	return c.gemm(cublas.OpN, cublas.OpN, out, rows, 1, b, out, c.ones.Ptr(), 1, 1, y, out)
}

// biasGrad adds the column sums of dy to db.
func (c *cudaTrainer) biasGrad(db, dy driver.DevicePtr, rows, out int) error {
	return c.gemm(cublas.OpN, cublas.OpN, out, 1, rows, dy, out, c.ones.Ptr(), rows, 1, db, out)
}

// axpy adds x to y, n elements.
func (c *cudaTrainer) axpy(y, x driver.DevicePtr, n int) error {
	one := float32(1)
	return c.blas.Saxpy(int32(n), &one, x, 1, y, 1)
}

func (c *cudaTrainer) copy(dst, src cudamem.Slice[float32], n int) error {
	return dst.Slice(0, n).CopyDeviceToDeviceAsync(src.Slice(0, n), c.stream)
}

// launch launches kernel name on the grid (gx, gy) with one block size for
// all: 128 threads for attention, 256 otherwise, as the descriptors default.
// Each arg is a driver.DevicePtr, int32 or float32.
func (c *cudaTrainer) launch(name string, gx, gy int, args ...any) error {
	block := uint32(256)
	if strings.HasPrefix(name, "llama_attn") {
		block = 128
	}
	ptrs := make([]unsafe.Pointer, len(args))
	for i, a := range args {
		switch a := a.(type) {
		case driver.DevicePtr:
			ptrs[i] = unsafe.Pointer(&a)
		case int32:
			ptrs[i] = unsafe.Pointer(&a)
		case float32:
			ptrs[i] = unsafe.Pointer(&a)
		default:
			return fmt.Errorf("launch %s: argument %d has type %T", name, i, a)
		}
	}
	if err := c.k[name].Launch([3]uint32{uint32(gx), uint32(gy), 1}, [3]uint32{block, 1, 1}, 0, c.stream.Raw(), ptrs); err != nil {
		return fmt.Errorf("launch %s: %w", name, err)
	}
	return nil
}
