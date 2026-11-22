//go:build !darwin && !tpu

package main

import (
	"context"
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"

	"github.com/tmc/lib/nvidia/x/host/safetensors"
)

// loadFP8Weights loads the checkpoint in dir for the fp8 serving step. The
// embedding table and norms are uploaded in bfloat16 and the projections
// in float8_e4m3fn, one tensor at a time, so that the device never holds
// more than the result and one bfloat16 projection.
func loadFP8Weights(dev *cuda.Device, tracker *cuda.Tracker, dir string, cfg *ModelConfig) (_ *GPUModelWeights, _ CheckpointReceipt, err error) {
	sw, err := safetensors.OpenSharded(dir)
	if err != nil {
		return nil, CheckpointReceipt{}, fmt.Errorf("open safetensors: %w", err)
	}
	defer func() { err = errors.Join(err, sw.Close()) }()
	metadata := make(map[string]checkpointTensor, len(sw.Shard))
	for name, shard := range sw.Shard {
		info, _ := sw.Info(name)
		metadata[name] = checkpointTensor{DType: string(info.Dtype), Shape: info.Shape, Shard: shard}
	}
	receipt, err := auditFP8Checkpoint(cfg, metadata)
	if err != nil {
		return nil, receipt, err
	}
	if err := checkServeShape(*cfg, true); err != nil {
		return nil, receipt, fmt.Errorf("fp8 serving: %w", err)
	}

	d := &cudaFP8Device{dev: dev, tracker: tracker, arena: cuda.NewTrackedArena(dev, tracker)}
	defer func() {
		err = errors.Join(err, d.close())
		if err != nil {
			err = errors.Join(err, d.arena.Close())
		}
	}()
	if d.stream, err = dev.NewStream(); err != nil {
		return nil, receipt, fmt.Errorf("fp8 load: stream: %w", err)
	}
	compiled, err := compileServeKernels(dev, true)
	if err != nil {
		return nil, receipt, fmt.Errorf("fp8 load: compile kernels: %w", err)
	}
	if d.mod, err = loadCUDAProgram(dev, compiled); err != nil {
		return nil, receipt, fmt.Errorf("fp8 load: %w", err)
	}
	if err := cuda.Bind(d.mod, &d.k); err != nil {
		return nil, receipt, fmt.Errorf("fp8 load: %w", err)
	}
	minW, err := streamFP8Weights(sw, cfg, d, serveFP8SmoothMinW)
	if err != nil {
		return nil, receipt, err
	}
	d.w.minW = minW

	w := &GPUModelWeights{
		EmbedTokens: WeightSlice{dtype: WeightBF16, elems: d.embed.Len(), half: d.embed},
		Norm:        WeightSlice{dtype: WeightBF16, elems: d.norm.Len(), half: d.norm},
		Layers:      make([]GPULayerWeights, cfg.NumHiddenLayers),
		dtype:       WeightBF16,
		arena:       d.arena,
		fp8:         true,
		fp8w:        d.w,
	}
	if cfg.TieWordEmbeddings {
		w.LMHead = w.EmbedTokens
	}
	for i := range w.Layers {
		w.Layers[i].InputNorm = WeightSlice{dtype: WeightBF16, elems: d.inNorm[i].Len(), half: d.inNorm[i]}
		w.Layers[i].PostNorm = WeightSlice{dtype: WeightBF16, elems: d.postNorm[i].Len(), half: d.postNorm[i]}
		if cfg.QKNorm {
			w.Layers[i].QNorm = WeightSlice{dtype: WeightBF16, elems: d.qNorm[i].Len(), half: d.qNorm[i]}
			w.Layers[i].KNorm = WeightSlice{dtype: WeightBF16, elems: d.kNorm[i].Len(), half: d.kNorm[i]}
		}
	}
	return w, receipt, nil
}

// cudaFP8Device is the fp8Device of a CUDA device.
type cudaFP8Device struct {
	dev     *cuda.Device
	tracker *cuda.Tracker
	stream  *cuda.Stream
	mod     *cuda.Module
	k       struct {
		Quant *cuda.Kernel `cuda:"ServeQuantRowsBF16ToFP8"`
	}

	arena            *cuda.Arena // the model's weights; kept on success
	w                *fp8Weights
	embed, norm      cuda.Slice[uint16]
	inNorm, postNorm []cuda.Slice[uint16]
	qNorm, kNorm     []cuda.Slice[uint16]

	stageArena *cuda.Arena
	stageBuf   cuda.Slice[uint16]
}

func (d *cudaFP8Device) allocWeights(l fp8Layout) error {
	a := d.arena
	d.w = &fp8Weights{layout: l}
	for m := range fp8Matrices {
		d.w.mats[m] = cuda.AllocIn[byte](a, "fp8-"+fp8MatrixNames[m], l.bytes(m))
	}
	d.w.scales = cuda.AllocIn[float32](a, "fp8-scales", l.numScales())
	d.embed = cuda.AllocIn[uint16](a, "embed-tokens", l.vocab*l.hidden)
	d.norm = cuda.AllocIn[uint16](a, "norm", l.hidden)
	for range l.layers {
		d.inNorm = append(d.inNorm, cuda.AllocIn[uint16](a, "input-norm", l.hidden))
		d.postNorm = append(d.postNorm, cuda.AllocIn[uint16](a, "post-norm", l.hidden))
		if l.qkNorm {
			d.qNorm = append(d.qNorm, cuda.AllocIn[uint16](a, "q-norm", l.headDim))
			d.kNorm = append(d.kNorm, cuda.AllocIn[uint16](a, "k-norm", l.headDim))
		}
	}
	return a.Err()
}

var fp8MatrixNames = [fp8Matrices]string{"qkv", "o", "gate-up", "down", "lm-head"}

func (d *cudaFP8Device) allocStage(n int) error {
	d.stageArena = cuda.NewTrackedArena(d.dev, d.tracker)
	d.stageBuf = cuda.AllocIn[uint16](d.stageArena, "fp8-staging", n)
	return d.stageArena.Err()
}

func (d *cudaFP8Device) freeStage() error {
	a := d.stageArena
	d.stageArena, d.stageBuf = nil, cuda.Slice[uint16]{}
	if a == nil {
		return nil
	}
	return a.Close()
}

func (d *cudaFP8Device) hostBuffer(n int) []byte { return make([]byte, n) }

func (d *cudaFP8Device) putResident(t fp8Resident, layer, off int, bf16 []byte) error {
	var s cuda.Slice[uint16]
	switch t {
	case fp8Embed:
		s = d.embed
	case fp8FinalNorm:
		s = d.norm
	case fp8InputNorm:
		s = d.inNorm[layer]
	case fp8PostAttnNorm:
		s = d.postNorm[layer]
	case fp8QNorm:
		s = d.qNorm[layer]
	case fp8KNorm:
		s = d.kNorm[layer]
	}
	return copyBytesTo(s.Slice(off, off+len(bf16)/2), bf16)
}

func (d *cudaFP8Device) stage(bf16 []byte) error {
	return copyBytesTo(d.stageBuf.Slice(0, len(bf16)/2), bf16)
}

func (d *cudaFP8Device) quantize(op fp8Op, r0, n int, minW float32) error {
	l := d.w.layout
	var norm driver.DevicePtr
	switch op.norm {
	case fp8InNorm:
		norm = d.inNorm[op.layer].Ptr()
	case fp8PostNorm:
		norm = d.postNorm[op.layer].Ptr()
	}
	off := l.offset(op, r0)
	dst := d.w.mats[op.mat].Slice(off, off+n*op.cols)
	scale := d.w.scales.Slice(op.scale+r0, op.scale+r0+n)
	src := d.stageBuf.Slice(0, n*op.cols)
	return d.dev.WithContext(func() error {
		var noSlots cuda.Slice[int32]
		err := cuda.OwnedKernel(d.k.Quant).On(d.stream).Grid(uint32(n), 1, 1).Block(256, 1, 1).
			Launch(src, noSlots, norm, minW, dst, scale, int32(op.cols), serveFP8ScaleMutant)
		if err != nil {
			return err
		}
		return d.stream.Synchronize(context.Background())
	})
}

func (d *cudaFP8Device) putFP8(op fp8Op, r0 int, q []byte) error {
	off := d.w.layout.offset(op, r0)
	return d.w.mats[op.mat].Slice(off, off+len(q)).CopyFromHost(q)
}

func (d *cudaFP8Device) putScales(off int, s []float32) error {
	return d.w.scales.Slice(off, off+len(s)).CopyFromHost(s)
}

func (d *cudaFP8Device) close() error {
	var errs []error
	errs = append(errs, d.freeStage())
	if d.mod != nil {
		errs = append(errs, d.mod.Close())
	}
	if d.stream != nil {
		errs = append(errs, d.stream.Close())
	}
	return errors.Join(errs...)
}

// copyBytesTo copies little-endian 16-bit values to dst.
func copyBytesTo(dst cuda.Slice[uint16], src []byte) error {
	b, err := cuda.Reinterpret[byte](dst)
	if err != nil {
		return err
	}
	return b.CopyFromHost(src)
}

// adoptFP8 points the step at weights loaded by loadFP8Weights.
func (s *serveStep) adoptFP8(w *GPUModelWeights) error {
	f := w.fp8w
	if err := f.checkLayout(&s.cfg); err != nil {
		return err
	}
	if len(f.minW) != len(w.Layers) {
		return fmt.Errorf("fp8 weights hold %d layers, model has %d", len(f.minW), len(w.Layers))
	}
	l := f.layout
	at := func(m fp8Matrix, i int) driver.DevicePtr {
		n := l.rows(m) * l.cols(m)
		return f.mats[m].Slice(i*n, (i+1)*n).Ptr()
	}
	scale := func(off int) driver.DevicePtr { return f.scales.Slice(off, off+1).Ptr() }
	s.layers = s.layers[:0]
	for i, gl := range w.Layers {
		base := 4 + i*l.layerScales()
		s.layers = append(s.layers, serveLayer{
			inNorm: gl.InputNorm.Ptr(), postNorm: gl.PostNorm.Ptr(),
			qNorm: gl.QNorm.Ptr(), kNorm: gl.KNorm.Ptr(),
			qkv: at(fp8QKV, i), o: at(fp8O, i), gateUp: at(fp8GateUp, i), down: at(fp8Down, i),
			qkvScale:    scale(base),
			oScale:      scale(base + l.qkvRows()),
			gateUpScale: scale(base + l.qkvRows() + l.hidden),
			downScale:   scale(base + l.qkvRows() + l.hidden + 2*l.inter),
			inMinW:      f.minW[i].in, postMinW: f.minW[i].post,
		})
	}
	s.lmHead = f.mats[fp8Head].Ptr()
	// The head's scales end the buffer, after every layer f was loaded
	// with, which a prefix of f does not count.
	s.headScale = scale(f.scales.Len() - l.vocab)
	return nil
}

// allocFP8Activations allocates the step's fp8 activation buffers and their
// scales for R rows.
func (s *serveStep) allocFP8Activations(a *cuda.Arena, R, h, qDim, inter int) {
	s.normXFP8 = cuda.AllocIn[byte](a, "serve-norm-x-fp8", R*h)
	s.attnFP8 = cuda.AllocIn[byte](a, "serve-attn-fp8", R*qDim)
	s.actFP8 = cuda.AllocIn[byte](a, "serve-act-fp8", R*inter)
	s.xScales = cuda.AllocIn[float32](a, "serve-x-scales", R)
	s.outScales = cuda.AllocIn[float32](a, "serve-out-scales", R)
}

// errFP8ServeOnly reports a forward pass over weights that hold their
// projections only in the fp8 serving step's layout.
var errFP8ServeOnly = errors.New("fp8 weights serve only through the serving step; the forward pass needs -precision bf16")

// errTPServeOnly reports a forward pass over weights that were sharded into
// the TP=2 serving step and freed from the single-GPU engine.
var errTPServeOnly = errors.New("tensor-parallel weights serve only through the TP=2 serving step")

// checkForward reports whether the forward-pass kernels can read w.
func (w *GPUModelWeights) checkForward() error {
	if w == nil {
		return errors.New("forward pass: nil weights")
	}
	if w.fp8w != nil {
		return errFP8ServeOnly
	}
	if w.tpSharded {
		return errTPServeOnly
	}
	for _, l := range w.Layers {
		if l.QNorm.Len() > 0 || l.KNorm.Len() > 0 {
			return (&ModelConfig{QKNorm: true}).refuseQKNorm("cuda forward pass")
		}
	}
	return nil
}
