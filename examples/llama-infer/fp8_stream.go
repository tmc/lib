package main

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"slices"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/host/safetensors"
)

// This file loads a checkpoint for the fp8 serving step one tensor at a
// time. The device holds the fp8 projections, their scales, the embedding
// table and the norms from the start, in the layout newServeStep has always
// built, plus one staging buffer for a single projection in bfloat16. Each
// bfloat16 projection is read into host memory, copied to the staging
// buffer and quantized into place; each F8_E4M3 projection is copied into
// place as it is. No bfloat16 copy of the model exists on either side.

// An fp8Matrix is one of the fp8 weight buffers of the serving step.
type fp8Matrix int

const (
	fp8QKV    fp8Matrix = iota // [layers][q+k+v rows][hidden]
	fp8O                       // [layers][hidden][q dim]
	fp8GateUp                  // [layers][gate+up rows][hidden]
	fp8Down                    // [layers][hidden][intermediate]
	fp8Head                    // [vocab][hidden]
	fp8Matrices
)

// An fp8Norm names the norm whose gains newServeStep folds into a
// projection's columns before quantizing it.
type fp8Norm int

const (
	fp8NoNorm   fp8Norm = iota
	fp8InNorm           // input_layernorm, before q, k and v
	fp8PostNorm         // post_attention_layernorm, before gate and up
)

// An fp8Layout places a model's fp8 projections and their per-row scales.
//
// Scale 0 is the unit scale the cuBLASLt plans read. The row scales follow
// from index 4, layer by layer in the order q, k, v, o, gate, up, down, and
// then the LM head's.
type fp8Layout struct {
	layers, hidden, qDim, kvDim, headDim, inter, vocab int
	qkNorm                                             bool
}

func newFP8Layout(cfg *ModelConfig) fp8Layout {
	hd := cfg.HeadDim()
	return fp8Layout{layers: cfg.NumHiddenLayers, hidden: cfg.HiddenSize,
		qDim: cfg.NumAttentionHeads * hd, kvDim: cfg.NumKeyValueHeads * hd,
		headDim: hd, inter: cfg.IntermediateSize, vocab: cfg.VocabSize,
		qkNorm: cfg.QKNorm}
}

func (l fp8Layout) qkvRows() int { return l.qDim + 2*l.kvDim }

// layerScales is the number of row scales each layer holds.
func (l fp8Layout) layerScales() int { return l.qkvRows() + 2*l.hidden + 2*l.inter }

// numScales is the length of the scale buffer.
func (l fp8Layout) numScales() int { return 4 + l.layers*l.layerScales() + l.vocab }

// rows and cols return the shape of one layer's slice of m, or of the head.
func (l fp8Layout) rows(m fp8Matrix) int {
	return [...]int{l.qkvRows(), l.hidden, 2 * l.inter, l.hidden, l.vocab}[m]
}

func (l fp8Layout) cols(m fp8Matrix) int {
	return [...]int{l.hidden, l.qDim, l.hidden, l.inter, l.hidden}[m]
}

// bytes returns the size of matrix m in bytes, over every layer.
func (l fp8Layout) bytes(m fp8Matrix) int {
	n := l.rows(m) * l.cols(m)
	if m != fp8Head {
		n *= l.layers
	}
	return n
}

// weightBytes is the size of every fp8 matrix and the scales.
func (l fp8Layout) weightBytes() int {
	n := 4 * l.numScales()
	for m := range fp8Matrices {
		n += l.bytes(m)
	}
	return n
}

// residentBytes is the size of the embedding table and the norms in
// bfloat16, which the device holds beside the layout.
func (l fp8Layout) residentBytes() int {
	n := l.vocab*l.hidden + l.hidden + 2*l.layers*l.hidden
	if l.qkNorm {
		n += 2 * l.layers * l.headDim
	}
	return 2 * n
}

// An fp8Op moves one checkpoint tensor into the layout: rows output rows of
// cols values, the rows starting at row0 of a layer's slice of mat.
type fp8Op struct {
	name       string
	mat        fp8Matrix
	layer      int // 0 for the head
	row0       int
	rows, cols int
	norm       fp8Norm
	scale      int // index of the first row's scale
}

// offset returns the byte offset of row r of op in its matrix.
func (l fp8Layout) offset(op fp8Op, r int) int {
	return (op.layer*l.rows(op.mat) + op.row0 + r) * op.cols
}

// ops returns the moves that fill the layout, in scale order. The LM head
// is the embedding table when cfg ties them.
func (l fp8Layout) ops(cfg *ModelConfig) []fp8Op {
	var ops []fp8Op
	for i := range l.layers {
		p := fmt.Sprintf("model.layers.%d.", i)
		s := 4 + i*l.layerScales()
		q, kv, h, in := l.qDim, l.kvDim, l.hidden, l.inter
		ops = append(ops,
			fp8Op{p + "self_attn.q_proj.weight", fp8QKV, i, 0, q, h, fp8InNorm, s},
			fp8Op{p + "self_attn.k_proj.weight", fp8QKV, i, q, kv, h, fp8InNorm, s + q},
			fp8Op{p + "self_attn.v_proj.weight", fp8QKV, i, q + kv, kv, h, fp8InNorm, s + q + kv},
			fp8Op{p + "self_attn.o_proj.weight", fp8O, i, 0, h, q, fp8NoNorm, s + l.qkvRows()},
			fp8Op{p + "mlp.gate_proj.weight", fp8GateUp, i, 0, in, h, fp8PostNorm, s + l.qkvRows() + h},
			fp8Op{p + "mlp.up_proj.weight", fp8GateUp, i, in, in, h, fp8PostNorm, s + l.qkvRows() + h + in},
			fp8Op{p + "mlp.down_proj.weight", fp8Down, i, 0, h, in, fp8NoNorm, s + l.qkvRows() + h + 2*in},
		)
	}
	head := "lm_head.weight"
	if cfg.TieWordEmbeddings {
		head = "model.embed_tokens.weight"
	}
	return append(ops, fp8Op{head, fp8Head, 0, 0, l.vocab, l.hidden, fp8NoNorm, 4 + l.layers*l.layerScales()})
}

// stageElems is the size of the staging buffer in values: the largest
// layer projection. The LM head, which may be larger, is quantized a range
// of rows at a time, which gives the same bytes because every row is
// quantized on its own.
func (l fp8Layout) stageElems() int {
	return max(l.qDim*l.hidden, l.kvDim*l.hidden, l.inter*l.hidden)
}

// An fp8Resident is a tensor the step reads in bfloat16 and that stays on
// the device: the embedding table and the norms.
type fp8Resident int

const (
	fp8Embed        fp8Resident = iota // [vocab][hidden]
	fp8FinalNorm                       // [hidden]
	fp8InputNorm                       // [hidden] per layer
	fp8PostAttnNorm                    // [hidden] per layer
	fp8QNorm                           // [head_dim] per layer, when QKNorm
	fp8KNorm                           // [head_dim] per layer, when QKNorm
)

// An fp8Device is the device side of streamFP8Weights. The CUDA build
// implements it over device memory; the tests implement it in host memory
// and account for every byte requested.
type fp8Device interface {
	// allocWeights allocates the layout's matrices and scales and the
	// resident tensors, which stay allocated after the load.
	allocWeights(l fp8Layout) error
	// allocStage allocates the staging buffer of n bfloat16 values, and
	// freeStage frees it.
	allocStage(n int) error
	freeStage() error
	// hostBuffer returns n bytes of host memory for reading the checkpoint.
	hostBuffer(n int) []byte
	// putResident copies bfloat16 values into resident tensor t of layer,
	// starting at value off.
	putResident(t fp8Resident, layer, off int, bf16 []byte) error
	// stage copies bfloat16 values to the start of the staging buffer.
	stage(bf16 []byte) error
	// quantize quantizes the n staged rows into rows r0 to r0+n of op,
	// folding the gains of op.norm into the columns with smoothing floor
	// minW, and must finish reading the staging buffer before it returns.
	quantize(op fp8Op, r0, n int, minW float32) error
	// putFP8 copies fp8 rows into rows r0 onward of op.
	putFP8(op fp8Op, r0 int, q []byte) error
	// putScales copies scales into the scale buffer from index off.
	putScales(off int, s []float32) error
}

// fp8Weights holds the serving step's fp8 projections and their scales in
// the layout newServeStep reads, loaded by streamFP8Weights.
type fp8Weights struct {
	layout fp8Layout
	mats   [fp8Matrices]cuda.Slice[byte]
	scales cuda.Slice[float32]
	minW   []fp8LayerMinW
}

// bytes returns the device memory the projections and scales occupy.
func (w *fp8Weights) bytes() int {
	if w == nil {
		return 0
	}
	return w.layout.weightBytes()
}

// prefix returns a view of w's first layers layers, or nil if w is nil.
// Each matrix holds a layer at the same offset whatever the layer count,
// so the view shares w's buffers; it allocates nothing and must not be
// freed.
func (w *fp8Weights) prefix(layers int) *fp8Weights {
	if w == nil {
		return nil
	}
	v := *w
	v.layout.layers = layers
	v.minW = w.minW[:layers]
	return &v
}

// checkLayout reports whether w is laid out for a serve step of cfg.
func (w *fp8Weights) checkLayout(cfg *ModelConfig) error {
	if got, want := w.layout, newFP8Layout(cfg); got != want {
		return fmt.Errorf("fp8 weights laid out for %+v, step needs %+v", got, want)
	}
	return nil
}

// stepScales returns the weight scale buffer of a serving step over w, or
// over own, the buffer of a step that quantizes the weights itself, when w
// is nil. Scale 0 is the unit scale the cuBLASLt plans read: streamFP8Weights
// wrote it into w's buffer, and stepScales writes it into own.
func (w *fp8Weights) stepScales(own cuda.Slice[float32]) (cuda.Slice[float32], error) {
	if w != nil {
		return w.scales, nil
	}
	if err := own.Slice(0, 1).CopyFromHost([]float32{1}); err != nil {
		return cuda.Slice[float32]{}, fmt.Errorf("write unit scale: %w", err)
	}
	return own, nil
}

// An fp8Source is the part of a safetensors checkpoint the loader reads.
type fp8Source interface {
	Info(name string) (safetensors.TensorInfo, bool)
	TensorReader(name string) (*io.SectionReader, error)
}

// fp8LayerMinW holds the smoothing floor the step must pass to a layer's
// two RMSNorms: smooth for a norm whose projections were quantized here
// with its gains folded in, and 0 for one whose projections came quantized,
// whose columns carry no gains.
type fp8LayerMinW struct {
	in, post float32
}

// streamFP8Weights fills d from src for the model cfg. smooth is the
// smoothing floor newServeStep uses when it quantizes a projection.
func streamFP8Weights(src fp8Source, cfg *ModelConfig, d fp8Device, smooth float32) ([]fp8LayerMinW, error) {
	l := newFP8Layout(cfg)
	ops := l.ops(cfg)
	fp8 := make(map[string]bool)
	srcSize := 2
	for _, op := range ops {
		info, ok := src.Info(op.name)
		if !ok {
			return nil, fmt.Errorf("checkpoint has no tensor %q", op.name)
		}
		if !slices.Equal(info.Shape, []int{op.rows, op.cols}) {
			return nil, fmt.Errorf("%s: shape %v, want [%d %d]", op.name, info.Shape, op.rows, op.cols)
		}
		switch info.Dtype {
		case safetensors.F8E4M3:
			if op.mat == fp8Head {
				return nil, fmt.Errorf("%s: an F8_E4M3 LM head is unsupported", op.name)
			}
			fp8[op.name] = true
		case safetensors.BF16, safetensors.F16:
		case safetensors.F32:
			srcSize = 4
		default:
			return nil, fmt.Errorf("%s: dtype %s, want F8_E4M3, BF16, F16, or F32", op.name, info.Dtype)
		}
	}
	minW := make([]fp8LayerMinW, l.layers)
	for i := range minW {
		minW[i] = fp8LayerMinW{smooth, smooth}
	}
	for _, op := range ops {
		if !fp8[op.name] {
			continue
		}
		switch op.norm {
		case fp8InNorm:
			minW[op.layer].in = 0
		case fp8PostNorm:
			minW[op.layer].post = 0
		}
	}

	type residentTensor struct {
		name  string
		t     fp8Resident
		layer int
		n     int
	}
	resident := []residentTensor{
		{"model.embed_tokens.weight", fp8Embed, 0, l.vocab * l.hidden},
		{"model.norm.weight", fp8FinalNorm, 0, l.hidden},
	}
	for i := range l.layers {
		p := fmt.Sprintf("model.layers.%d.", i)
		resident = append(resident,
			residentTensor{p + "input_layernorm.weight", fp8InputNorm, i, l.hidden},
			residentTensor{p + "post_attention_layernorm.weight", fp8PostAttnNorm, i, l.hidden})
		if l.qkNorm {
			resident = append(resident,
				residentTensor{p + "self_attn.q_norm.weight", fp8QNorm, i, l.headDim},
				residentTensor{p + "self_attn.k_norm.weight", fp8KNorm, i, l.headDim})
		}
	}
	for _, r := range resident {
		// The host buffer is read in each tensor's own dtype, so an F32
		// embedding table needs it at four bytes a value even when every
		// projection is half precision.
		if info, ok := src.Info(r.name); ok && info.Dtype == safetensors.F32 {
			srcSize = 4
		}
	}

	stage := l.stageElems()
	if err := d.allocWeights(l); err != nil {
		return nil, fmt.Errorf("allocate fp8 weights: %w", err)
	}
	if err := d.allocStage(stage); err != nil {
		return nil, fmt.Errorf("allocate fp8 staging: %w", err)
	}
	buf := d.hostBuffer(stage * srcSize)
	if err := d.putScales(0, []float32{1}); err != nil {
		return nil, err
	}

	for _, r := range resident {
		err := readBF16Chunks(src, r.name, r.n, stage, buf, func(off int, bf16 []byte) error {
			return d.putResident(r.t, r.layer, off, bf16)
		})
		if err != nil {
			return nil, err
		}
	}

	for _, op := range ops {
		var err error
		if fp8[op.name] {
			err = putFP8Op(src, op, stage, buf, d)
		} else {
			mw := float32(0)
			switch op.norm {
			case fp8InNorm:
				mw = minW[op.layer].in
			case fp8PostNorm:
				mw = minW[op.layer].post
			}
			rows := max(1, stage/op.cols)
			err = readBF16Chunks(src, op.name, op.rows*op.cols, rows*op.cols, buf, func(off int, bf16 []byte) error {
				if err := d.stage(bf16); err != nil {
					return err
				}
				return d.quantize(op, off/op.cols, len(bf16)/2/op.cols, mw)
			})
		}
		if err != nil {
			return nil, fmt.Errorf("%s: %w", op.name, err)
		}
	}
	if err := d.freeStage(); err != nil {
		return nil, fmt.Errorf("free fp8 staging: %w", err)
	}
	return minW, nil
}

// putFP8Op copies an F8_E4M3 projection and its weight_scale into place.
func putFP8Op(src fp8Source, op fp8Op, chunk int, buf []byte, d fp8Device) error {
	name := op.name + "_scale"
	info, ok := src.Info(name)
	if !ok {
		return fmt.Errorf("checkpoint has no tensor %q", name)
	}
	r, err := src.TensorReader(name)
	if err != nil {
		return err
	}
	raw := make([]byte, r.Size())
	if _, err := io.ReadFull(r, raw); err != nil {
		return fmt.Errorf("read %s: %w", name, err)
	}
	scales, err := fp8RowScales(string(info.Dtype), info.Shape, raw, op.rows)
	if err != nil {
		return err
	}
	if err := d.putScales(op.scale, scales); err != nil {
		return err
	}
	q, err := src.TensorReader(op.name)
	if err != nil {
		return err
	}
	if want := int64(op.rows * op.cols); q.Size() != want {
		return fmt.Errorf("holds %d bytes, want %d", q.Size(), want)
	}
	step := max(1, chunk/op.cols) * op.cols
	for off := 0; off < op.rows*op.cols; off += step {
		n := min(step, op.rows*op.cols-off)
		if _, err := io.ReadFull(q, buf[:n]); err != nil {
			return fmt.Errorf("read: %w", err)
		}
		if err := d.putFP8(op, off/op.cols, buf[:n]); err != nil {
			return err
		}
	}
	return nil
}

// readBF16Chunks reads the n values of the named BF16, F16 or F32 tensor
// at most chunk values at a time into buf, rounds each chunk to bfloat16 in
// place, and passes it to put with the offset of its first value.
func readBF16Chunks(src fp8Source, name string, n, chunk int, buf []byte, put func(off int, bf16 []byte) error) error {
	info, ok := src.Info(name)
	if !ok {
		return fmt.Errorf("checkpoint has no tensor %q", name)
	}
	size := info.Dtype.Size()
	switch info.Dtype {
	case safetensors.BF16, safetensors.F16, safetensors.F32:
	default:
		return fmt.Errorf("%s: dtype %s, want BF16, F16, or F32", name, info.Dtype)
	}
	r, err := src.TensorReader(name)
	if err != nil {
		return err
	}
	if want := int64(n * size); r.Size() != want {
		return fmt.Errorf("%s: holds %d bytes, want %d", name, r.Size(), want)
	}
	for off := 0; off < n; off += chunk {
		m := min(chunk, n-off)
		b := buf[:m*size]
		if _, err := io.ReadFull(r, b); err != nil {
			return fmt.Errorf("read %s: %w", name, err)
		}
		if err := put(off, toBF16InPlace(b, info.Dtype)); err != nil {
			return err
		}
	}
	return nil
}

// toBF16InPlace rounds the values in b, of dtype, to bfloat16 and returns
// them, overwriting b. bfloat16 values come back unchanged, so a bfloat16
// checkpoint reaches the device as its own bytes.
func toBF16InPlace(b []byte, dtype safetensors.Dtype) []byte {
	switch dtype {
	case safetensors.F16:
		for i := 0; i+1 < len(b); i += 2 {
			binary.LittleEndian.PutUint16(b[i:], float32ToBfloat16(float16ToFloat32(binary.LittleEndian.Uint16(b[i:]))))
		}
	case safetensors.F32:
		n := len(b) / 4
		for i := range n {
			v := math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
			binary.LittleEndian.PutUint16(b[2*i:], float32ToBfloat16(v))
		}
		return b[:2*n]
	}
	return b
}
