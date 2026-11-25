package main

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/host/safetensors"
)

// hostFP8Device is an fp8Device in host memory. It accounts for every byte
// the loader asks it for: live and peak count the weights, the staging
// buffer while it is allocated, and every host buffer, which the loader
// never returns. With discard set it stores nothing, so that a model the
// size of Llama 3.x 70B can be streamed through the accounting alone.
type hostFP8Device struct {
	discard bool

	l        fp8Layout
	live     int
	peak     int
	stageN   int
	staged   []byte
	mats     [fp8Matrices][]byte
	scales   []float32
	resident map[[2]int][]byte

	quants []hostQuant
}

// hostQuant records one quantize call and the bytes staged for it.
type hostQuant struct {
	op     fp8Op
	r0, n  int
	minW   float32
	staged []byte
}

func (d *hostFP8Device) use(n int) {
	d.live += n
	d.peak = max(d.peak, d.live)
}

func (d *hostFP8Device) allocWeights(l fp8Layout) error {
	d.l = l
	d.use(l.weightBytes() + l.residentBytes())
	if d.discard {
		return nil
	}
	for m := range fp8Matrices {
		d.mats[m] = make([]byte, l.bytes(m))
	}
	d.scales = make([]float32, l.numScales())
	d.resident = make(map[[2]int][]byte)
	return nil
}

func (d *hostFP8Device) allocStage(n int) error {
	if d.stageN != 0 {
		return fmt.Errorf("staging allocated twice")
	}
	d.stageN = n
	d.use(2 * n)
	return nil
}

func (d *hostFP8Device) freeStage() error {
	d.live -= 2 * d.stageN
	d.stageN = 0
	return nil
}

func (d *hostFP8Device) hostBuffer(n int) []byte {
	d.use(n)
	return make([]byte, n)
}

func (d *hostFP8Device) putResident(t fp8Resident, layer, off int, bf16 []byte) error {
	if d.discard {
		return nil
	}
	k := [2]int{int(t), layer}
	n := d.l.hidden
	if t == fp8Embed {
		n *= d.l.vocab
	} else if t == fp8QNorm || t == fp8KNorm {
		n = d.l.headDim
	}
	if d.resident[k] == nil {
		d.resident[k] = make([]byte, 2*n)
	}
	copy(d.resident[k][2*off:], bf16)
	return nil
}

func (d *hostFP8Device) stage(bf16 []byte) error {
	if len(bf16) > 2*d.stageN {
		return fmt.Errorf("staged %d bytes into a %d-value buffer", len(bf16), d.stageN)
	}
	if !d.discard {
		d.staged = append(d.staged[:0], bf16...)
	}
	return nil
}

func (d *hostFP8Device) quantize(op fp8Op, r0, n int, minW float32) error {
	if r0 < 0 || n <= 0 || r0+n > op.rows || n*op.cols > d.stageN {
		return fmt.Errorf("quantize %s rows %d+%d of %d", op.name, r0, n, op.rows)
	}
	q := hostQuant{op: op, r0: r0, n: n, minW: minW}
	if !d.discard {
		q.staged = bytes.Clone(d.staged)
	}
	d.quants = append(d.quants, q)
	return nil
}

func (d *hostFP8Device) putFP8(op fp8Op, r0 int, q []byte) error {
	if !d.discard {
		copy(d.mats[op.mat][d.l.offset(op, r0):], q)
	}
	return nil
}

func (d *hostFP8Device) putScales(off int, s []float32) error {
	if !d.discard {
		copy(d.scales[off:], s)
	}
	return nil
}

// shapeSource is an fp8Source of tensors that have shapes and dtypes but,
// apart from the scales, no data: reads succeed and leave the buffer as it
// was.
type shapeSource map[string]shapeTensor

type shapeTensor struct {
	safetensors.TensorInfo
	data []byte // nil for none
}

func (s shapeSource) Info(name string) (safetensors.TensorInfo, bool) {
	t, ok := s[name]
	return t.TensorInfo, ok
}

func (s shapeSource) TensorReader(name string) (*io.SectionReader, error) {
	t, ok := s[name]
	if !ok {
		return nil, fmt.Errorf("no tensor %q", name)
	}
	if t.data != nil {
		return io.NewSectionReader(bytes.NewReader(t.data), 0, t.Size), nil
	}
	return io.NewSectionReader(nothingReaderAt{}, 0, t.Size), nil
}

type nothingReaderAt struct{}

func (nothingReaderAt) ReadAt(p []byte, off int64) (int, error) { return len(p), nil }

// newShapeSource declares every tensor of cfg in dtype, with the
// projections in proj.
func newShapeSource(cfg *ModelConfig, dtype, proj safetensors.Dtype) shapeSource {
	s := shapeSource{}
	for _, e := range expectedCheckpointTensors(cfg) {
		if e.name == "lm_head.weight" && cfg.TieWordEmbeddings {
			continue
		}
		d := dtype
		if isFP8Projection(e.name) {
			d = proj
		}
		n, _ := elemCount(e.shape)
		s[e.name] = shapeTensor{TensorInfo: safetensors.TensorInfo{Name: e.name, Dtype: d, Shape: e.shape, Size: int64(n * d.Size())}}
		if d == safetensors.F8E4M3 {
			sn := strings.TrimSuffix(e.name, ".weight") + ".weight_scale"
			s[sn] = shapeTensor{safetensors.TensorInfo{Name: sn, Dtype: safetensors.F32, Shape: []int{}, Size: 4}, []byte{0, 0, 0x80, 0x3f}}
		}
	}
	return s
}

// legacyQuantRow is what newServeStep's in-step quantization does to one
// output row: the source row it reads, the norm it folds in, the floor it
// passes, and where the row and its scale land.
type legacyQuantRow struct {
	src    string
	srcRow int
	norm   fp8Norm
	minW   float32
	mat    fp8Matrix
	byteAt int
	scale  int
}

// legacyQuantRows transcribes the fp8 quantization of newServeStep at
// 74d99f13a: per layer it quantizes the concatenated q, k and v rows with
// the input norm, o, the concatenated gate and up rows with the post norm,
// and down, then the LM head, advancing one scale cursor from 4 by each
// launch's row count.
func legacyQuantRows(cfg *ModelConfig, smooth float32) []legacyQuantRow {
	h, inter, vocab := cfg.HiddenSize, cfg.IntermediateSize, cfg.VocabSize
	hd := cfg.HeadDim()
	qDim, kvDim := cfg.NumAttentionHeads*hd, cfg.NumKeyValueHeads*hd
	qkvDim := qDim + 2*kvDim
	var out []legacyQuantRow
	wScaleOff := 4
	quantW := func(srcs []string, srcRows []int, norm fp8Norm, minW float32, mat fp8Matrix, dstBase, rows, cols int) {
		for r := range rows {
			src, sr := srcs[0], r
			for k := 0; sr >= srcRows[k]; k++ {
				sr -= srcRows[k]
				src = srcs[k+1]
			}
			out = append(out, legacyQuantRow{src, sr, norm, minW, mat, dstBase + r*cols, wScaleOff + r})
		}
		wScaleOff += rows
	}
	for i := range cfg.NumHiddenLayers {
		p := fmt.Sprintf("model.layers.%d.", i)
		quantW([]string{p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"},
			[]int{qDim, kvDim, kvDim}, fp8InNorm, smooth, fp8QKV, i*qkvDim*h, qkvDim, h)
		quantW([]string{p + "self_attn.o_proj.weight"}, []int{h}, fp8NoNorm, 0, fp8O, i*h*qDim, h, qDim)
		quantW([]string{p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"},
			[]int{inter, inter}, fp8PostNorm, smooth, fp8GateUp, i*2*inter*h, 2*inter, h)
		quantW([]string{p + "mlp.down_proj.weight"}, []int{h}, fp8NoNorm, 0, fp8Down, i*h*inter, h, inter)
	}
	head := "lm_head.weight"
	if cfg.TieWordEmbeddings {
		head = "model.embed_tokens.weight"
	}
	quantW([]string{head}, []int{vocab}, fp8NoNorm, 0, fp8Head, 0, vocab, h)
	return out
}

// TestStreamFP8MatchesInStepQuantization pins the bytes the default 1B and
// 8B fp8 serving step quantizes. ServeQuantRowsBF16ToFP8 quantizes each row
// on its own, from the row, the norm gains and the floor, so two loads that
// give every output row the same source row, norm and floor and put its
// bytes and scale in the same place store the same bytes. The streaming
// load must do that for every row the in-step quantization did.
func TestStreamFP8MatchesInStepQuantization(t *testing.T) {
	const smooth = 0.24
	for _, tc := range []struct {
		name string
		cfg  ModelConfig
	}{
		{"llama3.2-1b", llama32_1BShape},
		{"llama3.1-8b", llama31_8BShape},
		{"tied", func() ModelConfig { c := llama32_1BShape; c.TieWordEmbeddings = true; c.NumHiddenLayers = 2; return c }()},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d := &hostFP8Device{discard: true}
			minW, err := streamFP8Weights(newShapeSource(&tc.cfg, safetensors.BF16, safetensors.BF16), &tc.cfg, d, smooth)
			if err != nil {
				t.Fatal(err)
			}
			for i, m := range minW {
				if m.in != smooth || m.post != smooth {
					t.Fatalf("layer %d floors %+v, want %g for both norms", i, m, float32(smooth))
				}
			}
			l := newFP8Layout(&tc.cfg)
			want := legacyQuantRows(&tc.cfg, smooth)
			i, bad := 0, 0
			for _, q := range d.quants {
				for r := q.r0; r < q.r0+q.n; r++ {
					got := legacyQuantRow{q.op.name, r, q.op.norm, q.minW, q.op.mat, l.offset(q.op, r), q.op.scale + r}
					if i < len(want) && got != want[i] {
						if bad++; bad <= 3 {
							t.Errorf("row %d: streaming %+v, in-step %+v", i, got, want[i])
						}
					}
					i++
				}
			}
			if i != len(want) || bad > 0 {
				t.Fatalf("streaming quantizes %d rows, in-step %d; %d differ", i, len(want), bad)
			}
			if l.numScales() != 4+tc.cfg.NumHiddenLayers*(l.qkvRows()+2*tc.cfg.HiddenSize+2*tc.cfg.IntermediateSize)+tc.cfg.VocabSize {
				t.Errorf("numScales %d differs from newServeStep's numW", l.numScales())
			}
		})
	}
}

// TestStreamFP8PeakMemory streams a Llama 3.x 70B-shaped checkpoint through
// the accounting device. The peak may hold the fp8 result, the bfloat16
// embedding table and norms, one staging buffer for the largest projection
// and one host read buffer of the same size; after the load only the
// result and the host buffer remain.
func TestStreamFP8PeakMemory(t *testing.T) {
	cfg := llama33_70BShape
	l := newFP8Layout(&cfg)
	const gib = 1 << 30
	for _, tc := range []struct {
		name string
		proj safetensors.Dtype
	}{
		{"bf16 checkpoint", safetensors.BF16},
		{"fp8 checkpoint", safetensors.F8E4M3},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d := &hostFP8Device{discard: true}
			if _, err := streamFP8Weights(newShapeSource(&cfg, safetensors.BF16, tc.proj), &cfg, d, 0.24); err != nil {
				t.Fatal(err)
			}
			stage := cfg.IntermediateSize * cfg.HiddenSize
			if d.stageN != 0 {
				t.Errorf("staging buffer of %d values still allocated", d.stageN)
			}
			result := l.weightBytes() + l.residentBytes()
			if want := result + 2*stage + 2*stage; d.peak != want {
				t.Errorf("peak %d bytes (%.2f GiB), want result %d + staging %d + host buffer %d", d.peak, float64(d.peak)/gib, result, 2*stage, 2*stage)
			}
			if want := result + 2*stage; d.live != want {
				t.Errorf("after load %d bytes live, want result %d + host buffer %d", d.live, result, 2*stage)
			}
			// The bulk load uploaded every weight in bfloat16 before
			// quantizing: about 131 GiB for 70B, more than a GB10 holds.
			bulk := 2 * (cfg.NumHiddenLayers*(l.qkvRows()*l.hidden+l.hidden*l.qDim+3*l.inter*l.hidden) + 2*l.vocab*l.hidden)
			if d.peak > 70*gib || bulk < 128*gib {
				t.Errorf("peak %.2f GiB, bulk %.2f GiB", float64(d.peak)/gib, float64(bulk)/gib)
			}
			t.Logf("peak %.2f GiB (fp8 weights and scales %.2f GiB), bulk bf16 %.2f GiB", float64(d.peak)/gib, float64(l.weightBytes())/gib, float64(bulk)/gib)
		})
	}
}

// fp8TinyConfig is a model small enough to write to disk in a test.
var fp8TinyConfig = ModelConfig{HiddenSize: 8, IntermediateSize: 12, NumHiddenLayers: 2,
	NumAttentionHeads: 4, NumKeyValueHeads: 2, VocabSize: 20, MaxSeqLen: 16}

// writeFP8Checkpoint writes a checkpoint of fp8TinyConfig to dir. fp8
// selects the projections stored as F8_E4M3, each with a weight_scale from
// scale; the rest are BF16. It returns the tensors written, by name.
func writeFP8Checkpoint(t *testing.T, dir string, fp8 func(string) bool, scale func(name string, rows int) safetensors.Tensor) map[string]safetensors.Tensor {
	t.Helper()
	cfg := fp8TinyConfig
	rng := rand.New(rand.NewPCG(1, 2))
	byName := make(map[string]safetensors.Tensor)
	var all []safetensors.Tensor
	for _, e := range expectedCheckpointTensors(&cfg) {
		n, _ := elemCount(e.shape)
		tn := safetensors.Tensor{Name: e.name, Dtype: safetensors.BF16, Shape: e.shape}
		if isFP8Projection(e.name) && fp8(e.name) {
			tn.Dtype = safetensors.F8E4M3
			tn.Data = make([]byte, n)
			for i := range tn.Data {
				tn.Data[i] = byte(rng.IntN(0x7f)) | byte(rng.IntN(2))<<7 // no NaN codes
			}
			s := scale(strings.TrimSuffix(e.name, ".weight")+".weight_scale", e.shape[0])
			byName[s.Name] = s
			all = append(all, s)
		} else {
			v := make([]float32, n)
			for i := range v {
				v[i] = float32(rng.NormFloat64())
			}
			tn.Data = bf16Bytes(v...)
		}
		byName[e.name] = tn
		all = append(all, tn)
	}
	if err := safetensors.WriteFile(filepath.Join(dir, "model.safetensors"), all, nil); err != nil {
		t.Fatal(err)
	}
	return byName
}

func perChannelScale(name string, rows int) safetensors.Tensor {
	v := make([]float32, rows)
	for i := range v {
		v[i] = 0.001 * float32(i+1)
	}
	return safetensors.Tensor{Name: name, Dtype: safetensors.BF16, Shape: []int{rows, 1}, Data: bf16Bytes(v...)}
}

// TestStreamFP8PreQuantized loads an F8_E4M3 checkpoint from disk and
// checks that every projection's bytes and scales land where the serving
// step reads them, unchanged, and that the BF16 LM head is quantized in
// row ranges that fit the staging buffer.
func TestStreamFP8PreQuantized(t *testing.T) {
	cfg := fp8TinyConfig
	dir := t.TempDir()
	// Layer 0's q, k and v come quantized and its gate and up do not, so
	// layer 0 smooths only its post-attention norm.
	isFP8 := func(name string) bool {
		return !strings.HasPrefix(name, "model.layers.0.mlp.gate_proj") && !strings.HasPrefix(name, "model.layers.0.mlp.up_proj")
	}
	written := writeFP8Checkpoint(t, dir, isFP8, perChannelScale)
	sw, err := safetensors.OpenSharded(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer sw.Close()
	d := &hostFP8Device{}
	minW, err := streamFP8Weights(sw, &cfg, d, 0.24)
	if err != nil {
		t.Fatal(err)
	}
	if want := []fp8LayerMinW{{0, 0.24}, {0, 0}}; minW[0] != want[0] || minW[1] != want[1] {
		t.Errorf("floors %+v, want %+v", minW, want)
	}
	l := newFP8Layout(&cfg)
	for _, op := range l.ops(&cfg) {
		if !isFP8(op.name) || op.mat == fp8Head {
			continue
		}
		off := l.offset(op, 0)
		if got := d.mats[op.mat][off : off+op.rows*op.cols]; !bytes.Equal(got, written[op.name].Data) {
			t.Errorf("%s: fp8 bytes at %d differ from the checkpoint", op.name, off)
		}
		for r := range op.rows {
			if got, want := d.scales[op.scale+r], bfloat16ToFloat32(float32ToBfloat16(0.001*float32(r+1))); got != want {
				t.Errorf("%s row %d: scale %g, want %g", op.name, r, got, want)
				break
			}
		}
	}
	if d.scales[0] != 1 {
		t.Errorf("unit scale %g, want 1", d.scales[0])
	}
	if got, want := d.resident[[2]int{int(fp8Embed), 0}], written["model.embed_tokens.weight"].Data; !bytes.Equal(got, want) {
		t.Error("embedding table differs from the checkpoint")
	}
	if got, want := d.resident[[2]int{int(fp8PostAttnNorm), 1}], written["model.layers.1.post_attention_layernorm.weight"].Data; !bytes.Equal(got, want) {
		t.Error("layer 1 post-attention norm differs from the checkpoint")
	}
	quantized := map[string]int{}
	for _, q := range d.quants {
		src := written[q.op.name].Data[q.r0*q.op.cols*2 : (q.r0+q.n)*q.op.cols*2]
		if !bytes.Equal(q.staged, src) {
			t.Errorf("%s rows %d+%d: staged bytes differ from the checkpoint", q.op.name, q.r0, q.n)
		}
		quantized[q.op.name] += q.n
		if want := minW[q.op.layer].post; q.op.norm == fp8PostNorm && q.minW != want {
			t.Errorf("%s floor %g, want %g", q.op.name, q.minW, want)
		}
	}
	if want := map[string]int{"model.layers.0.mlp.gate_proj.weight": 12, "model.layers.0.mlp.up_proj.weight": 12, "lm_head.weight": 20}; fmt.Sprint(quantized) != fmt.Sprint(want) {
		t.Errorf("quantized rows %v, want %v", quantized, want)
	}
	// The staging buffer holds the largest projection, 12x8 values, so the
	// 20x8 head goes in two ranges of 12 and 8 rows.
	if n := len(d.quants); n != 4 || d.quants[2].n != 12 || d.quants[3].r0 != 12 {
		t.Errorf("quantize calls %d, want gate, up, and the head in two ranges", n)
	}
}

// TestStreamFP8Rejects plants one defect per case in a checkpoint on disk.
// Each must fail the load.
func TestStreamFP8Rejects(t *testing.T) {
	cfg := fp8TinyConfig
	all := func(string) bool { return true }
	for _, tc := range []struct {
		name  string
		scale func(name string, rows int) safetensors.Tensor
		edit  func(t *testing.T, dir string)
		want  string
	}{
		{name: "scale per input column", scale: func(name string, rows int) safetensors.Tensor {
			s := perChannelScale(name, rows)
			s.Shape = []int{1, rows}
			return s
		}, want: "block-wise and per-input-column scales are unsupported"},
		{name: "scale of zero", scale: func(name string, rows int) safetensors.Tensor {
			return safetensors.Tensor{Name: name, Dtype: safetensors.F32, Shape: []int{}, Data: make([]byte, 4)}
		}, want: "weight_scale 0 is 0"},
		{name: "truncated file", scale: perChannelScale, edit: func(t *testing.T, dir string) {
			p := filepath.Join(dir, "model.safetensors")
			st, err := os.Stat(p)
			if err != nil {
				t.Fatal(err)
			}
			if err := os.Truncate(p, st.Size()-1); err != nil {
				t.Fatal(err)
			}
		}, want: "tensors cover"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			writeFP8Checkpoint(t, dir, all, tc.scale)
			if tc.edit != nil {
				tc.edit(t, dir)
			}
			sw, err := safetensors.OpenSharded(dir)
			if err == nil {
				defer sw.Close()
				_, err = streamFP8Weights(sw, &cfg, &hostFP8Device{}, 0.24)
			}
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("load = %v, want %q", err, tc.want)
			}
		})
	}

	// A source whose readers disagree with its own headers, which the
	// safetensors reader never produces, is still caught by the loader.
	for _, tc := range []struct {
		name string
		edit func(shapeSource)
		want string
	}{
		{"short fp8 tensor", func(s shapeSource) {
			info := s["model.layers.0.self_attn.q_proj.weight"]
			info.Size--
			s["model.layers.0.self_attn.q_proj.weight"] = info
		}, "holds 63 bytes, want 64"},
		{"short bf16 tensor", func(s shapeSource) {
			info := s["model.norm.weight"]
			info.Size -= 2
			s["model.norm.weight"] = info
		}, "model.norm.weight: holds 14 bytes, want 16"},
		{"E5M2 projection", func(s shapeSource) {
			info := s["model.layers.1.mlp.down_proj.weight"]
			info.Dtype = safetensors.F8E5M2
			s["model.layers.1.mlp.down_proj.weight"] = info
		}, "dtype F8_E5M2"},
		{"fp8 LM head", func(s shapeSource) {
			info := s["lm_head.weight"]
			info.Dtype, info.Size = safetensors.F8E4M3, info.Size/2
			s["lm_head.weight"] = info
		}, "F8_E4M3 LM head is unsupported"},
		// Not a defect: the host buffer must hold an F32 embedding table
		// read in chunks sized for fp8 and BF16 projections.
		{"F32 embedding", func(s shapeSource) {
			info := s["model.embed_tokens.weight"]
			info.Dtype, info.Size = safetensors.F32, 2*info.Size
			s["model.embed_tokens.weight"] = info
		}, ""},
		{"wrong shape", func(s shapeSource) {
			info := s["model.layers.1.self_attn.o_proj.weight"]
			info.Shape = []int{16, 4}
			s["model.layers.1.self_attn.o_proj.weight"] = info
		}, "shape [16 4], want [8 8]"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			src := newShapeSource(&cfg, safetensors.BF16, safetensors.F8E4M3)
			tc.edit(src)
			_, err := streamFP8Weights(src, &cfg, &hostFP8Device{}, 0.24)
			if tc.want == "" {
				if err != nil {
					t.Fatalf("load: %v", err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("load = %v, want %q", err, tc.want)
			}
		})
	}
}

// TestFP8StepScalesLoaded checks that a serving step over weights from
// loadFP8Weights takes their scale buffer and writes nothing into its own,
// which it never allocates: -precision fp8 once panicked at startup writing
// the unit scale into that empty buffer. TestStreamFP8PreQuantized checks
// that the loaded buffer holds the unit scale.
func TestFP8StepScalesLoaded(t *testing.T) {
	cfg := fp8TinyConfig
	w := &fp8Weights{layout: newFP8Layout(&cfg)}
	if _, err := w.stepScales(cuda.Slice[float32]{}); err != nil {
		t.Fatalf("stepScales: %v", err)
	}
}

func TestToBF16InPlace(t *testing.T) {
	vals := []float32{0, 1, -2.5, 3.14159, 65504, 1e-3}
	want := bf16Bytes(vals...)
	f32 := make([]byte, 4*len(vals))
	f16 := make([]byte, 2*len(vals))
	for i, v := range vals {
		binary.LittleEndian.PutUint32(f32[4*i:], math.Float32bits(v))
		binary.LittleEndian.PutUint16(f16[2*i:], float32ToFloat16(v))
	}
	if got := toBF16InPlace(f32, safetensors.F32); !bytes.Equal(got, want) {
		t.Errorf("F32: % x, want % x", got, want)
	}
	// F16 rounds first, so compare with the F16 value rounded again.
	var want16 []float32
	for _, v := range vals {
		want16 = append(want16, float16ToFloat32(float32ToFloat16(v)))
	}
	if got := toBF16InPlace(f16, safetensors.F16); !bytes.Equal(got, bf16Bytes(want16...)) {
		t.Errorf("F16: % x, want % x", got, bf16Bytes(want16...))
	}
	if b := bf16Bytes(vals...); !bytes.Equal(toBF16InPlace(b, safetensors.BF16), want) {
		t.Error("BF16 values changed")
	}
}

// TestFP8StreamQKNorm verifies that streamFP8Weights streams per-layer q_norm
// and k_norm weights as resident BF16 tensors when cfg.QKNorm is true.
func TestFP8StreamQKNorm(t *testing.T) {
	model := qwen3Tiny()
	dir := writeTestCheckpoint(t, "BF16", model)
	cfg, err := LoadModelConfig(dir)
	if err != nil {
		t.Fatal(err)
	}
	if !cfg.QKNorm {
		t.Fatalf("cfg.QKNorm = false, want true")
	}
	sw, err := safetensors.OpenSharded(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer sw.Close()
	dev := &hostFP8Device{}
	if _, err := streamFP8Weights(sw, cfg, dev, 0.24); err != nil {
		t.Fatalf("streamFP8Weights(QKNorm): %v", err)
	}
	hd := cfg.HeadDim()
	for i := range cfg.NumHiddenLayers {
		p := fmt.Sprintf("model.layers.%d.self_attn.", i)
		for _, tc := range []struct {
			name string
			res  fp8Resident
		}{
			{p + "q_norm.weight", fp8QNorm},
			{p + "k_norm.weight", fp8KNorm},
		} {
			got := dev.resident[[2]int{int(tc.res), i}]
			if len(got) != 2*hd {
				t.Fatalf("layer %d %s: got %d bytes, want %d", i, tc.name, len(got), 2*hd)
			}
			r, err := sw.TensorReader(tc.name)
			if err != nil {
				t.Fatalf("TensorReader(%s): %v", tc.name, err)
			}
			want, err := io.ReadAll(r)
			if err != nil {
				t.Fatalf("ReadAll(%s): %v", tc.name, err)
			}
			if !bytes.Equal(got, want) {
				t.Errorf("layer %d %s: bytes mismatch (%x != %x)", i, tc.name, got, want)
			}
		}
	}
}
