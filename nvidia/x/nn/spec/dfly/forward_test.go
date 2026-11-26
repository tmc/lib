package dfly

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"math"
	"path/filepath"
	"slices"
	"testing"

	st "github.com/tmc/lib/nvidia/x/host/safetensors"
)

type oracleTarget struct {
	c                             Config
	kv                            map[int][]float32
	top                           map[int][][]int
	final, norm, embeddings, head []float32
}

func (t *oracleTarget) KV(layer int) (int, []float32)           { return 0, t.kv[layer] }
func (t *oracleTarget) TopK(layer, slot int) []int              { return t.top[layer][slot] }
func (t *oracleTarget) LocalWindow(anchor, size int) (int, int) { return max(0, anchor-size), anchor }
func (t *oracleTarget) Hidden(int) []float32                    { return nil }
func (t *oracleTarget) FinalHidden() []float32                  { return t.final }
func (t *oracleTarget) Normalize(dst, x []float32) error {
	copy(dst, rms(x, t.norm, t.c.RMSNormEps))
	return nil
}
func (t *oracleTarget) Embed(dst []float32, token int) error {
	copy(dst, t.embeddings[token*len(dst):])
	return nil
}
func (t *oracleTarget) LMHead(dst, x []float32) error { copy(dst, linear(t.head, x)); return nil }

func TestOracleForward(t *testing.T) {
	c, err := ParseConfig(external(t, "oracle/config.json"))
	if err != nil {
		t.Fatal(err)
	}
	cp, err := Open(c, filepath.Join(oracleDir, "oracle/weights.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	defer cp.Close()
	m, err := NewModel(cp)
	if err != nil {
		t.Fatal(err)
	}
	open := func(name string) *st.File {
		f, err := st.Open(filepath.Join(oracleDir, "oracle", name+".safetensors"))
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { f.Close() })
		return f
	}
	in, want := open("inputs"), open("outputs")
	read := func(f *st.File, name string) st.Tensor {
		v, err := f.Tensor(name)
		if err != nil {
			t.Fatal(err)
		}
		return v
	}
	floats := func(f *st.File, name string) []float32 {
		x := read(f, name)
		out, err := st.DecodeFloat32(x.Dtype, x.Data)
		if err != nil {
			t.Fatal(err)
		}
		return out
	}
	ints := func(f *st.File, name string) []int {
		x := read(f, name)
		size := x.Dtype.Size()
		out := make([]int, len(x.Data)/size)
		for i := range out {
			b := x.Data[i*size:]
			switch x.Dtype {
			case st.I32:
				out[i] = int(int32(binary.LittleEndian.Uint32(b)))
			case st.I64:
				out[i] = int(int64(binary.LittleEndian.Uint64(b)))
			default:
				t.Fatalf("%s is %s, want an index tensor", name, x.Dtype)
			}
		}
		return out
	}
	const hash = "faac50fe83320fc072f134bcf85d7e7368f741a024c7e4ff75ec334a1b8f1bc4"
	if got := fmt.Sprintf("%x", sha256.Sum256(read(want, "logits").Data)); got != hash {
		t.Fatalf("oracle logits hash %s, want %s", got, hash)
	}
	target := &oracleTarget{c: c, kv: make(map[int][]float32), top: make(map[int][][]int),
		final: floats(in, "target_last_hidden"), norm: floats(in, "target_norm_weight"),
		embeddings: m.w["embed_tokens.weight"], head: floats(in, "lm_head")}
	block := Block{Anchor: ints(in, "ids")[0], Position: ints(in, "draft_pos")[0], Previous: ints(in, "prev_ids")}
	for i, l := range c.TargetKVLayers {
		target.kv[l] = floats(in, fmt.Sprintf("context_latent_%d", i))
		key := c.TargetIndexLayer[i]
		idx := ints(in, fmt.Sprintf("sparse_index_%d", i))
		width := len(idx) / c.BlockSize
		for j := 0; j < c.BlockSize; j++ {
			target.top[key] = append(target.top[key], idx[j*width:j*width+c.TargetIndexTopk])
		}
	}
	state, err := m.context(target, 0, block.Position)
	if err != nil {
		t.Fatal(err)
	}
	if &state.rows[0] != &target.kv[c.TargetKVLayers[0]][0] || &state.picks[0][0] != &target.top[c.TargetIndexLayer[0]][0][0] ||
		&state.keys(0, nil)[0][0] != &state.rows[state.picks[0][0]*c.HeadDim] {
		t.Fatal("target KV or top-k storage was copied")
	}
	got, err := m.Forward(target, block)
	if err != nil {
		t.Fatal(err)
	}
	logits := floats(want, "logits")
	top := make([]int, c.BlockSize)
	var maxKL float64
	for i := range top {
		j, k := i*c.VocabSize, (i+1)*c.VocabSize
		top[i] = slices.Index(got.Logits[j:k], slices.Max(got.Logits[j:k]))
		maxKL = max(maxKL, kl(logits[j:k], got.Logits[j:k]))
	}
	if expected := ints(want, "top1"); !slices.Equal(top, expected) || !slices.Equal(top, []int{50, 47, 47, 47, 47, 47}) {
		t.Errorf("top1 = %v, want %v", top, expected)
	}
	logErr := maxDiff(logits, got.Logits)
	confErr := maxDiff(floats(want, "confidence"), got.Confidence)
	corrErr := maxDiff(floats(want, "correction"), got.Correction)
	t.Logf("top1=%v max_abs_logit=%.9g max_slot_KL=%.9g max_abs_confidence=%.9g max_abs_correction=%.9g", top, logErr, maxKL, confErr, corrErr)
	if !(logErr <= 2e-4 && maxKL <= 1e-6 && confErr <= 2e-4 && corrErr <= 2e-4) {
		t.Error("exceeded oracle tolerance")
	}
	if d := maxDiff(got.Fusion, floats(want, "fusion")); !(d <= 2e-4) {
		t.Errorf("fusion diff = %g", d)
	}
	if maxDiff(got.Fusion[:c.HiddenSize], make([]float32, c.HiddenSize)) == 0 {
		t.Error("no fusion at slot zero")
	}
	for i, g := range got.Fusion[c.HiddenSize:] {
		if g != 0 {
			t.Errorf("unexpected fusion at element %d", c.HiddenSize+i)
		}
	}
	without, err := m.forward(target, block, false)
	if err != nil {
		t.Fatal(err)
	}
	if d := maxDiff(without.Correction, got.Correction); !(d > 0) {
		t.Error("attentive correction ablation did not change correction")
	}
}

func maxDiff(a, b []float32) float64 {
	if len(a) != len(b) {
		return math.Inf(1)
	}
	var d float64
	for i, x := range a {
		d = max(d, math.Abs(float64(x)-float64(b[i])))
	}
	return d
}

func kl(a, b []float32) float64 {
	norm := func(x []float32) float64 {
		peak := float64(slices.Max(x))
		var sum float64
		for _, v := range x {
			sum += math.Exp(float64(v) - peak)
		}
		return peak + math.Log(sum)
	}
	na, nb := norm(a), norm(b)
	var sum float64
	for i, x := range a {
		p, q := float64(x)-na, float64(b[i])-nb
		sum += math.Exp(p) * (p - q)
	}
	return sum
}
