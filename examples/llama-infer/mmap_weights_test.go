package main

import (
	"bytes"
	"flag"
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/safetensors"
)

// writeMisalignedCheckpoint writes a checkpoint whose tensors after the first
// start off a 256-byte boundary, as a stock Hugging Face file's do.
func writeMisalignedCheckpoint(t *testing.T) (string, map[string][]byte) {
	t.Helper()
	dir := t.TempDir()
	payload := func(n int, seed byte) []byte {
		b := make([]byte, n)
		for i := range b {
			b[i] = seed + byte(i*7)
		}
		return b
	}
	tensors := []safetensors.Tensor{
		{Name: "a", Dtype: "BF16", Shape: []int{256}, Data: payload(512, 1)},
		{Name: "b", Dtype: "BF16", Shape: []int{3}, Data: payload(6, 2)},
		{Name: "c", Dtype: "BF16", Shape: []int{2, 64}, Data: payload(256, 3)},
		{Name: "d", Dtype: "F32", Shape: []int{64}, Data: payload(256, 4)},
		{Name: "e", Dtype: "BF16", Shape: []int{5}, Data: payload(10, 5)},
	}
	if err := safetensors.WriteFile(filepath.Join(dir, "model.safetensors"), tensors, nil); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(`{"model_type":"llama"}`), 0o600); err != nil {
		t.Fatal(err)
	}
	want := make(map[string][]byte)
	for _, tt := range tensors {
		want[tt.Name] = tt.Data
	}
	return dir, want
}

func TestWriteAlignedCheckpoint(t *testing.T) {
	src, want := writeMisalignedCheckpoint(t)
	dst := filepath.Join(t.TempDir(), "packed")
	if err := writeAlignedCheckpoint(src, dst); err != nil {
		t.Fatal(err)
	}
	if b, err := os.ReadFile(filepath.Join(dst, "config.json")); err != nil || string(b) != `{"model_type":"llama"}` {
		t.Fatalf("config.json = %q, %v", b, err)
	}
	f, err := safetensors.Open(filepath.Join(dst, "model.safetensors"))
	if err != nil {
		t.Fatalf("packed checkpoint is not valid safetensors: %v", err)
	}
	defer f.Close()
	sw, err := safetensors.OpenSharded(dst)
	if err != nil {
		t.Fatal(err)
	}
	defer sw.Close()
	mc, err := openMappedCheckpoint(dst, sw.Shard)
	if err != nil {
		t.Fatal(err)
	}
	defer mc.Close()
	for name, data := range want {
		got, err := mc.Tensor(name)
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(got.Data, data) {
			t.Errorf("%s bytes changed by packing", name)
		}
		// Packing puts b (6 bytes) after the aligned tensors and e after
		// b, so e is the one tensor left misaligned.
		off := mc.byData[&got.Data[0]].offset
		if aligned, want := off%mmapWeightAlign == 0, name != "e"; aligned != want {
			t.Errorf("%s at file offset %d: aligned %t, want %t", name, off, aligned, want)
		}
	}
}

func TestMappedPlacement(t *testing.T) {
	src, _ := writeMisalignedCheckpoint(t)
	dst := filepath.Join(t.TempDir(), "packed")
	if err := writeAlignedCheckpoint(src, dst); err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct {
		dir  string
		name string
		d    WeightDType
		heap bool
		want bool
	}{
		{dir: dst, name: "a", d: WeightBF16, want: true},
		{dir: dst, name: "c", d: WeightBF16, want: true},
		{dir: dst, name: "a", d: WeightF16},              // dtype differs: needs conversion
		{dir: dst, name: "d", d: WeightBF16},             // F32 source
		{dir: dst, name: "b", d: WeightBF16, want: true}, // follows the aligned tensors
		{dir: dst, name: "e", d: WeightBF16},             // follows b's 6 bytes
		{dir: dst, name: "a", d: WeightBF16, heap: true}, // a copy, not the mapping
		{dir: src, name: "c", d: WeightBF16},             // stock layout is misaligned
	} {
		sw, err := safetensors.OpenSharded(tt.dir)
		if err != nil {
			t.Fatal(err)
		}
		mc, err := openMappedCheckpoint(tt.dir, sw.Shard)
		sw.Close()
		if err != nil {
			t.Fatal(err)
		}
		st, err := mc.Tensor(tt.name)
		if err != nil {
			t.Fatal(err)
		}
		raw := st.Data
		if tt.heap {
			raw = bytes.Clone(raw)
		}
		rt, err := NewRetainedTensor(raw, string(st.Dtype), st.Shape)
		if err != nil {
			t.Fatal(err)
		}
		mt, ok := mc.placement(rt, tt.d)
		if ok != tt.want {
			t.Errorf("%s %s as %s heap=%t: placed %t, want %t", filepath.Base(tt.dir), tt.name, tt.d, tt.heap, ok, tt.want)
		}
		if ok && (mt.name != tt.name || mt.bytes != int64(len(raw))) {
			t.Errorf("%s placed as %+v", tt.name, mt)
		}
		if err := mc.Close(); err != nil {
			t.Fatal(err)
		}
	}
}

func TestLoadMappedRetainedModel(t *testing.T) {
	dir, _ := writeRetainedTestCheckpoint(t, "BF16")
	want, _, err := LoadRetainedModel(dir)
	if err != nil {
		t.Fatal(err)
	}
	got, _, mc, err := loadMappedRetainedModel(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer mc.Close()
	if !reflect.DeepEqual(got.Consumption, want.Consumption) {
		t.Fatalf("consumption = %+v, want %+v", got.Consumption, want.Consumption)
	}
	wantByName := make(map[string]*RetainedTensor)
	want.each(func(name string, rt *RetainedTensor) { wantByName[name] = rt })
	n := 0
	got.each(func(name string, rt *RetainedTensor) {
		n++
		w := wantByName[name]
		if w == nil || rt.DType != w.DType || !bytes.Equal(rt.Raw, w.Raw) {
			t.Errorf("%s differs from the read checkpoint", name)
		}
		// Raw must alias the mapping; a heap copy would defeat the mode.
		mt, ok := mc.byData[&rt.Raw[0]]
		if !ok {
			t.Errorf("%s is not recorded as mapped", name)
			return
		}
		mapped, _, err := mt.file.TensorBytes(mt.name)
		if err != nil || &mapped[0] != &rt.Raw[0] {
			t.Errorf("%s is not read from the mapping (err %v)", name, err)
		}
	})
	if n == 0 || n != len(wantByName) {
		t.Fatalf("mapped model has %d tensors, read model %d", n, len(wantByName))
	}
}

func TestLoadMappedRetainedModelQKNorm(t *testing.T) {
	// Qwen3 HeadDim=128 has 256-byte q_norm and k_norm vectors, so -mmap-pack
	// aligns every tensor, including q_norm and k_norm, for zero-copy placement.
	f := false
	alignedModel := ModelConfig{
		ModelType:         "qwen3",
		HiddenSize:        256,
		IntermediateSize:  512,
		NumHiddenLayers:   2,
		NumAttentionHeads: 4,
		NumKeyValueHeads:  2,
		ExplicitHeadDim:   128,
		VocabSize:         128,
		RmsNormEps:        1e-6,
		RopeTheta:         1e6,
		MaxSeqLen:         32,
		TieWordEmbeddings: true,
		AttentionBias:     &f,
		QKNorm:            true,
	}
	stock := writeTestCheckpoint(t, "BF16", alignedModel)
	packed := filepath.Join(t.TempDir(), "packed")
	if err := writeAlignedCheckpoint(stock, packed); err != nil {
		t.Fatal(err)
	}
	m, cfg, mc, err := loadMappedRetainedModel(packed)
	if err != nil {
		t.Fatal(err)
	}
	defer mc.Close()
	if !cfg.QKNorm || cfg.HeadDim() != 128 {
		t.Fatalf("cfg = %+v, want QKNorm=true HeadDim=128", cfg)
	}
	for i, l := range m.Layers {
		if l.QNorm == nil || l.KNorm == nil || l.QNorm.Elems() != 128 || l.KNorm.Elems() != 128 {
			t.Fatalf("layer %d: missing or wrong-sized QNorm/KNorm", i)
		}
		if _, ok := mc.placement(l.QNorm, WeightBF16); !ok {
			t.Errorf("layer %d: 256-byte q_norm was not placed in mapping", i)
		}
		if _, ok := mc.placement(l.KNorm, WeightBF16); !ok {
			t.Errorf("layer %d: 256-byte k_norm was not placed in mapping", i)
		}
	}
}

func TestBoolFlag(t *testing.T) {
	fs := flag.NewFlagSet("t", flag.ContinueOnError)
	registerServingSettingsFlags(fs)
	if v, err := boolFlag(fs, "mmap-weights"); err != nil || v {
		t.Fatalf("default = %t, %v, want false", v, err)
	}
	if err := fs.Parse([]string{"-mmap-weights"}); err != nil {
		t.Fatal(err)
	}
	if v, err := boolFlag(fs, "mmap-weights"); err != nil || !v {
		t.Fatalf("-mmap-weights = %t, %v, want true", v, err)
	}
	if v, err := boolFlag(fs, "no-such-flag"); err != nil || v {
		t.Fatalf("undefined flag = %t, %v, want false", v, err)
	}
}
