package dfly

import (
	"encoding/binary"
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"

	st "github.com/tmc/lib/nvidia/x/host/safetensors"
)

func TestPackedExpertMatrix(t *testing.T) {
	data := make([]byte, 32)
	data[0], data[16] = 0x72, 0xe3
	m := packedMatrix{data: data, scale: []float32{2, .5}, cols: 64}
	x := make([]float32, 64)
	x[0], x[1], x[32], x[33] = 1, 2, 3, 4
	if got, want := m.mul(x)[0], float32(20.25); got != want {
		t.Fatalf("packed projection = %g, want %g", got, want)
	}
}

type exportOracleTarget struct {
	*oracleTarget
	taps map[int][]float32
}

func (t exportOracleTarget) Hidden(layer int) []float32 { return t.taps[layer] }

func (t exportOracleTarget) Embed(dst []float32, token int) error {
	switch token {
	case 128799:
		token = 1
	case 7:
		token = 0
	case 8, 11, 9, 5, 1:
		token = map[int]int{8: 2, 11: 3, 9: 4, 5: 5, 1: 6}[token]
	default:
		return fmt.Errorf("unknown fixture token %d", token)
	}
	return t.oracleTarget.Embed(dst, token)
}

// LMHead is unused by this hidden-state oracle. The fixture has no target head.
func (exportOracleTarget) LMHead(dst, _ []float32) error { clear(dst); return nil }

func TestExportModelParity(t *testing.T) {
	path := os.Getenv("DFLY2_CHECKPOINT_DIR")
	if path == "" {
		t.Skip("set DFLY2_CHECKPOINT_DIR and DFLY2_ORACLE_DIR for real exported-weight parity")
	}
	dir := os.Getenv("DFLY2_ORACLE_DIR")
	if dir == "" {
		t.Fatal("DFLY2_ORACLE_DIR is required with DFLY2_CHECKPOINT_DIR")
	}
	data, err := os.ReadFile(filepath.Join(path, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	c, err := ParseConfig(data)
	if err != nil {
		t.Fatal(err)
	}
	start := time.Now()
	cp, err := Open(c, path)
	if err != nil {
		t.Fatal(err)
	}
	model, err := NewModel(cp)
	closeErr := cp.Close()
	if err != nil {
		t.Fatal(err)
	}
	if closeErr != nil {
		t.Fatal(closeErr)
	}
	t.Logf("load=%s", time.Since(start))
	if model.c.EnableConfidenceHead {
		t.Fatal("export claims a missing confidence projection")
	}

	open := func(name string) *st.File {
		f, err := st.Open(filepath.Join(dir, name+".safetensors"))
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { f.Close() })
		return f
	}
	input, output := open("inputs"), open("outputs")
	fp := func(f *st.File, name string) []float32 {
		x, err := f.Tensor(name)
		if err != nil {
			t.Fatal(err)
		}
		a, err := st.DecodeFloat32(x.Dtype, x.Data)
		if err != nil {
			t.Fatal(err)
		}
		return a
	}
	latent := fp(input, "latent")
	raw, err := input.Tensor("picks")
	if err != nil {
		t.Fatal(err)
	}
	if len(raw.Data) != 24 || raw.Dtype != st.I32 {
		t.Fatalf("invalid fixture picks %v", raw.Shape)
	}
	target := &oracleTarget{c: c, kv: make(map[int][]float32), top: make(map[int][][]int),
		embeddings: fp(input, "embedding"), final: fp(input, "final"), norm: make([]float32, c.HiddenSize)}
	for i := range target.norm {
		target.norm[i] = 1
	}
	for i, layer := range c.TargetKVLayers {
		target.kv[layer] = latent
		idx := c.TargetIndexLayer[i]
		picks := []int{int(binary.LittleEndian.Uint32(raw.Data[i*8:])), int(binary.LittleEndian.Uint32(raw.Data[i*8+4:]))}
		target.top[idx] = make([][]int, c.BlockSize)
		for j := range target.top[idx] {
			target.top[idx][j] = picks
		}
	}
	block := Block{Anchor: 7, Position: len(latent) / c.HeadDim, Previous: []int{7, 8, 11, 9, 5, 1}}
	view := exportOracleTarget{oracleTarget: target, taps: make(map[int][]float32)}
	for _, layer := range c.TargetLayerIDs {
		tap := fp(input, fmt.Sprintf("hidden_%d", layer))
		if len(tap) != c.HiddenSize {
			t.Fatalf("wrong hidden tap width at layer %d", layer)
		}
		view.taps[layer] = tap
	}
	start = time.Now()
	got, err := model.Forward(view, block)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("forward=%s block=%d", time.Since(start), c.BlockSize)
	if got.Confidence != nil {
		t.Fatal("export produced unbacked confidence values")
	}
	for _, v := range []struct {
		name string
		got  []float32
	}{
		{"hidden", got.Hidden}, {"prenorm_hidden", got.PrenormHidden},
		{"corrected_hidden", got.CorrectedHidden}, {"correction", got.Correction},
	} {
		d := maxDiff(v.got, fp(output, v.name))
		t.Logf("%s max_abs=%.9g", v.name, d)
		if !(d <= 2e-3) {
			t.Errorf("%s exceeded 0.002 max absolute tolerance", v.name)
		}
	}
}
