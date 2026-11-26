package dfly

import (
	"math/rand"
	"slices"
	"testing"
)

func cedTestConfig() V41CEDConfig {
	ratios := make([]int, 40)
	for i := 2; i < 20; i++ {
		ratios[i] = 2
	}
	for i := 20; i <= 36; i++ {
		ratios[i] = 1
	}
	return V41CEDConfig{
		HiddenSize: 5120, NumHiddenLayers: 40, QLoRARank: 1280, RMSNormEps: 1e-20, MaskTokenID: 128799,
		TokenizerSHA256: v41TokenizerSHA256, CompressionRatios: ratios,
		KVSourceLayers: []int{2, 8, 14, 20}, IndexSourceLayers: []int{2, 8, 14, 20, 24, 28, 32, 36},
		CandidateSourceLayer: 20,
	}
}

func TestCEDTargetGuards(t *testing.T) {
	const v4Tokenizer = "8f9f37ca37fdc4f5fd36d5cf4d3b0e8392edb4e894fd10cc0d70b4957c8633cf"
	backend := &cedGeometryTarget{}
	for _, tc := range []struct {
		name   string
		change func(*V41CEDConfig)
	}{
		{"v4 geometry", func(c *V41CEDConfig) { c.HiddenSize, c.NumHiddenLayers = 4096, 43 }},
		{"v4 tokenizer", func(c *V41CEDConfig) {
			c.TokenizerSHA256 = v4Tokenizer
		}},
		{"source compression", func(c *V41CEDConfig) { c.CompressionRatios[20] = 2 }},
		{"decoder compression", func(c *V41CEDConfig) { c.CompressionRatios[32] = 2 }},
		{"candidate source", func(c *V41CEDConfig) { c.CandidateSourceLayer = 24 }},
		{"wrong CED mapping", func(c *V41CEDConfig) { c.KVSourceLayers = append(c.KVSourceLayers, 28) }},
		{"shared index mapping", func(c *V41CEDConfig) { c.IndexSourceLayers = []int{20, 28, 36} }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := cedTestConfig()
			tc.change(&c)
			if _, err := NewV41CEDTargetAdapter(c, backend); err == nil {
				t.Fatal("accepted incompatible CED pairing")
			}
		})
	}
	c := cedTestConfig()
	c.TokenizerSHA256 = v4Tokenizer
	c.CrossVersion = true
	a, err := NewV41CEDTargetAdapter(c, backend)
	if err != nil {
		t.Fatal(err)
	}
	if a.Pairing() != "cross-version" {
		t.Fatalf("pairing %q", a.Pairing())
	}
	c.CompressionRatios[20] = 2
	if _, err := NewV41CEDTargetAdapter(c, backend); err == nil {
		t.Fatal("cross-version bypassed the compression guard")
	}
}

func TestCEDTargetModelGreedy(t *testing.T) {
	const prefix, generated, anchor = 519, 31, 19
	backend := &cedGeometryTarget{geometryTarget: newGeometryTarget(prefix)}
	ref := newGeometryTarget(prefix)
	c := cedTestConfig()
	adapter, err := NewV41CEDTargetAdapter(c, backend)
	if err != nil {
		t.Fatal(err)
	}
	if adapter.Pairing() != "deepseek-v4.1-flash" {
		t.Fatalf("pairing %q", adapter.Pairing())
	}
	cfg := tinyConfig()
	cfg.HiddenSize, cfg.TargetHiddenSize = 32, 32
	cfg.HeadDim, cfg.QKRopeHeadDim = 512, 4
	cfg.VocabSize, cfg.MaskTokenID = 64, 63
	cfg.MaxPositionEmbeddings = 65536
	cfg.ContextLocalWindow, cfg.TargetIndexTopk = cedWindow, cedTopK
	cfg.TargetNumHiddenLayers = 40
	cfg.TargetLayerIDs = []int{19, 27, 31, 35}
	cfg.NumTargetLayers = len(cfg.TargetLayerIDs)
	cfg.TargetKVLayers = slices.Clone(cedIndexLayers[:])
	cfg.TargetIndexLayer = slices.Clone(cedIndexLayers[:])
	specs, err := cfg.specs()
	if err != nil {
		t.Fatal(err)
	}
	model := &Model{c: cfg, w: make(map[string][]float32)}
	rng := rand.New(rand.NewSource(20261126))
	// Iterate in stable order so the seeded weights are reproducible.
	names := make([]string, 0, len(specs))
	for name := range specs {
		names = append(names, name)
	}
	slices.Sort(names)
	for _, name := range names {
		n := 1
		for _, d := range specs[name].shape {
			n *= d
		}
		w := make([]float32, n)
		for i := range w {
			w[i] = float32(rng.NormFloat64()) * .08
		}
		model.w[name] = w
	}
	for i, layer := range cedIndexLayers {
		view, err := model.context(adapter, i, prefix)
		if err != nil {
			t.Fatal(err)
		}
		if &view.rows[0] != &backend.kv[0][0] {
			t.Fatalf("layer %d copied or remapped layer-20 KV", layer)
		}
		if &view.picks[0][0] != &backend.top[i][0] {
			t.Fatalf("layer %d copied or shared its index-source table", layer)
		}
	}
	for _, layer := range cedHiddenLayers {
		row := adapter.Hidden(layer)
		if len(row) != 5120 || &row[0] != &backend.hidden[layer][0] {
			t.Fatalf("hidden tap %d is not the resident row", layer)
		}
	}
	if a, b := adapter.LocalWindow(prefix, 256); a != prefix-128 || b != prefix {
		t.Fatalf("window [%d,%d)", a, b)
	}
	target := reducedCEDTarget{V41CEDTargetAdapter: adapter}
	d, err := NewSpecDecoder(model, target, anchor, prefix, DecodeOptions{})
	if err != nil {
		t.Fatal(err)
	}
	want := make([]int32, generated)
	token := int32(anchor)
	for i := range want {
		token = ref.advance(token) % 64
		want[i] = token
	}
	got := runSteps(t, d, generated)
	if !slices.Equal(got, want) || d.anchor != token {
		t.Fatalf("tokens %v, want %v", got, want)
	}
	assertGeometryEqual(t, backend.geometryTarget, ref)
	if backend.widest != 6 {
		t.Fatalf("maximum verified block width %d, want 6", backend.widest)
	}
	t.Logf("actual Go Model + CED adapter: tokens=%d steps=%d mean=%g; final state bit-identical", generated, d.Stats().Steps, d.Stats().MeanAcceptedLength)
}

type cedGeometryTarget struct {
	*geometryTarget
	widest int
}

func (g *cedGeometryTarget) KV(layer int) (int, []float32) {
	if layer != cedSourceLayer {
		return 0, nil
	}
	return 0, g.kv[0]
}
func (g *cedGeometryTarget) VerifyBlock(pos int, tokens []int32) ([]int32, func(int) error, error) {
	g.widest = max(g.widest, len(tokens))
	pred, finish, err := g.geometryTarget.VerifyBlock(pos, tokens)
	for i := range pred {
		pred[i] %= 64
	}
	return pred, finish, err
}

// The host test projects only the leading hidden channels for a small
// drafter. The adapter still supplies the unmodified 512-wide CED KV and picks.
type reducedCEDTarget struct{ *V41CEDTargetAdapter }

func (t reducedCEDTarget) FinalHidden() []float32 { return t.V41CEDTargetAdapter.FinalHidden()[:32] }
