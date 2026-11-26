package dfly

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"math"
	"slices"
	"testing"
)

func TestDecodeBitIdentical(t *testing.T) {
	const generated = 31
	for _, prefix := range []int{3, 137, 519} {
		ref := newGeometryTarget(prefix)
		const anchor = 19
		token := int32(anchor)
		want := make([]int32, generated)
		var encoded []byte
		for i := range want {
			token = ref.advance(token)
			want[i] = token
			encoded = binary.LittleEndian.AppendUint32(encoded, uint32(token))
		}
		t.Logf("prefix=%d greedy_token_sha256=%x", prefix, sha256.Sum256(encoded))
		for _, tc := range []struct {
			name           string
			wrong, partial bool
			cap            int
			confidence     float32
			wantSteps      int
		}{
			{name: "agree", cap: 5, wantSteps: 6},
			{name: "adversarial", wrong: true, cap: 5, wantSteps: 31},
			{name: "partial-reject", partial: true, cap: 5, wantSteps: 16},
			{name: "cap-two", cap: 2, wantSteps: 11},
			{name: "confidence-mid", cap: 5, confidence: .5, wantSteps: 16},
			{name: "confidence-high", cap: 5, confidence: .99, wantSteps: 31},
		} {
			t.Run(fmt.Sprintf("%d/%s", prefix, tc.name), func(t *testing.T) {
				target := newGeometryTarget(prefix)
				d := &SpecDecoder{target: target, anchor: anchor, vocab: geometryVocab, cap: tc.cap, confidence: tc.confidence,
					stats: DecodeStats{ContextLength: prefix}}
				reader := Model{c: Config{BlockSize: 6, HeadDim: 512, TargetKVLayers: []int{28, 32, 36}, TargetIndexLayer: []int{28, 32, 36},
					TargetIndexTopk: 512, ContextLocalWindow: 128}}
				borrows := 0
				d.propose = func(state TargetState, block Block, limit int, confidence float32) ([]int32, error) {
					for i, layer := range reader.c.TargetKVLayers {
						view, err := reader.context(state, i, block.Position)
						if err != nil {
							t.Fatal(err)
						}
						if &view.rows[0] != &target.kv[i][0] {
							t.Fatal("KV rows were copied")
						}
						for slot, picks := range view.picks {
							borrowed := target.TopK(layer, slot)
							if &picks[0] != &borrowed[0] {
								t.Fatal("top-k table was copied")
							}
							wantRow := view.start
							if picks[0] < view.start {
								wantRow = picks[0]
							}
							if &view.keys(slot, nil)[0][0] != &target.kv[i][wantRow*512] {
								t.Fatal("attention key was copied")
							}
							borrows++
						}
					}
					for _, layer := range []int{19, 27, 31, 35} {
						if len(state.Hidden(layer)) != 5120 {
							t.Fatal("wrong target hidden width")
						}
					}
					token := int32(block.Anchor)
					seed := target.state
					var out []int32
					for i := 0; i < limit; i++ {
						p := float32(.1)
						if i == 0 {
							p = .9
						}
						if p < confidence {
							break
						}
						seed, token = geometryTransition(seed, token, block.Position+i)
						if tc.wrong || tc.partial && i == 1 {
							token = (token + 1) % geometryVocab
						}
						out = append(out, token)
					}
					return out, nil
				}
				got := runSteps(t, d, generated)
				if !slices.Equal(got, want) {
					t.Fatalf("tokens %v, want %v", got, want)
				}
				assertGeometryEqual(t, target, ref)
				stats := d.Stats()
				if stats.Steps != tc.wantSteps || stats.Steps != target.verifies || stats.ContextLength != prefix+generated ||
					stats.TokensGenerated != generated || len(stats.AcceptedPerStep) != stats.Steps || d.anchor != token || borrows == 0 {
					t.Fatalf("stats %+v, verifies=%d, borrows=%d, pending=%d want %d", stats, target.verifies, borrows, d.anchor, token)
				}
				t.Logf("tokens=%d steps=%d mean=%.9g borrowed_layer_slot_views=%d target_state=bit-identical", generated, stats.Steps, stats.MeanAcceptedLength, borrows)
			})
		}
	}
}

func runSteps(t *testing.T, d *SpecDecoder, budget int) []int32 {
	t.Helper()
	var out []int32
	for len(out) < budget {
		tokens, err := d.Step(budget - len(out))
		if err != nil {
			t.Fatal(err)
		}
		out = append(out, tokens...)
	}
	return out
}

// geometryTarget is a deterministic recurrent model with V4.1 dimensions
// and compressed-cache layer IDs. Its arithmetic is synthetic.
const geometryVocab = 129280

var geometryLayers = [3]int{28, 32, 36}

type geometryTarget struct {
	state    uint64
	position int
	kv       [3][]float32
	top      [3][]int
	hidden   [40][]float32
	verifies int
}

func newGeometryTarget(prefix int) *geometryTarget {
	g := &geometryTarget{state: 0x53504543}
	for i := range g.hidden {
		g.hidden[i] = make([]float32, 5120)
	}
	for i := 0; i < prefix; i++ {
		g.advance(int32((i*71 + 97) % geometryVocab))
	}
	return g
}

func geometryTransition(seed uint64, token int32, position int) (uint64, int32) {
	for l := 0; l < 40; l++ {
		seed = seed*6364136223846793005 + uint64(token) + uint64(position*40+l+1)
		seed ^= seed >> 23
	}
	return seed, int32((seed >> 17) % geometryVocab)
}

func (g *geometryTarget) advance(token int32) int32 {
	next, prediction := geometryTransition(g.state, token, g.position)
	g.appendState(next)
	return prediction
}

func (g *geometryTarget) appendState(seed uint64) {
	g.state = seed
	g.position++
	for i := range g.kv {
		for j := 0; j < 512; j++ {
			g.kv[i] = append(g.kv[i], geometryValue(seed, geometryLayers[i], j))
		}
		if len(g.top[i]) < 512 {
			g.top[i] = append(g.top[i], g.position-1)
		} else {
			g.top[i][int((seed+uint64(geometryLayers[i]))%512)] = g.position - 1
		}
	}
	for l, row := range g.hidden {
		for i := range row {
			row[i] = geometryValue(seed, l, i)
		}
	}
}

func geometryValue(seed uint64, layer, index int) float32 {
	x := seed + uint64(layer*5120+index)*0x9e3779b97f4a7c15
	return float32(int32(x>>40)) / 16777216
}

func (g *geometryTarget) VerifyBlock(position int, tokens []int32) ([]int32, func(int) error, error) {
	if position != g.position {
		return nil, nil, fmt.Errorf("verify position %d, cache at %d", position, g.position)
	}
	g.verifies++
	// Stage only this block. Commit appends its accepted prefix without
	// replaying the synthetic transition or touching the rejected suffix.
	pred := make([]int32, len(tokens))
	stage := make([]uint64, len(tokens))
	seed := g.state
	for i, token := range tokens {
		seed, pred[i] = geometryTransition(seed, token, position+i)
		stage[i] = seed
	}
	return pred, func(n int) error {
		for _, seed := range stage[:n] {
			g.appendState(seed)
		}
		return nil
	}, nil
}

func (g *geometryTarget) KV(layer int) (int, []float32) {
	return 0, g.kv[slices.Index(geometryLayers[:], layer)]
}
func (g *geometryTarget) TopK(layer, slot int) []int {
	return g.top[slices.Index(geometryLayers[:], layer)]
}
func (g *geometryTarget) LocalWindow(anchor, width int) (int, int) {
	return max(0, anchor-width), anchor
}
func (g *geometryTarget) Hidden(layer int) []float32       { return g.hidden[layer] }
func (g *geometryTarget) FinalHidden() []float32           { return g.hidden[39] }
func (g *geometryTarget) Normalize(dst, x []float32) error { copy(dst, x); return nil }
func (g *geometryTarget) Embed(dst []float32, token int) error {
	for i := range dst {
		dst[i] = geometryValue(uint64(token), 0, i)
	}
	return nil
}
func (g *geometryTarget) LMHead(dst, x []float32) error {
	for i := range dst {
		dst[i] = x[i%len(x)]
	}
	return nil
}

func assertGeometryEqual(t *testing.T, got, want *geometryTarget) {
	t.Helper()
	equalBits := func(a, b []float32) bool {
		return slices.EqualFunc(a, b, func(x, y float32) bool { return math.Float32bits(x) == math.Float32bits(y) })
	}
	if got.position != want.position || got.state != want.state {
		t.Fatal("target recurrence differs")
	}
	for i := range got.kv {
		if !equalBits(got.kv[i], want.kv[i]) || !slices.Equal(got.top[i], want.top[i]) {
			t.Fatalf("cache mismatch in layer %d", geometryLayers[i])
		}
	}
	for i := range got.hidden {
		if !equalBits(got.hidden[i], want.hidden[i]) {
			t.Fatalf("hidden mismatch in layer %d", i)
		}
	}
}

func TestSpecDecoderModel(t *testing.T) {
	c := tinyConfig()
	specs, err := c.specs()
	if err != nil {
		t.Fatal(err)
	}
	m := &Model{c: c, w: make(map[string][]float32)}
	threshold := float32(.75)
	for name, s := range specs {
		count := 1
		for _, d := range s.shape {
			count *= d
		}
		m.w[name] = make([]float32, count)
	}
	for _, tc := range []struct {
		name  string
		token int32
		opts  DecodeOptions
		steps int
	}{
		{name: "accept", steps: 3},
		{name: "reject", token: 1, steps: 13},
		{name: "confidence-stop", opts: DecodeOptions{MinConfidence: &threshold}, steps: 13},
		{name: "cap", opts: DecodeOptions{ProposalCap: 2}, steps: 5},
	} {
		t.Run(tc.name, func(t *testing.T) {
			target := &tinyVerifyTarget{c: c, next: tc.token}
			d, err := NewSpecDecoder(m, target, 2, 0, tc.opts)
			if err != nil {
				t.Fatal(err)
			}
			got := runSteps(t, d, 13)
			want := make([]int32, 13)
			for i := range want {
				want[i] = tc.token
			}
			if !slices.Equal(got, want) || !slices.Equal(target.committed, append([]int32{2}, want[:12]...)) {
				t.Fatalf("tokens %v, committed %v", got, target.committed)
			}
			if s := d.Stats(); s.Steps != tc.steps || s.ContextLength != 13 || s.TokensGenerated != 13 {
				t.Fatalf("unexpected stats %+v", s)
			}
			if tc.name == "accept" {
				// Initial draft embeds the anchor and five masks, then
				// correction sees the anchor twice and the previous proposals.
				want := []int{2, 7, 7, 7, 7, 7, 2, 2, 0, 0, 0, 0}
				if !slices.Equal(target.embeds[:len(want)], want) {
					t.Fatalf("first block embeddings %v, want %v", target.embeds[:len(want)], want)
				}
			}
		})
	}
}

type tinyVerifyTarget struct {
	c                                   Config
	next                                int32
	committed                           []int32
	cache                               []float32
	picks                               []int
	embeds                              []int
	badPrediction, commitError, aborted bool
}

func (t *tinyVerifyTarget) VerifyBlock(pos int, input []int32) ([]int32, func(int) error, error) {
	if pos != len(t.committed) {
		return nil, nil, fmt.Errorf("unexpected verify position %d", pos)
	}
	pred := make([]int32, len(input))
	for i := range pred {
		pred[i] = t.next
	}
	if t.badPrediction {
		pred[len(pred)-1] = -1
	}
	return pred, func(n int) error {
		if n == 0 {
			t.aborted = true
			return nil
		}
		if t.commitError {
			return fmt.Errorf("injected commit failure")
		}
		for _, token := range input[:n] {
			if len(t.picks) < t.c.TargetIndexTopk {
				t.picks = append(t.picks, len(t.committed))
			}
			t.committed = append(t.committed, token)
			for i := 0; i < t.c.HeadDim; i++ {
				t.cache = append(t.cache, float32(token))
			}
		}
		return nil
	}, nil
}
func (t *tinyVerifyTarget) KV(int) (int, []float32) { return 0, t.cache }
func (t *tinyVerifyTarget) TopK(int, int) []int     { return t.picks }
func (t *tinyVerifyTarget) LocalWindow(anchor, width int) (int, int) {
	return max(0, anchor-width), anchor
}
func (t *tinyVerifyTarget) Hidden(int) []float32           { return t.FinalHidden() }
func (t *tinyVerifyTarget) FinalHidden() []float32         { return make([]float32, t.c.HiddenSize) }
func (*tinyVerifyTarget) Normalize(dst, x []float32) error { copy(dst, x); return nil }
func (t *tinyVerifyTarget) Embed(dst []float32, token int) error {
	t.embeds = append(t.embeds, token)
	clear(dst)
	return nil
}
func (*tinyVerifyTarget) LMHead(dst, _ []float32) error { clear(dst); return nil }

func TestStepAbortsAndRetries(t *testing.T) {
	c := tinyConfig()
	target := &tinyVerifyTarget{c: c, badPrediction: true}
	d, err := NewSpecDecoder(&Model{c: c}, target, 2, 0, DecodeOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if got, err := d.Step(1); err == nil || len(got) != 0 || !target.aborted || len(target.committed) != 0 || d.Stats().Steps != 0 {
		t.Fatalf("invalid verification: tokens=%v err=%v aborted=%v stats=%+v", got, err, target.aborted, d.Stats())
	}
	target.badPrediction = false
	target.commitError = true
	if got, err := d.Step(1); err == nil || len(got) != 0 || len(target.committed) != 0 || d.Stats().Steps != 0 {
		t.Fatalf("failed commit: tokens=%v err=%v stats=%+v", got, err, d.Stats())
	}
	target.commitError = false
	if got, err := d.Step(1); err != nil || !slices.Equal(got, []int32{0}) || !slices.Equal(target.committed, []int32{2}) || d.Stats().Steps != 1 {
		t.Fatalf("retry: tokens=%v err=%v cache=%v stats=%+v", got, err, target.committed, d.Stats())
	}
}
