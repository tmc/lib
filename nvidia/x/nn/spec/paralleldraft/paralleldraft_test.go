// SPDX-License-Identifier: Apache-2.0

package paralleldraft

import (
	"encoding/json"
	"math"
	"math/rand/v2"
	"os"
	"slices"
	"testing"
)

// ds4minGolden holds outputs of ds4-min's DSpark CPU references
// (dsparkMainReference, dsparkHeadReference) on seeded random inputs,
// generated on darwin/arm64 at private/main 9dde2970cc by a throwaway test
// in examples/ds4-min.
type ds4minGolden struct {
	Main []struct {
		Features, Projection, Norm, Want []float32
		Layers                           int
		Eps                              float32
	}
	Head []struct {
		Logits, Hidden, W1, W2, Confidence []float32
		Rows, Vocab, Rank, Width, Previous int
		Threshold, ConfidenceScale         float32
		Proposal                           []int
		Probabilities                      []float32
	}
}

func readGolden(t *testing.T) ds4minGolden {
	t.Helper()
	b, err := os.ReadFile("testdata/ds4min_dspark.json")
	if err != nil {
		t.Fatal(err)
	}
	var g ds4minGolden
	if err := json.Unmarshal(b, &g); err != nil {
		t.Fatal(err)
	}
	// Replay the ds4-min reference inputs in generation order.
	r := rand.New(rand.NewPCG(20261120, 1))
	vec := func(n int, scale float32) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = (2*r.Float32() - 1) * scale
		}
		return v
	}
	for i := range g.Main {
		c := &g.Main[i]
		w := len(c.Want)
		c.Features, c.Projection, c.Norm = vec(c.Layers*w, 4), vec(w*c.Layers*w, 0.5), vec(w, 2)
	}
	for i := range g.Head {
		c := &g.Head[i]
		c.Logits, c.Hidden = vec(c.Rows*c.Vocab, 3), vec(c.Rows*c.Width, 1)
		c.W1, c.W2 = vec(c.Vocab*c.Rank, 1), vec(c.Vocab*c.Rank, 1)
		c.Confidence = vec(c.Width+c.Rank, c.ConfidenceScale)
	}
	return g
}

// TestDS4MinParity checks DenseEncode and MarkovHead.Rollout against
// ds4-min's DSpark references bit for bit.
func TestDS4MinParity(t *testing.T) {
	g := readGolden(t)
	if len(g.Main) == 0 || len(g.Head) == 0 {
		t.Fatal("empty golden")
	}
	for i, c := range g.Main {
		got, err := DenseEncode(c.Features, c.Projection, c.Norm, c.Eps)
		if err != nil {
			t.Fatal(err)
		}
		if !bitsEqual(got, c.Want) {
			t.Errorf("main %d: DenseEncode differs from ds4-min", i)
		}
	}
	for i, c := range g.Head {
		h := &MarkovHead{Vocab: c.Vocab, Rank: c.Rank, Width: c.Width, W1: c.W1, W2: c.W2, Confidence: c.Confidence}
		p, q, err := h.Rollout(c.Logits, c.Hidden, c.Rows, c.Previous, c.Threshold)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(p, c.Proposal) && !(len(p) == 0 && len(c.Proposal) == 0) {
			t.Errorf("head %d: proposal %v, ds4-min %v", i, p, c.Proposal)
		}
		if !bitsEqual(q, c.Probabilities) {
			t.Errorf("head %d: probabilities %v, ds4-min %v", i, q, c.Probabilities)
		}
	}
}

func TestDSparkFusedDotProducts(t *testing.T) {
	// (1+d)*(1-d)-1 is -d² with a fused multiply-add, zero if the
	// product is rounded first. Scale by 1/d² for the confidence probe.
	const d, scale = 0x1p-23, 0x1p46
	h := MarkovHead{
		Vocab: 2, Rank: 2, Width: 1,
		W1:         []float32{1, 1 - d, 0, 0},
		W2:         []float32{-1, 1 + d, 0, 0},
		Confidence: []float32{-scale, 0, scale * (1 + d)},
	}
	p, q, err := h.Rollout([]float32{0, 0}, []float32{1}, 1, 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	// Rounding the bias product first would give token 0 the tie.
	if !slices.Equal(p, []int{1}) {
		t.Errorf("proposal = %v, want [1]", p)
	}
	if want := []float32{1 / (1 + math.E)}; !bitsEqual(q, want) {
		t.Errorf("probabilities = %v, want %v", q, want)
	}
}

func TestFMA32Midpoint(t *testing.T) {
	// A float64 sum rounds to the same midpoint on either side of a
	// tie. The exact sum must decide the direction of rounding.
	const d = 0x1p-23
	for _, tt := range []struct {
		a, b, c, want float32
	}{
		{1 + d, 1.5, 0, 1.5 + 2*d},
		{1 + d, 1.5, -0x1p-60, 1.5 + d},
		{-1 - d, 1.5, 0x1p-60, -1.5 - d},
		{1 + d, (1 - d) * 0x1p-24, 1 + d, 1 + d},
		{0x1p-100, 0x1p-50, 0x1p-149, 0x1p-148},
	} {
		if got := fma32(tt.a, tt.b, tt.c); math.Float32bits(got) != math.Float32bits(tt.want) {
			t.Errorf("fma32(%g, %g, %g) = %g, want %g", tt.a, tt.b, tt.c, got, tt.want)
		}
	}
}

func bitsEqual(a, b []float32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
			return false
		}
	}
	return true
}

func TestCapture(t *testing.T) {
	c, err := NewCapture([]int{0, 17, 35}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	for row := range 2 {
		for layer := range 36 {
			x := []float32{float32(row*100 + layer), -1}
			if row == 1 && layer == 35 {
				continue
			}
			if err := c.Store(layer, row, x); err != nil {
				t.Fatal(err)
			}
		}
	}
	if _, err := c.Rows(); err == nil {
		t.Fatal("Rows with a missing layer: no error")
	}
	if err := c.Store(35, 1, []float32{135, -1}); err != nil {
		t.Fatal(err)
	}
	got, err := c.Rows()
	if err != nil {
		t.Fatal(err)
	}
	want := []float32{0, -1, 17, -1, 35, -1, 100, -1, 117, -1, 135, -1}
	if !slices.Equal(got, want) {
		t.Errorf("Rows = %v, want %v", got, want)
	}
	for _, layers := range [][]int{nil, {3, 3}, {5, 2}, {-1}} {
		if _, err := NewCapture(layers, 2, 1); err == nil {
			t.Errorf("NewCapture(%v): no error", layers)
		}
	}
}

func TestJournalCommit(t *testing.T) {
	tests := []struct {
		name       string
		gamma      int
		accepted   int
		wantLen    int
		wantMemory []int
	}{
		{"none accepted", 4, 0, 3 + 1, []int{4, 5, 6, 7}},
		{"two accepted", 4, 2, 3 + 3, []int{6, 7}},
		{"all accepted", 4, 4, 3 + 5, nil},
		{"no draft", 0, 0, 3 + 1, nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			j, err := NewJournal(1, 1)
			if err != nil {
				t.Fatal(err)
			}
			if err := j.Append([]float32{0, 1, 2}); err != nil {
				t.Fatal(err)
			}
			verified := make([]float32, tt.gamma+1)
			for i := range verified {
				verified[i] = float32(3 + i)
			}
			if err := j.Commit(verified, tt.accepted); err != nil {
				t.Fatal(err)
			}
			if j.Len() != tt.wantLen {
				t.Errorf("Len = %d, want %d", j.Len(), tt.wantLen)
			}
			rows, pos := j.Memory()
			if !slices.Equal(pos, tt.wantMemory) && !(len(pos) == 0 && len(tt.wantMemory) == 0) {
				t.Errorf("memory positions = %v, want %v", pos, tt.wantMemory)
			}
			// Rows carry their position as their value.
			for i, p := range pos {
				if rows[i] != float32(p) {
					t.Errorf("memory row %d = %v, want position %d", i, rows[i], p)
				}
			}
			for i := range j.Len() {
				if j.Row(i)[0] != float32(i) {
					t.Errorf("prefix row %d = %v", i, j.Row(i)[0])
				}
			}
		})
	}
	j, _ := NewJournal(2, 3)
	if err := j.Commit(make([]float32, 6*3), 6); err == nil {
		t.Error("Commit accepted > gamma: no error")
	}
	if err := j.Commit(make([]float32, 5), 0); err == nil {
		t.Error("Commit partial row: no error")
	}
	if err := j.Commit(make([]float32, 6*3), 1); err != nil {
		t.Fatal(err)
	}
	if err := j.Truncate(1); err != nil {
		t.Fatal(err)
	}
	if rows, _ := j.Memory(); j.Len() != 1 || len(rows) != 0 {
		t.Errorf("after Truncate(1): Len %d, memory %d values", j.Len(), len(rows))
	}
}

func TestMoFAWeights(t *testing.T) {
	cand := make([]bool, 36)
	for _, l := range []int{0, 17, 21, 24, 28, 31, 35} {
		cand[l] = true
	}
	logits := make([]float32, 36)
	logits[3] = 100 // not a candidate: must not matter
	w, err := MoFAWeights(logits, cand)
	if err != nil {
		t.Fatal(err)
	}
	var sum float32
	for i, v := range w {
		if !cand[i] && v != 0 {
			t.Errorf("non-candidate layer %d has weight %v", i, v)
		}
		if cand[i] && math.Abs(float64(v-1.0/7)) > 1e-7 {
			t.Errorf("layer %d weight %v, want 1/7", i, v)
		}
		sum += v
	}
	if math.Abs(float64(sum-1)) > 1e-6 {
		t.Errorf("sum %v", sum)
	}
	compact, layers := Compact(w, cand)
	if len(compact) != 7 || !slices.Equal(layers, []int{0, 17, 21, 24, 28, 31, 35}) {
		t.Errorf("Compact = %v %v", compact, layers)
	}
	if _, err := MoFAWeights(logits, make([]bool, 36)); err == nil {
		t.Error("no candidates: no error")
	}
	w, _ = MoFAWeights([]float32{0, float32(math.Log(3))}, nil)
	if math.Abs(float64(w[0]-0.25)) > 1e-7 || math.Abs(float64(w[1]-0.75)) > 1e-7 {
		t.Errorf("weights %v, want [0.25 0.75]", w)
	}
}

func TestMoFA(t *testing.T) {
	// Two rows, two layers, width three.
	f := []float32{
		1, 2, 3, 10, 20, 30,
		-1, 0, 1, 4, 4, 4,
	}
	got, err := MoFA(f, []float32{0.25, 0.75}, 3)
	if err != nil {
		t.Fatal(err)
	}
	want := []float32{7.75, 15.5, 23.25, 2.75, 3, 3.25}
	if !slices.Equal(got, want) {
		t.Errorf("MoFA = %v, want %v", got, want)
	}
	if _, err := MoFA(f[:5], []float32{1, 0}, 3); err == nil {
		t.Error("ragged features: no error")
	}
}

func TestMask(t *testing.T) {
	tests := []struct {
		mode Mode
		want []string
	}{
		{PrefixOnly, []string{"11" + "1" + "100", "11" + "1" + "100", "11" + "1" + "100"}},
		{Causal, []string{"111" + "100", "111" + "110", "111" + "111"}},
		{Bidirectional, []string{"111" + "111", "111" + "111", "111" + "111"}},
	}
	for _, tt := range tests {
		m := Mask(2, 1, 3, tt.mode)
		for i, row := range m {
			var s []byte
			for _, ok := range row {
				s = append(s, "01"[b2i(ok)])
			}
			if string(s) != tt.want[i] {
				t.Errorf("%v row %d = %s, want %s", tt.mode, i, s, tt.want[i])
			}
		}
	}
	if got := BlockTokens(7, 151669, 4); !slices.Equal(got, []int32{7, 151669, 151669, 151669}) {
		t.Errorf("BlockTokens = %v", got)
	}
	if got := BlockPositions(10, 3); !slices.Equal(got, []int{10, 11, 12}) {
		t.Errorf("BlockPositions = %v", got)
	}
}

func b2i(b bool) int {
	if b {
		return 1
	}
	return 0
}

func TestConv2(t *testing.T) {
	// Width 2, two blocks of two rows.
	x := []float32{1, 2, 3, 4, 5, 6, 7, 8}
	base := []float32{1, 10, 0.5, 0.25} // tap 0 per channel, then tap 1
	tests := []struct {
		name  string
		dyn   []float32
		group int
		want  []float32
	}{
		{"static", nil, 0, []float32{
			1 * 1, 2 * 10,
			3*1 + 1*0.5, 4*10 + 2*0.25,
			5 * 1, 6 * 10, // new block: no left neighbor
			7*1 + 5*0.5, 8*10 + 6*0.25,
		}},
		{"dynamic", []float32{ // one group of two channels: [row][tap]
			1, 0,
			0, 1,
			2, 0,
			0, 0,
		}, 2, []float32{
			1 * 2, 2 * 11,
			3*1 + 1*1.5, 4*10 + 2*1.25,
			5 * 3, 6 * 12,
			7*1 + 5*0.5, 8*10 + 6*0.25,
		}},
	}
	for _, tt := range tests {
		got, err := Conv2(x, 2, 2, base, tt.dyn, tt.group)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(got, tt.want) {
			t.Errorf("%s: Conv2 = %v, want %v", tt.name, got, tt.want)
		}
	}
	p := []float32{1, 2, 3, 4, 5, 6, 7, 8} // one row, groups 2: [stage][tap][group]
	prep, fin, err := SplitConvProjection(p, 2)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(prep, []float32{1, 2, 3, 4}) || !slices.Equal(fin, []float32{5, 6, 7, 8}) {
		t.Errorf("SplitConvProjection = %v %v", prep, fin)
	}
}

func TestAttend(t *testing.T) {
	h := Heads{Query: 2, KV: 1, Dim: 2}
	// One query row, two heads; three keys.
	q := []float32{1, 0, 0, 1}
	k := []float32{1, 0, 0, 1, 0, 0}
	v := []float32{10, 0, 0, 10, 5, 5}
	got, err := Attend(q, k, v, [][]bool{{true, false, false}}, h)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got, []float32{10, 0, 10, 0}) {
		t.Errorf("single visible key: %v", got)
	}
	got, err = Attend(q, k, v, [][]bool{{true, true, true}}, h)
	if err != nil {
		t.Fatal(err)
	}
	// Head 0 scores (1, 0, 0)/√2; head 1 scores (0, 1, 0)/√2.
	e := math.Exp(1 / math.Sqrt2)
	want0 := []float64{(10*e + 5) / (e + 2), (10 + 5) / (e + 2)}
	want1 := []float64{(10 + 5) / (e + 2), (10*e + 5) / (e + 2)}
	for i, w := range append(want0, want1...) {
		if math.Abs(float64(got[i])-w) > 1e-5 {
			t.Errorf("out[%d] = %v, want %v", i, got[i], w)
		}
	}
	if _, err := Attend(q, k, v, [][]bool{{false, false, false}}, h); err == nil {
		t.Error("no visible key: no error")
	}
}

func TestFoldedHead(t *testing.T) {
	// Vocab 3, width 2, rank 2, folded 1, two positions.
	f := &FoldedHead{
		Vocab: 3, Width: 2, Rank: 2, Folded: 1,
		HiddenProjection: []float32{1, 0, 0, 1},
		Codebook:         []float32{1, 1, 2, 0, 0, 3},
		FoldedEmbed:      []float32{1, -1, 0},
		LatentProjection: []float32{1, 1},
		OutProjection:    []float32{0, 1, -1},
		DSparkScale:      []float32{1, 2},
		DF2Scale:         []float32{0.5, 0},
	}
	h := []float32{2, 3}
	proj, err := f.Project(h)
	if err != nil {
		t.Fatal(err)
	}
	latent, err := f.Latent(proj, 1, 0) // a=1, b=0.5: 1·(-1) + 0.5·(2·2 + 0·3)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(latent, []float32{1}) {
		t.Errorf("latent = %v, want [1]", latent)
	}
	logits, err := f.Logits([]float32{1, 1, 1}, latent, 0) // 1.5·base + O·latent
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(logits, []float32{1.5, 2.5, 0.5}) {
		t.Errorf("logits = %v", logits)
	}
	got, err := f.Rollout([]float32{1, 1, 1, 0, 0, 5}, append(h, 0, 0), 2, 1)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got, []int32{1, 2}) {
		t.Errorf("Rollout = %v, want [1 2]", got)
	}
}

func TestArgmax(t *testing.T) {
	nan := float32(math.NaN())
	tests := []struct {
		x    []float32
		want int32
	}{
		{[]float32{1, 3, 3}, 1},
		{[]float32{nan, -1}, 1},
		{[]float32{nan, nan}, -1},
		{[]float32{float32(math.Inf(-1))}, 0},
	}
	for _, tt := range tests {
		if got := Argmax(tt.x); got != tt.want {
			t.Errorf("Argmax(%v) = %d, want %d", tt.x, got, tt.want)
		}
	}
}

func testLayer(r *rand.Rand, mode Mode, group int) *Layer {
	h := Heads{Query: 4, KV: 2, Dim: 8}
	const w, ffn = 16, 24
	v := func(n int, s float32) []float32 {
		x := make([]float32, n)
		for i := range x {
			x[i] = (2*r.Float32() - 1) * s
		}
		return x
	}
	l := &Layer{
		Heads: h, Width: w, FFN: ffn, Eps: 1e-6, Mode: mode,
		Q: v(h.Query*h.Dim*w, 0.3), K: v(h.KV*h.Dim*w, 0.3), V: v(h.KV*h.Dim*w, 0.3), O: v(w*h.Query*h.Dim, 0.3),
		QNorm: v(h.Dim, 1), KNorm: v(h.Dim, 1), InputNorm: v(w, 1), MLPNorm: v(w, 1),
		Gate: v(ffn*w, 0.3), Up: v(ffn*w, 0.3), Down: v(w*ffn, 0.3),
		Group: group,
	}
	if group > 0 {
		g := w / group
		l.AttnConvBase, l.MLPConvBase = v(4*w, 1), v(4*w, 1)
		l.AttnConvProjection, l.MLPConvProjection = v(4*g*w, 0.3), v(4*g*w, 0.3)
	}
	return l
}

// TestLayerReach perturbs one block row and checks which output rows move.
// Prefix-only attention with no convolution confines a masked row to
// itself; each of a layer's four convolution stages lets it reach one row
// further right; causal attention reaches every later row; nothing reaches
// left, except under bidirectional attention.
func TestLayerReach(t *testing.T) {
	const block, row = 10, 3
	tests := []struct {
		mode        Mode
		group       int
		first, last int // output rows that may change
	}{
		{PrefixOnly, 0, row, row},
		{PrefixOnly, 4, row, row + 4},
		{Causal, 0, row, block - 1},
		{Bidirectional, 0, 0, block - 1},
	}
	rope := RoPE{Theta: 1e6, BF16Frequencies: true}
	for _, tt := range tests {
		r := rand.New(rand.NewPCG(1, uint64(tt.group)))
		l := testLayer(r, tt.mode, tt.group)
		ctxFeatures := make([]float32, 5*l.Width)
		for i := range ctxFeatures {
			ctxFeatures[i] = 2*r.Float32() - 1
		}
		ck, cv, err := l.Context(ctxFeatures, []int{0, 1, 2, 3, 4}, rope)
		if err != nil {
			t.Fatal(err)
		}
		x := make([]float32, block*l.Width)
		for i := range x {
			x[i] = 2*r.Float32() - 1
		}
		pos := BlockPositions(5, block)
		a, err := l.Forward(x, ck, cv, pos, rope)
		if err != nil {
			t.Fatal(err)
		}
		x[row*l.Width+1] += 0.5
		b, err := l.Forward(x, ck, cv, pos, rope)
		if err != nil {
			t.Fatal(err)
		}
		for i := range block {
			changed := !slices.Equal(a[i*l.Width:(i+1)*l.Width], b[i*l.Width:(i+1)*l.Width])
			if want := i >= tt.first && i <= tt.last; changed != want {
				t.Errorf("%v group %d: row %d changed = %v, want %v", tt.mode, tt.group, i, changed, want)
			}
		}
	}
}

func TestRoundBF16(t *testing.T) {
	for _, tt := range []struct{ in, want float32 }{
		{1, 1},
		{math.Float32frombits(0x3f808000), 1}, // tie, even down
		{math.Float32frombits(0x3f818000), math.Float32frombits(0x3f820000)}, // tie, even up
		{math.Float32frombits(0x3f808001), math.Float32frombits(0x3f810000)},
	} {
		if got := RoundBF16(tt.in); got != tt.want {
			t.Errorf("RoundBF16(%x) = %x, want %x", math.Float32bits(tt.in), math.Float32bits(got), math.Float32bits(tt.want))
		}
	}
}
