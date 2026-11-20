package main

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/nn/logprob"
)

// logprobTestModel returns a small random model. The weights are random
// rather than GenerateDeterministicWeights' repeating sine, so layers and
// rows differ and a planted error in one of them is not mirrored.
func logprobTestModel(seed uint64) (*ModelWeights, *ModelConfig) {
	cfg := &ModelConfig{
		HiddenSize: 64, IntermediateSize: 128, NumHiddenLayers: 3,
		NumAttentionHeads: 4, NumKeyValueHeads: 2, VocabSize: 211,
		RmsNormEps: 1e-5, RopeTheta: 10000, MaxSeqLen: 128,
	}
	rng := rand.New(rand.NewPCG(seed, 99))
	r := func(n int, scale float64) []float32 {
		s := make([]float32, n)
		for i := range s {
			s[i] = float32(rng.NormFloat64() * scale)
		}
		return s
	}
	ones := func(n int) []float32 {
		s := r(n, 0.1)
		for i := range s {
			s[i] += 1
		}
		return s
	}
	d, f, hd := cfg.HiddenSize, cfg.IntermediateSize, cfg.HeadDim()
	q, kv := cfg.NumAttentionHeads*hd, cfg.NumKeyValueHeads*hd
	w := &ModelWeights{EmbedTokens: r(cfg.VocabSize*d, 1), Norm: ones(d), LMHead: r(cfg.VocabSize*d, 0.3)}
	for range cfg.NumHiddenLayers {
		w.Layers = append(w.Layers, LayerWeights{
			InputNorm: ones(d), PostNorm: ones(d),
			WQ: r(d*q, 0.15), WK: r(d*kv, 0.15), WV: r(d*kv, 0.15), WO: r(q*d, 0.15),
			WGate: r(d*f, 0.15), WUp: r(d*f, 0.15), WDown: r(f*d, 0.1),
		})
	}
	return w, cfg
}

func cloneWeights(w *ModelWeights) *ModelWeights {
	c := *w
	c.Layers = slices.Clone(w.Layers)
	for i := range c.Layers {
		l := &c.Layers[i]
		l.WQ, l.WDown = slices.Clone(l.WQ), slices.Clone(l.WDown)
	}
	return &c
}

func bf16(v []float32) {
	for i, x := range v {
		b := math.Float32bits(x)
		if x != x {
			continue
		}
		b += 0x7fff + (b>>16)&1
		v[i] = math.Float32frombits(b &^ 0xffff)
	}
}

// bf16Record scores tokens through the float32 forward pass with every
// stored activation rounded to bfloat16, as the bf16 serving step does: a
// stand-in for an engine on the CPU.
func bf16Record(t *testing.T, w *ModelWeights, cfg *ModelConfig, tokens []int32, mode logprob.Mode, s logprob.Sampling) *logprob.Record {
	t.Helper()
	kv := NewKVCacheState(cfg.NumHiddenLayers, len(tokens), cfg.NumKeyValueHeads*cfg.HeadDim())
	rows := make([][]float32, len(tokens)-1)
	for p, tok := range tokens[:len(tokens)-1] {
		h := forwardNormRounded(w, cfg, kv, tok, p, bf16)
		rows[p] = matmulVec(h, w.LMHead, cfg.HiddenSize, cfg.VocabSize)
	}
	sc := logprob.Scorer{Vocab: cfg.VocabSize, Mode: mode, Sampling: s}
	pos, err := sc.TeacherForce(rows, tokens, 1)
	if err != nil {
		t.Fatal(err)
	}
	return &logprob.Record{Schema: logprob.Schema, Engine: logprob.Engine{Path: "cpu-bf16"},
		Sequence: logprob.Sequence{ID: "s", TokenIDs: tokens, PromptLen: 8}, Sampling: s, Mode: mode, Pos: pos}
}

func logprobTestSequences(n, length, vocab int) [][]int32 {
	rng := rand.New(rand.NewPCG(11, 12))
	var out [][]int32
	for range n {
		s := make([]int32, length)
		for i := range s {
			s[i] = int32(rng.IntN(vocab))
		}
		out = append(out, s)
	}
	return out
}

// concat joins the records of several sequences into one comparison, so
// a gate sees all their positions at once.
func concat(t *testing.T, refs, gots []*logprob.Record) *logprob.Aligned {
	t.Helper()
	all := new(logprob.Aligned)
	for i := range refs {
		a, err := logprob.Align(refs[i], gots[i])
		if err != nil {
			t.Fatal(err)
		}
		off := i * 1000
		for _, p := range a.Pairs {
			p.Pos += off
			all.Pairs = append(all.Pairs, p)
		}
		for _, m := range a.Missing {
			all.Missing = append(all.Missing, m+off)
		}
	}
	return all
}

func TestRef64MatchesFloat32(t *testing.T) {
	w, cfg := logprobTestModel(1)
	ref, err := newRef64(w, cfg)
	if err != nil {
		t.Fatal(err)
	}
	kv := NewKVCacheState(cfg.NumHiddenLayers, 16, cfg.NumKeyValueHeads*cfg.HeadDim())
	for p, tok := range []int32{3, 17, 200, 5, 5, 42, 9, 101} {
		want := Forward(w, cfg, kv, tok, p)
		got, err := ref.step(tok, p)
		if err != nil {
			t.Fatal(err)
		}
		for i := range want {
			if d := math.Abs(got[i] - float64(want[i])); d > 1e-4*max(1, math.Abs(got[i])) {
				t.Fatalf("pos %d logit %d: ref64 %v, float32 %v", p, i, got[i], want[i])
			}
		}
	}
	if _, err := ref.step(1, 3); err == nil {
		t.Error("ref64 accepts a step out of order")
	}
}

// TestLogprobGateCalibration calibrates a rescoring gate on the CPU: a
// bf16 engine against the float64 reference. The threshold comes from one
// set of sequences, the allowed count over it from six null replicates
// (other sequences, unmodified engine), and the gate is then checked on
// four held-out clean sets (its false positives) and on planted errors
// (its power). Each set is 4 sequences of 48 tokens, N = 188.
func TestLogprobGateCalibration(t *testing.T) {
	w, cfg := logprobTestModel(2)
	s := logprob.Sampling{Method: "sample", Temperature: 0.8, TopK: 50}
	sets := make([][][]int32, 11)
	all := logprobTestSequences(4*len(sets), 48, cfg.VocabSize)
	for i := range sets {
		sets[i] = all[4*i : 4*i+4]
	}
	for _, mode := range []logprob.Mode{"raw", "processed"} {
		refs := make([][]*logprob.Record, len(sets))
		engine := func(w *ModelWeights, set int) []*logprob.Record {
			var out []*logprob.Record
			for _, toks := range sets[set] {
				out = append(out, bf16Record(t, w, cfg, toks, mode, s))
			}
			return out
		}
		for i, set := range sets {
			for _, toks := range set {
				rec := &logprob.Record{Schema: logprob.Schema, Sequence: logprob.Sequence{ID: "s", TokenIDs: toks, PromptLen: 8}, Sampling: s, Mode: mode}
				ref, err := rescoreRef64(w, cfg, rec)
				if err != nil {
					t.Fatal(err)
				}
				refs[i] = append(refs[i], ref)
			}
		}
		// The engine twice on the same inputs: deterministic, so bit-exact.
		if z := logprob.ZeroDiff(concat(t, engine(w, 0), engine(w, 0))); !z.Pass {
			t.Fatalf("%s: engine repeat is not bit-exact: %+v", mode, z)
		}
		var nulls []*logprob.Aligned
		for i := 1; i <= 6; i++ {
			nulls = append(nulls, concat(t, refs[i], engine(w, i)))
		}
		aa := concat(t, refs[0], engine(w, 0))
		gate, err := logprob.Calibrate(aa, nulls...)
		if err != nil {
			t.Fatal(err)
		}
		fd := logprob.FirstDiv(aa, 0)
		t.Logf("%s: engine vs ref64 N=%d mean %.3g p99 %.3g max %.3g, allowed over %d; first divergence %s at %d",
			mode, gate.AA.N, gate.AA.Mean, gate.AA.P99, gate.AA.Max, gate.AllowedOver, fd.Pattern, fd.Pos)
		if fd.Pattern != "from-start" {
			t.Errorf("%s: bf16 vs float64 first divergence pattern %q, want from-start (shared numerics)", mode, fd.Pattern)
		}
		falsePos := 0
		for i := 7; i < len(sets); i++ {
			r, err := gate.Check(concat(t, refs[i], engine(w, i)))
			if err != nil {
				t.Fatal(err)
			}
			if !r.Pass {
				falsePos++
			}
		}
		t.Logf("%s: held-out clean sets failing the gate: %d/4", mode, falsePos)
		if falsePos > 1 {
			t.Errorf("%s: %d of 4 held-out clean sets fail the gate", mode, falsePos)
		}

		// Planted errors: one row of layer 1's down projection scaled by
		// 1+eps, on the held-out inputs that pass clean. Never on the A/A
		// inputs: the threshold is their maximum, so any nudge to the
		// position at the maximum crosses it, and the plant looks
		// detected however small it is.
		smallest := math.Inf(1)
		for _, eps := range []float64{1, 0.3, 0.1, 0.03, 0.01} {
			pw := cloneWeights(w)
			row := pw.Layers[1].WDown[7*cfg.IntermediateSize : 8*cfg.IntermediateSize]
			for i := range row {
				row[i] *= float32(1 + eps)
			}
			clean, detected := 0, 0
			for i := 7; i < len(sets); i++ {
				if r, err := gate.Check(concat(t, refs[i], engine(w, i))); err != nil || !r.Pass {
					continue
				}
				clean++
				pow, err := gate.Power(fmt.Sprintf("layer1.down_proj row 7 x(1+%g)", eps), concat(t, refs[i], engine(pw, i)))
				if err != nil {
					t.Fatal(err)
				}
				if pow.Detected {
					detected++
				}
			}
			t.Logf("%s: planted row scale %g: detected in %d of %d clean held-out sets", mode, eps, detected, clean)
			if clean > 0 && detected == clean {
				smallest = min(smallest, eps)
			}
		}
		t.Logf("%s: smallest row scale error detected in every clean held-out set: %g", mode, smallest)
		if smallest > 1 {
			t.Errorf("%s: gate misses a doubled weight row", mode)
		}
		dropped := engine(w, 0)
		d := *dropped[2]
		d.Pos = slices.Delete(slices.Clone(d.Pos), 10, 11)
		dropped[2] = &d
		if pow, err := gate.Power("dropped logprob", concat(t, refs[0], dropped)); err != nil || !pow.Detected {
			t.Errorf("%s: dropped logprob: detected=%v err=%v", mode, pow.Detected, err)
		}
	}
}

// TestLocalizeRef64 plants an error in one operator and checks that
// localization blames that layer and no earlier one.
func TestLocalizeRef64(t *testing.T) {
	w, cfg := logprobTestModel(3)
	pw := cloneWeights(w)
	row := pw.Layers[1].WQ[2*cfg.HiddenSize : 3*cfg.HiddenSize]
	for i := range row {
		row[i] *= 1.01
	}
	toks := []int32{4, 8, 15, 16, 23, 42}
	trace := func(w *ModelWeights) []logprob.Trace {
		r, err := newRef64(w, cfg)
		if err != nil {
			t.Fatal(err)
		}
		var out []logprob.Trace
		r.trace = func(pos int, name string, in, o []float64) {
			if len(out) <= pos {
				out = append(out, logprob.Trace{Pos: pos})
			}
			narrow := func(x []float64) []float32 {
				y := make([]float32, len(x))
				for i, v := range x {
					y[i] = float32(v)
				}
				return y
			}
			out[pos].Blocks = append(out[pos].Blocks, logprob.Block{Name: name, Input: narrow(in), Output: narrow(o)})
		}
		for p, tok := range toks {
			if _, err := r.step(tok, p); err != nil {
				t.Fatal(err)
			}
		}
		return out
	}
	ref, got := trace(w), trace(pw)
	for p := range toks {
		b, err := logprob.Localize(ref[p], got[p], 0)
		if err != nil {
			t.Fatal(err)
		}
		// At position 0 attention is the value alone, whatever the query,
		// so a query-projection error has no effect there.
		want := "operator"
		if p == 0 {
			want = "none"
		}
		if b.Verdict != want || want == "operator" && b.Block != "layer.1" {
			t.Errorf("pos %d: blame %+v, want %s at layer.1", p, b, want)
		}
	}
}

// TestRescoreFromPromptBoundary checks that a completion's record is
// rescored over its generated tokens only, and that one with its first
// generated value dropped then fails as missing.
func TestRescoreFromPromptBoundary(t *testing.T) {
	w, cfg := logprobTestModel(1)
	toks := logprobTestSequences(1, 12, cfg.VocabSize)[0]
	all := &logprob.Record{Schema: logprob.Schema, Sequence: logprob.Sequence{ID: "s", TokenIDs: toks, PromptLen: 8}, Mode: "raw"}
	ref, err := rescoreRef64(w, cfg, all)
	if err != nil {
		t.Fatal(err)
	}
	if len(ref.Pos) != len(toks)-1 {
		t.Fatalf("record without positions: %d scored, want %d", len(ref.Pos), len(toks)-1)
	}
	got := &logprob.Record{Schema: logprob.Schema, Sequence: all.Sequence, Mode: "raw", Pos: ref.Pos[7:]}
	ref2, err := rescoreRef64(w, cfg, got)
	if err != nil {
		t.Fatal(err)
	}
	a, err := logprob.Align(ref2, got)
	if err != nil {
		t.Fatal(err)
	}
	if len(a.Pairs) != 4 || len(a.Missing) != 0 || !logprob.ZeroDiff(a).Pass {
		t.Fatalf("completion record: %d pairs, missing %v, zerodiff %v; want 4, none, pass", len(a.Pairs), a.Missing, logprob.ZeroDiff(a).Pass)
	}
	// A record scoring from inside the prompt (a prefill, or a split3
	// input) gets the whole sequence back.
	pre := &logprob.Record{Schema: logprob.Schema, Sequence: all.Sequence, Mode: "raw", Pos: ref.Pos[3:]}
	ref3, err := rescoreRef64(w, cfg, pre)
	if err != nil {
		t.Fatal(err)
	}
	if len(ref3.Pos) != len(toks)-1 {
		t.Fatalf("prompt-region record: %d scored, want %d", len(ref3.Pos), len(toks)-1)
	}
	got.Pos = got.Pos[1:]
	a, err = logprob.Align(ref2, got)
	if err != nil {
		t.Fatal(err)
	}
	if len(a.Missing) != 1 || a.Missing[0] != 8 {
		t.Fatalf("dropped first value: missing %v, want [8]", a.Missing)
	}
}

func TestPlantRowScale(t *testing.T) {
	w, cfg := logprobTestModel(1)
	n := cfg.IntermediateSize
	before := slices.Clone(w.Layers[1].WDown[7*n : 8*n])
	other := slices.Clone(w.Layers[1].WDown[6*n : 7*n])
	if _, err := plantRowScale(w, cfg, "weight_row_scale:1:7:0.5"); err != nil {
		t.Fatal(err)
	}
	for i, v := range w.Layers[1].WDown[7*n : 8*n] {
		if v != before[i]*1.5 {
			t.Fatalf("row 7 element %d: %v, want %v", i, v, before[i]*1.5)
		}
	}
	if !slices.Equal(other, w.Layers[1].WDown[6*n:7*n]) {
		t.Fatal("plant changed row 6")
	}
	for _, bad := range []string{"weight_row_scale:1:7", "weight_row_scale:99:0:0.1", "weight_row_scale:0:-1:0.1", "row_scale:1:7:0.1"} {
		if _, err := plantRowScale(w, cfg, bad); err == nil {
			t.Errorf("%q accepted", bad)
		}
	}
}
