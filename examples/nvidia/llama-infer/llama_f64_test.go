package main

import (
	"math/rand/v2"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudagradcheck"
)

// llamaF64Cases are small models covering each feature [Forward] has:
// grouped KV heads, a head_dim that is not hidden/heads, Q/K/V biases,
// Llama-3 RoPE scaling and a tied lm_head.
var llamaF64Cases = []struct {
	name       string
	cfg        ModelConfig
	bias, tied bool
}{
	{"gqa", ModelConfig{HiddenSize: 16, IntermediateSize: 24, NumHiddenLayers: 2, NumAttentionHeads: 4, NumKeyValueHeads: 2, VocabSize: 19}, false, false},
	{"headdim", ModelConfig{HiddenSize: 12, IntermediateSize: 20, NumHiddenLayers: 2, NumAttentionHeads: 4, NumKeyValueHeads: 1, ExplicitHeadDim: 6, VocabSize: 17}, false, false},
	{"bias+tied", ModelConfig{HiddenSize: 16, IntermediateSize: 24, NumHiddenLayers: 2, NumAttentionHeads: 2, NumKeyValueHeads: 2, VocabSize: 23}, true, true},
	{"ropescaling", ModelConfig{HiddenSize: 16, IntermediateSize: 24, NumHiddenLayers: 1, NumAttentionHeads: 2, NumKeyValueHeads: 1, VocabSize: 13,
		RoPEScaling: &RoPEScalingConfig{RoPEType: "llama3", Factor: 4, LowFreqFactor: 1, HighFreqFactor: 4, OriginalMaxPositionEmbeddings: 8}}, false, false},
}

// randomLlama returns cfg with defaults filled in and weights drawn from
// seed, with biases and a tied lm_head when asked.
func randomLlama(cfg ModelConfig, bias, tied bool, seed uint64) (*ModelConfig, *ModelWeights) {
	cfg.RmsNormEps, cfg.RopeTheta, cfg.MaxSeqLen = 1e-5, 10000, 16
	rng := rand.New(rand.NewPCG(seed, 7))
	r := func(n int, scale float64) []float32 {
		s := make([]float32, n)
		for i := range s {
			s[i] = float32(rng.NormFloat64() * scale)
		}
		return s
	}
	norm := func(n int) []float32 {
		s := r(n, 0.1)
		for i := range s {
			s[i]++
		}
		return s
	}
	h, inter, hd := cfg.HiddenSize, cfg.IntermediateSize, cfg.HeadDim()
	q, kv := cfg.NumAttentionHeads*hd, cfg.NumKeyValueHeads*hd
	w := &ModelWeights{EmbedTokens: r(cfg.VocabSize*h, 0.5), Norm: norm(h)}
	for range cfg.NumHiddenLayers {
		l := LayerWeights{
			InputNorm: norm(h), PostNorm: norm(h),
			WQ: r(q*h, 0.3), WK: r(kv*h, 0.3), WV: r(kv*h, 0.3), WO: r(h*q, 0.3),
			WGate: r(inter*h, 0.3), WUp: r(inter*h, 0.3), WDown: r(h*inter, 0.3),
		}
		if bias {
			l.QBias, l.KBias, l.VBias = r(q, 0.2), r(kv, 0.2), r(kv, 0.2)
		}
		w.Layers = append(w.Layers, l)
	}
	w.LMHead = r(cfg.VocabSize*h, 0.5)
	if tied {
		w.LMHead = w.EmbedTokens
	}
	return &cfg, w
}

func TestLlamaF64MatchesForward(t *testing.T) {
	tokens := []int{3, 1, 4, 1, 5, 9, 2, 6}
	for _, tt := range llamaF64Cases {
		t.Run(tt.name, func(t *testing.T) {
			cfg, w := randomLlama(tt.cfg, tt.bias, tt.tied, 1)
			m, err := newLlamaF64(cfg, w)
			if err != nil {
				t.Fatal(err)
			}
			p, err := m.params(w)
			if err != nil {
				t.Fatal(err)
			}
			tape, err := m.forward(p, tokens)
			if err != nil {
				t.Fatal(err)
			}
			kv := NewKVCacheState(cfg.NumHiddenLayers, cfg.MaxSeqLen, cfg.NumKeyValueHeads*cfg.HeadDim())
			for pos, tok := range tokens {
				got := Forward(w, cfg, kv, int32(tok), pos)
				if _, err := cudagradcheck.Compare(got, tape.logits[pos], cudagradcheck.Tolerance{Atol: 1e-4, Rtol: 1e-4}); err != nil {
					t.Fatalf("position %d: Forward against float64: %v", pos, err)
				}
			}
		})
	}
}

// TestLlamaF64Grad checks every element of the analytic gradient against
// central differences of the float64 loss.
func TestLlamaF64Grad(t *testing.T) {
	tokens := []int{3, 1, 4, 1, 5}
	targets := []int{1, 4, -1, 5, 9}
	for _, tt := range llamaF64Cases {
		t.Run(tt.name, func(t *testing.T) {
			cfg, w := randomLlama(tt.cfg, tt.bias, tt.tied, 2)
			m, err := newLlamaF64(cfg, w)
			if err != nil {
				t.Fatal(err)
			}
			p, err := m.params(w)
			if err != nil {
				t.Fatal(err)
			}
			loss, g, err := m.lossAndGrad(p, tokens, targets)
			if err != nil {
				t.Fatal(err)
			}
			f := func(x []float64) float64 {
				tape, err := m.forward(x, tokens)
				if err != nil {
					t.Fatal(err)
				}
				l, err := tape.loss(targets)
				if err != nil {
					t.Fatal(err)
				}
				return l
			}
			if l := f(p); l != loss {
				t.Fatalf("loss %v, lossAndGrad reported %v", l, loss)
			}
			r, err := cudagradcheck.CheckGrad(f, p, g, cudagradcheck.GradOptions{Eps: 1e-6, Tolerance: cudagradcheck.Tolerance{Atol: 1e-7, Rtol: 1e-5}})
			if err != nil {
				t.Fatalf("%d parameters: %v", len(p), err)
			}
			t.Logf("%d parameters, loss %.6f, worst %v", len(p), loss, r)
		})
	}
}

func TestLlamaF64Errors(t *testing.T) {
	cfg, w := randomLlama(llamaF64Cases[0].cfg, false, false, 3)
	m, err := newLlamaF64(cfg, w)
	if err != nil {
		t.Fatal(err)
	}
	p, _ := m.params(w)
	for _, tokens := range [][]int{nil, {-1}, {cfg.VocabSize}, make([]int, cfg.MaxSeqLen+1)} {
		if _, err := m.forward(p, tokens); err == nil {
			t.Errorf("forward(%v): no error", tokens)
		}
	}
	tape, err := m.forward(p, []int{1, 2})
	if err != nil {
		t.Fatal(err)
	}
	for _, targets := range [][]int{{1}, {-1, -1}, {0, cfg.VocabSize}} {
		if _, err := tape.loss(targets); err == nil {
			t.Errorf("loss(%v): no error", targets)
		}
	}
	short := *w
	short.Norm = w.Norm[:1]
	if _, err := newLlamaF64(cfg, &short); err == nil {
		t.Error("short norm: no error")
	}
}
