package main

import (
	"fmt"
	"testing"
)

// headDimConfig returns DefaultModelConfig with heads query heads,
// kvHeads key/value heads and an explicit head dimension of 16, the
// default's hidden_size/num_attention_heads.
func headDimConfig(heads, kvHeads int) ModelConfig {
	cfg := DefaultModelConfig()
	cfg.NumAttentionHeads = heads
	cfg.NumKeyValueHeads = kvHeads
	cfg.ExplicitHeadDim = 16
	return cfg
}

func TestGenerateDeterministicWeightsShapes(t *testing.T) {
	tests := []struct {
		name           string
		heads, kvHeads int
	}{
		{"qdim equals hidden", 4, 2},
		{"qdim above hidden", 8, 4},
		{"qdim below hidden", 2, 1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := headDimConfig(tt.heads, tt.kvHeads)
			w := GenerateDeterministicWeights(&cfg)
			for i := range w.Layers {
				for _, lt := range layerTensors(&cfg, i, &w.Layers[i]) {
					if lt.optional {
						continue
					}
					if got := len(*lt.dst); got != lt.n {
						t.Errorf("%s: len %d, want %d", lt.name, got, lt.n)
					}
				}
			}
		})
	}
}

// TestForwardHeadDim checks Forward when num_attention_heads*head_dim is
// not hidden_size. A model with extra attention heads whose o_proj columns
// are zero computes the same logits as the model without them, so a model
// with qDim = 2*hidden must match the default model, and a model with
// qDim = hidden/2 must match the default model with its last two heads'
// o_proj columns zeroed.
func TestForwardHeadDim(t *testing.T) {
	base := DefaultModelConfig()
	baseW := GenerateDeterministicWeights(&base)
	hidden := base.HiddenSize
	baseQ := base.NumAttentionHeads * base.HeadDim()
	baseKV := base.NumKeyValueHeads * base.HeadDim()

	// wide has heads 0-3 of base, mapped to the same key/value heads, plus
	// four heads that read their own key/value heads and write nothing.
	wide := headDimConfig(8, 4)
	wideW := cloneWeights(baseW)
	for i := range wideW.Layers {
		l := &wideW.Layers[i]
		l.WQ = appendRows(l.WQ, hidden, baseQ, 0.03)
		l.WK = appendRows(l.WK, hidden, baseKV, 0.05)
		l.WV = appendRows(l.WV, hidden, baseKV, 0.07)
		l.WO = widenColumns(l.WO, hidden, baseQ, 2*baseQ)
	}

	// narrow has heads 0-1 of base; ref is base with heads 2-3 silenced.
	narrow := headDimConfig(2, 1)
	narrowQ := narrow.NumAttentionHeads * narrow.HeadDim()
	narrowKV := narrow.NumKeyValueHeads * narrow.HeadDim()
	narrowW := cloneWeights(baseW)
	ref := cloneWeights(baseW)
	for i := range narrowW.Layers {
		l := &narrowW.Layers[i]
		l.WQ = l.WQ[:narrowQ*hidden]
		l.WK = l.WK[:narrowKV*hidden]
		l.WV = l.WV[:narrowKV*hidden]
		l.WO = make([]float32, hidden*narrowQ)
		for o := range hidden {
			copy(l.WO[o*narrowQ:(o+1)*narrowQ], baseW.Layers[i].WO[o*baseQ:])
		}
		r := &ref.Layers[i]
		for o := range hidden {
			clear(r.WO[o*baseQ+narrowQ : (o+1)*baseQ])
		}
	}

	tests := []struct {
		name    string
		cfg     ModelConfig
		w       *ModelWeights
		wantCfg ModelConfig
		wantW   *ModelWeights
		wantQ   int
	}{
		{"qdim above hidden", wide, wideW, base, baseW, 2 * baseQ},
		{"qdim below hidden", narrow, narrowW, base, ref, narrowQ},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if q := tt.cfg.NumAttentionHeads * tt.cfg.HeadDim(); q != tt.wantQ || q == hidden {
				t.Fatalf("fixture qDim %d, want %d != hidden %d", q, tt.wantQ, hidden)
			}
			kv := newKV(&tt.cfg)
			wantKV := newKV(&tt.wantCfg)
			for pos, tok := range []int32{3, 17, 200, 5, 41} {
				got := Forward(tt.w, &tt.cfg, kv, tok, pos)
				want := Forward(tt.wantW, &tt.wantCfg, wantKV, tok, pos)
				if err := sameLogits(got, want); err != nil {
					t.Fatalf("pos %d: %v", pos, err)
				}
			}
		})
	}
}

func newKV(cfg *ModelConfig) *KVCacheState {
	return NewKVCacheState(cfg.NumHiddenLayers, cfg.MaxSeqLen, cfg.NumKeyValueHeads*cfg.HeadDim())
}

func cloneWeights(w *ModelWeights) *ModelWeights {
	c := &ModelWeights{
		EmbedTokens: append([]float32(nil), w.EmbedTokens...),
		Norm:        append([]float32(nil), w.Norm...),
		LMHead:      append([]float32(nil), w.LMHead...),
		Layers:      make([]LayerWeights, len(w.Layers)),
	}
	for i, l := range w.Layers {
		c.Layers[i] = LayerWeights{
			InputNorm: append([]float32(nil), l.InputNorm...),
			PostNorm:  append([]float32(nil), l.PostNorm...),
			WQ:        append([]float32(nil), l.WQ...),
			WK:        append([]float32(nil), l.WK...),
			WV:        append([]float32(nil), l.WV...),
			WO:        append([]float32(nil), l.WO...),
			WGate:     append([]float32(nil), l.WGate...),
			WUp:       append([]float32(nil), l.WUp...),
			WDown:     append([]float32(nil), l.WDown...),
		}
	}
	return c
}

// appendRows returns w, a rows x in row-major matrix, with rows more rows of
// nonzero values scaled by scale.
func appendRows(w []float32, in, rows int, scale float32) []float32 {
	for i := range rows * in {
		w = append(w, scale*float32(i%7-3))
	}
	return w
}

// widenColumns returns an out x newIn copy of w, an out x in matrix, with
// columns in through newIn-1 zero.
func widenColumns(w []float32, out, in, newIn int) []float32 {
	c := make([]float32, out*newIn)
	for o := range out {
		copy(c[o*newIn:o*newIn+in], w[o*in:(o+1)*in])
	}
	return c
}

func sameLogits(got, want []float32) error {
	if len(got) != len(want) {
		return fmt.Errorf("%d logits, want %d", len(got), len(want))
	}
	nonzero := false
	for i := range want {
		if got[i] != want[i] {
			return fmt.Errorf("logit %d = %v, want %v", i, got[i], want[i])
		}
		nonzero = nonzero || want[i] != 0
	}
	if !nonzero {
		return fmt.Errorf("all %d logits are zero", len(want))
	}
	return nil
}
