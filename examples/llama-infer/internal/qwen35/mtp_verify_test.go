package qwen35

import (
	"reflect"
	"slices"
	"testing"
)

func TestVerifiedMTPPairCommitsOnlyTargetTokens(t *testing.T) {
	type draftCall struct {
		token, position int32
		predict         bool
	}
	for _, tc := range []struct {
		name        string
		guess       int32
		pair        bool
		wantTargets int
		wantDraft   []draftCall
	}{
		{"accepted", 1, true, 2, []draftCall{{1, 1, true}, {1, 2, false}}},
		{"rejected", 0, true, 1, []draftCall{{1, 1, true}}},
		{"single", 0, false, 1, []draftCall{{1, 1, false}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := &Config{
				HiddenSize: 2, IntermediateSize: 2, NumAttentionHeads: 1,
				NumKeyValueHeads: 1, HeadDim: 2, VocabSize: 2,
				MaxPositionEmbeddings: 4, RMSNormEps: 1e-6,
				PartialRotaryFactor: 1, RopeTheta: 10000,
			}
			model := &CPUModel{
				Config: cfg, EmbedTokens: []float32{1, 0, 0, 1}, FinalNorm: []float32{0, 0},
				LMHead: &CPUWeight{Format: QuantBF16, Rows: 2, Cols: 2, Data: mtpBF16(1, 0, 0, 1)},
			}
			setMTPTestTargetLayers(model)
			got, want := NewCPUState(cfg, 4), NewCPUState(cfg, 4)
			for pos, token := range []int32{0, 1} {
				ForwardTokenCPU(model, got, token, pos)
				ForwardTokenCPU(model, want, token, pos)
			}
			var wantLogits, wantHidden [][]float32
			var wantTokens []int32
			for step := range tc.wantTargets {
				logits, hidden := forwardTokenCPU(model, want, 1, 2+step)
				wantLogits = append(wantLogits, logits)
				wantHidden = append(wantHidden, hidden)
				wantTokens = append(wantTokens, mtpArgmax(logits))
			}
			var draft []draftCall
			var gotLogits, gotHidden [][]float32
			tokens, err := verifyMTPPair(1, 2, tc.pair,
				func(token, pos int32, predict bool) (int32, error) {
					draft = append(draft, draftCall{token, pos, predict})
					return tc.guess, nil
				},
				func(token, pos int32) (int32, error) {
					logits, hidden := forwardTokenCPU(model, got, token, int(pos))
					gotLogits = append(gotLogits, logits)
					gotHidden = append(gotHidden, hidden)
					return mtpArgmax(logits), nil
				})
			if err != nil || !slices.Equal(tokens, wantTokens) {
				t.Errorf("target outputs = %v, %v, want %v", tokens, err, wantTokens)
			}
			if !slices.Equal(draft, tc.wantDraft) {
				t.Errorf("draft appends = %v, want %v", draft, tc.wantDraft)
			}
			if !reflect.DeepEqual(gotLogits, wantLogits) || !reflect.DeepEqual(gotHidden, wantHidden) {
				t.Errorf("target outputs diverged from ordinary decode: logits=%v, hidden=%v", gotLogits, gotHidden)
			}
			if !reflect.DeepEqual(got.Linear, want.Linear) || !reflect.DeepEqual(got.KV, want.KV) {
				t.Error("target state diverged from ordinary decode")
			}
		})
	}
}
