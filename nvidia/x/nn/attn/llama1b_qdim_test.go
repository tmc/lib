package attn

import (
	"context"
	"errors"
	"testing"

	nnhostemu "github.com/tmc/lib/nvidia/x/nn/hostemu"
)

// qDimLlamaTestConfig returns a config whose q_heads*head_dim (heads*32)
// need not equal its hidden size of 320.
func qDimLlamaTestConfig(heads, kvHeads int) LlamaDecodeConfig {
	cfg := smallLlamaTestConfig(WeightDTypeBF16)
	cfg.HiddenSize = 320
	cfg.NumAttentionHeads = heads
	cfg.NumKeyValueHeads = kvHeads
	cfg.HeadDim = 32
	return cfg
}

// TestLlamaCPUReferenceQDim checks the CPU reference at q_heads*head_dim <
// hidden_size against a model it must equal: the same heads plus two
// whose o_proj columns are zero, which brings q_heads*head_dim up to
// hidden_size.
func TestLlamaCPUReferenceQDim(t *testing.T) {
	full := qDimLlamaTestConfig(10, 10) // qDim 320 == hidden
	narrow := qDimLlamaTestConfig(8, 8) // qDim 256 < hidden
	h, fullQ, narrowQ := full.HiddenSize, 10*32, 8*32

	fw, err := NewSyntheticLlamaModelWeights(full, 7)
	if err != nil {
		t.Fatal(err)
	}
	nw := &LlamaModelWeightsF32{Embed: fw.Embed, FinalNorm: fw.FinalNorm, LMHead: fw.LMHead,
		Layers: make([]LlamaLayerWeightsF32, len(fw.Layers))}
	for l := range fw.Layers {
		f := &fw.Layers[l]
		n := *f
		n.WQ = f.WQ[:narrowQ*h]
		n.WK = f.WK[:narrowQ*h]
		n.WV = f.WV[:narrowQ*h]
		n.WO = make([]float32, h*narrowQ)
		for r := range h {
			copy(n.WO[r*narrowQ:(r+1)*narrowQ], f.WO[r*fullQ:])
			clear(f.WO[r*fullQ+narrowQ : (r+1)*fullQ])
		}
		nw.Layers[l] = n
	}

	fullRef, err := NewLlamaCPUReference(full, fw)
	if err != nil {
		t.Fatal(err)
	}
	narrowRef, err := NewLlamaCPUReference(narrow, nw)
	if err != nil {
		t.Fatalf("NewLlamaCPUReference(qDim < hidden): %v", err)
	}
	for pos, tok := range []int32{5, 12, 29, 3} {
		_, want, err := fullRef.StepDecode(tok, pos)
		if err != nil {
			t.Fatal(err)
		}
		_, got, err := narrowRef.StepDecode(tok, pos)
		if err != nil {
			t.Fatal(err)
		}
		if d := maxAbsFloat32SliceDiff(got, want); d != 0 {
			t.Fatalf("pos=%d: logits differ by %g, want identical", pos, d)
		}
	}
}

// TestLlamaDecodeMegakernelHostEmuQDim runs the megakernel at q_heads*head_dim
// < hidden_size, for an M=1 decode step and an M=4 verify step, and checks
// every logit row against the CPU reference.
func TestLlamaDecodeMegakernelHostEmuQDim(t *testing.T) {
	cfg := qDimLlamaTestConfig(8, 2) // qDim 256 < hidden 320, GQA group 4
	weights, err := NewSyntheticLlamaModelWeights(cfg, 42)
	if err != nil {
		t.Fatalf("NewSyntheticLlamaModelWeights: %v", err)
	}
	ref, err := NewLlamaCPUReference(cfg, weights)
	if err != nil {
		t.Fatalf("NewLlamaCPUReference: %v", err)
	}
	ctx := context.Background()

	// M=1 at position 0.
	const pos = 1
	tok, want0, err := ref.StepDecode(5, 0)
	if err != nil {
		t.Fatal(err)
	}
	_, res0, got0, kCache, vCache, err := TraceLlamaDecodeMegakernelHostEmu(ctx, cfg, weights, 5, nil, 0, nil, nil)
	if errors.Is(err, nnhostemu.ErrNoCompiler) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatalf("M=1: %v", err)
	}
	if d := maxAbsFloat32SliceDiff(got0[:cfg.VocabSize], want0); d > 1e-4 {
		t.Fatalf("M=1: max logit diff %g, want <= 1e-4", d)
	}
	if res0.NextTokenID != tok {
		t.Fatalf("M=1: next token %d, want %d", res0.NextTokenID, tok)
	}

	// M=4: drafts are the reference's greedy tokens, so all four rows run.
	first := tok
	var drafts []int32
	var want [][]float32
	for m := range 4 {
		next, logits, err := ref.StepDecode(tok, pos+m)
		if err != nil {
			t.Fatal(err)
		}
		want = append(want, logits)
		if m < 3 {
			drafts = append(drafts, next)
		}
		tok = next
	}
	_, res, got, _, _, err := TraceLlamaDecodeMegakernelHostEmu(ctx, cfg, weights, first, drafts, pos, kCache, vCache)
	if err != nil {
		t.Fatalf("M=4: %v", err)
	}
	if res.AcceptedCount != 4 {
		t.Fatalf("M=4: accepted %d, want 4", res.AcceptedCount)
	}
	for m, w := range want {
		row := got[m*cfg.VocabSize : (m+1)*cfg.VocabSize]
		if d := maxAbsFloat32SliceDiff(row, w); d > 1e-4 {
			t.Fatalf("M=4 row %d: max logit diff %g, want <= 1e-4", m, d)
		}
	}
}
