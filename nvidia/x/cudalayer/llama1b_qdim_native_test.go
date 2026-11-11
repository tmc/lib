//go:build native

package cudalayer

import (
	"context"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/nvrtc"
)

// TestNativeLlamaDecodeMegakernelQDim runs the decode megakernel on device 0
// at q_heads*head_dim < hidden_size (8 heads of 32, hidden 320, GQA group 4)
// for an M=1 step and an M=4 verify step, and checks every logit row and
// every token against the CPU reference.
func TestNativeLlamaDecodeMegakernelQDim(t *testing.T) {
	dev := openNativeCudalayerGate(t)
	major, minor, err := nvrtc.Version()
	if err != nil {
		t.Fatalf("nvrtc.Version: %v", err)
	}
	t.Logf("NVRTC %d.%d from %s", major, minor, nvrtc.Path())
	ctx, cancel := context.WithTimeout(context.Background(), 120*time.Second)
	defer cancel()

	cfg := qDimLlamaTestConfig(8, 2)
	weights, err := NewSyntheticLlamaModelWeights(cfg, 42)
	if err != nil {
		t.Fatal(err)
	}
	ref, err := NewLlamaCPUReference(cfg, weights)
	if err != nil {
		t.Fatal(err)
	}
	g, err := NewLlamaDecodeMegakernelGPU(ctx, dev, cfg, weights)
	if err != nil {
		t.Fatalf("NewLlamaDecodeMegakernelGPU: %v", err)
	}
	defer func() {
		if err := g.Close(); err != nil {
			t.Error(err)
		}
	}()

	var got, want [][]float32
	var gotTok, wantTok []int32

	// M=1 at position 0.
	tok, logits, err := ref.StepDecode(5, 0)
	if err != nil {
		t.Fatal(err)
	}
	_, res, out, err := g.StepVerifyWithIKET(ctx, 5, nil, 0)
	if err != nil {
		t.Fatalf("M=1: %v", err)
	}
	got, want = append(got, out[:cfg.VocabSize]), append(want, logits)
	gotTok, wantTok = append(gotTok, res.NextTokenID), append(wantTok, tok)

	// M=4 from position 1: the drafts are the reference's greedy tokens,
	// so all four rows run.
	const pos = 1
	first := tok
	var drafts []int32
	for m := range 4 {
		next, logits, err := ref.StepDecode(tok, pos+m)
		if err != nil {
			t.Fatal(err)
		}
		want, wantTok = append(want, logits), append(wantTok, next)
		if m < 3 {
			drafts = append(drafts, next)
		}
		tok = next
	}
	_, res, out, err = g.StepVerifyWithIKET(ctx, first, drafts, pos)
	if err != nil {
		t.Fatalf("M=4: %v", err)
	}
	if res.AcceptedCount != 4 || len(res.TargetTokens) != 4 {
		t.Fatalf("M=4: accepted %d with targets %v, want 4", res.AcceptedCount, res.TargetTokens)
	}
	for m := range 4 {
		got = append(got, out[m*cfg.VocabSize:(m+1)*cfg.VocabSize])
		gotTok = append(gotTok, res.TargetTokens[m])
	}

	matched, worst := 0, 0.0
	for i := range want {
		d := maxAbsFloat32SliceDiff(got[i], want[i])
		worst = max(worst, d)
		if gotTok[i] == wantTok[i] {
			matched++
		}
		if d > 1e-4 || gotTok[i] != wantTok[i] {
			t.Errorf("row %d: max logit diff %g, token %d, want <= 1e-4 and %d", i, d, gotTok[i], wantTok[i])
		}
	}
	t.Logf("tokens %d/%d match, worst logit diff %g", matched, len(want), worst)
}
