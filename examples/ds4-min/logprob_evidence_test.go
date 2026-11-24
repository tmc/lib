package main

import (
	"encoding/json"
	"io"
	"math"
	"strings"
	"testing"
)

type fakeLogprobBackend struct {
	vocab  int
	logits []float32
	resets int
}

func (b *fakeLogprobBackend) Reset() error {
	b.resets++
	return nil
}

func (b *fakeLogprobBackend) Eval(token, position int) error {
	b.logits = make([]float32, b.vocab)
	for i := range b.logits {
		b.logits[i] = float32((i+token+position)%7) - 3.0
	}
	b.logits[(token+1)%b.vocab] = 5.0
	return nil
}

func (b *fakeLogprobBackend) Logits() []float32 { return b.logits }

func TestScoreLogprobEvidenceSequence(t *testing.T) {
	b := &fakeLogprobBackend{vocab: 16}
	s, err := newSession(b, 32, stopSet{0: true})
	if err != nil {
		t.Fatal(err)
	}
	spec := logprobEvidenceSpec{
		ID:     "unit-seq",
		Prompt: []int{1, 2, 3},
		Forced: []int{4, 5, 6, 7},
	}
	rec, _, _, top1, err := scoreLogprobEvidenceSequence(s, spec, "cpu-unit", 16)
	if err != nil {
		t.Fatal(err)
	}
	if rec.Schema != "logprob-evidence/v0" || rec.Mode != "raw" {
		t.Fatalf("unexpected header: schema=%q mode=%q", rec.Schema, rec.Mode)
	}
	if len(rec.Pos) != 4 || top1 != 4 {
		t.Fatalf("positions=%d top1=%d, want 4 and 4", len(rec.Pos), top1)
	}
	for i, p := range rec.Pos {
		if p.Pos != 3+i || p.Token != 4+i || p.LogProb == nil || math.IsNaN(*p.LogProb) {
			t.Fatalf("pos[%d] = %+v", i, p)
		}
	}
	if _, err := json.Marshal(rec); err != nil {
		t.Fatalf("marshal: %v", err)
	}
}

func TestLogprobEvidenceRejectsInvalidPrefillChunk(t *testing.T) {
	for _, width := range []string{"1", "128", "300", "4352"} {
		t.Run(width, func(t *testing.T) {
			err := runLogprobEvidence([]string{
				"-model", "unused.gguf", "-spec", "unused.json", "-out", "unused.jsonl",
				"-prefill-chunk", width,
			}, io.Discard, io.Discard)
			if err == nil || !strings.Contains(err.Error(), "-prefill-chunk must be a multiple of 256 in [256,4096]") {
				t.Fatalf("runLogprobEvidence = %v, want invalid prefill chunk", err)
			}
		})
	}
}
