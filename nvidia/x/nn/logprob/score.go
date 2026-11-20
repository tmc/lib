// SPDX-License-Identifier: Apache-2.0

package logprob

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/nn/sample"
)

// Planted mutants. Each is a known wrong way to compute a record, kept in
// the code every producer shares so the comparisons are tested against
// the code they guard. Only tests set them.
var (
	// mutantModeSwap scores raw records as processed and processed
	// records as raw.
	mutantModeSwap bool
	// mutantOffByOne reads position p from the logits row of p instead of
	// p-1 in [Scorer.TeacherForce].
	mutantOffByOne bool
	// mutantPaddedVocab keeps the padding columns past the logical
	// vocabulary in the log-normalizer.
	mutantPaddedVocab bool
)

// A Scorer computes positions from logits rows.
type Scorer struct {
	// Vocab is the logical vocabulary size. Rows may be longer (a padded
	// LM head); columns past Vocab are not tokens.
	Vocab    int
	Mode     Mode
	Sampling Sampling
}

// Score returns position pos, holding token, scored from row, the logits
// that predict it.
func (s *Scorer) Score(row []float32, pos int, token int32) (Position, error) {
	if len(row) < s.Vocab || s.Vocab <= 0 {
		return Position{}, fmt.Errorf("position %d: row of %d logits, vocab %d", pos, len(row), s.Vocab)
	}
	if !mutantPaddedVocab {
		row = row[:s.Vocab]
	}
	mode := sample.LogProbMode(s.Mode)
	if mutantModeSwap {
		switch mode {
		case sample.LogProbRaw:
			mode = sample.LogProbProcessed
		case sample.LogProbProcessed:
			mode = sample.LogProbRaw
		}
	}
	r, err := sample.LogProbsCPU(row, sample.SequenceSampleParams{
		Temperature: s.Sampling.Temperature,
		TopK:        s.Sampling.TopK,
		TopP:        s.Sampling.TopP,
		MinP:        s.Sampling.MinP,
	})
	if err != nil {
		return Position{}, fmt.Errorf("position %d: %w", pos, err)
	}
	lp, err := r.LogProb(token, mode)
	if err != nil {
		return Position{}, fmt.Errorf("position %d: %w", pos, err)
	}
	p := Position{Pos: pos, Token: token}
	p.SetLogProb(lp)
	if s.Mode == "processed" {
		p.Kept = r.Kept
	}
	return p, nil
}

// TeacherForce scores tokens[from:] given rows, where rows[j] is the
// logits row after the model has read tokens[:j+1]. It never generates:
// every scored token is the recorded one. from must be at least 1.
func (s *Scorer) TeacherForce(rows [][]float32, tokens []int32, from int) ([]Position, error) {
	if from < 1 || from > len(tokens) {
		return nil, fmt.Errorf("teacher force from %d of %d tokens", from, len(tokens))
	}
	if len(rows) < len(tokens)-1 {
		return nil, fmt.Errorf("%d logits rows for %d tokens", len(rows), len(tokens))
	}
	out := make([]Position, 0, len(tokens)-from)
	for p := from; p < len(tokens); p++ {
		j := p - 1
		if mutantOffByOne && p < len(rows) {
			j = p
		}
		pos, err := s.Score(rows[j], p, tokens[p])
		if err != nil {
			return nil, err
		}
		out = append(out, pos)
	}
	return out, nil
}
