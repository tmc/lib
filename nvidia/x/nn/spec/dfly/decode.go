package dfly

import (
	"errors"
	"fmt"
	"math"
	"time"

	"github.com/tmc/lib/nvidia/x/nn/spec"
)

// VerifyTarget provides a resident draft view and transactional target verification.
type VerifyTarget interface {
	TargetState

	// VerifyBlock evaluates the anchor and candidate tokens in one target
	// pass. It returns the greedy next-token prediction after each input
	// token and a function that resolves the provisional cache writes.
	// On error, the committed target state must be unchanged.
	//
	// The returned function is called once. A positive count commits that
	// many input tokens starting at the anchor; zero discards all writes.
	// On finish error the committed target state must be unchanged.
	VerifyBlock(position int, tokens []int32) (predictions []int32, finish func(count int) error, err error)
}

// DecodeOptions controls the number of speculative candidates.
type DecodeOptions struct {
	// ProposalCap limits the number of candidates. Zero uses the model limit.
	ProposalCap int

	// MinConfidence, if non-nil, is a probability in [0, 1].
	// The first slot below it and all later slots are excluded.
	MinConfidence *float32
}

// DecodeStats describes completed target verification steps.
type DecodeStats struct {
	Steps, TokensGenerated, ContextLength int
	AcceptedPerStep                       []int
	MeanAcceptedLength                    float64
	DraftDurationNs, VerifyDurationNs     int64
}

// SpecDecoder performs greedy speculative decoding from a resident target.
// The current anchor is the pending token at ContextLength. It becomes part
// of the target cache on the next successful step.
type SpecDecoder struct {
	target     VerifyTarget
	propose    func(TargetState, Block, int, float32) ([]int32, error)
	anchor     int32
	vocab, cap int
	confidence float32
	stats      DecodeStats
}

// NewSpecDecoder starts decoding at position with anchor as the pending token.
// The target must already hold the prefix ending just before position.
func NewSpecDecoder(model *Model, target VerifyTarget, anchor, position int, opts DecodeOptions) (*SpecDecoder, error) {
	if model == nil || target == nil || position < 0 || anchor < 0 || anchor >= model.c.VocabSize {
		return nil, fmt.Errorf("dfly: invalid initial decoder state")
	}
	cap := model.c.BlockSize - 1
	if opts.ProposalCap < 0 {
		return nil, fmt.Errorf("dfly: negative proposal cap")
	}
	if opts.ProposalCap > 0 {
		cap = min(cap, opts.ProposalCap)
	}
	var confidence float32
	if opts.MinConfidence != nil {
		confidence = *opts.MinConfidence
		if confidence > 0 && !model.c.EnableConfidenceHead {
			return nil, fmt.Errorf("dfly: checkpoint has no confidence head")
		}
		if !(confidence >= 0 && confidence <= 1) {
			return nil, fmt.Errorf("dfly: invalid confidence threshold")
		}
	}
	return &SpecDecoder{target: target, propose: model.propose, anchor: int32(anchor), vocab: model.c.VocabSize,
		cap: cap, confidence: confidence, stats: DecodeStats{ContextLength: position}}, nil
}

func (m *Model) propose(t TargetState, block Block, limit int, confidence float32) ([]int32, error) {
	tokens := make([]int32, 0, limit)
	_, err := m.forwardBlock(t, block, true, func(logits []float32, logit float32) int {
		if confidence > 0 && !(sigmoid(logit) >= confidence) {
			return -1
		}
		token := 0
		for i, v := range logits {
			if v > logits[token] {
				token = i
			}
		}
		tokens = append(tokens, int32(token))
		if len(tokens) == limit {
			return -1
		}
		return token
	})
	return tokens, err
}

// Step emits up to budget tokens via one target verification. A budget of one
// verifies only the anchor. The correction or bonus token stays pending until
// the next step. Stats and anchor advance only after target commit succeeds.
func (d *SpecDecoder) Step(budget int) ([]int32, error) {
	if budget <= 0 {
		return nil, fmt.Errorf("dfly: nonpositive decode budget")
	}
	position := d.stats.ContextLength
	limit := min(d.cap, budget-1)
	var candidates []int32
	var draftTime time.Duration
	if limit > 0 {
		start := time.Now()
		var err error
		candidates, err = d.propose(d.target, Block{Anchor: int(d.anchor), Position: position}, limit, d.confidence)
		draftTime = time.Since(start)
		if err != nil {
			return nil, fmt.Errorf("dfly: draft block: %w", err)
		}
		if len(candidates) > limit || !d.validTokens(candidates) {
			return nil, fmt.Errorf("dfly: invalid candidate tokens")
		}
	}
	input := append([]int32{d.anchor}, candidates...)
	if position > math.MaxInt-len(input) {
		return nil, fmt.Errorf("dfly: target position overflow")
	}
	start := time.Now()
	predictions, finish, err := d.target.VerifyBlock(position, input)
	if err != nil {
		return nil, fmt.Errorf("dfly: verify block: %w", err)
	}
	if finish == nil {
		return nil, fmt.Errorf("dfly: target returned no verification finish function")
	}
	if len(predictions) != len(input) || !d.validTokens(predictions) {
		return nil, errors.Join(fmt.Errorf("dfly: invalid target predictions"), finish(0))
	}
	v := spec.VerifyGreedy(predictions, candidates)
	if err := finish(v.TotalEmitted); err != nil {
		return nil, fmt.Errorf("dfly: commit verified prefix: %w", err)
	}
	d.anchor = v.BonusToken
	d.stats.Steps++
	d.stats.TokensGenerated += v.TotalEmitted
	d.stats.ContextLength += v.TotalEmitted
	d.stats.AcceptedPerStep = append(d.stats.AcceptedPerStep, v.TotalEmitted)
	d.stats.MeanAcceptedLength = float64(d.stats.TokensGenerated) / float64(d.stats.Steps)
	d.stats.DraftDurationNs += draftTime.Nanoseconds()
	d.stats.VerifyDurationNs += time.Since(start).Nanoseconds()
	return append(v.AcceptedTokens, v.BonusToken), nil
}

func (d *SpecDecoder) validTokens(tokens []int32) bool {
	for _, token := range tokens {
		if token < 0 || int(token) >= d.vocab {
			return false
		}
	}
	return true
}

// Stats returns a snapshot of successful steps. Accepted lengths include the
// target correction or bonus token emitted in every step.
func (d *SpecDecoder) Stats() DecodeStats {
	s := d.stats
	s.AcceptedPerStep = append([]int(nil), s.AcceptedPerStep...)
	return s
}
