// SPDX-License-Identifier: Apache-2.0

package calibrate

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
)

// LogitStepper evaluates a causal language model on a token sequence and
// returns next-token logits of shape [len(tokens)][vocabSize].
type LogitStepper interface {
	Logits(tokens []int32) ([][]float32, error)
}

// ItemScore records exact float64 teacher-forced evaluation metrics for one
// sequence.
type ItemScore struct {
	ID               string  `json:"id"`
	TokensScored     int64   `json:"tokens_scored"`
	BaseNLL          float64 `json:"base_nll"`
	QuantNLL         float64 `json:"quant_nll"`
	BaseMeanLogprob  float64 `json:"base_mean_logprob"`
	QuantMeanLogprob float64 `json:"quant_mean_logprob"`
	BasePPL          float64 `json:"base_ppl"`
	QuantPPL         float64 `json:"quant_ppl"`
	MeanKL           float64 `json:"mean_kl"`
	MaxTokenNLLDelta float64 `json:"max_token_nll_delta"`
	Top1Agreement    float64 `json:"top1_agreement"`
}

// EvalResult summarizes teacher-forced perplexity and KL divergence degradation
// between a baseline model and a quantized candidate across a token corpus.
type EvalResult struct {
	TokensScored     int64       `json:"tokens_scored"`
	BaseNLL          float64     `json:"base_nll"`
	QuantNLL         float64     `json:"quant_nll"`
	BasePPL          float64     `json:"base_ppl"`
	QuantPPL         float64     `json:"quant_ppl"`
	DeltaPPL         float64     `json:"delta_ppl"`
	PPLRatio         float64     `json:"ppl_ratio"`
	MeanKL           float64     `json:"mean_kl"`
	MaxTokenNLLDelta float64     `json:"max_token_nll_delta"`
	Top1Agreement    float64     `json:"top1_agreement"`
	PerItem          []ItemScore `json:"per_item"`
}

// EvalPerplexity runs exact float64 teacher-forced evaluation comparing base
// and quantized across sequences. Every sequence must contain at least two
// tokens (positions 0..len-2 predict tokens 1..len-1).
func EvalPerplexity(base, quantized LogitStepper, sequences [][]int32) (*EvalResult, error) {
	if base == nil {
		return nil, errors.New("calibrate: nil baseline LogitStepper")
	}
	if quantized == nil {
		return nil, errors.New("calibrate: nil quantized LogitStepper")
	}
	if len(sequences) == 0 {
		return nil, errors.New("calibrate: no evaluation sequences")
	}

	res := &EvalResult{
		PerItem: make([]ItemScore, 0, len(sequences)),
	}
	var totalBaseNLL, totalQuantNLL, totalKL float64
	var totalTop1 int64

	for seqIdx, seq := range sequences {
		if len(seq) < 2 {
			return nil, fmt.Errorf("calibrate: sequence %d has %d tokens, want >= 2", seqIdx, len(seq))
		}
		baseLogits, err := base.Logits(seq)
		if err != nil {
			return nil, fmt.Errorf("calibrate: sequence %d baseline logits: %w", seqIdx, err)
		}
		quantLogits, err := quantized.Logits(seq)
		if err != nil {
			return nil, fmt.Errorf("calibrate: sequence %d quantized logits: %w", seqIdx, err)
		}
		if len(baseLogits) != len(seq) {
			return nil, fmt.Errorf("calibrate: sequence %d baseline returned %d positions, want %d", seqIdx, len(baseLogits), len(seq))
		}
		if len(quantLogits) != len(seq) {
			return nil, fmt.Errorf("calibrate: sequence %d quantized returned %d positions, want %d", seqIdx, len(quantLogits), len(seq))
		}

		var itemBaseNLL, itemQuantNLL, itemKL, itemMaxDelta float64
		var itemTop1 int64
		nScored := int64(len(seq) - 1)

		for t := 0; t < len(seq)-1; t++ {
			bRow := baseLogits[t]
			qRow := quantLogits[t]
			vocab := len(bRow)
			if vocab == 0 {
				return nil, fmt.Errorf("calibrate: sequence %d position %d has empty vocab", seqIdx, t)
			}
			if len(qRow) != vocab {
				return nil, fmt.Errorf("calibrate: sequence %d position %d vocab mismatch (%d vs %d)", seqIdx, t, vocab, len(qRow))
			}
			target := int(seq[t+1])
			if target < 0 || target >= vocab {
				return nil, fmt.Errorf("calibrate: sequence %d target token %d out of vocab [0, %d)", seqIdx, target, vocab)
			}

			logP, bTop, err := logSoftmaxFloat64(bRow)
			if err != nil {
				return nil, fmt.Errorf("calibrate: sequence %d position %d baseline: %w", seqIdx, t, err)
			}
			logQ, qTop, err := logSoftmaxFloat64(qRow)
			if err != nil {
				return nil, fmt.Errorf("calibrate: sequence %d position %d quantized: %w", seqIdx, t, err)
			}

			bNLL := -logP[target]
			qNLL := -logQ[target]
			delta := math.Abs(qNLL - bNLL)
			if delta > itemMaxDelta {
				itemMaxDelta = delta
			}
			if delta > res.MaxTokenNLLDelta {
				res.MaxTokenNLLDelta = delta
			}

			var kl float64
			for v := range vocab {
				p := math.Exp(logP[v])
				if p > 0 {
					kl += p * (logP[v] - logQ[v])
				}
			}
			if kl < 0 && kl > -1e-12 {
				kl = 0
			}
			if kl < 0 {
				kl = 0
			}

			itemBaseNLL += bNLL
			itemQuantNLL += qNLL
			itemKL += kl
			if bTop == qTop {
				itemTop1++
			}
		}

		meanBaseNLL := itemBaseNLL / float64(nScored)
		meanQuantNLL := itemQuantNLL / float64(nScored)
		res.PerItem = append(res.PerItem, ItemScore{
			ID:               fmt.Sprintf("seq-%04d", seqIdx),
			TokensScored:     nScored,
			BaseNLL:          meanBaseNLL,
			QuantNLL:         meanQuantNLL,
			BaseMeanLogprob:  -meanBaseNLL,
			QuantMeanLogprob: -meanQuantNLL,
			BasePPL:          math.Exp(meanBaseNLL),
			QuantPPL:         math.Exp(meanQuantNLL),
			MeanKL:           itemKL / float64(nScored),
			MaxTokenNLLDelta: itemMaxDelta,
			Top1Agreement:    float64(itemTop1) / float64(nScored),
		})

		res.TokensScored += nScored
		totalBaseNLL += itemBaseNLL
		totalQuantNLL += itemQuantNLL
		totalKL += itemKL
		totalTop1 += itemTop1
	}

	res.BaseNLL = totalBaseNLL / float64(res.TokensScored)
	res.QuantNLL = totalQuantNLL / float64(res.TokensScored)
	res.BasePPL = math.Exp(res.BaseNLL)
	res.QuantPPL = math.Exp(res.QuantNLL)
	res.DeltaPPL = res.QuantPPL - res.BasePPL
	res.PPLRatio = res.QuantPPL / res.BasePPL
	res.MeanKL = totalKL / float64(res.TokensScored)
	res.Top1Agreement = float64(totalTop1) / float64(res.TokensScored)
	return res, nil
}

func logSoftmaxFloat64(logits []float32) ([]float64, int, error) {
	maxVal := math.Inf(-1)
	top := 0
	for i, v := range logits {
		f := float64(v)
		if math.IsNaN(f) || math.IsInf(f, 0) {
			return nil, 0, fmt.Errorf("logit[%d] is %v: must be finite", i, v)
		}
		if f > maxVal {
			maxVal = f
			top = i
		}
	}
	var sumExp float64
	for _, v := range logits {
		sumExp += math.Exp(float64(v) - maxVal)
	}
	lse := maxVal + math.Log(sumExp)
	out := make([]float64, len(logits))
	for i, v := range logits {
		out[i] = float64(v) - lse
	}
	return out, top, nil
}

type qualityPairRow struct {
	Item    string  `json:"item"`
	Score   float64 `json:"score"`
	NTokens int64   `json:"n_tokens,omitempty"`
}

// WriteQualityPairJSONL emits score rows compatible with
// github.com/tmc/lib/nvidia/x/host/receipt ([receipt.ScoreFiles]) and
// `ais qualitypair` (one {"item": ID, "score": X, "n_tokens": N} JSON object
// per line).
//
// Supported metric names:
//
//   - "mean_logprob": candidate mean natural-log probability per token.
//   - "base_mean_logprob": baseline mean natural-log probability per token.
//   - "kl_mean": candidate mean per-token KL(base || quant) in nats.
//   - "base_kl_mean": baseline reference KL(base || base) = 0.0.
func WriteQualityPairJSONL(w io.Writer, scores []ItemScore, metric string) error {
	if w == nil {
		return errors.New("calibrate: nil writer")
	}
	if len(scores) == 0 {
		return errors.New("calibrate: no item scores to write")
	}
	switch metric {
	case "mean_logprob", "base_mean_logprob", "kl_mean", "base_kl_mean":
	default:
		return fmt.Errorf("calibrate: unsupported qualitypair metric %q (want mean_logprob, base_mean_logprob, kl_mean, or base_kl_mean)", metric)
	}

	enc := json.NewEncoder(w)
	enc.SetEscapeHTML(false)
	seen := make(map[string]bool, len(scores))
	for i, s := range scores {
		if s.ID == "" {
			return fmt.Errorf("calibrate: score[%d] has empty ID", i)
		}
		if seen[s.ID] {
			return fmt.Errorf("calibrate: duplicate item ID %q", s.ID)
		}
		seen[s.ID] = true

		var val float64
		switch metric {
		case "mean_logprob":
			val = s.QuantMeanLogprob
		case "base_mean_logprob":
			val = s.BaseMeanLogprob
		case "kl_mean":
			val = s.MeanKL
		case "base_kl_mean":
			val = 0
		}
		if math.IsNaN(val) || math.IsInf(val, 0) {
			return fmt.Errorf("calibrate: item %q has non-finite %s score %v", s.ID, metric, val)
		}
		if (metric == "kl_mean" || metric == "base_kl_mean") && val < 0 {
			return fmt.Errorf("calibrate: item %q has negative %s score %v", s.ID, metric, val)
		}

		row := qualityPairRow{
			Item:    s.ID,
			Score:   val,
			NTokens: s.TokensScored,
		}
		if err := enc.Encode(row); err != nil {
			return fmt.Errorf("calibrate: write qualitypair row %q: %w", s.ID, err)
		}
	}
	return nil
}

// WriteQualityPairFiles writes paired baseline and candidate score JSONL files
// for metric ("mean_logprob" or "kl_mean") directly consumable by
// `ais qualitypair` and [receipt.ScoreFiles].
func WriteQualityPairFiles(baseW, candW io.Writer, scores []ItemScore, metric string) error {
	var baseMetric, candMetric string
	switch metric {
	case "mean_logprob":
		baseMetric, candMetric = "base_mean_logprob", "mean_logprob"
	case "kl_mean":
		baseMetric, candMetric = "base_kl_mean", "kl_mean"
	default:
		return fmt.Errorf("calibrate: unsupported paired metric %q (want mean_logprob or kl_mean)", metric)
	}
	if err := WriteQualityPairJSONL(baseW, scores, baseMetric); err != nil {
		return fmt.Errorf("baseline %s: %w", metric, err)
	}
	if err := WriteQualityPairJSONL(candW, scores, candMetric); err != nil {
		return fmt.Errorf("candidate %s: %w", metric, err)
	}
	return nil
}
