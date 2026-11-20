package dsv4cpu

import (
	"errors"
	"fmt"
	"math"
)

// RoutingReplayMode selects how ReplayRouting resolves expert selection and
// weights when comparing two MoE evaluations.
type RoutingReplayMode uint8

const (
	// ReplayNone selects experts and computes normalized weights dynamically
	// from the current router logits.
	ReplayNone RoutingReplayMode = iota

	// ReplayExpertIDs (R2) forces the recorded expert IDs while recomputing
	// normalized weights from the current router logits.
	ReplayExpertIDs

	// ReplayExpertsAndWeights (R3) forces both the recorded expert IDs and
	// recorded weights, isolating expert FFN numerics from router drift.
	ReplayExpertsAndWeights
)

// RouterRecord captures one token's MoE router logits, transformed
// probabilities, selected experts, normalized weights, and selection margin.
// All slices are detached from caller buffers.
type RouterRecord struct {
	Token   int
	Scores  []float32
	Probs   []float32
	Experts []int
	Weights []float32
	// Margin is the biased score gap between the lowest selected expert and
	// the highest unselected expert. Under dynamic routing it is non-negative;
	// under forced replay a negative value indicates the logits would have
	// flipped the selected set. It is 0 when all experts are selected.
	Margin float32
}

// RoutingDiff summarizes router and expert-selection drift between a reference
// routing record and a candidate record for the same token.
type RoutingDiff struct {
	SlotFlips    int
	SetFlips     int
	MaxScoreAbs  float64
	MaxProbAbs   float64
	MaxWeightAbs float64
}

// RecordRouting computes and records one token's router probabilities,
// selected top-k experts, normalized weights, and top-k boundary margin.
func RecordRouting(token int, logits, bias []float32, topK int, scale float32) (RouterRecord, error) {
	if len(logits) == 0 || topK <= 0 || topK > len(logits) {
		return RouterRecord{}, errors.New("invalid routing record shape")
	}
	probs := make([]float32, len(logits))
	if err := RouterProbabilities(probs, logits); err != nil {
		return RouterRecord{}, err
	}
	ids := make([]int, topK)
	weights := make([]float32, topK)
	if err := SelectExperts(ids, weights, probs, bias, scale); err != nil {
		return RouterRecord{}, err
	}
	return RouterRecord{
		Token:   token,
		Scores:  append([]float32(nil), logits...),
		Probs:   probs,
		Experts: ids,
		Weights: weights,
		Margin:  routingMargin(probs, bias, ids),
	}, nil
}

// ReplayRouting evaluates routing for one token under mode. For ReplayNone,
// forced may be nil. For ReplayExpertIDs (R2) and ReplayExpertsAndWeights (R3),
// forced supplies the recorded expert IDs (and weights for R3), while current
// logits are still validated and recorded so router drift remains observable.
func ReplayRouting(token int, logits, bias []float32, topK int, scale float32, forced *RouterRecord, mode RoutingReplayMode) (RouterRecord, error) {
	switch mode {
	case ReplayNone:
		return RecordRouting(token, logits, bias, topK, scale)
	case ReplayExpertIDs, ReplayExpertsAndWeights:
	default:
		return RouterRecord{}, fmt.Errorf("unknown routing replay mode %d", mode)
	}
	if forced == nil {
		return RouterRecord{}, errors.New("forced routing replay requires a recorded reference")
	}
	if len(logits) == 0 || topK <= 0 || topK > len(logits) || (bias != nil && len(bias) != len(logits)) {
		return RouterRecord{}, errors.New("invalid routing replay shape")
	}
	if len(forced.Experts) != topK {
		return RouterRecord{}, fmt.Errorf("forced expert count %d does not match topK %d", len(forced.Experts), topK)
	}
	seen := make([]bool, len(logits))
	for _, id := range forced.Experts {
		if id < 0 || id >= len(logits) || seen[id] {
			return RouterRecord{}, fmt.Errorf("invalid or duplicate forced expert %d", id)
		}
		seen[id] = true
	}
	probs := make([]float32, len(logits))
	if err := RouterProbabilities(probs, logits); err != nil {
		return RouterRecord{}, err
	}
	for i, b := range bias {
		if math.IsNaN(float64(b)) || math.IsInf(float64(b), 0) || math.IsInf(float64(probs[i]+b), 0) {
			return RouterRecord{}, errors.New("nonfinite expert correction")
		}
	}
	ids := append([]int(nil), forced.Experts...)
	var weights []float32
	if mode == ReplayExpertIDs {
		weights = make([]float32, topK)
		if err := ExpertWeights(weights, probs, ids, scale); err != nil {
			return RouterRecord{}, err
		}
	} else {
		if len(forced.Weights) != topK {
			return RouterRecord{}, fmt.Errorf("forced weight count %d does not match topK %d", len(forced.Weights), topK)
		}
		weights = make([]float32, topK)
		for i, w := range forced.Weights {
			if !(w >= 0) || math.IsInf(float64(w), 0) {
				return RouterRecord{}, fmt.Errorf("invalid forced weight at slot %d", i)
			}
			weights[i] = w
		}
	}
	return RouterRecord{
		Token:   token,
		Scores:  append([]float32(nil), logits...),
		Probs:   probs,
		Experts: ids,
		Weights: weights,
		Margin:  routingMargin(probs, bias, ids),
	}, nil
}

// CompareRouting measures router score/probability drift and expert selection
// flips between ref and cand. Both records must share expert and top-k counts.
func CompareRouting(ref, cand RouterRecord) (RoutingDiff, error) {
	if len(ref.Scores) == 0 || len(ref.Scores) != len(cand.Scores) ||
		len(ref.Probs) != len(ref.Scores) || len(cand.Probs) != len(cand.Scores) ||
		len(ref.Experts) == 0 || len(ref.Experts) != len(cand.Experts) ||
		len(ref.Weights) != len(ref.Experts) || len(cand.Weights) != len(cand.Experts) {
		return RoutingDiff{}, errors.New("routing records have mismatched shapes")
	}
	var diff RoutingDiff
	for i := range ref.Scores {
		if d := math.Abs(float64(ref.Scores[i]) - float64(cand.Scores[i])); d > diff.MaxScoreAbs {
			diff.MaxScoreAbs = d
		}
		if d := math.Abs(float64(ref.Probs[i]) - float64(cand.Probs[i])); d > diff.MaxProbAbs {
			diff.MaxProbAbs = d
		}
	}
	inRef := make(map[int]struct{}, len(ref.Experts))
	for _, id := range ref.Experts {
		inRef[id] = struct{}{}
	}
	for i := range ref.Experts {
		if ref.Experts[i] != cand.Experts[i] {
			diff.SlotFlips++
		}
		if _, ok := inRef[cand.Experts[i]]; !ok {
			diff.SetFlips++
		}
		if d := math.Abs(float64(ref.Weights[i]) - float64(cand.Weights[i])); d > diff.MaxWeightAbs {
			diff.MaxWeightAbs = d
		}
	}
	return diff, nil
}

func routingMargin(probs, bias []float32, selected []int) float32 {
	if len(selected) == 0 || len(selected) >= len(probs) {
		return 0
	}
	score := func(i int) float32 {
		if bias != nil {
			return probs[i] + bias[i]
		}
		return probs[i]
	}
	chosen := make([]bool, len(probs))
	minSelected := float32(math.Inf(1))
	for _, id := range selected {
		chosen[id] = true
		if s := score(id); s < minSelected {
			minSelected = s
		}
	}
	maxUnselected := float32(math.Inf(-1))
	for i := range probs {
		if chosen[i] {
			continue
		}
		if s := score(i); s > maxUnselected {
			maxUnselected = s
		}
	}
	return minSelected - maxUnselected
}
