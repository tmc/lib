// SPDX-License-Identifier: Apache-2.0

package sample

import (
	"fmt"
	"math"
)

// A LogProbMode says which distribution a log-probability is taken from.
type LogProbMode string

const (
	// LogProbRaw is the softmax of the logits at temperature 1 over every
	// token the sampler can see: the model's own distribution.
	LogProbRaw LogProbMode = "raw"
	// LogProbProcessed is the distribution the sampler draws from: the
	// softmax of the logits divided by the temperature, over the tokens
	// that pass top-k, top-p and min-p. A token outside that support has
	// log-probability -Inf. At temperature 0 the distribution is the
	// argmax token with probability 1.
	LogProbProcessed LogProbMode = "processed"
)

// RowLogProbs is the log-normalizer of one row of logits under the rules
// of [SampleSeededCPU]: the same values (NaNs and negative infinities
// excluded, -0 as +0), the same filters and the same tie rule.
//
// The log-normalizers are float64 sums taken in index order, so they are
// a function of the logits alone.
type RowLogProbs struct {
	// VMax is the largest value.
	VMax float32
	// LogZRaw is log sum exp(v_i - VMax) over the candidate tokens.
	LogZRaw float64
	// Temperature, Threshold and MinP define the processed support: the
	// tokens with v_i >= Threshold and, when MinP > 0, exp((v_i-VMax)/T)
	// >= MinP in float32. Temperature is 0 for a greedy row.
	Temperature float32
	Threshold   float32
	MinP        float32
	// Kept is the number of tokens in the processed support.
	Kept int
	// LogZProcessed is log sum exp((v_i - VMax)/T) over the support; 0
	// for a greedy row.
	LogZProcessed float64

	argmax int
	values []float32
}

// LogProbsCPU returns the log-normalizers of logits under params. The
// grammar bitmask is honored as in [SampleSeededCPU]. logits must hold
// exactly the logical vocabulary: padding columns past it would be
// counted as tokens.
func LogProbsCPU(logits []float32, params SequenceSampleParams) (*RowLogProbs, error) {
	vocab := len(logits)
	if vocab == 0 {
		return nil, fmt.Errorf("cudasample: empty logits")
	}
	if params.AllowedBitmask != nil && len(params.AllowedBitmask) < (vocab+31)/32 {
		return nil, fmt.Errorf("cudasample: allowed bitmask length %d < required %d words for vocab size %d",
			len(params.AllowedBitmask), (vocab+31)/32, vocab)
	}
	r := &RowLogProbs{values: make([]float32, vocab), argmax: -1}
	var cand []int
	vmax := float32(math.Inf(-1))
	for i, l := range logits {
		if params.AllowedBitmask != nil && params.AllowedBitmask[i/32]&(1<<uint(i%32)) == 0 {
			r.values[i] = float32(math.NaN())
			continue
		}
		if !(l > float32(math.Inf(-1))) {
			r.values[i] = float32(math.NaN())
			continue
		}
		if l == 0 {
			l = 0
		}
		r.values[i] = l
		cand = append(cand, i)
		if l > vmax {
			vmax, r.argmax = l, i
		}
	}
	if len(cand) == 0 {
		return nil, fmt.Errorf("cudasample: all tokens masked, NaN or -inf")
	}
	if math.IsInf(float64(vmax), 1) {
		return nil, fmt.Errorf("cudasample: logit +Inf at token %d", r.argmax)
	}
	r.VMax = vmax
	var z float64
	for _, i := range cand {
		z += math.Exp(float64(r.values[i]) - float64(vmax))
	}
	r.LogZRaw = math.Log(z)

	t := params.Temperature
	if !(t > 0) {
		r.Threshold = vmax
		r.Kept = 1
		return r, nil
	}
	r.Temperature = t
	r.MinP = params.MinP
	q := make([]float32, vocab)
	for _, i := range cand {
		q[i] = expf((r.values[i] - vmax) / t)
	}
	r.Threshold = keptThreshold(r.values, q, cand, params.TopK, params.TopP)
	var zp float64
	for _, i := range cand {
		if !r.kept(i, q[i]) {
			continue
		}
		r.Kept++
		zp += math.Exp((float64(r.values[i]) - float64(vmax)) / float64(t))
	}
	r.LogZProcessed = math.Log(zp)
	return r, nil
}

func (r *RowLogProbs) kept(i int, q float32) bool {
	return r.values[i] >= r.Threshold && !(r.MinP > 0 && q < r.MinP)
}

// LogProb returns the log-probability of token in mode. It is -Inf for a
// token the sampler cannot draw: one that is NaN, -Inf or masked in raw
// mode, and one outside the support in processed mode.
func (r *RowLogProbs) LogProb(token int32, mode LogProbMode) (float64, error) {
	if token < 0 || int(token) >= len(r.values) {
		return 0, fmt.Errorf("cudasample: token %d out of range [0, %d)", token, len(r.values))
	}
	v := r.values[token]
	if math.IsNaN(float64(v)) {
		return math.Inf(-1), nil
	}
	switch mode {
	case LogProbRaw:
		return float64(v) - float64(r.VMax) - r.LogZRaw, nil
	case LogProbProcessed:
		if r.Temperature == 0 {
			if int(token) == r.argmax {
				return 0, nil
			}
			return math.Inf(-1), nil
		}
		if !r.kept(int(token), expf((v-r.VMax)/r.Temperature)) {
			return math.Inf(-1), nil
		}
		return (float64(v)-float64(r.VMax))/float64(r.Temperature) - r.LogZProcessed, nil
	}
	return 0, fmt.Errorf("cudasample: unknown logprob mode %q", mode)
}
