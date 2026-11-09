//go:build !tpu

package main

import (
	"bytes"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
)

// A samplingBackend is a serving backend that can honor non-greedy
// SamplerConfigs. Backends that do not implement it decode greedily only.
type samplingBackend interface {
	samples() bool
}

// unsupported reports an error if the request sets a parameter the server
// would otherwise ignore: a penalty, logit_bias, more than one choice, or
// logprobs. Values that change nothing, such as presence_penalty 0,
// repetition_penalty 1, n 1 or logprobs false, are accepted.
func (r *ChatCompletionRequest) unsupported() error {
	var bad string
	switch {
	case r.PresencePenalty != nil && *r.PresencePenalty != 0:
		bad = "presence_penalty"
	case r.FrequencyPenalty != nil && *r.FrequencyPenalty != 0:
		bad = "frequency_penalty"
	case r.RepetitionPenalty != nil && *r.RepetitionPenalty != 1:
		bad = "repetition_penalty"
	case len(r.LogitBias) > 0:
		bad = "logit_bias"
	case r.N != nil && *r.N != 1:
		bad = "n"
	case r.TopLogprobs != nil && *r.TopLogprobs != 0:
		bad = "top_logprobs"
	default:
		switch string(bytes.TrimSpace(r.Logprobs)) {
		case "", "null", "false", "0":
		default:
			bad = "logprobs"
		}
	}
	if bad != "" {
		return fmt.Errorf("%s is not supported by this server; omit it", bad)
	}
	return nil
}

// sampler validates the request's sampling parameters and returns its
// SamplerConfig, or nil for a greedy request.
//
// An absent temperature is 0, which is greedy; SGLang and OpenAI default it
// to 1. So a request that sets top_p, top_k or min_p without a temperature
// is refused rather than decoded greedily.
func (r *ChatCompletionRequest) sampler() (any, error) {
	var c SamplerConfig
	if r.Temperature != nil {
		c.Temperature = *r.Temperature
		if math.IsNaN(float64(c.Temperature)) || math.IsInf(float64(c.Temperature), 0) || c.Temperature < 0 {
			return nil, fmt.Errorf("temperature must be a finite number >= 0, got %v", c.Temperature)
		}
	}
	filtered := false
	if r.TopP != nil {
		c.TopP = *r.TopP
		if !(c.TopP > 0 && c.TopP <= 1) {
			return nil, fmt.Errorf("top_p must be in (0, 1], got %v", c.TopP)
		}
		filtered = filtered || c.TopP < 1
	}
	if r.TopK != nil {
		switch k := *r.TopK; {
		case k < -1:
			return nil, fmt.Errorf("top_k must be -1, 0 or positive, got %d", k)
		case k > 0:
			c.TopK = k
			filtered = true
		}
	}
	if r.MinP != nil {
		c.MinP = *r.MinP
		if !(c.MinP >= 0 && c.MinP <= 1) {
			return nil, fmt.Errorf("min_p must be in [0, 1], got %v", c.MinP)
		}
		filtered = filtered || c.MinP > 0
	}
	if c.Temperature == 0 {
		if r.Temperature == nil && filtered {
			return nil, errors.New("top_p, top_k and min_p need temperature > 0; this server's default temperature is 0 (greedy), so set temperature explicitly")
		}
		return nil, nil
	}
	c.Method = "sample"
	if r.Seed != nil {
		c.Seed = uint64(*r.Seed)
	} else {
		c.Seed = rand.Uint64()
	}
	return c, nil
}

// checkSampler reports why the request's sampler cannot run on target, or
// nil if it can. Greedy requests run everywhere.
func (s *TelemetryServer) checkSampler(sampler any, target ExecutionTarget) error {
	if sampler == nil {
		return nil
	}
	if !target.Local {
		return fmt.Errorf("execution node %q: sampling parameters are not forwarded to remote nodes; send temperature 0 or omit it", target.NodeID)
	}
	if s.continuous == nil {
		return errors.New("this server decodes greedily only (no continuous serving backend); send temperature 0 or omit it")
	}
	if b, ok := s.continuousEngine.(samplingBackend); !ok || !b.samples() {
		return errors.New("this serving backend decodes greedily only; send temperature 0 or omit it")
	}
	return nil
}
