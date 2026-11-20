//go:build !tpu

package main

import (
	"errors"
	"fmt"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	cudasample "github.com/tmc/lib/nvidia/x/nn/sample"
)

// serveRowSampler returns the device parameters of an output row of a
// sequence with sampler c whose next token is the step-th it generates.
func serveRowSampler(c SamplerConfig, step int) cudasample.SampleRowParams {
	if c.Greedy() {
		return cudasample.SampleRowParams{}
	}
	return cudasample.SampleRowParams{
		Seed:        c.Seed,
		Step:        uint64(step),
		Temperature: c.Temperature,
		TopP:        c.TopP,
		MinP:        c.MinP,
		TopK:        int32(min(c.TopK, 1<<31-1)),
	}
}

// stepSamplers returns the sampling parameters of a step's output rows:
// the decode rows, whose next token is their Generated-th, then the
// prompts the step finishes, whose next token is their first. It returns
// nil when every row is greedy, which leaves the step as it was.
func stepSamplers(decode, finished []*continuousbatch.State) []cudasample.SampleRowParams {
	var out []cudasample.SampleRowParams
	add := func(i int, st *continuousbatch.State, step int) {
		c, _ := st.Sampler.(SamplerConfig)
		if c.Greedy() {
			return
		}
		if out == nil {
			out = make([]cudasample.SampleRowParams, len(decode)+len(finished))
		}
		out[i] = serveRowSampler(c, step)
	}
	for i, st := range decode {
		if st != nil {
			add(i, st, st.Generated)
		}
	}
	for i, st := range finished {
		if st != nil {
			add(len(decode)+i, st, 0)
		}
	}
	return out
}

// checkSampledStep reports an error if a step with output-row parameters
// sample must run through step descriptors, which carry no sampling
// parameters and would decode it greedily, or if -serve-logprobs is set,
// since descriptor steps record no logprobs. serveBackend.samples refuses
// sampled requests at the HTTP layer; this is the step-level backstop.
func checkSampledStep(sample []cudasample.SampleRowParams, descriptors bool) error {
	switch {
	case sample != nil && descriptors:
		return errors.New("serve backend: sampled steps cannot run with -serve-descriptors")
	case descriptors && *serveLogprobMode != "":
		return errors.New("serve backend: -serve-logprobs cannot run with -serve-descriptors")
	}
	return nil
}

// validateServeSampler reports an error unless sampler is one the serve
// step can honor: nil, greedy, or "sample".
func validateServeSampler(sampler any) error {
	if sampler == nil {
		return nil
	}
	c, ok := sampler.(SamplerConfig)
	if !ok {
		return errors.New("serve backend: unsupported sampler state")
	}
	switch c.Method {
	case "", "argmax":
		if c.Temperature != 0 {
			return errors.New("serve backend: argmax sampler with nonzero temperature")
		}
	case "sample":
		if !(c.Temperature > 0) || !(c.TopP >= 0 && c.TopP <= 1) || !(c.MinP >= 0 && c.MinP <= 1) || c.TopK < 0 {
			return fmt.Errorf("serve backend: invalid sampler %+v", c)
		}
	default:
		return fmt.Errorf("serve backend: sampler %q is unsupported", c.Method)
	}
	return nil
}

// layoutSample writes the parameters of the first len(dst) output rows to
// dst and reports whether any row samples. Rows past len(params), the
// padding of a step's outputs, are greedy.
func layoutSample(dst, params []cudasample.SampleRowParams) bool {
	sampled := false
	for i := range dst {
		var p cudasample.SampleRowParams
		if i < len(params) {
			p = params[i]
		}
		dst[i] = p
		sampled = sampled || p.Temperature > 0
	}
	return sampled
}
