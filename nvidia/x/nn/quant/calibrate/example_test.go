// SPDX-License-Identifier: Apache-2.0

package calibrate_test

import (
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/x/nn/quant/calibrate"
)

func Example() {
	const outFeatures, inFeatures = 16, 64
	weights := make([]float32, outFeatures*inFeatures)
	for i := range weights {
		weights[i] = float32(math.Sin(float64(i)*0.17) * 0.5)
	}

	stats, err := calibrate.NewActStats(inFeatures)
	if err != nil {
		panic(err)
	}
	act := make([]float32, inFeatures)
	for i := range act {
		act[i] = 1.0
	}
	act[0] = 50.0 // salient outlier channel
	if err := stats.Observe(act); err != nil {
		panic(err)
	}

	layer, err := calibrate.CalibrateLinear(weights, outFeatures, inFeatures, stats, act, calibrate.Config{
		Method:          calibrate.MethodAWQ,
		Format:          calibrate.FormatNVFP4,
		RequireMMAAlign: true,
	})
	if err != nil {
		panic(err)
	}
	fmt.Printf("format=%s shape=%dx%d compression>3x=%v\n",
		layer.Format, layer.OutFeatures, layer.InFeatures, layer.CompressionRatio > 3.0)
	// Output:
	// format=nvfp4 shape=16x64 compression>3x=true
}

type exampleStepper struct {
	shift float32
}

func (s exampleStepper) Logits(tokens []int32) ([][]float32, error) {
	out := make([][]float32, len(tokens))
	for i, tok := range tokens {
		row := []float32{-1.0, -1.0, -1.0, -1.0}
		next := int((tok + 1) % 4)
		row[next] = 3.0 - s.shift
		out[i] = row
	}
	return out, nil
}

func ExampleEvalPerplexity() {
	seqs := [][]int32{
		{0, 1, 2, 3, 0},
		{1, 2, 3, 0, 1},
	}
	res, err := calibrate.EvalPerplexity(exampleStepper{shift: 0}, exampleStepper{shift: 0.25}, seqs)
	if err != nil {
		panic(err)
	}
	fmt.Printf("tokens=%d top1=%.2f kl_positive=%v ppl_degraded=%v\n",
		res.TokensScored, res.Top1Agreement, res.MeanKL > 0, res.DeltaPPL > 0)
	// Output:
	// tokens=8 top1=1.00 kl_positive=true ppl_degraded=true
}
