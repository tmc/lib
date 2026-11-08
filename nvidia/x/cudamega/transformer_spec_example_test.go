package cudamega_test

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudamega"
)

func ExampleNewTransformerSpecEngine() {
	cfg := cudamega.TransformerSpecConfig{
		Dim:        128,
		HiddenDim:  512,
		NumHeads:   8,
		NumKVHeads: 2,
		VocabSize:  8,
		DraftK:     4,
		PageSize:   16,
	}
	eng, err := cudamega.NewTransformerSpecEngine(cfg)
	if err != nil {
		panic(err)
	}

	draftProbs := [][]float32{
		{0, 1, 0, 0, 0, 0, 0, 0},
		{0, 0, 1, 0, 0, 0, 0, 0},
		{0, 0, 0, 1, 0, 0, 0, 0},
		{0, 0, 0, 0, 1, 0, 0, 0},
	}
	targetProbs := [][]float32{
		{0, 1, 0, 0, 0, 0, 0, 0},
		{0, 0, 1, 0, 0, 0, 0, 0},
		{0, 0, 0, 1, 0, 0, 0, 0},
		{0, 0, 0, 0, 1, 0, 0, 0},
		{0, 0, 0, 0, 0, 1, 0, 0},
	}
	res, err := eng.SimulateSpeculativeStep([]int{0}, draftProbs, targetProbs, 1)
	if err != nil {
		panic(err)
	}
	src, err := eng.EmitCUDA("cudamega_role_serve_gqa_spec")
	if err != nil {
		panic(err)
	}

	fmt.Printf("head_dim=%d gqa_ratio=%d accepted=%d bonus=%d saved=%d speedup=%.1fx has_kernel=%t\n",
		eng.Config().HeadDim(),
		eng.Config().GQARatio(),
		len(res.AcceptedTokens),
		res.BonusToken,
		res.WeightReadsSaved,
		res.EffectiveSpeedup,
		strings.Contains(src, "cudamega_role_serve_gqa_spec"),
	)
	// Output:
	// head_dim=16 gqa_ratio=4 accepted=4 bonus=5 saved=4 speedup=5.0x has_kernel=true
}
