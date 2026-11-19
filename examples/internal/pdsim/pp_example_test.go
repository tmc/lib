package pdsim_test

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/examples/internal/pdsim"
)

func ExampleEvaluatePP() {
	rep, err := pdsim.EvaluatePP(pdsim.PPConfig{
		Shape: pdsim.PPModelShape{
			Layers:           16,
			HiddenSize:       2048,
			IntermediateSize: 8192,
			QHeads:           32,
			KVHeads:          8,
			HeadDim:          64,
			VocabSize:        128256,
			WeightBytes:      2,
			KVElementBytes:   2,
			ActivationBytes:  4,
			TiedEmbeddings:   true,
		},
		Stages:        2,
		Microbatches:  4,
		StepRows:      512,
		ContextTokens: 2048,
		OpProfile: pdsim.PPOpProfile{
			Receipt: pdsim.PPReceipt{
				GPU:           "NVIDIA GB10 (sm_121)",
				Driver:        "580.178.04",
				Commit:        "a1ff854ae4",
				Model:         "Llama-3.2-1B-Instruct",
				DType:         "bf16",
				SourcePath:    "example-gb10-capture.jsonl",
				SHA256:        strings.Repeat("ab", 32),
				PromptRows:    512,
				ContextTokens: 2048,
			},
			OpMS: map[string]float64{
				"embed":   0.20,
				"qkv":     16.00,
				"lm-head": 0.80,
			},
		},
	})
	if err != nil {
		panic(err)
	}
	fmt.Printf("bubble=%.2f handoff=%dB stage0=%.2fms stage1=%.2fms\n",
		rep.BubbleFraction, rep.HandoffBytes, rep.StageReports[0].ComputeMS, rep.StageReports[1].ComputeMS)
	// Output:
	// bubble=0.20 handoff=4194304B stage0=8.20ms stage1=8.80ms
}
