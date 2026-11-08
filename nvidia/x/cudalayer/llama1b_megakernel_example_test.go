package cudalayer_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cudalayer"
)

func ExampleLlamaDecodeConfig_Roofline() {
	cfg := cudalayer.Llama32_1BConfig()
	l4, err := cfg.Roofline(364, 1, cudalayer.L4MeasuredLDCSGBps)
	if err != nil {
		panic(err)
	}
	gb10, err := cfg.Roofline(364, 1, cudalayer.GB10MeasuredLDCSGBps)
	if err != nil {
		panic(err)
	}
	fp8Cfg := cfg
	fp8Cfg.WeightDType = cudalayer.WeightDTypeFP8
	l4FP8, err := fp8Cfg.Roofline(364, 1, cudalayer.L4MeasuredLDCSGBps)
	if err != nil {
		panic(err)
	}
	fmt.Printf("bf16 weights=%d kv=%d total=%d\n", l4.TotalWeightBytes, l4.KVCacheBytes, l4.TotalHBMBytes)
	fmt.Printf("L4 bf16 TPOT=%.3f ms (%.1f tok/s)\n", l4.SingleTokenTPOTMs, l4.SingleTokenTokPerSec)
	fmt.Printf("GB10 bf16 TPOT=%.3f ms (%.1f tok/s)\n", gb10.SingleTokenTPOTMs, gb10.SingleTokenTokPerSec)
	fmt.Printf("L4 fp8 weights=%d TPOT=%.3f ms (%.1f tok/s)\n", l4FP8.TotalWeightBytes, l4FP8.SingleTokenTPOTMs, l4FP8.SingleTokenTokPerSec)
	// Output:
	// bf16 weights=2471628800 kv=11927552 total=2483556352
	// L4 bf16 TPOT=9.494 ms (105.3 tok/s)
	// GB10 bf16 TPOT=10.515 ms (95.1 tok/s)
	// L4 fp8 weights=1235881984 TPOT=4.770 ms (209.6 tok/s)
}

func ExampleLlamaMegakernelIKETDAG() {
	dag, err := cudalayer.LlamaMegakernelIKETDAG()
	if err != nil {
		panic(err)
	}
	for _, e := range dag.Edges {
		fmt.Printf("%s -> %s\n", e.Source, e.Target)
	}
	// Output:
	// rmsnorm_qkv -> rope
	// rope -> attn
	// attn -> o_proj
	// o_proj -> mlp
}
