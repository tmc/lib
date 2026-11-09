package cudaotlp

import (
	"fmt"
	"testing"
)

func ExampleServeKernelCost() {
	cost, ok := ServeKernelCost("ServeEmbed", ServeShape{Rows: 2, Hidden: 2048})
	fmt.Println(cost.Bytes, ok)
	// Output: 8192 true
}

func TestServeKernelCost(t *testing.T) {
	s := ServeShape{Rows: 2, Hidden: 8, QueryDim: 8, KVDim: 2, Intermediate: 16, Vocab: 32, Splits: 2, SequenceTokens: 12}
	for _, tc := range []struct {
		name  string
		bytes uint64
	}{
		{"ServeEmbed", 32}, {"ServeRMSNorm", 80}, {"ServeRMSNormFP8", 72}, {"ServeRoPEStore", 96}, {"ServeAttention4", 256}, {"ServePrefillAttention", 128}, {"ServeSwiGLU", 192}, {"ServeSwiGLUFP8", 168}, {"ServeArgmax", 136}, {"ServeAttentionCombine", 160}, {"ServeQuantRowsBF16ToFP8", 56}, {"ServeScaleLogitsFP8", 256},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cost, ok := ServeKernelCost(tc.name, s)
			if !ok || cost.Bytes != tc.bytes {
				t.Fatalf("got %v %v", cost, ok)
			}
		})
	}
	if _, ok := ServeKernelCost("unknown", s); ok {
		t.Fatal("accepted unknown kernel")
	}
}
