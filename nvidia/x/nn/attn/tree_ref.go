package attn

import "github.com/tmc/lib/nvidia/x/nn/ref"

// ErrTreeAttentionShape indicates invalid dimensions for tree attention.
var ErrTreeAttentionShape = ref.ErrTreeAttentionShape

// TreeAttentionReference evaluates tree attention on the CPU in float64 using row bitmasks.
func TreeAttentionReference(q, k, v []float32, bitmasks []uint64, numNodes, numHeads, headDim int, scale float32) ([]float32, error) {
	return ref.TreeAttentionReference(q, k, v, bitmasks, numNodes, numHeads, headDim, scale)
}

// TreeDenseReferenceMask expands row bitmasks into a dense boolean mask matrix.
func TreeDenseReferenceMask(bitmasks []uint64, numNodes int) [][]bool {
	return ref.TreeDenseReferenceMask(bitmasks, numNodes)
}
