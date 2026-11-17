package lower

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/ir/graph"
)

// FuseTensor generates a single fused CUDA kernel source for the graph terminating at t.
func FuseTensor(t graph.Tensor, kernelName string) (string, error) {
	if err := t.Err(); err != nil {
		return "", fmt.Errorf("lower.FuseTensor: %w", err)
	}
	return Fuse(t.Graph(), kernelName)
}
