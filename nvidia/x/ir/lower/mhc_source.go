package lower

import (
	"fmt"
	attn "github.com/tmc/lib/nvidia/x/nn/attn"
)

// MHCSource returns the two ordinary CUDA kernels for c. Their ABI is the
// ordered input/output FP32 pointers followed by a signed 32-bit count. The
// normalization count is Batch; the post count is Batch*4*Width. Width, Repeat
// and the exact FP32 epsilon are specialized into source identity. Launches
// use one-dimensional blocks and grids. No architecture-specific features,
// shared headers, BF16 storage, or PDL are required.
func MHCSource(c MHCConfig) ([2]FusedKernel, error) {
	var out [2]FusedKernel
	if err := c.validate(); err != nil {
		return out, err
	}
	prefix := fmt.Sprintf("#define MHC_WIDTH %d\n#define MHC_REPEAT %d\n#define MHC_EPS %sf\n", c.Width, c.Repeat, fmt.Sprintf("%.9e", c.Epsilon))
	out[0] = FusedKernel{Name: "mhc_sinkhorn_fp32", Source: prefix + mhcNormalizeSource, Inputs: []string{"logits"}, Outputs: []string{"mix"}}
	out[1] = FusedKernel{Name: "mhc_post_fp32", Source: prefix + mhcPostSource, Inputs: []string{"x", "post", "residual", "mix"}, Outputs: []string{"out"}}
	return out, nil
}

// Scaling the positive denominator keeps finite positive epsilon, including
// very large epsilon, from overflowing a four-element sum in FP32.
const mhcNormalizeSource = attn.MHCNormalizeSource

const mhcPostSource = attn.MHCPostSource
