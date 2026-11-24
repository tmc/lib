package obsotlp

// ServeShape describes the logical dimensions consumed by a serving launch.
// SequenceTokens is the sum of sequence lengths for decode rows only.
type ServeShape struct {
	Rows, Hidden, QueryDim, KVDim, Intermediate, Vocab, Splits, SequenceTokens uint64
}

// ServeKernelCost returns analytical global-access bytes and floating-point
// operation estimates for a supported custom serving kernel. It does not model
// cache hits, spills, or implementation-dependent transcendental instructions.
// The FLOP count excludes transcendental operations and quantization rounding.
func ServeKernelCost(name string, s ServeShape) (KernelCost, bool) {
	m, h, q, kv, i, v := s.Rows, s.Hidden, s.QueryDim, s.KVDim, s.Intermediate, s.Vocab
	var bytes, flops uint64
	switch name {
	case "ServeEmbed":
		bytes = m * h * 2
	case "ServeRMSNorm":
		bytes = (2*m*h + h) * 2
		flops = 4 * m * h
	case "ServeRMSNormFP8":
		bytes = m*h*3 + h*2 + m*4
		flops = 5 * m * h
	case "ServeRoPEStore":
		bytes = 4 * m * (q + 2*kv)
		flops = 3 * m * (q + kv)
	case "ServeAttention4", "ServeAttention8":
		bytes = m*q*2 + s.SequenceTokens*kv*4 + m*s.Splits*q*4
		flops = 4 * s.SequenceTokens * q
	case "ServeAttentionCombine":
		bytes = m*s.Splits*q*4 + m*q*2
		flops = 2 * m * s.Splits * q
	case "ServePrefillAttention", "ServePrefillAttention128":
		bytes = 8 * m * q
		flops = 2 * m * m * q
	case "ServeSwiGLU":
		bytes = 6 * m * i
		flops = 4 * m * i
	case "ServeSwiGLUFP8":
		bytes = 5*m*i + m*4
		flops = 5 * m * i
	case "ServeQuantRowsBF16ToFP8":
		bytes = 3*m*q + m*4
		flops = m * q
	case "ServeArgmax":
		bytes = m*v*2 + m*4
	case "ServeScaleLogitsFP8":
		bytes = m * v * 4
		flops = m * v
	default:
		return KernelCost{}, false
	}
	return KernelCost{Bytes: bytes, FLOPs: flops}, true
}
