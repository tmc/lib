// Package ref provides CPU float64 reference oracles, graph interpreters,
// differential trace accumulators, and numerical parity verifiers for neural
// network and tensor kernels under nvidia/x/nn and nvidia/x/ir.
//
// Use [Evaluate] and [EvaluateSnapshot] to execute [github.com/tmc/lib/nvidia/x/ir/graph]
// DAGs on the host, [Attention] and [TreeAttentionReference] for causal, sink,
// and speculative tree attention, [RMSNormFloat64], [SwiGLUFloat64],
// [RoPEFloat64], [RMSNormQ8_1ScaledSum], [DS4RMSQuantQ8_1Unfused],
// [DecodeFP8E4M3FN], and [RowTopKSoftmaxFloat64] as shared float64 kernel
// oracles, and [Compare], [NewAccumulator], and [Triage] for differential
// device-vs-host validation.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package ref
