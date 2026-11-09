// Package frontend imports model graphs from model facts, StableHLO MLIR
// text and ONNX protobuf files into the cudalower term language of
// [github.com/tmc/lib/nvidia/x/egraph/cudalower].
//
// Each importer lowers its input to the same small set of term operators:
// elementwise maps with FP32 lambdas, last-axis reductions, reshapes,
// column pairing and x·wᵀ matmuls with weight leaves. Composite operators
// are expanded to one canonical decomposition (RMSNorm as x·rsqrt(Σx²/D+ε)·γ,
// SiLU as x·sigmoid(x)) and splat constants are folded into lambdas.
// [Optimize] then saturates the e-graph with the cudalower rules plus
// [FuseMaps], which composes chains of maps and merges duplicate operands,
// and extracts the cheapest term under [cudalower.Cost]. When two inputs
// describe the same computation in the same FP32 operation order, the
// optimized terms are equal up to the names of their tensor leaves
// ([CanonicalFingerprint]).
//
// The importers are pure Go with no dependencies outside the standard
// library and this module: [ImportONNXWire] carries its own protobuf
// wire-format reader for the ONNX messages it needs. Supported inputs:
//
//   - [ImportLayer]: one decoder layer of a
//     [github.com/tmc/lib/nvidia/x/egraph/modelfacts] record. It lowers
//     the norms and their placement, QK-norm, RoPE (theta, scaling, partial
//     rotary dims, a per-layer base), biases, residual multipliers, the
//     post-norms, and the gated MLP with its activation, as a sequence of
//     stages. The attention core and routed experts are holes, listed in
//     [Layer.Unlowered]; the GEMMs are matmul terms. Lowering branches on
//     facts only. This package never reads a Hugging Face config.json.
//   - [ImportStableHLO]: the pretty-printed form of one func.func using
//     add, subtract, multiply, divide, maximum, minimum, negate, abs,
//     exponential, log, sqrt, rsqrt, logistic, cosine, sine, convert,
//     constant (splat), broadcast_in_dim, reshape, reduce (add or maximum
//     over the last dimension) and dot_general (rank 2, one contracting
//     dimension).
//   - [ImportONNXWire]: a ModelProto whose graph uses MatMul, Gemm, Add,
//     Sub, Mul, Div, Neg, Abs, Exp, Log, Sqrt, Reciprocal, Sigmoid, Relu,
//     Pow (exponent 2 or 0.5), ReduceSum, ReduceMean (last axis), Cast,
//     Reshape, Identity and SimplifiedLayerNormalization.
//
// Every importer reports malformed input as an error carrying a line
// number or byte offset; none panics.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package frontend
