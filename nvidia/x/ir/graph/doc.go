// Package graph provides the core tensor computation DAG IR, fluent tensor
// construction, einsum rank canonicalization, speed-of-light bounds, device
// function emission, and model architecture fact extraction.
//
// Use [NewGraph] and [Graph.Snapshot] to build and freeze validated DAGs,
// [NewInput] and [Tensor] methods to construct source-attributed tensor
// expressions, [EmitTree] and [EmitBackwardTree] to emit composable CUDA C++
// device functions, [CanonicalizeRanks] and [ComputeSOLBounds] to analyze
// einsum workloads, and [ExtractFacts] to derive transformer model metadata.
package graph
