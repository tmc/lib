// Package graph provides the core tensor computation DAG IR, fluent tensor
// construction, einsum rank canonicalization, speed-of-light bounds, device
// function emission, and model architecture fact extraction.
//
// Use [NewGraph] and [Graph.Snapshot] to build and freeze validated DAGs,
// [NewInput] and [Tensor] methods to construct source-attributed tensor
// expressions, [EmitTree] and [EmitBackwardTree] to emit composable CUDA C++
// device functions, [CanonicalizeRanks] and [ComputeSOLBounds] to analyze
// einsum workloads, and [ExtractFacts] to derive transformer model metadata.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package graph
