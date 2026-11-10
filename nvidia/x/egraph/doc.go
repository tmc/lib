// Package egraph implements a lightweight, pure-Go E-Graph (equivalence graph)
// and equality saturation engine for term rewriting, program optimization,
// kernel fusion, declarative CUDA Tile C++ generation, and sub-byte quantized
// inference.
//
// An E-Graph efficiently represents an exponential number of equivalent
// expressions as equivalence classes (e-classes). Equality saturation repeatedly
// applies non-destructive rewrite rules until a fixed point is reached, followed
// by extraction of the optimal expression according to a cost model.
//
// Rewrite rule suites:
//   - [LazyFusionRewriteRules]: discovers contiguous fusible elementwise subgraphs bounded by
//     reductions or compactions and groups them for mega-kernel extraction.
//   - [TransformerTileRules]: fuses composite transformer layer subgraphs (RMSNorm -> QKV, Matmul -> SwiGLU / GeLU)
//     into unified declarative CUDA Tile operations (__tile_global__).
//   - [TMALayoutRules]: introduces hardware layout hints satisfying Tensor Memory Accelerator (TMA)
//     and Tensor Core alignment constraints (16-byte alignment, 2D box extents).
//   - [EpilogueFP8Rules]: folds per-row FP8 quantization into the residual-add RMSNorm,
//     SwiGLU and split-KV attention combine kernels before it; [EpilogueCost] prices
//     both plans by roofline DRAM bytes and launches, and package cudalower lowers
//     the fused terms.
//   - [SubByteRules]: expands coverage for sub-byte quantized weight patterns (Q8_0, IQ2_XXS, FP8 e4m3/e5m2, FP4/e2m1),
//     cleanly separating PTX bit-unswizzling rewrites from Tensor Core tile matrix multiplies (HMMA / MMA).
//
// Operator taxonomy:
//
// Operators in the e-graph fall into two explicit classes:
//
//   - Placeholder / Intermediate Operators ([PlaceholderOps]): high-level mathematical
//     primitives (matmul, gemv, rmsnorm, rope, silu, gelu, swish, store_kv, load_kv)
//     and intermediate layout/memory nodes (tile_load, tile_store, load_strided,
//     partition_view, cublaslt_gemm, tile_mma, tile_mma_aligned, mmaf_scaled).
//     These represent abstract operations before fusion or lowering.
//     They are priced by [FusedMegakernelCost] (1.5 - 4.0) to model separate memory
//     roundtrips so equality saturation prefers fused implementations. They are
//     not directly emittable by [GenerateCUDA]; attempting codegen on an un-rewritten
//     placeholder returns an error.
//
//   - Terminal Operators ([TerminalOps]): monolithic fused kernels and specialized
//     quantized kernels (fused_swiglu_gemv, fused_swiglu_q8_0, fused_rmsnorm_gemv,
//     fused_rope_store_kv, q8_0_matvec, u2_simd, u2_scalar, q2_k_matvec,
//     iq2_xxs_matvec, add, and their CUDA Tile equivalents).
//     These are lowered directly to compilable CUDA C++ by [GenerateCUDA].
//
// Basic usage:
//
//	eg := egraph.New()
//	x := eg.Add(egraph.NewLeaf("x"))
//	two := eg.Add(egraph.NewLeaf(2))
//	mul := eg.Add(egraph.NewNode("*", x, two))
//	shift := eg.Add(egraph.NewNode("<<", x, eg.Add(egraph.NewLeaf(1))))
//	eg.Union(mul, shift)
//	eg.Rebuild()
//
// Speculative shadow tuning:
//
// [ShadowTuner] speculatively evaluates alternative candidate kernel plans extracted from
// an E-Graph on an isolated CUDA stream using isolated shadow buffers, feeding profile
// observations directly into [PGOTracker]. [MemoryThrottle] gates shadow launches based
// on DRAM bus saturation to prevent tail latency degradation during memory-bandwidth-bound
// decode phases.
//
// When candidate plans prove faster on real workload shapes, [ShadowTuner.PromoteAndApply]
// or [HotSwapNode] applies in-place kernel node updates directly onto instantiated CUDA
// graphs ([GraphNodeUpdater]) without graph re-instantiation overhead.
//
// Graph construction and rewriting run in Go. GPU candidate benchmarking
// additionally uses the CUDA driver and runtime compiler through the CUDA wrappers.
//
// Extracted expressions retain their canonical e-class and introducing rewrite.
// [EmitCUDA] produces CUDA source and line attribution; [Source.ReferenceGraph] supplies
// a CPU reference for the emitted expression.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package egraph
