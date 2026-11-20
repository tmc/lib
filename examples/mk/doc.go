// Command mk is a model-agnostic megakernel CLI frontend for structural
// topology inspection, block-scaled quantization, Tensor Core / tcgen05 and
// e-graph compilation, speculative verification with hybrid ring and full KV
// caches, continuous-batching serving, and hardware/numerical qualification.
//
// All stages operate on declarative structural descriptors (Topology,
// LayerSpec, MoESpec, QuantSpec, ShardSpec, and DraftSpec) rather than
// hard-coded model families. Topologies can be loaded from native mk JSON,
// inferred automatically from standard model config.json files, or selected
// via built-in structural presets.
//
// # Subcommands
//
//	mk inspect   Inspect topology structure, sharding, and HBM footprint
//	mk quantize  Convert weights into block-scaled MXFP8 (E4M3 + UE8M0) shards
//	mk resolve   Resolve checkpoint dialects into canonical tensor and slice bindings
//	mk ir        Emit canonical model-agnostic subgraph IR records (.mkir JSONL)
//	mk rewrite   Expand e-graph fusion, tiling, and launch geometry candidates (.mkcand JSONL)
//	mk cost      Score and prune candidate kernels analytically across batch buckets
//	mk bench     Compile, verify numerical/state contracts, and time survivors (.mkres JSONL)
//	mk stat      Compare candidate benchmark runs across batch buckets (benchstat table)
//	mk search    Run end-to-end synthetic workload search, verification, promotion, and rollback
//	mk cache     Manage batch-bucketed executable cache and unified paged-FP8 radix KV cache
//	mk plan      Synthesize an execution plan and e-graph schedule
//	mk optimize  Run e-graph equality saturation, beam search, and .egbundle export
//	mk compile   Lower a topology plan into a persistent megakernel artifact
//	mk verify    Verify speculative draft/target acceptance and hybrid KV caches
//	mk run       Execute prefill, decode, and speculative verification over a topology
//	mk infer     Load a sharded checkpoint + tokenizer and run greedy or stochastic speculative inference
//	mk disagg    Simulate disaggregated prefill-to-decode KV/tap handoff over NVLink or RDMA
//	mk trace      Export Perfetto / Chrome Trace and roofline step telemetry
//	mk serve      Run a continuous-batching inference server over a topology
//	mk partition  Run a tri-role (%smid train + serve + raycast) persistent megakernel and dashboard
//	mk qualify    Execute numerical, performance, and hardware qualification gates
//
// # Usage
//
//	mk inspect -preset extended
//	mk inspect -config /path/to/config.json -ep 4 -dtype mxfp8
//	mk quantize -config /path/to/config.json -ep 4 -out /path/to/shards
//	mk plan -preset small -ep 1
//	mk compile -preset small -target sm_100a
//	mk verify -preset small -draft-tokens 3
//	mk serve -preset small -addr 127.0.0.1:8080
//	mk qualify -preset small
//
// # Benchmarking decode
//
// mk infer -device decodes greedily on the device serving step alone. The
// weights load once, straight to the device. A device error fails the
// command; nothing falls back to the host. It writes per-token emission
// times in the llmbench format, for pairing against another engine:
//
//	mk infer -device -model /path/to/checkpoint -config topology.json \
//		-prompt-ids prompt.json -max-tokens 128 -ignore-eos -runs 3 -out run1
//
// -config replaces the checkpoint's config.json with a topology produced
// elsewhere. The device step refuses, naming the field, any topology its
// fixed decoder body cannot run.
//
// A run is unverified (SYNTHETIC_KERNEL) unless -parity-ref names the
// output of the token-ID float32 reference script for this checkpoint:
//
//	mk infer -device -model /path/to/checkpoint -parity-ref ref \
//		-max-tokens 128 -ignore-eos -runs 3 -out run1
//
// The reference's checkpoint digests must match the served directory,
// its prompt is decoded, and the run is NATIVE_VERIFIED only if every
// measured run passes Gate 1's margin rule against its float32 tokens: equal up
// to a first divergence where the float32 top-2 logit margin is below
// 0.1. The verdict is written to parity.json beside llmbench.json, and a
// failed check fails the command.
package main
