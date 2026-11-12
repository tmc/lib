// Package cudalayer provides experimental CUDA decoder-layer kernels and JIT
// compilation for the llama inference example.
//
// [Compile] uses NVRTC to produce a compiled module for a compute capability.
// Callers load the module and launch its kernels; compilation alone does not
// execute a decoder layer. [ProjectionNormConfig.Validate] checks projection
// shape constraints, and [ProjectionNormConfig.KernelSharedMemoryBytes]
// reports the dynamic shared memory each kernel must be launched with.
//
// [DecoderIKETDAG], [InstrumentDecoderKernelSource], [TraceDecoderLayer], and
// [LaunchDecoderLayerIKET] construct and trace the six-region causal dependency
// DAG (rmsnorm -> qkv -> rope -> attn -> o_proj -> mlp) for a single-rank
// transformer decoder layer using device-emitted payload-keyed IKET ranges
// (recording token_id directly on the device via iket.cuh). On 2026-11-06,
// [LaunchDecoderLayerIKET] was native-qualified on an NVIDIA L4 (sm_89, host
// lib-nccl-2xl4-20261106, driver 580.178.04, CUDA 12.9) over 4 tokens (Dim=128,
// Threads=32), recording 4 ranges per region (total %globaltimer spans:
// rmsnorm=5,120 ns, qkv=188,416 ns, rope=1,027 ns, attn=12,288 ns,
// o_proj=50,176 ns, mlp=163,840 ns), 4 token_done markers, and 0 DAG violations
// across all 5 payload-keyed edges under ScopeBlock, and on an NVIDIA GB10
// (sm_121a, host gpu-host, driver 580.173.02, CUDA 13.4 / nvcc V13.4.59) over 4
// tokens (Dim=128, Threads=32), recording 4 ranges per region (total
// %globaltimer spans: rmsnorm=6,912 ns, qkv=224,192 ns, rope=5,152 ns,
// attn=15,104 ns, o_proj=66,048 ns, mlp=163,008 ns), 4 token_done markers, and
// 0 DAG violations across all 5 payload-keyed edges under ScopeBlock.
//
// [LlamaDecodeConfig], [Llama32_1BConfig], [DecodeMegakernelRunner],
// [LlamaDecodeMegakernelGPU], [LlamaMegakernelIKETDAG], and
// [TraceLlamaDecodeMegakernelHostEmu] implement the persistent multi-CTA
// Llama-3.2-1B decode and M=K+1 speculative verification megakernel with bf16
// ("bf16") and FP8 E4M3FN ("fp8") weight modes, exact HBM roofline accounting,
// float32 greedy token parity, 0-ULP register-tiled M-token projections, and
// five-stage iket.cuh range instrumentation (rmsnorm_qkv -> rope -> attn ->
// o_proj -> mlp). On 2026-11-07, [LlamaDecodeMegakernelGPU] was native-qualified
// on an NVIDIA L4 (sm_89, host lib-nccl-2xl4-20261106, driver 580.178.04, CUDA
// 12.9) and an NVIDIA GB10 (sm_121a, host gpu-host, driver 580.173.02, CUDA 13.4)
// across both "bf16" and "fp8" modes with greedy token parity, 0-ULP M=4 vs M=1
// logit identity, 0 IKET DAG violations, and full 16-layer Llama-3.2-1B-Instruct
// (S=364) M=1 decode achieving 11.843 ms/tok (209.7 GB/s, 80.2% of __ldcs) on L4
// and 8.513 ms/tok in "fp8" (1.919x over "bf16" 16.333 ms/tok) on GB10, and M=4
// speculative verification achieving 4.259 ms/tok effective TPOT (234.8 tok/s,
// 583.2 GB/s effective) on L4 and 4.202 ms/tok in "bf16" (238.0 tok/s, 591.0
// GB/s effective) / 3.684 ms/tok in "fp8" (271.4 tok/s) on GB10.
//
// The API and kernel layout are not yet stable. The package is exercised by a
// CUDA KV-cache proof path, not by the example's production serving backend.
package cudalayer
