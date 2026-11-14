# nvidia/x packages and this example

A record of which packages in `nvidia/x` this example uses, and why the rest
are not used. Checked 2026-11-06 against 6025b4208; a package that changes may
deserve a different answer.

The Where column names the API a tracked file actually calls, not what the
package offers: an import establishes a dependency, never a feature.

Nothing below has been executed on a GPU. Adoption here means the code is
written, typechecked for linux, and unit-tested where the logic is
platform-neutral. It does not mean it has run.

Rows marked *gated* are off unless their environment variable is set, leave
the default path unchanged, and carry an UNQUALIFIED header in the file that
adds them. They were written on 2026-09-10 after the user chose
implemented-but-unqualified over not-implemented for every deferred package;
the measurement each one needs is unchanged and still unmade.

## Used

| Package | Where |
| --- | --- |
| cuda, cudalaunch, cudamem | the CUDA engine and every kernel launch |
| nvrtcx | `CompileGPUModulesAs` compiles `forward.cu` at run time |
| cudaattn | `Compile` and `DefaultConfig`: the dense `CausalFlashAttentionDecode` kernel, and `CausalFlashAttentionDecodeDevicePos` for the CUDA-graph decode step (`cudagraph_cuda.go`). `CompilePaged` and `PagedSharedMemoryBytes`: the paged kernels, reached from the single-stream decode, the batched prefill and the serving decode when the engine is compiled with `LLAMA_INFER_PAGED_KV=1` (`paged_kv_cuda.go`, UNQUALIFIED, off by default). |
| cudakv | `NewTracked`: the dense per-sequence and single-stream KV caches. `NewPagedCacheTracked`, `AllocSequence`, `AppendToken`, `BlockTable`, `Page`, `FreeSequence`: the block pool behind `LLAMA_INFER_PAGED_KV=1` (`paged_kv_cuda.go`, `paged_kv_step_cuda.go`, UNQUALIFIED). `AllocSequenceWithPrefix`, `Retain`, `Release`, `NumFreeBlocks` and `RadixTree` (`Acquire`, `Release`, `Insert`, `Evict`): the serving prefix cache behind `LLAMA_INFER_PAGED_PREFIX=1` on a paged engine (`prefix_cache_paged.go`, host-tested against a fake pool; `serving_backend_linux.go`, UNQUALIFIED). `NewFP8Tracked` and `FP8Cache.Layer`: the E4M3 caches behind `LLAMA_INFER_FP8_KV=1` (`fp8_kv_cuda.go`, UNQUALIFIED); the store and dequantize kernels are the example's, since the cudaattn decode kernels it launches read only float32, so this saves cache memory and costs bandwidth. |
| safetensors | `OpenSharded`: checkpoint loading (`model_ref.go`, `retained_model.go`, `retained_weights.go`) |
| cudasample | sampling |
| perfetto, cudatrace | `-cuda-trace`: host submission and device-interval tracks |
| nvtx | `ScopedRange` in the inferbench path, not in `-cuda-trace` |
| cudacapture | `gpuprof` reads cudaprof captures and qualifies them |
| cudaptx, cudasass | `-kernel-report`: what NVRTC produced for the forward kernels |
| cudatest | the hardware-test gate |
| cudagraph | *gated* `LLAMA_INFER_CUDA_GRAPH=1`: `Capture`, `Instantiate`, `Exec.Update`, `Exec.Launch` replay the single-stream decode step (`cudagraph_cuda.go`) |
| mxfp4 | *gated* `LLAMA_INFER_MXFP4=1`: `QuantizeMatrix` at load, `Engine.LinearGEMVOn` for the seven per-layer projections and the LM head of the single-stream decode (`mxfp4_cuda.go`). The full-precision copies stay resident; this is not a memory saving. |
| cudalayer | *gated* `LLAMA_INFER_CUDALAYER=1`: `Compile`, `ProjectionNormConfig.SharedMemoryBytes`, and the `RMSNormQKV`, `ProjectionResidualRMSNorm`, `GateUpSiLU`, `DownResidual` kernels for the per-layer projections of batched decode (`cudalayer_cuda.go`); attention stays on the per-row path. F32 weights without QKV bias only; other layers fall back per layer. Not necessarily faster: one block per token with a plain inner loop, against warp-reduced GEMVs and cublasLt. |

## Not used, with the reason

**cublasltx** — deliberate, and a regression if adopted as it stands.
`cudaMatrixProjection` precomputes a per-batch plan once, including the
`MatmulAlgoGetHeuristic` call. `cublasltx.Engine.MatMul` rebuilds the
descriptor, three layouts, and the preference, and re-runs the heuristic on
every call. Adopting it would move that work into the per-token path. It would
become the better choice if the engine grew a persistent plan.

**cudaquant** — its Q4_0/Q8_0 decoders (`DequantizeQ4_0`, `DequantizeQ8_0`)
run on the host; its device kernels quantize activations (RMSNorm to Q8_1,
FP8 activation blocks), which this float32 path neither produces nor consumes.
A Q4_0 checkpoint would be dequantized to float32 at load and uploaded as
such, which is a loader feature this example does not have. mxfp4 has a device kernel and is adopted above,
gated, without the accuracy control its own doc says adoption requires.

**cudasanitizer** — runs a program under compute-sanitizer. Belongs in a test
harness on a CUDA host, and would report nothing here.

**cuptiactivity, cuptirange, cuptipcsampling** — in-process CUPTI collection.
This example gets its GPU telemetry from cudaprof captures instead, which is
one collector rather than two competing for the same CUPTI subscriber slot.

**cudasass, from the capture side** — measured, not assumed. A cudaprof
capture can carry the CUBIN, PTX, SASS, and source for the kernels it observed,
and `cudacapture.LoadCode` parses them, so `gpuprof` could report a register
floor per kernel instead of leaving `HardwareReplayData.PeakGPRs` at zero. All
three retained captures checked on 2026-09-10 (`serving-20260910b/sglang`,
`serving-20260910b/sglang-perkind`, `20260909-native-cuda13-final`) record every
code role as explicitly unavailable, so nothing available here could exercise
that path. Not written: an unexercisable path is worse than a documented zero.
The compile-side use of cudasass in `-kernel-report` stands, since it
disassembles the cubin NVRTC produced.

**cudaobjdump** — inspects cubins in host binaries. The kernels here are
compiled at run time by NVRTC, so the cubin is in memory and `cudasass`
disassembles it directly; there is no host binary to dump.

**nvfatbinx, nvjitlinkx, nvvmx** — multi-image fatbinaries, device linking, and
NVVM IR. All are for a build pipeline with separately compiled device code.
This example compiles one translation unit for the device it is running on.

**nvlshm, moonep** — cross-process NVLink shared buffers and expert-parallel
MoE communication. This example is single-process and dense.

**cudasafetensors** — copies safetensors tensors to device memory. The CUDA
engine uploads weights through its own retained-weight path
(`gpu_weights_cuda.go`, `retained_upload_cuda.go`).

**egraph** — term rewriting for kernel fusion over its own expression IR. The
CUDA path launches the hand-written kernels in `forward.cu` and builds no such
IR. The modelir record behind `LLAMA_INFER_MODELIR=1` (`modelir_arch.go`) is
an architecture check, not a lowering input, and no package in the nvidia
module imports `github.com/tmc/modelir`. The Metal path's `fuse_egraph`
planning uses `apple/x/metal/egraph`, not this package.
