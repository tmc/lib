# Application FFN planning

The host-only `ffnPlan` checks a single dense float32 decoder FFN:
RMSNorm, gate/up projections, SwiGLU, down projection, and residual addition.
Matrices are output-major. Input vectors and matrices require exact lengths.
Dimensions and each matrix/scratch byte count must fit int; epsilon must be
finite and positive. The caller supplies a scratch byte budget.

Scratch contains distinct normalized, gate, up, activation, and down-result
regions: 2*hidden + 3*intermediate float32 words. The reference owns this
scratch and a separate hidden-size output until return; inputs are read-only.
Output memory is not counted in the scratch budget. That budget does not bound
weights, process memory, or device memory. Plans describe logical dependencies,
not launch admission, GPU barriers, residency, or cancellation.

Tests compare the reference with the existing CPU RMSNorm/matmul primitives
using asymmetric weights and odd shapes. They refuse invalid dimensions,
byte-size overflow, insufficient budget, invalid epsilon, length mismatch,
zero plans, and inconsistent storage counts. They check detached dependency
metadata, unchanged inputs, and independent outputs.

`ffnPlan` has no CUDA source of its own. `NewFusedDecodeLayerPlan`
(`fused_decode.go`) embeds it to validate the FFN half of the host reference
for the fused decode kernels.

The GPU path has two fused decode schedules, both off by default:

- `-fuse-decode` runs five kernels per layer from `fused_decode.cu`:
  RMSNorm+QKV+RoPE+KV store, attention, output projection+residual,
  RMSNorm+gate/up+SwiGLU, and down projection+residual (`gpu_model.go`).
- `-egraph` runs `nvidia/x/egraph/cudalower` generated kernels; `-egraph-mega`
  launches each generated plan as one persistent megakernel, and
  `-egraph-cross-layer` fuses a layer's post plan with the next layer's
  attention-input plan (`egraph_crosslayer.go`).

`BuildLlamaFullLayerMegakernel` (`egraph_fulllayer.go`) builds one persistent
kernel spanning all stages of one or more layers, but only the AOT bundle
exporter calls it, and nothing outside tests calls the exporter. No command
runs the whole decoder as one launch. No performance result for these paths
is recorded here.
