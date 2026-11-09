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

### Clock-qualified holdout promotion

`SelectMeasuredWithHoldout` accepts historical duration-only holdout evidence,
whose `ABBASummary.ClocksChecked` remains false. Neither `Pass` on such a
summary nor enabling run-level telemetry establishes clock qualification for
those historical arms.

A non-nil `HoldoutGateConfig.Telemetry` requests fresh measurements. Supply the
measured GPU's `nvtelemetry.Monitor` and a `RunArm` callback that executes and
synchronizes the baseline or candidate and returns TPOT. The gate executes
A1/B1/B2/A2 for each existing holdout block and obtains each `Monitor.Window`
from monitor timestamps immediately around that arm. It does not attach new
telemetry to old durations. Missing monitors, callbacks, or windows, trial
errors, and clock-gate failures reject promotion.

This is an integration seam, not a production qualification result. No in-tree
production caller currently sets `HoldoutGateConfig.Telemetry`; its callers
that supply fresh telemetry are tests. `RunArm` receives only the arm choice,
and the gate does not bind the code executed by that callback to
`ExpectedCandidateDigest`. Connecting a production arm runner and binding its
executable/source identity to that digest remain follow-ups. A passing fixture
or an independently enabled monitor does not close either gap.

Each arm must last long enough to obtain at least five total samples and five
clock readings. Effective coverage must reach 80%: the monitor's time coverage
(the fraction of the arm covered by retained sample periods) multiplied by the
fraction of retained samples with an SM clock reading. Sparse or overwritten
sample histories cannot qualify just because their remaining means agree. `nvtelemetry.Stable` rejects nonpositive/nonfinite clocks,
unavailable or active clock-event reasons, and observed min/max SM clock
spread exceeding 2%. Any nonzero clock-event mask refuses qualification,
including power-cap, thermal/hardware slowdown, idle, application-clock-setting,
and unknown bits. This conservative policy has no exemption for equally
power-capped arms. The refusal names the reason bits or reports the sample and
coverage floors. The receipt records `ClocksChecked` and `ClockDrift`;
clock qualification requires `ClocksChecked=true` and a passing summary.
