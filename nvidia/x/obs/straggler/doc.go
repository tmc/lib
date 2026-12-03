// Package straggler detects slow and intermittent GPU stragglers across single
// and multi-node clusters without PyTorch or cgo.
//
// Each GPU runs four independent workloads concurrently—a transformer-like
// step loop with idle gaps ([WorkloadStep]), sustained BF16 matrix
// multiplication ([WorkloadMatmul]), device-to-device memory copy
// ([WorkloadCopy]), and an SM streaming vector-add kernel
// ([WorkloadStream])—recording per-window throughput, duration, clock, power,
// temperature, and throttle telemetry in fixed time windows (default 2s).
//
// [Analyze] evaluates collected [GPURun] samples using modified z-scores
// (0.6745 * (x - median) / MAD) against peer GPUs on the same node, against
// each GPU's own median window (catching intermittent thermal or power-cap
// stragglers), and against the cluster median node (or saved baseline runs
// loaded via [ReadBaselineJSON] for 1–2 node clusters). [Consensus] aggregates
// repeated runs to separate persistent stragglers from one-off noise.
//
// [FormatReport] renders an RMA-ready tabular summary listing flagged GPUs by
// UUID, board serial, and PCI bus ID. [GatherServer] and [SubmitRuns] provide
// lightweight stdlib HTTP result gathering across nodes without torchrun.
//
// Zero values of [Thresholds] and [RunConfig] do not enable default limits;
// start from [DefaultThresholds] and [DefaultRunConfig]. Live GPU execution
// via [NewPuregoBackend] requires Linux with CUDA, cuBLASLt, NVRTC, and NVML
// libraries; on other platforms it returns an error wrapping
// [github.com/tmc/lib/nvidia/x/cuda.ErrUnsupported].
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package straggler
