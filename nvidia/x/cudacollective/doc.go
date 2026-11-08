// Package cudacollective defines collective communication plans, rank
// membership, communicator generations, multi-transport fallback resolution,
// and double-buffered pipelined transfers for distributed CUDA execution.
//
// Communicators are created from a caller-owned Clique, shared by every rank
// and reconstruction of one clique, and an explicit generation. A failure
// refuses that generation and older ones on the Clique; it recovers no native
// resources. Multi-transport fallback resolves along the hierarchy:
//
//	nvlshm (NVLink / NVSwitch P2P / multicast)
//	  -> moonep (RDMA / Eager transport)
//	  -> ncclgin (NCCL 2.31 GPU-Initiated Networking one-sided RMA)
//	  -> nccltest / TCP socket fallback
//
// For the ncclgin tier, [PlanGINCollective] builds a [GINPlan] of one-sided
// [GINStep] RMA operations and communicator requirements, which [GINTransport]
// executes across registered symmetric windows
// (compiled/linked; loopback-emulated; never executed over a network).
// [PlanAdaptiveGINCollective] evaluates per-rail [GINRailHealth] telemetry and
// returns an [AdaptiveGINPlan] that stripes steps across healthy or non-stalled
// degraded rails or resolves a fallback [TransportType] when all GIN rails are
// stalled.
//
// In environments lacking physical devices or libraries, execution fails closed
// with ErrExecutionUnavailable or ErrUnsupportedBackend rather than pretending success.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package cudacollective
