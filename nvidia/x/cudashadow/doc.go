// Package cudashadow provides an observation-only evaluation and deterministic
// replay framework for GPU driver and runtime policies.
//
// It evaluates proposed gpu_ext and bpftime policies—such as Unified Virtual
// Memory (UVM) eviction, page prefetch, channel scheduling, and PTX
// instrumentation—without executing any physical state mutations, kernel
// rewrites, or driver modifications.
//
// Proposed decisions are captured in bounded, serializable snapshots tracking
// complete input provenance, policy configuration, proposed decisions with
// rationale, and subsequently observed baseline outcomes. Stale and unsupported
// inputs are explicitly distinguished from valid observations.
package cudashadow
