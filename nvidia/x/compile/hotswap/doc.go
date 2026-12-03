// Package cudahotswap checks and replaces CUDA kernels in a retained service.
//
// Register retains an original kernel. Push compiles and checks the actual PTX
// ABI, runs configured replay and application checks, and publishes a new
// generation with rollback on ordinary application failure. Graph bindings are
// also checked against the candidate's Contract, derived from its PTX, so a
// vectorized candidate is refused before loading over a misaligned sub-slice
// its predecessor accepted, or one that writes a buffer another parameter
// reads without a declared overlap. A graph bound with an Identity accepts
// only kernels declared for that configuration. A Source that declares a
// YieldClause accepts only a kernel that reads its yield flag within the
// declared number of PTX instructions (DeriveYield); ptxas may schedule
// the machine code differently, and no bound is read from SASS. Select and Revert switch
// retained code. SetWatchPaths and Watch push source and tracked header
// changes through the same checks. Subscribe receives bounded report events.
//
// RegisterModule registers one compile unit of several source files and
// several kernel entries as a Module, whose generation is one loaded image.
// Module.Begin acquires one generation for a whole step, a Handle bound once
// resolves to that generation's entry, and Module.Push publishes every entry
// of a checked candidate together or leaves the previous generation serving.
// ModuleCheck runs per-entry replay and a whole-step check before publication.
// Module.SetWatchFiles makes Watch follow every file of the unit.
//
// Use Launch and Wait, or Pin and Release, to keep module ownership through
// actual completion. RegisterGraph and LaunchGraph retain and patch graph
// generations. Raw functions used outside these paths bypass lifetime guards.
// Close must succeed before the caller closes its buffers, graphs and device.
// Cancellation alone never establishes completion or permits native teardown.
//
// Device faults and timeouts poison the service; the owning process decides
// whether to restart. Host controls and compilation do not establish native
// execution, and request wall latency is separate from native CUDA event time.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package hotswap
