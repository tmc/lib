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
// Use Launch and Wait, or Pin and Release, to keep module ownership through
// actual completion. RegisterGraph and LaunchGraph retain and patch graph
// generations. Raw functions used outside these paths bypass lifetime guards.
// Close must succeed before the caller closes its buffers, graphs and device.
// Cancellation alone never establishes completion or permits native teardown.
//
// Device faults and timeouts poison the service; the owning process decides
// whether to restart. Host controls and compilation do not establish native
// execution, and request wall latency is separate from native CUDA event time.
package cudahotswap
