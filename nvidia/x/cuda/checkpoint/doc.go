// Package checkpoint coordinates NVIDIA CUDA process checkpointing and
// restoration using the CUDA Driver Process Checkpoint API.
//
// Checkpointing a CUDA process separates GPU state management from CPU
// process-tree capture (such as CRIU). [Coordinator] drives the driver
// lifecycle — optionally quiescing in-process instrumentation via [Quiescer]
// (for example over a Unix domain socket with [SocketQuiescer]), locking CUDA
// API calls, checkpointing GPU memory into host memory, invoking a
// caller-supplied dump hook while the process is quiescent, and later restoring
// GPU memory (optionally remapping GPU UUIDs), unlocking execution, and
// resuming instrumentation — with deterministic rollback if an intermediate
// step fails.
//
// Two facts are kept apart throughout:
//
// The first is static compatibility between a checkpoint [Manifest] and a
// candidate restore host ([CheckCompatibility]). Returning Compatible: true is
// permission to attempt a restore, never evidence that a real GPU will restore
// the process cleanly.
//
// The second is whether a real NVIDIA driver and GPU execute the checkpoint
// lifecycle on a target. [Client] delegates lazily to the generated purego
// bindings in [github.com/tmc/lib/nvidia/driver] using pointer arguments only.
// When a loaded driver does not support the checkpoint API, operations wrap
// [github.com/tmc/lib/nvidia/x/cuda.ErrUnsupported]. When no driver or device
// has been examined, [ProbeSupport] wraps
// [github.com/tmc/lib/nvidia/x/cuda.ErrHardwarePending].
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package checkpoint
