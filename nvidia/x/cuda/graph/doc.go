// Package graph builds, captures, instantiates, and replays CUDA execution
// graphs, plans SM-partitioned green contexts, and validates cooperative thread
// and warpgroup execution groups.
//
// # Execution Graphs
//
// Construct a [Graph] explicitly with [New] or by stream capture with [Capture]
// and [CaptureWithMode], instantiate an executable [Exec] with
// [Graph.Instantiate] or [Graph.InstantiateWithOptions], and replay it with
// [Exec.Launch]. Release [Graph], [Exec], and [Node] handles with their
// idempotent [Graph.Close], [Exec.Close], and [Node.Close] methods.
//
// # Green Contexts
//
// [ComputePlan] carves a device's SMs across [Role] specs according to hardware
// split [Granularity], and [Open] or [OpenDomains] materializes green contexts
// and non-blocking streams in [Partitions].
//
// # Execution Groups
//
// [NewGroup] and [NewCollective] model thread, warp, warpgroup, CTA, and
// cluster participation contracts and launch geometry requirements.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
package graph
