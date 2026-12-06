// Package tilesync models MegaOps-style (arXiv 2611.16248) per-data-tile
// integer-semaphore synchronization with GB10 forward-progress safety.
//
// # Synchronization Model
//
// In this stack, three mechanisms trade off fusion, overlap granularity, and
// forward-progress guarantees:
//
//   - Full fusion (package mega) compiles all stages into one persistent
//     co-resident grid and coordinates stages via epoch-tagged counters
//     (ready.cuh).
//   - Programmatic dependent launch (PDL, mega.CheckEligibility and
//     graph.Graph.AddProgrammaticDependency) overlaps producer epilogues with
//     producer-independent consumer preambles at grid granularity. It is
//     deadlock-free by construction even without runtime overlap, but cannot
//     express sub-grid tile pipelining or Stream-K split reductions.
//   - Tile-semaphore synchronization (this package) attaches an integer
//     semaphore to each intermediate data tile. Producer CTAs increment the
//     semaphores of the data tiles they write, and consumer CTAs spin-wait
//     until the target arrival count for each input tile is reached. This
//     decouples producer and consumer tilings (supporting both 1:1 tiling and
//     Stream-K many-to-1 split reductions) across separate kernels.
//
// # GB10 Forward-Progress Admission Rule
//
// Cross-stream spin-waiting on a shared CUDA context has no forward-progress
// guarantee. On NVIDIA GB10 (48 SMs), consumer CTAs scheduled first can occupy
// all resident SM slots and spin indefinitely while producer CTAs remain queued.
// [CheckAdmission] therefore refuses [ProgressSharedContext] and requires
// either:
//
//   - [ProgressCoResidentGrid]: all producer and consumer CTAs fit
//     simultaneously in one co-resident grid on the device, or
//   - [ProgressDisjointGreenSMs]: producer and consumer streams run on
//     disjoint physical SM partitions from a [graph.Plan].
//
// Every admitted configuration must also specify a positive bounded SpinLimit
// so a misconfigured or starved waiter aborts with [ErrSpinExhausted] instead
// of wedging the GPU.
//
// # Basic Usage
//
//	m, _ := tilesync.NewStreamK(16, 2) // 16 data tiles, 2 producer CTAs per tile
//	g := graph.Granularity{Min: 8, Alignment: 8, Groups: 6, IgnoreCoscheduling: true}
//	plan, _ := graph.ComputePlan("sm_121a", tilesync.DefaultGB10SMs, g, []graph.Spec{
//		{Role: graph.RoleCompute, Fraction: 0.5},
//		{Role: graph.RoleDecode, Fraction: 0.5},
//	})
//	err := tilesync.CheckAdmission(tilesync.Admission{
//		Mode:         tilesync.ProgressDisjointGreenSMs,
//		GreenPlan:    &plan,
//		ProducerRole: graph.RoleCompute,
//		ConsumerRole: graph.RoleDecode,
//		SpinLimit:    tilesync.DefaultSpinLimit,
//	}, m)
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package tilesync
