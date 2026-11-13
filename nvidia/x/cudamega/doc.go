// Package cudamega schedules finite task graphs and generates CUDA workers.
//
// [NewProgram] binds operations to a validated graph, a target, and the
// caller's measured worker residency. [ProgramSource] emits a persistent
// worker and an ordinary-launch reference for the same tasks. Callers retain
// the worker's buffers until stream completion.
//
// A [Placement] deals a program's tiles to one ordered descriptor list per
// CTA: [Waves] writes the program's own owner ranges as lists, and [PerSM]
// deals tiles round-robin in a chosen order, with claimer queues for
// runtime-sized work. [Schedule.Verify] refuses a schedule that drops or
// duplicates a tile, mis-targets a wait, or deadlocks under co-residency,
// and [Program.ScheduleSource] emits the one worker that walks any schedule
// of a program. That worker has been compiled with NVRTC and never launched;
// schedules have run only on the host, in cudamegacpu.
//
// [PartitionedProgram] is a synthetic scheduling exercise: its regression loss
// and hash-feature tokens test persistent queue and barrier plumbing across
// Train, Serve and Sim SM partitions, not a real language model.
// [PartitionedProgram.TracedKernelSource], [PartitionedProgram.IKETDAG] and
// [LaunchPartitionedProgramIKET] instrument and verify phase spans and step
// markers with In-Kernel Event Tracing (IKET) and region dependency graphs.
// [GINCollectiveSpec] and [PartitionedProgram.GINKernelSource] add in-kernel
// NCCL 2.31 GPU-Initiated Networking (GIN) RMA synchronization phases to the
// traced worker, with one of two backends selected by
// [GINCollectiveSpec.Backend]:
//
//   - [BackendLoopback], the default, calls single-GPU test doubles that
//     store and count signals in local windows. [LaunchPartitionedProgramGIN]
//     compiles it with NVRTC and runs it on one GPU.
//   - [BackendNCCLGin] calls ncclGin_C_init, ncclGinPut (with a signal to
//     the peer rank's window), ncclGinReadSignal, ncclGinWaitSignal and
//     ncclGinFlush. [LaunchPartitionedProgramNCCLGin] links it with
//     libnccl_device.ltoir through [nccldev.Toolchain.CompileAndLink] and
//     launches it with a real device communicator ([GINResources]); it
//     refuses, with an error wrapping
//     [github.com/tmc/lib/nvidia/x/cudaerrors.ErrUnsupported], a
//     communicator without an active GIN backend, and never falls back to
//     the loopback test double.
//
// The GIN phases are
// compiled/linked; loopback-emulated; never executed over a network:
// no machine this package has been tested on has a GIN backend.
// The BackendNCCLGin tests are gated: NCCLDEV_LINK_TEST=1 links the worker
// (NCCLDEV_LINK_ARCHS selects architectures), and NCCLDEV_NATIVE_TEST=1 under
// an inherited GPU lock runs it across two ranks with data checks and a
// no-put control when the communicator has GIN, and otherwise checks the
// refusal and skips; NCCLDEV_REQUIRE_GIN=1 turns that skip into a failure.
//
// [RecommendRoleSplitIKET] and [AutotunePartitionedRoleSplitIKET] rebalance SM
// partitions across roles from captured IKET traces against [RoleSplitTarget].
//
// [RoleSplit.BackgroundSMs] adds [RoleBackground], whose CTAs run a
// [BackgroundTile] beside the three roles: bounded blocks of mma.sync that
// read a yield word once per block and leave when it is set. The work-steal
// helpers from [EmitWorkStealDispatchSource] read the same word before each
// stolen tile. [BackgroundKernelSource] runs the role as a kernel of its
// own. [TileBackground] runs that kernel through a [TileDevice] as a
// github.com/tmc/lib/nvidia/x/corun.Background, and on linux
// OpenGreenTile loads it in a cudagreen partition, refusing a block
// that [LookupBlockTime] has no device measurement of.
// [BackgroundTrafficKernelSource] runs variants of the tile, chosen by
// [BackgroundTile.Traffic], whose blocks also read from L2 or DRAM or only
// sleep, so that a co-run can separate the foreground's slowdown by cause.
//
// For PTX 9.5 (CUDA 13.5+) on sm_100+ and sm_120+ targets,
// [EmitLocalityDomainID], [EmitLocalityDomainSupplementalSM], and
// [LocalityDomainSource] expose the %locality_domain_id and
// %locality_domain_supplemental_sm special registers for locality-aware CTA
// partitioning and work-stealing, and [EmitAsyncProxyBulkWait] emits
// cp.async.bulk.wait_group.sync_restrict::proxy::async N so TMA bulk waits do
// not serialize generic-proxy traffic.
//
// [LocalityQueueSource] uses the register for a persistent scheduler:
// each CTA, or cluster, reads its domain at run time and claims work from
// that domain's queue, then, if allowed, from the others', instead of
// inferring near and far SMs from memory timings. [PlanLocalityQueues]
// builds the queues on the host from the domain of each item's memory,
// and [LocalityQueues.CheckClaims] checks a launch's claims. The claim
// logic is tested under cudahostemu with a fake domain source; reading
// the register needs a B200-, GB200- or GB300-class part, and a driver
// that can load PTX 9.5.
//
// [PrepareCooperativeGrid], [NewLlamaDecodeTaskGraph], [LlamaDecodeSource], and
// [TraceLlamaDecodeHostEmu] lower a multi-layer Llama decode block (RMSNorm,
// QKV projection, split-half RoPE + KV cache append, causal GQA decode
// attention, O projection + residual, FFN RMSNorm, SwiGLU MLP + residual,
// final RMSNorm, and LM-head greedy argmax) for M = 1..4 rows with
// occupancy-bounded cooperative grids, monotonic 64-bit epoch-tagged grid
// barriers requiring zero per-step memset, and optional IKET stage tracing.
// The barriers are [stepwait]'s: each wait is bounded by
// [LlamaDecodeOptions.SyncBudget] and checks the abort word, and an early
// stop is an [AbortError]. Only [TraceLlamaDecodeHostEmu] runs this kernel:
// the package has no GPU launcher for it. A GPU caller must launch the
// source cooperatively (cuLaunchCooperativeKernel, or cuLaunchKernelEx with
// the cooperative attribute) with a grid from [PrepareCooperativeGrid], so
// the driver refuses a grid whose CTAs cannot all be resident.
//
// [InstructionRing] is the host's side of a device-driven step loop: it
// publishes one fixed-size [Instruction] per step into a ring of
// GPU-visible slots, tagged per step and written with a release store, and
// reads each step's [Completion] back. A persistent kernel polls for the
// next step's tag with a bounded wait that checks the abort word and a
// %globaltimer budget, exiting with [stepdesc.AbortDeadline] or the host's cause
// rather than hanging. [StepLoopSource] emits that kernel. It has run only
// on the host: under cudahostemu, where cudamegacpu's tests check it
// against cudamegacpu's StepLoop, and it has not been launched on a GPU.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package cudamega
