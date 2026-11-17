// Package mega schedules persistent CUDA megakernels, device-driven step
// loops, programmatic dependent launches (PDL), register redistribution
// protocols, bounded device waits, and step-descriptor replay logs.
//
// [NewProgram], [Schedule], and [PartitionedProgram] bind task graphs to
// persistent CTA workers, per-SM descriptor schedules, and SM-partitioned
// roles ([RoleBackground], work-stealing, locality queues, and multi-layer
// Llama decode task graphs). [GINCollectiveSpec] and
// [PartitionedProgram.GINKernelSource] add NCCL GPU-Initiated Networking (GIN)
// RMA phases (compiled/linked; loopback-emulated; never executed over a network).
// [CheckPipelineRingIKET] and [AnalyzePipelineIKET] verify N-stage circular
// TMA + mbarrier ring traces by step payload.
//
// [NewCPUExecutor] ([CPUExecutor]) executes [Program] and [Schedule] images on
// locked OS threads as a portability falsifier against the sequential
// [CPUReference] oracle. [CheckEligibility] and [CheckStream] validate Hopper
// and Blackwell PDL producer-consumer overlap and stream memory hazards.
// [RegisterSchedule] and [PublishCandidate] check bounded setmaxnreg warpgroup
// register redistribution protocols.
//
// [ReadyHeader] provides ready.cuh epoch-tagged dataflow counters for
// co-resident blocks, and [StepWaitHeader], [WaitGE], and [CheckWaits] provide
// deadline-bounded waits and static unbounded-spin checks backed by cause
// codes from [Descriptor]. [Descriptor], [Header], [LogWriter], and [Replay]
// encode per-step serving descriptors and deterministic replay logs, while
// [NewPlan], [Plan.Measure], and [Plan.Repeatable] measure multi-launch steps
// across direct, readback, CUDA graph, and event-attributed modes.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package mega
