// Package cudagreen plans and creates CUDA green contexts that partition a
// GPU's streaming multiprocessors among workloads.
//
// A green context (CUDA 12.4 and later) owns a set of SMs; kernels launched
// on its streams run only on those SMs. Partitioning keeps a long-running
// kernel, such as a persistent prefill megakernel, from delaying a
// latency-sensitive one, such as a decode step, until its CTAs drain.
//
// [ComputePlan] carves a device into one [Partition] per [Spec], sized by
// target fraction and minimum, rounded to the split [Granularity] and to the
// role's cluster size. [VerifyPlan] checks a plan's invariants: disjoint
// masks, mask population equal to the assigned count, alignment and
// minimums. Both are pure Go and run anywhere.
//
// [Open] creates the green contexts for a plan through the driver bindings
// in [github.com/tmc/lib/nvidia/driver]: it splits the device's SM resource
// into granule-sized groups with cuDevSmResourceSplitByCount, combines each
// partition's groups into one descriptor with cuDevResourceGenerateDesc,
// and creates a green context and a non-blocking stream for each. The
// driver may make fewer groups than the SM count allows (4 groups of 8 on
// the 48-SM GB10 with driver 13000); [DeviceSplit] asks it how many, and a plan computed with
// that limit fits. The
// driver does not report which physical SMs a group holds, so a
// [Partition]'s [Mask] numbers SMs logically, in plan order; it proves the
// plan is disjoint, not that particular physical SMs were chosen.
//
// [VerifyGreenContextSMIsolation] and [CheckGreenIsolation] check decoded
// [github.com/tmc/lib/nvidia/x/cudaprofile.Trace] ring captures from kernels
// instrumented with cudaprofile.cuh. Because each recorded event captures the
// hardware %smid on which its warp ran, [VerifyGreenContextSMIsolation]
// verifies that partitions observed disjoint physical SM sets, and
// [CheckGreenIsolation] verifies that every event stayed within its
// partition's allowed [Mask] or SM list.
//
// That a green context was created, and reports its SM count, does not
// show that work launched on it stays on those SMs: a CUDA graph kernel
// node given a 32-SM green context has been seen to run on every SM of the
// device (arXiv 2611.08720). [Partitions.Verify] checks from the device.
// It launches [SMProbePTX], whose blocks spin long enough to be resident
// together and record %smid, on a partition's stream, and
// [CheckSMSpread] fails with [ErrPartitionEscaped] if they ran on more
// SMs than the partition holds. [SMProbe] runs the same probe in any
// context or graph.
//
// The native tests, gated on CUDA_GREEN_NATIVE=1 and an inherited GPU
// lock, create the green contexts on device 0 and log the launch latency of
// a small kernel beside a long one with and without them. The latencies are
// logged, not asserted.
//
// On a GB10 (DGX Spark, 48 SMs, driver 13000) on 2026-10-27, the driver made
// 4 groups of 8 SMs with default flags and 6 with IgnoreCoscheduling. With a
// 100 ms spin kernel filling the device's thread slots, 200 sequential
// launches of a small kernel measured, by CUDA events:
//
//	                               p50        p99        max
//	green, 24 + 8 SMs              0.0031 ms  0.0091 ms  0.0424 ms
//	shared primary context, 48 SMs 0.0028 ms  0.0076 ms  94.7842 ms
//
// In the shared run one launch waited about 95 ms for the spin kernel; in
// the green run none did. The maximum improved; p99 did not, since a
// single stalled launch in 200 lies above the 99th percentile.
//
// The split depends on the driver, not only the device. On the same GB10
// on 2026-11-12, by [SMProbe]:
//
//   - Driver 13000 (libcuda 580.173.02, the system driver) reports a
//     minimum partition and alignment of 8. With default flags it makes 4
//     groups of 8 whatever granule from 2 to 8 is asked, leaving 16 SMs
//     out; group k holds SMs 2k, 2k+1, 2k+8, 2k+9, 2k+16, 2k+17, 2k+24 and
//     2k+25. With IgnoreCoscheduling it makes 48/granule groups; of 2,
//     group i holds SMs 2i and 2i+1.
//   - Driver 13050 (libcuda 620.70.06, CUDA 13.5's forward-compatible
//     driver, loaded from /usr/local/cuda-13.5/compat) reports a minimum
//     and alignment of 2 and makes 24 groups of 2, group i holding SMs 2i
//     and 2i+1, with or without IgnoreCoscheduling.
//
// [Open] gives each partition a contiguous run of groups. [OpenGroups]
// opens partitions from any disjoint sets of groups, which the driver
// accepts, and [GroupSMs] reports the SMs of each group. [ClassGroups]
// maps classes of SMs that the caller measured, such as the SMs that share
// an instruction cache, to the sets of groups that cover them. On the
// GB10 four classes of 12 SMs, s with equal (s>>1)&3, share
// instruction-cache capacity. Under driver 13050 a contiguous split puts
// SMs of every class in each partition, while the groups i with equal i%4
// make one class each. Under 13000's default flags each group of 8 lies in
// one class, so [Open]'s partitions take whole groups of a class, 8 of its
// 12 SMs.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch
// releases.
package cudagreen
