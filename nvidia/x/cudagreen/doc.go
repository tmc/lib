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
//     2k+25. Granules of 16 and 24 use all 48 SMs. With IgnoreCoscheduling
//     it makes 48/granule groups. It has no cuDevSmResourceSplit.
//   - Driver 13050 (libcuda 620.70.06, CUDA 13.5's forward-compatible
//     driver, loaded from /usr/local/cuda-13.5/compat) reports a minimum
//     and alignment of 2 and makes 48/granule groups with or without
//     IgnoreCoscheduling. cuDevSmResourceSplit accepts explicit sizes
//     such as 8+40 and 2+2+4+8+32 and refuses 1+47.
//
// Under 13050, and under 13000 with IgnoreCoscheduling, a granule of 2
// gives group i the SMs 2i and 2i+1, and a granule of 2n interleaves the
// pairs: group i holds pairs i, i+24/n, i+48/n and so on (granule 8:
// group 0 holds SMs 0 1 12 13 24 25 36 37).
//
// A CUDA graph captured on a partition's stream stays on the partition's
// SMs when replayed, also for a partition of non-adjacent groups, and so
// does a graph whose kernel nodes each name the partition's context. A
// kernel node that gives only a function follows the context current when
// it is added to the graph, not where it is launched from: added with the
// primary context current, it ran on every SM, whether its function was
// loaded in the partition's context or the primary context, as a launch
// descriptor built outside the partition does. To keep a graph on a
// partition, capture it on the partition's stream or name the partition's
// context in each kernel node.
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
// [OpenDomains] opens partitions from CUDA locality domains: it splits
// the SMs with cuDevSmResourceSplit and DevSmResourceGroupLocalityDomainId,
// so the driver chooses the SMs of each domain, and a [DomainSpec] may
// also take the domain's supplemental SMs. [DomainSMs] asks the driver
// how many SMs each spec would get without creating anything. Domains
// matter on B200-, GB200- and GB300-class parts, which have more than one;
// on a device with one, domain 0 is the whole device. The GB10's system
// driver (13000) has no cuDevSmResourceSplit, so [SupportedDomains]
// refuses it. Locality domains are the driver's division of the device;
// they are not the instruction-cache classes [ClassGroups] takes, which
// the caller measures.
//
// A domain is therefore not a kind of class. Domains enter where the
// driver splits the device, when a partition opens; classes enter where
// measured SM sets are mapped onto groups, and [ClassGroups] stays a
// function of those sets. The two do not nest: driver 13050 on the GB10
// refuses to split a group that cuDevSmResourceSplit returned, by count or
// by group parameters, with CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION. To
// take one class within one domain, intersect instead: map the classes
// onto the device's groups with [GroupSMs] and [ClassGroups], keep the
// groups whose SMs all lie in the SMs a [Partitions.Verify] of an
// [OpenDomains] partition of the whole domain ran on, and open them with
// [OpenGroups]. That SM list is an observation, not the driver's choice,
// so such a partition is local to the domain only as far as Verify shows.
//
// Supplemental SMs, those a domain has beyond
// DevAttrLocalityDomainMultiprocessorCount, are best-effort capacity. A
// partition opened with [DomainSpec].Supplemental holds them, and a kernel
// built on cudamega.LocalityQueueSource tells them apart at run time by
// %locality_domain_supplemental_sm: stable SMs take the domain's
// guaranteed work, supplemental SMs a separate best-effort queue.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch
// releases.
package cudagreen
