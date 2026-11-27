// Package layout provides checked physical tile layouts, CuTe layout algebra,
// Tensor Memory Accelerator (TMA) transfer and multicast planning, Blackwell
// Tensor Memory (TMEM) allocation protocols, thread-block-cluster distributed
// shared-memory emitters, per-block shared-memory planning, cooperative block
// primitives, and static/dynamic mbarrier pipeline verification.
//
// A [Layout] represents CuTe's shape:stride mapping from logical coordinates
// to offsets, with [Coalesce], [Composition], [Complement], [LogicalDivide],
// [ZippedDivide], and F2 [XORSwizzle] algebra. [Tile], [Partition], and
// [PlanCopy] describe checked physical tile storage, disjoint launch-grid
// partitions, and host/device layout copies.
//
// [EncodeTiled], [NewMulticastPlan], and [NewUnicastRingPlan] plan TMA bulk
// tensor descriptors and transfers without packing opaque vendor descriptor
// bytes on the host. [Allocator] and [VerifyTrace] model sm_100a TMEM column
// allocation and collective WarpGroup lifecycles. [Check] and [Open] gate
// cluster distributed shared-memory windows against target toolchain and
// hardware evidence, [NewPlan] and [HazardMatrix] plan non-overlapping per-CTA
// shared-memory regions, [Header] embeds cooperative block collectives, and
// [ValidatePTX] and [NewBarrierTracker] verify mbarrier transaction and
// phase-parity protocols in straight-line code. [CheckSync] specializes a
// kernel with branches and loops for a fixed launch and checks that its
// mbarriers are well-synchronized.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package layout
