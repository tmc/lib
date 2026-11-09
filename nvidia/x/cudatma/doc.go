// Package cudatma describes checked tensor-map transfers and device-local
// multicast participation. EncodeTiled delegates opaque descriptor creation to
// the CUDA Driver API; it never packs vendor descriptor bytes.
//
// NewMulticastPlan emits real rank-one through rank-five tiled multicast loads
// for sm_100a, including FP16, BF16 and FP32 byte-preserving consumers. It
// admits unswizzled boxes and noninterleaved full-width 32-, 64- and 128-byte
// swizzles. Interleaved and narrow swizzled physical storage remain pending an
// authoritative byte-span/index contract and are explicitly refused. SM121a
// multicast is refused because the pinned upstream implementation excludes it.
//
// One-shot transaction bytes must fit the PTX mbarrier tx-count limit of
// 2^20-1 independently of instruction width and shared-resource admission.
// Unicast single-CTA persistent ring staging (cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes)
// is planned separately from cluster multicast so targets such as sm_121a that
// refuse cluster multicast can still stage multi-dimensional tiles through
// hardware TMA descriptors and mbarrier byte-count completion.
//
// For PTX 9.5 (CUDA 13.5+), [EmitReplaceGlobalAddress] and
// [EmitReplaceGlobalAddressGlobal] emit tensormap.replace.tile.global_address
// with an explicit [AllocClass] qualifier ([AllocSmall], [AllocLarge], or
// [AllocSame]) so in-kernel descriptor retargeting does not silently reset the
// tensor allocation class to Small (PTX ISA 9.5 Section 9.7.10.29; the 4 GiB
// Small/Large boundary is a derived 32-bit byte-offset threshold).
// [EmitQueryAllocClassLarge] queries the descriptor's allocation class,
// [EmitWaitGroupAsyncProxy] emits cp.async.bulk.wait_group restricted to the
// async proxy (PTX ISA 9.5 Section 9.7.10.28.6.2), and [EmitPrefetchTile2DL2]
// emits 2D L2 tile prefetches with an .L2::cache_hint eviction policy hint.
//
// [TMATileSpec] emits tiled cp.async.bulk.tensor loads (optionally cluster
// multicast) and bulk-group stores at ranks one through five, and
// [BulkWaitGroup] emits the cp.async.bulk.wait_group (or .read) that retires
// them.
//
// [TMAReduceSpec] emits cp.reduce.async.bulk.tensor reduce stores (add, min,
// max, inc, dec, and, or, xor) at ranks one through five, refusing element
// types the PTX reduction table does not define for the operation.
//
// Source emission and host controls do not establish compiler or native
// qualification. Launches require actual device cluster/shared-resource
// admission. Tensor-map, allocation and output ownership lasts through physical
// stream completion and all selected destination reads plus the final cluster
// rendezvous. DescriptorSlot and Multicast completion are opt-in host models;
// caller-supplied completion is not evidence of device consumption.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package cudatma
