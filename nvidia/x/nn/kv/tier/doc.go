// Package tier implements a three-tier asynchronous KV-cache offloader across
// GPU VRAM, pinned CPU RAM, and NVMe SSD storage without stalling the decode
// loop.
//
// # Architecture
//
// Blocks move downward through three tiers as VRAM pressure rises and return to
// VRAM asynchronously on demand:
//
//	TierVRAM (GPU HBM/VRAM slots)
//	    -> TierRAM (host RAM slabs, staged via pinned memory on CUDA)
//	    -> TierNVMe (preallocated fixed-size slab file with CRC32C checks)
//
// The decode hot path ([Manager.Alloc], [Manager.Pin], and [Manager.Unpin])
// updates metadata under a short lock and never waits on DMA transfers or NVMe
// I/O. When VRAM occupancy reaches [Config.HighWatermark], background workers
// spill unpinned LRU VRAM blocks down to [Config.LowWatermark] and cascade old
// RAM blocks onto NVMe storage.
//
// # Ownership and Pinned Leases
//
// [Manager.Alloc], [Manager.Pin], and [PrefetchFuture.Wait] return a single-use
// [Pin] lease identifying the block key, physical VRAM slot, and residency
// generation. A block with one or more active pins is never spilled or
// overwritten. Releasing a stale, forged, or already-released pin returns
// [ErrInvalidPin].
//
// # Background Workers and Integrity
//
// Background DMA spills reserve a destination RAM slab, mark the VRAM slot
// in-flight, await [Completion.Wait], publish the block in [TierRAM], and only
// then return the VRAM slot to the free list. On DMA or NVMe errors, the source
// tier remains authoritative and [Stats.SpillErrors] increments.
//
// [NVMeStore] writes fixed-size frames with a 16-byte header containing a
// format magic, a monotonic block generation, and a Castagnoli CRC32C checksum
// over the header and payload. Any bit flip, truncation, or generation mismatch
// on read returns [ErrCorruptBlock] without publishing corrupt data into RAM or
// VRAM.
//
// # Host and Native Qualification
//
// Host tests exercise the state machine, concurrency, latency isolation,
// CRC32C corruption rejection, and fault injection with [MemoryMover] and
// [NVMeStore]. Real GPU transfers through [CUDAMover] use a dedicated
// non-blocking [github.com/tmc/lib/nvidia/x/cuda.Stream], page-locked
// [github.com/tmc/lib/nvidia/x/cuda.HostAllocation] staging slabs, and
// [github.com/tmc/lib/nvidia/x/cuda.Event] completion without synchronizing the
// caller's compute stream; GPU device execution remains
// [github.com/tmc/lib/nvidia/x/cuda.ErrHardwarePending] until qualified with
// KVTIER_NATIVE=1 under gpu-lock.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package tier
