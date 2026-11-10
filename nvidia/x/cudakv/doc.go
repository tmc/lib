// Package cudakv provides static and paged key-value caches for autoregressive
// transformer decoding, plus host-side residency and prefix bookkeeping.
//
// [New] allocates float32 K and V buffers for each layer on a CUDA device.
// [Cache.Layer] returns views into those owned buffers; [Cache.Advance] changes
// the token position but does not write tensor data. Finish device operations
// before calling [Cache.Close]. [NewPagedCache] provides a block pool shared by
// sequences; release sequence allocations with [PagedCache.FreeSequence] and
// release the pool with [PagedCache.Close].
//
// # Layout and Ownership
//
// A [Layout] describes one KV buffer: its [Codec], its scale [Granularity],
// and its extents in slots, layers, tokens and heads. [Layout.Check] refuses
// a layout whose codec and scales disagree or whose size overflows an int;
// [Layout.Index] and [Layout.ScaleIndex] give the element and scale index of
// a head, and [Layout.Bytes] the size with scales counted. [Layout.CUDA]
// emits the same constants and index functions for device code. [PagedCache.Layout]
// and [FP8Cache.Layout] describe the buffers those caches allocate, and
// [LatentLayout] gives the c_kv and k_pe buffers of an MLA cache.
//
// [BlockAllocator] owns the blocks of a paged pool. A block held by two
// sequences, or by a sequence and a prefix cache, is read-only:
// [BlockAllocator.Writable] reports false for it, [BlockAllocator.Reserve]
// refuses to hand out a slot in it, and [PagedCache.WriteToken] refuses to
// write it. [BlockAllocator.Share] returns only whole blocks, so a sequence
// started on them never shares the block its owner is still filling.
// [BlockAllocator.Check] verifies these invariants.
//
// [RollingKVCache] tracks sink-token and rolling-window residency without
// allocating GPU storage. Use [RollingKVCache.Slot] to check residency as well
// as obtain the physical slot: an old position may have been overwritten.
// Callers coordinate tensor writes and device completion with position updates.
//
// [SSDOffloader] spills layer data through host memory into process-local files.
// Its files are scratch storage, not crash-durable checkpoints. Call
// [SSDOffloader.Close] to remove files owned by that instance.
//
// # Compaction and Defragmentation
//
// Sequences that allocate and free blocks with different lifetimes fragment
// a paged pool. [Fragmentation] is 1 - LargestContiguousFree/TotalFree.
// [DefragPolicy.ShouldCompact] reports whether a pool needs compaction: the
// index exceeds the threshold ([DefaultDefragThreshold], 0.35), or enough
// blocks are free but no contiguous run fits an allocation. Callers decide
// when to compact; allocation does not trigger it.
//
// [Compactor.Compact] and [PagedCache.Defrag] move active blocks above the
// active count into free low-index slots, highest index first, up to
// [DefragPolicy.MaxBlocksPerPass] blocks per pass. [Compactor.CompactOnStream]
// copies on a stream, waits for the stream, then rewrites the block tables and
// any [RadixTree] attached with [Compactor.WithRadixTree], holding the pool
// and tree locks throughout. [Compactor.CaptureGraph] records the copies as a
// CUDA graph; [CompactionGraph.ApplyToCache] applies the remapping after the
// graph completes. Kernels already launched with the old block tables are
// not redirected: the caller must order compaction after them.
//
// # In-Kernel TMA Block Retargeting (PTX 9.5)
//
// When a paged KV kernel retargets a shared-memory TMA descriptor across block
// addresses via tensormap.replace.tile.global_address, omitting the PTX 9.5
// .alloc_class qualifier resets the descriptor's allocation class to Small
// (PTX ISA 9.5 Section 9.7.10.29). [EmitTMABlockRetarget] emits the replacement
// with [cudatma.AllocSame] to preserve the descriptor's encoded allocation
// class, while [EmitTMABlockRetargetForPool] and
// [PagedCache.EmitTMABlockRetarget] promote a single contiguous K or V buffer
// allocation ([PagedCache.LayerBufferBytes]) exceeding the derived 4 GiB
// (32-bit byte-offset) threshold [LargeAllocationThresholdBytes] to
// [cudatma.AllocLarge].
package cudakv
