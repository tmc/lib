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
package cudakv
