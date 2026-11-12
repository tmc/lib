// Package prefetchprobe measures whether loading weights ahead of use, and
// L2 eviction hints on the loads, save device time.
//
// The probe's kernel (Source) runs "operations": every block reads its
// slice of a weight region into a shared-memory ring with bulk copies, a
// tile at a time, and sums each tile. One warp of each block is spare.
// Plan lists the arms:
//
//   - a: an operation on a region that is cold, or was just read;
//   - b: the region prefetched to L2 by the spare warp during a preceding
//     operation, memory-bound or compute-bound, by bulk copies to a slot
//     nobody reads, bulk prefetches, per-line prefetches or per-line
//     reads, and the wrong region prefetched;
//   - c: the ring filled one tile ahead instead of on demand;
//   - d: a small region reread after a weight stream has passed, with and
//     without evict_first on the stream and evict_last on the region;
//   - e: the preceding operation's own time with each prefetch beside it;
//   - t: the two operations of b and e together.
//
// Region sizes are multiples of the device's L2 size. Times are
// %globaltimer differences taken inside the kernel by each block and
// averaged over the blocks. Blocks that finish one operation at different
// times start the next at different times and share memory bandwidth
// less, so an operation that follows another is judged by t, not by b.
//
// The device test first tries each instruction in Features in a process of
// its own, then runs each arm in fresh processes and writes one Sample per
// line; Report summarizes them and marks a difference no larger than a
// repeated control's as unresolved. The test runs only when
// PREFETCHPROBE_OUT names a directory to create.
//
// Two more sources serve arm d. SpellSource compiles one spelling of a
// global load (Spellings), so that the test can record the instruction
// each becomes and whether a stream read with it evicts a marked region.
// CodeSource makes a kernel of a chosen number of distinct statements, to
// time its first pass, which fetches the code, after a weight stream.
//
// SMRankSource ranks the device's SMs. Its kernel sr_map runs chains of
// dependent steps (multiply-adds, shared-memory loads, global loads that
// miss L2 and that hit) on one thread per SM, keyed by %smid, and
// TestSMRank writes one SMSample per run, SM and metric. Rank reduces a
// metric to a per-SM table with two stability statistics, each beside
// its value with the SM labels shuffled within every run, and
// SMRank.Groups compares named sets of SMs, such as the SMs the driver
// puts in each green-context group, which the test also records.
package prefetchprobe
