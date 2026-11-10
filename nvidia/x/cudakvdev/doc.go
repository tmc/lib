// Package cudakvdev holds the metadata of a KV cache whose pages the GPU
// allocates and frees itself: the layout of the device regions, the device
// functions that operate on them, and host tools to check them.
//
// The metadata is one array of 64-bit words ([Config.Words] long): a header
// of counters, a free bitmap with a reservation count, CLOCK reference bits,
// one state word per page (state, generation and reference count), a key
// per page (the previous page's entry and the page's tokens), an
// open-addressed hash table of full pages, a limbo list of pages freed in
// the current step, a descriptor and a page table per sequence, and a
// journal of allocator events. [Source] returns the CUDA C++ functions that
// operate on it (kvd_admit, kvd_append, kvd_lookup, kvd_finish and
// kvd_end_step). [Region] runs the same algorithm in Go on the same words,
// with sync/atomic in place of device atomics, so it can be tested under
// concurrent interleavings without a GPU.
//
// [Model] is a sequential reference with the same semantics, kept in Go
// values. [Decode] reads a metadata snapshot, [Snapshot.Check] verifies its
// invariants, and [Replay] rebuilds a Model from the journal.
//
// The allocator follows lane 100's Design C: an allocation reserves a page
// from the free count before it claims a bitmap bit, so a claim never fails
// for lack of pages; a page's state word carries a generation that changes
// when the page is freed or evicted, so a stale page-table or hash entry
// cannot take a reference to a reused page; and a freed page goes to limbo
// and returns to the bitmap only at the next step boundary, after every
// reader of the step is done.
//
// A full page is entered in the hash table, keyed by its contents, when its
// sequence moves on to the next page or finishes, and is shared, read-only,
// from then on. [Region.Lookup] finds the pages that hold a prompt's
// longest whole-page prefix and shares them. The hash only picks where to
// probe; a hit is confirmed by comparing the whole key. A shared page whose
// last holder finishes is cached rather than freed, and an allocation that
// finds no free page evicts a cached one by CLOCK, never one cached in the
// current step.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch
// releases.
package cudakvdev
