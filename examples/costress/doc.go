// Costress generates controlled host CPU, cache, TLB, and memory-bandwidth
// interference for colocated LLM serving experiments.
//
// Usage:
//
//	costress -arm cpu -cores 4-7 -duration 30s
//	costress -arm tlb -cores 4-7 -ready-file /path/to/ready.json
//
// Five arms are supported:
//
//   - idle: starts workers, pins them if requested, writes the readiness
//     record, and sleeps until signalled or -duration elapses. Used as the
//     null-arm control to verify the harness itself does not perturb serving.
//   - cpu: cache-resident arithmetic spin, one OS thread per selected core,
//     adding no DRAM traffic.
//   - llc: dependent pointer chase over a working set sized to 2x the last-level
//     cache (64-byte stride, single random cycle), defeating hardware prefetchers.
//   - tlb: repeated anonymous mmap, page touch, and munmap across threads to
//     force kernel TLB shootdowns.
//   - membw: sequential streaming reads and writes over a DRAM-resident buffer.
//     On unified-memory hosts such as GB10 where CPU and GPU share LPDDR5x,
//     membw measures memory contention rather than CPU-path dependence and
//     must be reported separately from CPU-interference arms.
//
// On Linux, each worker locks its OS thread and pins itself to its assigned
// core via sched_setaffinity. On systems without thread-affinity pinning,
// costress records pinned=false and the reason in both its readiness record
// and its exit JSON summary on standard output.
package main
