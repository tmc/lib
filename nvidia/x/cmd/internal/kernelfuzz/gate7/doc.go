// Package gate7 validates launch evidence from separate native Route A and
// NVBit passes of one serialized numerical fixture. The 2026-11-30 Gate 7
// ruling approved two fresh processes, one tool per process, with a joint
// verdict computed offline from their receipts and the pinned launch plan.
//
// Co-attachment failed in both observed orders. With NVBit first, the
// Sanitizer API subscription and launch callback enable returned success but
// the callbacks did not fire. With Route A first, NVBit failed with
// CUDA_ERROR_ALREADY_ACQUIRED before a CUDA context was available. The first
// outcome corrects the earlier expectation of a returned subscription error.
// The specific pair's exclusivity is observed, not documented, and the
// shared resource is unidentified. See the historical order report at
// /Users/tmc/tmp/lib/20261130-kernelfuzz-order/REPORT.md and the broader
// interoperability caveat in the [Compute Sanitizer release notes].
//
// With NVBITCOV_FLUSH_PER_LAUNCH=1, read the cumulative snapshot after each
// synchronous fixture launch and before issuing another. Require different
// basic block coverage for A and B and a matching A replay in A/B/A. The reset
// model checks whether a carryover edge could alias the reset entry edge
// under the fixture's stable two-warp traces.
//
// [Compute Sanitizer release notes]: https://docs.nvidia.com/compute-sanitizer/ReleaseNotes/index.html#known-limitations
package gate7
