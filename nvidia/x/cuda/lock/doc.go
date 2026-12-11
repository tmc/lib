// Package lock provides cooperative host-wide and per-device GPU lock leasing
// and host-side device allocation leak tracking.
//
// Process serialization uses the directory-based gpu-lock protocol
// ([Ensure], [Acquire], [WithLock], [Inherited], [Disabled], [Status]),
// supporting per-device scoping ([WithDevices], CUDA_VISIBLE_DEVICES) and
// host-wide exclusive locking ([WithHostExclusive]), releasing leases with
// [Handle.Close]. Host-side allocation ledger tracking ([Tracker],
// [NewTracker]) records device addresses and call stacks to report leaked
// allocations during tests and diagnostics.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package lock
