// Package lock provides cooperative host-wide GPU lock leasing and host-side
// device allocation leak tracking.
//
// Process serialization uses the directory-based gpu-lock protocol
// ([Acquire], [WithLock], [Inherited], [Status]), releasing leases with
// [Handle.Close]. Host-side allocation ledger tracking ([Tracker],
// [NewTracker]) records device addresses and call stacks to report leaked
// allocations during tests and diagnostics.
package lock
