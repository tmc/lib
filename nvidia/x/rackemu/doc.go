// Package rackemu runs the rack control plane's step fan-out at NVL72
// shape on the host, one cudahostemu GPU per rank.
//
// [Run] models the two hops from the planner to a rank. Hop 1, network to
// tray, is a delay per tray and step that the caller chooses. Hop 2 is the
// tray leader's write of the encoded [stepdesc] header into tray memory
// and every GPU's deadline-bounded read of it, run as kernel source on
// cudahostemu. The [Result] holds each rank's time from the planner's
// write to its acknowledged read, and summarizes it per rank, per tray and
// for the last rank of each step.
//
// With [Config.Abort] set, the planner checks every step's deadline and
// raises an abort word from the [stepdesc] cause table when a rank misses
// it; every rank's wait watches that word. A [Drill] drops a tray, cuts
// the descriptor channel to a tray, or keeps one rank busy past the
// deadline, and the [Result] records how and when each rank stopped.
//
// Every time the package reports is host emulator latency. It bounds the
// protocol and the code, not NIC, NVLink or Grace CPU latency.
package rackemu
