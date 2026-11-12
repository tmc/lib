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
// The package does not model membership. The ranks of a [Run] are fixed
// for the whole run: a dropped tray or a late rank stops ranks or the
// group, and no spare takes a lost rank's place, the group never
// shrinks, and no KV cache exists to drop. Failover is
// [github.com/tmc/lib/nvidia/x/nvl72.Coordinator], whose documented
// invariants and trace records cover its own method calls only. No test
// drives a Coordinator from a rackemu drill, so a valid Coordinator trace
// says nothing about the fan-out here, and a drill here says nothing
// about failover.
//
// With [Config.VirtualClock] set, each rank keeps a virtual clock instead
// of reading the host's, so latencies follow from the hop-1 delays and the
// protocol's own steps alone, whatever the host's load. It is how the
// planted-delay test attributes a delay to its tray deterministically.
//
// Every time the package reports is host emulator latency. It bounds the
// protocol and the code, not NIC, NVLink or Grace CPU latency.
package rackemu
