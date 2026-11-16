// Package peerprobe times the hop latency between two GPUs through
// peer-mapped memory.
//
// One thread on GPU A and one on GPU B play ping-pong. Each GPU owns an
// inbox, a value word and a flag word in its own memory, which the other
// writes through peer access. For round r, counted from 1, A's thread
// reads %globaltimer, stores r as the value and then r as the flag into
// B's inbox (st.relaxed.sys, then st.release.sys), and polls its own
// inbox's flag (ld.acquire.sys) until it reads r. B's thread polls its
// inbox the same way, reads the value, logs it, and sends it back. A
// reads %globaltimer again: the difference is one round trip, two hops
// and two polls. [Summarize] halves the median round trip into an
// estimate of the one-way hop; it is not a one-way measurement.
//
// Both kernels, [PingKernel] and [PongKernel] of [Source], must run at
// once, on two streams of the two devices. A poll gives up after a bounded
// number of tries and writes the round it gave up in, so a launch that does
// not overlap the other fails rather than hangs. [Check] rejects a run in
// which either side gave up or logged a value other than the round's
// number; a run that fails it yields no latency.
//
// %globaltimer is a nanosecond counter whose update interval depends on
// the GPU; a round trip shorter than that interval reads as zero or as one
// interval. The mean over the whole span, [Summary.MeanNs], does not depend
// on it.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package peerprobe
