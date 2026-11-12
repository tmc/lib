// Package syncprobe measures what it costs threads of one GPU to wait for
// one another: a polling load, a memory fence at each scope, an mbarrier,
// and a hand-off of a buffer from one SM to another with and without a
// fence.
//
// Probe P4 times one primitive at a time, [Ops], in one thread while the
// rest of its SM is idle or has bulk (TMA) copies from global to shared
// memory in flight. Probe P5 times a hand-off of k values between two
// blocks on different SMs under two protocols. In protocol A the producer
// stores the values, fences and sets a flag, and the consumer polls the
// flag and then reads. In protocol B the consumer's buffer starts out
// filled with a pattern that means "empty" and that no producer writes,
// the producer only stores, and the consumer polls each slot until it is
// not empty.
//
// All times are differences of %globaltimer read inside the kernel. Every
// wait counts its polls and gives up at a bound, and the consumer checks
// every value it receives.
//
// The package holds the kernels' source, [P4Source] and [P5Source], and
// the analysis of the samples the device tests write, [Summarize]. The
// device tests skip without a CUDA device. Both probes run inside one GPU:
// they say nothing about hand-offs between GPUs.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch
// releases.
package syncprobe
