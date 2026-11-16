// Package sfuprobe measures the throughput of the special function unit
// (MUFU) against FFMA on one GPU, in operations per SM per clock.
//
// Each kernel runs [Unroll] times chains independent accumulators per loop
// trip through one inline PTX operation: ex2.approx.ftz.f32,
// tanh.approx.f32 (sm_75 and later), rcp.approx.ftz.f32, or fma.rn.f32 as
// the reference. Thread 0 of every block stamps %globaltimer and clock64()
// before and after the loop, between barriers, and records %smid.
// [Analyze] turns the stamps into executed instructions per SM per SM
// clock, which does not depend on the clock the device ran at, and into
// instructions per second over the device.
//
// What is counted is what the machine code executes, not what the PTX
// asks for. [Loop] extracts the timed loop from nvdisasm text, [CountOps]
// counts its opcodes, and [Check] returns how many of the operation's
// expected opcode (MUFU.EX2, MUFU.TANH, MUFU.RCP, FFMA) one trip executes.
// A loop without that opcode is an error, as is a count that is a multiple
// of the PTX count, which cannot tell a split operation from a loop ptxas
// unrolled. A count that differs otherwise is kept: the rate is per
// executed instruction and the loop's whole opcode mix is recorded.
//
// The result is a property of one device. A figure such as a GB300 to B200
// MUFU throughput ratio of 2.0 compares two devices; one run of this probe
// gives one side of it, the MUFU:FFMA ratio of the device it ran on, and
// [Ratio] computes that.
//
// The device test skips without a CUDA device.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch
// releases.
package sfuprobe
