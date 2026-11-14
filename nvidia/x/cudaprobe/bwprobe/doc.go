// Package bwprobe measures how a device's memory bandwidth grows with the
// streaming multiprocessors that use it, and how two launches on disjoint
// sets of SMs divide it when they run at once.
//
// The probe's kernels (Source) run for a window of device time, not over
// a fixed amount of work: the first block of a launch, or of either of two
// launches that share a control word, sets a deadline, and every block
// works until it. bw_copy copies 4 KiB chunks of one buffer to another,
// reading and writing through L2 only; bw_fma runs multiply-adds on
// registers. A chunk counts if it began inside the window and ended by the
// deadline, and a launch's rate is its counted chunks over the span from
// the first counted chunk's start to the last one's end, both read from
// %globaltimer on the device. A launch counts only if every block started
// before the window opened, stayed on one SM and counted work, so that a
// pair that counts was running together for the whole window: [Decode]
// checks this, and [Overlap] measures it.
//
// [Plan] lists the arms. Pools of SMs are built from units: a unit is a
// run of whole groups of the driver's split, as few groups as keep the
// units at or under a handful. The DRAM-bound copy, over a working set
// several times the L2 size the driver reports, runs alone on a growing
// number of SMs, chosen two ways: by the grid (one block of [Threads]
// threads per SM) and by a green context of whole units (package
// cudagreen). Then it runs beside a second launch in a green context of
// the other units: the same copy, a copy over a working set well under
// the L2 size, and multiply-adds that touch no memory, the control that
// should not interfere through memory. Then, for every way to divide all
// the units into shares ([Splits]), the DRAM copy runs on each share at
// once. That is n launches on n disjoint pools that together hold every
// unit, and the record keeps their total rate per split. An A/A arm runs
// one alone arm again under another name.
//
// The green contexts are contiguous runs of the groups the driver's split
// returns, as cudagreen.Open combines them. They are not drawn along
// instruction-cache sharing groups or any other measured SM topology. The
// kernels are a few KB of code, so they do not reach a cache shared that
// way. Every block reads %smid, and the record lists the SMs each launch
// ran on. That is how it shows the two launches of a pair were disjoint,
// not by trusting the plan.
//
// The device test runs every arm in each of several fresh processes, in
// mirrored order, and writes one [Sample] per run; [Reduce] turns them
// into the [Record]: rates alone by SM count, and per pair each side's
// rate, its ratio to the same work alone on as many SMs, the sum, and
// the A/A ratio. [DecodeRecord] refuses a record that is incomplete or
// inconsistent.
//
// A Record is one device's measurement. It holds what one device, under
// one driver and one revision of this probe, did; nothing in it carries
// over to another device or to several devices. testdata/gb10.json is
// the record of one NVIDIA GB10 under CUDA driver 13050, measured by this
// package at commit bca232196.
//
// bw_copy's warps sweep the whole buffer, so a block that falls a pass
// behind the others copies chunks they have just brought into L2, and
// its counted bytes are not all DRAM traffic (testdata/gb10-check.json).
// bw_owned (OwnedSource) gives each block a slice of the buffers no other
// block touches and keeps its warps in step, so a counted chunk is never
// one another warp has just copied; [OwnedPlan] lists its arms, with a
// single-pass control whose counted bytes are all new addresses and a
// control over slices that fit in L2, and [Owned] is their record.
//
// bw_shape_wide and bw_shape_narrow (ShapeSource) are bw_stream's reads
// in two block shapes, one body under two launch bounds: one block of
// 1024 threads per SM, and several blocks of 256 threads per SM.
// [ShapePlan] lists them beside bw_stream at each SM count, so that a
// ratio of shapes is taken within each process, and [Shape] is their
// record, judged by [JudgeShape].
//
// bw_wmix (WMixSource) is bw_stream's access with some of its loads
// replaced by stores, a mask choosing which, so that a stream writes a
// set fraction of the bytes it moves and tallies the bytes it read and
// wrote. [WMixPlan] lists it beside bw_stream and bw_owned at each SM
// count, [PredictedOverMeasured] is what read time plus write time
// predicts of it, and [WMix] is the record, judged by [JudgeWMix].
//
// The device test runs only when BWPROBE_OUT names a directory to create,
// and skips without a CUDA device.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch
// releases.
package bwprobe
