// Package cudaroofline models kernel arithmetic intensity (FLOPs/byte) and
// evaluates a launch against device ceilings.
//
// It calculates whether a GPU kernel launch is memory bandwidth-bound, compute
// throughput-bound, or unconstrained, and generates standard SVG roofline
// visualizations.
//
// # What the ceilings are
//
// A ceiling here is one of two kinds of number and says which: Measured, taken
// from a microbenchmark on the part named in its comment, or Unverified,
// carried from vendor documentation and never measured in this repository. A
// ratio against an unverified ceiling is a hypothesis about the hardware, not a
// reading of it. The architecture table holds only sm_121 and sm_121a, the
// architectures of exactly one listed product, GB10, and repeats that
// product's entry.
//
// An architecture does not name a memory system: an H100 SXM and an H200 are
// both sm_90, and an RTX 4090 and an L4 are both sm_89. [LookupDeviceCeiling]
// therefore keys measured ceilings by product name, as NVML reports it
// ("NVIDIA H200", "NVIDIA L4", "NVIDIA GB10"), and never falls back to the
// architecture table for a product it does not know:
//
//   - NVIDIA L4 (sm_89, 2040 MHz max boost, 72 W board limit): 261.6 GB/s
//     device memory bandwidth (Measured, uint4 __ldcs streaming read over
//     512 MiB; D2D copy is 232.9 GB/s) and 80.08 TFLOPS [BF16Tensor]
//     (Measured, sustained cublasGemmEx 4096^3 over 3.46 s after 4.36 s warmup
//     at 1455->1425 MHz, 71.86->71.84 W under SwPowerCap; 20-iter 26.3 ms boost
//     burst is 104.65-105.85 TFLOPS before the 72 W cap engages), and
//     242.5 TFLOPS [FP8Tensor] (Unverified, the datasheet's dense figure).
//   - NVIDIA GB10 (sm_121, 3003 MHz nvidia-smi clocks.max.sm): 239.6 GB/s device memory
//     bandwidth (best of a 32-geometry sweep over 4 GiB float4 reads; single
//     384x256 geometry uint4 __ldcs 512 MiB median-of-20 is 236.2 GB/s),
//     162.4 GB/s host-page-table bandwidth, and 88.46 TFLOPS [BF16Tensor]
//     (Measured, sustained cublasGemmEx 4096^3 over 2.83 s after 3.55 s warmup
//     at 2528 MHz, 73.17->73.23 W, 0x0).
//   - NVIDIA H200 (sm_90): 2740.48 GB/s device memory bandwidth (Measured)
//     and 1979 TFLOPS [FP8Tensor] (Unverified, the datasheet's dense figure).
//
// GB10 has no FP8 peak: NVIDIA publishes only a sparse FP4 figure for it.
//
// A ceiling is also specific to a Residency, because bandwidth belongs to the
// memory path rather than to the architecture. On GB10 the same kernel reading
// the same bytes attains 239.6 GB/s from device-resident memory and 162.4 GB/s
// when the bytes are read through host page tables, a factor of 1.43. Weights
// mmap'd from a model file take the second path. Dividing by the first is how a
// campaign comes to believe in savings that cannot be collected.
//
// The marking travels with the result. A KernelPoint carries the axis its
// verdict rests on and that axis's provenance, so a consumer holding only the
// point can tell a ratio against a measured ceiling from a ratio against a
// datasheet figure. On GB10 a memory-bound verdict is Measured and a
// compute-bound verdict is Unverified, from the same ceiling.
//
// Efficiency above 1.0 is reported, not clamped: a launch that beats its
// ceiling has refuted the ceiling, and that is the most useful thing this
// package can tell you.
//
// # Ceilings measured on this host
//
// Every table figure above is nominal for the host a model runs on: it is a
// datasheet number or a measurement taken on another unit. A
// [BandwidthRecord] is a streaming-read ceiling measured on this host, with
// its device, driver, commit, date, method and the k-SM sweep it came from;
// github.com/tmc/lib/nvidia/x/cudaroofline/streamread produces one.
// Records live in [BandwidthRecordDir]. [NewHostModel] divides by the
// host's record when one matches the device and residency, and by the
// nominal table value when none does; [Ceiling.MemoryBasis] and
// [KernelPoint.CeilingBasis] say which, as [HostMeasuredCeiling] or
// [NominalCeiling].
//
// # Basic Usage
//
// Evaluate a kernel launch that reads mmap'd weights on a GB10:
//
//	model, err := cudaroofline.NewModel("sm_121", cudaroofline.HostPageTableResident)
//	if err != nil {
//		log.Fatal(err)
//	}
//	point := model.Evaluate("q8_0_matvec", 1048576, 524288, 12000)
//	fmt.Printf("%s: %.2f TFLOPS, %.2f FLOP/B (%s)\n",
//		point.Name, point.AttainedTFLOPS, point.Intensity, point.Classification)
//
// # Benchmark Cold-Buffer Self-Check
//
// Microbenchmarks that time repeated kernel launches over a single layer buffer
// (for example, an 8–33 MiB weight matrix) read from L2 cache (48 MiB on L4,
// 24 MiB on GB10) instead of DRAM, reporting apparent bandwidths 3–4x above the
// physical DRAM ceiling. [ColdRingPlan] sizes a ring of distinct buffers at or
// above [DefaultMinWorkingSetBytes] (512 MiB), and [Model.CheckColdBenchmark]
// validates both that the rotated working set clears the cold floor
// ([ErrWarmBufferReuse]) and that the achieved rate does not exceed the
// hardware ceiling ([ErrAboveCeiling]).
//
// # Visualization
//
// Render an SVG plot of evaluated kernels against the device ceilings:
//
//	err := model.RenderSVG(w, []cudaroofline.KernelPoint{point})
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package cudaroofline
