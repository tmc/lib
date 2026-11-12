// Package cuptiversion holds the one table of CUPTI versions whose struct
// layouts the nvidia module admits, and maps a runtime CUPTI version to the
// admitted version whose layouts a package should use.
//
// Every package that passes a version-sized struct to CUPTI asks this
// package, naming the [Surface] it uses. No package keeps a version list of
// its own: two lists for one header can disagree, and did.
//
// CUPTI reports CUDA 12 releases as small integers (24 is 12.6, 28 is 12.9)
// and CUDA 13 and later as MMmmpp (130400 is 13.4.0). Within one major
// release CUPTI parameter structs only grow and carry their own size, so a
// runtime accepts the layout of any earlier release in the same major.
// Compatible relies on that: a version that was not qualified exactly uses
// the newest qualified layout at or below it in the same major. A new major,
// or a version older than every qualified one, has no layout.
package cuptiversion

// A Surface is a set of CUPTI API surfaces. Each is one header, or one use of
// a header, whose struct layouts are admitted version by version.
type Surface uint8

const (
	// PCSamplingQuery is the cupti_pcsampling.h parameter structs that read
	// no sampling output: the stall-reason inventory and the cubin CRC.
	PCSamplingQuery Surface = 1 << iota
	// PCSampling is cupti_pcsampling.h collection: configuration, control
	// and the sampling output records.
	PCSampling
	// PMSampling is cupti_pmsampling.h with the cupti_profiler_host.h
	// structs it initializes.
	PMSampling
	// SASSMetrics is cupti_sass_metrics.h.
	SASSMetrics
	// RangeProfiler is cupti_range_profiler.h with cupti_profiler_host.h.
	RangeProfiler
	// Callback is the cupti_callbacks.h callback and resource records.
	Callback
	// Checkpoint is cupti_checkpoint.h.
	Checkpoint
)

const (
	cuda12 = PCSamplingQuery | PMSampling | SASSMetrics | RangeProfiler | Callback | Checkpoint
	all    = cuda12 | PCSampling
)

// table is the admitted versions and, for each, the surfaces admitted at
// it. A row is a claim about struct layout, not a number CUPTI was seen to
// report: each package documents the witness for its surface beside its use,
// and nvidia/cupti/testdata/pcsamplinglayout holds the compiled
// sizeof/offsetof probe behind both PC-sampling surfaces.
//
// 27 was observed only on an L4 host, for the range profiler and callbacks.
// PC-sampling collection has never been run against a CUDA 12 library.
// 130500 has no callback or checkpoint witness of its own; [Compatible]
// gives those the 130400 layout.
var table = []struct {
	version  uint32
	surfaces Surface
}{
	{24, cuda12},
	{26, cuda12},
	{27, RangeProfiler | Callback},
	{28, cuda12},
	{130001, all},
	{130101, all},
	{130200, all},
	{130202, all},
	{130301, all},
	{130400, all},
	{130500, PCSamplingQuery | PCSampling | PMSampling | SASSMetrics | RangeProfiler},
}

// Versions returns the versions admitted for every surface in s, in
// increasing order.
func Versions(s Surface) []uint32 {
	var vs []uint32
	for _, r := range table {
		if r.surfaces&s == s {
			vs = append(vs, r.version)
		}
	}
	return vs
}

// Admitted returns the recorded layout version for runtime version v on
// surface s. It admits no gap and no future release. Runtime 130401 retains
// its historical source admission with layout 130400; that alias is not
// fresh physical qualification.
func Admitted(v uint32, s Surface) (uint32, bool) {
	return admittedLayout(v, Versions(s)...)
}

// Compatible returns the version whose layouts runtime version v should use
// on surface s: v itself when admitted, otherwise the newest admitted
// version below it in the same CUDA major.
func Compatible(v uint32, s Surface) (uint32, bool) {
	return layout(v, Versions(s)...)
}

// layout returns the version in qualified whose layouts v should use,
// and whether there is one. The result equals v when v was qualified.
func layout(v uint32, qualified ...uint32) (uint32, bool) {
	var best uint32
	var ok bool
	for _, q := range qualified {
		if q == v {
			return v, true
		}
		if q < v && major(v) != 0 && major(q) == major(v) && (!ok || q > best) {
			best, ok = q, true
		}
	}
	return best, ok
}

// major returns the CUDA major release of a CUPTI version, or 0 for a
// number neither scheme produces. Versions below 1000 are the CUDA 12
// numbering; MMmmpp starts at CUDA 13.
func major(v uint32) uint32 {
	switch {
	case v < 1000:
		return 12
	case v < 130000:
		return 0
	}
	return v / 10000
}

// admittedLayout returns v's exact entry in qualified, after the 130401
// alias.
func admittedLayout(v uint32, qualified ...uint32) (uint32, bool) {
	if v == 130401 {
		v = 130400
	}
	for _, q := range qualified {
		if q == v {
			return q, true
		}
	}
	return 0, false
}
