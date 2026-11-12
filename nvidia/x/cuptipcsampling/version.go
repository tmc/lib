package cuptipcsampling

import "github.com/tmc/lib/nvidia/internal/cuptiversion"

// Collection reads native storage whose shape comes from cupti_pcsampling.h, so
// every qualified CUPTI version has a measured witness for that header.
//
// The admitted versions are the PC-sampling rows of the one table in
// internal/cuptiversion. The witness is nvidia/cupti/testdata/pcsamplinglayout:
// for each of the nine CUDA toolkits installed on the GB10 host, whose
// CUPTI_API_VERSION values are 24, 26, 28, 130001, 130101, 130202, 130301,
// 130400 and 130500, the sizeof, alignment and offsetof of every struct in
// that toolkit's cupti_pcsampling.h as its C compiler laid them out. All nine
// records are identical, and tests in nvidia/cupti compare them with the Go
// types. 130200 has no installed toolkit and no record; it stays admitted as
// the version the bindings were once generated from.
//
// A record is a witness for cupti_pcsampling.h and for nothing else. The
// sibling header next door is the counterexample: cupti_profiler_host.h, in the
// same toolkits, takes four distinct sizes over 13.0 through 13.4 and grows at
// two different releases for its two range-profiler structs.
//
// 130400 and 130500 have also been run: TestNativeHotLoopUserPCs passed on
// the GB10 on 2026-11-12 with each of them against libcuda 580.173.02 and
// against the CUDA 13.5 compat libcuda 620.70.06.
//
// Admission is exact. Runtime 130401 retains historical source admission
// with layout 130400; this is not fresh physical qualification.
func qualifiedSamplingVersion(v uint32) bool {
	_, ok := cuptiversion.Admitted(v, cuptiversion.PCSampling)
	return ok
}

// qualifiedQueryVersion reports whether v has a recorded parameter layout for
// the cubin CRC query and the stall-reason inventory. Those read no sampling
// output, so they also admit the CUDA 12 encodings: 24, 26 and 28, reported by
// the 12.6, 12.8 and 12.9 libraries on the GB10 host, whose cupti_pcsampling.h
// gives the same layout record as every CUDA 13 toolkit's.
//
// CUPTI 27 denotes CUDA 12.9 and 28 denotes CUDA 12.9 Update 1.
// Version 27 has no recorded PC-query witness here and is refused.
//
// Collection stays on the CUDA 13 versions even though the header witness
// reaches further back, because no CUDA 12 library here has ever been run
// through the sampling path. Admitting one means measuring a run, not reading
// the header again.
func qualifiedQueryVersion(v uint32) bool {
	_, ok := cuptiversion.Admitted(v, cuptiversion.PCSamplingQuery)
	return ok
}
