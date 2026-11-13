// Package devlayout generates the Go and CUDA declarations of structs that
// host and device code share from one layout spec, and checks that the
// two agree.
//
// A spec declares each struct once, with a Go name and a C name for the
// struct and for every field:
//
//	// State is the optimizer state kept in device memory.
//	struct State cudaoptim_state {
//		// Step counts the updates applied.
//		Step step int32
//		LR   lr   float32
//		_    pad  int32
//		Tab  tab  *const float32
//	}
//
// A field line is the Go name, the C name and the type. Types are the Go
// fixed-size integers, float32, float64, arrays [N]T, structs declared
// earlier in the spec by Go name, and device pointers *T or *const T,
// which are [driver.DevicePtr] in Go and T* or const T* in C. A Go name of
// _ declares padding. Comments before a struct or a field become its doc
// comment in both languages.
//
// [Parse] places fields with the C rules for a 64-bit target: every
// scalar and pointer is aligned to its size, an array to its element and a
// struct to its most aligned field. A pointer may name the struct it is in.
// [Spec.GoSource] writes the Go structs with a compile-time assertion of
// every offset, size and alignment, and the CUDA header as a string
// constant; [Spec.Header] writes the header with static
// assertions of each size and alignment. NVRTC has no offsetof, so
// [Spec.VerifyDevice] checks offsets on the device: it compiles the header
// with a kernel that measures every size, alignment and offset, runs it,
// and reports each value that differs from the spec.
//
// The devlayout command (github.com/tmc/lib/nvidia/x/cmd/devlayout) runs
// from go:generate and also writes a test that the generated file is
// current and that the device agrees.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch
// releases.
package devlayout
