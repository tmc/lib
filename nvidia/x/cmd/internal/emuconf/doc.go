// Package emuconf measures conformance of host CUDA emulators
// ([github.com/tmc/lib/nvidia/x/nn/hostemu] cudahostemu.h and kernelfuzz's
// detsched.h) against real NVIDIA GB10 (sm_121a) hardware.
//
// Conformance is organized into three families and emitted as a versioned
// table (emuconf/v1) with explicit provenance and epistemic labels
// (MEASURED, TESTED, MODELED, UNTESTED):
//
//  1. Per-instruction bit-exactness across fuzztape-generated and exhaustive
//     operand batches, recorded with host and GPU compile flags.
//  2. Memory-model litmus tests checking bidirectional outcome containment
//     (GPU-observed outcomes subset of emulator-allowed outcomes, plus
//     imprecision in the reverse direction) compared against Lustig et al.
//     (ASPLOS 2019) and PTX ISA §8.
//  3. Whole-kernel differential tests over race-free kernels from the
//     hostemu test suite and fixtures with fuzzed inputs and launch shapes.
//
// Detection power is verified by planting emulator bugs into scratch copies
// of the headers (never editing repository headers). A conformance row counts
// only when its planted emulator bug compiles cleanly and is caught by that
// row's test family.
package emuconf
