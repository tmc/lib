// Package sass parses and analyzes NVIDIA SASS disassemblies, models SM
// occupancy and memory-hierarchy residency, extracts kernel parameter memory
// effects, wait bounds, and cubin contracts, audits PTX/LLVM-to-SASS lowering,
// and checks trace-free bounded SASS equivalence.
//
// # Native Decoding
//
// [Decode], [DecodeFunction], [DecodeCUBIN], [DecodeCUBINWithPressure], and
// [Native] decode 128-bit SM90, SM100/SM103, and SM120/SM121 SASS instruction words
// in pure Go when the numeric ISA tables (isa_sm90.gen.go, isa_sm100.gen.go,
// isa_sm120.gen.go) are present. Public trees and release module archives
// omit those generated files; without them, native decode
// entry points wrap [ErrNoISATables] (which itself wraps
// [github.com/tmc/lib/nvidia/x/cuda.ErrUnsupported]) and callers fall back to
// [Parse] over .sass sidecar listings or [DisassembleCUBIN] using an installed
// nvdisasm binary.
//
// To generate the local ISA tables from a sassgen descriptor cache extracted
// from an installed CUDA nvdisasm binary, run from the nvidia module directory:
//
//	SASSGEN_CACHE=/path/to/sassgen/cache/13.5 go generate -run gensasstables ./x/isa/sass
//
// # Bounded Equivalence
//
// [CompareEquiv], [CompareAll], and [CompareWithWitness] build a shared
// symbolic value graph over two compilations of a kernel (from [Parse] or
// native [DecodeCUBIN]) and compare their branch conditions and memory-effect
// chains by bisimulation. When 128-bit instruction encodings are present on a
// supported target (sm_90/sm_90a, sm_100/sm_100a, sm_120/sm_121a) and local ISA
// tables are generated, [Decode] supplies operand roles and register widths so
// side-effect-free instructions lift to canonical uninterpreted DAG nodes and
// uniform-datapath (UR/UP) address and integer operations unify with vector
// (R/P) ones. Instructions with unmodeled memory, barrier, surface, texture,
// tensor-memory, or control side effects abstain with [Unknown] rather than
// [Equal].
//
// # Kernel Checks
//
// [CheckSharedBounds] follows each shared memory address as a value of
// threadIdx.x and reports accesses proved out of the CTA's window, or
// proved inside it; [CheckBarriers] reports CTA barriers some threads of a
// block reach and others skip, and barriers that wait for more threads
// than a block has. Both report only what they prove and say unknown
// otherwise.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package sass
