// Package sass parses and analyzes NVIDIA SASS disassemblies, models SM
// occupancy and memory-hierarchy residency, extracts kernel parameter memory
// effects, wait bounds, and cubin contracts, audits PTX/LLVM-to-SASS lowering,
// and checks trace-free bounded SASS equivalence.
//
// # Bounded Equivalence
//
// [CompareEquiv], [CompareAll], and [CompareWithWitness] build a shared
// symbolic value graph over two compilations of a kernel (from [Parse] or
// native [DecodeCUBIN]) and compare their branch conditions and memory-effect
// chains by bisimulation. When 128-bit instruction encodings are present on a
// supported target (sm_90/sm_90a, sm_100/sm_100a, sm_120/sm_121a), [Decode]
// supplies operand roles and register widths so side-effect-free instructions
// lift to canonical uninterpreted DAG nodes and uniform-datapath (UR/UP)
// address and integer operations unify with vector (R/P) ones. Instructions
// with unmodeled memory, barrier, surface, texture, tensor-memory, or control
// side effects abstain with [Unknown] rather than [Equal].
package sass
