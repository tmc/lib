// Package equiv proves, with an SMT solver, that a candidate GPU kernel
// computes bit for bit what a reference kernel computes, for every input
// a launch contract allows. Device parity on sampled inputs tests that
// claim; this package proves it, for a restricted class of kernels.
//
// # Class
//
// Elementwise kernels: each element of one output buffer is a fixed
// expression of the input elements at the same index. Bounds guards,
// index arithmetic, vector accesses and grid-stride loops are in the
// class; reductions are not (floating-point reassociation changes
// results), nor are shared memory, atomics, barriers or several outputs.
//
// # Claim
//
// A Contract names In buffers, one Out buffer and the element count n.
// For each kernel, under its Launch, Check proves for a symbolic thread
// (all block and thread indices, all loop iterations, all n):
//
//   - every load lies in an In buffer and every store in the Out buffer,
//     aligned to the access's full width (no out-of-bounds access);
//   - every element of the Out buffer is written (coverage);
//
// and, for a pair of symbolic threads, one per kernel, that whenever both
// store to the same output element they store the same bits. Since no
// thread reads what any thread writes, these imply equal final memory.
// Coverage names the writer of element i (block (i/E) mod grid, loop
// iteration i/(E·grid), every thread of the block tried), so it needs no
// quantifier. When the guess fails, a second query asks whether any
// thread writes i, and a third, quantified over all threads, decides
// coverage; z3 may answer unknown to it. For a launch of tiles larger
// than the block (ElemsPerBlock), block i/T, iteration (i mod T)/E is
// guessed too.
//
// # Write cover
//
// CheckWrites checks one kernel alone: its accesses are in bounds, every
// output element is written, and, for a pair of symbolic writers, two
// distinct writes to one element (by different threads, iterations,
// store instructions or lanes) store the same bits. It also reports,
// without failing on it, whether any element is written twice at all.
//
// # Verdicts
//
// Proved means the solver answered exactly "unsat" for the negated claim
// under the stated semantics. Refuted means it produced a model and a
// concrete run of the kernels (Runner) reproduced the violation from it.
// Anything else is unknown: a timeout, an instruction outside the
// supported set, a counterexample replay did not reproduce. A check that
// the premises are satisfiable guards against vacuous proofs.
//
// # Modeled, not proved
//
//   - Buffers do not overlap, do not wrap the address space, and are
//     aligned as the Launch says (CUDA allocations are 256-byte aligned).
//   - An access must be aligned to its full width, vector lanes included;
//     a misaligned one counts as a violation.
//   - A floating-point operation that produces a NaN writes the NaN
//     0x7fffffff. This is assumed, not verified; NaN payloads are not
//     modeled, so a+b and b+a are equal.
//   - Launches are one-dimensional; generic and global addresses agree.
//   - The front end's semantics of its instruction set (see ptxequiv).
//
// # Trusted base
//
// The front end that translates a kernel into an Effect, the term
// simplifications and SMT-LIB emission in this package, and the solver
// (z3, run as a subprocess) are trusted. The simplifications fold
// constants and order the operands of IEEE add, multiply and fma, which
// commute; z3 alone may time out proving a+b = b+a in binary32. Counterexamples are cross-checked by a concrete interpreter
// written separately from the translator; proofs are not.
//
// Package equiv imports only the standard library.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package equiv
