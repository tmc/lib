// Package cudaadmit is the one place a kernel's admission checks run, at
// module load and when a kernel is bound to launch arguments or swapped in.
//
// A [Clause] is one check of a [Subject]: the kernel, its module image when
// known, and its launch arguments when bound. A [Registry] holds the clauses
// every subject must satisfy, such as a SASS wait-loop check, and
// [Registry.Admit] runs them, then any clauses particular to the subject,
// such as a hot-swap contract's alignment and alias clauses. Every
// admission point calls Admit, so a clause registered once applies at load,
// bind and swap alike.
//
// A clause that refuses a subject returns a [*Refusal]. Any other error
// means the clause could not decide, which is not a refusal: callers report
// the two differently.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package cudaadmit
