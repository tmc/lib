// Package ptxpass analyses and rewrites PTX syntax trees from package
// ptxast.
//
// Access reports the registers an instruction writes and reads; NewDefUse
// collects them per function. NewCFG builds a function's control-flow
// graph and NewLiveness its live registers. A Pass rewrites a module, and
// Run applies passes in order. Two passes are included: DeadRegs deletes
// pure instructions whose results are never read, and TimingProbe adds a
// clock read at function entry and exit that accumulates per-thread
// elapsed time in a global variable the host reads back.
//
// The analyses know the operand roles of arithmetic, logic, conversion,
// comparison, mov, ld and atom. For any other instruction they assume
// every register operand is read and the first may be written, which is
// safe for deletion but imprecise.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package ptxpass
