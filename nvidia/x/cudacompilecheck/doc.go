// Package cudacompilecheck gates CUDA translation units on what the
// compiler reports, without a GPU.
//
// [CheckTU] compiles a [TU] for one target with nvcc, then checks every
// function's registers, stack frame, spills and static shared memory, as
// ptxas -v reports them, against a [Budget], and checks that its SASS
// contains the opcodes the budget names. Device code that no kernel in
// the source calls is compiled through a [Probe], a generated entry
// function, so that a check cannot pass by compiling nothing.
//
// Shared memory is also checked against the target, whatever the budget
// allows: an entry's static shared memory must fit the static limit of
// 48 KiB, and its static plus [Budget.DynamicSharedMem] must fit the
// opt-in limit per block ([SharedLimits]). nvcc and ptxas accept a kernel
// over either; its launch is what fails.
//
// Every compiled entry function needs a budget and every budget must name
// a compiled function, so a renamed kernel or a new one fails rather than
// going unchecked. [BudgetOf] gives the budget a function exactly meets,
// for recording a golden.
//
// A [Toolchain] caches compiler output by toolkit, target, flags and
// source. A cache recorded in testdata lets a host with no CUDA toolkit
// check budgets against real compiler output.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia.
package cudacompilecheck
