// Package hostguard checks C++ kernel launchers for the host-side guards
// that a kernel's preconditions require.
//
// Some kernel bugs are fixed entirely on the host: the device code is the
// same before and after the fix, and the fix adds a check on a length, a
// scale or a launch extent. PTX analysis cannot tell those builds apart.
// hostguard reads the launcher source instead and reports, for each
// [Clause], whether a guard that discharges the clause's obligation is
// present.
//
// The reader is lexical. It finds named function definitions by matching
// parentheses and braces, records TORCH_CHECK and CHECK_SHAPE conditions,
// calls and simple assignments, and tracks the if/else conditions (and
// early returns) that enclose each one. It does not resolve types, macros
// other than those two, or calls into other functions, so a guard placed
// in a helper the clause does not name is reported as missing.
//
// [FA2] lists clauses for FlashAttention-2's csrc/flash_attn/flash_api.cpp.
package hostguard
