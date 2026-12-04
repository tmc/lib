// Package ptxdischarge proves or refutes, with an SMT solver, the
// preconditions that ptxhazard's range pass derives for 32-bit index
// products, under a host contract.
//
// For each kernel entry, the range pass finds every mul.lo or mad.lo of
// 32-bit operands whose result reaches a 64-bit address, and bounds its
// exact value from above by polynomials over the contract's symbols
// (ptxhazard.Site.Uppers). For each site, Check asks the solver whether
// some input the contract allows drives such a bound past the site's
// limit: 2^31-1 when a signed widening carries the product, else 2^32-1.
//
//   - Proved: for one of the bounds the answer is no, the contract alone
//     is satisfiable, and the pass's lower bound on the product is at
//     least the limit's lower end (-2^31 or 0).
//   - Counterexample: the solver gives symbol values that break the
//     tightest bound, and running the range pass again with the contract
//     pinned to those values gives a range whose top exceeds the limit.
//   - Unknown: anything else, including a site the pass leaves Unranged,
//     a solver timeout, a bound broken only at values where the pass's
//     range stays within the limit (a spurious counterexample), and an
//     unsatisfiable contract.
//
// A kernel is index-safe under its contract only when it has at least one
// site, the range pass did not run out of work budget, and every site is
// Proved. A kernel with no sites gets NoSites, which is not a proof.
//
// # Trust base
//
// A Proved verdict rests on:
//
//   - The range pass (package ptxhazard): its model of PTX integer
//     semantics (mov, add, sub, mul, mad, shl, shr, and, or, xor, min,
//     max, selp, neg, div, rem, cvt, setp-guarded branches, special
//     registers and parameter loads; other operations give a value no
//     tighter than its type) and its claim
//     that each Uppers polynomial bounds the exact, unwrapped product. The
//     solver checks the polynomial, not the PTX.
//   - The solver: z3, run as a subprocess through equiv.Z3, on
//     quantifier-free bit-vectors (QF_BV) wide enough that no term wraps.
//     Only an exact "unsat" counts.
//   - The contract: parameter intervals, launch dimensions and product
//     bounds that the host is assumed to establish. A product bound is
//     used only when all its symbols occur in the site's polynomial.
//   - Unranged sites, whose value the pass cannot bound, are never safe:
//     they make the site, and so the kernel, Unknown.
//
// "Index-safe" covers only that class of site: it says nothing about
// 64-bit arithmetic, products the pass does not see reach an address,
// out-of-bounds accesses within the 32-bit range, or any other hazard.
package ptxdischarge
