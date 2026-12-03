// Package ptxequiv gives PTX kernels a bit-precise semantics for package
// equiv: Kernel.Effect translates a kernel into the guarded loads and
// stores of one symbolic thread, and Kernel.Run executes one thread on
// concrete values to replay counterexamples.
//
// The semantics is written from the public PTX ISA document. Integers are
// bit vectors of their declared widths; .f32 values are SMT-LIB binary32
// with the instruction's IEEE rounding mode and .ftz flushing. Supported:
// ld.param, ld/st.global (scalar, .v2, .v4; cache qualifiers ignored),
// mov, cvta.to.global, add, sub, mul.lo/.hi/.wide, mad.lo/.wide, and, or,
// xor, not, neg, min, max, shl, shr, setp (no combining), selp, integer
// cvt, cvt.rn.f32 from integers, and f32 add, sub, mul, fma, div, sqrt,
// rcp (IEEE-rounded forms), neg and abs. Anything else makes the kernel's
// verdict unknown.
//
// The proof is about the PTX. ptxas lowers it to SASS and is not part of
// the proof. In particular add, sub and mul without a rounding modifier
// may be contracted into fma by ptxas (PTX ISA, add.f32 and mul.f32), so
// a kernel with both such a mul and such an add or sub gets an unknown
// verdict. That rule and the full-width alignment rule for vector
// accesses are recalled from the ISA document; the in-tree extract
// (package ptx) does not include them.
//
// # Loops
//
// A kernel may have one loop: a backward conditional branch whose body has
// no other branch. Every register the body reads before writing must be an
// induction variable, r += s with s loop-invariant, and the loop must
// continue while one of them is below (or not above) an invariant bound.
// Iteration k then has r = r0 + k·s in closed form, and runs exactly when
// the continuation test, evaluated on unbounded integers, held for
// iteration k-1. Three obligations, proved with the rest, make that exact:
// the step is positive; the loop runs fewer than 2^33 iterations; and in
// every iteration that runs, the machine test agrees with the unbounded
// one, so the index never wraps. A 32-bit grid-stride index near 2^31
// fails the last one, and the replay shows the out-of-bounds access.
//
// Stores must be in the loop, and the kernel must not access memory after
// it. With a fixed grid the queries are linear; with a symbolic grid size
// the products are not and the solver usually times out.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package ptxequiv
