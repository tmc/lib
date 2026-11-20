// Package verifycmd implements "cudabin verify", re-running the checks named
// in a kernelreceipt/v0 JSON receipt and reporting field-by-field agreement.
//
// A verify that did not re-time the kernels (-static) reports the receipt's
// timing claim as unverified and never states a speedup. A receipt with a
// parity section is verified against its bundle (-blobs, default "blobs"
// next to the receipt) and environment files (-env): -static recomputes
// it, and the correctness claim is then "recomputed". See VERIFY.md in
// package receipt for what each verdict asserts.
package verifycmd
