// Package mxfp8gemm defines the grouped MXFP8 matrix product of a
// mixture-of-experts layer: each group of rows of x, the tokens routed to
// one expert, is multiplied by that expert's weights.
//
// # Semantics
//
// x and w are MXFP8 matrices ([Matrix]): E4M3 elements (OCP float8_e4m3fn,
// largest 448, no infinities, NaN 0x7f and 0xff) with one E8M0 scale byte
// per 32 consecutive elements of a row, 2^(s−127), NaN 0xff. With G groups
// whose boundaries are offsets[0..G] and N = w.Rows/G weight rows per group,
// [Reference] computes, for each row r of group g,
//
//	out[r, n] = Σ_k x[r, k] · w[g·N + n, k]
//
// exactly, and rounds it once to float32, to nearest even, with subnormals
// and with ±Inf beyond the largest float32. A NaN element or scale in a
// product makes the output NaN. A BF16 output is that float32 rounded to
// BF16, to nearest even.
//
// # Tolerance
//
// A tensor core does not round once. An implementation's float32 output
// must be within [Tolerance](K, mag) = K·2^-23·mag of the reference, where
// mag is the sum of the K products' magnitudes: twice the worst case of
// forming each product exactly and adding them in float32 in any order.
// [Result.Compare] applies the bound, and for BF16 outputs adds the
// rounding to BF16. Float32 sums of random rows in index order land within
// 1% of the bound; an accumulator holding fewer bits than float32 would
// not.
//
// An FP32 accumulator can overflow on the way to a finite sum when block
// scales are large; the reference, which is exact, does not.
package mxfp8gemm
