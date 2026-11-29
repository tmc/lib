// Package campaign validates receipts from a pinned numerical correctness
// experiment and compares coverage-guided results with two paired controls.
//
// [Analyze] computes an inclusive upper-tail sign-flip test on paired
// endpoint differences and adjusts the two comparisons with Holm's method.
// The test assumes joint sign invariance under the null. The protocol caller
// is responsible for justifying that assumption and verifying source and
// lease evidence against the retained artifacts.
package campaign
