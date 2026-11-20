// Package parityrun runs parity subjects and oracles through the embedded
// parity driver, one fresh subprocess per case.
//
// A Runner turns a [Subject] or [Oracle] and a [Case] into output tensors.
// It never grades them. A crash, a non-zero exit, a timeout, a missing or
// malformed output, or a runtime-version mismatch is returned as an error,
// never as a result, so a caller can map it to ERROR rather than FAIL.
//
// [NewParityRunner] is the receipt.ParityRunner plain verify uses: it
// re-runs a receipt's candidate, controls and oracles on the cases in
// parity.refutes.
package parityrun
