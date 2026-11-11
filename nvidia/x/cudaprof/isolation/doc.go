// Package isolation validates sampled GPU isolation receipts independently of
// collector completeness. Receipts are local observer evidence, not attestation.
// A lock declaration alone never establishes sampled clear.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package isolation
