// Package cudaevidence classifies CUDA observations and the conclusions drawn
// from them. Values retain producer, artifact, compiler and workload identity.
// The zero Value is Unread, with no numeric value.
//
// New copies its input. Record returns a copy, so Values can be shared between
// goroutines. Decode validates JSON with the same rules as New. CheckClaim
// checks an existing classification and identity; it cannot authenticate a
// producer or prove an observation correct.
//
// Judge gives the Verdict on a set of planned runs: Complete, Incomplete or
// Fail; Judgment.Unqualify marks a result one of whose checks could not be
// evaluated, which is never Complete. Median summarizes a metric over runs, and reports it as UNMEASURED,
// with no number, from fewer than MinRuns values.
package cudaevidence
