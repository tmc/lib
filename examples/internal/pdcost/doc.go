// Package pdcost fits offline, per-operation scheduling costs from measured
// step captures. Durations are milliseconds; rows and context lengths are
// tokens. Each decode-row band contains an affine cost per operation plus
// measured mean host overhead. Residuals describe fit error, not confidence.
//
// Captures must explicitly supply host overhead, step wall time, composition,
// per-operation device times and source digests. Summed warp work is not an
// operation's wall time. Missing measurements are errors, not zero estimates.
// Weak negative coefficient estimates within three residual standard errors
// are dropped and refitted; the model records the removed dimensions.
// Significantly negative estimates fail admission.
//
// Fitted models retain source identity and reject incompatible GPUs or shapes.
// Shape matching includes the expected model configuration SHA256.
// Source bytes are checked where files are present; missing remote sources
// remain unavailable evidence. The native/synthetic marker states input
// provenance and does not itself attest that native execution ran.
//
// Predictions outside a band's observed composition range are marked as
// extrapolated. No model is a native qualification or a scheduling policy.
package pdcost
