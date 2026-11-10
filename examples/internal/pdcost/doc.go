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
// Shape matching includes the expected model configuration SHA256. A
// capture may carry the run's runid.ID, which must agree with its commit,
// driver and config; a split refuses a held-out run identical to a fit one.
// Source bytes are checked where files are present; missing remote sources
// remain unavailable evidence. The native/synthetic marker states input
// provenance and does not itself attest that native execution ran.
//
// Predictions outside a band's observed composition range are marked as
// extrapolated. No model is a native qualification or a scheduling policy.
//
// FitSplit holds out whole configurations (layout, topology, chunk size,
// load) under a Split fixed before the fit, and EvaluateSplit scores each
// held-out configuration inside or outside the fitted configuration range,
// never dropping one. A model bound to a configuration outside that range
// marks every prediction extrapolated. Coefficients may interpolate
// multilinearly over named configuration axes; supply each axis in the form
// in which cost is linear, such as the inverse of a partition's SM share.
// Shuffled builds the control that permutes measurements across steps.
//
// Contention and Transfer are whole-configuration terms scored after the
// step fit: a layout's measured decode slowdown under a saturating prefill,
// and an affine KV handoff cost. Both refuse derived constants.
package pdcost
