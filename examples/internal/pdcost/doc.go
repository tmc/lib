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
//
// FitPrefill and FitDecode fit the closed-form step models of the
// EvolvingInfra planner from a serve step log (ReadStepLog):
//
//	T_P = c0 + c1·Σt_uc + c2·ΣA + c3·Σt_rst,  A = t_uc·t_c + t_uc(t_uc+1)/2
//	T_D(B) = d0 + d1·φ(B) + d2·B,  φ(B) = 1 - (1 - k/E)^(t·B)
//
// Both follow that planner's rules: windows of consecutive steps split
// chronologically 70/30, columns scaled before a Lawson-Hanson nonnegative
// fit, a rank-deficient training design refused, and at least 16 training
// and 6 held-out prefill windows, or 40 and 20 decode windows of 8 steps.
// For a dense model φ is 1 and d1 is folded into d0; a restore column that
// no step measured is refused rather than fitted as zero. ServiceMS turns
// a fit into per-request prefill and decode service times, using the
// running packing and restore averages of Averages.
package pdcost
