// Package eval provides numerical parity verdicts, floating-point bit sweeps,
// blind permutation evaluation gates, multi-gate change admission receipts,
// and determinism auditing inside parity bisection.
//
// It combines output distribution and token parity checks ([Verdict],
// [TotalVariation], [SpreadOf]), IEEE bit-perturbation sweeps ([Sweep]),
// blind null-distribution scoring ([Score], [Gate]), ordered change
// admission sequences ([Sequence], [Receipt], [AdmissionVerdict]), and
// parity bisection with launch/reduction-order determinism auditing
// ([Bisect], [BisectWithConfig], [BisectDeterminism], [DeterminismAudit]).
package eval
