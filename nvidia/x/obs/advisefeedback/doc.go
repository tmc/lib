// Package advisefeedback implements canonical, model-agnostic, scorer-attributed
// profiling advise findings, pre-edit pending outcome tracking, explicit
// feedback with verifiable evidence gates, Wilson score lower confidence bound
// ranking with a Bayesian exploration prior, human review queues, and
// cross-model transfer matrices.
//
// This package is the single canonical owner of [ComputeFindingID] (using
// NUL-byte `\x00` field separation to prevent delimiter injection), [Verdict],
// [Feedback], [WilsonLCB], and [RuleStats]. Domain-specific rule catalogs and
// capture analyzers live in consumer packages (such as cudaprof/advise) and
// register optional rule metadata via [WithRules].
//
// Core package logic imports only the Go standard library and communicates with
// external storage backends (such as nvidia/x/obs/tracedb) through the minimal
// [Sink] interface. Passing a nil [Sink] to [NewStore] runs purely in memory.
//
// # Deterministic Findings and Attribution
//
// [ComputeFindingID] and [ComputeFindingIDForModel] produce deterministic
// 16-hex-character finding identifiers using `\x00` field separators so
// findings can be referenced across profiling sessions and attempts without
// separator-injection collisions.
//
// Measured gains use positive fractional speedup: (baseline - candidate) /
// baseline (for example, +0.062 represents a 6.2% speedup, formatted in UI
// track records as latency delta "median -6.2%"). Non-finite values (NaN or
// ±Inf) are rejected as [VerdictInvalid] by [ClassifyVerdict] and rejected with
// [ErrInvalidGain] by scorer outcome recording methods.
//
// Only trusted external scorer measurements recorded via [Store.RecordScorerOutcome]
// or [Store.RecordScorerOutcomeWithInput] contribute to scored rule statistics
// and ranking. Self-reported outcomes ([ErrSelfReportForbidden]), outcomes where
// scorer_uid matches or omits worker_uid ([ErrWorkerUIDForbidden]), and outcomes
// lacking an audit receipt ([ErrMissingReceipt]) are rejected.
//
// Attempts that declare acts_on before editing may be recorded with
// [VerdictPending] via [Store.RecordPendingOutcome] (enforcing
// [ErrActsOnNotDeclaredBeforeEdit]). Pending outcomes are tracked separately in
// [RuleStats.PendingCount] and are strictly excluded from [RuleStats.ActedOn],
// [RuleStats.Evaluated], [WilsonLCB], [Store.AdviceThatWorkedForModel], and
// [Store.TransferMatrix] until promoted by a trusted external scorer.
//
// # Explicit Feedback and Human Review
//
// [Store.RecordFeedback] records explicit [FeedbackCorrection],
// [FeedbackSuggestion], and [FeedbackConfusing] annotations. Corrections require
// verifiable evidence ([EvidenceQueryHash], [EvidenceCapture], or
// [EvidenceCounterExampleAttempt]; otherwise [ErrEvidenceRequired] is returned).
// Feedback referencing a finding with a mismatched rule_id is rejected with
// [ErrRuleIDMismatch]. Feedback never mutates rules automatically; rules
// exceeding configured hurt or correction thresholds and evidence-backed
// suggestions are surfaced in [Store.ReviewQueue] for human review.
//
// # Ranking and Cross-Model Transfer
//
// Rule statistics are aggregated per (rule_id, rule_version, model, device,
// kernel_class). [WilsonLCB], [RuleStats.HelpRate], and [RuleStats.HurtRate]
// use valid evaluated outcomes (n = Helped + NoEffect + Hurt, excluding Invalid
// and Pending) as the denominator. Findings are ranked by [WilsonLCB]
// multiplied by verified expected gain, plus a decaying Bayesian exploration
// prior for under-sampled rules (Evaluated < [StoreConfig.ExplorationMinActed]).
// [Store.TransferMatrix] compares verified effectiveness across models while
// preserving rule_version and deterministic ordering.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package advisefeedback
