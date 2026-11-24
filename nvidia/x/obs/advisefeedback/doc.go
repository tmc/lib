// Package advisefeedback implements model-agnostic, scorer-attributed profiling advise
// findings, pre-edit pending outcome tracking, explicit feedback with
// verifiable evidence gates, Wilson score lower confidence bound ranking with a
// Bayesian exploration prior, human review queues, and cross-model transfer
// matrices.
//
// Core package logic imports only the Go standard library and communicates with
// external storage backends (such as nvidia/x/obs/tracedb) through the minimal
// [Sink] interface. Passing a nil [Sink] to [NewStore] runs purely in memory.
//
// # Deterministic Findings and Attribution
//
// [ComputeFindingID] and [ComputeFindingIDForModel] produce deterministic
// 16-hex-character finding identifiers so findings can be referenced across
// profiling sessions and attempts.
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
// [WilsonLCB], [Store.AdviceThatWorkedForModel], and [Store.TransferMatrix]
// until promoted by a trusted external scorer.
//
// # Explicit Feedback and Human Review
//
// [Store.RecordFeedback] records explicit [FeedbackCorrection],
// [FeedbackSuggestion], and [FeedbackConfusing] annotations. Corrections require
// verifiable evidence ([EvidenceQueryHash], [EvidenceCapture], or
// [EvidenceCounterExampleAttempt]; otherwise [ErrEvidenceRequired] is returned).
// Feedback never mutates rules automatically; rules exceeding configured hurt
// or correction thresholds and evidence-backed suggestions are surfaced in
// [Store.ReviewQueue] for human review.
//
// # Ranking and Cross-Model Transfer
//
// Rule statistics are aggregated per (rule_id, rule_version, model, device,
// kernel_class) and ranked by [WilsonLCB] multiplied by expected verified gain,
// plus a decaying Bayesian exploration prior for new rules whose acted-on count
// is below [StoreConfig.ExplorationMinActed]. [Store.TransferMatrix] compares
// verified effectiveness across models for a rule.
package advisefeedback
