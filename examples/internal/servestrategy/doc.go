// Package servestrategy searches llama-infer serving strategies with an
// e-graph and prices them with pdsim.
//
// A strategy is a Term: operators over serve(baseline), each setting
// some fields of a Strategy (prefill chunk, batch shape, prefix cache,
// precision, green split, pipeline stages, WavePP, P/D roles, tensor
// parallelism). Flatten turns a term into its Strategy, and
// Strategy.Flags into a github.com/tmc/ais .flags file.
//
// Rules rewrite terms. Each states its equivalence class as a Tol:
// exact (the server's settings are unchanged), batch-variant (outputs
// within the baseline's own batch spread, judged by servepair -parity and
// -invariance; never bit identity, since GB10 bf16 serving is measured
// not batch-invariant) or lossy (precision changes, which need a
// reference-logits gate and a quality gate). Saturate refuses a rule
// whose stated class does not cover the fields it changes (Required).
// A derivation's tolerance is the join of its nodes', and a strategy may
// carry at most MaxLossy lossy changes.
//
// Check refuses illegal strategies with a named Reason: the server's own
// settings validation (servesettings), the refusals of
// examples/llama-infer restated with their source lines, the memory plan
// (memplan), and what one GB10 cannot run (PP without a flag, WavePP's
// GPU path, TP>1).
//
// Search saturates a term, enumerates the root class with
// egraphcore.ExtractTopK, drops illegal, over-tolerance and unpriced
// strategies, and ranks the rest by Price. Every cost term carries a
// basis ([derived], [model] or [unverified]); step times come from
// pdsim's L4-calibrated model, so on GB10 they are [model] at best.
//
// The graph is nvidia/x/ir/egraph's; egraphcore and nvidia/x/ir/plan's
// step-plan e-graph are unchanged. No measurement is made here.
package servestrategy
