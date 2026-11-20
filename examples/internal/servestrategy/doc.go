// Package servestrategy searches llama-infer serving strategies with an
// e-graph and prices them with pdsim.
//
// A strategy is a Term: operators over serve(baseline), each setting
// some fields of a Strategy (prefill chunk, batch shape, prefix cache,
// precision, green split, attention, pipeline stages, WavePP, P/D roles,
// tensor parallelism, batch-invariant execution). Flatten turns a term
// into its Strategy, and Strategy.Flags into a github.com/tmc/ais
// .flags file. Kernels restates the kernels a strategy calls in each
// phase.
//
// Rules rewrite terms. Each states its equivalence class as a Tol:
// exact (the server's settings are unchanged), batch-shape (exact only
// between batch-invariant strategies, batch-variant otherwise),
// batch-variant (outputs within the baseline's own batch spread, judged
// by servepair -parity and -invariance; never bit identity, since GB10
// bf16 serving is measured not batch-invariant), form (a phase computes
// the same function in another form, as prefill and decode legitimately
// differ) or lossy (precision changes). Saturate refuses a rule whose
// stated class does not cover what it changes (Required: the changed
// fields and kernel forms). A derivation's tolerance is the join of its
// nodes', and a strategy may carry at most MaxApprox form and lossy
// changes.
//
// Check refuses illegal strategies with a named Reason: the server's own
// settings validation (servesettings), the refusals of
// examples/llama-infer restated with their source lines, the kernel
// plan (a green split no kernel runs on, batch-invariant execution with
// no invariant kernels), the memory plan (memplan), and what one GB10
// cannot run (PP without a flag, WavePP's GPU path, TP>1).
//
// Search saturates a term, enumerates the root class with
// egraphcore.ExtractTopK, drops illegal, over-tolerance and unpriced
// strategies, and ranks the rest by Price. Every cost term carries a
// basis ([derived], [model] or [unverified]); step times come from
// pdsim's L4-calibrated model, so on GB10 they are [model] at best,
// while the block pool's own hit rate, replayed over the trace, is
// [derived].
//
// The graph is nvidia/x/ir/egraph's; egraphcore and nvidia/x/ir/plan's
// step-plan e-graph are unchanged. No measurement is made here.
package servestrategy
