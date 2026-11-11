// Package modelfacts defines the architecture record that egraph lowers
// decoder layers from.
//
// A [Model] holds resolved facts only: head counts and widths, norms and
// their placement, RoPE parameters, the attention scale, residual
// multipliers, the MLP activation, and the checkpoint tensor bound to each
// weight slot. Nothing in it is a default to be filled later, and egraph
// never reads a Hugging Face config.json. Records are produced outside the
// nvidia module, by an adapter from modelir's resolved facts, and exchanged
// as JSON with [Encode] and [Decode].
//
// Each lowering of a Model declares, in a [Caps], what it does with every
// fact: lowers it, ignores it for a stated reason, or accepts only some
// values. [Caps.Check] refuses a record the lowering would compile
// wrongly, naming every fact it refuses, and [Caps.Coverage], run by the
// lowering's tests, fails when a field is added to Model without a
// decision. [Caps.Hold], also run by the tests, changes one fact with
// [Set] and checks the lowering's result against the decision: a lowered
// fact changes it, an ignored one does not, and a refused one is an error.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package modelfacts
