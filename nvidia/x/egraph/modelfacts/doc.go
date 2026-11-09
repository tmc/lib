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
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package modelfacts
