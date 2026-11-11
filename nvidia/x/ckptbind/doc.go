// Package ckptbind binds the weight slots a lowering reads to the tensors
// of a safetensors checkpoint, by name, dtype and shape, and fails closed.
//
// A [Slot] is one weight the caller will read: its tensor name, the
// dtypes it accepts and its exact shape. An [Ignore] rule names
// checkpoint tensors the caller deliberately does not read, such as a
// vision tower or a precomputed rotary table, with the reason why.
// [Bind] checks the slots and rules against a checkpoint's tensor list,
// from [Manifest] or from headers the caller already holds, and accounts
// for every tensor in a [Receipt]. The binding is refused when a slot's
// tensor is missing or has another dtype or shape, or when a checkpoint
// tensor is neither bound to a slot nor matched by a rule.
//
// [ModelSlots] derives the slots of a [modelfacts.Model] record, so the
// facts a record carries are checked against the checkpoint: a record
// that names QK-norm weights binds only to a checkpoint that has them,
// and a checkpoint with QK-norm weights the record omits is refused.
//
// Usage:
//
//	tensors, err := ckptbind.Manifest(dir)
//	slots, err := ckptbind.ModelSlots(facts)
//	slots = append(slots, embedding, finalNorm, lmHead)
//	r, err := ckptbind.Bind(slots, []ckptbind.Ignore{{Pattern: "*.rotary_emb.inv_freq", Reason: "computed from rope_theta"}}, tensors)
//
// The package reads headers only and does not touch the GPU.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package ckptbind
