// Package llamamodel resolves a model's architecture through modelir.
//
// [Load] reads a model directory or a .sexpr module set and returns an [Arch]:
// the concrete, per-layer facts that lowering and the reference forward pass
// consume. The module set is the architecture record; Arch is what one
// configuration makes of it. Nothing is guessed: a module set modelir's
// validator refuses, a field reference the configuration cannot satisfy, or
// a dimension left at zero is an error, and modelir's diagnostics stay
// recoverable with errors.As.
//
//	arch, ms, err := llamamodel.Load("models/Llama-3.2-1B-Instruct")
//	if err != nil {
//		return err
//	}
//	fmt.Println(arch.Family, len(arch.Layers), arch.Layers[0].Heads)
//
// Three facts modelir's config frontend does not carry are read from
// config.json when a directory is loaded and recorded in the module set, so
// the .sexpr written from it resolves to the same Arch: tie_word_embeddings
// and max_position_embeddings as configuration fields, and bos_token_id and
// eos_token_id as generation facts when generation_config.json has none.
//
// QK-norm is a fourth. Neither config.json nor modelir's frontend says
// whether a model normalizes each query and key head, so a directory whose
// checkpoint carries self_attn.q_norm.weight and self_attn.k_norm.weight in
// every layer (see [CheckpointQKNorm]) records an RMSNorm QK-norm in the
// module set, in modelir's default order, before RoPE. That is the placement
// of transformers' Qwen3Attention (modeling_qwen3.py, transformers 5.2.0,
// lines 248-249 and 264-269), whose norms use rms_norm_eps. A configuration
// directory without a checkpoint records none.
//
// A directory declares no KV cache: config.json says nothing about caches,
// and the partial declaration modelir v0.2.0's frontend invents (kind and
// family without retention, rollback, update or representation) fails its
// own validator, so Load drops it and Arch.KV is zero. A .sexpr with a
// complete kv-cache form resolves into Arch.KV.
//
// Not resolved, because modelir v0.2.0 does not resolve it: RoPE scaling. A
// configuration's rope_scaling is neither read nor refused here; the JSON
// loader reads it, and refuses a type it cannot compute.
package llamamodel
