// Qwen-egraph-infer demonstrates fused decoder-layer kernels for Qwen
// models generated through e-graph rewrites. It does not run inference.
//
// The program builds one Qwen decoder layer as an e-graph (x/egraph),
// saturates it with fusion rewrites, extracts the cheapest plan, and
// generates CUDA C from that plan: RMSNorm, a fused QKV projection, fused
// RoPE and KV-cache store, fused Gate and Up projections with SiLU, and the
// Down projection fused with the residual add. It compiles the source with
// NVRTC, loads a checkpoint's weights onto the GPU, and, for each prompt
// token, runs the embedding lookup and those kernels in every layer, then
// prints the time taken.
//
// It has no attention, no final norm, no LM head and no logits. Nothing
// reads the KV cache the RoPE kernel stores into, the o_proj, model.norm
// and lm_head weights are loaded and never used, and nothing projects the
// hidden state onto the vocabulary. The generated source includes an
// argmax kernel, QwenArgmaxSampling, but it is not wired to logits, since
// there are none: ForwardToken runs it over the hidden state, and the index
// it returns is not a token.
//
// The loader requires every tensor the kernels read, plus o_proj and
// model.norm, and refuses a checkpoint that lacks one, naming it. Qwen2's
// q, k and v projection biases and Qwen3's q_norm and k_norm are not
// loaded: checkpoints that have them load, but no kernel applies them.
//
// Usage:
//
//	qwen-egraph-infer [-model DIR] [-prompt TEXT]
//
// DIR is a Hugging Face Qwen checkpoint directory with config.json,
// safetensors and tokenizer.json. Without -model, the program uses the
// first Qwen checkpoint it finds, trying in order a fixed list of
// Qwen3.8, Qwen3 and Qwen2.5 snapshots in the Hugging Face cache and
// ~/ml-explore/models/Qwen3.8-27B-4bit. With neither, it compiles the
// kernels and stops.
package main
