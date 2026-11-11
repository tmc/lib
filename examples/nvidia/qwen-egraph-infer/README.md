# Qwen e-graph kernels

This example demonstrates fused decoder-layer kernels for Qwen models,
generated through e-graph rewrites. It does not run inference.

`x/egraph` saturates one Qwen decoder layer with fusion rewrites and extracts
the cheapest plan. The program generates CUDA C from the plan (RMSNorm, fused
QKV, fused RoPE and KV store, fused GateUp and SiLU, and Down fused with the
residual add), compiles it with `x/nvrtcx`, and runs the embedding lookup and
those kernels in every layer once per prompt token, printing the time taken.

It has no attention, no final norm, no LM head and no logits, so it produces
no tokens. The generated argmax kernel, `QwenArgmaxSampling`, is not wired to
logits for that reason: it runs over the hidden state, and its index is not a
token.

    GOWORK=off go run . -model ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/<rev>

Without `-model`, the program uses the first Qwen checkpoint it finds in a
fixed list of Hugging Face cache and `~/ml-explore/models` locations.
