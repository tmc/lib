// SPDX-License-Identifier: Apache-2.0

// Package router implements prompt-entropy complexity analysis and cost-aware
// multi-model routing for language model inference.
//
// Requests are scored before dispatch using Shannon entropy over bytes and
// words, lexical diversity (type-token ratio and Herdan's C), structural
// signals (code, math, formal reasoning, and multi-turn depth), and a
// diversity-gated bounded log-length term. Simple factual prompts and
// low-entropy padding collapse to low complexity and route to a cheap tier
// (such as a quantized 8B model), while concise proofs, code debugging, and
// multi-step reasoning prompts score high and route to a capable tier (such
// as a 405B API model).
//
// # Routing and Escalation
//
// A [Router] selects a [Tier] according to a validated [Policy] and tracks
// per-tier counts, escalations, and estimated cost savings relative to a
// baseline tier. A [Proxy] exposes an OpenAI-compatible HTTP interface
// (/v1/chat/completions, /v1/models, and /metrics), rewrites the outgoing
// JSON "model" field to the chosen tier's model, supports SSE streaming, and
// transparently retries non-streaming refusal responses on the next higher
// tier via an [Escalator].
//
// Basic usage:
//
//	policy := router.Policy{
//		Tiers: []router.Tier{
//			{Name: "small-8b", Model: "llama-3.1-8b-q4", MinComplexity: 0, InputUSDPer1M: 0.05, OutputUSDPer1M: 0.10},
//			{Name: "large-405b", Model: "llama-3.1-405b", MinComplexity: 0.45, InputUSDPer1M: 3.00, OutputUSDPer1M: 15.00},
//		},
//	}
//	r, err := router.NewRouter(policy, nil)
//	if err != nil {
//		log.Fatal(err)
//	}
//	dec, err := r.Route([]router.Message{{Role: "user", Content: "What is the capital of France?"}}, "")
package router
