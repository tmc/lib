// Copyright 2026 The Authors. All rights reserved.
// Ported from wenhaochai/swe-pretrain (MIT License, commit 5e2639e).

// Package score implements the SWE-PreTrain AgenticBPB evaluator.
//
// The primary ranked metric is AgenticBPB (bpb_tool_args): the cross-entropy
// bits of tokens whose last character lies inside tool-call JSON arguments
// (after stripping any leading <think>...</think> block in each assistant
// turn), divided by the UTF-8 byte length of those argument spans. Unranked
// diagnostic breakdowns (bpb, bpb_tool_call, bpb_reply, bpb_all) are also
// computed, alongside lossless roundtrip, token-offset alignment, and strict
// causality checks.
//
// Models implement the minimal [Model] interface. GPU or chunked-softmax
// models may additionally implement [OffsetTokenizer], [BitsScorer], and
// [CausalChecker] to avoid materializing full [T, V] logit tensors on the host.
//
// This package is experimental and outside the compatibility promise.
package score
