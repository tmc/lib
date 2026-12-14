// Copyright 2026 The Authors. All rights reserved.
// Ported from wenhaochai/swe-pretrain (MIT License, commit 5e2639e).

// Command swescore evaluates a SWE-PreTrain Qwen3 checkpoint on a session
// dataset (sessions.jsonl or sessions.jsonl.gz) and writes a JSON report
// matching swe_pretrain.score (AgenticBPB = bpb_tool_args plus breakdowns and
// roundtrip, token-offset, and causality checks).
package main
