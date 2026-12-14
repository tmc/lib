// Copyright 2026 The Authors. All rights reserved.
// Ported from wenhaochai/swe-pretrain (MIT License, commit 5e2639e).

// Package data loads SWE-PreTrain token streams (tokens.bin), session offset
// tables (offsets.npy), and evaluation sessions (sessions.jsonl.gz), and
// provides a deterministic sliding-window batch loader matching Python's
// coprime linear permutation.
//
// This package is experimental and outside the compatibility promise.
package data
