// Copyright 2026 The Authors. All rights reserved.

// Package harness provides reproducible benchmark, roofline, and correctness-gate
// utilities for the SWE-PreTrain GB10 Qwen3-130M speedrun.
//
// It consolidates three workflows required by PROTOCOL.md:
//
//  1. 8-phase cudaprof roofline roll-up ([BuildRoofline8Phase]): converts a
//     swepretrain --profile JSONL record and Python reference into the 7-device-phase
//     + explicit host-gap residual (<20 ms) JSON accepted by cudaprof roofline.
//  2. ABBA interleaved benchmark analysis ([EvaluateABBA], [MannWhitneyU]):
//     computes median, IQR, min-max, CV%, balanced 3-split drift band, and exact
//     two-sided Mann-Whitney U p-values over ABBA JSONL samples, checking all
//     PROTOCOL.md §3 qualification gates.
//  3. Tier 2 + RED-mutation gate specification ([DefaultTier2Gate]): constructs
//     the exact GB10 MemoryMax=48G + gpu-lock commands for the production-shape
//     10-step loss-match and mandatory 2-mutation RED verification.
//
// This package is experimental and outside the compatibility promise.
package harness
