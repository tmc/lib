// Copyright 2026 The Authors. All rights reserved.

// Package ckpt reads and writes flat little-endian binary model checkpoints
// paired with a JSON manifest (manifest.json + weights.bin), matching the
// PyTorch state_dict tensor naming used by SWE-PreTrain's Qwen3 baseline.
//
// Checkpoints carry a SHA-256 digest of the binary payload and support
// float32 and bfloat16 tensors so Go and PyTorch can exchange identical
// initial weights and trained checkpoints for loss-matching and cross-scoring.
//
// This package is experimental and outside the compatibility promise.
package ckpt
