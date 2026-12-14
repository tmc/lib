// Copyright 2026 The lib Authors.
//
// Portions of the Qwen3 architecture, document-boundary masking, and MuonH
// optimizer are ported from wenhaochai/swe-pretrain (MIT License):
//   https://github.com/wenhaochai/swe-pretrain
//   Copyright (c) Wenhao Chai and contributors.
//   Permission is hereby granted, free of charge, to any person obtaining a copy
//   of this software and associated documentation files (the "Software"), to deal
//   in the Software without restriction, including without limitation the rights
//   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
//   copies of the Software, and to permit persons to whom the Software is
//   furnished to do so, subject to the following conditions:
//   The above copyright notice and this permission notice shall be included in all
//   copies or substantial portions of the Software.

// Package qwen3 implements the 22.82M non-embedding (154.15M total) Qwen3
// transformer and MuonH/AdamH/Adam trainer from SWE-PreTrain in pure Go and
// CUDA (via purego, cuBLAS, and NVRTC).
//
// Architecture (hybrid pre/post RMSNorm with per-head Q/K RMSNorm):
//
//	embed -> L x [x + post_attn_norm(attn(input_norm(x)));
//	              x + post_mlp_norm(mlp(post_attention_norm(x)))] -> norm -> lm_head
//
// Attention is causal and restricted to tokens within the same document: a new
// document starts at every window boundary and immediately after [EOSID].
// Rotary position embeddings use FP32 rotate-half with positions 0..T-1 inside
// each window (not reset at EOS).
//
// Both a host FP32 reference trainer ([CPUTrainer]) and a GPU FP32 trainer
// ([CUDATrainer]) are provided. Native GPU execution is verified through
// env-gated tests (SWE_PRETRAIN_NATIVE=1 under gpu-lock); on hosts without a
// GPU, native checks report [cuda.ErrHardwarePending].
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package qwen3
