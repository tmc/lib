// Package ckpt provides zero-copy SafeTensors loading, typed checkpoint
// tensor binding, NVIDIA ModelOpt quantized weight metadata decoding,
// multi-rank loading strategy chains with mutation-aware rollback,
// speculative draft publication gating, role-scoped shard selection, and
// cold-load quantization scale validation.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package ckpt
