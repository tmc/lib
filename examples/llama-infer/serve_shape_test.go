package main

import (
	"strings"
	"testing"
)

// Llama 3.x shapes as their config.json files declare them.
var (
	llama32_1BShape = ModelConfig{HiddenSize: 2048, IntermediateSize: 8192, NumHiddenLayers: 16,
		NumAttentionHeads: 32, NumKeyValueHeads: 8, VocabSize: 128256, MaxSeqLen: 2048}
	llama31_8BShape = ModelConfig{HiddenSize: 4096, IntermediateSize: 14336, NumHiddenLayers: 32,
		NumAttentionHeads: 32, NumKeyValueHeads: 8, VocabSize: 128256, MaxSeqLen: 2048}
	llama33_70BShape = ModelConfig{HiddenSize: 8192, IntermediateSize: 28672, NumHiddenLayers: 80,
		NumAttentionHeads: 64, NumKeyValueHeads: 8, VocabSize: 128256, MaxSeqLen: 2048}
)

func TestCheckServeShape(t *testing.T) {
	with := func(c ModelConfig, f func(*ModelConfig)) ModelConfig { f(&c); return c }
	for _, tc := range []struct {
		name    string
		cfg     ModelConfig
		fp8     bool
		wantErr string
	}{
		{"1B", llama32_1BShape, false, ""},
		{"1B fp8", llama32_1BShape, true, ""},
		{"8B fp8", llama31_8BShape, true, ""},
		{"70B", llama33_70BShape, false, ""},
		// The intermediate width is 28672, past the 16384 that
		// ServeSwiGLUFP8 holds in registers at 1024 threads.
		{"70B fp8", llama33_70BShape, true, ""},
		{"intermediate not a multiple of 4", with(llama33_70BShape, func(c *ModelConfig) { c.IntermediateSize = 28674 }), true, "unsupported widths"},
		{"vocab not a multiple of 4", with(llama33_70BShape, func(c *ModelConfig) { c.VocabSize = 128257 }), true, "unsupported fp8 widths"},
		{"vocab not a multiple of 4 in bf16", with(llama33_70BShape, func(c *ModelConfig) { c.VocabSize = 128257 }), false, ""},
		{"hidden past the norm registers", with(llama33_70BShape, func(c *ModelConfig) { c.HiddenSize, c.NumAttentionHeads, c.NumKeyValueHeads = 16384, 128, 16 }), true, "unsupported widths"},
		{"group of 16", with(llama33_70BShape, func(c *ModelConfig) { c.NumKeyValueHeads = 4 }), true, "unsupported attention shape"},
		{"qwen3 qk_norm bf16", with(llama32_1BShape, func(c *ModelConfig) { c.ExplicitHeadDim = 128; c.QKNorm = true }), false, ""},
		{"qwen3 qk_norm fp8", with(llama32_1BShape, func(c *ModelConfig) { c.ExplicitHeadDim = 128; c.QKNorm = true }), true, ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			err := checkServeShape(tc.cfg, tc.fp8)
			switch {
			case tc.wantErr == "" && err != nil:
				t.Fatalf("checkServeShape: %v", err)
			case tc.wantErr != "" && (err == nil || !strings.Contains(err.Error(), tc.wantErr)):
				t.Fatalf("checkServeShape = %v, want %q", err, tc.wantErr)
			}
		})
	}
}

func TestServePrefillTileRows(t *testing.T) {
	tests := []struct {
		hd, group int
		nvfp4     bool
		rows      int
		kernel    string
		wantErr   string
	}{
		{hd: 64, group: 4, rows: 16, kernel: "ServePrefillAttention"},
		{hd: 64, group: 1, rows: 64, kernel: "ServePrefillAttention"},
		{hd: 64, group: 8, rows: 8, kernel: "ServePrefillAttention"},
		{hd: 128, group: 4, rows: 16, kernel: "ServePrefillAttention128"},
		{hd: 128, group: 8, rows: 8, kernel: "ServePrefillAttention128"},
		{hd: 64, group: 3, wantErr: "group 3 does not divide 64"},
		{hd: 64, group: 64, wantErr: "group 64 does not divide 64"},
		{hd: 32, group: 4, wantErr: "no kernel for head dim 32"},
		{hd: 256, group: 4, wantErr: "no kernel for head dim 256"},
		{hd: 64, group: 4, nvfp4: true, rows: 16, kernel: "ServeNVFP4PrefillAttention64"},
		{hd: 64, group: 8, nvfp4: true, wantErr: "no nvfp4 kernel"},
		{hd: 128, group: 4, nvfp4: true, wantErr: "no nvfp4 kernel"},
	}
	for _, tt := range tests {
		rows, k, err := servePrefillTileRows(tt.hd, tt.group, tt.nvfp4)
		switch {
		case tt.wantErr != "":
			if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
				t.Errorf("servePrefillTileRows(%d, %d, %v) = %d, %q, %v; want an error containing %q", tt.hd, tt.group, tt.nvfp4, rows, k.name, err, tt.wantErr)
			}
		case err != nil || rows != tt.rows || k.name != tt.kernel:
			t.Errorf("servePrefillTileRows(%d, %d, %v) = %d, %q, %v; want %d, %q", tt.hd, tt.group, tt.nvfp4, rows, k.name, err, tt.rows, tt.kernel)
		}
	}
}
