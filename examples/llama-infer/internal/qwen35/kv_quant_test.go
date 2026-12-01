package qwen35

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/nn/kvquant"
)

func TestKVCacheFormat(t *testing.T) {
	for _, test := range []struct {
		name      string
		want      kvquant.Format
		quantized bool
	}{
		{"", 0, false},
		{"bf16", 0, false},
		{"nvfp4", kvquant.NVFP4, true},
		{"mxfp4", kvquant.MXFP4, true},
	} {
		got, quantized, err := kvCacheFormat(test.name)
		if err != nil || got != test.want || quantized != test.quantized {
			t.Errorf("kvCacheFormat(%q) = %v, %t, %v, want %v, %t, nil", test.name, got, quantized, err, test.want, test.quantized)
		}
	}
	if _, _, err := kvCacheFormat("fp8"); err == nil {
		t.Error("unknown KV cache format accepted")
	}
}

func TestValidateKVQuant(t *testing.T) {
	cfg := Config{
		HeadDim: 256, AttnOutputGate: true, NumAttentionHeads: 8,
		NumKeyValueHeads: 2, PartialRotaryFactor: 0.25,
		LayerTypes: []string{"linear_attention", "full_attention"},
	}
	if err := validateKVQuant(&cfg, EngineOptions{UseCUDAGraph: true, KVQuant: "nvfp4"}); err != nil {
		t.Fatal(err)
	}
	for _, options := range []EngineOptions{
		{MTP: true}, {MTPPair: true}, {BatchInvariant: true}, {ExactReplay: true},
		{PrefillFP8MMA: true}, {PrefillTileFP8: true}, {PrefillFP8CooperativeCubin: "kernel"},
	} {
		if err := validateKVQuant(&cfg, options); err == nil {
			t.Errorf("incompatible options accepted: %+v", options)
		}
	}
	cfg.NumKeyValueHeads = 3
	if err := validateKVQuant(&cfg, EngineOptions{}); err == nil {
		t.Fatal("nondivisible grouped attention accepted")
	}
}
