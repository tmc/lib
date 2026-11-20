package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const nativeHead = `"hidden_size":64,"intermediate_size":128,"num_layers":1,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"vocab_size":256,"layers":[{"index":0,"attn":"full","ffn":"dense"}]`
const configHead = `"model_type":"x","hidden_size":64,"intermediate_size":128,"num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":2,"vocab_size":256`

func TestParseTopologyStrict(t *testing.T) {
	tests := []struct {
		name, doc string
		err       string // empty means it parses and validates
		check     func(*Topology) bool
	}{
		{"native", `{` + nativeHead + `}`, "", func(t *Topology) bool { return t.DType == DTypeBF16 && t.Activation == ActSiLU }},
		{"native misspelled key", `{` + nativeHead + `,"rope_thetta":1}`, `unknown field "rope_thetta"`, nil},
		{"native config.json alias", `{` + nativeHead + `,"num_hidden_layers":1}`, `unknown field "num_hidden_layers"`, nil},
		{"native unknown nested key", `{` + nativeHead + `,"quant":{"method":"mxfp8","blok_size":32}}`, `unknown field "blok_size"`, nil},
		{"native fp16", `{` + nativeHead + `,"dtype":"fp16"}`, `unsupported dtype "fp16"`, nil},
		{"config float16", `{` + configHead + `,"torch_dtype":"float16"}`, `unsupported dtype "float16"`, nil},
		{"config ignores unused keys", `{` + configHead + `,"architectures":["X"],"use_cache":true}`, "", nil},
		{"gelu erf", `{` + configHead + `,"hidden_act":"gelu"}`, "erf form", nil},
		{"gelu tanh", `{` + configHead + `,"hidden_act":"gelu_pytorch_tanh"}`, "", func(t *Topology) bool { return t.Activation == ActGELUTanh }},
		{"native gelu_tanh", `{` + nativeHead + `,"activation":"gelu_tanh"}`, "", func(t *Topology) bool { return t.Activation == ActGELUTanh }},
		{"relu", `{` + nativeHead + `,"activation":"relu"}`, `unsupported activation "relu"`, nil},
		{"bf16 with mxfp8", `{` + nativeHead + `,"dtype":"bf16","quant":{"method":"mxfp8","block_size":32}}`, `contradicts quant.method`, nil},
		{"mxfp8 implied", `{` + nativeHead + `,"quant":{"method":"mxfp8"}}`, "", func(t *Topology) bool { return t.DType == DTypeMXFP8 && t.Quant.BlockSize == 32 }},
		{"mxfp8 wrong data format", `{` + nativeHead + `,"dtype":"mxfp8","quant":{"method":"mxfp8","block_size":32,"data_format":"e5m2"}}`, `quant.data_format "e5m2"`, nil},
		{"mxfp8 wrong scale format", `{` + nativeHead + `,"dtype":"mxfp8","quant":{"method":"mxfp8","block_size":32,"scale_format":"fp32"}}`, `quant.scale_format "fp32"`, nil},
		{"config fp8", `{` + configHead + `,"torch_dtype":"bfloat16","quantization_config":{"quant_method":"fp8"}}`, "", func(t *Topology) bool { return t.DType == DTypeFP8E4M3 && t.Quant.Method == "fp8" }},
		{"config awq", `{` + configHead + `,"quantization_config":{"quant_method":"awq"}}`, `unsupported quant_method "awq"`, nil},
		{"native fp8 without quant", `{` + nativeHead + `,"dtype":"fp8_e4m3"}`, "needs quant.method fp8", nil},
		{"native unknown quant", `{` + nativeHead + `,"quant":{"method":"int4"}}`, `unsupported quant.method "int4"`, nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			topo, err := ParseTopologyJSON(strings.NewReader(tt.doc))
			if err == nil {
				err = topo.Validate()
			}
			switch {
			case tt.err == "" && err != nil:
				t.Fatalf("error: %v", err)
			case tt.err != "" && err == nil:
				t.Fatalf("parsed, want error containing %q", tt.err)
			case tt.err != "" && !strings.Contains(err.Error(), tt.err):
				t.Fatalf("error %q, want it to contain %q", err, tt.err)
			case tt.check != nil && !tt.check(topo):
				t.Fatalf("topology %+v", topo)
			}
		})
	}
}

// TestExternalTopologyFixture executes the checkpoint topology from a
// Topology JSON written by an external producer (a modelir lowering of
// an 8B dense decoder), with the checkpoint's own config.json unreadable.
func TestExternalTopologyFixture(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte("{broken"), 0o644); err != nil {
		t.Fatal(err)
	}
	topo, err := LoadCheckpointTopology(dir, filepath.Join("testdata", "topology", "dense-8b.topology.json"))
	if err != nil {
		t.Fatal(err)
	}
	if topo.NumLayers != 32 || topo.MaxSeqLen != 8192 || len(topo.EOSTokenIDs) != 1 || topo.EOSTokenIDs[0] != 128009 || topo.NumKeyValueHeads != 8 {
		t.Fatalf("topology = %+v", topo)
	}
	if err := checkServeStepTopology(topo); err != nil {
		t.Fatalf("device step refuses the fixture: %v", err)
	}
}
