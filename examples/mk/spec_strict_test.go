package main

import (
	"encoding/json"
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
		{"config awq", `{` + configHead + `,"quantization_config":{"bits":4,"group_size":128,"quant_method":"awq","version":"gemm","zero_point":true}}`, `unsupported method "awq"`, nil},
		{"config mxfp8 mode", `{` + configHead + `,"torch_dtype":"bfloat16","quantization_config":{"group_size":32,"bits":8,"mode":"mxfp8"}}`, "", func(t *Topology) bool {
			return t.DType == DTypeMXFP8 && t.Quant.Method == "mxfp8" && t.Quant.BlockSize == 32 && t.Quant.ScaleFormat == "ue8m0"
		}},
		{"config mxfp8 group 64", `{` + configHead + `,"quantization_config":{"group_size":64,"bits":8,"mode":"mxfp8"}}`, "group size 64", nil},
		{"config 4-bit no method", `{` + configHead + `,"quantization_config":{"group_size":64,"bits":4}}`, "no quant_method, method or mode", nil},
		{"config fp8 per-channel", `{` + configHead + `,"quantization_config":{"quant_method":"fp8","weight_per_tensor":false}}`, "per-channel", nil},
		{"config fp8 block", `{` + configHead + `,"quantization_config":{"quant_method":"fp8","fmt":"e4m3","weight_block_size":[128,128]}}`, "weight_block_size [128,128]", nil},
		{"config fp8 dynamic activations", `{` + configHead + `,"quantization_config":{"quant_method":"fp8","activation_scheme":"dynamic"}}`, "activation", nil},
		{"config fp8 unknown key", `{` + configHead + `,"quantization_config":{"quant_method":"fp8","strategy":"channel"}}`, `unknown field "strategy"`, nil},
		{"config fp8 skips modules", `{` + configHead + `,"quantization_config":{"quant_method":"fp8","modules_to_not_convert":["lm_head"]}}`, "modules_to_not_convert", nil},
		{"native fp8 scale format", `{` + nativeHead + `,"dtype":"fp8_e4m3","quant":{"method":"fp8","scale_format":"f32"}}`, "no mk loader reads fp8 scale formats", nil},
		{"native fp8 block", `{` + nativeHead + `,"dtype":"fp8_e4m3","quant":{"method":"fp8","block_size":128}}`, "per-tensor fp8 scales only", nil},
		{"native fp8 without quant", `{` + nativeHead + `,"dtype":"fp8_e4m3"}`, "needs quant.method fp8", nil},
		{"compute f32", `{` + nativeHead + `,"compute_dtype":"f32"}`, "", func(t *Topology) bool { return t.ComputeDType == DTypeF32 && t.DType == DTypeBF16 }},
		{"compute absent", `{` + nativeHead + `}`, "", func(t *Topology) bool { return t.ComputeDType == "" }},
		{"compute f32 over mxfp8", `{` + nativeHead + `,"compute_dtype":"f32","quant":{"method":"mxfp8"}}`, "compute_dtype f32 needs dtype bf16", nil},
		{"compute f32 over f32", `{` + nativeHead + `,"dtype":"f32","compute_dtype":"f32"}`, "compute_dtype f32 needs dtype bf16", nil},
		{"compute fp8", `{` + nativeHead + `,"compute_dtype":"fp8_e4m3"}`, `unsupported compute_dtype "fp8_e4m3"`, nil},
		{"compute fp16", `{` + nativeHead + `,"compute_dtype":"fp16"}`, `compute_dtype: unsupported dtype "fp16"`, nil},
		{"kv fp8", `{` + strings.Replace(nativeHead, `"head_dim":16`, `"head_dim":32`, 1) + `,"kv_dtype":"fp8_e4m3"}`, "", func(t *Topology) bool { return t.EffectiveKVDType() == DTypeFP8E4M3 }},
		{"kv fp8 head_dim 16", `{` + nativeHead + `,"kv_dtype":"fp8_e4m3"}`, "needs head_dim (16) divisible by 32", nil},
		{"kv default", `{` + nativeHead + `,"compute_dtype":"f32"}`, "", func(t *Topology) bool { return t.EffectiveKVDType() == DTypeF32 }},
		{"kv f32 over bf16 compute", `{` + nativeHead + `,"kv_dtype":"f32"}`, "kv_dtype f32 needs compute_dtype f32", nil},
		{"kv mxfp8", `{` + nativeHead + `,"kv_dtype":"mxfp8"}`, `unsupported kv_dtype "mxfp8"`, nil},
		{"kv fp16", `{` + nativeHead + `,"kv_dtype":"fp16"}`, `kv_dtype: unsupported dtype "fp16"`, nil},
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

func TestTopologyComputeDTypeRoundTrip(t *testing.T) {
	topo, err := ParseTopologyJSON(strings.NewReader(`{` + nativeHead + `,"compute_dtype":"f32"}`))
	if err != nil {
		t.Fatal(err)
	}
	b, err := json.Marshal(topo)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(b), `"compute_dtype":"f32"`) {
		t.Errorf("marshaled topology %s lacks compute_dtype", b)
	}
	topo.ComputeDType = ""
	if b, _ = json.Marshal(topo); strings.Contains(string(b), "compute_dtype") {
		t.Errorf("bf16-default topology marshals compute_dtype: %s", b)
	}
}

func TestMLXPackedLayoutRefused(t *testing.T) {
	topo, err := ParseTopologyJSON(strings.NewReader(`{` + configHead + `,"head_dim":32,"quantization_config":{"group_size":32,"bits":8,"mode":"mxfp8"}}`))
	if err != nil {
		t.Fatal(err)
	}
	headers := []RawTensorHeader{
		{Name: "model.layers.0.self_attn.q_proj.weight", Shape: []int{128, 16}, DType: "u32"},
		{Name: "model.layers.0.self_attn.q_proj.scales", Shape: []int{128, 2}, DType: "u8"},
	}
	_, err = ResolveCanonicalBindings(topo, headers, 0, 1)
	if err == nil || !strings.Contains(err.Error(), "MLX packed quantized layout") {
		t.Errorf("MLX packed checkpoint: err = %v, want a refusal naming the MLX packed layout", err)
	}
}
