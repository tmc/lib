package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestParseTopologyJSON(t *testing.T) {
	tests := []struct {
		name           string
		input          string
		wantLayers     int
		wantSliding    int
		wantFull       int
		wantDense      int
		wantMoE        int
		wantDType      DType
		wantTapLayers  [3]int
		wantErrContain string
	}{
		{
			name: "native_mk_topology_json",
			input: `{
				"hidden_size": 512,
				"intermediate_size": 2048,
				"num_layers": 8,
				"num_attention_heads": 8,
				"num_key_value_heads": 2,
				"head_dim": 64,
				"vocab_size": 8192,
				"max_seq_len": 8192,
				"dtype": "mxfp8",
				"sliding_window": 1024,
				"global_attn_every_n": 4,
				"moe": {
					"num_experts": 16,
					"top_k": 2,
					"num_shared_experts": 1,
					"expert_inter_size": 512,
					"num_dense_prefix": 2,
					"score": "sigmoid",
					"route_norm": true,
					"route_scale": 1.0
				},
				"draft": {
					"num_draft_tokens": 3
				}
			}`,
			wantLayers:    8,
			wantSliding:   6,
			wantFull:      2,
			wantDense:     2,
			wantMoE:       6,
			wantDType:     DTypeMXFP8,
			wantTapLayers: [3]int{5, 6, 7},
		},
		{
			name: "generic_hf_config_json_inference",
			input: `{
				"hidden_size": 3072,
				"intermediate_size": 12288,
				"num_hidden_layers": 56,
				"num_attention_heads": 48,
				"num_key_value_heads": 8,
				"head_dim": 64,
				"vocab_size": 131072,
				"max_position_embeddings": 131072,
				"sliding_window": 4096,
				"global_attn_every_n_layers": 4,
				"num_experts": 256,
				"num_experts_per_tok": 4,
				"num_shared_experts": 1,
				"moe_intermediate_size": 1536,
				"num_dense_layers": 4,
				"score_func": "sigmoid",
				"route_norm": true,
				"quantization_config": {
					"quant_method": "mxfp8",
					"block_size": 32,
					"data_format": "e4m3",
					"scale_format": "ue8m0"
				}
			}`,
			wantLayers:    56,
			wantSliding:   42,
			wantFull:      14,
			wantDense:     4,
			wantMoE:       52,
			wantDType:     DTypeMXFP8,
			wantTapLayers: [3]int{53, 54, 55},
		},
		{
			name: "nested_text_config_dense_bf16",
			input: `{
				"text_config": {
					"hidden_size": 1024,
					"intermediate_size": 4096,
					"num_hidden_layers": 6,
					"num_attention_heads": 16,
					"num_key_value_heads": 4,
					"vocab_size": 32000,
					"torch_dtype": "bfloat16"
				}
			}`,
			wantLayers:    6,
			wantSliding:   0,
			wantFull:      6,
			wantDense:     6,
			wantMoE:       0,
			wantDType:     DTypeBF16,
			wantTapLayers: [3]int{3, 4, 5},
		},
		{
			name:           "invalid_json",
			input:          `{not-valid-json`,
			wantErrContain: "decode topology json",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			topo, err := ParseTopologyJSON(strings.NewReader(tc.input))
			if tc.wantErrContain != "" {
				if err == nil || !strings.Contains(err.Error(), tc.wantErrContain) {
					t.Fatalf("ParseTopologyJSON error = %v, want substring %q", err, tc.wantErrContain)
				}
				return
			}
			if err != nil {
				t.Fatalf("ParseTopologyJSON unexpected error: %v", err)
			}
			if err := topo.Validate(); err != nil {
				t.Fatalf("Validate unexpected error: %v", err)
			}
			if topo.NumLayers != tc.wantLayers {
				t.Errorf("NumLayers = %d, want %d", topo.NumLayers, tc.wantLayers)
			}
			if got := topo.NumSlidingLayers(); got != tc.wantSliding {
				t.Errorf("NumSlidingLayers() = %d, want %d", got, tc.wantSliding)
			}
			if got := topo.NumFullLayers(); got != tc.wantFull {
				t.Errorf("NumFullLayers() = %d, want %d", got, tc.wantFull)
			}
			if got := topo.NumDenseLayers(); got != tc.wantDense {
				t.Errorf("NumDenseLayers() = %d, want %d", got, tc.wantDense)
			}
			if got := topo.NumMoELayers(); got != tc.wantMoE {
				t.Errorf("NumMoELayers() = %d, want %d", got, tc.wantMoE)
			}
			if topo.DType != tc.wantDType {
				t.Errorf("DType = %q, want %q", topo.DType, tc.wantDType)
			}
			if got := topo.DefaultTapLayers(); got != tc.wantTapLayers {
				t.Errorf("DefaultTapLayers() = %v, want %v", got, tc.wantTapLayers)
			}
		})
	}
}

func TestTopologyValidate(t *testing.T) {
	base, err := PresetTopology("small")
	if err != nil {
		t.Fatalf("PresetTopology(small): %v", err)
	}

	tests := []struct {
		name           string
		mutate         func(topo *Topology)
		wantErrContain string
	}{
		{
			name:   "valid_preset_small",
			mutate: func(topo *Topology) {},
		},
		{
			name: "unaligned_mxfp8_hidden_size",
			mutate: func(topo *Topology) {
				topo.HiddenSize = 250
			},
			wantErrContain: "divisible by 32",
		},
		{
			name: "unaligned_mxfp8_expert_inter_size",
			mutate: func(topo *Topology) {
				topo.MoE.ExpertInterSize = 250
			},
			wantErrContain: "moe.expert_inter_size",
		},
		{
			name: "invalid_gqa_head_divisibility",
			mutate: func(topo *Topology) {
				topo.NumAttentionHeads = 8
				topo.NumKeyValueHeads = 3
			},
			wantErrContain: "multiple of num_key_value_heads",
		},
		{
			name: "invalid_mxfp8_block_size",
			mutate: func(topo *Topology) {
				topo.Quant.BlockSize = 64
			},
			wantErrContain: "block_size 32",
		},
		{
			name: "invalid_draft_tap_layer",
			mutate: func(topo *Topology) {
				topo.Draft.TapLayers = []int{1, 2, 99}
			},
			wantErrContain: "draft tap layer",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			rawBytes, err := json.Marshal(base)
			if err != nil {
				t.Fatalf("marshal base: %v", err)
			}
			var clone Topology
			if err := json.Unmarshal(rawBytes, &clone); err != nil {
				t.Fatalf("unmarshal clone: %v", err)
			}
			tc.mutate(&clone)
			err = clone.Validate()
			if tc.wantErrContain == "" {
				if err != nil {
					t.Fatalf("Validate() unexpected error: %v", err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tc.wantErrContain) {
				t.Fatalf("Validate() error = %v, want substring %q", err, tc.wantErrContain)
			}
		})
	}
}

func TestExpectedTensorsEPSharding(t *testing.T) {
	topo, err := PresetTopology("small")
	if err != nil {
		t.Fatalf("PresetTopology(small): %v", err)
	}

	tests := []struct {
		name              string
		epRank            int
		epDegree          int
		wantExpertMin     int
		wantExpertMax     int
		wantRoutedCount   int
		wantScalePresence bool
	}{
		{
			name:              "ep1_full_experts",
			epRank:            0,
			epDegree:          1,
			wantExpertMin:     0,
			wantExpertMax:     7,
			wantRoutedCount:   3 * 8 * 6, // 3 MoE layers * 8 experts * 3 linear projections * 2 (weight + scale)
			wantScalePresence: true,
		},
		{
			name:              "ep4_rank0",
			epRank:            0,
			epDegree:          4,
			wantExpertMin:     0,
			wantExpertMax:     1,
			wantRoutedCount:   3 * 2 * 6, // 3 MoE layers * 2 experts/rank * 6 tensors
			wantScalePresence: true,
		},
		{
			name:              "ep4_rank2",
			epRank:            2,
			epDegree:          4,
			wantExpertMin:     4,
			wantExpertMax:     5,
			wantRoutedCount:   3 * 2 * 6,
			wantScalePresence: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			specs, err := topo.ExpectedTensors(tc.epRank, tc.epDegree)
			if err != nil {
				t.Fatalf("ExpectedTensors(%d, %d): %v", tc.epRank, tc.epDegree, err)
			}

			routedCount := 0
			scaleCount := 0
			minExp := 1 << 30
			maxExp := -1

			for _, s := range specs {
				if s.IsScale {
					scaleCount++
					if !strings.HasSuffix(s.Name, ".weight_scale") {
						t.Errorf("scale tensor %q missing .weight_scale suffix", s.Name)
					}
					if len(s.Shape) != 2 || s.Shape[1] != topo.HiddenSize/32 && s.Shape[1] != topo.IntermediateSize/32 && s.Shape[1] != topo.MoE.ExpertInterSize/32 {
						t.Errorf("unexpected scale tensor shape %v for %s", s.Shape, s.Name)
					}
				}
				if !s.Replicated {
					routedCount++
					if s.Expert < minExp {
						minExp = s.Expert
					}
					if s.Expert > maxExp {
						maxExp = s.Expert
					}
				}
			}

			if routedCount != tc.wantRoutedCount {
				t.Errorf("routed tensor count = %d, want %d", routedCount, tc.wantRoutedCount)
			}
			if minExp != tc.wantExpertMin || maxExp != tc.wantExpertMax {
				t.Errorf("expert range = [%d, %d], want [%d, %d]", minExp, maxExp, tc.wantExpertMin, tc.wantExpertMax)
			}
			if tc.wantScalePresence && scaleCount == 0 {
				t.Errorf("expected .weight_scale tensors for MXFP8 topology, got 0")
			}
		})
	}
}

func TestEstimateFootprintHybridKVAndEP(t *testing.T) {
	topo, err := PresetTopology("extended")
	if err != nil {
		t.Fatalf("PresetTopology(extended): %v", err)
	}

	const hbm128GiB = int64(128) << 30
	bf16EP1 := topo.EstimateFootprint(DTypeBF16, 1, 1, 32768, hbm128GiB)
	mxfp8EP4 := topo.EstimateFootprint(DTypeMXFP8, 4, 1, 32768, hbm128GiB)

	if bf16EP1.FitsInHBM {
		t.Errorf("expected BF16 EP=1 footprint (%d bytes) to exceed 128 GiB budget", bf16EP1.TotalBytesPerRank)
	}
	if !mxfp8EP4.FitsInHBM {
		t.Errorf("expected MXFP8 EP=4 footprint (%d bytes) to fit within 128 GiB budget", mxfp8EP4.TotalBytesPerRank)
	}
	if mxfp8EP4.RoutedBytesPerRank >= bf16EP1.RoutedBytesPerRank/4 {
		t.Errorf("MXFP8 EP=4 routed bytes (%d) should be ~8x smaller than BF16 EP=1 (%d)",
			mxfp8EP4.RoutedBytesPerRank, bf16EP1.RoutedBytesPerRank)
	}
	if mxfp8EP4.ScaleBytesPerRank <= 0 {
		t.Errorf("expected positive MXFP8 ScaleBytesPerRank, got %d", mxfp8EP4.ScaleBytesPerRank)
	}
	if mxfp8EP4.KVCacheBytes >= mxfp8EP4.KVCacheDenseEqBytes {
		t.Errorf("hybrid KV cache (%d) must be smaller than dense full-attention KV cache (%d)",
			mxfp8EP4.KVCacheBytes, mxfp8EP4.KVCacheDenseEqBytes)
	}
}

func TestRunInspectSubcommand(t *testing.T) {
	tmpDir := t.TempDir()
	cfgPath := filepath.Join(tmpDir, "config.json")
	cfgJSON := `{
		"hidden_size": 256,
		"intermediate_size": 1024,
		"num_hidden_layers": 4,
		"num_attention_heads": 8,
		"num_key_value_heads": 2,
		"head_dim": 32,
		"vocab_size": 4096,
		"sliding_window": 512,
		"global_attn_every_n_layers": 2,
		"num_experts": 8,
		"num_experts_per_tok": 2,
		"moe_intermediate_size": 256,
		"num_dense_layers": 1
	}`
	if err := os.WriteFile(cfgPath, []byte(cfgJSON), 0o644); err != nil {
		t.Fatalf("write temp config: %v", err)
	}

	var stdout, stderr bytes.Buffer
	code := run([]string{"inspect", "-config", cfgPath, "-ep", "4", "-dtype", "mxfp8", "-json"}, &stdout, &stderr)
	if code != 0 {
		t.Fatalf("run(inspect) exited %d, stderr=%s", code, stderr.String())
	}

	var out InspectOutput
	if err := json.Unmarshal(stdout.Bytes(), &out); err != nil {
		t.Fatalf("unmarshal inspect JSON output: %v", err)
	}
	if out.Topology.NumLayers != 4 || out.Footprint.EPDegree != 4 || out.Footprint.DType != DTypeMXFP8 {
		t.Errorf("unexpected inspect output: %+v", out.Footprint)
	}
	if out.ExpectedTensors <= 0 {
		t.Errorf("expected positive tensor count, got %d", out.ExpectedTensors)
	}
}
