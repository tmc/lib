package main

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

type synthTensor struct {
	name  string
	dtype string
	shape []int
	data  []byte
}

func writeSynthSafetensors(t *testing.T, path string, tensors []synthTensor) {
	t.Helper()
	hdr := make(map[string]any, len(tensors))
	var payload []byte
	for _, st := range tensors {
		start := int64(len(payload))
		payload = append(payload, st.data...)
		end := int64(len(payload))
		hdr[st.name] = nativeSTEntry{
			DType:       st.dtype,
			Shape:       st.shape,
			DataOffsets: [2]int64{start, end},
		}
	}
	hdrBytes, err := json.Marshal(hdr)
	if err != nil {
		t.Fatalf("marshal header: %v", err)
	}
	f, err := os.Create(path)
	if err != nil {
		t.Fatalf("create %s: %v", path, err)
	}
	defer f.Close()
	if err := binary.Write(f, binary.LittleEndian, uint64(len(hdrBytes))); err != nil {
		t.Fatalf("write header len: %v", err)
	}
	if _, err := f.Write(hdrBytes); err != nil {
		t.Fatalf("write header: %v", err)
	}
	if _, err := f.Write(payload); err != nil {
		t.Fatalf("write payload: %v", err)
	}
}

func encodeBF16Slice(vals []float32) []byte {
	out := make([]byte, len(vals)*2)
	for i, v := range vals {
		bits := math.Float32bits(v)
		binary.LittleEndian.PutUint16(out[2*i:], uint16(bits>>16))
	}
	return out
}

func encodeF32Slice(vals []float32) []byte {
	out := make([]byte, len(vals)*4)
	for i, v := range vals {
		binary.LittleEndian.PutUint32(out[4*i:], math.Float32bits(v))
	}
	return out
}

func TestNativeFP8ConfigSchemas(t *testing.T) {
	tests := []struct {
		name      string
		json      string
		wantFmt   NativeQuantFormat
		wantBR    int
		wantBC    int
		wantGroup int
	}{
		{
			name: "qwen3_coder_next_fp8_top_level",
			json: `{
				"model_type": "qwen3_next",
				"quantization_config": {
					"quant_method": "fp8",
					"activation_scheme": "dynamic",
					"weight_block_size": [128, 128],
					"modules_to_not_convert": ["lm_head", "model.embed_tokens"]
				}
			}`,
			wantFmt: NativeQuantBlockFP8,
			wantBR:  128,
			wantBC:  128,
		},
		{
			name: "qwen3_8_27b_fp8_nested_no_block_size",
			json: `{
				"model_type": "qwen3_5",
				"text_config": {
					"quantization_config": {
						"quant_method": "fp8",
						"fmt": "e4m3",
						"activation_scheme": "dynamic"
					}
				}
			}`,
			wantFmt: NativeQuantPerTensorFP8,
		},
		{
			name: "nvidia_qwen3_5_122b_nvfp4_compressed_tensors",
			json: `{
				"model_type": "qwen3_5_moe",
				"quantization_config": {
					"config_groups": {
						"group_0": {
							"weights": {"dynamic": false, "num_bits": 4, "type": "float", "group_size": 16},
							"targets": ["Linear"]
						}
					},
					"ignore": ["lm_head"]
				}
			}`,
			wantFmt:   NativeQuantNVFP4,
			wantGroup: 16,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := ParseNativeQuantConfig([]byte(tc.json))
			if err != nil {
				t.Fatalf("ParseNativeQuantConfig: %v", err)
			}
			if got.Format != tc.wantFmt {
				t.Errorf("Format = %q, want %q", got.Format, tc.wantFmt)
			}
			if got.WeightBlockRows != tc.wantBR || got.WeightBlockCols != tc.wantBC {
				t.Errorf("block = [%d,%d], want [%d,%d]", got.WeightBlockRows, got.WeightBlockCols, tc.wantBR, tc.wantBC)
			}
			if got.GroupSize != tc.wantGroup {
				t.Errorf("GroupSize = %d, want %d", got.GroupSize, tc.wantGroup)
			}
		})
	}
}

func TestNativeFP8BlockLoadAndDequant(t *testing.T) {
	dir := t.TempDir()

	// Real Qwen3.8-27B-FP8 style: nested quantization_config without weight_block_size,
	// block size [2, 2] inferred from weight [4, 4] and BF16 weight_scale_inv [2, 2].
	cfgJSON := `{
		"model_type": "qwen3_5",
		"quantization_config": {"quant_method": "fp8", "fmt": "e4m3", "activation_scheme": "dynamic"}
	}`
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(cfgJSON), 0o600); err != nil {
		t.Fatal(err)
	}

	rawVals := []float32{
		1.0, -2.0, 0.5, 1.5,
		3.0, -0.5, 2.0, -4.0,
		0.25, 0.75, -1.0, 2.0,
		-3.0, 4.0, 1.0, -0.5,
	}
	wBytes := make([]byte, len(rawVals))
	for i, v := range rawVals {
		wBytes[i] = EncodeFP8E4M3(v)
	}
	scales := []float32{0.5, 2.0, 4.0, 0.25}
	normBytes := encodeBF16Slice([]float32{1.0, 1.0, 1.0, 1.0})

	writeSynthSafetensors(t, filepath.Join(dir, "model-00001-of-00001.safetensors"), []synthTensor{
		{name: "model.layers.0.input_layernorm.weight", dtype: "BF16", shape: []int{4}, data: normBytes},
		{name: "model.layers.0.mlp.gate_proj.weight", dtype: "F8_E4M3", shape: []int{4, 4}, data: wBytes},
		{name: "model.layers.0.mlp.gate_proj.weight_scale_inv", dtype: "BF16", shape: []int{2, 2}, data: encodeBF16Slice(scales)},
	})
	idxJSON := `{
		"weight_map": {
			"model.layers.0.input_layernorm.weight": "model-00001-of-00001.safetensors",
			"model.layers.0.mlp.gate_proj.weight": "model-00001-of-00001.safetensors",
			"model.layers.0.mlp.gate_proj.weight_scale_inv": "model-00001-of-00001.safetensors"
		}
	}`
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors.index.json"), []byte(idxJSON), 0o600); err != nil {
		t.Fatal(err)
	}

	rep, err := DetectNativeQuantCheckpoint(dir)
	if err != nil {
		t.Fatalf("DetectNativeQuantCheckpoint: %v", err)
	}
	if rep.DetectedFormat != NativeQuantBlockFP8 {
		t.Fatalf("DetectedFormat = %q, want %q", rep.DetectedFormat, NativeQuantBlockFP8)
	}
	if rep.QuantizedCount != 1 || rep.UnquantizedCount != 1 {
		t.Fatalf("counts = (q=%d, u=%d), want (1, 1)", rep.QuantizedCount, rep.UnquantizedCount)
	}
	spec := rep.Layers[0]
	if spec.BlockRows != 2 || spec.BlockCols != 2 {
		t.Fatalf("inferred block = [%d,%d], want [2,2]", spec.BlockRows, spec.BlockCols)
	}
	// Stored: 16 (weight) + 8 (BF16 scales) + 8 (norm) = 32; Equiv BF16: 32 (weight) + 8 (norm) = 40.
	if rep.TotalStoredBytes != 32 || rep.EquivalentBF16Bytes != 40 {
		t.Fatalf("bytes stored=%d equivBF16=%d, want 32 / 40", rep.TotalStoredBytes, rep.EquivalentBF16Bytes)
	}

	layer, err := LoadNativeQuantLayer(dir, "model.layers.0.mlp.gate_proj.weight")
	if err != nil {
		t.Fatalf("LoadNativeQuantLayer: %v", err)
	}
	got, err := layer.DequantToF32()
	if err != nil {
		t.Fatalf("DequantToF32: %v", err)
	}
	for r := 0; r < 4; r++ {
		for c := 0; c < 4; c++ {
			want := rawVals[r*4+c] * scales[(r/2)*2+(c/2)]
			if math.Abs(float64(got[r*4+c]-want)) > 1e-6 {
				t.Errorf("pos [%d,%d]: got %g, want %g", r, c, got[r*4+c], want)
			}
		}
	}
}

func TestNativeFP8NVFP4LoadAndDequant(t *testing.T) {
	dir := t.TempDir()

	// Real nvidia/Qwen3.5-122B-A10B-NVFP4 + RadixArk/Qwen3.8-27B-NVFP4 layout:
	// U8 packed [rows, cols/2], F8_E4M3 weight_scale [rows, cols/16], F32 scalar weight_scale_2,
	// plus a mixed-precision per-tensor F8_E4M3 layer in the same checkpoint.
	cfgJSON := `{
		"model_type": "qwen3_5_moe",
		"quantization_config": {
			"config_groups": {
				"group_0": {
					"weights": {"dynamic": false, "num_bits": 4, "type": "float", "group_size": 16}
				}
			}
		}
	}`
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(cfgJSON), 0o600); err != nil {
		t.Fatal(err)
	}

	const rows, cols = 2, 32
	// Pack 32 nibbles per row (16 bytes/row).
	nibbles := make([]byte, rows*cols)
	packed := make([]byte, rows*(cols/2))
	for r := 0; r < rows; r++ {
		for c := 0; c < cols; c++ {
			nibbles[r*cols+c] = byte((r*7 + c) & 0x0F)
		}
		for j := 0; j < cols/2; j++ {
			packed[r*(cols/2)+j] = (nibbles[r*cols+2*j] & 0x0F) | ((nibbles[r*cols+2*j+1] & 0x0F) << 4)
		}
	}
	// 2 groups per row (32 / 16 = 2), stored in F8_E4M3.
	blockScaleVals := []float32{0.5, 2.0, 1.5, 4.0}
	blockScaleBytes := make([]byte, len(blockScaleVals))
	for i, v := range blockScaleVals {
		blockScaleBytes[i] = EncodeFP8E4M3(v)
	}
	const globalScale float32 = 0.25

	// Also include one per-tensor FP8 layer (mixed precision, as in RadixArk Qwen3.8-27B-NVFP4).
	fp8Mixed := []byte{EncodeFP8E4M3(2.0), EncodeFP8E4M3(-3.0), EncodeFP8E4M3(0.5), EncodeFP8E4M3(1.0)}

	writeSynthSafetensors(t, filepath.Join(dir, "model.safetensors"), []synthTensor{
		{name: "model.layers.0.mlp.down_proj.weight", dtype: "U8", shape: []int{rows, cols / 2}, data: packed},
		{name: "model.layers.0.mlp.down_proj.weight_scale", dtype: "F8_E4M3", shape: []int{rows, cols / 16}, data: blockScaleBytes},
		{name: "model.layers.0.mlp.down_proj.weight_scale_2", dtype: "F32", shape: []int{}, data: encodeF32Slice([]float32{globalScale})},
		{name: "model.layers.0.mlp.down_proj.input_scale", dtype: "F32", shape: []int{}, data: encodeF32Slice([]float32{0.125})},
		{name: "model.layers.0.linear_attn.out_proj.weight", dtype: "F8_E4M3", shape: []int{2, 2}, data: fp8Mixed},
		{name: "model.layers.0.linear_attn.out_proj.weight_scale", dtype: "F32", shape: []int{}, data: encodeF32Slice([]float32{0.5})},
	})

	rep, err := DetectNativeQuantCheckpoint(dir)
	if err != nil {
		t.Fatalf("DetectNativeQuantCheckpoint: %v", err)
	}
	if rep.DetectedFormat != NativeQuantNVFP4 {
		t.Fatalf("DetectedFormat = %q, want %q", rep.DetectedFormat, NativeQuantNVFP4)
	}
	if rep.QuantizedCount != 2 {
		t.Fatalf("QuantizedCount = %d, want 2", rep.QuantizedCount)
	}
	// NVFP4 weight=32B (equiv BF16=128B), FP8 mixed=4B (equiv BF16=8B) -> compression > 2.5x.
	if rep.EquivalentBF16Bytes != 136 {
		t.Fatalf("EquivalentBF16Bytes = %d, want 136", rep.EquivalentBF16Bytes)
	}
	if rep.CompressionRatio <= 2.0 {
		t.Fatalf("CompressionRatio = %.2f, want > 2.0", rep.CompressionRatio)
	}

	nvLayer, err := LoadNativeQuantLayer(dir, "model.layers.0.mlp.down_proj.weight")
	if err != nil {
		t.Fatalf("LoadNativeQuantLayer(nvfp4): %v", err)
	}
	if nvLayer.Scale2 != globalScale || nvLayer.InputScale != 0.125 {
		t.Fatalf("scales = (scale2=%g, input=%g), want (%g, 0.125)", nvLayer.Scale2, nvLayer.InputScale, globalScale)
	}
	got, err := nvLayer.DequantToF32()
	if err != nil {
		t.Fatalf("DequantToF32(nvfp4): %v", err)
	}
	for r := 0; r < rows; r++ {
		for c := 0; c < cols; c++ {
			want := DecodeFP4E2M1(nibbles[r*cols+c]) * blockScaleVals[r*2+(c/16)] * globalScale
			if math.Abs(float64(got[r*cols+c]-want)) > 1e-6 {
				t.Errorf("nvfp4 [%d,%d]: got %g, want %g", r, c, got[r*cols+c], want)
			}
		}
	}

	fp8Layer, err := LoadNativeQuantLayer(dir, "model.layers.0.linear_attn.out_proj.weight")
	if err != nil {
		t.Fatalf("LoadNativeQuantLayer(fp8): %v", err)
	}
	gotFP8, err := fp8Layer.DequantToF32()
	if err != nil {
		t.Fatalf("DequantToF32(fp8): %v", err)
	}
	wantFP8 := []float32{1.0, -1.5, 0.25, 0.5}
	for i, w := range wantFP8 {
		if math.Abs(float64(gotFP8[i]-w)) > 1e-6 {
			t.Errorf("fp8[%d]: got %g, want %g", i, gotFP8[i], w)
		}
	}

	bf16, spec, err := LoadNativeQuantToBF16(dir, "model.layers.0.mlp.down_proj.weight")
	if err != nil {
		t.Fatalf("LoadNativeQuantToBF16: %v", err)
	}
	if spec.Rows != rows || spec.Cols != cols || len(bf16) != rows*cols {
		t.Fatalf("bf16 len=%d spec=[%d,%d], want %d", len(bf16), spec.Rows, spec.Cols, rows*cols)
	}
	for i, b := range bf16 {
		gotVal := math.Float32frombits(uint32(b) << 16)
		if math.Abs(float64(gotVal-got[i])) > 1e-2 {
			t.Errorf("bf16[%d]: got %g, want ~%g", i, gotVal, got[i])
			break
		}
	}
}

func TestNativeFP8ValidationErrors(t *testing.T) {
	tests := []struct {
		name    string
		cfg     string
		tensors []synthTensor
		wantErr string
	}{
		{
			name: "fp8_missing_scale",
			cfg:  `{"quantization_config":{"quant_method":"fp8","weight_block_size":[2,2]}}`,
			tensors: []synthTensor{
				{name: "model.layers.0.mlp.up_proj.weight", dtype: "F8_E4M3", shape: []int{4, 4}, data: make([]byte, 16)},
			},
			wantErr: "missing weight_scale_inv or weight_scale",
		},
		{
			name: "fp8_block_shape_mismatch",
			cfg:  `{"quantization_config":{"quant_method":"fp8","weight_block_size":[2,2]}}`,
			tensors: []synthTensor{
				{name: "model.layers.0.mlp.up_proj.weight", dtype: "F8_E4M3", shape: []int{4, 4}, data: make([]byte, 16)},
				{name: "model.layers.0.mlp.up_proj.weight_scale_inv", dtype: "BF16", shape: []int{3, 2}, data: make([]byte, 12)},
			},
			wantErr: "mismatches",
		},
		{
			name: "nvfp4_scale_shape_mismatch",
			cfg:  `{"quantization_config":{"config_groups":{"g":{"weights":{"num_bits":4,"type":"float","group_size":16}}}}}`,
			tensors: []synthTensor{
				{name: "model.layers.0.mlp.down_proj.weight", dtype: "U8", shape: []int{2, 16}, data: make([]byte, 32)},
				{name: "model.layers.0.mlp.down_proj.weight_scale", dtype: "F8_E4M3", shape: []int{2, 4}, data: make([]byte, 8)},
			},
			wantErr: "mismatches",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(tc.cfg), 0o600); err != nil {
				t.Fatal(err)
			}
			writeSynthSafetensors(t, filepath.Join(dir, "model.safetensors"), tc.tensors)
			_, err := DetectNativeQuantCheckpoint(dir)
			if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("err = %v, want substring %q", err, tc.wantErr)
			}
		})
	}
}
