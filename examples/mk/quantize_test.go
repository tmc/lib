package main

import (
	"bytes"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestFP8E4M3AndE8M0RoundTrip(t *testing.T) {
	cases := []struct {
		name     string
		in       float32
		wantByte uint8
		wantVal  float32
		isNaN    bool
	}{
		{name: "pos_zero", in: 0.0, wantByte: 0x00, wantVal: 0.0},
		{name: "neg_zero", in: float32(math.Copysign(0, -1)), wantByte: 0x80, wantVal: 0.0},
		{name: "one", in: 1.0, wantByte: 0x38, wantVal: 1.0},
		{name: "neg_two", in: -2.0, wantByte: 0xC0, wantVal: -2.0},
		{name: "max_normal_448", in: 448.0, wantByte: 0x7E, wantVal: 448.0},
		{name: "saturate_pos_overflow", in: 1024.0, wantByte: 0x7E, wantVal: 448.0},
		{name: "saturate_neg_overflow", in: -9999.0, wantByte: 0xFE, wantVal: -448.0},
		{name: "min_subnormal", in: 1.0 / 512.0, wantByte: 0x01, wantVal: 1.0 / 512.0},
		{name: "max_subnormal", in: 7.0 / 512.0, wantByte: 0x07, wantVal: 7.0 / 512.0},
		{name: "min_normal", in: 1.0 / 64.0, wantByte: 0x08, wantVal: 1.0 / 64.0},
		{name: "nan", in: float32(math.NaN()), wantByte: 0x7F, isNaN: true},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			b := EncodeFP8E4M3(tc.in)
			if b != tc.wantByte {
				t.Fatalf("EncodeFP8E4M3(%v) = 0x%02X, want 0x%02X", tc.in, b, tc.wantByte)
			}
			got := DecodeFP8E4M3(b)
			if tc.isNaN {
				if !math.IsNaN(float64(got)) {
					t.Fatalf("DecodeFP8E4M3(0x%02X) = %v, want NaN", b, got)
				}
				return
			}
			if got != tc.wantVal {
				t.Fatalf("DecodeFP8E4M3(0x%02X) = %v, want %v", b, got, tc.wantVal)
			}
		})
	}

	scaleCases := []struct {
		maxAbs  float32
		wantExp uint8
		wantSc  float32
	}{
		{maxAbs: 0.0, wantExp: 127, wantSc: 1.0},
		{maxAbs: 448.0, wantExp: 127, wantSc: 1.0},
		{maxAbs: 896.0, wantExp: 128, wantSc: 2.0},
		{maxAbs: 224.0, wantExp: 126, wantSc: 0.5},
	}
	for _, sc := range scaleCases {
		exp := EncodeE8M0Scale(sc.maxAbs)
		if exp != sc.wantExp {
			t.Fatalf("EncodeE8M0Scale(%v) = %d, want %d", sc.maxAbs, exp, sc.wantExp)
		}
		dec := DecodeE8M0Scale(exp)
		if dec != sc.wantSc {
			t.Fatalf("DecodeE8M0Scale(%d) = %v, want %v", exp, dec, sc.wantSc)
		}
	}
}

func TestMXFP8Block32QuantizeAndLinear(t *testing.T) {
	rows, cols := 32, 128
	weights := make([]float32, rows*cols)
	bf16Weights := make([]uint16, rows*cols)
	for i := range weights {
		v := float32(math.Sin(float64(i)*0.17))*3.2 + float32(math.Cos(float64(i)*0.03))*0.5
		weights[i] = v
		bf16Weights[i] = EncodeBF16(v)
	}

	qData, qScales, err := QuantizeBlock32MXFP8(weights)
	if err != nil {
		t.Fatalf("QuantizeBlock32MXFP8: %v", err)
	}
	deq, err := DequantizeMXFP8(qData, qScales)
	if err != nil {
		t.Fatalf("DequantizeMXFP8: %v", err)
	}
	cosSim, snrDB := ComputeCosineAndSNR(weights, deq)
	if cosSim < 0.999 {
		t.Fatalf("dequantize cosine similarity = %.6f, want >= 0.999", cosSim)
	}
	if snrDB < 28.0 {
		t.Fatalf("dequantize SNR = %.2f dB, want >= 28.0 dB", snrDB)
	}

	bfData, bfScales, err := QuantizeBF16ToMXFP8(bf16Weights)
	if err != nil {
		t.Fatalf("QuantizeBF16ToMXFP8: %v", err)
	}
	bfDeq, err := DequantizeMXFP8(bfData, bfScales)
	if err != nil {
		t.Fatalf("DequantizeMXFP8(BF16): %v", err)
	}
	bfCos, bfSNR := ComputeCosineAndSNR(weights, bfDeq)
	if bfCos < 0.999 || bfSNR < 28.0 {
		t.Fatalf("BF16->MXFP8 cosine=%.6f SNR=%.2f dB below threshold", bfCos, bfSNR)
	}

	x := make([]float32, cols)
	for i := range x {
		x[i] = float32(math.Cos(float64(i)*0.11)) * 1.25
	}
	refY := make([]float32, rows)
	for r := 0; r < rows; r++ {
		var sum float32
		for c := 0; c < cols; c++ {
			sum += weights[r*cols+c] * x[c]
		}
		refY[r] = sum
	}
	gotY, err := LinearMXFP8Ref(x, qData, qScales, rows, cols)
	if err != nil {
		t.Fatalf("LinearMXFP8Ref: %v", err)
	}
	linCos, linSNR := ComputeCosineAndSNR(refY, gotY)
	if linCos < 0.999 {
		t.Fatalf("LinearMXFP8Ref cosine = %.6f, want >= 0.999", linCos)
	}
	if linSNR < 28.0 {
		t.Fatalf("LinearMXFP8Ref SNR = %.2f dB, want >= 28.0 dB", linSNR)
	}
}

func TestStreamConvertAndParallelRankLoad(t *testing.T) {
	tmpDir := t.TempDir()
	inDir := filepath.Join(tmpDir, "in_f32")
	outDir := filepath.Join(tmpDir, "out_mxfp8")
	if err := os.MkdirAll(inDir, 0o755); err != nil {
		t.Fatalf("mkdir inDir: %v", err)
	}

	// Build a synthetic F32 checkpoint with 1 shared norm + 8 routed experts (64x128 each).
	var shardTensors []pendingTensor

	normFloats := make([]float32, 128)
	normBytes := make([]byte, len(normFloats)*4)
	for i := range normFloats {
		normFloats[i] = 1.0
		binary.LittleEndian.PutUint32(normBytes[i*4:], math.Float32bits(normFloats[i]))
	}
	shardTensors = append(shardTensors, pendingTensor{
		name:  "model.layers.0.input_layernorm.weight",
		dtype: "F32",
		shape: []int64{128},
		data:  normBytes,
	})

	for exp := 0; exp < 8; exp++ {
		elems := 64 * 128
		b := make([]byte, elems*4)
		for i := 0; i < elems; i++ {
			v := float32(math.Sin(float64(i+exp*17)*0.09)) * 2.0
			binary.LittleEndian.PutUint32(b[i*4:], math.Float32bits(v))
		}
		shardTensors = append(shardTensors, pendingTensor{
			name:  "model.layers.0.mlp.experts." + string(rune('0'+exp)) + ".up_proj.weight",
			dtype: "F32",
			shape: []int64{64, 128},
			data:  b,
		})
	}

	inShardPath := filepath.Join(inDir, "model-00001-of-00001.safetensors")
	if _, err := writeSafetensorsFile(inShardPath, shardTensors); err != nil {
		t.Fatalf("writeSafetensorsFile: %v", err)
	}

	ring, err := NewStagingRing(4, 64*1024)
	if err != nil {
		t.Fatalf("NewStagingRing: %v", err)
	}

	cStats, err := StreamConvertCheckpoint(StreamConvertOptions{
		InputDir:     inDir,
		OutputDir:    outDir,
		TargetFormat: "mxfp8",
		MaxShardMB:   1,
		Ring:         ring,
	})
	if err != nil {
		t.Fatalf("StreamConvertCheckpoint: %v", err)
	}
	if cStats.TensorsMXFP8 != 8 || cStats.TensorsBF16 != 1 {
		t.Fatalf("unexpected tensor conversion counts: %+v", cStats)
	}
	ratio := float64(cStats.InputBytes) / float64(cStats.OutputBytes)
	if ratio < 3.0 {
		t.Fatalf("expected >= 3.0x compression from F32 to MXFP8, got %.2fx (%d -> %d)",
			ratio, cStats.InputBytes, cStats.OutputBytes)
	}

	// Stream across EP=4 ranks; each rank should load the 1 shared norm + 2 owned experts (weight + scale = 4 tensors) = 5 tensors.
	loaded, rStats, err := StreamRankShardsParallel(outDir, 1, 4, 4, ring)
	if err != nil {
		t.Fatalf("StreamRankShardsParallel: %v", err)
	}
	if len(loaded) != 5 {
		t.Fatalf("expected 5 loaded tensors for epRank=1/4, got %d (stats=%+v)", len(loaded), rStats)
	}
	if rStats.SkippedTensorCount != 12 {
		t.Fatalf("expected 12 skipped expert tensors for epRank=1/4, got %d", rStats.SkippedTensorCount)
	}

	// Verify fail-stop preflight detection on a truncated shard.
	badDir := filepath.Join(tmpDir, "bad_mxfp8")
	if err := os.MkdirAll(badDir, 0o755); err != nil {
		t.Fatalf("mkdir badDir: %v", err)
	}
	outShardPath := filepath.Join(outDir, "model-00001-of-00001.safetensors")
	rawShard, err := os.ReadFile(outShardPath)
	if err != nil {
		t.Fatalf("ReadFile: %v", err)
	}
	truncPath := filepath.Join(badDir, "model-00001-of-00001.safetensors")
	if err := os.WriteFile(truncPath, rawShard[:len(rawShard)-16], 0o644); err != nil {
		t.Fatalf("WriteFile truncated: %v", err)
	}
	if _, _, err := StreamRankShardsParallel(badDir, 0, 4, 2, ring); err == nil {
		t.Fatalf("expected fail-stop error on truncated safetensors shard, got nil")
	}
}

func TestQuantizeCLI(t *testing.T) {
	var stdout, stderr bytes.Buffer
	if err := runQuantizeCmd([]string{"-synthetic-demo"}, &stdout, &stderr); err != nil {
		t.Fatalf("runQuantizeCmd(-synthetic-demo) failed: %v (stderr=%s)", err, stderr.String())
	}
	out := stdout.String()
	if !strings.Contains(out, "MXFP8 Synthetic Demo") || !strings.Contains(out, "Linear SNR") {
		t.Fatalf("unexpected CLI output:\n%s", out)
	}
}
