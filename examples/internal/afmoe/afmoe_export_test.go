package afmoe

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/host/safetensors"
)

type afmoeExportDevice struct {
	allocFail int
	writeFail int
	writes    int
	buffers   []*afmoeExportBuf
	freed     []string
}

type afmoeExportBuf struct {
	name string
	data []byte
	log  *[]string
}

func (b *afmoeExportBuf) Ptr() driver.DevicePtr { return 1 }

func (b *afmoeExportBuf) Close() error {
	*b.log = append(*b.log, b.name)
	return nil
}

func newAfmoeExportDevice() *afmoeExportDevice {
	return &afmoeExportDevice{}
}

func (d *afmoeExportDevice) alloc(n int, dtype weightDType) (deviceWeight, error) {
	if len(d.buffers)+1 == d.allocFail {
		d.buffers = append(d.buffers, nil)
		return deviceWeight{}, errAfmoeTest
	}
	esize := map[weightDType]int{
		weightF32:        4,
		weightBF16:       2,
		weightMXFP8:      1,
		weightMXFP8Scale: 1,
	}[dtype]
	if esize == 0 {
		return deviceWeight{}, fmt.Errorf("unknown dtype %q", dtype)
	}
	b := &afmoeExportBuf{
		name: fmt.Sprintf("b%d", len(d.buffers)),
		data: make([]byte, n*esize),
		log:  &d.freed,
	}
	d.buffers = append(d.buffers, b)
	return deviceWeight{buf: b, dtype: dtype}, nil
}

func (d *afmoeExportDevice) write(dst deviceBuffer, off int, src []byte) error {
	d.writes++
	if d.writes == d.writeFail {
		return errAfmoeTest
	}
	b, ok := dst.(*afmoeExportBuf)
	if !ok {
		return fmt.Errorf("unexpected buffer %T", dst)
	}
	if off < 0 || off+len(src) > len(b.data) {
		return fmt.Errorf("write overflow %d+%d > %d", off, len(src), len(b.data))
	}
	copy(b.data[off:], src)
	return nil
}

func afmoeExportBufBytes(w deviceWeight) []byte {
	if b, ok := w.buf.(*afmoeExportBuf); ok {
		return b.data
	}
	return nil
}

// syntheticAfmoeFP32Checkpoint writes a complete multi-shard FP32 AFMoE
// checkpoint (with 1 dense layer and 1 MoE layer, 2 experts, width 64 so every
// 2D matrix is a multiple of 32 columns) to a temporary directory.
func syntheticAfmoeFP32Checkpoint(t *testing.T) (string, *afmoeConfig, map[string][]float32) {
	t.Helper()
	dir := t.TempDir()
	cfg := &afmoeConfig{
		ModelConfig: ModelConfig{
			ModelType:         "afmoe",
			HiddenSize:        64,
			IntermediateSize:  128,
			NumHiddenLayers:   2,
			NumAttentionHeads: 2,
			NumKeyValueHeads:  1,
			ExplicitHeadDim:   32,
			VocabSize:         96,
			MaxSeqLen:         2048,
			RmsNormEps:        1e-5,
			RopeTheta:         10000,
		},
		DType:                  "float32",
		LayerTypes:             []string{"sliding_attention", "full_attention"},
		SlidingWindow:          256,
		GlobalAttnEveryNLayers: 2,
		NumDenseLayers:         1,
		MoEIntermediateSize:    64,
		NumExperts:             2,
		NumExpertsPerTok:       1,
		NumSharedExperts:       1,
		NumExpertGroups:        1,
		NumLimitedGroups:       1,
		NGroup:                 1,
		TopKGroup:              1,
		MupEnabled:             true,
		RouteNorm:              true,
		RouteScale:             2.826,
		ScoreFunc:              "sigmoid",
		HiddenAct:              "silu",
		TieWordEmbeddings:      false,
		AttentionDropout:       0,
	}

	rawCfg := map[string]any{
		"model_type":                 cfg.ModelType,
		"dtype":                      cfg.DType,
		"hidden_size":                cfg.HiddenSize,
		"intermediate_size":          cfg.IntermediateSize,
		"num_hidden_layers":          cfg.NumHiddenLayers,
		"num_attention_heads":        cfg.NumAttentionHeads,
		"num_key_value_heads":        cfg.NumKeyValueHeads,
		"head_dim":                   cfg.ExplicitHeadDim,
		"vocab_size":                 cfg.VocabSize,
		"max_position_embeddings":    cfg.MaxSeqLen,
		"rms_norm_eps":               cfg.RmsNormEps,
		"rope_theta":                 cfg.RopeTheta,
		"layer_types":                cfg.LayerTypes,
		"sliding_window":             cfg.SlidingWindow,
		"global_attn_every_n_layers": cfg.GlobalAttnEveryNLayers,
		"num_dense_layers":           cfg.NumDenseLayers,
		"moe_intermediate_size":      cfg.MoEIntermediateSize,
		"num_experts":                cfg.NumExperts,
		"num_experts_per_tok":        cfg.NumExpertsPerTok,
		"num_shared_experts":         cfg.NumSharedExperts,
		"num_expert_groups":          cfg.NumExpertGroups,
		"num_limited_groups":         cfg.NumLimitedGroups,
		"n_group":                    cfg.NGroup,
		"topk_group":                 cfg.TopKGroup,
		"mup_enabled":                cfg.MupEnabled,
		"route_norm":                 cfg.RouteNorm,
		"route_scale":                cfg.RouteScale,
		"score_func":                 cfg.ScoreFunc,
		"hidden_act":                 cfg.HiddenAct,
		"tie_word_embeddings":        cfg.TieWordEmbeddings,
		"attention_dropout":          cfg.AttentionDropout,
	}
	cfgJSON, err := json.MarshalIndent(rawCfg, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), cfgJSON, 0o644); err != nil {
		t.Fatal(err)
	}

	specs := cfg.tensors()
	golden := make(map[string][]float32, len(specs))
	var shard1, shard2 []safetensors.Tensor
	weightMap := make(map[string]string, len(specs))
	mid := len(specs) / 2

	for idx, spec := range specs {
		n := 1
		for _, d := range spec.Shape {
			n *= d
		}
		vals := make([]float32, n)
		for i := range vals {
			// Deterministic non-zero values with exact and non-exact mantissas.
			phase := float64((idx*37 + i*13) % 97)
			vals[i] = float32(math.Sin(phase+0.25)*1.75 + 0.125)
		}
		golden[spec.Name] = vals
		data, err := safetensors.EncodeFloat32(safetensors.F32, vals)
		if err != nil {
			t.Fatal(err)
		}
		st := safetensors.Tensor{
			Name:  spec.Name,
			Dtype: safetensors.F32,
			Shape: slices.Clone(spec.Shape),
			Data:  data,
		}
		if idx < mid {
			shard1 = append(shard1, st)
			weightMap[spec.Name] = "model-00001-of-00002.safetensors"
		} else {
			shard2 = append(shard2, st)
			weightMap[spec.Name] = "model-00002-of-00002.safetensors"
		}
	}

	if err := safetensors.WriteFile(filepath.Join(dir, "model-00001-of-00002.safetensors"), shard1, nil); err != nil {
		t.Fatal(err)
	}
	if err := safetensors.WriteFile(filepath.Join(dir, "model-00002-of-00002.safetensors"), shard2, nil); err != nil {
		t.Fatal(err)
	}
	idxJSON, err := json.MarshalIndent(map[string]any{"weight_map": weightMap}, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, safetensors.IndexFile), idxJSON, 0o644); err != nil {
		t.Fatal(err)
	}
	return dir, cfg, golden
}

func TestAfmoeExportAndQualifyRoundTrip(t *testing.T) {
	srcDir, cfg, golden := syntheticAfmoeFP32Checkpoint(t)
	specs := cfg.tensors()

	// 1. Qualify the original FP32 sharded checkpoint.
	fp32Receipt, err := QualifyAfmoeCheckpoint(srcDir)
	if err != nil {
		t.Fatalf("QualifyAfmoeCheckpoint(fp32): %v", err)
	}
	if fp32Receipt.Format != AfmoeFormatFP32 || fp32Receipt.ShardCount != 2 || fp32Receipt.LogicalTensors != len(specs) || !fp32Receipt.AllFinite {
		t.Fatalf("unexpected fp32 qualification receipt: %+v", fp32Receipt)
	}

	// 2. Export FP32 -> pre-converted BF16 across multiple shards (maxShardBytes = 32 KiB).
	bf16Dir := filepath.Join(t.TempDir(), "bf16-sharded")
	bf16Manifest, err := ExportAfmoeCheckpoint(srcDir, bf16Dir, AfmoeFormatBF16, 32<<10)
	if err != nil {
		t.Fatalf("ExportAfmoeCheckpoint(bf16): %v", err)
	}
	if bf16Manifest.SourceFormat != AfmoeFormatFP32 || bf16Manifest.TargetFormat != AfmoeFormatBF16 {
		t.Fatalf("unexpected bf16 manifest formats: %+v", bf16Manifest)
	}
	if bf16Manifest.ShardCount < 2 || !bf16Manifest.AllFinite || bf16Manifest.TargetTotalBytes*2 != bf16Manifest.SourceTotalBytes {
		t.Fatalf("unexpected bf16 manifest accounting: shards=%d target=%d source=%d", bf16Manifest.ShardCount, bf16Manifest.TargetTotalBytes, bf16Manifest.SourceTotalBytes)
	}

	bf16Receipt, err := QualifyAfmoeCheckpointDir(bf16Dir)
	if err != nil {
		t.Fatalf("QualifyAfmoeCheckpointDir(bf16): %v", err)
	}
	if !bf16Receipt.ManifestVerified || bf16Receipt.Format != AfmoeFormatBF16 || bf16Receipt.MinCosineSim < 0.9999 {
		t.Fatalf("unexpected bf16 receipt: %+v", bf16Receipt)
	}

	// Verify safetensors.OpenSharded + StreamAfmoeCheckpointConverted on exported BF16.
	bf16Ck, err := safetensors.OpenSharded(bf16Dir)
	if err != nil {
		t.Fatalf("OpenSharded(bf16): %v", err)
	}
	t.Cleanup(func() {
		if err := bf16Ck.Close(); err != nil {
			t.Error(err)
		}
	})
	devBF16 := newAfmoeExportDevice()
	wBF16, err := StreamAfmoeCheckpointConverted(bf16Ck, specs, AfmoeFormatBF16, make([]byte, 256), devBF16.alloc, devBF16.write)
	if err != nil {
		t.Fatalf("StreamAfmoeCheckpointConverted(bf16): %v", err)
	}
	for _, spec := range specs {
		gotW, ok := wBF16.Tensors[spec.Name]
		if !ok {
			t.Fatalf("missing streamed BF16 tensor %s", spec.Name)
		}
		orig := golden[spec.Name]
		raw := afmoeExportBufBytes(gotW)
		if len(spec.Shape) == 1 {
			if gotW.dtype != weightF32 || len(raw) != len(orig)*4 {
				t.Fatalf("1D tensor %s: dtype=%s len=%d", spec.Name, gotW.dtype, len(raw))
			}
			for i, wantV := range orig {
				wantRounded := safetensors.BFloat16ToFloat32(safetensors.Float32ToBFloat16(wantV))
				gotV := math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
				if gotV != wantRounded {
					t.Fatalf("1D tensor %s[%d]: got %v, want %v", spec.Name, i, gotV, wantRounded)
				}
			}
		} else {
			if gotW.dtype != weightBF16 || len(raw) != len(orig)*2 {
				t.Fatalf("2D tensor %s: dtype=%s len=%d", spec.Name, gotW.dtype, len(raw))
			}
			for i, wantV := range orig {
				wantBits := safetensors.Float32ToBFloat16(wantV)
				gotBits := binary.LittleEndian.Uint16(raw[i*2:])
				if gotBits != wantBits {
					t.Fatalf("2D tensor %s[%d]: bits %#04x, want %#04x", spec.Name, i, gotBits, wantBits)
				}
			}
		}
	}
	if err := wBF16.Free(); err != nil {
		t.Fatal(err)
	}

	// 3. Export FP32 -> pre-converted MXFP8 across multiple shards (maxShardBytes = 24 KiB).
	mxfp8Dir := filepath.Join(t.TempDir(), "mxfp8-sharded")
	mxfp8Manifest, err := ExportAfmoeConvertedCheckpoint(srcDir, mxfp8Dir, AfmoeFormatMXFP8, 24<<10)
	if err != nil {
		t.Fatalf("ExportAfmoeConvertedCheckpoint(mxfp8): %v", err)
	}
	if mxfp8Manifest.TargetFormat != AfmoeFormatMXFP8 || mxfp8Manifest.ShardCount < 2 || !mxfp8Manifest.AllFinite {
		t.Fatalf("unexpected mxfp8 manifest: %+v", mxfp8Manifest)
	}
	if mxfp8Manifest.MinCosineSim < 0.99 || mxfp8Manifest.MinSNRdB < 20.0 {
		t.Fatalf("mxfp8 fidelity below threshold: cosine=%f snr=%f dB", mxfp8Manifest.MinCosineSim, mxfp8Manifest.MinSNRdB)
	}

	mxfp8Receipt, err := QualifyAfmoeCheckpoint(mxfp8Dir)
	if err != nil {
		t.Fatalf("QualifyAfmoeCheckpoint(mxfp8): %v", err)
	}
	if !mxfp8Receipt.ManifestVerified || mxfp8Receipt.Format != AfmoeFormatMXFP8 || mxfp8Receipt.ScaleTensors == 0 {
		t.Fatalf("unexpected mxfp8 receipt: %+v", mxfp8Receipt)
	}
	if mxfp8Receipt.PhysicalTensors != mxfp8Receipt.LogicalTensors+mxfp8Receipt.ScaleTensors {
		t.Fatalf("mxfp8 tensor count mismatch: physical=%d logical=%d scales=%d", mxfp8Receipt.PhysicalTensors, mxfp8Receipt.LogicalTensors, mxfp8Receipt.ScaleTensors)
	}

	// Verify safetensors.OpenSharded + StreamAfmoeCheckpointConverted on exported MXFP8.
	mxfp8Ck, err := safetensors.OpenSharded(mxfp8Dir)
	if err != nil {
		t.Fatalf("OpenSharded(mxfp8): %v", err)
	}
	t.Cleanup(func() {
		if err := mxfp8Ck.Close(); err != nil {
			t.Error(err)
		}
	})
	devMX := newAfmoeExportDevice()
	wMX, err := StreamAfmoeCheckpointConverted(mxfp8Ck, specs, AfmoeFormatMXFP8, make([]byte, 512), devMX.alloc, devMX.write)
	if err != nil {
		t.Fatalf("StreamAfmoeCheckpointConverted(mxfp8): %v", err)
	}
	for _, spec := range specs {
		orig := golden[spec.Name]
		if len(spec.Shape) == 1 {
			// 1D norm/bias tensors in MXFP8 export stay exact FP32.
			gotW := wMX.Tensors[spec.Name]
			raw := afmoeExportBufBytes(gotW)
			for i, wantV := range orig {
				gotV := math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
				if gotV != wantV {
					t.Fatalf("mxfp8 1D tensor %s[%d]: got %v, want exact %v", spec.Name, i, gotV, wantV)
				}
			}
			continue
		}
		dataW, ok := wMX.Tensors[spec.Name]
		if !ok || dataW.dtype != weightMXFP8 {
			t.Fatalf("missing or wrong dtype for mxfp8 data tensor %s", spec.Name)
		}
		scaleName := afmoeScaleTensorName(spec.Name)
		scaleW, sok := wMX.Tensors[scaleName]
		if !sok || scaleW.dtype != weightMXFP8Scale {
			t.Fatalf("missing or wrong dtype for mxfp8 scale tensor %s", scaleName)
		}
		dataBytes := afmoeExportBufBytes(dataW)
		scaleBytes := afmoeExportBufBytes(scaleW)
		if len(dataBytes) != len(orig) || len(scaleBytes) != len(orig)/afmoeMXFP8BlockSize {
			t.Fatalf("mxfp8 %s lengths: data=%d scale=%d orig=%d", spec.Name, len(dataBytes), len(scaleBytes), len(orig))
		}
		var stats afmoeQuantStats
		var deq [afmoeMXFP8BlockSize]float32
		numBlocks := len(scaleBytes)
		for b := 0; b < numBlocks; b++ {
			if err := DequantizeAfmoeMXFP8Block(&deq, dataBytes[b*32:(b+1)*32], scaleBytes[b]); err != nil {
				t.Fatalf("dequantize %s block %d: %v", spec.Name, b, err)
			}
			for i := 0; i < afmoeMXFP8BlockSize; i++ {
				stats.observe(orig[b*32+i], deq[i])
			}
		}
		cos, snr := stats.finalize()
		if cos < 0.99 || snr < 20.0 {
			t.Fatalf("round-trip %s: cos=%f snr=%f", spec.Name, cos, snr)
		}
	}
	if err := wMX.Free(); err != nil {
		t.Fatal(err)
	}
}

func TestAfmoeStreamFP32OnTheFlyConversions(t *testing.T) {
	srcDir, cfg, golden := syntheticAfmoeFP32Checkpoint(t)
	specs := cfg.tensors()

	ck, err := safetensors.OpenSharded(srcDir)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := ck.Close(); err != nil {
			t.Error(err)
		}
	})

	// Stream FP32 checkpoint directly to BF16 using a tiny 16-byte chunk buffer
	// to exercise chunk boundary handling.
	devBF16 := newAfmoeExportDevice()
	wBF16, err := streamAfmoeAnyDTypeWeights(ck, specs, AfmoeFormatBF16, make([]byte, 16), devBF16.alloc, devBF16.write)
	if err != nil {
		t.Fatalf("streamAfmoeAnyDTypeWeights(FP32->BF16): %v", err)
	}
	for _, spec := range specs {
		raw := afmoeExportBufBytes(wBF16.Tensors[spec.Name])
		orig := golden[spec.Name]
		if len(spec.Shape) == 1 {
			for i, want := range orig {
				got := math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
				if got != want {
					t.Fatalf("FP32->F32 1D %s[%d]: got %v, want %v", spec.Name, i, got, want)
				}
			}
		} else {
			for i, want := range orig {
				got := binary.LittleEndian.Uint16(raw[i*2:])
				if got != safetensors.Float32ToBFloat16(want) {
					t.Fatalf("FP32->BF16 2D %s[%d]: got %#04x, want %#04x", spec.Name, i, got, safetensors.Float32ToBFloat16(want))
				}
			}
		}
	}
	if err := wBF16.Free(); err != nil {
		t.Fatal(err)
	}

	// Stream FP32 checkpoint directly to MXFP8 using a small 20-byte chunk buffer
	// (5 float32 elements per read, deliberately unaligned to the 32-element block)
	// and verify bit-identical match with pre-exported MXFP8.
	devMX := newAfmoeExportDevice()
	wMX, err := streamAfmoeAnyDTypeWeights(ck, specs, AfmoeFormatMXFP8, make([]byte, 20), devMX.alloc, devMX.write)
	if err != nil {
		t.Fatalf("streamAfmoeAnyDTypeWeights(FP32->MXFP8): %v", err)
	}
	for _, spec := range specs {
		if len(spec.Shape) == 1 {
			continue
		}
		orig := golden[spec.Name]
		dataBytes := afmoeExportBufBytes(wMX.Tensors[spec.Name])
		scaleBytes := afmoeExportBufBytes(wMX.Tensors[afmoeScaleTensorName(spec.Name)])
		var block [afmoeMXFP8BlockSize]float32
		var wantQ [afmoeMXFP8BlockSize]byte
		for b := 0; b < len(scaleBytes); b++ {
			copy(block[:], orig[b*32:(b+1)*32])
			wantExp, qerr := QuantizeAfmoeMXFP8Block(wantQ[:], &block)
			if qerr != nil {
				t.Fatal(qerr)
			}
			if scaleBytes[b] != wantExp || !bytes.Equal(dataBytes[b*32:(b+1)*32], wantQ[:]) {
				t.Fatalf("FP32->MXFP8 %s block %d mismatch", spec.Name, b)
			}
		}
	}
	if err := wMX.Free(); err != nil {
		t.Fatal(err)
	}
}

func TestAfmoeStreamFP32FailStopOnNaNInfAndTruncation(t *testing.T) {
	specs := []afmoeTensor{
		{Name: "matrix.weight", Shape: []int{2, 32}},
		{Name: "norm.weight", Shape: []int{32}},
	}

	makeCheckpoint := func(t *testing.T, matVals, normVals []float32) *safetensors.File {
		t.Helper()
		mb, err := safetensors.EncodeFloat32(safetensors.F32, matVals)
		if err != nil {
			t.Fatal(err)
		}
		nb, err := safetensors.EncodeFloat32(safetensors.F32, normVals)
		if err != nil {
			t.Fatal(err)
		}
		var buf bytes.Buffer
		err = safetensors.Write(&buf, []safetensors.Tensor{
			{Name: "matrix.weight", Dtype: safetensors.F32, Shape: []int{2, 32}, Data: mb},
			{Name: "norm.weight", Dtype: safetensors.F32, Shape: []int{32}, Data: nb},
		}, nil)
		if err != nil {
			t.Fatal(err)
		}
		f, err := safetensors.NewFile(bytes.NewReader(buf.Bytes()), int64(buf.Len()))
		if err != nil {
			t.Fatal(err)
		}
		return f
	}

	validMat := make([]float32, 64)
	validNorm := make([]float32, 32)
	for i := range validMat {
		validMat[i] = float32(i+1) * 0.05
	}
	for i := range validNorm {
		validNorm[i] = 1.0
	}

	for _, target := range []AfmoeCheckpointFormat{AfmoeFormatBF16, AfmoeFormatMXFP8} {
		t.Run("nan_in_matrix_"+string(target), func(t *testing.T) {
			badMat := slices.Clone(validMat)
			badMat[35] = float32(math.NaN())
			ck := makeCheckpoint(t, badMat, validNorm)
			dev := newAfmoeExportDevice()
			w, err := StreamAfmoeCheckpointConverted(ck, specs, target, make([]byte, 64), dev.alloc, dev.write)
			if err == nil || w != nil || !strings.Contains(err.Error(), "non-finite") {
				t.Fatalf("expected non-finite error, got w=%v err=%v", w, err)
			}
			if len(dev.freed) != len(dev.buffers) {
				t.Fatalf("leaked buffers on NaN failure: allocated=%d freed=%d", len(dev.buffers), len(dev.freed))
			}
		})

		t.Run("inf_in_norm_"+string(target), func(t *testing.T) {
			badNorm := slices.Clone(validNorm)
			badNorm[7] = float32(math.Inf(1))
			ck := makeCheckpoint(t, validMat, badNorm)
			dev := newAfmoeExportDevice()
			w, err := StreamAfmoeCheckpointConverted(ck, specs, target, make([]byte, 64), dev.alloc, dev.write)
			if err == nil || w != nil || !strings.Contains(err.Error(), "non-finite") {
				t.Fatalf("expected non-finite error on 1D norm, got w=%v err=%v", w, err)
			}
			if len(dev.freed) != len(dev.buffers) {
				t.Fatalf("leaked buffers on Inf failure: allocated=%d freed=%d", len(dev.buffers), len(dev.freed))
			}
		})

		t.Run("truncated_payload_"+string(target), func(t *testing.T) {
			ck := makeCheckpoint(t, validMat, validNorm)
			truncated := afmoeChangedReader{
				checkpoint: ck,
				data:       make([]byte, 128), // shorter than declared 256 bytes for 64 float32s
				size:       256,
			}
			dev := newAfmoeExportDevice()
			w, err := StreamAfmoeCheckpointConverted(truncated, specs[:1], target, make([]byte, 64), dev.alloc, dev.write)
			if err == nil || w != nil {
				t.Fatalf("expected truncation error, got w=%v err=%v", w, err)
			}
			if len(dev.freed) != len(dev.buffers) {
				t.Fatalf("leaked buffers on truncation failure: allocated=%d freed=%d", len(dev.buffers), len(dev.freed))
			}
		})
	}

	// Also test corrupted NaN E4M3 code (0x7f) and NaN E8M0 scale (0xff) in pre-converted MXFP8.
	t.Run("corrupted_mxfp8_nan_codes", func(t *testing.T) {
		for _, tc := range []struct {
			name      string
			badData   byte
			badScale  byte
			wantError string
		}{
			{"nan_e4m3_code", 0x7F, 127, "NaN E4M3"},
			{"nan_e8m0_scale", 0x10, 0xFF, "NaN E8M0"},
		} {
			t.Run(tc.name, func(t *testing.T) {
				dataBytes := bytes.Repeat([]byte{tc.badData}, 64)
				scaleBytes := bytes.Repeat([]byte{tc.badScale}, 2)
				var buf bytes.Buffer
				err := safetensors.Write(&buf, []safetensors.Tensor{
					{Name: "matrix.weight", Dtype: safetensors.F8E4M3, Shape: []int{2, 32}, Data: dataBytes},
					{Name: "matrix.weight_scale", Dtype: safetensors.U8, Shape: []int{2, 1}, Data: scaleBytes},
				}, nil)
				if err != nil {
					t.Fatal(err)
				}
				f, err := safetensors.NewFile(bytes.NewReader(buf.Bytes()), int64(buf.Len()))
				if err != nil {
					t.Fatal(err)
				}
				dev := newAfmoeExportDevice()
				w, err := StreamAfmoeCheckpointConverted(f, specs[:1], AfmoeFormatMXFP8, make([]byte, 32), dev.alloc, dev.write)
				if err == nil || w != nil || !strings.Contains(err.Error(), tc.wantError) {
					t.Fatalf("expected %q error, got w=%v err=%v", tc.wantError, w, err)
				}
				if len(dev.freed) != len(dev.buffers) {
					t.Fatalf("leaked buffers: allocated=%d freed=%d", len(dev.buffers), len(dev.freed))
				}
			})
		}
	})
}

func TestAfmoeQualifyRejectsCorruptedCheckpoints(t *testing.T) {
	srcDir, _, _ := syntheticAfmoeFP32Checkpoint(t)
	mxfp8Dir := filepath.Join(t.TempDir(), "mxfp8")
	if _, err := ExportAfmoeCheckpoint(srcDir, mxfp8Dir, AfmoeFormatMXFP8, 64<<10); err != nil {
		t.Fatal(err)
	}

	// Corrupt the manifest cosine similarity below threshold and verify QualifyAfmoeCheckpoint rejects it.
	manifestPath := filepath.Join(mxfp8Dir, afmoeQualificationManifestFile)
	mBytes, err := os.ReadFile(manifestPath)
	if err != nil {
		t.Fatal(err)
	}
	var m AfmoeExportManifest
	if err := json.Unmarshal(mBytes, &m); err != nil {
		t.Fatal(err)
	}
	m.MinCosineSim = 0.50
	badBytes, err := json.Marshal(m)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(manifestPath, badBytes, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := QualifyAfmoeCheckpoint(mxfp8Dir); err == nil || !strings.Contains(err.Error(), "cosine similarity") {
		t.Fatalf("expected low cosine similarity rejection, got %v", err)
	}
}

func TestAfmoeExportMultiShardPlanningMath(t *testing.T) {
	cfg := NewAfmoeExtendedConfig(48, 6144, 18432, 2048, 64, 8, "float32")
	specs := cfg.tensors()
	if len(specs) == 0 {
		t.Fatal("expected non-empty tensor specs")
	}

	const shardCap = int64(5_000_000_000) // 5 GB decimal shards
	fp32Plan, err := PlanAfmoeShardLayout(specs, AfmoeFormatFP32, shardCap)
	if err != nil {
		t.Fatalf("PlanAfmoeShardLayout(FP32): %v", err)
	}
	bf16Plan, err := PlanAfmoeShardLayout(specs, AfmoeFormatBF16, shardCap)
	if err != nil {
		t.Fatalf("PlanAfmoeShardLayout(BF16): %v", err)
	}
	mxfp8Plan, err := PlanAfmoeShardLayout(specs, AfmoeFormatMXFP8, shardCap)
	if err != nil {
		t.Fatalf("PlanAfmoeShardLayout(MXFP8): %v", err)
	}

	// Verify 64-bit parameter and byte totals without 32-bit overflow.
	if fp32Plan.TotalParameters <= 0 || fp32Plan.TotalParameters != bf16Plan.TotalParameters || fp32Plan.TotalParameters != mxfp8Plan.TotalParameters {
		t.Fatalf("inconsistent parameter counts: fp32=%d bf16=%d mxfp8=%d",
			fp32Plan.TotalParameters, bf16Plan.TotalParameters, mxfp8Plan.TotalParameters)
	}
	if fp32Plan.TotalDataBytes <= math.MaxInt32 {
		t.Fatalf("expected 64-bit byte total > MaxInt32, got %d", fp32Plan.TotalDataBytes)
	}

	// 1. FP32 total data bytes: TotalParameters * 4.
	wantFP32Bytes := fp32Plan.TotalParameters * 4
	if fp32Plan.TotalDataBytes != wantFP32Bytes {
		t.Fatalf("FP32 TotalDataBytes = %d, want %d", fp32Plan.TotalDataBytes, wantFP32Bytes)
	}

	// 2. BF16 total data bytes: exact half of FP32.
	wantBF16Bytes := fp32Plan.TotalParameters * 2
	if bf16Plan.TotalDataBytes != wantBF16Bytes || bf16Plan.TotalDataBytes*2 != fp32Plan.TotalDataBytes {
		t.Fatalf("BF16 TotalDataBytes = %d, want %d", bf16Plan.TotalDataBytes, wantBF16Bytes)
	}

	// 3. MXFP8 total data bytes:
	//    Matrix elements (1B E4M3) + Matrix elements / 32 (1B U8 scale) + Vector elements * 4 (F32 norms/biases).
	wantMXFP8Data := mxfp8Plan.MatrixElements + mxfp8Plan.VectorElements*4
	wantMXFP8Scale := mxfp8Plan.MatrixElements / afmoeMXFP8BlockSize
	wantMXFP8Total := wantMXFP8Data + wantMXFP8Scale
	if mxfp8Plan.DataBytes != wantMXFP8Data || mxfp8Plan.ScaleBytes != wantMXFP8Scale || mxfp8Plan.TotalDataBytes != wantMXFP8Total {
		t.Fatalf("MXFP8 bytes: data=%d (want %d), scale=%d (want %d), total=%d (want %d)",
			mxfp8Plan.DataBytes, wantMXFP8Data, mxfp8Plan.ScaleBytes, wantMXFP8Scale, mxfp8Plan.TotalDataBytes, wantMXFP8Total)
	}
	if !(fp32Plan.TotalDataBytes > bf16Plan.TotalDataBytes && bf16Plan.TotalDataBytes > mxfp8Plan.TotalDataBytes) {
		t.Fatalf("expected FP32 > BF16 > MXFP8 byte totals: %d, %d, %d",
			fp32Plan.TotalDataBytes, bf16Plan.TotalDataBytes, mxfp8Plan.TotalDataBytes)
	}

	// Verify overflow guard rejects impossible dimensions cleanly.
	_, err = PlanAfmoeShardLayout([]afmoeTensor{{Name: "huge", Shape: []int{1 << 32, 1 << 31}}}, AfmoeFormatFP32, shardCap)
	if err == nil || !strings.Contains(err.Error(), "overflows") {
		t.Fatalf("expected int64 overflow error, got %v", err)
	}
}

func TestAfmoeStreamRetainsFailedOwnerOnConvertedError(t *testing.T) {
	srcDir, cfg, _ := syntheticAfmoeFP32Checkpoint(t)
	ck, err := safetensors.OpenSharded(srcDir)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := ck.Close(); err != nil {
			t.Error(err)
		}
	})
	specs := cfg.tensors()[:1]
	buf := &afmoeTestBuffer{failFree: true}
	w, err := StreamAfmoeCheckpointConverted(ck, specs, AfmoeFormatBF16, make([]byte, 64),
		func(n int, dtype weightDType) (deviceWeight, error) {
			return deviceWeight{buf: buf, dtype: dtype}, errAfmoeTest
		},
		func(deviceBuffer, int, []byte) error {
			t.Fatal("write called after allocation failure")
			return nil
		})
	if !errors.Is(err, errAfmoeTest) || w == nil || len(w.Tensors) != 1 {
		t.Fatalf("expected retained owner on failed free: w=%v err=%v", w, err)
	}
	if err := w.Free(); err != nil || buf.freed != 1 || len(w.Tensors) != 0 {
		t.Fatalf("retry Free failed: freed=%d len=%d err=%v", buf.freed, len(w.Tensors), err)
	}
}
