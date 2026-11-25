package qwen35

import (
	"encoding/binary"
	"math"
	"testing"
)

func TestParseConfigFP8AndNVFP4(t *testing.T) {
	fp8JSON := []byte(`{
		"architectures": ["Qwen3_5ForConditionalGeneration"],
		"model_type": "qwen3_5",
		"text_config": {
			"hidden_size": 5120,
			"intermediate_size": 17408,
			"num_hidden_layers": 64,
			"num_attention_heads": 24,
			"num_key_value_heads": 4,
			"head_dim": 256,
			"vocab_size": 248320,
			"rms_norm_eps": 1e-6,
			"full_attention_interval": 4,
			"attn_output_gate": true,
			"output_gate_type": "swish",
			"linear_conv_kernel_dim": 4,
			"linear_key_head_dim": 128,
			"linear_num_key_heads": 16,
			"linear_value_head_dim": 128,
			"linear_num_value_heads": 48,
			"rope_parameters": {
				"partial_rotary_factor": 0.25,
				"rope_theta": 10000000,
				"mrope_section": [11, 11, 10]
			}
		},
		"quantization_config": {
			"quant_method": "fp8",
			"fmt": "e4m3",
			"weight_block_size": [128, 128]
		}
	}`)

	cfg, err := ParseConfig(fp8JSON)
	if err != nil {
		t.Fatalf("ParseConfig FP8: %v", err)
	}
	if cfg.RotaryDim() != 64 {
		t.Fatalf("RotaryDim = %d, want 64", cfg.RotaryDim())
	}
	if cfg.NumLinearAttnLayers() != 48 || cfg.NumFullAttnLayers() != 16 {
		t.Fatalf("layers linear=%d full=%d, want 48/16", cfg.NumLinearAttnLayers(), cfg.NumFullAttnLayers())
	}
	if cfg.LinearConvDim() != 10240 {
		t.Fatalf("LinearConvDim = %d, want 10240", cfg.LinearConvDim())
	}
	if cfg.LinearAttnLayerIndex(0) != 0 || cfg.LinearAttnLayerIndex(3) != -1 || cfg.FullAttnLayerIndex(3) != 0 || cfg.FullAttnLayerIndex(63) != 15 {
		t.Fatalf("unexpected layer index mapping")
	}
	if cfg.Quant.Method != "fp8" || cfg.Quant.WeightBlockSize != [2]int{128, 128} {
		t.Fatalf("unexpected quant config: %+v", cfg.Quant)
	}
}

func TestCPUWeightMatVecAllFormats(t *testing.T) {
	rows, cols := 4, 32
	x := make([]float32, cols)
	for i := range x {
		x[i] = float32(i%7-3) * 0.25
	}

	// 1. BF16
	bf16Bytes := make([]byte, rows*cols*2)
	wantBF16 := make([]float32, rows)
	for r := 0; r < rows; r++ {
		var sum float32
		for c := 0; c < cols; c++ {
			v := float32((r+1)*(c-15)) * 0.05
			h := F32ToBF16(v)
			binary.LittleEndian.PutUint16(bf16Bytes[(r*cols+c)*2:], h)
			sum += BF16ToF32(h) * x[c]
		}
		wantBF16[r] = sum
	}
	wBF16 := &CPUWeight{Format: QuantBF16, Rows: rows, Cols: cols, Data: bf16Bytes}
	got := make([]float32, rows)
	wBF16.MatVec(got, x)
	assertClose(t, "BF16", got, wantBF16, 1e-5)

	// 2. FP8 Block (128x128)
	fp8Bytes := make([]byte, rows*cols)
	scale := float32(0.125)
	wantFP8Blk := make([]float32, rows)
	for r := 0; r < rows; r++ {
		var sum float32
		for c := 0; c < cols; c++ {
			code := EncodeFP8E4M3(float32((r*3+c)%11-5) * 0.5)
			fp8Bytes[r*cols+c] = code
			sum += DecodeFP8E4M3(code) * scale * x[c]
		}
		wantFP8Blk[r] = sum
	}
	wFP8Blk := &CPUWeight{
		Format:      QuantFP8Block,
		Rows:        rows,
		Cols:        cols,
		Data:        fp8Bytes,
		BlockScales: []float32{scale},
		BlockR:      128,
		BlockC:      128,
	}
	wFP8Blk.MatVec(got, x)
	assertClose(t, "FP8Block", got, wantFP8Blk, 1e-5)

	// 3. FP8 Per-Tensor
	wFP8Ten := &CPUWeight{
		Format:      QuantFP8Tensor,
		Rows:        rows,
		Cols:        cols,
		Data:        fp8Bytes,
		ScaleScalar: scale,
	}
	wFP8Ten.MatVec(got, x)
	assertClose(t, "FP8Tensor", got, wantFP8Blk, 1e-5)

	// 4. NVFP4 (group_size=16)
	packed := make([]byte, rows*(cols/2))
	fp4Scales := make([]byte, rows*(cols/16))
	s2 := float32(0.05)
	wantNVFP4 := make([]float32, rows)
	for r := 0; r < rows; r++ {
		var sum float32
		for g := 0; g < cols/16; g++ {
			scCode := EncodeFP8E4M3(float32(1 + (r+g)%4))
			fp4Scales[r*(cols/16)+g] = scCode
			sc := DecodeFP8E4M3(scCode) * s2
			for k := 0; k < 16; k += 2 {
				c0 := g*16 + k
				n0 := EncodeFP4E2M1(float32((r+c0)%7-3) * 0.5)
				n1 := EncodeFP4E2M1(float32((r+c0+1)%7-3) * 0.5)
				packed[r*(cols/2)+c0/2] = (n0 & 0x0F) | ((n1 & 0x0F) << 4)
				sum += FP4LUT[n0]*sc*x[c0] + FP4LUT[n1]*sc*x[c0+1]
			}
		}
		wantNVFP4[r] = sum
	}
	wNVFP4 := &CPUWeight{
		Format:      QuantNVFP4,
		Rows:        rows,
		Cols:        cols,
		Data:        packed,
		FP4Scales:   fp4Scales,
		GroupSize:   16,
		ScaleScalar: s2,
	}
	wNVFP4.MatVec(got, x)
	assertClose(t, "NVFP4", got, wantNVFP4, 1e-5)
}

func TestRMSNormGemmaVsGatedAndPartialRoPE(t *testing.T) {
	x := []float32{1, 2, 3, 4}
	wZero := []float32{0, 0, 0, 0}
	out := make([]float32, 4)
	RMSNormGemma(out, x, wZero, 1e-6)
	// With w=0, Gemma RMSNorm multiplies by (1+0)=1, so RMS of out should be ~1.
	var ss float64
	for _, v := range out {
		ss += float64(v * v)
	}
	if math.Abs(ss/4.0-1.0) > 1e-5 {
		t.Fatalf("RMSNormGemma(w=0) mean square = %v, want 1", ss/4.0)
	}

	// RMSNormGated with w=0 must produce 0 (NOT 1+w).
	gate := []float32{1, 1, 1, 1}
	RMSNormGated(out, x, gate, wZero, 1e-6)
	for i, v := range out {
		if v != 0 {
			t.Fatalf("RMSNormGated(w=0)[%d] = %v, want 0", i, v)
		}
	}

	// Partial RoPE: rotary_dim=4 on head_dim=8 leaves [4:8] untouched.
	vec := []float32{1, 2, 3, 4, 5, 6, 7, 8}
	ApplyPartialRoPE(vec, 3, 4, 10000000)
	for i := 4; i < 8; i++ {
		if vec[i] != float32(i+1) {
			t.Fatalf("ApplyPartialRoPE modified pass-through dim %d: got %v, want %v", i, vec[i], float32(i+1))
		}
	}
}

func TestToyHybridCPUForward(t *testing.T) {
	cfg := &Config{
		HiddenSize:          16,
		IntermediateSize:    32,
		NumHiddenLayers:     2,
		NumAttentionHeads:   2,
		NumKeyValueHeads:    1,
		HeadDim:             8,
		VocabSize:           16,
		RMSNormEps:          1e-6,
		LayerTypes:          []string{"linear_attention", "full_attention"},
		AttnOutputGate:      true,
		PartialRotaryFactor: 0.5,
		RopeTheta:           10000000,
		LinearConvKernelDim: 4,
		LinearKeyHeadDim:    4,
		LinearNumKeyHeads:   1,
		LinearValueHeadDim:  4,
		LinearNumValueHeads: 2,
	}
	if err := cfg.Validate(); err != nil {
		t.Fatalf("cfg.Validate: %v", err)
	}

	mkBF16 := func(r, c int, seed float32) *CPUWeight {
		b := make([]byte, r*c*2)
		for i := 0; i < r*c; i++ {
			v := float32(math.Sin(float64(seed+float32(i)*0.13))) * 0.1
			binary.LittleEndian.PutUint16(b[2*i:], F32ToBF16(v))
		}
		return &CPUWeight{Format: QuantBF16, Rows: r, Cols: c, Data: b}
	}
	mkF32 := func(n int, val float32) []float32 {
		s := make([]float32, n)
		for i := range s {
			s[i] = val
		}
		return s
	}

	embed := make([]float32, cfg.VocabSize*cfg.HiddenSize)
	for i := range embed {
		embed[i] = float32(math.Cos(float64(i)*0.17)) * 0.2
	}

	m := &CPUModel{
		Config:      cfg,
		EmbedTokens: embed,
		FinalNorm:   mkF32(cfg.HiddenSize, 0.0),
		LMHead:      mkBF16(cfg.VocabSize, cfg.HiddenSize, 9.1),
		Layers: []CPULayerWeights{
			{
				IsLinear:   true,
				InputNorm:  mkF32(cfg.HiddenSize, 0.0),
				PostNorm:   mkF32(cfg.HiddenSize, 0.0),
				InProjQKV:  mkBF16(cfg.LinearConvDim(), cfg.HiddenSize, 1.0),
				InProjZ:    mkBF16(cfg.LinearValueDim(), cfg.HiddenSize, 2.0),
				InProjA:    mkBF16(cfg.LinearNumValueHeads, cfg.HiddenSize, 3.0),
				InProjB:    mkBF16(cfg.LinearNumValueHeads, cfg.HiddenSize, 4.0),
				Conv1DW:    mkF32(cfg.LinearConvDim()*cfg.LinearConvKernelDim, 0.25),
				ALog:       mkF32(cfg.LinearNumValueHeads, 0.0),
				DtBias:     mkF32(cfg.LinearNumValueHeads, 0.5),
				LinearNorm: mkF32(cfg.LinearValueHeadDim, 1.0),
				OutProj:    mkBF16(cfg.HiddenSize, cfg.LinearValueDim(), 5.0),
				GateProj:   mkBF16(cfg.IntermediateSize, cfg.HiddenSize, 6.0),
				UpProj:     mkBF16(cfg.IntermediateSize, cfg.HiddenSize, 7.0),
				DownProj:   mkBF16(cfg.HiddenSize, cfg.IntermediateSize, 8.0),
			},
			{
				IsLinear:  false,
				InputNorm: mkF32(cfg.HiddenSize, 0.0),
				PostNorm:  mkF32(cfg.HiddenSize, 0.0),
				QProj:     mkBF16(cfg.NumAttentionHeads*cfg.HeadDim*2, cfg.HiddenSize, 11.0),
				KProj:     mkBF16(cfg.NumKeyValueHeads*cfg.HeadDim, cfg.HiddenSize, 12.0),
				VProj:     mkBF16(cfg.NumKeyValueHeads*cfg.HeadDim, cfg.HiddenSize, 13.0),
				OProj:     mkBF16(cfg.HiddenSize, cfg.NumAttentionHeads*cfg.HeadDim, 14.0),
				QNorm:     mkF32(cfg.HeadDim, 0.0),
				KNorm:     mkF32(cfg.HeadDim, 0.0),
				GateProj:  mkBF16(cfg.IntermediateSize, cfg.HiddenSize, 15.0),
				UpProj:    mkBF16(cfg.IntermediateSize, cfg.HiddenSize, 16.0),
				DownProj:  mkBF16(cfg.HiddenSize, cfg.IntermediateSize, 17.0),
			},
		},
	}

	st := NewCPUState(cfg, 8)
	logits0 := ForwardTokenCPU(m, st, 1, 0)
	logits1 := ForwardTokenCPU(m, st, 2, 1)
	if len(logits0) != cfg.VocabSize || len(logits1) != cfg.VocabSize {
		t.Fatalf("unexpected logits length")
	}
	allZero := true
	for i, v := range logits1 {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("logits1[%d] = %v", i, v)
		}
		if v != 0 {
			allZero = false
		}
	}
	if allZero {
		t.Fatalf("logits1 all zero")
	}
	// Verify recurrent state actually evolved across steps.
	stateNonZero := false
	for _, v := range st.Linear[0].SSMState {
		if v != 0 {
			stateNonZero = true
			break
		}
	}
	if !stateNonZero {
		t.Fatalf("expected non-zero SSM state after 2 steps")
	}
}

func TestTokenizerRoundTrip(t *testing.T) {
	tokJSON := []byte(`{
		"added_tokens": [
			{"id": 100, "content": "<|endoftext|>", "special": true},
			{"id": 101, "content": "<|im_start|>", "special": true},
			{"id": 102, "content": "<|im_end|>", "special": true}
		],
		"model": {
			"type": "BPE",
			"vocab": {
				"H": 0, "e": 1, "l": 2, "o": 3, "Ġ": 4, "w": 5, "r": 6, "d": 7, "!": 8,
				"He": 9, "ll": 10, "lo": 11, "Hello": 12, "Ġw": 13, "or": 14, "ld": 15, "Ġworld": 16,
				"Hel": 17
			},
			"merges": [
				"H e",
				"l o",
				"He l",
				"Hel lo",
				"Ġ w",
				"o r",
				"l d"
			]
		}
	}`)
	tok, err := ParseTokenizer(tokJSON)
	if err != nil {
		t.Fatalf("ParseTokenizer: %v", err)
	}
	in := "<|im_start|>Hello world!<|im_end|>"
	ids := tok.Encode(in)
	if len(ids) == 0 || ids[0] != 101 || ids[len(ids)-1] != 102 {
		t.Fatalf("unexpected special token IDs: %v", ids)
	}
	got := tok.Decode(ids)
	if got != in {
		t.Fatalf("Decode(Encode(%q)) = %q", in, got)
	}
	if !tok.IsStopToken(100) || !tok.IsStopToken(102) || tok.IsStopToken(0) {
		t.Fatalf("IsStopToken mismatch")
	}
}

func assertClose(t *testing.T, name string, got, want []float32, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len %d != %d", name, len(got), len(want))
	}
	for i := range got {
		if math.Abs(float64(got[i]-want[i])) > tol {
			t.Fatalf("%s[%d]: got %v, want %v (diff %v > %v)", name, i, got[i], want[i], math.Abs(float64(got[i]-want[i])), tol)
		}
	}
}

func TestParseMoEConfig(t *testing.T) {
	const config = `{
	  "model_type": "qwen3_5_moe",
	  "text_config": {
	    "model_type": "qwen3_5_moe_text",
	    "hidden_size": 3072, "num_hidden_layers": 48, "vocab_size": 248320,
	    "num_attention_heads": 32, "num_key_value_heads": 2, "head_dim": 256,
	    "linear_num_key_heads": 16, "linear_num_value_heads": 64,
	    "linear_key_head_dim": 128, "linear_value_head_dim": 128,
	    "num_experts": 256, "num_experts_per_tok": 8,
	    "moe_intermediate_size": 1024, "shared_expert_intermediate_size": 1024
	  },
	  "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"}
	}`
	c, err := ParseConfig([]byte(config))
	if err != nil {
		t.Fatal(err)
	}
	if !c.IsMoE() || c.NumExperts != 256 || c.ExpertsPerToken != 8 ||
		c.IntermediateSize != 1024 || c.ExpertIntermediateSize != 1024 {
		t.Fatalf("unexpected MoE config: %+v", c)
	}
	if c.NumLinearAttnLayers() != 36 || c.NumFullAttnLayers() != 12 {
		t.Fatalf("unexpected layer schedule: %v", c.LayerTypes)
	}
	c.ExpertsPerToken++
	if err := c.Validate(); err == nil {
		t.Fatal("accepted routed top-k larger than kernel capacity")
	}
}
