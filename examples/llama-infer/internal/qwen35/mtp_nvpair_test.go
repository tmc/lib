package qwen35

import (
	"math"
	"strings"
	"testing"
)

// mtpModelOptB1Row models the B1 lane-local accumulations and shuffle order
// for the two additional formats in a dense ModelOpt target. The fixture
// bounds its operand exponents so a float64 FMA followed by float32 rounding
// represents the FP32 FMA.
func mtpModelOptB1Row(w CPUWeight, row int, x []float32) float32 {
	fma := func(a, b, c float32) float32 {
		return float32(math.FMA(float64(a), float64(b), float64(c)))
	}
	var lanes [32]float32
	if w.Format == QuantFP8Tensor {
		weights := w.Data[row*w.Cols : (row+1)*w.Cols]
		cols16 := w.Cols &^ 15
		for lane := range lanes {
			for base := lane * 16; base < cols16; base += 512 {
				for c := base; c < base+16; c++ {
					lanes[lane] = fma(DecodeFP8E4M3(weights[c]), x[c], lanes[lane])
				}
			}
			for c := cols16 + lane; c < w.Cols; c += 32 {
				lanes[lane] = fma(DecodeFP8E4M3(weights[c]), x[c], lanes[lane])
			}
		}
	} else {
		// A single fixture row can include padded storage for its final
		// byte and scale group, even when testing an odd scalar tail.
		packedCols, scaleCols := ceilDiv(w.Cols, 2), ceilDiv(w.Cols, 16)
		weights := w.Data[row*packedCols : (row+1)*packedCols]
		scales := w.FP4Scales[row*scaleCols : (row+1)*scaleCols]
		decode := func(c int) float32 {
			nib := (weights[c/2] >> (4 * (c % 2))) & 15
			if nib == 8 {
				return math.Float32frombits(1 << 31)
			}
			return 2 * FP4LUT[nib]
		}
		cols32 := w.Cols &^ 31
		for lane := range lanes {
			for base := lane * 32; base < cols32; base += 1024 {
				for g := base; g < base+32; g += 16 {
					var p float32
					for c := g; c < g+16; c++ {
						p = fma(decode(c), x[c], p)
					}
					lanes[lane] = fma(p, DecodeFP8E4M3(scales[g/16]), lanes[lane])
				}
			}
			for c := cols32 + lane*2; c < w.Cols; c += 64 {
				scale := DecodeFP8E4M3(scales[c/16])
				lanes[lane] = fma(decode(c)*scale, x[c], lanes[lane])
				if c+1 < w.Cols {
					lanes[lane] = fma(decode(c+1)*scale, x[c+1], lanes[lane])
				}
			}
		}
	}
	for offset := 16; offset > 0; offset /= 2 {
		for lane := range offset {
			lanes[lane] += lanes[lane+offset]
		}
	}
	if w.Format == QuantNVFP4 {
		return lanes[0] * (w.ScaleScalar * 0.5)
	}
	return lanes[0] * w.ScaleScalar
}

func TestMTPModelOptPairLayout(t *testing.T) {
	for _, tc := range []struct {
		name              string
		fmt               QuantFormat
		r, c, data, scale int
		want              bool
	}{
		{"nvfp4 odd row", QuantNVFP4, 145, 5120, 145 * 2560, 145 * 320, true},
		{"nvfp4 misaligned", QuantNVFP4, 145, 48, 145 * 24, 145 * 3, false},
		{"nvfp4 odd column", QuantNVFP4, 1, 33, 17, 3, false},
		{"nvfp4 short scales", QuantNVFP4, 3, 64, 96, 11, false},
		{"fp8 tensor odd row", QuantFP8Tensor, 129, 6144, 129 * 6144, 0, true},
		{"fp8 tensor misaligned", QuantFP8Tensor, 1, 17, 17, 0, false},
		{"fp8 tensor has extra scales", QuantFP8Tensor, 1, 16, 16, 1, false},
		{"overflow", QuantNVFP4, math.MaxInt, 32, 0, 0, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := mtpNVPairLayout(tc.fmt, tc.r, tc.c, tc.data, tc.scale); got != tc.want {
				t.Errorf("layout accepted = %t, want %t", got, tc.want)
			}
		})
	}
}

func TestMTPModelOptB1Reference(t *testing.T) {
	four := CPUWeight{
		Format: QuantNVFP4, Rows: 1, Cols: 48, Data: make([]byte, 24),
		FP4Scales: []byte{0x38, 0x40, 0x30}, ScaleScalar: 0.5,
	}
	for i := range four.Data {
		four.Data[i] = 0x22 // Two FP4 encodings of 1.
	}
	x0, x1 := make([]float32, 48), make([]float32, 48)
	for i := range x0 {
		x0[i] = 1
		x1[i] = []float32{2, -1, 0.25}[i/16]
	}
	if got := [2]float32{mtpModelOptB1Row(four, 0, x0), mtpModelOptB1Row(four, 0, x1)}; got != [2]float32{28, 1} {
		t.Errorf("NVFP4 scaled vector plus tail = %v, want [28 1]", got)
	}

	eight := CPUWeight{
		Format: QuantFP8Tensor, Rows: 1, Cols: 17,
		Data: make([]byte, 17), ScaleScalar: 0.375,
	}
	for i := range eight.Data {
		eight.Data[i] = 0x38
		x0[i], x1[i] = 1, -2
	}
	x1[16] = 4
	if got := [2]float32{mtpModelOptB1Row(eight, 0, x0[:17]), mtpModelOptB1Row(eight, 0, x1[:17])}; got != [2]float32{6.375, -10.5} {
		t.Errorf("tensor FP8 vector plus tail = %v, want [6.375 -10.5]", got)
	}
}

func TestMTPPairModeAdmission(t *testing.T) {
	fp8 := QuantConfig{Method: "fp8", WeightBlockSize: [2]int{128, 128}}
	nvfp4 := QuantConfig{Method: "modelopt", Algo: "NVFP4"}
	mixed := QuantConfig{Method: "modelopt", Algo: "MIXED_PRECISION"}
	for _, tc := range []struct {
		name, model string
		quant       QuantConfig
		mtp         bool
		wantError   string
	}{
		{"dense FP8", "qwen3_5_text", fp8, true, ""},
		{"dense NVFP4", "qwen3_5_text", nvfp4, true, ""},
		{"dense mixed", "qwen3_5_text", mixed, true, ""},
		{"routed refused", "qwen3_5_moe_text", nvfp4, true, "requires a dense checkpoint"},
		{"pair needs draft", "qwen3_5_text", nvfp4, false, "requires MTP"},
		{"unsupported precision", "qwen3_5_text", QuantConfig{}, true, "supported dense"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			err := validateMTPPairMode(&Config{ModelType: tc.model, Quant: tc.quant}, tc.mtp)
			if tc.wantError == "" && err != nil {
				t.Fatal(err)
			}
			if tc.wantError != "" && (err == nil || !strings.Contains(err.Error(), tc.wantError)) {
				t.Fatalf("admission got %v, want %q", err, tc.wantError)
			}
		})
	}
}
