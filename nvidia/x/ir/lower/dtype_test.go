package lower

import (
	"fmt"
	"math"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
)

func TestSplitBF16(t *testing.T) {
	for _, f := range []float32{1.0 / 3, -0.0123456789, 3.14159265, 1e-20, 12345.678} {
		hi, lo := SplitBF16(f)
		sum := float64(cuda.BF16frombits(hi)) + float64(cuda.BF16frombits(lo))
		if rel := math.Abs(sum-float64(f)) / math.Abs(float64(f)); rel > 1.0/(1<<16) {
			t.Errorf("SplitBF16(%g): hi+lo = %g, relative error %g", f, sum, rel)
		}
	}
}

func TestFromE2M1(t *testing.T) {
	want := []float32{0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6}
	for c, w := range want {
		if got := FromE2M1(uint8(c)); got != w {
			t.Errorf("FromE2M1(%d) = %g, want %g", c, got, w)
		}
	}
}

func TestDequantNVFP4(t *testing.T) {
	packed := make([]uint8, 8)
	packed[0] = 0x71 // element 0 code 1 (0.5), element 1 code 7 (6)
	packed[7] = 0xe0 // element 14 code 0, element 15 code 14 (-4)
	scales := []uint8{cuda.E4M3bits(2)}
	dst := make([]float32, 16)
	if err := DequantNVFP4(dst, packed, scales, 0.25); err != nil {
		t.Fatal(err)
	}
	for i, want := range map[int]float32{0: 0.25, 1: 3, 2: 0, 15: -2} {
		if dst[i] != want {
			t.Errorf("dst[%d] = %g, want %g", i, dst[i], want)
		}
	}
	if err := DequantNVFP4(make([]float32, 15), packed, scales, 1); err == nil {
		t.Error("ragged row accepted")
	}
}

func TestDTypeString(t *testing.T) {
	tests := []struct {
		d    DType
		want string
		bits int
	}{
		{F32, "f32", 32},
		{BF16, "bf16", 16},
		{E4M3, "e4m3", 8},
		{E2M1, "e2m1", 4},
		{U8, "u8", 8},
		{I32, "i32", 32},
		{I64, "i64", 64},
		{F16, "f16", 16},
		{E5M2, "e5m2", 8},
		{UE8M0, "ue8m0", 8},
		{UE4M3, "ue4m3", 8},
	}
	if len(tests) != len(dtypeNames)-1 {
		t.Fatalf("table covers %d DTypes, dtypeNames has %d", len(tests), len(dtypeNames)-1)
	}
	for i, tt := range tests {
		if tt.d != DType(i+1) {
			t.Errorf("tests[%d] is DType(%d), want DType(%d)", i, uint8(tt.d), i+1)
		}
		if got := tt.d.String(); got != tt.want {
			t.Errorf("DType(%d).String() = %q, want %q", uint8(tt.d), got, tt.want)
		}
		if got := tt.d.Bits(); got != tt.bits {
			t.Errorf("%v.Bits() = %d, want %d", tt.d, got, tt.bits)
		}
		if got, err := ParseDType(tt.want); err != nil || got != tt.d {
			t.Errorf("ParseDType(%q) = %v, %v, want %v", tt.want, got, err, tt.d)
		}
	}
	if got := DType(len(tests) + 1).String(); got != fmt.Sprintf("DType(%d)", len(tests)+1) {
		t.Errorf("DType(%d) has name %q but is not in the table", len(tests)+1, got)
	}
}
