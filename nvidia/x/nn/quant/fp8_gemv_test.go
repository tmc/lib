package quant

import (
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/nn/ref"
)

func TestGenerateFP8CUDAAndOracle(t *testing.T) {
	src := GenerateFP8CUDA("")
	if !strings.Contains(src, "ScaledFP8GEMV") {
		t.Fatalf("GenerateFP8CUDA missing ScaledFP8GEMV entry")
	}
	x := []float32{1.0, -0.5, 2.0, 0.25}
	w := []byte{0x38, 0xb8, 0x40, 0x30} // 1.0, -1.0, 2.0, 0.5
	scale := []float32{0.5}
	got := ref.ScaledFP8GEMVFloat64(x, w, scale, 4, 1)
	want := float32((1.0*1.0 + (-0.5)*(-1.0) + 2.0*2.0 + 0.25*0.5) * 0.5)
	if math.Abs(float64(got[0]-want)) > 1e-6 {
		t.Fatalf("ScaledFP8GEMVFloat64 = %v, want %v", got[0], want)
	}
}

func TestGenerateFP8CUDAKernelNameAndNaN(t *testing.T) {
	src := GenerateFP8CUDA("MyFP8Kernel")
	if !strings.Contains(src, "void MyFP8Kernel(") || strings.Contains(src, "void ScaledFP8GEMV(") {
		t.Errorf("kernel name not substituted:\n%s", src)
	}
	if !strings.Contains(src, "(val & 0x7f) == 0x7f) return __int_as_float(0x7fc00000);") {
		t.Errorf("fp8_e4m3_to_float does not map 0x7f/0xff to NaN")
	}
}
