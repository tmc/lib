//go:build linux && !tpu

package main

import (
	"math"
	"os"
	"testing"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
)

// TestQualityMutantsCompile checks that each rewritten serve.cu compiles,
// so a mutant build fails here rather than at serve time.
func TestQualityMutantsCompile(t *testing.T) {
	dev := requireCUDAHardware(t)
	orig, err := os.ReadFile("serve.cu")
	if err != nil {
		t.Fatal(err)
	}
	for name, rewrite := range map[string]func(string) (string, error){
		"fp4w":       qualityMutantFP4Weights,
		"fp8softmax": qualityMutantFP8Softmax,
	} {
		t.Run(name, func(t *testing.T) {
			src, err := rewrite(string(orig))
			if err != nil {
				t.Fatal(err)
			}
			if _, err := nvrtc.Compile(src, nvrtc.WithName(serveSourceName), nvrtc.WithDeviceArch(dev)); err != nil {
				t.Fatal(err)
			}
		})
	}
}

// e2m1 is the float4_e2m1 grid; even indices have an even mantissa.
var e2m1 = []float32{0, 0.5, 1, 1.5, 2, 3, 4, 6}

// roundE2M1 rounds x to the nearest e2m1 value, ties to even, saturating.
func roundE2M1(x float32) float32 {
	a := min(float32(math.Abs(float64(x))), 6)
	best := 0
	for i, g := range e2m1 {
		d, bd := math.Abs(float64(a-g)), math.Abs(float64(a-e2m1[best]))
		if d < bd || d == bd && i%2 == 0 {
			best = i
		}
	}
	return float32(math.Copysign(float64(e2m1[best]), float64(x)))
}

// TestServeQualityRound checks the mutants' rounding helper on the device
// against the host E4M3 codec (fp8KVRoundTrip) and an e2m1 table.
func TestServeQualityRound(t *testing.T) {
	dev := requireCUDAHardware(t)
	src := serveQualityRound + `
extern "C" __global__ void QualityRound(const float* x, float* out, int n, int mbits, int emin, float maxv) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = serve_qm_round(x[i], mbits, emin, maxv);
}
`
	compiled, err := nvrtc.Compile(src, nvrtc.WithName("quality_round.cu"), nvrtc.WithDeviceArch(dev))
	if err != nil {
		t.Fatal(err)
	}
	mod, err := loadCUDAProgram(dev, compiled)
	if err != nil {
		t.Fatal(err)
	}
	defer mod.Close()
	fn, err := mod.Function("QualityRound")
	if err != nil {
		t.Fatal(err)
	}
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Close()

	// Inputs: every grid point and midpoint of both formats, and a
	// sweep across the e4m3 range including subnormals.
	var xs []float32
	for _, g := range e2m1 {
		xs = append(xs, g, -g, g+0.25, -(g + 0.25), g+0.125)
	}
	for e := -12.0; e <= 9.5; e += 1.0 / 64 {
		xs = append(xs, float32(math.Exp2(e)), -float32(math.Exp2(e)))
	}
	xs = append(xs, 448, 449, 464, 1e6, -1e6, 6, 7, 5, 5.0001)

	tests := []struct {
		name  string
		mbits int32
		emin  int32
		maxv  float32
		want  func(float32) float32
	}{
		{"e4m3", 3, -6, 448, func(x float32) float32 { return fp8KVRoundTrip(x, 1) }},
		{"e2m1", 1, 0, 6, roundE2M1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			in, err := cuda.Alloc[float32](dev, len(xs))
			if err != nil {
				t.Fatal(err)
			}
			defer in.Close()
			out, err := cuda.Alloc[float32](dev, len(xs))
			if err != nil {
				t.Fatal(err)
			}
			defer out.Close()
			if err := in.CopyFromHost(xs); err != nil {
				t.Fatal(err)
			}
			blocks := uint32((len(xs) + 127) / 128)
			if err := cuda.OwnedKernel(fn).On(stream).Grid(blocks, 1, 1).Block(128, 1, 1).
				Launch(in, out, int32(len(xs)), tt.mbits, tt.emin, tt.maxv); err != nil {
				t.Fatal(err)
			}
			if err := stream.Synchronize(t.Context()); err != nil {
				t.Fatal(err)
			}
			got := make([]float32, len(xs))
			if err := out.CopyToHost(got); err != nil {
				t.Fatal(err)
			}
			for i, x := range xs {
				if w := tt.want(x); got[i] != w {
					t.Errorf("round(%g) = %g, want %g", x, got[i], w)
				}
			}
		})
	}
}
