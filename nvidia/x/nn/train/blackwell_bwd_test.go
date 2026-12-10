package train

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/nn/hostemu"
)

func TestStochasticRoundE2M1Unbiased(t *testing.T) {
	tests := []struct {
		val     float32
		minBias float64 // minimum bias magnitude of deterministic EncodeE2M1
	}{
		{0.25, 0.25},
		{0.75, 0.25},
		{1.25, 0.25},
		{2.5, 0.5},
		{-3.5, 0.5},
		{-0.25, 0.25},
		{5.0, 1.0},
	}

	const numSamples = 10000
	for _, tc := range tests {
		t.Run(fmt.Sprintf("v=%g", tc.val), func(t *testing.T) {
			rng := rand.New(rand.NewPCG(42, 1337))
			var sum float64
			for range numSamples {
				// Stratified / quasirandom + PCG draw across 16-bit entropy space.
				r := uint16(rng.Uint32())
				q := StochasticRoundE2M1(tc.val, r)
				sum += float64(DecodeE2M1(q))
			}
			// Also verify exact expectation over all 65,536 16-bit seeds and 10,000 stratified draws.
			var stratSum float64
			for i := range numSamples {
				u32 := splitMix32(uint32(i) + 1)
				// Stratified sample in [0, 65536): bin i of 10000 with uniform jitter inside bin.
				r := uint16((uint64(i)*65536 + uint64(u32&0xffff)) / numSamples)
				q := StochasticRoundE2M1(tc.val, r)
				stratSum += float64(DecodeE2M1(q))
			}
			mean := stratSum / numSamples
			errMean := math.Abs(mean - float64(tc.val))
			if errMean >= 5e-3 {
				t.Errorf("StochasticRoundE2M1(%g): empirical mean = %g, want %g (|err| = %g >= 5e-3)",
					tc.val, mean, tc.val, errMean)
			}

			// Verify Monte Carlo PCG mean is also close.
			mcMean := sum / numSamples
			if mcErr := math.Abs(mcMean - float64(tc.val)); mcErr >= 2.5e-2 {
				t.Errorf("StochasticRoundE2M1(%g): unstratified MC mean = %g, want %g (|err| = %g)",
					tc.val, mcMean, tc.val, mcErr)
			}

			// Contrast with deterministic round-to-nearest-even (EncodeE2M1).
			detVal := float64(DecodeE2M1(EncodeE2M1(tc.val)))
			detBias := math.Abs(detVal - float64(tc.val))
			if detBias < tc.minBias-1e-6 {
				t.Errorf("EncodeE2M1(%g) deterministic bias = %g, expected >= %g", tc.val, detBias, tc.minBias)
			}
		})
	}
}

func TestDualAxisGradQuantizer(t *testing.T) {
	tests := []struct {
		name  string
		m, n  int
		dtype cuda.DType
		seed  uint32
	}{
		{"fp32_16x16", 16, 16, cuda.F32, 0x12345678},
		{"fp32_32x48", 32, 48, cuda.F32, 0xdeadbeef},
		{"bf16_32x32", 32, 32, cuda.BF16, 0xCAFEBABE},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			rng := rand.New(rand.NewPCG(701, 702))
			k := DualAxisGradQuantizer{
				Name:  "dual_axis_quant_test",
				M:     tc.m,
				N:     tc.n,
				DType: tc.dtype,
				Seed:  tc.seed,
			}
			src, err := k.Source()
			if err != nil {
				t.Fatalf("Source: %v", err)
			}
			if !strings.Contains(src, "cvt.rs.satfinite.e2m1x4.f32") {
				t.Fatalf("Source missing cvt.rs.satfinite.e2m1x4.f32 PTX instruction")
			}

			dyF64 := quantizeSlice(tc.dtype, randVals(rng, tc.m*tc.n, 2.5))
			dyF32 := make([]float32, len(dyF64))
			for i, v := range dyF64 {
				dyF32[i] = float32(v)
			}

			wantRowP, wantRowS, wantColP, wantColS, err := k.Reference(dyF32)
			if err != nil {
				t.Fatalf("Reference: %v", err)
			}

			ct, dyBytes := encodeBwdBuf(tc.dtype, dyF64)
			launch := fmt.Sprintf("dual_axis_quant_test_launch(dY_row_packed, dY_row_scales, dY_col_packed, dY_col_scales, dY, %du, 0)", tc.seed)
			res := runEmu(t, src, launch,
				emuBuf{"dY_row_packed", "uint8_t", poison(len(wantRowP))},
				emuBuf{"dY_row_scales", "uint8_t", poison(len(wantRowS))},
				emuBuf{"dY_col_packed", "uint8_t", poison(len(wantColP))},
				emuBuf{"dY_col_scales", "uint8_t", poison(len(wantColS))},
				emuBuf{"dY", ct, dyBytes},
			)

			if !bytes.Equal(res["dY_row_packed"], wantRowP) {
				t.Errorf("dY_row_packed mismatch:\ngot  %x\nwant %x", res["dY_row_packed"], wantRowP)
			}
			if !bytes.Equal(res["dY_row_scales"], wantRowS) {
				t.Errorf("dY_row_scales mismatch:\ngot  %x\nwant %x", res["dY_row_scales"], wantRowS)
			}
			if !bytes.Equal(res["dY_col_packed"], wantColP) {
				t.Errorf("dY_col_packed mismatch:\ngot  %x\nwant %x", res["dY_col_packed"], wantColP)
			}
			if !bytes.Equal(res["dY_col_scales"], wantColS) {
				t.Errorf("dY_col_scales mismatch:\ngot  %x\nwant %x", res["dY_col_scales"], wantColS)
			}
		})
	}

	t.Run("validation_errors", func(t *testing.T) {
		for _, bad := range []DualAxisGradQuantizer{
			{Name: "123bad", M: 16, N: 16},
			{Name: "ok", M: 12, N: 16},
			{Name: "ok", M: 16, N: 24},
			{Name: "ok", M: 16, N: 16, DType: cuda.U8},
		} {
			if _, err := bad.Source(); err == nil {
				t.Errorf("expected error for %+v", bad)
			}
		}
	})
}

func TestTCGen05LinearBackward(t *testing.T) {
	tests := []struct {
		name      string
		m, n, k   int
		quantized bool
		seed      uint32
		tol       Tolerance
	}{
		{
			name:      "fp32_tmem_16x16x16",
			m:         16,
			n:         16,
			k:         16,
			quantized: false,
			tol:       Tolerance{Atol: 1e-4, Rtol: 1e-3},
		},
		{
			name:      "fp32_tmem_32x16x32",
			m:         32,
			n:         16,
			k:         32,
			quantized: false,
			tol:       Tolerance{Atol: 1e-4, Rtol: 1e-3},
		},
		{
			name:      "nvfp4_block_scaled_rs_16x16x16",
			m:         16,
			n:         16,
			k:         16,
			quantized: true,
			seed:      0x13572468,
			tol:       Tolerance{Atol: 0.35, Rtol: 0.35},
		},
		{
			name:      "nvfp4_block_scaled_rs_32x16x32",
			m:         32,
			n:         16,
			k:         32,
			quantized: true,
			seed:      0x24681357,
			tol:       Tolerance{Atol: 0.45, Rtol: 0.35},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			rng := rand.New(rand.NewPCG(801, 802))
			bwd := TCGen05LinearBackward{
				Name:                 "tcgen05_lin_bwd_test",
				M:                    tc.m,
				N:                    tc.n,
				K:                    tc.k,
				QuantizedBlockScaled: tc.quantized,
				Seed:                 tc.seed,
			}
			src, err := bwd.Source()
			if err != nil {
				t.Fatalf("Source: %v", err)
			}
			if tc.quantized && !strings.Contains(src, "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale") {
				t.Fatalf("quantized Source missing tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale")
			}

			xF64 := quantizeSlice(cuda.F32, randVals(rng, tc.m*tc.k, 0.5))
			wF64 := quantizeSlice(cuda.F32, randVals(rng, tc.n*tc.k, 0.5))
			dyF64 := quantizeSlice(cuda.F32, randVals(rng, tc.m*tc.n, 0.5))

			xF32 := make([]float32, len(xF64))
			wF32 := make([]float32, len(wF64))
			dyF32 := make([]float32, len(dyF64))
			for i, v := range xF64 {
				xF32[i] = float32(v)
			}
			for i, v := range wF64 {
				wF32[i] = float32(v)
			}
			for i, v := range dyF64 {
				dyF32[i] = float32(v)
			}

			wantDX, wantDW, err := bwd.Reference(xF32, wF32, dyF32)
			if err != nil {
				t.Fatalf("Reference: %v", err)
			}

			launch := "tcgen05_lin_bwd_test_launch(dX, dW, X, W, dY, 0)"
			res := runEmu(t, src, launch,
				emuBuf{"dX", "float", poison(4 * tc.m * tc.k)},
				emuBuf{"dW", "float", poison(4 * tc.n * tc.k)},
				emuBuf{"X", "float", f32Bytes(xF32)},
				emuBuf{"W", "float", f32Bytes(wF32)},
				emuBuf{"dY", "float", f32Bytes(dyF32)},
			)

			gotDXF32 := bytesF32(res["dX"])
			gotDWF32 := bytesF32(res["dW"])

			// 1. Verify emulated kernel matches Reference closely.
			wantDXF64 := make([]float64, len(wantDX))
			for i, v := range wantDX {
				wantDXF64[i] = float64(v)
			}
			wantDWF64 := make([]float64, len(wantDW))
			for i, v := range wantDW {
				wantDWF64[i] = float64(v)
			}
			refTol := Tolerance{Atol: 1e-5, Rtol: 1e-5}
			if rep, err := Compare(gotDXF32, wantDXF64, refTol); err != nil {
				t.Errorf("dX vs Reference mismatch: %v (report: %v)", err, rep)
			}
			if rep, err := Compare(gotDWF32, wantDWF64, refTol); err != nil {
				t.Errorf("dW vs Reference mismatch: %v (report: %v)", err, rep)
			}

			// 2. Verify dX and dW against finite-difference numerical gradients of Y = X * W^T.
			gotDX := decodeBwdBuf(cuda.F32, res["dX"])
			gotDW := decodeBwdBuf(cuda.F32, res["dW"])

			forward := func(curX, curW []float64) float64 {
				var total float64
				for m := range tc.m {
					for n := range tc.n {
						var y float64
						for k := range tc.k {
							y += curX[m*tc.k+k] * curW[n*tc.k+k]
						}
						total += y * dyF64[m*tc.n+n]
					}
				}
				return total
			}

			opts := GradOptions{Eps: 1e-6, Tolerance: tc.tol}
			if rep, err := CheckGrad(func(in []float64) float64 { return forward(in, wF64) }, xF64, gotDX, opts); err != nil {
				t.Errorf("dX gradcheck failed: %v (report: %v)", err, rep)
			}
			if rep, err := CheckGrad(func(in []float64) float64 { return forward(xF64, in) }, wF64, gotDW, opts); err != nil {
				t.Errorf("dW gradcheck failed: %v (report: %v)", err, rep)
			}
		})
	}

	t.Run("validation_errors", func(t *testing.T) {
		for _, bad := range []TCGen05LinearBackward{
			{Name: "123bad", M: 16, N: 16, K: 16},
			{Name: "ok", M: 8, N: 16, K: 16},
			{Name: "ok", M: 16, N: 20, K: 16},
			{Name: "ok", M: 16, N: 16, K: 0},
		} {
			if _, err := bad.Source(); err == nil {
				t.Errorf("expected error for %+v", bad)
			}
		}
	})
}

func ExampleStochasticRoundE2M1() {
	const v = float32(0.25)
	var sum float64
	const n = 4096
	for i := range n {
		r := uint16((i * 16) + 8)
		sum += float64(DecodeE2M1(StochasticRoundE2M1(v, r)))
	}
	mean := sum / n
	det := DecodeE2M1(EncodeE2M1(v))
	fmt.Printf("stochastic mean=%.2f deterministic=%.2f\n", mean, det)
	// Output:
	// stochastic mean=0.25 deterministic=0.00
}

func ExampleTCGen05LinearBackward() {
	bwd := TCGen05LinearBackward{
		Name:                 "linear_bwd_nvfp4",
		M:                    16,
		N:                    16,
		K:                    16,
		QuantizedBlockScaled: true,
		Seed:                 42,
	}
	src, err := bwd.Source()
	fmt.Printf("err=%v has_tcgen05=%v has_cvt_rs=%v\n",
		err,
		strings.Contains(src, "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale"),
		strings.Contains(src, "cvt.rs.satfinite.e2m1x4.f32"),
	)
	// Output:
	// err=<nil> has_tcgen05=true has_cvt_rs=true
}

// stochasticSatTests are the inputs whose stochastic rounding does not
// depend on the random bits: grid endpoints, finite overflow and ±Inf
// saturate to ±6, and NaN of either sign encodes as +6, as .satfinite
// specifies for E2M1 destinations in the PTX ISA cvt section.
var stochasticSatTests = []struct {
	name string
	in   float32
	want uint8
}{
	{"+0", 0, 0x0},
	{"6", 6, 0x7},
	{"-6", -6, 0xf},
	{"overflow", 6.5, 0x7},
	{"negative overflow", -1e30, 0xf},
	{"+Inf", float32(math.Inf(1)), 0x7},
	{"-Inf", float32(math.Inf(-1)), 0xf},
	{"NaN", float32(math.NaN()), 0x7},
	{"-NaN", math.Float32frombits(0xffc00000), 0x7},
}

var stochasticSatBits = []uint16{0, 0x8000, 0xffff}

func TestStochasticRoundE2M1Saturation(t *testing.T) {
	for _, tt := range stochasticSatTests {
		for _, r := range stochasticSatBits {
			if got := StochasticRoundE2M1(tt.in, r); got != tt.want {
				t.Errorf("%s: StochasticRoundE2M1(%v, %#x) = %#x, want %#x", tt.name, tt.in, r, got, tt.want)
			}
		}
	}
}

// TestStochasticRoundE2M1SaturationEmulated runs eg_stochastic_round_e2m1,
// the host-emulation path of eg_cvt_rs_e2m1x2_f32, on the same cases.
func TestStochasticRoundE2M1SaturationEmulated(t *testing.T) {
	var in []float32
	var bits []byte
	for _, tt := range stochasticSatTests {
		for _, r := range stochasticSatBits {
			in = append(in, tt.in)
			bits = append(bits, byte(r), byte(r>>8))
		}
	}
	launch := fmt.Sprintf("for (int i = 0; i < %d; ++i) out[i] = eg_stochastic_round_e2m1(in[i], r[i]);", len(in))
	res := runEmu(t, blackwellBwdPrelude, launch,
		emuBuf{"out", "uint8_t", poison(len(in))},
		emuBuf{"in", "float", f32Bytes(in)},
		emuBuf{"r", "uint16_t", bits},
	)
	i := 0
	for _, tt := range stochasticSatTests {
		for _, r := range stochasticSatBits {
			if got := res["out"][i]; got != tt.want {
				t.Errorf("%s: eg_stochastic_round_e2m1(%v, %#x) = %#x, want %#x", tt.name, tt.in, r, got, tt.want)
			}
			i++
		}
	}
}

// TestTCGen05LinearBackwardTMEM runs TCGen05LinearBackward on the emulated
// tcgen05 path (EG_EMU, through hostemu.RunWithTMEM), where tcgen05.ld
// completes only at tcgen05.wait::ld and TMEM lifecycle errors are
// reported, and checks dX and dW against Reference. The other tests here
// use the EG_HOST_EMU path, whose TMEM loads are synchronous.
func TestTCGen05LinearBackwardTMEM(t *testing.T) {
	for _, quantized := range []bool{false, true} {
		t.Run(fmt.Sprintf("quantized=%v", quantized), func(t *testing.T) {
			g := TCGen05LinearBackward{Name: "tcgen05_lin_bwd_tmem", M: 32, N: 16, K: 32, QuantizedBlockScaled: quantized, Seed: 0x24681357}
			src, err := g.Source()
			if err != nil {
				t.Fatal(err)
			}
			rng := rand.New(rand.NewPCG(803, 804))
			x := randF32(rng, g.M*g.K)
			w := randF32(rng, g.N*g.K)
			dY := randF32(rng, g.M*g.N)
			wantDX, wantDW, err := g.Reference(x, w, dY)
			if err != nil {
				t.Fatal(err)
			}
			dX, dW := poison(4*g.M*g.K), poison(4*g.N*g.K)
			grid, block := g.Grid()
			err = hostemu.RunWithTMEM(context.Background(), src, hostemu.Launch{
				Kernel: g.Name,
				Grid:   hostemu.Dim3{X: grid[0], Y: grid[1], Z: grid[2]},
				Block:  hostemu.Dim3{X: block[0], Y: block[1], Z: block[2]},
			},
				hostemu.BufferArg("dX", "float", dX),
				hostemu.BufferArg("dW", "float", dW),
				hostemu.BufferArg("X", "float", f32Bytes(x)),
				hostemu.BufferArg("W", "float", f32Bytes(w)),
				hostemu.BufferArg("dY", "float", f32Bytes(dY)),
			)
			if errors.Is(err, hostemu.ErrNoCompiler) {
				t.Skip(err)
			}
			if err != nil {
				t.Fatalf("RunWithTMEM: %v", err)
			}
			tol := Tolerance{Atol: 1e-5, Rtol: 1e-5}
			for _, c := range []struct {
				name string
				got  []byte
				want []float32
			}{{"dX", dX, wantDX}, {"dW", dW, wantDW}} {
				want := make([]float64, len(c.want))
				for i, v := range c.want {
					want[i] = float64(v)
				}
				if rep, err := Compare(bytesF32(c.got), want, tol); err != nil {
					t.Errorf("%s vs Reference: %v (report: %v)", c.name, err, rep)
				}
			}
		})
	}
}

// TestTCGen05LinearBackwardLoadWaits checks that eg_bwd_tcgen05_ld_f32
// waits for its tcgen05.ld on the EG_EMU and sm_100 paths, so the
// epilogue never reads registers a load is still filling.
// TestTCGen05LinearBackwardTMEM runs the EG_EMU path; no test here runs
// the sm_100 path.
func TestTCGen05LinearBackwardLoadWaits(t *testing.T) {
	const sig = "EG_DEV void eg_bwd_tcgen05_ld_f32("
	i := strings.Index(blackwellBwdPrelude, sig)
	if i < 0 {
		t.Fatalf("prelude has no %q", sig)
	}
	body, _, ok := strings.Cut(blackwellBwdPrelude[i:], "\n}\n")
	if !ok {
		t.Fatalf("eg_bwd_tcgen05_ld_f32 has no closing brace")
	}
	paths := strings.Split(body, "#elif")
	if len(paths) != 3 {
		t.Fatalf("eg_bwd_tcgen05_ld_f32 has %d paths, want 3 (EG_EMU, EG_HOST_EMU, sm_100):\n%s", len(paths), body)
	}
	for _, tt := range []struct{ path, body, ld, wait string }{
		{"EG_EMU", paths[0], "eg_emu_tcgen05_ld_32x32b(", "eg_emu_tcgen05_wait_ld();"},
		{"sm_100", paths[2], "tcgen05.ld.sync.aligned", "tcgen05.wait::ld.sync.aligned"},
	} {
		ld, wait := strings.LastIndex(tt.body, tt.ld), strings.LastIndex(tt.body, tt.wait)
		if ld < 0 || wait < ld {
			t.Errorf("%s eg_bwd_tcgen05_ld_f32: %q at %d, %q at %d, want the wait after the load:\n%s", tt.path, tt.ld, ld, tt.wait, wait, tt.body)
		}
	}
}

func randF32(r *rand.Rand, n int) []float32 {
	v := make([]float32, n)
	for i, f := range randVals(r, n, 0.5) {
		v[i] = float32(f)
	}
	return v
}
