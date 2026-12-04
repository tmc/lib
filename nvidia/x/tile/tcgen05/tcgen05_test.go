package tcgen05

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/nn/hostemu"
	"github.com/tmc/lib/nvidia/x/tile/layout"
)

type emuBuf struct {
	name  string
	ctype string
	data  []byte
}

func runEmu(t *testing.T, src, launch string, bufs ...emuBuf) map[string][]byte {
	t.Helper()
	return runEmuFlags(t, nil, src, launch, bufs...)
}

// runEmuFlags is runEmu with flags added to the emulator's compiler flags.
func runEmuFlags(t *testing.T, flags []string, src, launch string, bufs ...emuBuf) map[string][]byte {
	t.Helper()
	cbufs := make([]hostemu.Buffer, len(bufs))
	for i, b := range bufs {
		cbufs[i] = hostemu.Buffer{Name: b.name, CType: b.ctype, Data: b.data}
	}
	res, err := hostemu.Run(t.Context(), t.TempDir(), hostemu.Program{
		Source:  Prelude + src,
		Launch:  launch,
		Buffers: cbufs,
		Flags:   append(strings.Fields(os.Getenv("EG_EMU_FLAGS")), flags...),
	})
	if errors.Is(err, hostemu.ErrNoCompiler) {
		t.Skip("no host C++ compiler; emulated kernel not run")
	}
	if err != nil {
		t.Fatalf("emulated kernel: %v\n--- source ---\n%s", err, Prelude+src)
	}
	return res
}

func poison(n int) []byte { return bytes.Repeat([]byte{0xff}, n) }

func f32Bytes(v []float32) []byte {
	b := make([]byte, 4*len(v))
	for i, f := range v {
		binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(f))
	}
	return b
}

func bytesF32(b []byte) []float32 {
	v := make([]float32, len(b)/4)
	for i := range v {
		v[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return v
}

func u16Bytes(v []uint16) []byte {
	b := make([]byte, 2*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint16(b[2*i:], x)
	}
	return b
}

func randBF16(r *rand.Rand, n int, scale float64) []uint16 {
	out := make([]uint16, n)
	for i := range out {
		out[i] = cuda.BF16bits(float32(r.NormFloat64() * scale))
	}
	return out
}

func randNVFP4(r *rand.Rand, n, k int) GEMMWeights {
	w := GEMMWeights{
		Packed:     make([]uint8, n*(k/2)),
		Scales:     make([]uint8, n*(k/16)),
		GlobalScal: 1.0,
	}
	for i := range w.Packed {
		w.Packed[i] = uint8(r.IntN(256))
	}
	for i := range w.Scales {
		w.Scales[i] = cuda.E4M3bits(float32(0.125 + r.Float64()*0.5))
	}
	return w
}

func decode(d cuda.DType, b []byte) []float64 {
	switch d {
	case cuda.F32:
		out := make([]float64, len(b)/4)
		for i := range out {
			out[i] = float64(math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:])))
		}
		return out
	case cuda.BF16:
		out := make([]float64, len(b)/2)
		for i := range out {
			out[i] = float64(cuda.BF16frombits(binary.LittleEndian.Uint16(b[2*i:])))
		}
		return out
	case cuda.E4M3:
		out := make([]float64, len(b))
		for i, v := range b {
			out[i] = float64(cuda.E4M3frombits(v))
		}
		return out
	}
	return nil
}

func closeTo(got, want []float32, rel, abs float64) (int, bool) {
	for i := range want {
		g, w := float64(got[i]), float64(want[i])
		if math.IsNaN(g) != math.IsNaN(w) {
			return i, false
		}
		if math.Abs(g-w) > abs+rel*math.Abs(w) {
			return i, false
		}
	}
	return -1, true
}

func relL2(got, want []float32) float64 {
	var num, den float64
	for i := range want {
		d := float64(got[i]) - float64(want[i])
		num += d * d
		den += float64(want[i]) * float64(want[i])
	}
	if den == 0 {
		return math.Sqrt(num)
	}
	return math.Sqrt(num / den)
}

func firstDiff(d cuda.DType, got, want []byte) string {
	g, w := decode(d, got), decode(d, want)
	for i := range min(len(g), len(w)) {
		if g[i] != w[i] && !(math.IsNaN(g[i]) && math.IsNaN(w[i])) {
			return fmt.Sprintf("index %d: got %g, want %g", i, g[i], w[i])
		}
	}
	return "length mismatch"
}

func TestTCGen05GEMMSourcePTXInstructions(t *testing.T) {
	for _, wf := range []WeightFormat{WeightBF16, WeightE4M3, WeightNVFP4} {
		g := TCGen05GEMM{
			Name:     "tcgen05_" + wf.String(),
			N:        128,
			K:        64,
			BM:       128,
			BN:       128,
			BK:       64,
			Weight:   wf,
			Out:      cuda.F32,
			Epilogue: TileLinear,
		}
		src, err := g.Source()
		if err != nil {
			t.Fatalf("%v Source: %v", wf, err)
		}
		for _, want := range []string{
			"tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32",
			"tcgen05.mma.cta_group::1",
			"tcgen05.commit",
			"tcgen05.wait::ld.sync.aligned",
			"tcgen05.ld.sync.aligned.32x32b",
			"tcgen05.dealloc.cta_group::1.sync.aligned.b32",
			"eg_emu_tmem_alloc",
			"eg_emu_tmem_dealloc",
			"eg_emu_tcgen05_commit",
			"eg_emu_tcgen05_wait",
			"eg_emu_tcgen05_ld_32x32b",
		} {
			if !strings.Contains(src, want) {
				t.Errorf("%v Source() missing %q", wf, want)
			}
		}
	}
}

func TestTCGen05GEMMEmulated(t *testing.T) {
	tests := []struct {
		name string
		g    TCGen05GEMM
		m    int
	}{
		{
			name: "bf16_linear_f32",
			g: TCGen05GEMM{
				Name:     "tcgen05_bf16_lin",
				N:        128,
				K:        128,
				BM:       128,
				BN:       128,
				BK:       64,
				Weight:   WeightBF16,
				Out:      cuda.F32,
				Epilogue: TileLinear,
			},
			m: 100,
		},
		{
			name: "bf16_silu_bf16_bn256",
			g: TCGen05GEMM{
				Name:     "tcgen05_bf16_silu",
				N:        256,
				K:        128,
				BM:       128,
				BN:       256,
				BK:       64,
				Weight:   WeightBF16,
				Out:      cuda.BF16,
				Epilogue: TileSiLU,
			},
			m: 70,
		},
		{
			name: "bf16_glu_f32",
			g: TCGen05GEMM{
				Name:     "tcgen05_bf16_glu",
				N:        128,
				K:        64,
				BM:       128,
				BN:       128,
				BK:       64,
				Weight:   WeightBF16,
				Out:      cuda.F32,
				Epilogue: TileGLU,
			},
			m: 64,
		},
		{
			name: "e4m3_linear_f32",
			g: TCGen05GEMM{
				Name:     "tcgen05_e4m3_lin",
				N:        128,
				K:        128,
				BM:       128,
				BN:       128,
				BK:       64,
				Weight:   WeightE4M3,
				Out:      cuda.F32,
				Epilogue: TileLinear,
			},
			m: 96,
		},
		{
			name: "nvfp4_linear_f32",
			g: TCGen05GEMM{
				Name:     "tcgen05_nvfp4_lin",
				N:        128,
				K:        128,
				BM:       128,
				BN:       128,
				BK:       64,
				Weight:   WeightNVFP4,
				Out:      cuda.F32,
				Epilogue: TileLinear,
			},
			m: 90,
		},
	}

	r := rand.New(rand.NewPCG(501, 502))
	ctx := context.Background()

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			g := tt.g
			src, err := g.Source()
			if err != nil {
				t.Fatalf("Source: %v", err)
			}
			grid, block := g.Grid(tt.m)
			nout := g.N
			if g.Epilogue == TileGLU {
				nout = g.N / 2
			}
			outBytes := poison(tt.m * nout * g.Out.Bits() / 8)
			launch := hostemu.Launch{
				Kernel:      g.Name,
				Grid:        hostemu.Dim3{X: grid[0], Y: grid[1], Z: grid[2]},
				Block:       hostemu.Dim3{X: block[0], Y: block[1], Z: block[2]},
				SharedBytes: g.SharedBytes(),
			}

			var want []float32
			var args []hostemu.Arg
			args = append(args, hostemu.IntArg(tt.m))

			switch g.Weight {
			case WeightBF16:
				x := randBF16(r, tt.m*g.K, 0.5)
				w := GEMMWeights{BF16: randBF16(r, g.N*g.K, 0.25)}
				want, err = g.Reference(tt.m, x, w)
				if err != nil {
					t.Fatalf("Reference: %v", err)
				}
				args = append(args,
					hostemu.BufferArg("x", "uint16_t", u16Bytes(x)),
					hostemu.BufferArg("w", "uint16_t", u16Bytes(w.BF16)),
					hostemu.BufferArg("out", g.Out.CType(), outBytes),
				)
			case WeightE4M3:
				xE4 := make([]uint8, tt.m*g.K)
				xU16 := make([]uint16, tt.m*g.K)
				for i := range xE4 {
					b := cuda.E4M3bits(float32(r.NormFloat64() * 0.5))
					xE4[i] = b
					xU16[i] = uint16(b)
				}
				w := GEMMWeights{E4M3: make([]uint8, g.N*g.K)}
				for i := range w.E4M3 {
					w.E4M3[i] = cuda.E4M3bits(float32(r.NormFloat64() * 0.25))
				}
				want, err = g.Reference(tt.m, xU16, w)
				if err != nil {
					t.Fatalf("Reference: %v", err)
				}
				args = append(args,
					hostemu.BufferArg("x", "uint8_t", xE4),
					hostemu.BufferArg("w", "uint8_t", w.E4M3),
					hostemu.BufferArg("out", g.Out.CType(), outBytes),
				)
			case WeightNVFP4:
				aFP4 := make([]uint8, tt.m*(g.K/2))
				aScale := make([]uint8, tt.m*(g.K/16))
				bFP4 := make([]uint8, g.N*(g.K/2))
				bScale := make([]uint8, g.N*(g.K/16))
				for i := range aFP4 {
					aFP4[i] = uint8(r.IntN(256))
				}
				for i := range aScale {
					aScale[i] = cuda.E4M3bits(float32(0.125 + r.Float64()*0.5))
				}
				for i := range bFP4 {
					bFP4[i] = uint8(r.IntN(256))
				}
				for i := range bScale {
					bScale[i] = cuda.E4M3bits(float32(0.125 + r.Float64()*0.25))
				}
				want, err = g.ReferenceNVFP4(tt.m, aFP4, aScale, bFP4, bScale)
				if err != nil {
					t.Fatalf("ReferenceNVFP4: %v", err)
				}
				args = append(args,
					hostemu.BufferArg("a_fp4", "uint8_t", aFP4),
					hostemu.BufferArg("a_scale", "uint8_t", aScale),
					hostemu.BufferArg("b_fp4", "uint8_t", bFP4),
					hostemu.BufferArg("b_scale", "uint8_t", bScale),
					hostemu.BufferArg("out", g.Out.CType(), outBytes),
				)
			}

			err = hostemu.RunWithTMEM(ctx, src, launch, args...)
			if errors.Is(err, hostemu.ErrNoCompiler) {
				t.Skip(err)
			}
			if err != nil {
				t.Fatalf("RunWithTMEM: %v", err)
			}

			got := make([]float32, len(want))
			for i, v := range decode(g.Out, outBytes) {
				got[i] = float32(v)
			}

			var ms float64
			for _, v := range want {
				ms += float64(v) * float64(v)
			}
			rel, abs := 1e-5, max(1e-5, 1e-6*math.Sqrt(float64(g.K)*ms/float64(len(want))))
			if g.Out == cuda.BF16 {
				rel = 1.0 / 128
				abs = max(abs, 1e-2)
			}
			if i, ok := closeTo(got, want, rel, abs); !ok {
				t.Fatalf("out[%d] = %g, want %g (relL2 %g)", i, got[i], want[i], relL2(got, want))
			}
		})
	}
}

// ropeInvFreq returns the RoPE inverse frequencies theta^(-2i/dim) as the
// float32 tables the kernels read.
func ropeInvFreq(theta float64, dim int) []float32 {
	f := make([]float32, dim/2)
	for i := range f {
		f[i] = float32(math.Pow(theta, -float64(2*i)/float64(dim)))
	}
	return f
}

// ropePositions spans [0, 131072] with dense small positions, powers of two
// and their neighbours, and pseudo-random positions in between.
func ropePositions() []float32 {
	var p []float32
	for i := range 16 {
		p = append(p, float32(i))
	}
	for s := 16; s <= 131072; s *= 2 {
		p = append(p, float32(s-1), float32(s), float32(s+1))
	}
	r := rand.New(rand.NewPCG(7, 7))
	for range 32 {
		p = append(p, float32(r.IntN(131073)))
	}
	return p
}

// TestRoPETurnsEmulated checks eg_rope_turns and eg_sincos_2pi_f32 against
// float64 sin and cos of pos*inv_freq over pos in [0, 131072], for the
// float32 inv_freq tables of two RoPE thetas. The host emulator evaluates
// eg_sincos_2pi_f32 in float64, so the bound measures the range reduction
// alone; sin.approx.2pi adds at most 2^-20 on the device.
func TestRoPETurnsEmulated(t *testing.T) {
	var pos, freq []float32
	for _, theta := range []float64{10000, 500000} {
		for _, f := range append(ropeInvFreq(theta, 128), 1) {
			for _, p := range ropePositions() {
				pos = append(pos, p)
				freq = append(freq, f)
			}
		}
	}
	n := len(pos)

	// Control: rounding the angle to float32 before sin, as sincosf(pos*f)
	// does, must miss the bound at these positions, or they do not exercise
	// the reduction.
	var naive float64
	for i := range n {
		a := float64(pos[i]) * float64(freq[i])
		naive = max(naive, math.Abs(math.Sin(float64(pos[i]*freq[i]))-math.Sin(a)))
	}
	const bound = 0x1p-22
	if naive <= math.Exp2(-14.2) {
		t.Fatalf("float32 angle control error %g <= 2^-14.2; positions do not exercise range reduction", naive)
	}

	src := `
__global__ void rope_emu(const float* pos, const float* inv_freq, float* turns, float* s, float* c, int n) {
    for (int i = 0; i < n; i++) {
        turns[i] = eg_rope_turns(pos[i], inv_freq[i]);
        eg_sincos_2pi_f32(turns[i], &s[i], &c[i]);
    }
}
`
	res := runEmu(t, src,
		fmt.Sprintf("eg_emu_launch(dim3(1), dim3(1), 0, rope_emu, pos, inv_freq, turns, s, c, %d)", n),
		emuBuf{"pos", "float", f32Bytes(pos)},
		emuBuf{"inv_freq", "float", f32Bytes(freq)},
		emuBuf{"turns", "float", poison(4 * n)},
		emuBuf{"s", "float", poison(4 * n)},
		emuBuf{"c", "float", poison(4 * n)},
	)
	turns, s, c := bytesF32(res["turns"]), bytesF32(res["s"]), bytesF32(res["c"])
	var worst float64
	for i := range n {
		if math.Abs(float64(turns[i])) > 0.5+0x1p-20 {
			t.Fatalf("pos %g inv_freq %g: turns %g outside [-0.5, 0.5]", pos[i], freq[i], turns[i])
		}
		a := float64(pos[i]) * float64(freq[i])
		es := math.Abs(float64(s[i]) - math.Sin(a))
		ec := math.Abs(float64(c[i]) - math.Cos(a))
		if es > bound || ec > bound || math.IsNaN(es) || math.IsNaN(ec) {
			t.Fatalf("pos %g inv_freq %g: sin %g cos %g, want %g %g (error %g %g > 2^-22)",
				pos[i], freq[i], s[i], c[i], math.Sin(a), math.Cos(a), es, ec)
		}
		worst = max(worst, es, ec)
	}
	t.Logf("%d angles: max abs error %g (2^%.1f); float32-angle control %g (2^%.1f)",
		n, worst, math.Log2(worst), naive, math.Log2(naive))
}

// TestSinCos2PiSource checks that eg_sincos_2pi_f32 issues the PTX 9.5
// cycle-domain instructions only under CUDA 13.5 or later, and falls back
// to sincospif otherwise. The host emulator cannot run either branch.
func TestSinCos2PiSource(t *testing.T) {
	i := strings.Index(Prelude, "EG_DEV void eg_sincos_2pi_f32(")
	if i < 0 {
		t.Fatal("Prelude does not define eg_sincos_2pi_f32")
	}
	body := Prelude[i:]
	body = body[:strings.Index(body, "\n}\n")]
	ptx95 := "#elif defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 5))"
	g := strings.Index(body, ptx95)
	e := strings.Index(body, "#else")
	if g < 0 || e < g {
		t.Fatalf("eg_sincos_2pi_f32 lacks the CUDA 13.5 guard:\n%s", body)
	}
	for _, want := range []string{
		`asm("sin.approx.2pi.ftz.f32 %0, %1;" : "=f"(s) : "f"(turns));`,
		`asm("cos.approx.2pi.ftz.f32 %0, %1;" : "=f"(c) : "f"(turns));`,
	} {
		if !strings.Contains(body[g:e], want) {
			t.Errorf("CUDA 13.5 branch missing %s", want)
		}
	}
	if !strings.Contains(body[e:], "sincospif(2.0f * turns, s_out, c_out);") {
		t.Error("pre-13.5 branch does not fall back to sincospif")
	}
}

func TestTCGen05GEMMAdversarialMutations(t *testing.T) {
	ctx := context.Background()
	g := TCGen05GEMM{
		Name:     "tcgen05_mut",
		N:        64,
		K:        64,
		BM:       64,
		BN:       64,
		BK:       64,
		Weight:   WeightBF16,
		Out:      cuda.F32,
		Epilogue: TileLinear,
	}
	src, err := g.Source()
	if err != nil {
		t.Fatal(err)
	}
	const m = 64
	r := rand.New(rand.NewPCG(77, 88))
	x := randBF16(r, m*g.K, 0.5)
	w := randBF16(r, g.N*g.K, 0.25)
	grid, block := g.Grid(m)
	launch := hostemu.Launch{
		Kernel:      g.Name,
		Grid:        hostemu.Dim3{X: grid[0], Y: grid[1], Z: grid[2]},
		Block:       hostemu.Dim3{X: block[0], Y: block[1], Z: block[2]},
		SharedBytes: g.SharedBytes(),
	}

	tests := []struct {
		name    string
		remove  string // line deleted from the source; "" runs it unchanged
		wantErr string // "" wants a clean run
	}{
		{"unmutated", "", ""},
		{"strip_wait", "        eg_tcgen05_mbar_wait(&s_tmem_mbar, (uint32_t)kt & 1u);\n", "before eg_emu_tcgen05_wait()"},
		{"strip_dealloc", "    eg_tmem_dealloc(tmem_d, BN);\n", "leaked"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			mutSrc := src
			if tt.remove != "" {
				mutSrc = strings.Replace(src, tt.remove, "", 1)
				if mutSrc == src {
					t.Fatalf("source has no %q to remove", tt.remove)
				}
			}
			err := hostemu.RunWithTMEM(ctx, mutSrc, launch,
				hostemu.IntArg(m),
				hostemu.BufferArg("x", "uint16_t", u16Bytes(x)),
				hostemu.BufferArg("w", "uint16_t", u16Bytes(w)),
				hostemu.BufferArg("out", "float", poison(4*m*g.N)),
			)
			if errors.Is(err, hostemu.ErrNoCompiler) {
				t.Skip(err)
			}
			switch {
			case tt.wantErr == "" && err != nil:
				t.Fatalf("RunWithTMEM: %v", err)
			case tt.wantErr != "" && (err == nil || !strings.Contains(err.Error(), tt.wantErr)):
				t.Fatalf("RunWithTMEM error = %v, want one containing %q", err, tt.wantErr)
			}
		})
	}
}

// TestTCGen05GEMMLoadWaits checks that eg_tcgen05_ld_f32 waits for its
// tcgen05.ld on both the emulated and the sm_100 paths, so the epilogue
// never reads registers a load is still filling. TestTCGen05GEMMEmulated
// runs the emulated path; no test here runs the sm_100 path.
func TestTCGen05GEMMLoadWaits(t *testing.T) {
	src, err := TCGen05GEMM{Name: "tcgen05_ldwait", N: 128, K: 64, Weight: WeightBF16}.Source()
	if err != nil {
		t.Fatal(err)
	}
	const sig = "EG_DEV void eg_tcgen05_ld_f32("
	i := strings.Index(src, sig)
	if i < 0 {
		t.Fatalf("source has no %q", sig)
	}
	body, _, ok := strings.Cut(src[i:], "\n}\n")
	if !ok {
		t.Fatalf("eg_tcgen05_ld_f32 has no closing brace")
	}
	emu, native, ok := strings.Cut(body, "#elif")
	if !ok {
		t.Fatalf("eg_tcgen05_ld_f32 has no #elif:\n%s", body)
	}
	for _, tt := range []struct{ path, body, ld, wait string }{
		{"emulated", emu, "eg_emu_tcgen05_ld_32x32b(", "eg_emu_tcgen05_wait_ld();"},
		{"sm_100", native, "tcgen05.ld.sync.aligned", "tcgen05.wait::ld.sync.aligned"},
	} {
		ld, wait := strings.LastIndex(tt.body, tt.ld), strings.LastIndex(tt.body, tt.wait)
		if ld < 0 || wait < ld {
			t.Errorf("%s eg_tcgen05_ld_f32: %q at %d, %q at %d, want the wait after the load:\n%s", tt.path, tt.ld, ld, tt.wait, wait, tt.body)
		}
	}
}

// TestTCGen05GEMMWellSynchronized runs layout.CheckSync on TCGen05GEMM
// (NVFP4, N 128, K 128, so 2 K tiles; m 130, so the second CTA row is a
// tail). The PTX in testdata/wellsync is nvcc 13.0.88 -std=c++17 -O3
// -arch=sm_100a -ptx -lineinfo output, frozen. tcgen05_gemm_nvfp4.ptx is the
// kernel as Source used to emit it: it commits to s_tmem_mbar, which it
// never initializes, and nothing waits on it. tcgen05_gemm_nvfp4_emitted.ptx
// is the fixed generator's output, re-recorded with the same command once
// eg_tcgen05_ld_f32 passed the warp's base address instead of the thread's
// row.
func TestTCGen05GEMMWellSynchronized(t *testing.T) {
	const p = "_Z18llama_tcgen05_gemmiPKhS0_S0_S0_Pt_param_"
	tests := []struct {
		file  string
		want  layout.SyncVerdict
		check layout.SyncCheck
		lines []int
	}{
		{"tcgen05_gemm_nvfp4.ptx", layout.SyncRejected, layout.SyncCheckSimulate, []int{469}},
		{"tcgen05_gemm_nvfp4_emitted.ptx", layout.SyncAccepted, "", nil},
	}
	for _, tt := range tests {
		src, err := os.ReadFile("testdata/wellsync/" + tt.file)
		if err != nil {
			t.Fatal(err)
		}
		m, err := ptx.ParseString(string(src))
		if err != nil {
			t.Fatal(err)
		}
		for _, cta := range []int{0, 1} {
			launch := layout.SyncLaunch{
				Block: [3]int{128, 1, 1},
				Grid:  [3]int{1, 2, 1},
				CTA:   [3]int{0, cta, 0},
				Args:  map[string]int64{p + "0": 130},
			}
			r, err := layout.CheckSync(m.Kernels[0], launch)
			if err != nil {
				t.Fatal(err)
			}
			if r.Verdict != tt.want {
				t.Errorf("%s CTA %d: %s %+v, want %s", tt.file, cta, r.Verdict, r.Witness, tt.want)
				continue
			}
			if tt.want == layout.SyncRejected {
				if r.Witness.Check != tt.check || !slices.Equal(r.Witness.Lines, tt.lines) {
					t.Errorf("%s CTA %d: %s %v %s, want %s %v", tt.file, cta, r.Witness.Check, r.Witness.Lines, r.Witness.Message, tt.check, tt.lines)
				}
				continue
			}
			if len(r.Assumptions) != 0 {
				t.Errorf("%s CTA %d: assumptions %v", tt.file, cta, r.Assumptions)
			}
		}
	}
}

// TestTCGen05GEMMSync checks the synchronization TCGen05GEMM emits, for
// every weight format and epilogue: s_tmem_mbar is initialized before its
// first commit, every commit is followed by a wait on it, and the epilogue's
// tcgen05.ld and tcgen05.wait::ld (.sync.aligned, so every thread of the
// warp must execute them) are not under the per-thread m_total test.
// TestTCGen05GEMMWellSynchronized checks the PTX of one configuration.
func TestTCGen05GEMMSync(t *testing.T) {
	for _, w := range []WeightFormat{WeightBF16, WeightE4M3, WeightNVFP4} {
		for _, e := range []TileEpilogue{TileLinear, TileSiLU, TileGLU} {
			src, err := TCGen05GEMM{Name: "tcgen05_sync", N: 128, K: 128, Weight: w, Epilogue: e}.CUDA()
			if err != nil {
				t.Fatal(err)
			}
			name := fmt.Sprintf("%v %v", w, e)
			_, body, ok := strings.Cut(src, "__global__")
			if !ok {
				t.Fatalf("%s: no kernel", name)
			}
			init := strings.Index(body, "eg_tcgen05_mbar_init(&s_tmem_mbar);")
			commit := strings.Index(body, "eg_tcgen05_commit(&s_tmem_mbar);")
			if init < 0 || commit < 0 || init > commit {
				t.Errorf("%s: mbar init at %d, first commit at %d, want init first", name, init, commit)
			}
			commits := strings.Count(body, "eg_tcgen05_commit(&s_tmem_mbar);\n        eg_tcgen05_mbar_wait(&s_tmem_mbar, ")
			if n := strings.Count(body, "eg_tcgen05_commit("); n == 0 || commits != n {
				t.Errorf("%s: %d of %d commits followed by a wait on s_tmem_mbar", name, commits, n)
			}
			ld := strings.Index(body, "eg_tcgen05_ld_f32(")
			if ld < 0 {
				t.Fatalf("%s: no eg_tcgen05_ld_f32", name)
			}
			cond := body[strings.LastIndex(body[:ld], "if ("):]
			cond, _, _ = strings.Cut(cond, "{")
			if strings.Contains(cond, "m_total") {
				t.Errorf("%s: epilogue loads under %q, which depends on the thread", name, strings.TrimSpace(cond))
			}
		}
	}
}

// TestTCGen05ArchGuard verifies that emitted tcgen05/TMEM device helpers
// bound __CUDA_ARCH__ to < 1200 so sm_120/sm_121a (GB10/Thor) targets do not
// attempt tcgen05 PTX instructions.
func TestTCGen05ArchGuard(t *testing.T) {
	src, err := TCGen05GEMM{Name: "tcgen05_arch_guard", N: 128, K: 64, Weight: WeightBF16}.CUDA()
	if err != nil {
		t.Fatal(err)
	}
	const wantGuard = "__CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200"
	var guarded int
	for i, line := range strings.Split(src, "\n") {
		if !strings.Contains(line, "__CUDA_ARCH__ >= 1000") {
			continue
		}
		if !strings.Contains(line, wantGuard) {
			t.Errorf("line %d has bare __CUDA_ARCH__ >= 1000 without < 1200: %s", i+1, strings.TrimSpace(line))
			continue
		}
		guarded++
	}
	if guarded == 0 {
		t.Fatalf("emitted tcgen05 source contained no %q guards", wantGuard)
	}
}
