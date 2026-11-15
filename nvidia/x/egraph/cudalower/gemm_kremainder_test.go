package cudalower

import (
	"fmt"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudadtype"
	"github.com/tmc/lib/nvidia/x/cudatest"
)

// kRemainderCases are SkinnyGEMMs whose K is not a multiple of 256: one
// less and one more than 256, two model hidden sizes (896, 1152), and 2048,
// which has no remainder, as a control. The last two are the GEMMs that
// the K remainder newly admits in other packages' plans, at their exact
// configuration: model's TestCompileArchExprSMs second GEMM (x[4,192] @
// w2[1024,192] as planned for a GB10), and tensorparallel's down
// projection of an intermediate size 1000 split 8 ways (K = 125, so not a
// multiple of 8 and read wholly by the remainder) with its residual add.
var kRemainderCases = []struct {
	name string
	g    SkinnyGEMM
	m    int
}{
	{"k255", SkinnyGEMM{N: 8, K: 255, MaxM: 2, Weight: WeightBF16, Out: F32}, 2},
	{"k257", SkinnyGEMM{N: 8, K: 257, MaxM: 2, Weight: WeightBF16, Out: F32}, 2},
	{"k896", SkinnyGEMM{N: 8, K: 896, MaxM: 3, Weight: WeightBF16, Out: F32}, 3},
	{"k1152", SkinnyGEMM{N: 8, K: 1152, MaxM: 1, Weight: WeightBF16, Out: F32}, 1},
	{"k2048", SkinnyGEMM{N: 8, K: 2048, MaxM: 2, Weight: WeightBF16, Out: F32}, 2},
	{"k896_bf16_r2", SkinnyGEMM{N: 8, K: 896, MaxM: 2, Weight: WeightBF16, Out: BF16, RowsPerBlock: 2, Warps: 4}, 2},
	{"k255_prefetch", SkinnyGEMM{N: 8, K: 255, MaxM: 1, Weight: WeightBF16, Out: F32, Warps: 1, Prefetch: 2}, 1},
	{"k1152_glu", SkinnyGEMM{N: 16, K: 1152, MaxM: 2, Weight: WeightBF16, Out: F32, GLU: true, RowsPerBlock: 4,
		Epilogue: MustLambda("(mul (silu $0) $1)")}, 2},
	{"model_n1024_k192", SkinnyGEMM{N: 1024, K: 192, MaxM: 4, Weight: WeightBF16, Out: BF16, SMs: 48, Prefetch: 2}, 4},
	{"tp_down_n512_k125", SkinnyGEMM{N: 512, K: 125, MaxM: 1, Weight: WeightBF16, Out: F32,
		Epilogue: MustLambda("(add $0 $1)"), Extras: []Operand{{Name: "e1", DType: F32, Broadcast: PerCol}}}, 1},
}

// kRemainderBound is the bound on |got - want| for a K-term FP32 dot
// product of BF16 values against its float64 value, in any summation order:
// each of the K products is exact in FP32 (8-bit by 8-bit significands),
// and a sum of K terms in any order has error at most (K-1)·u·Σ|terms| to
// first order, with u = 2^-24 (Higham, Accuracy and Stability, §4.2). The
// factor 2 covers the second-order term and an FMA contracting a product
// into the sum, which only removes a rounding.
func kRemainderBound(k int, absSum float64) float64 {
	return 2 * float64(k) * 0x1p-24 * absSum
}

// checkKRemainder compares got, g's FP32 output for x, w and e, with a
// float64 reference within kRemainderBound for each output, and BF16 output
// within that bound plus half a BF16 ulp of the reference. With an extra
// (the epilogue (add $0 $1) of a per-column e), the FP32 add adds one
// rounding of the result. It returns the first output out of bounds.
func checkKRemainder(g SkinnyGEMM, m int, x, w []uint16, e []float32, got []float32) error {
	g, err := g.norm()
	if err != nil {
		return err
	}
	cols := g.N
	if g.GLU {
		cols = g.N / 2
	}
	dot := func(r, n int) (sum, abs float64) {
		for k := range g.K {
			p := float64(cudadtype.BF16frombits(x[r*g.K+k])) * float64(cudadtype.BF16frombits(w[n*g.K+k]))
			sum += p
			abs += math.Abs(p)
		}
		return sum, abs
	}
	for r := range m {
		for c := range cols {
			want, abs := dot(r, c)
			bound := kRemainderBound(g.K, abs)
			if g.GLU {
				// The epilogue silu(a)·b of exact a, b; its own error is
				// FP32 rounding of a few operations on |b|·max|silu'| ≤ 1.1.
				up, upAbs := dot(r, g.N/2+c)
				a := want
				want = a / (1 + math.Exp(-a)) * up
				bound = 1.1*bound*math.Abs(up) + math.Abs(a)*kRemainderBound(g.K, upAbs) + 64*0x1p-24*math.Abs(want)
			}
			if e != nil {
				want += float64(e[c])
				bound += math.Abs(want) * 0x1p-24
			}
			if g.Out == BF16 {
				bound += math.Abs(want) * 0x1p-8
			}
			if d := math.Abs(float64(got[r*cols+c]) - want); !(d <= bound) {
				return fmt.Errorf("out[%d,%d] = %g, want %g ± %g (off by %g)", r, c, got[r*cols+c], want, bound, d)
			}
		}
	}
	return nil
}

// kRemainderInputs returns non-dyadic random x [m, K] and w [N, K], and,
// if g has an extra, a random per-column e [N].
func kRemainderInputs(g SkinnyGEMM, m int) (x, w []uint16, e []float32) {
	r := rand.New(rand.NewPCG(uint64(g.K), 7))
	x, w = randBF16(r, m*g.K, 1), randBF16(r, g.N*g.K, 0.05)
	if len(g.Extras) > 0 {
		e = make([]float32, g.N)
		for i := range e {
			e[i] = 2*r.Float32() - 1
		}
	}
	return x, w, e
}

func outFloats(g SkinnyGEMM, b []byte) []float32 {
	if g.Out == F32 {
		return bytesF32(b)
	}
	var f []float32
	for _, u := range bytesU16(b) {
		f = append(f, cudadtype.BF16frombits(u))
	}
	return f
}

// runKRemainderEmu runs src, g's CUDA, under the emulator and returns out.
func runKRemainderEmu(t *testing.T, g SkinnyGEMM, src string, m int, x, w []uint16, e []float32) []float32 {
	t.Helper()
	cols := g.N
	if g.GLU {
		cols = g.N / 2
	}
	grid, block, err := g.Grid()
	if err != nil {
		t.Fatal(err)
	}
	args := "x, w, out"
	bufs := []emuBuf{{"x", "uint16_t", u16Bytes(x)}, {"w", "uint16_t", u16Bytes(w)}}
	if e != nil {
		args = "x, w, e1, out"
		bufs = append(bufs, emuBuf{"e1", "float", f32Bytes(e)})
	}
	bufs = append(bufs, emuBuf{"out", g.Out.cType(), poison(m * cols * g.Out.Bits() / 8)})
	launch := fmt.Sprintf("eg_emu_launch(dim3(%d, %d), dim3(%d), 0, %s<%d>, %s)", grid[0], grid[1], block[0], g.Name, m, args)
	res := runEmu(t, src, launch, bufs...)
	return outFloats(g, res["out"])
}

func TestSkinnyGEMMKRemainderEmulated(t *testing.T) {
	parallelTest(t)
	for _, tt := range kRemainderCases {
		t.Run(tt.name, func(t *testing.T) {
			parallelTest(t)
			g := tt.g
			g.Name = "gemm_" + tt.name
			src, err := g.CUDA()
			if err != nil {
				t.Fatal(err)
			}
			if has := strings.Contains(src, "K remainder"); has != (g.K%256 != 0) {
				t.Fatalf("K %d: source has a K remainder loop: %v", g.K, has)
			}
			x, w, e := kRemainderInputs(g, tt.m)
			if err := checkKRemainder(g, tt.m, x, w, e, runKRemainderEmu(t, g, src, tt.m, x, w, e)); err != nil {
				t.Fatal(err)
			}
		})
	}
}

// TestSkinnyGEMMKRemainderMutants checks that the bound rejects a kernel
// that drops the K remainder, or reads it one value short.
func TestSkinnyGEMMKRemainderMutants(t *testing.T) {
	parallelTest(t)
	for _, mu := range []struct{ name, old, new string }{
		{"remainder dropped", "k < K; k += WARPS * 32)", "k < 0; k += WARPS * 32)"},
		{"remainder one short", "k < K; k += WARPS * 32)", "k < K - 1; k += WARPS * 32)"},
	} {
		for _, i := range []int{1, 2, len(kRemainderCases) - 1} { // K = 257, 896 and 125
			tt := kRemainderCases[i]
			t.Run(mu.name+"/"+tt.name, func(t *testing.T) {
				parallelTest(t)
				g := tt.g
				g.Name = "gemm_mutant"
				src, err := g.CUDA()
				if err != nil {
					t.Fatal(err)
				}
				if n := strings.Count(src, mu.old); n != 1 {
					t.Fatalf("edit %q applies %d times, want 1", mu.old, n)
				}
				src = strings.Replace(src, mu.old, mu.new, 1)
				x, w, e := kRemainderInputs(g, tt.m)
				err = checkKRemainder(g, tt.m, x, w, e, runKRemainderEmu(t, g, src, tt.m, x, w, e))
				if err == nil {
					t.Fatal("mutant passed")
				}
				t.Logf("rejected: %v", err)
			})
		}
	}
}

func TestSkinnyGEMMKRemainderNative(t *testing.T) {
	dev := cudatest.Require(t)
	t.Cleanup(func() { dev.Close() })
	for _, tt := range kRemainderCases {
		t.Run(tt.name, func(t *testing.T) {
			g := tt.g
			g.Name = "gemm_native_" + tt.name
			x, w, e := kRemainderInputs(g, tt.m)
			var extras [][]float32
			if e != nil {
				extras = append(extras, e)
			}
			out, _, err := runGEMMNative(dev, g, loadGEMMNative(t, dev, g, tt.m), tt.m, x, w, false, 0, extras...)
			if err != nil {
				t.Fatal(err)
			}
			if err := checkKRemainder(g, tt.m, x, w, e, outFloats(g, out)); err != nil {
				t.Fatal(err)
			}
		})
	}
}
