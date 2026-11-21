package main

import (
	"bytes"
	"context"
	"fmt"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/nn/hostemu"
)

// emuQuantRows runs ServeQuantRowsFP8 from src on the host.
func emuQuantRows(t *testing.T, src string, x []float32, rows, k int) (q []byte, scale []float32) {
	t.Helper()
	if _, err := hostemu.Compiler(); err != nil {
		t.Skipf("cudahostemu: %v", err)
	}
	out, err := hostemu.Run(context.Background(), t.TempDir(), hostemu.Program{
		Source: src,
		Launch: fmt.Sprintf("eg_emu_launch(dim3(%d), dim3(256), 0, ServeQuantRowsFP8, x, q, s, %d)", rows, k),
		Buffers: []hostemu.Buffer{
			{Name: "x", CType: "float", Data: leBytes(x)},
			{Name: "q", CType: "unsigned char", Data: hostemu.Poison(rows * k)},
			{Name: "s", CType: "float", Data: hostemu.Poison(4 * rows)},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	s := readF32(out["s"])
	scale = make([]float32, len(s))
	for i, v := range s {
		scale[i] = float32(v)
	}
	return out["q"], scale
}

// quantRowsInput returns 6 rows of k values for the quantizer tests: every
// bfloat16 value of magnitude at most 448, then every midpoint between
// adjacent e4m3 values and its float32 neighbours with 448, so both rows
// have scale 1; two random rows; an all-zero row; and the midpoints again
// times the scale 5/448, which is not a power of two, with their float32
// neighbours and 5, so that values land on both sides of each tie after
// the division.
func quantRowsInput() (x []float32, k int) {
	var all, mids []float32
	for b := range 1 << 16 {
		v := math.Float32frombits(uint32(b) << 16)
		if math.Abs(float64(v)) <= e4m3Max {
			all = append(all, v)
		}
	}
	for b := range uint8(0x7e) {
		mid := (DecodeFP8E4M3(b) + DecodeFP8E4M3(b+1)) / 2
		for _, v := range []float32{mid, math.Nextafter32(mid, 0), math.Nextafter32(mid, 1000)} {
			mids = append(mids, v, -v)
		}
	}
	k = len(all)
	mids = append(mids, e4m3Max)
	rng := rand.New(rand.NewPCG(5, 6))
	x = make([]float32, 6*k)
	copy(x, all)
	copy(x[k:], mids)
	for i := 2 * k; i < 4*k; i++ {
		x[i] = float32(rng.NormFloat64() * math.Ldexp(1, rng.IntN(16)-8))
	}
	const s = float32(5.0 / 448)
	var scaled []float32
	for _, m := range mids[:len(mids)-1] {
		v := m * s
		for range 3 {
			scaled = append(scaled, v)
			v = math.Nextafter32(v, 0)
		}
		v = math.Nextafter32(m*s, 1000)
		for range 2 {
			scaled = append(scaled, v)
			v = math.Nextafter32(v, 1000)
		}
	}
	scaled = append(scaled, 5)
	if len(scaled) > k {
		panic("quantRowsInput: scaled ties do not fit a row")
	}
	copy(x[5*k:], scaled)
	return x, k
}

// TestServeQuantRowsFP8Host checks ServeQuantRowsFP8 under cudahostemu
// byte for byte, and its scales bit for bit, against QuantizeActivationRowsE4M3 on
// quantRowsInput: its first two rows check to_e4m3 itself on every
// bfloat16 value in range and at every rounding tie.
func TestServeQuantRowsFP8Host(t *testing.T) {
	x, k := quantRowsInput()
	want, wantScale, err := QuantizeActivationRowsE4M3(x, 6, k)
	if err != nil {
		t.Fatal(err)
	}
	if wantScale[0] != 1 || wantScale[1] != 1 {
		t.Fatalf("scales %v: the first two rows must have scale 1", wantScale[:2])
	}
	got, gotScale := emuQuantRows(t, f32Source(), x, 6, k)
	for r := range 6 {
		if math.Float32bits(gotScale[r]) != math.Float32bits(wantScale[r]) {
			t.Errorf("row %d: scale %g, want %g", r, gotScale[r], wantScale[r])
		}
	}
	if i := firstDiff(got, want); i >= 0 {
		t.Errorf("byte %d (row %d, value %g): %#02x, want %#02x", i, i/k, x[i], got[i], want[i])
	}
}

func firstDiff(a, b []byte) int {
	if bytes.Equal(a, b) {
		return -1
	}
	for i := range min(len(a), len(b)) {
		if a[i] != b[i] {
			return i
		}
	}
	return min(len(a), len(b))
}

// TestServeQuantRowsFP8HostNaN checks that a NaN in a row makes its scale
// NaN rather than being dropped by the amax.
func TestServeQuantRowsFP8HostNaN(t *testing.T) {
	x := []float32{1, float32(math.NaN()), 2, 3}
	_, s := emuQuantRows(t, f32Source(), x, 1, len(x))
	if !math.IsNaN(float64(s[0])) {
		t.Errorf("scale %g, want NaN", s[0])
	}
}

// TestServeQuantRowsFP8HostMutants checks that the byte comparison sees
// each way the quantizer could go wrong.
func TestServeQuantRowsFP8HostMutants(t *testing.T) {
	x, k := quantRowsInput()
	const rows = 6
	want, _, err := QuantizeActivationRowsE4M3(x, rows, k)
	if err != nil {
		t.Fatal(err)
	}
	mutants := []struct{ name, old, new string }{
		{"ties away from zero", "(rem == 0x80000u && (m & 1u))", "(rem == 0x80000u)"},
		{"truncation", "if (rem > 0x80000u || (rem == 0x80000u && (m & 1u))) {", "if (false) {"},
		{"divide by the scale", "float p = v * mul;", "float p = v / (1.0f / mul);"},
		{"scale over 240", "return amax / 448.0f; }", "return amax / 240.0f; }"},
		{"per-tensor scale", "float s = act_scale(block_amax(m, red)), mul = act_mul(s);\n    for (int i = threadIdx.x; i < k; i += blockDim.x) qr[i]", "float s = act_scale(blockIdx.x ? 4.0f : block_amax(m, red)), mul = act_mul(s);\n    for (int i = threadIdx.x; i < k; i += blockDim.x) qr[i]"},
	}
	for _, mu := range mutants {
		t.Run(mu.name, func(t *testing.T) {
			if c := strings.Count(serveStepF32CUDA, mu.old); c != 1 {
				t.Fatalf("%q occurs %d times in serve_step_f32.cu, want 1", mu.old, c)
			}
			src := serveStepCUDA + strings.Replace(serveStepF32CUDA, mu.old, mu.new, 1)
			got, _ := emuQuantRows(t, src, x, rows, k)
			if bytes.Equal(got, want) {
				t.Errorf("mutant %q quantizes as the reference does", mu.name)
			}
		})
	}
}

// emuGemvFP8 runs ServeGemvFP8 from src on the host.
func emuGemvFP8(t *testing.T, src string, qx []byte, sx []float32, qw []byte, sw, y0 []float32, rows, n, k int, accumulate bool) []float64 {
	t.Helper()
	if _, err := hostemu.Compiler(); err != nil {
		t.Skipf("cudahostemu: %v", err)
	}
	acc := 0
	if accumulate {
		acc = 1
	}
	out, err := hostemu.Run(context.Background(), t.TempDir(), hostemu.Program{
		Source: src,
		Launch: fmt.Sprintf("eg_emu_launch(dim3(%d, %d), dim3(%d), 0, ServeGemvFP8, xq, xs, w, ws, y, %d, %d, %d, %d)",
			(n+serveMatmulWarps-1)/serveMatmulWarps, (rows+serveMatmulRows-1)/serveMatmulRows, serveMatmulWarps*32, rows, n, k, acc),
		Buffers: []hostemu.Buffer{
			{Name: "xq", CType: "unsigned char", Data: qx},
			{Name: "xs", CType: "float", Data: leBytes(sx)},
			{Name: "w", CType: "unsigned char", Data: qw},
			{Name: "ws", CType: "float", Data: leBytes(sw)},
			{Name: "y", CType: "float", Data: leBytes(y0)},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	return readF32(out["y"])
}

// mutateKernel returns src with old replaced by new inside the kernel
// named name, or anywhere in src if name is empty; old must occur there
// exactly once.
func mutateKernel(t *testing.T, src, name, old, new string) string {
	t.Helper()
	if name == "" {
		if c := strings.Count(src, old); c != 1 {
			t.Fatalf("%q occurs %d times, want 1", old, c)
		}
		return strings.Replace(src, old, new, 1)
	}
	start := strings.Index(src, `extern "C" __global__ void `+name+"(")
	if start < 0 {
		t.Fatalf("no kernel %s", name)
	}
	end := len(src)
	if i := strings.Index(src[start+1:], `extern "C"`); i >= 0 {
		end = start + 1 + i
	}
	body := src[start:end]
	if c := strings.Count(body, old); c != 1 {
		t.Fatalf("%q occurs %d times in %s, want 1", old, c, name)
	}
	return src[:start] + strings.Replace(body, old, new, 1) + src[end:]
}

// fp8Inputs returns quantized random activations and weights, some of
// them e4m3 subnormals, with y0.
func fp8Inputs(t *testing.T, rows, n, k int, seed uint64) (x []float32, qx []byte, sx []float32, qw []byte, sw, y0 []float32) {
	t.Helper()
	rng := rand.New(rand.NewPCG(seed, 9))
	x = make([]float32, rows*k)
	for i := range x {
		x[i] = float32(rng.NormFloat64() * 4)
	}
	w := make([]float32, n*k)
	for i := range w {
		w[i] = float32(rng.NormFloat64() / 32)
	}
	// Every fifth value is small enough to quantize to an e4m3 subnormal.
	for i := 0; i < len(x); i += 5 {
		x[i] = float32(rng.NormFloat64() * 1e-4)
	}
	for i := 2; i < len(w); i += 5 {
		w[i] = float32(rng.NormFloat64() * 1e-6)
	}
	var err error
	if qx, sx, err = QuantizeActivationRowsE4M3(x, rows, k); err != nil {
		t.Fatal(err)
	}
	if qw, sw, err = QuantizeWeightRowsE4M3(w, n, k); err != nil {
		t.Fatal(err)
	}
	y0 = make([]float32, rows*n)
	for i := range y0 {
		y0[i] = 2*rng.Float32() - 1
	}
	return x, qx, sx, qw, sw, y0
}

// fp8ErrorBound returns, per output, the rounding error ServeGemvFP8 can
// reach against fp8RowsReference: each product is exact, the k-term
// float32 sum is within γ_k·Σ|products| (Higham §3.1), the two scale
// multiplies add 2u relative, and accumulating adds u·|y|; u = 2⁻²⁴.
func fp8ErrorBound(qx []byte, sx []float32, qw []byte, sw, y0 []float32, rows, n, k int, accumulate bool) []float64 {
	const u = 0x1p-24
	g := float64(k) * u / (1 - float64(k)*u)
	b := make([]float64, rows*n)
	for r := range rows {
		for j := range n {
			var abs, sum float64
			for i := range k {
				p := float64(DecodeFP8E4M3(qx[r*k+i])) * float64(DecodeFP8E4M3(qw[j*k+i]))
				abs += math.Abs(p)
				sum += p
			}
			s := float64(sx[r]) * float64(sw[j])
			e := s * (g*abs + 3*u*math.Abs(sum))
			if accumulate {
				e += u * (math.Abs(s*sum) + math.Abs(float64(y0[r*n+j])))
			}
			b[r*n+j] = e
		}
	}
	return b
}

// TestServeGemvFP8Host checks ServeGemvFP8 under cudahostemu against
// fp8RowsReference within fp8ErrorBound: one row, rows that fill no tile,
// more than one tile, columns that fill no block, the step's k values,
// and both accumulate settings.
func TestServeGemvFP8Host(t *testing.T) {
	tests := []struct {
		rows, n, k int
		accumulate bool
	}{
		{1, 37, 4096, false},
		{1, 16, 14336, true},
		{3, 9, 48, false},
		{8, 13, 528, true},
		{9, 8, 272, false},
	}
	for _, tt := range tests {
		t.Run(fmt.Sprintf("%dx%dx%d/acc=%v", tt.rows, tt.n, tt.k, tt.accumulate), func(t *testing.T) {
			_, qx, sx, qw, sw, y0 := fp8Inputs(t, tt.rows, tt.n, tt.k, 1)
			want := fp8RowsReference(qx, sx, qw, sw, y0, tt.rows, tt.n, tt.k, tt.accumulate)
			bound := fp8ErrorBound(qx, sx, qw, sw, y0, tt.rows, tt.n, tt.k, tt.accumulate)
			got := emuGemvFP8(t, f32Source(), qx, sx, qw, sw, y0, tt.rows, tt.n, tt.k, tt.accumulate)
			if d, bad := compareBound(want, got, bound); bad != 0 {
				t.Errorf("%d of %d outputs outside the bound (max abs error %g)", bad, len(want), d)
			}
		})
	}
}

// TestServeGemvFP8HostMutants checks that the bound sees each way the
// GEMV could go wrong.
func TestServeGemvFP8HostMutants(t *testing.T) {
	const rows, n, k = 9, 13, 80
	_, qx, sx, qw, sw, y0 := fp8Inputs(t, rows, n, k, 2)
	want := fp8RowsReference(qx, sx, qw, sw, y0, rows, n, k, true)
	bound := fp8ErrorBound(qx, sx, qw, sw, y0, rows, n, k, true)
	mutants := []struct{ name, old, new string }{
		{"accumulate ignored", "float v = warp_sum(acc[t]) * xs[r0 + t] * sw;\n            if (lane == 0) {\n                float* yp = y + (long long)(r0 + t) * n + j;\n                *yp = accumulate ? *yp + v : v;",
			"float v = warp_sum(acc[t]) * xs[r0 + t] * sw;\n            if (lane == 0) {\n                float* yp = y + (long long)(r0 + t) * n + j;\n                *yp = v;"},
		{"weight scale dropped", "float sw = ws[j];", "float sw = 1.0f;"},
		{"activation scale dropped", "warp_sum(acc[t]) * xs[r0 + t] * sw;", "warp_sum(acc[t]) * xs[r0] * sw;"},
		{"subnormals flushed (from_e4m3)", "float v = __uint_as_float((b & 0x7fu) << 20) * 0x1p120f;", "float v = (b & 0x78u) ? __uint_as_float((b & 0x7fu) << 20) * 0x1p120f : 0.0f;"},
		{"sign dropped (from_e4m3)", "return (b & 0x80u) ? -v : v;", "return v;"},
		{"last chunk dropped", "c < k / 16; c += WARP)", "c < k / 16 - 1; c += WARP)"},
	}
	for _, mu := range mutants {
		t.Run(mu.name, func(t *testing.T) {
			// A mutant named for a helper changes the helper, which
			// every fp8 kernel shares; the others change ServeGemvFP8.
			kernel := "ServeGemvFP8"
			if strings.HasSuffix(mu.name, "(from_e4m3)") {
				kernel = ""
			}
			src := serveStepCUDA + mutateKernel(t, serveStepF32CUDA, kernel, mu.old, mu.new)
			got := emuGemvFP8(t, src, qx, sx, qw, sw, y0, rows, n, k, true)
			if _, bad := compareBound(want, got, bound); bad == 0 {
				t.Errorf("mutant %q passes the comparison", mu.name)
			}
		})
	}
}
