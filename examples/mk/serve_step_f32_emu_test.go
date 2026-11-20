package main

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/nn/hostemu"
)

// f32Source is the source the float32-compute step compiles.
func f32Source() string { return serveStepCUDA + serveStepF32CUDA }

func readF32(b []byte) []float64 {
	out := make([]float64, len(b)/4)
	for i := range out {
		out[i] = float64(math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:])))
	}
	return out
}

// compareF32 counts outputs further from want than 1e-5 relative plus
// 1e-6, and returns the largest absolute error.
func compareF32(want, got []float64) (maxAbs float64, bad int) {
	for i := range want {
		d := math.Abs(want[i] - got[i])
		if math.IsNaN(got[i]) || d > 1e-5*math.Abs(want[i])+1e-6 {
			bad++
		}
		if d > maxAbs || math.IsNaN(d) {
			maxAbs = d
		}
	}
	return maxAbs, bad
}

// emuMatmulW16 runs ServeMatmulW16 from src on the host.
func emuMatmulW16(t *testing.T, src string, x []float32, w []uint16, y0 []float32, rows, n, k int, accumulate bool) []float64 {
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
		Launch: fmt.Sprintf("eg_emu_launch(dim3(%d, %d), dim3(%d), 0, ServeMatmulW16, x, w, y, %d, %d, %d, %d)",
			(n+serveMatmulWarps-1)/serveMatmulWarps, (rows+serveMatmulRows-1)/serveMatmulRows, serveMatmulWarps*32, rows, n, k, acc),
		Buffers: []hostemu.Buffer{
			{Name: "x", CType: "float", Data: leBytes(x)},
			{Name: "w", CType: "unsigned short", Data: leBytes(w)},
			{Name: "y", CType: "float", Data: leBytes(y0)},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	return readF32(out["y"])
}

func matmulInputs(rows, n, k int, seed uint64) (x []float32, w []uint16, y0 []float32) {
	rng := rand.New(rand.NewPCG(seed, 3))
	x = make([]float32, rows*k)
	for i := range x {
		x[i] = 2*rng.Float32() - 1
	}
	w = make([]uint16, n*k)
	for i := range w {
		w[i] = bf16Bits(2*rng.Float32() - 1)
	}
	y0 = make([]float32, rows*n)
	for i := range y0 {
		y0[i] = 2*rng.Float32() - 1
	}
	return x, w, y0
}

func matmulReference(x []float32, w []uint16, y0 []float32, rows, n, k int, accumulate bool) []float64 {
	want := make([]float64, rows*n)
	for r := range rows {
		for j := range n {
			var s float64
			if accumulate {
				s = float64(y0[r*n+j])
			}
			for i := range k {
				s += float64(x[r*k+i]) * float64(math.Float32frombits(uint32(w[j*k+i])<<16))
			}
			want[r*n+j] = s
		}
	}
	return want
}

// TestServeMatmulW16Host checks ServeMatmulW16 under cudahostemu against
// a float64 reference: one row (decode), rows that fill no tile, more
// rows than one tile, columns that fill no block, k not a multiple of a
// warp's 256-value stride, and both accumulate settings.
func TestServeMatmulW16Host(t *testing.T) {
	tests := []struct {
		rows, n, k int
		accumulate bool
	}{
		{1, 37, 64, false},
		{1, 16, 24, true},
		{3, 9, 512, false},
		{9, 13, 40, true},
		{17, 8, 264, false},
	}
	for _, tt := range tests {
		t.Run(fmt.Sprintf("%dx%dx%d/acc=%v", tt.rows, tt.n, tt.k, tt.accumulate), func(t *testing.T) {
			x, w, y0 := matmulInputs(tt.rows, tt.n, tt.k, 1)
			want := matmulReference(x, w, y0, tt.rows, tt.n, tt.k, tt.accumulate)
			got := emuMatmulW16(t, f32Source(), x, w, y0, tt.rows, tt.n, tt.k, tt.accumulate)
			if d, bad := compareF32(want, got); bad != 0 {
				t.Errorf("%d of %d outputs differ from the reference (max abs error %g)", bad, len(want), d)
			}
		})
	}
}

// TestServeMatmulW16HostMutants checks that the comparison sees each way
// the matmul could go wrong.
func TestServeMatmulW16HostMutants(t *testing.T) {
	const rows, n, k = 9, 13, 40
	x, w, y0 := matmulInputs(rows, n, k, 2)
	want := matmulReference(x, w, y0, rows, n, k, true)
	mutants := []struct{ name, old, new string }{
		{"accumulate ignored", "*yp = accumulate ? *yp + v : v;", "*yp = v;"},
		{"second row tile skipped", "int nr = min(MATMUL_ROWS, rows - r0);", "int nr = r0 ? 0 : min(MATMUL_ROWS, rows - r0);"},
		{"high bf16 half dropped", "__uint_as_float(u.w & 0xffff0000u),\n        };", "0.0f,\n        };"},
		{"lane stride short", "c < k / 8; c += WARP)", "c < k / 8 - 1; c += WARP)"},
	}
	for _, mu := range mutants {
		t.Run(mu.name, func(t *testing.T) {
			if c := strings.Count(serveStepF32CUDA, mu.old); c != 1 {
				t.Fatalf("%q occurs %d times in serve_step_f32.cu, want 1", mu.old, c)
			}
			src := serveStepCUDA + strings.Replace(serveStepF32CUDA, mu.old, mu.new, 1)
			got := emuMatmulW16(t, src, x, w, y0, rows, n, k, true)
			if _, bad := compareF32(want, got); bad == 0 {
				t.Errorf("mutant %q passes the comparison", mu.name)
			}
		})
	}
}

// TestServeAttentionF32Host runs ServeAttentionF32 under cudahostemu
// against the float64 reference, with a float32 cache holding the same
// bfloat16-exact values the bfloat16 test uses, at one tile and at
// several.
func TestServeAttentionF32Host(t *testing.T) {
	if _, err := hostemu.Compiler(); err != nil {
		t.Skipf("cudahostemu: %v", err)
	}
	tests := []attentionCase{
		{"2048/t128/tile2048", 8, 1, 128, 2048, 128, 2048, []int32{2047, 999}},
		{"G4/HD96/t64/tile96", 8, 2, 96, 1024, 64, 96, []int32{700, 95, 96, 0}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			q, kc, vc := attentionInputs(tt, 1)
			scale := float32(1 / math.Sqrt(float64(tt.hd)))
			want := attentionReference(q, kc, vc, tt.pos, tt.qHeads, tt.kvHeads, tt.hd, scale)
			widen := func(b []uint16) []float32 {
				f := make([]float32, len(b))
				for i, v := range b {
					f[i] = math.Float32frombits(uint32(v) << 16)
				}
				return f
			}
			src := strings.ReplaceAll(f32Source(), "extern __shared__ float scores[];",
				"float* scores = reinterpret_cast<float*>(eg_emu_dynamic_smem());")
			group := tt.qHeads / tt.kvHeads
			rows := len(tt.pos)
			outLen := rows * tt.qHeads * tt.hd
			out, err := hostemu.Run(context.Background(), t.TempDir(), hostemu.Program{
				Source: src,
				Launch: fmt.Sprintf("eg_emu_launch(dim3(%d, %d), dim3(%d), %d, ServeAttentionF32, qkv, kc, vc, slots, pos, out, %d, %d, %d, %d, %d, 0, 1, __uint_as_float(%#xu))",
					tt.kvHeads, rows, tt.threads, serveAttentionShared(group, tt.hd, tt.tile, tt.threads),
					tt.qHeads, tt.kvHeads, tt.hd, tt.maxSeq, tt.tile, math.Float32bits(scale)),
				Buffers: []hostemu.Buffer{
					{Name: "qkv", CType: "float", Data: leBytes(q)},
					{Name: "kc", CType: "float", Data: leBytes(widen(kc))},
					{Name: "vc", CType: "float", Data: leBytes(widen(vc))},
					{Name: "slots", CType: "int", Data: make([]byte, 4*rows)},
					{Name: "pos", CType: "int", Data: leBytes(tt.pos)},
					{Name: "out", CType: "float", Data: hostemu.Poison(4 * outLen)},
				},
			})
			if err != nil {
				t.Fatal(err)
			}
			if d, bad := compareF32(want, readF32(out["out"])); bad != 0 {
				t.Errorf("%d of %d outputs differ from the reference (max abs error %g)", bad, len(want), d)
			}
		})
	}
}

// emuGemmW16 runs ServeGemmW16 from src on the host.
func emuGemmW16(t *testing.T, src string, x []float32, w []uint16, y0 []float32, rows, n, k int, accumulate bool) []float64 {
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
		Launch: fmt.Sprintf("eg_emu_launch(dim3(%d, %d), dim3(%d), 0, ServeGemmW16, x, w, y, %d, %d, %d, %d)",
			(n+serveGemmBN-1)/serveGemmBN, (rows+serveGemmBM-1)/serveGemmBM, serveGemmThreads, rows, n, k, acc),
		Buffers: []hostemu.Buffer{
			{Name: "x", CType: "float", Data: leBytes(x)},
			{Name: "w", CType: "unsigned short", Data: leBytes(w)},
			{Name: "y", CType: "float", Data: leBytes(y0)},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	return readF32(out["y"])
}

// gemmErrorBound returns, per output, the rounding error a float32 sum
// of its k products in some order can reach: (k+1)u/(1-(k+1)u) times
// the sum of the terms' magnitudes, with u = 2⁻²⁴ (Higham, Accuracy and
// Stability of Numerical Algorithms, §3.1). One more term is y's when
// accumulating.
func gemmErrorBound(x []float32, w []uint16, y0 []float32, rows, n, k int, accumulate bool) []float64 {
	const u = 0x1p-24
	g := float64(k+1) * u / (1 - float64(k+1)*u)
	bound := make([]float64, rows*n)
	for r := range rows {
		for j := range n {
			var s float64
			if accumulate {
				s = math.Abs(float64(y0[r*n+j]))
			}
			for i := range k {
				s += math.Abs(float64(x[r*k+i]) * float64(math.Float32frombits(uint32(w[j*k+i])<<16)))
			}
			bound[r*n+j] = g * s
		}
	}
	return bound
}

// compareBound counts outputs further from want than bound.
func compareBound(want, got, bound []float64) (maxAbs float64, bad int) {
	for i := range want {
		d := math.Abs(want[i] - got[i])
		if math.IsNaN(got[i]) || d > bound[i] {
			bad++
		}
		if d > maxAbs || math.IsNaN(d) {
			maxAbs = d
		}
	}
	return maxAbs, bad
}

// TestServeGemmW16Host checks ServeGemmW16 under cudahostemu against a
// float64 reference, within the float32 rounding bound: the fewest rows matmulF32 sends it, a k that ends
// mid-stage, rows and columns that fill no tile, more than one tile of
// each, and both accumulate settings.
func TestServeGemmW16Host(t *testing.T) {
	tests := []struct {
		rows, n, k int
		accumulate bool
	}{
		{serveMatmulRows + 1, 13, 40, false},
		{17, 64, 24, true},
		{64, 64, 16, false},
		{70, 130, 264, true},
		{129, 65, 48, false},
	}
	for _, tt := range tests {
		t.Run(fmt.Sprintf("%dx%dx%d/acc=%v", tt.rows, tt.n, tt.k, tt.accumulate), func(t *testing.T) {
			x, w, y0 := matmulInputs(tt.rows, tt.n, tt.k, 1)
			want := matmulReference(x, w, y0, tt.rows, tt.n, tt.k, tt.accumulate)
			bound := gemmErrorBound(x, w, y0, tt.rows, tt.n, tt.k, tt.accumulate)
			got := emuGemmW16(t, f32Source(), x, w, y0, tt.rows, tt.n, tt.k, tt.accumulate)
			if d, bad := compareBound(want, got, bound); bad != 0 {
				t.Errorf("%d of %d outputs differ from the reference (max abs error %g)", bad, len(want), d)
			}
		})
	}
}

// TestServeGemmW16HostMutants checks that the comparison sees each way
// the GEMM could go wrong.
func TestServeGemmW16HostMutants(t *testing.T) {
	const rows, n, k = 70, 130, 40
	x, w, y0 := matmulInputs(rows, n, k, 2)
	want := matmulReference(x, w, y0, rows, n, k, true)
	bound := gemmErrorBound(x, w, y0, rows, n, k, true)
	mutants := []struct{ name, old, new string }{
		{"accumulate ignored", "*yp = accumulate ? *yp + acc[i][jj] : acc[i][jj];", "*yp = acc[i][jj];"},
		{"high bf16 half dropped", "ws[lk + 3][lr] = __uint_as_float(u.y & 0xffff0000u);", "ws[lk + 3][lr] = 0.0f;"},
		{"partial k stage dropped", "for (int k0 = 0; k0 < k; k0 += GEMM_BK)", "for (int k0 = 0; k0 + GEMM_BK <= k; k0 += GEMM_BK)"},
		{"second row tile skipped", "if (r >= rows) continue;", "if (r >= rows || r0) continue;"},
		{"no barrier after compute", "__syncthreads();\n    }\n    #pragma unroll\n    for (int i = 0; i < 4; i++) {\n        int r =", "}\n    #pragma unroll\n    for (int i = 0; i < 4; i++) {\n        int r ="},
	}
	for _, mu := range mutants {
		t.Run(mu.name, func(t *testing.T) {
			if c := strings.Count(serveStepF32CUDA, mu.old); c != 1 {
				t.Fatalf("%q occurs %d times in serve_step_f32.cu, want 1", mu.old, c)
			}
			src := serveStepCUDA + strings.Replace(serveStepF32CUDA, mu.old, mu.new, 1)
			got := emuGemmW16(t, src, x, w, y0, rows, n, k, true)
			if _, bad := compareBound(want, got, bound); bad == 0 {
				t.Errorf("mutant %q passes the comparison", mu.name)
			}
		})
	}
}
