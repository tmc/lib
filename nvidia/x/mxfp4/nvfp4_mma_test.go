// SPDX-License-Identifier: Apache-2.0

package mxfp4

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaerrors"
	"github.com/tmc/lib/nvidia/x/cudahostemu"
	"github.com/tmc/lib/nvidia/x/cudatest"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

func TestEmitNVFP4GEMVErrors(t *testing.T) {
	tests := []struct {
		name            string
		fn              string
		cfg             NVFP4GEMVConfig
		wantUnsupported bool
	}{
		{"bad_ident", "1gemv", NVFP4GEMVConfig{N: 16, K: 64, TargetArch: "sm_121a"}, false},
		{"n_not_16", "gemv", NVFP4GEMVConfig{N: 8, K: 64, TargetArch: "sm_121a"}, false},
		{"k_not_64", "gemv", NVFP4GEMVConfig{N: 16, K: 32, TargetArch: "sm_121a"}, false},
		{"sm_89", "gemv", NVFP4GEMVConfig{N: 16, K: 64, TargetArch: "sm_89"}, true},
		{"sm_100a_has_no_mma_sync_block_scale", "gemv", NVFP4GEMVConfig{N: 16, K: 64, TargetArch: "sm_100a"}, true},
		{"sm_121_without_suffix", "gemv", NVFP4GEMVConfig{N: 16, K: 64, TargetArch: "sm_121"}, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := EmitNVFP4GEMV(tt.fn, tt.cfg)
			if err == nil {
				t.Fatal("EmitNVFP4GEMV succeeded, want error")
			}
			if got := errors.Is(err, cudaerrors.ErrUnsupported); got != tt.wantUnsupported {
				t.Fatalf("errors.Is(%v, ErrUnsupported) = %v, want %v", err, got, tt.wantUnsupported)
			}
		})
	}
}

// TestEmitNVFP4GEMVText checks the emitted source at the level of the PTX
// string the inline asm hands to ptxas: the instruction, its operand list,
// and the scale selectors that scale_vec::4X requires.
func TestEmitNVFP4GEMVText(t *testing.T) {
	for _, arch := range []string{"sm_120a", "sm_120f", "sm_121a", "sm_121f"} {
		t.Run(arch, func(t *testing.T) {
			src, err := EmitNVFP4GEMV("nvfp4_gemv", NVFP4GEMVConfig{N: 2048, K: 8192, TargetArch: arch})
			if err != nil {
				t.Fatal(err)
			}
			const want = `asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"`
			if !strings.Contains(src, want) {
				t.Errorf("source lacks the 4X ue4m3 mma with byte-id 0 selectors:\n%s", src)
			}
			if n := strings.Count(src, "mma.sync"); n != 1 {
				t.Errorf("source has %d mma.sync, want 1", n)
			}
			for _, bad := range []string{"ue8m0", "scale_vec::2X", "kind::mxf4.", "%%"} {
				if strings.Contains(src, bad) {
					t.Errorf("source contains %q", bad)
				}
			}
			for _, s := range []string{
				`extern "C" __global__ void __launch_bounds__(32) nvfp4_gemv(`,
				"constexpr int N = 2048, K = 8192,",
				`: "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)`,
				// The addressing simulateNVFP4GEMV mirrors.
				"(lane & 1) ? row1 : row0",
				"for (int kb = 0; kb < K; kb += 64)",
				"const int kbyte = kb / 2;",
				"wa0 = w_packed + row0 * K_BYTES + t * 4",
				"wa1 = w_packed + row1 * K_BYTES + t * 4",
				"xb = x_packed + g * K_BYTES + t * 4",
				"sb = x_scales + g * K_BLOCKS",
				"a2 = *(const uint32_t*)(wa0 + kbyte + 16)",
				"a3 = *(const uint32_t*)(wa1 + kbyte + 16)",
				"b1 = *(const uint32_t*)(xb + kbyte + 16)",
				"sfa = *(const uint32_t*)(sa + kb / 16)",
				"y[c0 * N + row1] = alpha * d2",
				"y[c1 * N + row0] = alpha * d1",
			} {
				if !strings.Contains(src, s) {
					t.Errorf("source lacks %q", s)
				}
			}
		})
	}
}

// TestEmitNVFP4GEMVCompiles compiles the kernel for sm_121a where the
// installed NVRTC can target it.
func TestEmitNVFP4GEMVCompiles(t *testing.T) {
	cudatest.RequireNVRTC(t)
	src, err := EmitNVFP4GEMV("nvfp4_gemv", NVFP4GEMVConfig{N: 512, K: 2048, TargetArch: "sm_121a"})
	if err != nil {
		t.Fatal(err)
	}
	opts := []nvrtcx.Option{nvrtcx.WithName("nvfp4_gemv.cu"), nvrtcx.WithPhysicalArchTarget("sm_121a"), nvrtcx.WithNoCache()}
	if _, err := nvrtcx.Compile(`extern "C" __global__ void probe(float *o) { o[0] = 1.0f; }`, opts...); err != nil {
		t.Skipf("nvrtc cannot target sm_121a: %v", err)
	}
	if _, err := nvrtcx.Compile(src, opts...); err != nil {
		t.Fatalf("compile for sm_121a: %v", err)
	}
}

// TestNVFP4GEMVFragmentsMatchOracle runs the emitted kernel's addressing on
// the host: for every lane of every warp it loads the registers the kernel
// loads, from the offsets the kernel computes. It then rebuilds A, B, SF_A
// and SF_B from those registers using the PTX ISA's m16n8k64 .e2m1 fragment
// and scale_vec::4X selector rules, evaluates D = (A*SF_A)(B*SF_B), and
// compares the stored y with [NVFP4Weight.GEMV] on the dequantized activations.
//
// The addressing below mirrors EmitNVFP4GEMV line for line; the decoding
// does not, so a layout mismatch between the prepacked bytes and the
// fragments shows up as a wrong y.
func TestNVFP4GEMVFragmentsMatchOracle(t *testing.T) {
	for _, batch := range []int{1, 3, 8} {
		f := newNVFP4GEMVFixture(t, 48, 192, batch)
		y := simulateNVFP4GEMV(f.w.Packed, f.w.Scales, f.xPacked, f.xScales, f.w.TensorScale, f.n, f.k, batch)
		f.check(t, y)
	}
}

// TestNVFP4GEMVHostEmu compiles EmitNVFP4GEMV's source as C++ against
// cudahostemu and runs the whole grid, so the emitted addressing, not a Go
// copy of it, is checked against NVFP4Weight.GEMV.
func TestNVFP4GEMVHostEmu(t *testing.T) {
	if testing.Short() {
		t.Skip("compiles and runs the emulator once per batch size")
	}
	for _, batch := range []int{3, 8} {
		f := newNVFP4GEMVFixture(t, 48, 192, batch)
		src, err := EmitNVFP4GEMV("nvfp4_gemv", NVFP4GEMVConfig{N: f.n, K: f.k, TargetArch: "sm_121a"})
		if err != nil {
			t.Fatal(err)
		}
		res, err := cudahostemu.Run(t.Context(), t.TempDir(), cudahostemu.Program{
			Source: src,
			Launch: fmt.Sprintf("eg_emu_launch(dim3(%d), dim3(32), 0, nvfp4_gemv, w_packed, w_scales, x_packed, x_scales, %gf, y, %d)",
				f.n/16, f.w.TensorScale, batch),
			Buffers: []cudahostemu.Buffer{
				{Name: "w_packed", CType: "uint8_t", Data: f.w.Packed},
				{Name: "w_scales", CType: "uint8_t", Data: f.w.Scales},
				{Name: "x_packed", CType: "uint8_t", Data: f.xPacked},
				{Name: "x_scales", CType: "uint8_t", Data: f.xScales},
				{Name: "y", CType: "float", Data: cudahostemu.Poison(4 * batch * f.n)},
			},
		})
		if errors.Is(err, cudahostemu.ErrNoCompiler) {
			t.Skip("no host C++ compiler")
		}
		if err != nil {
			t.Fatal(err)
		}
		y := make([]float32, batch*f.n)
		for i := range y {
			y[i] = math.Float32frombits(binary.LittleEndian.Uint32(res["y"][4*i:]))
		}
		f.check(t, y)
	}
}

// nvfp4GEMVFixture is an NVFP4 weight, a batch of NVFP4 activations, and the
// oracle's y for them.
type nvfp4GEMVFixture struct {
	n, k, batch      int
	w                *NVFP4Weight
	xPacked, xScales []byte
	want             []float32 // [batch, n]
}

func newNVFP4GEMVFixture(t *testing.T, n, k, batch int) *nvfp4GEMVFixture {
	t.Helper()
	rng := rand.New(rand.NewPCG(3, uint64(batch)))
	w := make([]float32, n*k)
	for i := range w {
		w[i] = float32(rng.NormFloat64())
	}
	q, err := PackNVFP4Weight(w, n, k)
	if err != nil {
		t.Fatal(err)
	}
	f := &nvfp4GEMVFixture{n: n, k: k, batch: batch, w: q,
		xPacked: make([]byte, batch*k/2), xScales: make([]byte, batch*k/16)}
	for b := range batch {
		x := make([]float32, k)
		for i := range x {
			x[i] = float32(rng.NormFloat64())
		}
		p, s, err := PackE2M1WithE4M3Scale(x)
		if err != nil {
			t.Fatal(err)
		}
		copy(f.xPacked[b*k/2:], p)
		copy(f.xScales[b*k/16:], s)
		xDeq, err := UnpackE2M1WithE4M3Scale(p, s, k)
		if err != nil {
			t.Fatal(err)
		}
		want, err := q.GEMV(xDeq)
		if err != nil {
			t.Fatal(err)
		}
		f.want = append(f.want, want...)
	}
	return f
}

// check compares a kernel's y, [batch, n], with the oracle.
func (f *nvfp4GEMVFixture) check(t *testing.T, y []float32) {
	t.Helper()
	for i, want := range f.want {
		if !closeRel(y[i], want, 1e-4) {
			t.Fatalf("batch %d: y[%d, %d] = %v, want %v", f.batch, i/f.n, i%f.n, y[i], want)
		}
	}
}

// simulateNVFP4GEMV executes EmitNVFP4GEMV's kernel for grid n/16.
func simulateNVFP4GEMV(wPacked, wScales, xPacked, xScales []byte, alpha float32, n, k, batch int) []float32 {
	u32 := func(b []byte, off int) uint32 { return binary.LittleEndian.Uint32(b[off:]) }
	kBytes, kBlocks := k/2, k/16
	y := make([]float32, batch*n)
	for block := range n / 16 {
		type regs struct{ a, b [4]uint32 }
		var lanes [32]regs
		var sfa, sfb [32]uint32
		var d [32][4]float64
		for kb := 0; kb < k; kb += 64 {
			kbyte := kb / 2
			for lane := range 32 {
				g, t := lane>>2, lane&3
				row0, row1 := block*16+g, block*16+g+8
				wa0, wa1, xb := row0*kBytes+t*4, row1*kBytes+t*4, g*kBytes+t*4
				lanes[lane].a = [4]uint32{
					u32(wPacked, wa0+kbyte), u32(wPacked, wa1+kbyte),
					u32(wPacked, wa0+kbyte+16), u32(wPacked, wa1+kbyte+16),
				}
				sa := row0 * kBlocks
				if lane&1 != 0 {
					sa = row1 * kBlocks
				}
				sfa[lane] = u32(wScales, sa+kb/16)
				lanes[lane].b, sfb[lane] = [4]uint32{}, 0
				if g < batch {
					lanes[lane].b[0] = u32(xPacked, xb+kbyte)
					lanes[lane].b[1] = u32(xPacked, xb+kbyte+16)
					sfb[lane] = u32(xScales, g*kBlocks+kb/16)
				}
			}

			// Decode per the PTX ISA. A: element i of lane's fragment is
			// nibble i%8 of register i/8; row = g (+8 for registers 1, 3),
			// col = t*8 + i%8 (+32 for registers 2, 3).
			var A [16][64]float64
			var B [64][8]float64
			var sfA [16][4]float64
			var sfB [4][8]float64
			nib := func(r uint32, j int) float64 { return float64(E2M1Table[r>>(4*j)&0xf]) }
			for lane := range 32 {
				g, t := lane>>2, lane&3
				for i := range 32 {
					row := g
					if (i >= 8 && i < 16) || i >= 24 {
						row += 8
					}
					col := t*8 + i&7
					if i >= 16 {
						col += 32
					}
					A[row][col] = nib(lanes[lane].a[i/8], i%8)
				}
				for i := range 16 {
					row := t*8 + i&7
					if i >= 8 {
						row += 32
					}
					B[row][g] = nib(lanes[lane].b[i/8], i%8)
				}
				// thread-id-a 0: lane%4 == 0 supplies row g, lane%4 == 1
				// row g+8; thread-id-b 0: lane%4 == 0 supplies column g.
				// byte-id 0 with 4X: byte j scales K chunk j.
				switch t {
				case 0:
					for j := range 4 {
						sfA[g][j] = decodeE4M3Spec(uint8(sfa[lane] >> (8 * j)))
						sfB[j][g] = decodeE4M3Spec(uint8(sfb[lane] >> (8 * j)))
					}
				case 1:
					for j := range 4 {
						sfA[g+8][j] = decodeE4M3Spec(uint8(sfa[lane] >> (8 * j)))
					}
				}
			}
			// D fragment: d0,d1 row g cols 2t,2t+1; d2,d3 row g+8.
			for lane := range 32 {
				g, t := lane>>2, lane&3
				for i := range 4 {
					row, col := g, 2*t+i&1
					if i >= 2 {
						row += 8
					}
					for kk := range 64 {
						d[lane][i] += A[row][kk] * sfA[row][kk/16] * B[kk][col] * sfB[kk/16][col]
					}
				}
			}
		}
		for lane := range 32 {
			g, t := lane>>2, lane&3
			row0, row1 := block*16+g, block*16+g+8
			for c, regs := range [2][2]int{{0, 2}, {1, 3}} {
				col := 2*t + c
				if col < batch {
					y[col*n+row0] = alpha * float32(d[lane][regs[0]])
					y[col*n+row1] = alpha * float32(d[lane][regs[1]])
				}
			}
		}
	}
	return y
}
