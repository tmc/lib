package tcgen05

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"testing"
)

// TestUMMANVFP4LagLane checks the emitted NVFP4 prefill kernel through a
// two-stage wrap. All inputs and intermediate sums are small dyadic values.
func TestUMMANVFP4LagLane(t *testing.T) {
	for _, tc := range []struct {
		format string
		kernel string
		ue8m0  bool
		scales [3]byte
	}{
		{"UE4M3", "umma_nvfp4_exact_prefill", false, [3]byte{0x30, 0x38, 0x40}},
		{"UE8M0", "umma_nvfp4_e8m0_prefill", true, [3]byte{126, 127, 128}},
	} {
		t.Run(tc.format, func(t *testing.T) {
			opts := BlockNVFP4GEMM{Name: tc.kernel, N: 128, K: 768, UE8M0: tc.ue8m0}
			testUMMANVFP4LagLane(t, opts, tc.scales)
		})
	}
}

func testUMMANVFP4LagLane(t *testing.T, opts BlockNVFP4GEMM, scaleCodes [3]byte) {
	t.Helper()
	const m = 129
	n, k := opts.N, opts.K
	rng := rand.New(rand.NewPCG(7, 42))
	packed := func(rows int) []byte {
		buf := make([]byte, rows*k/2)
		for i := range buf {
			buf[i] = byte(rng.Uint32())
		}
		return buf
	}
	scales := func(rows int) []byte {
		buf := make([]byte, rows*k/16)
		for i := range buf {
			buf[i] = scaleCodes[rng.IntN(3)]
		}
		return buf
	}
	a, b, sa, sb := packed(m), packed(n), scales(m), scales(n)
	src, err := opts.CUDA()
	if err != nil {
		t.Fatal(err)
	}
	launch := fmt.Sprintf(`
	    eg_tmap ta, tb, tsa, tsb;
	    if (eg_umma_tmap_2d(&ta, a, 1, %[2]d/2, %[1]d, %[2]d/2, 128, 128, true) != cudaSuccess) return 1;
	    if (eg_umma_tmap_2d(&tb, b, 1, %[2]d/2, %[3]d, %[2]d/2, 128, 128, true) != cudaSuccess) return 1;
	    if (eg_umma_tmap_2d(&tsa, sa, 1, %[2]d/16, %[1]d, %[2]d/16, 16, 128, false) != cudaSuccess) return 1;
	    if (eg_umma_tmap_2d(&tsb, sb, 1, %[2]d/16, %[3]d, %[2]d/16, 16, 128, false) != cudaSuccess) return 1;
	    eg_emu_launch(dim3(1, 2), dim3(128), %[4]d, %[5]s, %[1]d, ta, tb, tsa, tsb, gs, out);
	`, m, k, n, opts.SharedBytes(), opts.Name)
	gs := binary.LittleEndian.AppendUint32(nil, math.Float32bits(0.5))
	got := runEmuFlags(t, []string{"-DEG_EMU_LAG_LANE=1"}, src, launch,
		emuBuf{"a", "uint8_t", a}, emuBuf{"b", "uint8_t", b},
		emuBuf{"sa", "uint8_t", sa}, emuBuf{"sb", "uint8_t", sb},
		emuBuf{"gs", "float", gs}, emuBuf{"out", "float", poison(4 * m * n)},
	)["out"]
	magnitude := [...]float32{0, 0.5, 1, 1.5, 2, 3, 4, 6}
	var scaleValue [256]float32
	for i, code := range scaleCodes {
		scaleValue[code] = [...]float32{0.5, 1, 2}[i]
	}
	decode := func(buf, scales []byte, row, col int) float32 {
		code := buf[(row*k+col)/2] >> (4 * (col % 2))
		v := magnitude[code&7]
		if code&8 != 0 {
			v = -v
		}
		return v * scaleValue[scales[row*k/16+col/16]]
	}
	for i := range m {
		for j := range n {
			var sum float32
			for x := range k {
				sum += decode(a, sa, i, x) * decode(b, sb, j, x)
			}
			if v := binary.LittleEndian.Uint32(got[4*(i*n+j):]); v != math.Float32bits(sum*0.5) {
				t.Fatalf("out[%d,%d] = %g, want %g", i, j, math.Float32frombits(v), sum*0.5)
			}
		}
	}
}
