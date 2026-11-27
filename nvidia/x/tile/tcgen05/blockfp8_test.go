package tcgen05

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"testing"
)

func TestBlockFP8LagLane(t *testing.T) {
	const m, n, k = 129, 192, 384
	g := BlockFP8GEMM{Name: "w20_block_fp8", N: n, K: k}
	src, err := g.CUDA()
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(10, 22))
	codes := []byte{0xc0, 0xb8, 0xb0, 0x00, 0x30, 0x38, 0x40}
	values := []float32{-2, -1, -0.5, 0, 0.5, 1, 2}
	input := func(rows int) ([]byte, []float32) {
		buf, ref := make([]byte, rows*k), make([]float32, rows*k)
		for i := range buf {
			j := rng.IntN(len(codes))
			buf[i], ref[i] = codes[j], values[j]
		}
		return buf, ref
	}
	scales := func(rows int) ([]byte, []float32) {
		buf, ref := make([]byte, 0, rows*k/32), make([]float32, rows*k/128)
		for i := range ref {
			ref[i] = float32(rng.IntN(37)+1) / 19
			buf = binary.LittleEndian.AppendUint32(buf, math.Float32bits(ref[i]))
		}
		return buf, ref
	}
	a, av := input(m)
	b, bv := input(n)
	sa, sav := scales(m)
	sb, sbv := scales((n + 127) / 128)
	launch := fmt.Sprintf("eg_emu_launch(dim3(%d,%d),dim3(128),%d,w20_block_fp8,%d,a,b,sa,sb,out);",
		n/64, (m+127)/128, g.SharedBytes(), m)
	out := runEmuFlags(t, []string{"-DEG_EMU_LAG_LANE=1"}, src, launch,
		emuBuf{"a", "uint8_t", a}, emuBuf{"b", "uint8_t", b},
		emuBuf{"sa", "float", sa}, emuBuf{"sb", "float", sb},
		emuBuf{"out", "float", poison(4 * m * n)},
	)["out"]
	for i := range m {
		for j := range n {
			var sum float32
			for h := range k / 128 {
				var partial float32
				for x := range 128 {
					col := h*128 + x
					partial += av[i*k+col] * bv[j*k+col]
				}
				s := sav[i*(k/128)+h] * sbv[(j/128)*(k/128)+h]
				sum = float32(math.FMA(float64(partial), float64(s), float64(sum)))
			}
			if got := binary.LittleEndian.Uint32(out[4*(i*n+j):]); got != math.Float32bits(sum) {
				t.Fatalf("out[%d,%d] = %g, want %g", i, j, math.Float32frombits(got), sum)
			}
		}
	}
}
