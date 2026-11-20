package errbound

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/tmc/lib/nvidia/x/nn/ref"
)

func TestRoundBinary32(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	for range 200000 {
		x := math.Ldexp(r.Float64()*2-1, r.IntN(300)-150)
		if got, want := Binary32.Round(x), float64(float32(x)); got != want && !(math.IsInf(got, 0) && math.IsInf(want, 0)) {
			t.Fatalf("Round(%v) = %v, want %v", x, got, want)
		}
	}
}

func TestRoundBinary16(t *testing.T) {
	// Every binary16 value and every midpoint between neighbors.
	for h := range uint32(0x7c00) {
		v := float64(ref.Float16BitsToFloat32(uint16(h)))
		if got := Binary16.Round(v); got != v {
			t.Fatalf("Round(%v) = %v, want exact", v, got)
		}
		next := float64(ref.Float16BitsToFloat32(uint16(h + 1)))
		mid := float32((v + next) / 2)
		want := float64(ref.Float16BitsToFloat32(ref.Float32ToFloat16Bits(mid)))
		if got := Binary16.Round(float64(mid)); got != want && !math.IsInf(got, 1) {
			t.Fatalf("Round(mid %v) = %v, want %v", mid, got, want)
		}
	}
	if got := Binary16.Round(65520); !math.IsInf(got, 1) {
		t.Errorf("Round(65520) = %v, want +Inf", got)
	}
}

func TestRoundBFloat16(t *testing.T) {
	// bfloat16 is the top half of binary32; check every value and midpoint.
	for h := range uint32(0x7f80) {
		v := float64(math.Float32frombits(h << 16))
		if got := BFloat16.Round(v); got != v {
			t.Fatalf("Round(%v) = %v, want exact", v, got)
		}
		lo, hi := h<<16, (h+1)<<16
		mid := float64(math.Float32frombits(lo | 0x8000))
		want := float64(math.Float32frombits(lo))
		if h&1 == 1 {
			want = float64(math.Float32frombits(hi))
		}
		if got := BFloat16.Round(mid); got != want && !math.IsInf(got, 1) {
			t.Fatalf("Round(mid %v) = %v, want %v", mid, got, want)
		}
	}
}

func TestRoundE4M3(t *testing.T) {
	for code := range uint8(0x7f) {
		v := ref.DecodeFP8E4M3FN(code)
		if got := E4M3.Round(v); got != v {
			t.Fatalf("Round(%v) = %v, want exact", v, got)
		}
		if code == 0x7e {
			continue
		}
		next := ref.DecodeFP8E4M3FN(code + 1)
		for _, x := range []float64{(v + next) / 2, v + (next-v)/4, v + 3*(next-v)/4} {
			want := ref.DecodeFP8E4M3FN(ref.EncodeFP8E4M3FN(x))
			if got := E4M3.Round(x); got != want {
				t.Fatalf("Round(%v) = %v, want %v", x, got, want)
			}
		}
	}
}

func TestLSB(t *testing.T) {
	for _, tt := range []struct {
		x    float64
		want int
	}{{1, 0}, {3, 0}, {0.5, -1}, {1.25, -2}, {-6, 1}, {0x1p-1074, -1074}, {1 + 0x1p-52, -52}} {
		if got := lsb(tt.x); got != tt.want {
			t.Errorf("lsb(%v) = %d, want %d", tt.x, got, tt.want)
		}
	}
}
