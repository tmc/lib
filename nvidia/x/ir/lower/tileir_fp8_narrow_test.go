package lower

import (
	"math"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

// TestF64ToFP8 simulates a target that narrows a direct f64-to-FP8
// conversion through f32. Check the two neighbors and the exact tie at
// every finite FP8 midpoint, with both signs. Expected codes follow
// directly from adjacency and parity, independently of the encoder.
func TestF64ToFP8(t *testing.T) {
	for _, tc := range []struct {
		dst    tileir.Type
		max    byte
		decode func(byte) float32
	}{
		{tileir.Float8E4M3, 0x7e, cuda.E4M3frombits},
		{tileir.Float8E5M2, 0x7b, cuda.E5M2frombits},
	} {
		t.Run(tc.dst.String(), func(t *testing.T) {
			var in []float64
			var want []byte
			add := func(x float64, code byte) {
				in = append(in, x, -x)
				want = append(want, code, code|0x80)
			}
			add(0, 0)
			add(math.SmallestNonzeroFloat64, 0)
			if tc.dst == tileir.Float8E4M3 {
				add(math.Float64frombits(0x3f50000000400000), 1)
			}
			for lo := byte(0); lo < tc.max; lo++ {
				mid := (float64(tc.decode(lo)) + float64(tc.decode(lo+1))) / 2
				add(math.Nextafter(mid, 0), lo)
				add(mid, lo+lo%2)
				add(math.Nextafter(mid, math.Inf(1)), lo+1)
			}
			add(float64(tc.decode(tc.max)), tc.max)
			add(math.MaxFloat64, tc.max)
			add(math.Inf(1), tc.max)
			for _, nan := range []float64{math.NaN(), math.Float64frombits(0x7ff0000000000001)} {
				in = append(in, nan, -nan)
				want = append(want, 0x7f, 0x7f)
			}
			for _, via := range []tileir.Type{tileir.Float32, tileir.Float16} {
				got := evalFP8Cast(t, in, tc.dst, via)
				for i, x := range in {
					if got[i] != want[i] {
						t.Fatalf("via %v input 0x%016x: got 0x%02x, want 0x%02x", via, math.Float64bits(x), got[i], want[i])
					}
				}
			}
			t.Logf("%d cases via each of f32 and f16", len(in))
		})
	}
}

// Model a backend that converts through via. If the lowering already
// produced f32, only add another conversion when testing an f16 stage.
func evalFP8Cast(t *testing.T, in []float64, dst, via tileir.Type) []byte {
	t.Helper()
	mod, err := lowerElementCast("convert", len(in), tileir.Float64, dst)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := mod.EncodeBytecodeVersion(tileir.BytecodeVersion{Major: 13, Minor: 4}); err != nil {
		t.Fatal(err)
	}
	ops := mod.Functions[0].Operations
	for i, op := range ops {
		if op.OpCode != "cuda_tile.ftof" {
			continue
		}
		ty := op.TypeVal.(*tileir.TileType)
		if ty.ElementType == via {
			break
		}
		if ty.ElementType == dst {
			var b tilebuild.Builder
			op.Operands[0] = b.FToF(op.Operands[0], tileir.NewTile(ty.Shape, via))
			mod.Functions[0].Operations = slices.Insert(ops, i, b.Ops()...)
			break
		}
	}
	got := make([]byte, len(in))
	if err := EvalBuffers(mod, [3]int{1, 1, 1}, map[string]any{"X": in, "Out": got}); err != nil {
		t.Fatal(err)
	}
	return got
}

func TestF64ToFP8Sticky(t *testing.T) {
	for _, tc := range []struct {
		name      string
		dst       tileir.Type
		x, mid    float64
		tie, want byte
	}{
		{"E4M3/subnormal/0x3f50000000400000", tileir.Float8E4M3, math.Float64frombits(0x3f50000000400000), 0x1p-10, 0, 1},
		{"E4M3/normal/even", tileir.Float8E4M3, math.Nextafter(1.0625, 2), 1.0625, 0x38, 0x39},
		{"E4M3/normal/odd", tileir.Float8E4M3, math.Nextafter(1.1875, 1), 1.1875, 0x3a, 0x39},
		{"E5M2/subnormal", tileir.Float8E5M2, math.Nextafter(0x1p-17, 1), 0x1p-17, 0, 1},
		{"E5M2/normal/even", tileir.Float8E5M2, math.Nextafter(1.125, 2), 1.125, 0x3c, 0x3d},
		{"E5M2/normal/odd", tileir.Float8E5M2, math.Nextafter(1.375, 1), 1.375, 0x3e, 0x3d},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if float64(float32(tc.x)) != tc.mid || tc.tie == tc.want {
				t.Fatal("test input does not expose double rounding")
			}
			in := []float64{tc.x, -tc.x, tc.mid, -tc.mid}
			want := []byte{tc.want, tc.want | 0x80, tc.tie, tc.tie | 0x80}
			got := evalFP8Cast(t, in, tc.dst, tileir.Float32)
			for i, x := range in {
				if got[i] != want[i] {
					t.Errorf("input 0x%016x: got 0x%02x, want 0x%02x", math.Float64bits(x), got[i], want[i])
				}
			}
		})
	}
}
