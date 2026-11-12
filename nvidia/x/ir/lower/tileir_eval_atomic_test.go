package lower

import (
	"math"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

var atomicOrdering = tilebuild.Ordering{Semantics: "acq_rel", Scope: "device"}

func rmw(mode string, elem tileir.Type) *tileir.Module {
	return elementKernel(elem, func(b *tilebuild.Builder, ptrs, mask, x, y, tok string) (string, string) {
		return b.AtomicRMW(atomicOrdering, mode, elem, ptrs, x, mask, tok, []int64{4})
	})
}

// TestEvalAtomicRMW checks each mode on memory of three elements:
// lanes 1 and 2 update element 1, in that order, lane 0 element 0 and
// lane 3 element 2. The results are the elements before each update.
func TestEvalAtomicRMW(t *testing.T) {
	index := []int64{0, 1, 1, 2}
	lo, hi := int32(math.MinInt32), int32(math.MaxInt32)
	tests := []struct {
		mode       string
		elem       tileir.Type
		mem, x     any
		want, left any
	}{
		{"add", tileir.Int32, []int32{hi, 5, 7}, []int32{1, 2, 3, 4}, []int32{hi, 5, 7, 7}, []int32{lo, 10, 11}},
		{"and", tileir.Int32, []int32{0xff, 0x3c, 7}, []int32{0x0f, 0x0f, 0x18, 0}, []int32{0xff, 0x3c, 0x0c, 7}, []int32{0x0f, 0x08, 0}},
		{"or", tileir.Int64, []int64{0xf0, 1, 7}, []int64{0x0f, 2, 4, 8}, []int64{0xf0, 1, 3, 7}, []int64{0xff, 7, 15}},
		{"xor", tileir.Int64, []int64{0xff, 1, 7}, []int64{0x0f, 3, 3, 7}, []int64{0xff, 1, 2, 7}, []int64{0xf0, 1, 0}},
		{"min", tileir.Int32, []int32{5, 5, -1}, []int32{lo, 9, 2, 1}, []int32{5, 5, 5, -1}, []int32{lo, 2, -1}},
		{"max", tileir.Int32, []int32{5, 5, -1}, []int32{hi, 2, 9, 1}, []int32{5, 5, 5, -1}, []int32{hi, 9, 1}},
		// Read as unsigned, -1 is the largest value.
		{"umin", tileir.Int32, []uint32{5, 5, math.MaxUint32}, []uint32{0, 9, 2, 1}, []uint32{5, 5, 5, math.MaxUint32}, []uint32{0, 2, 1}},
		{"umax", tileir.Int64, []uint64{5, 5, 1 << 63}, []uint64{math.MaxUint64, 2, 9, 1}, []uint64{5, 5, 5, 1 << 63}, []uint64{math.MaxUint64, 9, 1 << 63}},
		{"xchg", tileir.Int32, []int32{5, 6, 7}, []int32{1, 2, 3, 4}, []int32{5, 6, 2, 7}, []int32{1, 3, 4}},
		{"xchg", tileir.Float64, []float64{5, 6, 7}, []float64{1, 2, negZero, 4}, []float64{5, 6, 2, 7}, []float64{1, negZero, 4}},
		// A sum is rounded at every addition: 2^24 + 1 + 1 is 2^24.
		{"addf", tileir.Float32, []float32{1 << 24, 0.5, 1}, []float32{1, 0.25, 0.25, 1}, []float32{1 << 24, 0.5, 0.75, 1}, []float32{1 << 24, 1, 2}},
		{"addf", tileir.Float64, []float64{1 << 53, 0.5, 1}, []float64{1, 0.25, 0.25, 1}, []float64{1 << 53, 0.5, 0.75, 1}, []float64{1 << 53, 1, 2}},
	}
	for _, tt := range tests {
		t.Run(tt.mode+"/"+tt.elem.String(), func(t *testing.T) {
			got, err := evalElements(t, rmw(tt.mode, tt.elem), tt.mem, index, every, tt.x, tt.x)
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(got, tt.want) || !reflect.DeepEqual(tt.mem, tt.left) {
				t.Errorf("old values %v, memory %v; want %v, %v", got, tt.mem, tt.want, tt.left)
			}
		})
	}
}

// TestEvalAtomicHalf checks that a sum of f16 is rounded to f16: 2048 +
// 1 is 2048 in binary16, whose values there are two apart.
func TestEvalAtomicHalf(t *testing.T) {
	type half uint16
	const one, n2048, n2050 = 0x3c00, 0x6800, 0x6801
	mem := []half{n2048, n2048, n2048, n2048}
	_, err := evalElements(t, rmw("addf", tileir.Float16), mem, []int64{0, 1, 1, 3}, every, []half{one, one, one, 0}, []half{0, 0, 0, 0})
	if want := []half{n2048, n2048, n2048, n2048}; err != nil || !slices.Equal(mem, want) {
		t.Errorf("memory %#x, %v; want %#x", mem, err, want)
	}
	mem = []half{n2048, 0, 0, 0}
	_, err = evalElements(t, rmw("addf", tileir.Float16), mem, []int64{0, 1, 2, 3}, every, []half{0x4000, 0, 0, 0}, []half{0, 0, 0, 0})
	if err != nil || mem[0] != n2050 {
		t.Errorf("2048 + 2 = %#x, %v; want %#x", mem[0], err, n2050)
	}
}

// TestEvalAtomicMask checks that a masked-out lane touches no memory,
// whatever its pointer, and that an unmasked lane outside the buffer is
// an error.
func TestEvalAtomicMask(t *testing.T) {
	mem := []int32{5, 6}
	got, err := evalElements(t, rmw("add", tileir.Int32), mem, []int64{0, 99, -1, 1}, []bool{true, false, false, true}, []int32{1, 2, 3, 4}, []int32{0, 0, 0, 0})
	if err != nil {
		t.Fatal(err)
	}
	z := got.([]int32)
	if z[0] != 5 || z[3] != 6 || !slices.Equal(mem, []int32{6, 10}) {
		t.Errorf("old values %v, memory %v; want 5 and 6 in lanes 0 and 3, and [6 10]", z, mem)
	}
	_, err = evalElements(t, rmw("add", tileir.Int32), mem, []int64{0, 2, 0, 0}, every, []int32{1, 2, 3, 4}, []int32{0, 0, 0, 0})
	if err == nil || !strings.Contains(err.Error(), "atomic update of element 2 out of bounds [0,2)") {
		t.Errorf("unmasked lane outside the buffer: error %v", err)
	}
}

// TestEvalAtomicCAS checks the compare-and-swap: it compares encodings,
// so a NaN equals itself and the zeros differ, and the old value of a
// masked-out lane is the compared one.
func TestEvalAtomicCAS(t *testing.T) {
	cas := func(elem tileir.Type) *tileir.Module {
		return elementKernel(elem, func(b *tilebuild.Builder, ptrs, mask, x, y, tok string) (string, string) {
			return b.AtomicCAS(atomicOrdering, elem, ptrs, x, y, mask, tok, []int64{4})
		})
	}
	mem := []int32{5, 6, 7}
	got, err := evalElements(t, cas(tileir.Int32), mem, []int64{0, 1, 2, 99}, []bool{true, true, true, false}, []int32{5, 9, 7, 42}, []int32{1, 2, 3, 4})
	if want, left := []int32{5, 6, 7, 42}, []int32{1, 6, 3}; err != nil || !reflect.DeepEqual(got, want) || !slices.Equal(mem, left) {
		t.Errorf("i32: old values %v, memory %v, %v; want %v, %v", got, mem, err, want, left)
	}

	// Two lanes of one element, in order: the second sees the first's
	// swap.
	mem = []int32{5, 0, 0}
	got, err = evalElements(t, cas(tileir.Int32), mem, []int64{0, 0, 1, 2}, every, []int32{5, 8, 0, 1}, []int32{8, 9, 0, 0})
	if want := []int32{5, 8, 0, 0}; err != nil || !reflect.DeepEqual(got, want) || mem[0] != 9 {
		t.Errorf("chained: old values %v, memory %v, %v; want %v and 9", got, mem, err, want)
	}

	f := []float64{math.NaN(), 0, negZero, 2}
	old, err := evalElements(t, cas(tileir.Float64), f, []int64{0, 1, 2, 3}, every, []float64{math.NaN(), negZero, negZero, 3}, []float64{1, 1, 1, 1})
	if err != nil {
		t.Fatal(err)
	}
	if !(f[0] == 1 && f[1] == 0 && !math.Signbit(f[1]) && f[2] == 1 && f[3] == 2) {
		t.Errorf("f64: memory %v, want [1 0 1 2]", f)
	}
	if was := old.([]float64); !(was[0] != was[0] && was[1] == 0 && !math.Signbit(was[1]) && math.Signbit(was[2]) && was[3] == 2) {
		t.Errorf("f64: old values %v, want [NaN 0 -0 2]", was)
	}
}
