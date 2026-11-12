package lower

import (
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

// elementKernel returns a one-block kernel over four lanes. It loads
// element numbers from %i, a mask from %k and values of type elem from
// %x and %y, hands f the pointers to those elements of %m, the mask and
// the values, and stores the tile f returns into %z.
func elementKernel(elem tileir.Type, f func(b *tilebuild.Builder, ptrs, mask, x, y, tok string) (z, tokOut string)) *tileir.Module {
	lanes := []int64{4}
	var b tilebuild.Builder
	tok := b.MakeToken()
	at := b.Iota(4)
	index, tok := b.LoadOf(tileir.Int64, b.OffsetPtrOf(tileir.Int64, "%i", at, lanes), tok, lanes)
	mask, tok := b.LoadOf(tileir.Int1, b.OffsetPtrOf(tileir.Int1, "%k", at, lanes), tok, lanes)
	x, tok := b.LoadOf(elem, b.OffsetPtrOf(elem, "%x", at, lanes), tok, lanes)
	y, tok := b.LoadOf(elem, b.OffsetPtrOf(elem, "%y", at, lanes), tok, lanes)
	z, tok := f(&b, b.OffsetPtrOf(elem, "%m", index, lanes), mask, x, y, tok)
	b.Store(b.OffsetPtrOf(elem, "%z", at, lanes), z, tok)
	b.Return()
	ptr := func(e tileir.Type) *tileir.TileType { return tileir.NewTile(nil, tileir.NewPointer(e)) }
	return &tileir.Module{Name: "m", Functions: []*tileir.Function{{
		Name:  "k",
		Entry: true,
		Params: []*tileir.Param{tilebuild.Param("%z", ptr(elem)), tilebuild.Param("%m", ptr(elem)), tilebuild.Param("%i", ptr(tileir.Int64)),
			tilebuild.Param("%k", ptr(tileir.Int1)), tilebuild.Param("%x", ptr(elem)), tilebuild.Param("%y", ptr(elem))},
		Operations: b.Ops(),
	}}}
}

// evalElements runs an elementKernel on the memory mem, a slice, which
// it changes, and returns what the kernel stored: a slice like mem.
func evalElements(t *testing.T, mod *tileir.Module, mem any, index []int64, mask []bool, x, y any) (any, error) {
	t.Helper()
	if err := mod.CheckOpTable(); err != nil {
		t.Fatal(err)
	}
	z := reflect.MakeSlice(reflect.TypeOf(mem), 4, 4)
	err := EvalBuffers(mod, [3]int{1, 1, 1}, map[string]any{"z": z.Interface(), "m": mem, "i": index, "k": mask, "x": x, "y": y})
	return z.Interface(), err
}

// every is the mask of all four lanes.
var every = []bool{true, true, true, true}

// TestEvalStoreLanes checks that a store of one element by two lanes of
// one store, which Tile IR does not define, is an error, and that a
// masked store of them is not if the mask leaves one.
func TestEvalStoreLanes(t *testing.T) {
	store := elementKernel(tileir.Int32, func(b *tilebuild.Builder, ptrs, mask, x, y, tok string) (string, string) {
		return x, b.StoreMasked(ptrs, x, mask, tok)
	})
	mem := []int32{0, 0, 0}
	_, err := evalElements(t, store, mem, []int64{0, 1, 1, 2}, every, []int32{1, 2, 3, 4}, []int32{0, 0, 0, 0})
	if err == nil || !strings.Contains(err.Error(), "store of element 1 by two lanes of one store") {
		t.Errorf("two lanes of one element: error %v", err)
	}
	mem = []int32{0, 0, 0}
	_, err = evalElements(t, store, mem, []int64{0, 1, 1, 99}, []bool{true, false, true, false}, []int32{1, 2, 3, 4}, []int32{0, 0, 0, 0})
	if want := []int32{1, 3, 0}; err != nil || !slices.Equal(mem, want) {
		t.Errorf("masked store: memory %v, %v; want %v", mem, err, want)
	}
}

// TestEvalMaskedLoadBool checks a masked load of i1, whose padding is an
// i1 tile as its mask is.
func TestEvalMaskedLoadBool(t *testing.T) {
	load := elementKernel(tileir.Int1, func(b *tilebuild.Builder, ptrs, mask, x, y, tok string) (string, string) {
		return b.LoadMaskedOf(tileir.Int1, ptrs, mask, x, tok, []int64{4})
	})
	mem := []bool{true, false}
	got, err := evalElements(t, load, mem, []int64{0, 1, 99, -1}, []bool{true, true, false, false}, []bool{false, true, true, false}, []bool{false, false, false, false})
	if want := []bool{true, false, true, false}; err != nil || !reflect.DeepEqual(got, want) {
		t.Errorf("masked load of i1 = %v, %v; want %v", got, err, want)
	}
}
