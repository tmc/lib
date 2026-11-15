package tilebuild_test

import (
	"bytes"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

// redModule returns a kernel that loads the tile of 16 elem at the block
// index of a view of 64 elements of %p and reduces it, by mode with
// scope, into the same tile.
func redModule(elem tileir.Type, scope, mode string) *tileir.Module {
	tv := &tileir.TensorViewType{Shape: []int64{64}, Strides: []int64{1}, ElementType: elem}
	pv := &tileir.PartitionViewType{TileShape: []int64{16}, View: tv}
	var b tilebuild.Builder
	tok := b.MakeToken()
	x, _, _ := b.BlockID()
	pview := b.MakePartitionView(b.MakeTensorView("%p", tv, nil), pv)
	val, tok := b.LoadView(pview, pv, []string{x}, tok)
	b.AtomicRedView(scope, mode, pview, val, []string{x}, tok)
	b.Return()
	return &tileir.Module{Name: "m", Functions: []*tileir.Function{{
		Name: "k", Entry: true, Params: []*tileir.Param{tilebuild.Param("%p", tileir.NewTile(nil, tileir.NewPointer(elem)))}, Operations: b.Ops(),
	}}}
}

// TestAtomicRedViewBody checks the bytes of atomic_red_view_tko against
// the frame worked out from the vendor's encoder: the opcode 0x75, one
// result of the token type, a flags byte with bit 0 for the token, the
// ordering, the scope and the mode as their numbers in the vendor's
// enumerations, from 13.5 the inbounds array, all false, then the view,
// the number of indices, the index, the value and the token. A module encodes, decodes and encodes again to the
// same bytes, and before 13.3 it does not encode.
func TestAtomicRedViewBody(t *testing.T) {
	m := redModule(tileir.Float32, "tl_blk", "addf")
	if want := "cuda_tile.atomic_red_view_tko %pview_5, %bx_1, %ld_6, %tok_7, {memory_ordering_semantics = relaxed, memory_scope = tl_blk, mode = addf} : !cuda_tile.token"; !strings.Contains(m.String(), want) {
		t.Errorf("module:\n%s\nholds no\n%s", m, want)
	}
	if _, err := m.EncodeBytecodeVersion(v132); err == nil || !strings.Contains(err.Error(), "requires bytecode version 13.3") {
		t.Errorf("encode at 13.2: %v", err)
	}
	for _, v := range []tileir.BytecodeVersion{v133, v134, v135} {
		bm, err := m.ToBytecodeVersion(v)
		if err != nil {
			t.Fatalf("%s: %v", v, err)
		}
		token := -1
		for i, ty := range bm.Types {
			if ty.String() == "!cuda_tile.token" {
				token = i
			}
		}
		// Values: %p 0, the token 1, the block ids 2 to 4, the views
		// 5 and 6, the tile 7, its token 8. relaxed is 1, tl_blk 0,
		// addf 4.
		want := []byte{0x75, 1, byte(token), 1, 1, 0, 4}
		if v == v135 {
			want = append(want, 1, 0) // inbounds: one element, false
		}
		want = append(want, 6, 1, 2, 7, 8)
		body := bm.Functions[0].BodyBytes
		at := bytes.IndexByte(body, 0x75)
		if at < 0 || !bytes.HasPrefix(body[at:], want) || !bytes.Equal(body[at+len(want):], []byte{0x5c, 0, 0}) {
			t.Errorf("%s: body % x does not end in % x and a return", v, body, want)
		}
		code, err := m.EncodeBytecodeVersion(v)
		if err != nil {
			t.Fatal(err)
		}
		dec, err := tileir.DecodeBytecodeBytes(code)
		if err != nil || dec.Functions[0].BodyDecodeError != nil {
			t.Fatalf("%s: decode: %v, %v", v, err, dec.Functions[0].BodyDecodeError)
		}
		again, err := dec.ToModule().EncodeBytecodeVersion(v)
		if err != nil || !bytes.Equal(code, again) {
			t.Errorf("%s: decoded module encodes differently: %v", v, err)
		}
	}
	parsed, err := tileir.ParseString(m.String())
	if err != nil {
		t.Fatal(err)
	}
	a, errA := m.EncodeBytecode()
	p, errP := parsed.EncodeBytecode()
	if errA != nil || errP != nil || !bytes.Equal(a, p) {
		t.Errorf("printed module parses to a different encoding: %v, %v", errA, errP)
	}
}

// TestAtomicRedViewRefused checks that the encoder refuses an
// atomic_red_view_tko the vendor's verifier would.
func TestAtomicRedViewRefused(t *testing.T) {
	red := func(m *tileir.Module) *tileir.Operation {
		ops := m.Functions[0].Operations
		return ops[len(ops)-2]
	}
	for _, tt := range []struct {
		name   string
		m      *tileir.Module
		change func(op *tileir.Operation)
		want   string
	}{
		{"weak", redModule(tileir.Float32, "device", "addf"), func(op *tileir.Operation) {
			op.Attributes = strings.Replace(op.Attributes, "relaxed", "weak", 1)
		}, `memory ordering "weak" of atomic_red_view_tko: must be relaxed`},
		{"acq_rel", redModule(tileir.Float32, "device", "addf"), func(op *tileir.Operation) {
			op.Attributes = strings.Replace(op.Attributes, "relaxed", "acq_rel", 1)
		}, "must be relaxed"},
		{"sys", redModule(tileir.Float32, "sys", "addf"), nil, `memory scope "sys" of atomic_red_view_tko: must be tl_blk or device`},
		{"xchg", redModule(tileir.Int32, "device", "xchg"), nil, "atomic_red_view_tko mode xchg"},
		{"addf of i32", redModule(tileir.Int32, "device", "addf"), nil, "mode addf of i32"},
		{"add of f32", redModule(tileir.Float32, "device", "add"), nil, "mode add of f32: works only with i32 and i64"},
		{"add of i16", redModule(tileir.Int16, "device", "add"), nil, "mode add of i16"},
		{"value of another type", redModule(tileir.Float32, "device", "addf"), func(op *tileir.Operation) {
			op.Operands[2] = "%bx_1"
		}, "atomic_red_view_tko of !cuda_tile.tile<i32> into a view of tiles !cuda_tile.tile<16xf32>"},
		{"no index", redModule(tileir.Float32, "device", "addf"), func(op *tileir.Operation) {
			op.Operands = append(op.Operands[:1], op.Operands[2:]...)
		}, "index operands must be scalar integer tiles"},
		{"broken chain", redModule(tileir.Float32, "device", "addf"), func(op *tileir.Operation) {
			op.Operands[3] = "%tok_0"
		}, "broken memory predecessor token"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if tt.change != nil {
				tt.change(red(tt.m))
			}
			if _, err := tt.m.EncodeBytecodeVersion(v134); err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("encode: %v, want an error with %q", err, tt.want)
			}
		})
	}
}

// TestAtomicRedViewTarget checks that CheckTarget reports the operation
// as a feature of 13.3.
func TestAtomicRedViewTarget(t *testing.T) {
	m := redModule(tileir.Float32, "device", "addf")
	if err := m.CheckTarget(tileir.Target{Version: v132}); err == nil || !strings.Contains(err.Error(), "atomic_red_view_tko needs Tile IR 13.3; the target is Tile IR 13.2") {
		t.Errorf("CheckTarget at 13.2: %v", err)
	}
	if err := m.CheckTarget(tileir.Target{Version: v133}); err != nil {
		t.Errorf("CheckTarget at 13.3: %v", err)
	}
}

// TestAtomicRedViewKinds checks that a reduction into a strided view
// encodes and one into a gather/scatter view, which the vendor's
// verifier refuses, does not.
func TestAtomicRedViewKinds(t *testing.T) {
	tv := &tileir.TensorViewType{Shape: []int64{8, 16}, Strides: []int64{16, 1}, ElementType: tileir.Float32}
	sv := &tileir.StridedViewType{TileShape: []int64{4, 2}, TraversalStrides: []int64{3, 2}, View: tv, Padding: tileir.PadZero}
	gv := &tileir.GatherScatterViewType{TileShape: []int64{4, 2}, View: tv, SparseDim: 0, Padding: tileir.PadZero}
	for _, gather := range []bool{false, true} {
		var b tilebuild.Builder
		tok := b.MakeToken()
		tview := b.MakeTensorView("%p", tv, nil)
		sview := b.MakeStridedView(tview, sv)
		x, tok := b.LoadView(sview, sv, []string{"%i", "%j"}, tok)
		if gather {
			b.AtomicRedView("device", "addf", b.MakeGatherScatterView(tview, gv), x, []string{"%rows", "%j"}, tok)
		} else {
			b.AtomicRedView("device", "addf", sview, x, []string{"%i", "%j"}, tok)
		}
		b.Return()
		i32 := tileir.NewTile(nil, tileir.Int32)
		m := &tileir.Module{Name: "m", Functions: []*tileir.Function{{
			Name: "k", Entry: true,
			Params: []*tileir.Param{
				tilebuild.Param("%p", tileir.NewTile(nil, tileir.NewPointer(tileir.Float32))),
				tilebuild.Param("%i", i32), tilebuild.Param("%j", i32),
				tilebuild.Param("%rows", tileir.NewTile([]int64{4}, tileir.Int32)),
			},
			Operations: b.Ops(),
		}}}
		_, err := m.EncodeBytecodeVersion(v134)
		if gather && (err == nil || !strings.Contains(err.Error(), "atomic_red_view_tko into a gather/scatter view")) {
			t.Errorf("into a gather/scatter view: %v", err)
		}
		if !gather && err != nil {
			t.Errorf("into a strided view: %v\n%s", err, m)
		}
	}
}
