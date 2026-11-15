package tilebuild_test

import (
	"bytes"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

var (
	weak      = tilebuild.Ordering{Semantics: "weak"}
	relaxed   = tilebuild.Ordering{Semantics: "relaxed", Scope: "sys"}
	fabricSMs = []string{"sm_100", "sm_103", "sm_107"}
)

// mmOptions are the choices of mmModule.
type mmOptions struct {
	elem      tileir.Type
	tile      int64
	load      tilebuild.Ordering
	loadKind  string
	reduce    tilebuild.Ordering
	reduceOp  string
	store     tilebuild.Ordering
	multicast string // the classification of %p; "multicast" if empty
}

// mmModule returns a kernel with every multimem operation: it
// load-reduces the tile of 64 elements of multicast memory %p at the
// block index, stores it to the ordinary memory %q, reduces it back into
// %p, and stores it to %p.
func mmModule(o mmOptions) *tileir.Module {
	if o.elem == nil {
		o.elem = tileir.Float32
	}
	if o.tile == 0 {
		o.tile = 16
	}
	if o.load.Semantics == "" {
		o.load = weak
	}
	if o.loadKind == "" {
		o.loadKind = "add"
	}
	if o.reduce.Semantics == "" {
		o.reduce = relaxed
	}
	if o.reduceOp == "" {
		o.reduceOp = "add"
	}
	if o.store.Semantics == "" {
		o.store = weak
	}
	if o.multicast == "" {
		o.multicast = "multicast"
	}
	mc := &tileir.TensorViewType{Shape: []int64{64}, Strides: []int64{1}, ElementType: o.elem, Attr: o.multicast}
	mpv := &tileir.PartitionViewType{TileShape: []int64{o.tile}, View: mc}
	tv := &tileir.TensorViewType{Shape: []int64{64}, Strides: []int64{1}, ElementType: o.elem}
	pv := &tileir.PartitionViewType{TileShape: []int64{o.tile}, View: tv}
	var b tilebuild.Builder
	tok := b.MakeToken()
	x, _, _ := b.BlockID()
	mview := b.MakePartitionView(b.MakeTensorView("%p", mc, nil), mpv)
	view := b.MakePartitionView(b.MakeTensorView("%q", tv, nil), pv)
	val, tok := b.MultimemLoadReduce(o.load, o.loadKind, mview, mpv, []string{x}, tok)
	tok = b.StoreView(view, val, []string{x}, tok)
	tok = b.MultimemReduce(o.reduce, o.reduceOp, mview, val, []string{x}, tok)
	b.MultimemStore(o.store, mview, val, []string{x}, tok)
	b.Return()
	return &tileir.Module{Name: "m", Functions: []*tileir.Function{{
		Name: "k", Entry: true,
		Params: []*tileir.Param{
			tilebuild.Param("%p", tileir.NewTile(nil, &tileir.PointerType{Pointee: o.elem, Attr: o.multicast})),
			tilebuild.Param("%q", tileir.NewTile(nil, tileir.NewPointer(o.elem))),
		},
		Operations: b.Ops(),
	}}}
}

// TestMultimemBody checks the bytes of the multimem operations against
// the frames of the reference encoder (cutile-python
// _bytecode/encodings.py:1558-1650): the opcode, the result types with
// their count, a flags varint whose bits are the memory scope, if the
// operation's is optional, and the token, the ordering, the scope and
// the reduction as their numbers in the vendor's enumerations, the
// inbounds array, then the view, the tile, the number of indices, the
// indices and the token. The module encodes, decodes and encodes again
// to the same bytes, and its printed form parses to the same bytes.
func TestMultimemBody(t *testing.T) {
	for _, tt := range []struct {
		name string
		o    mmOptions
		load []byte // the flags and attributes of the load-reduce
	}{
		// weak is 0, relaxed 1; sys is 2; add is 0, min 1; inbounds is
		// one element, false.
		{"weak add", mmOptions{}, []byte{2, 0, 0, 1, 0}},
		{"relaxed sys min", mmOptions{elem: tileir.Int32, load: relaxed, loadKind: "min"}, []byte{3, 1, 2, 1, 1, 0}},
		{"acquire device umax", mmOptions{elem: tileir.Int64, load: tilebuild.Ordering{Semantics: "acquire", Scope: "device"}, loadKind: "umax"}, []byte{3, 2, 1, 7, 1, 0}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			m := mmModule(tt.o)
			bm, err := m.ToBytecodeVersion(v135)
			if err != nil {
				t.Fatalf("%v\n%s", err, m)
			}
			tileTy, tokTy := -1, -1
			for i, ty := range bm.Types {
				switch {
				case ty.String() == "!cuda_tile.token":
					tokTy = i
				case strings.HasPrefix(ty.String(), "!cuda_tile.tile<16x"):
					tileTy = i
				}
			}
			// Values: %p 0, %q 1, the token 2, the block ids 3 to 5, the
			// views of %p 6 and 7 and of %q 8 and 9, the loaded tile 10
			// and its token 11, then the tokens 12, 13 and 14.
			want := append([]byte{0x7B, 2, byte(tileTy), byte(tokTy)}, tt.load...)
			want = append(want, 7, 1, 3, 2)
			body := bm.Functions[0].BodyBytes
			at := bytes.Index(body, []byte{0x7B, 2})
			if at < 0 || !bytes.HasPrefix(body[at:], want) {
				t.Errorf("body % x has no load-reduce % x", body, want)
			}
			reduce := []byte{0x7C, 1, byte(tokTy), 1, 1, 2, 0, 1, 0, 7, 10, 1, 3, 12}
			store := []byte{0x7D, 1, byte(tokTy), 2, 0, 1, 0, 7, 10, 1, 3, 13, 0x5c, 0, 0}
			if !bytes.HasSuffix(body, append(reduce, store...)) {
				t.Errorf("body % x does not end in the reduction % x and the store % x and a return", body, reduce, store)
			}
			code, err := m.EncodeBytecodeVersion(v135)
			if err != nil {
				t.Fatal(err)
			}
			dec, err := tileir.DecodeBytecodeBytes(code)
			if err != nil || dec.Functions[0].BodyDecodeError != nil {
				t.Fatalf("decode: %v, %v", err, dec.Functions[0].BodyDecodeError)
			}
			again, err := dec.ToModule().EncodeBytecodeVersion(v135)
			if err != nil || !bytes.Equal(code, again) {
				t.Errorf("decoded module encodes differently: %v", err)
			}
			parsed, err := tileir.ParseString(m.String())
			if err != nil {
				t.Fatal(err)
			}
			p, err := parsed.EncodeBytecodeVersion(v135)
			if err != nil || !bytes.Equal(code, p) {
				t.Errorf("printed module parses to a different encoding: %v\n%s", err, m)
			}
		})
	}
}

// TestMultimemRefused checks that the encoder refuses a multimem
// operation the vendor's verifier would (CudaTile.cpp:1758-2024).
func TestMultimemRefused(t *testing.T) {
	op := func(m *tileir.Module, code string) *tileir.Operation {
		for _, op := range m.Functions[0].Operations {
			if op.OpCode == "cuda_tile."+code {
				return op
			}
		}
		panic("no " + code)
	}
	for _, tt := range []struct {
		name   string
		o      mmOptions
		change func(m *tileir.Module)
		want   string
	}{
		{"unicast", mmOptions{multicast: "unicast"}, nil, "through a view of a pointer that is not multicast"},
		{"none", mmOptions{multicast: "none"}, nil, "through a view of a pointer that is not multicast"},
		{"weak with a scope", mmOptions{load: tilebuild.Ordering{Semantics: "weak", Scope: "sys"}}, nil, "a weak ordering has no scope"},
		{"relaxed without a scope", mmOptions{store: tilebuild.Ordering{Semantics: "relaxed"}}, nil, "a weak ordering has no scope"},
		{"release load", mmOptions{load: tilebuild.Ordering{Semantics: "release", Scope: "sys"}}, nil, `memory ordering "release" of multimem_load_reduce_view_tko`},
		{"acquire store", mmOptions{store: tilebuild.Ordering{Semantics: "acquire", Scope: "sys"}}, nil, `memory ordering "acquire" of multimem_store_view_tko`},
		{"weak reduce", mmOptions{reduce: tilebuild.Ordering{Semantics: "weak", Scope: "sys"}}, nil, `memory ordering "weak" of multimem_reduce_view_tko`},
		{"i16", mmOptions{elem: tileir.Int16}, nil, "i16 elements: must be i32, i64, f16, bf16, f32 or f64"},
		{"and of f32", mmOptions{loadKind: "and"}, nil, "multimem reduction and of f32"},
		{"min load of f32", mmOptions{loadKind: "min"}, nil, "multimem reduction min of f32"},
		{"min reduce of f16", mmOptions{elem: tileir.Float16, reduceOp: "min"}, nil, "multimem reduction min of f16"},
		{"f16 of two bytes", mmOptions{elem: tileir.Float16, tile: 1}, nil, "not a multiple of four bytes"},
		{"f16 without a unit stride", mmOptions{elem: tileir.Float16}, func(m *tileir.Module) {
			for _, op := range m.Functions[0].Operations {
				if op.OpCode == "cuda_tile.make_tensor_view" && op.Operands[0] == "%p" {
					op.TypeVal.(*tileir.TensorViewType).Strides[0] = 2
				}
			}
			retype(m)
		}, "needs exactly one stride statically one"},
		{"unknown reduction", mmOptions{reduceOp: "mul"}, nil, `invalid reduction value "mul"`},
		{"broken chain", mmOptions{}, func(m *tileir.Module) {
			o := op(m, "multimem_store_view_tko")
			o.Operands[len(o.Operands)-1] = "%tok_0"
		}, "broken memory predecessor token"},
		{"tile of another shape", mmOptions{}, func(m *tileir.Module) {
			op(m, "multimem_store_view_tko").Operands[1] = "%bx_1"
		}, "multimem_store_view_tko of !cuda_tile.tile<i32> through a view of tiles !cuda_tile.tile<16xf32>"},
		{"load_view of multicast", mmOptions{}, func(m *tileir.Module) {
			o := op(m, "multimem_load_reduce_view_tko")
			o.OpCode, o.Attributes = "cuda_tile.load_view_tko", "{memory_ordering_semantics = weak}"
		}, "view access through a view of a multicast pointer"},
		{"atomic_red_view of multicast", mmOptions{}, func(m *tileir.Module) {
			o := op(m, "multimem_reduce_view_tko")
			o.OpCode, o.Attributes = "cuda_tile.atomic_red_view_tko", "{memory_ordering_semantics = relaxed, memory_scope = device, mode = addf}"
			o.Operands[1], o.Operands[2] = o.Operands[2], o.Operands[1]
		}, "atomic_red_view_tko into a view of a multicast pointer"},
		{"tile of multicast pointers", mmOptions{}, func(m *tileir.Module) {
			p := m.Functions[0].Params[0]
			p.TypeVal = tileir.NewTile([]int64{4}, &tileir.PointerType{Pointee: tileir.Float32, Attr: "multicast"})
			p.Type = p.TypeVal.String()
		}, `pointer of classification "multicast" must be a scalar`},
		{"tensor view loses the classification", mmOptions{}, func(m *tileir.Module) {
			for _, op := range m.Functions[0].Operations {
				if op.OpCode == "cuda_tile.make_tensor_view" && op.Operands[0] == "%p" {
					op.TypeVal = &tileir.TensorViewType{Shape: []int64{64}, Strides: []int64{1}, ElementType: tileir.Float32}
					op.Type = op.TypeVal.String()
				}
			}
		}, "the classifications differ"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			m := mmModule(tt.o)
			if tt.change != nil {
				tt.change(m)
			}
			if _, err := m.EncodeBytecodeVersion(v135); err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("encode: %v, want an error with %q", err, tt.want)
			}
		})
	}
}

// TestMultimemOnly checks a kernel whose only memory operations are
// multimem ones, the last a reduction: it has memory, and ends in a
// write.
func TestMultimemOnly(t *testing.T) {
	m := mmModule(mmOptions{})
	f := m.Functions[0]
	var ops []*tileir.Operation
	for _, op := range f.Operations {
		switch op.OpCode {
		case "cuda_tile.store_view_tko", "cuda_tile.multimem_store_view_tko":
			continue
		case "cuda_tile.make_tensor_view", "cuda_tile.make_partition_view":
			if !strings.Contains(op.Type, "multicast") {
				continue
			}
		case "cuda_tile.multimem_reduce_view_tko":
			op.Operands[len(op.Operands)-1] = ops[len(ops)-1].Results[1]
		}
		ops = append(ops, op)
	}
	f.Operations, f.Params = ops, f.Params[:1]
	code, err := m.EncodeBytecodeVersion(v135)
	if err != nil {
		t.Fatal(err)
	}
	got, err := tileir.DecodeBytecodeBytes(code)
	if err != nil {
		t.Fatal(err)
	}
	if fn := got.Functions[0]; fn.BodyDecodeError != nil || len(fn.Operations) != len(ops) {
		t.Errorf("decoded %d operations, %v; want %d", len(fn.Operations), fn.BodyDecodeError, len(ops))
	}
}

// retype sets the printed type of each operation of m to its type, after
// a test changes a type the operations share.
func retype(m *tileir.Module) {
	for _, op := range m.Functions[0].Operations {
		if op.TypeVal != nil {
			op.Type = op.TypeVal.String()
		}
	}
}

// TestMultimemKinds checks that every reduction the vendor's table
// admits for an element type encodes (Ops.td:5913-5925, 6058-6070).
func TestMultimemKinds(t *testing.T) {
	ints := []string{"add", "min", "max", "and", "or", "xor", "umin", "umax"}
	for _, tt := range []struct {
		elem         tileir.Type
		load, reduce []string
	}{
		{tileir.Int32, ints, ints},
		{tileir.Int64, ints, ints},
		{tileir.Float16, []string{"add", "min", "max"}, []string{"add"}},
		{tileir.BFloat16, []string{"add", "min", "max"}, []string{"add"}},
		{tileir.Float32, []string{"add"}, []string{"add"}},
		{tileir.Float64, []string{"add"}, []string{"add"}},
	} {
		for _, k := range tt.load {
			if _, err := mmModule(mmOptions{elem: tt.elem, loadKind: k}).EncodeBytecodeVersion(v135); err != nil {
				t.Errorf("load-reduce %s of %s: %v", k, tt.elem, err)
			}
		}
		for _, k := range tt.reduce {
			if _, err := mmModule(mmOptions{elem: tt.elem, reduceOp: k}).EncodeBytecodeVersion(v135); err != nil {
				t.Errorf("reduce %s of %s: %v", k, tt.elem, err)
			}
		}
	}
}

// TestMultimemTarget checks that the multimem operations and the
// multicast classification need Tile IR 13.5 and one of sm_100, sm_103
// and sm_107, and that the encoder refuses them before 13.5.
func TestMultimemTarget(t *testing.T) {
	m := mmModule(mmOptions{})
	if _, err := m.EncodeBytecodeVersion(v134); err == nil || !strings.Contains(err.Error(), "requires bytecode version 13.5") {
		t.Errorf("encode at 13.4: %v", err)
	}
	if err := m.CheckTarget(tileir.Target{Version: v134}); err == nil || !strings.Contains(err.Error(), "needs Tile IR 13.5; the target is Tile IR 13.4") {
		t.Errorf("CheckTarget at 13.4: %v", err)
	}
	if err := m.CheckTarget(tileir.Target{Version: v135, Arch: "sm_121"}); err == nil || !strings.Contains(err.Error(), "needs sm_100, sm_103, sm_107; the target is sm_121") {
		t.Errorf("CheckTarget on sm_121: %v", err)
	}
	for _, arch := range fabricSMs {
		if err := m.CheckTarget(tileir.Target{Version: v135, Arch: arch}); err != nil {
			t.Errorf("CheckTarget on %s: %v", arch, err)
		}
	}
	// A multicast pointer needs 13.5 though no operation reaches it.
	var b tilebuild.Builder
	b.Return()
	p := &tileir.Module{Name: "m", Functions: []*tileir.Function{{
		Name: "k", Entry: true,
		Params:     []*tileir.Param{tilebuild.Param("%p", tileir.NewTile(nil, &tileir.PointerType{Pointee: tileir.Int32, Attr: "multicast"}))},
		Operations: b.Ops(),
	}}}
	if err := p.CheckTarget(tileir.Target{Version: v134}); err == nil || !strings.Contains(err.Error(), "ptr_attr<multicast>") {
		t.Errorf("CheckTarget of a multicast pointer at 13.4: %v", err)
	}
}

// TestMultimemVerify checks that Verify follows the multimem operations
// on the memory token chain: the reduction and the store write their
// view, so a load-reduce of it after either that does not wait for it
// on the chain is an unsynchronized read, and one that does is not.
func TestMultimemVerify(t *testing.T) {
	mc := &tileir.TensorViewType{Shape: []int64{64}, Strides: []int64{1}, ElementType: tileir.Int32, Attr: "multicast"}
	mpv := &tileir.PartitionViewType{TileShape: []int64{16}, View: mc}
	for _, tt := range []struct {
		write   string
		chained bool
	}{
		{"store", true}, {"store", false}, {"reduce", true}, {"reduce", false},
	} {
		var b tilebuild.Builder
		tok := b.MakeToken()
		x, _, _ := b.BlockID()
		view := b.MakePartitionView(b.MakeTensorView("%p", mc, nil), mpv)
		val, tok := b.MultimemLoadReduce(weak, "add", view, mpv, []string{x}, tok)
		if tt.write == "store" {
			tok = b.MultimemStore(weak, view, val, []string{x}, tok)
		} else {
			tok = b.MultimemReduce(relaxed, "add", view, val, []string{x}, tok)
		}
		if !tt.chained {
			tok = b.MakeToken()
		}
		b.MultimemLoadReduce(weak, "add", view, mpv, []string{x}, tok)
		b.Return()
		// A view not named for what it is, as a decoded one is not.
		ops := b.Ops()
		for _, op := range ops {
			for i, r := range op.Results {
				if r == view {
					op.Results[i] = "%m"
				}
			}
			for i, o := range op.Operands {
				if o == view {
					op.Operands[i] = "%m"
				}
			}
		}
		m := &tileir.Module{Name: "m", Functions: []*tileir.Function{{
			Name: "k", Entry: true,
			Params:     []*tileir.Param{tilebuild.Param("%p", tileir.NewTile(nil, &tileir.PointerType{Pointee: tileir.Int32, Attr: "multicast"}))},
			Operations: ops,
		}}}
		hazards, _ := m.Verify()
		reads := 0
		for _, h := range hazards {
			if h.Kind == tileir.HazardUnsynchronizedRead {
				reads++
			}
		}
		if want := map[bool]int{true: 0, false: 1}[tt.chained]; reads != want {
			t.Errorf("load-reduce after a %s, chained %v: %d unsynchronized reads, want %d: %v", tt.write, tt.chained, reads, want, hazards)
		}
	}
}
