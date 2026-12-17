package tileir

import (
	"bytes"
	"errors"
	"testing"
)

// convertModule returns a kernel that applies op, with attributes attrs,
// to a constant of type from, giving a tile of type to.
func convertModule(op string, from, to Type, attrs string) *Module {
	return &Module{Functions: []*Function{{Name: "k", Entry: true, Operations: []*Operation{
		{OpCode: "cuda_tile.constant", Results: []string{"%x"}, TypeVal: from, Attributes: `{value = dense<"0x00">}`},
		{OpCode: "cuda_tile." + op, Results: []string{"%y"}, TypeVal: to, Operands: []string{"%x"}, Attributes: attrs},
		{OpCode: "cuda_tile.return"},
	}}}}
}

func denseZero(t *TileType) string {
	return `{value = dense<"0x` + string(bytes.Repeat([]byte("00"), max(bitWidth(t.ElementType.Kind())/8, 1))) + `">}`
}

// TestConversionBytecode encodes each conversion operation, decodes the
// bytecode and requires the same operation back. The byte layout follows
// from the operation table; none of these bodies has been compared with
// the output of NVIDIA's assembler.
func TestConversionBytecode(t *testing.T) {
	tile := func(elem Type) *TileType { return NewTile([]int64{4}, elem) }
	const (
		nearest = "{rounding_mode = nearest_even}"
		toZero  = "rounding_mode = nearest_int_to_zero"
	)
	tests := []struct {
		op       string
		from, to Type
		attrs    string
	}{
		{"ftof", Float32, Float16, nearest},
		{"ftof", Float32, TFloat32, nearest},
		{"ftof", Float16, BFloat16, nearest},
		{"ftof", BFloat16, Float64, nearest},
		{"ftof", Float64, Float16, nearest},
		{"ftoi", Float16, Int8, "{signedness = signed, " + toZero + "}"},
		{"ftoi", Float64, Int64, "{signedness = unsigned, " + toZero + ", saturating}"},
		{"itof", Int1, Float32, "{signedness = unsigned, rounding_mode = nearest_even}"},
		{"itof", Int64, BFloat16, "{signedness = signed, rounding_mode = nearest_even}"},
		{"exti", Int1, Int8, "{signedness = unsigned}"},
		{"exti", Int8, Int16, "{signedness = signed}"},
		{"exti", Int16, Int64, "{signedness = unsigned}"},
		{"trunci", Int64, Int8, "{overflow = none}"},
		{"trunci", Int16, Int1, "{overflow = none}"},
		{"bitcast", Float32, Int32, ""},
		{"bitcast", Int16, Float16, ""},
		{"bitcast", Float16, BFloat16, ""},
		{"bitcast", Int64, Float64, ""},
	}
	for _, tt := range tests {
		t.Run(tt.op+"/"+tt.from.String()+"/"+tt.to.String(), func(t *testing.T) {
			m := convertModule(tt.op, tile(tt.from), tile(tt.to), tt.attrs)
			m.Functions[0].Operations[0].Attributes = denseZero(tile(tt.from))
			data, err := m.EncodeBytecode()
			if err != nil {
				t.Fatal(err)
			}
			bm, err := DecodeBytecodeBytes(data)
			if err != nil {
				t.Fatal(err)
			}
			if err := bm.Functions[0].BodyDecodeError; err != nil {
				t.Fatal(err)
			}
			op := bm.Functions[0].Operations[1]
			if op.OpCode != "cuda_tile."+tt.op || !typeEqual(op.TypeVal, tile(tt.to)) || op.Attributes != tt.attrs {
				t.Errorf("decoded %s %s %s, want %s %s %s", op.OpCode, op.TypeVal, op.Attributes, tt.op, tile(tt.to), tt.attrs)
			}
			again, err := bm.ToModule().EncodeBytecode()
			if err != nil || !bytes.Equal(data, again) {
				t.Errorf("bytecode does not survive a round trip: %v", err)
			}
		})
	}
}

func TestConversionRefusals(t *testing.T) {
	tile := func(elem Type) *TileType { return NewTile([]int64{4}, elem) }
	const nearest = "{rounding_mode = nearest_even}"
	tests := []struct {
		name     string
		op       string
		from, to *TileType
		attrs    string
	}{
		{"ftof identity", "ftof", tile(Float16), tile(Float16), nearest},
		{"ftof half to tf32", "ftof", tile(Float16), tile(TFloat32), nearest},
		{"ftof directed", "ftof", tile(Float32), tile(Float16), "{rounding_mode = zero}"},
		{"ftof shape", "ftof", tile(Float32), NewTile([]int64{2}, Float16), nearest},
		{"ftoi rounding", "ftoi", tile(Float32), tile(Int32), "{signedness = signed, rounding_mode = nearest_even}"},
		{"ftoi to float", "ftoi", tile(Float32), tile(Float64), "{signedness = signed, rounding_mode = nearest_int_to_zero}"},
		{"itof rounding", "itof", tile(Int32), tile(Float32), "{signedness = signed, rounding_mode = zero}"},
		{"itof from float", "itof", tile(Float32), tile(Float64), "{signedness = signed, rounding_mode = nearest_even}"},
		{"itof no signedness", "itof", tile(Int32), tile(Float32), nearest},
		{"exti narrows", "exti", tile(Int32), tile(Int16), "{signedness = signed}"},
		{"exti identity", "exti", tile(Int32), tile(Int32), "{signedness = signed}"},
		{"exti float", "exti", tile(Float32), tile(Int64), "{signedness = signed}"},
		{"trunci widens", "trunci", tile(Int16), tile(Int32), "{overflow = none}"},
		{"trunci identity", "trunci", tile(Int16), tile(Int16), "{overflow = none}"},
		{"bitcast width", "bitcast", tile(Float32), tile(Int64), ""},
		{"bitcast tf32", "bitcast", tile(Float32), tile(TFloat32), ""},
	}
	for _, tt := range tests {
		m := convertModule(tt.op, tt.from, tt.to, tt.attrs)
		m.Functions[0].Operations[0].Attributes = denseZero(tt.from)
		if data, err := m.EncodeBytecode(); data != nil || !errors.Is(err, ErrUnsupportedASTEncoding) {
			t.Errorf("%s: accepted: %x %v", tt.name, data, err)
		}
	}
}

// binaryModule returns a kernel that applies the integer operation op to
// two constants of type typ.
func binaryModule(op string, typ *TileType, attrs string) *Module {
	return &Module{Functions: []*Function{{Name: "k", Entry: true, Operations: []*Operation{
		{OpCode: "cuda_tile.constant", Results: []string{"%x"}, TypeVal: typ, Attributes: denseZero(typ)},
		{OpCode: "cuda_tile." + op, Results: []string{"%y"}, TypeVal: typ, Operands: []string{"%x", "%x"}, Attributes: attrs},
		{OpCode: "cuda_tile.return"},
	}}}}
}

func TestIntegerDivisionBytecode(t *testing.T) {
	i16 := NewTile([]int64{4}, Int16)
	for _, attrs := range []string{
		"{signedness = signed, rounding = zero}",
		"{signedness = unsigned, rounding = zero}",
		"{signedness = signed, rounding = negative_inf}",
		"{signedness = unsigned, rounding = positive_inf}",
	} {
		m := binaryModule("divi", i16, attrs)
		data, err := m.EncodeBytecode()
		if err != nil {
			t.Errorf("%s: %v", attrs, err)
			continue
		}
		bm, err := DecodeBytecodeBytes(data)
		if err != nil || bm.Functions[0].BodyDecodeError != nil {
			t.Errorf("%s: decode: %v %v", attrs, err, bm.Functions[0].BodyDecodeError)
			continue
		}
		if got := bm.Functions[0].Operations[1].Attributes; got != attrs {
			t.Errorf("decoded attributes %s, want %s", got, attrs)
		}
	}
	for _, attrs := range []string{
		"{signedness = unsigned, rounding = negative_inf}", // CudaTile.cpp:2162-2166
		"{signedness = signed, rounding = nearest_even}",
		"{signedness = signed}",
		"{rounding = zero}",
	} {
		if data, err := binaryModule("divi", i16, attrs).EncodeBytecode(); data != nil || !errors.Is(err, ErrUnsupportedASTEncoding) {
			t.Errorf("%s: accepted: %x %v", attrs, data, err)
		}
	}
	f32 := NewTile([]int64{4}, Float32)
	if data, err := binaryModule("divi", f32, "{signedness = signed, rounding = zero}").EncodeBytecode(); data != nil || !errors.Is(err, ErrUnsupportedASTEncoding) {
		t.Errorf("divi of f32 accepted: %x %v", data, err)
	}
}

// typedMemoryModule returns a kernel that copies one element of type elem
// from its second parameter to its first.
func typedMemoryModule(elem Type) *Module {
	ptr := NewTile(nil, NewPointer(elem))
	val := NewTile(nil, elem)
	return &Module{Functions: []*Function{{
		Name:  "copy",
		Entry: true,
		Params: []*Param{
			{Name: "%z", Type: ptr.String(), TypeVal: ptr},
			{Name: "%x", Type: ptr.String(), TypeVal: ptr},
		},
		Operations: []*Operation{
			{OpCode: "cuda_tile.make_token", Results: []string{"%t0"}, TypeVal: Token},
			{OpCode: "cuda_tile.load_ptr_tko", Results: []string{"%v", "%t1"}, Operands: []string{"%x", "%t0"},
				Attributes: "{memory_ordering_semantics = weak}", TypeVal: NewFunction(nil, []Type{val, Token})},
			{OpCode: "cuda_tile.store_ptr_tko", Results: []string{"%t2"}, Operands: []string{"%z", "%v", "%t1"},
				Attributes: "{memory_ordering_semantics = weak}", TypeVal: Token},
			{OpCode: "cuda_tile.return"},
		},
	}}}
}

// TestTypedMemoryBytecode checks that loads and stores through pointers
// to every admitted element type encode and decode, and that the others
// are refused. Only the f32 form has been compared with vendor output.
func TestTypedMemoryBytecode(t *testing.T) {
	for _, elem := range []Type{Int1, Int8, Int16, Int32, Int64, Float16, BFloat16, Float32, Float64, Float8E4M3, Float8E5M2, Float8E8M0} {
		m := typedMemoryModule(elem)
		data, err := m.EncodeBytecode()
		if err != nil {
			t.Errorf("%s: %v", elem, err)
			continue
		}
		bm, err := DecodeBytecodeBytes(data)
		if err != nil || bm.Functions[0].BodyDecodeError != nil {
			t.Errorf("%s: decode: %v %v", elem, err, bm.Functions[0].BodyDecodeError)
			continue
		}
		want := NewFunction(nil, []Type{NewTile(nil, elem), Token})
		if got := bm.Functions[0].Operations[1].TypeVal; got.String() != want.String() {
			t.Errorf("%s: load decodes with type %s", elem, got)
		}
	}
	for _, elem := range []Type{TFloat32, Float8E5M3, Float4E2M1, Int4} {
		if data, err := typedMemoryModule(elem).EncodeBytecode(); data != nil || !errors.Is(err, ErrUnsupportedASTEncoding) {
			t.Errorf("%s: accepted: %x %v", elem, data, err)
		}
	}
	// A store of a value of another type than the pointee.
	m := typedMemoryModule(Int32)
	m.Functions[0].Params[1].TypeVal = NewTile(nil, NewPointer(Float32))
	m.Functions[0].Params[1].Type = m.Functions[0].Params[1].TypeVal.String()
	m.Functions[0].Operations[1].TypeVal = NewFunction(nil, []Type{NewTile(nil, Float32), Token})
	if data, err := m.EncodeBytecode(); data != nil || !errors.Is(err, ErrUnsupportedASTEncoding) {
		t.Errorf("store of f32 through ptr<i32> accepted: %x %v", data, err)
	}
}
