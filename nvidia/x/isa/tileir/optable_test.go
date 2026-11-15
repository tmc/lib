package tileir

import (
	"errors"
	"strings"
	"testing"
)

func TestCheckOpTable(t *testing.T) {
	f32 := NewTile([]int64{4}, Float32)
	v134 := BytecodeVersion{Major: 13, Minor: 4}
	v135 := BytecodeVersion{Major: 13, Minor: 5}
	op := func(code, attrs string, results int, operands ...string) *Operation {
		o := &Operation{OpCode: code, Operands: operands, Attributes: attrs, TypeVal: f32, Type: f32.String()}
		for range results {
			o.Results = append(o.Results, "%r")
		}
		return o
	}
	const rn = "{rounding_mode = nearest_even}"
	red := "{memory_ordering_semantics = weak, memory_scope = device, mode = add}"
	tests := []struct {
		name string
		op   *Operation
		v    BytecodeVersion
		want string // substring of the error; empty means no error
	}{
		{"addf", op("cuda_tile.addf", rn, 1, "%a", "%b"), v134, ""},
		{"reduce", op("cuda_tile.reduce", "{dim = 0, identities = [0.0]}", 1, "%a"), v134, ""},
		{"reduce_sum", op("cuda_tile.reduce_sum", "", 1, "%a"), v134, `"cuda_tile.reduce_sum" is not in`},
		{"unprefixed", op("addf", rn, 1, "%a", "%b"), v134, `"addf" is not in`},
		{"unknown attribute", op("cuda_tile.addf", "{rounding_mode = nearest_even, axis = 0}", 1, "%a", "%b"), v134, `no attribute "axis"`},
		{"non-dictionary attribute", op("cuda_tile.constant", "<f32: 1.0>", 1), v134, "attributes"},
		{"bad type", &Operation{OpCode: "cuda_tile.addf", Results: []string{"%r"}, Operands: []string{"%a", "%b"}, Attributes: rn, Type: "tile<4xq7>"}, v134, "type"},

		{"addf one operand", op("cuda_tile.addf", rn, 1, "%a"), v134, "1 operands, want 2 to 2"},
		{"addf three operands", op("cuda_tile.addf", rn, 1, "%a", "%b", "%c"), v134, "3 operands, want 2 to 2"},
		{"load optional operands", op("cuda_tile.load_ptr_tko", "{memory_ordering_semantics = weak}", 2, "%p", "%m", "%pad", "%t"), v134, ""},
		{"load too many operands", op("cuda_tile.load_ptr_tko", "{memory_ordering_semantics = weak}", 2, "%p", "%m", "%pad", "%t", "%x"), v134, "5 operands, want 1 to 4"},
		{"variadic too few operands", op("cuda_tile.atomic_red_view_tko", red, 1, "%v"), v134, "1 operands, want at least 2"},
		{"addf two results", op("cuda_tile.addf", rn, 2, "%a", "%b"), v134, "2 results, want 1"},

		{"addf no rounding mode", op("cuda_tile.addf", "", 1, "%a", "%b"), v134, `missing required attribute "rounding_mode"`},
		{"constant no value", op("cuda_tile.constant", "", 1), v134, `missing required attribute "value"`},
		{"maxf optional unit absent", op("cuda_tile.maxf", "", 1, "%a", "%b"), v134, ""},

		// exp's rounding_mode arrived in 13.3: required from then on.
		{"exp needs rounding mode", op("cuda_tile.exp", "", 1, "%a"), v134, `missing required attribute "rounding_mode"`},
		{"exp before 13.3", op("cuda_tile.exp", "", 1, "%a"), BytecodeVersion{Major: 13, Minor: 2}, ""},
		{"exp default rounding mode before 13.3", op("cuda_tile.exp", "{rounding_mode = full}", 1, "%a"), BytecodeVersion{Major: 13, Minor: 2}, ""},
		{"exp rounding mode before 13.3", op("cuda_tile.exp", "{rounding_mode = approx}", 1, "%a"), BytecodeVersion{Major: 13, Minor: 2}, `"rounding_mode" requires bytecode version 13.3`},

		// The gates of the versions: an operation of each of 13.2, 13.3
		// and 13.4, refused one version earlier and not at its own.
		{"atan2 at 13.1", op("cuda_tile.atan2", "", 1, "%a", "%b"), BytecodeVersion{Major: 13, Minor: 1}, "cuda_tile.atan2 requires bytecode version 13.2"},
		{"atan2 at 13.2", op("cuda_tile.atan2", "", 1, "%a", "%b"), BytecodeVersion{Major: 13, Minor: 2}, ""},
		{"pack at 13.2", op("cuda_tile.pack", "", 1, "%a"), BytecodeVersion{Major: 13, Minor: 2}, "cuda_tile.pack requires bytecode version 13.3"},
		{"pack at 13.3", op("cuda_tile.pack", "", 1, "%a"), BytecodeVersion{Major: 13, Minor: 3}, ""},
		{"insert at 13.3", op("cuda_tile.insert", "", 1, "%a", "%b"), BytecodeVersion{Major: 13, Minor: 3}, "cuda_tile.insert requires bytecode version 13.4"},
		{"insert at 13.4", op("cuda_tile.insert", "", 1, "%a", "%b"), v134, ""},
		{"ftoi saturating at 13.3", op("cuda_tile.ftoi", "{signedness = signed, rounding_mode = nearest_int_to_zero, saturating}", 1, "%a"), BytecodeVersion{Major: 13, Minor: 3}, `"saturating" requires bytecode version 13.4`},
		{"nearest_away at 13.3", op("cuda_tile.ftof", "{rounding_mode = nearest_away}", 1, "%a"), BytecodeVersion{Major: 13, Minor: 3}, `"rounding_mode" = nearest_away requires bytecode version 13.4`},
		{"nearest_away at 13.4", op("cuda_tile.ftof", "{rounding_mode = nearest_away}", 1, "%a"), v134, ""},

		// atomic_red_view_tko's inbounds arrived in 13.5. An absent one
		// is all false at 13.5, as the vendor's parser reads it.
		{"inbounds at 13.4", op("cuda_tile.atomic_red_view_tko", "{memory_ordering_semantics = weak, memory_scope = device, mode = add, inbounds = true}", 1, "%v", "%i", "%x"), v134, `"inbounds" requires bytecode version 13.5`},
		{"no inbounds at 13.4", op("cuda_tile.atomic_red_view_tko", red, 1, "%v", "%i", "%x"), v134, ""},
		{"no inbounds at 13.5", op("cuda_tile.atomic_red_view_tko", red, 1, "%v", "%i", "%x"), v135, ""},

		// multimem_store_view_tko is a 13.5 operation.
		{"13.5 op at 13.4", op("cuda_tile.multimem_store_view_tko", "", 1), v134, "requires bytecode version 13.5"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m := &Module{Functions: []*Function{{Name: "k", Operations: []*Operation{tt.op}}}}
			err := m.CheckOpTableVersion(tt.v)
			if tt.want == "" {
				if err != nil {
					t.Fatalf("CheckOpTableVersion(%s) = %v, want nil", tt.v, err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("CheckOpTableVersion(%s) = %v, want error containing %q", tt.v, err, tt.want)
			}
			if !errors.Is(err, ErrOpTable) {
				t.Fatalf("CheckOpTableVersion(%s) = %v, does not match ErrOpTable", tt.v, err)
			}
		})
	}
}

// TestCheckOpTableDefaultVersion checks that CheckOpTable checks at the
// version EncodeBytecode writes.
func TestCheckOpTableDefaultVersion(t *testing.T) {
	m := &Module{Functions: []*Function{{Name: "k", Operations: []*Operation{{OpCode: "cuda_tile.multimem_store_view_tko", Results: []string{"%t"}}}}}}
	got, want := m.CheckOpTable(), m.CheckOpTableVersion(DefaultBytecodeVersion)
	if (got == nil) != (want == nil) {
		t.Fatalf("CheckOpTable() = %v, CheckOpTableVersion(%s) = %v", got, DefaultBytecodeVersion, want)
	}
}

// TestEncoderChecksOpTable checks that the encoder refuses a module that
// fails CheckOpTable with the op-table error itself. The encoder's own
// shape checks would refuse some of these modules too, with a different
// error, so the test fails if the encoder stops calling CheckOpTable.
func TestEncoderChecksOpTable(t *testing.T) {
	f32 := NewTile(nil, Float32)
	module := func(ops ...*Operation) *Module {
		ops = append(ops, &Operation{OpCode: "cuda_tile.return"})
		return &Module{Name: "m", Functions: []*Function{{
			Name: "k", Entry: true, Operations: ops,
		}}}
	}
	c := func(attrs string) *Operation {
		return &Operation{OpCode: "cuda_tile.constant", Results: []string{"%c"}, Attributes: attrs, Type: f32.String(), TypeVal: f32}
	}
	add := func(operands ...string) *Operation {
		return &Operation{OpCode: "cuda_tile.addf", Results: []string{"%s"}, Operands: operands, Attributes: "{rounding_mode = nearest_even}", Type: f32.String(), TypeVal: f32}
	}
	if _, err := module(c("{value = 1.0}"), add("%c", "%c")).EncodeBytecode(); err != nil {
		t.Fatalf("valid module: %v", err)
	}
	for name, m := range map[string]*Module{
		"missing value":  module(c("")),
		"three operands": module(c("{value = 1.0}"), add("%c", "%c", "%c")),
		"unknown op":     module(c("{value = 1.0}"), &Operation{OpCode: "cuda_tile.reduce_sum", Results: []string{"%s"}, Operands: []string{"%c"}, Type: f32.String(), TypeVal: f32}),
	} {
		_, err := m.EncodeBytecode()
		if !errors.Is(err, ErrOpTable) || !errors.Is(err, ErrUnsupportedASTEncoding) {
			t.Errorf("%s: EncodeBytecode = %v, want ErrOpTable and ErrUnsupportedASTEncoding", name, err)
		}
	}
}

// TestEncoderRefusesRegions checks that an operation with regions is
// refused as such, not as an unknown operation.
func TestEncoderRefusesRegions(t *testing.T) {
	f32 := NewTile([]int64{4}, Float32)
	s := NewTile(nil, Float32)
	m := &Module{Name: "m", Functions: []*Function{{Name: "k", Entry: true, Operations: []*Operation{
		{OpCode: "cuda_tile.constant", Results: []string{"%c"}, Attributes: "{value = 1.0}", Type: f32.String(), TypeVal: f32},
		{OpCode: "cuda_tile.reduce", Results: []string{"%r"}, Operands: []string{"%c"}, Attributes: "{dim = 0, identities = [0.0]}", Type: s.String(), TypeVal: s},
		{OpCode: "cuda_tile.return"},
	}}}}
	if err := m.CheckOpTable(); err != nil {
		t.Fatalf("CheckOpTable: %v", err)
	}
	_, err := m.EncodeBytecode()
	if !errors.Is(err, ErrRegions) || !errors.Is(err, ErrUnsupportedASTEncoding) {
		t.Fatalf("EncodeBytecode = %v, want ErrRegions and ErrUnsupportedASTEncoding", err)
	}
}
