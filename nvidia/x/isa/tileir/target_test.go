package tileir

import (
	"errors"
	"fmt"
	"slices"
	"strings"
	"testing"
)

func TestParseBytecodeVersion(t *testing.T) {
	for _, tt := range []struct {
		in   string
		want BytecodeVersion
		ok   bool
	}{
		{"13.4", BytecodeVersion{Major: 13, Minor: 4}, true},
		{"13.10", BytecodeVersion{Major: 13, Minor: 10}, true},
		{"13", BytecodeVersion{}, false},
		{"13.x", BytecodeVersion{}, false},
		{"13.4.1", BytecodeVersion{}, false},
		{"", BytecodeVersion{}, false},
		{"300.1", BytecodeVersion{}, false},
	} {
		got, err := ParseBytecodeVersion(tt.in)
		if got != tt.want || (err == nil) != tt.ok {
			t.Errorf("ParseBytecodeVersion(%q) = %v, %v, want %v, ok=%v", tt.in, got, err, tt.want, tt.ok)
		}
		if tt.ok && got.String() != tt.in {
			t.Errorf("ParseBytecodeVersion(%q).String() = %q", tt.in, got)
		}
	}
}

func TestTargetValidate(t *testing.T) {
	v := func(minor uint8) BytecodeVersion { return BytecodeVersion{Major: 13, Minor: minor} }
	for _, tt := range []struct {
		t    Target
		want string // substring of the error; empty means valid
	}{
		{Target{v(4), ""}, ""},
		{Target{v(2), "sm_121"}, ""},
		{Target{v(2), "sm_89"}, ""},
		{Target{v(3), "sm_90"}, ""},
		{Target{v(4), "sm_107"}, ""},
		{Target{v(2), "sm_90"}, "chip sm_90 needs Tile IR 13.3; the target is Tile IR 13.2"},
		{Target{v(3), "sm_107"}, "chip sm_107 needs Tile IR 13.4; the target is Tile IR 13.3"},
		{Target{v(1), ""}, "unsupported Tile IR version 13.1; the versions are 13.2, 13.3, 13.4, 13.5"},
		{Target{v(6), ""}, "unsupported Tile IR version 13.6"},
		{Target{v(4), "sm_121a"}, `unknown chip "sm_121a"`},
		{Target{v(4), "sm_75"}, `unknown chip "sm_75"`},
		{Target{v(4), "gb10"}, `unknown chip "gb10"`},
	} {
		err := tt.t.Validate()
		switch {
		case tt.want == "" && err != nil:
			t.Errorf("%v: Validate = %v, want nil", tt.t, err)
		case tt.want != "" && (err == nil || !strings.Contains(err.Error(), tt.want) || !errors.Is(err, ErrTarget)):
			t.Errorf("%v: Validate = %v, want ErrTarget containing %q", tt.t, err, tt.want)
		}
	}
}

// TestChips checks the chip table against the assembler option the
// encoder's callers pass: every chip is a name tileiras.WithGPUName
// accepts, without a suffix.
func TestChips(t *testing.T) {
	var names []string
	for _, f := range Features() {
		if f.Kind == FeatureChip {
			names = append(names, f.Name)
		}
	}
	want := "sm_100 sm_103 sm_107 sm_110 sm_120 sm_121 sm_80 sm_86 sm_87 sm_88 sm_89 sm_90"
	if got := strings.Join(names, " "); got != want {
		t.Errorf("chips = %s, want %s", got, want)
	}
}

func TestCheckTarget(t *testing.T) {
	v := func(minor uint8) BytecodeVersion { return BytecodeVersion{Major: 13, Minor: minor} }
	f32, i32 := NewTile([]int64{4}, Float32), NewTile([]int64{4}, Int32)
	op := func(code, attrs string, typ Type, operands ...string) *Operation {
		return &Operation{OpCode: "cuda_tile." + code, Results: []string{"%r"}, Operands: operands, Attributes: attrs, TypeVal: typ, Type: typ.String()}
	}
	const ftoi = "{signedness = signed, rounding_mode = nearest_int_to_zero"
	inner := op("fpowi", "", f32, "%a", "%n")
	loop := &Operation{OpCode: "cuda_tile.loop", Regions: []*Region{{Blocks: []*RegionBlock{{Operations: []*Operation{inner}}}}}}
	tests := []struct {
		name string
		op   *Operation
		t    Target
		want string // the error; empty means none
	}{
		{"fpowi 13.3", op("fpowi", "", f32, "%a", "%n"), Target{v(3), ""}, "k: operation cuda_tile.fpowi needs Tile IR 13.4; the target is Tile IR 13.3"},
		{"fpowi 13.4", op("fpowi", "", f32, "%a", "%n"), Target{v(4), "sm_80"}, ""},
		{"pack 13.2", op("pack", "", f32, "%a"), Target{v(2), ""}, "k: operation cuda_tile.pack needs Tile IR 13.3; the target is Tile IR 13.2"},
		{"insert 13.3", op("insert", "", f32, "%a", "%b"), Target{v(3), ""}, "k: operation cuda_tile.insert needs Tile IR 13.4; the target is Tile IR 13.3"},
		{"multimem 13.4", op("multimem_store_view_tko", "", f32), Target{v(4), ""}, "k: operation cuda_tile.multimem_store_view_tko needs Tile IR 13.5; the target is Tile IR 13.4"},
		{"ftoi", op("ftoi", ftoi+"}", i32, "%a"), Target{v(2), ""}, ""},
		{"ftoi saturating 13.3", op("ftoi", ftoi+", saturating}", i32, "%a"), Target{v(3), ""}, "k: attribute cuda_tile.ftoi saturating needs Tile IR 13.4; the target is Tile IR 13.3"},
		{"ftoi saturating 13.4", op("ftoi", ftoi+", saturating}", i32, "%a"), Target{v(4), ""}, ""},
		{"exp default 13.2", op("exp", "{rounding_mode = full}", f32, "%a"), Target{v(2), ""}, ""},
		{"exp approx 13.2", op("exp", "{rounding_mode = approx}", f32, "%a"), Target{v(2), ""}, "k: attribute cuda_tile.exp rounding_mode needs Tile IR 13.3; the target is Tile IR 13.2"},
		{"nearest_away 13.3", op("ftof", "{rounding_mode = nearest_away}", f32, "%a"), Target{v(3), ""}, "k: value rounding_mode = nearest_away needs Tile IR 13.4; the target is Tile IR 13.3"},
		{"nearest_away 13.4", op("ftof", "{rounding_mode = nearest_away}", f32, "%a"), Target{v(4), ""}, ""},
		{"i4 13.2", op("addi", "{overflow = none}", NewTile([]int64{4}, Int4), "%a", "%b"), Target{v(2), ""}, "k: type i4 needs Tile IR 13.3; the target is Tile IR 13.2"},
		{"f4 sm_89", op("negf", "", NewTile([]int64{4}, Float4E2M1), "%a"), Target{v(4), "sm_89"}, "k: type f4E2M1FN needs sm_100 or later; the target is sm_89 (restriction from cutile-rs cutile-ir/src/requirements.rs, unverified)"},
		{"f4 any chip", op("negf", "", NewTile([]int64{4}, Float4E2M1), "%a"), Target{v(4), ""}, ""},
		{"f4 even view 13.3", op("make_tensor_view", "", &TensorViewType{Shape: []int64{16, 16}, Strides: []int64{16, 1}, ElementType: Float4E2M1}, "%p"), Target{v(3), ""}, ""},
		{"f4 even packing col-major 13.4", op("make_tensor_view", "", &TensorViewType{Shape: []int64{16, 3}, Strides: []int64{1, 16}, ElementType: Float4E2M1}, "%p"), Target{v(4), ""}, ""},
		{"f4 odd view 13.2", op("make_tensor_view", "", &TensorViewType{Shape: []int64{16, 3}, Strides: []int64{16, 1}, ElementType: Float4E2M1}, "%p"), Target{v(2), ""}, "k: type tensor_view odd f4E2M1FN packing extent needs Tile IR 13.5; the target is Tile IR 13.2\nk: type f4E2M1FN needs Tile IR 13.3; the target is Tile IR 13.2"},
		{"f4 odd view 13.3", op("make_tensor_view", "", &TensorViewType{Shape: []int64{16, 3}, Strides: []int64{16, 1}, ElementType: Float4E2M1}, "%p"), Target{v(3), ""}, "k: type tensor_view odd f4E2M1FN packing extent needs Tile IR 13.5; the target is Tile IR 13.3"},
		{"f4 odd view 13.4", op("make_tensor_view", "", &TensorViewType{Shape: []int64{16, 3}, Strides: []int64{16, 1}, ElementType: Float4E2M1}, "%p"), Target{v(4), ""}, "k: type tensor_view odd f4E2M1FN packing extent needs Tile IR 13.5; the target is Tile IR 13.4"},
		{"f4 odd partition view 13.4", op("make_partition_view", "", &PartitionViewType{TileShape: []int64{2, 4}, View: &TensorViewType{Shape: []int64{3, 16}, Strides: []int64{1, 16}, ElementType: Float4E2M1}}, "%tv"), Target{v(4), ""}, "k: type tensor_view odd f4E2M1FN packing extent needs Tile IR 13.5; the target is Tile IR 13.4"},
		{"f4 odd view 13.5", op("make_tensor_view", "", &TensorViewType{Shape: []int64{16, 3}, Strides: []int64{16, 1}, ElementType: Float4E2M1}, "%p"), Target{v(5), "sm_121"}, ""},
		{"mmaf_scaled sm_90", op("mmaf_scaled", "", f32), Target{v(4), "sm_90"}, "k: operation cuda_tile.mmaf_scaled needs sm_100 or later; the target is sm_90"},
		{"mmaf_scaled sm_121", op("mmaf_scaled", "", f32), Target{v(4), "sm_121"}, ""},
		{"multimem sm_121", op("multimem_store_view_tko", "", f32), Target{v(5), "sm_121"}, "k: operation cuda_tile.multimem_store_view_tko needs sm_100, sm_103, sm_107; the target is sm_121"},
		{"in a region", loop, Target{v(3), ""}, "k: operation cuda_tile.fpowi needs Tile IR 13.4; the target is Tile IR 13.3"},
		{"bad target", op("negf", "", f32, "%a"), Target{v(9), ""}, "tileir: target lacks a feature: unsupported Tile IR version 13.9; the versions are 13.2, 13.3, 13.4, 13.5"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m := &Module{Functions: []*Function{{Name: "k", Operations: []*Operation{tt.op}}}}
			err := m.CheckTarget(tt.t)
			if tt.want == "" {
				if err != nil {
					t.Fatalf("CheckTarget(%v) = %v, want nil", tt.t, err)
				}
				return
			}
			if err == nil || err.Error() != tt.want || !errors.Is(err, ErrTarget) {
				t.Fatalf("CheckTarget(%v) = %v, want ErrTarget %q", tt.t, err, tt.want)
			}
			var fe *FeatureError
			if tt.name != "bad target" {
				if !errors.As(err, &fe) {
					t.Fatalf("CheckTarget(%v) = %v, not a FeatureError", tt.t, err)
				}
				if want := tt.op; tt.name == "in a region" && fe.Op != inner || tt.name != "in a region" && fe.Op != want {
					t.Errorf("FeatureError.Op = %v", fe.Op)
				}
			}
		})
	}

	// A parameter's type is checked too, with no operation.
	m := &Module{Functions: []*Function{{Name: "k", Params: []*Param{{Name: "%p", Type: "tile<ptr<i4>>"}}}}}
	var fe *FeatureError
	if err := m.CheckTarget(Target{v(2), ""}); !errors.As(err, &fe) || fe.Op != nil || fe.Feature.Name != "i4" {
		t.Errorf("parameter of type i4 at 13.2: %v", err)
	}
}

// TestCheckTargetAgrees checks CheckTarget against the two things it must
// agree with. For every feature with a version, an operation or
// attribute newer than a version is refused by CheckOpTableVersion at
// that version exactly when CheckTarget refuses it; and no feature is
// older than the oldest version unless it is a chip or type recorded for
// its chips.
func TestCheckTargetAgrees(t *testing.T) {
	f32 := NewTile([]int64{4}, Float32)
	n := map[string]int{}
	for _, f := range Features() {
		n[f.Kind]++
		var op *Operation
		switch f.Kind {
		case FeatureOp:
			op = &Operation{OpCode: f.Name, TypeVal: f32, Type: f32.String()}
		case FeatureAttribute:
			code, attr, _ := strings.Cut(f.Name, " ")
			spec := opSpecs[code]
			a := spec.Attributes[attrIndex(spec, attr)]
			value := "approx" // not the default of any attribute
			if a.Unit {
				value = ""
			} else if astBoolArrays[attr] {
				value = "[true]"
			}
			text := "{" + attr + " = " + value + "}"
			if a.Unit {
				text = "{" + attr + "}"
			}
			op = &Operation{OpCode: code, Attributes: text, TypeVal: f32, Type: f32.String()}
		default:
			continue
		}
		m := &Module{Functions: []*Function{{Name: "k", Operations: []*Operation{op}}}}
		for _, v := range astVersions {
			table := m.CheckOpTableVersion(v)
			refused := table != nil && strings.Contains(table.Error(), "requires bytecode version")
			err := m.CheckTarget(Target{Version: v})
			if (err != nil) != refused || (err != nil) != !versionAtLeast(v, f.Since) {
				t.Errorf("%s %s (since %s) at %s: CheckTarget = %v, CheckOpTableVersion = %v", f.Kind, f.Name, f.Since, v, err, table)
			}
		}
	}
	// The table is generated: 108 operations, of which the counts below
	// are what the cuda-tile sources at v13.5.0 hold.
	if got, want := fmt.Sprint(n), "map[attribute:13 chip:12 operation:108 type:10 value:1]"; got != want {
		t.Errorf("feature counts = %s, want %s", got, want)
	}
}

// TestFeaturesUnverified pins the restrictions nothing here confirms, so
// that one cannot be added, or promoted, without a decision.
func TestFeaturesUnverified(t *testing.T) {
	var got []string
	for _, f := range Features() {
		if f.Unverified {
			got = append(got, f.Name+": "+f.Chips.String())
		}
		if (f.ChipSource == "") != (f.Chips.Min == 0 && len(f.Chips.Only) == 0) {
			t.Errorf("%s: chips %v with source %q", f.Name, f.Chips, f.ChipSource)
		}
	}
	want := []string{
		"f4E2M1FN: sm_100 or later",
		"f8E4M3FN: sm_90 or later",
		"f8E5M2: sm_90 or later",
		"f8E5M3FNU: sm_107 or later",
		"f8E8M0FNU: sm_100 or later",
	}
	if !slices.Equal(got, want) {
		t.Errorf("unverified restrictions:\n%s\nwant:\n%s", strings.Join(got, "\n"), strings.Join(want, "\n"))
	}
}
