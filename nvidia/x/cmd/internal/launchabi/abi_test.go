package launchabi

import (
	"go/token"
	"go/types"
	"reflect"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/elf"
)

func TestPackedWidth(t *testing.T) {
	driver := types.NewPackage("github.com/tmc/lib/nvidia/driver", "driver")
	devptr := types.NewNamed(types.NewTypeName(token.NoPos, driver, "DevicePtr", nil), types.Typ[types.Uint64], nil)
	check := types.NewNamed(types.NewTypeName(token.NoPos, nil, "Check", nil), types.Typ[types.Uint32], nil)
	provider := types.NewNamed(types.NewTypeName(token.NoPos, nil, "Provider", nil), types.NewStruct(nil, nil), nil)
	recv := types.NewVar(token.NoPos, nil, "p", provider)
	provider.AddMethod(types.NewFunc(token.NoPos, nil, "Ptr", types.NewSignatureType(recv, nil, nil, nil,
		types.NewTuple(types.NewVar(token.NoPos, nil, "", devptr)), false)))
	for _, tt := range []struct {
		name string
		typ  types.Type
		want Width
	}{
		{"int widened", types.Typ[types.Int], Width{8, true}},
		{"uint widened", types.Typ[types.Uint], Width{8, true}},
		{"uintptr target", types.Typ[types.Uintptr], Width{4, true}},
		{"bool", types.Typ[types.Bool], Width{1, true}},
		{"float32", types.Typ[types.Float32], Width{4, true}},
		{"pointer storage", types.NewPointer(types.Typ[types.Int16]), Width{2, true}},
		{"defined scalar", check, Width{Fixed: true}},
		{"device address", devptr, Width{8, true}},
		{"device provider", provider, Width{8, true}},
		{"dynamic interface", types.NewInterfaceType(nil, nil), Width{}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if got := PackedWidth(tt.typ, types.SizesFor("gc", "386")); got != tt.want {
				t.Fatalf("packing = %+v, want %+v", got, tt.want)
			}
		})
	}
}

func TestLayoutComparison(t *testing.T) {
	layout, ok := Layout(elf.Kernel{ParamBytes: 16, Params: []elf.Param{
		{Ordinal: 1, Size: 4, Offset: 8}, {Ordinal: 0, Size: 8, Offset: 0},
	}})
	if !ok || !reflect.DeepEqual(layout, []int{8, 4}) {
		t.Fatalf("layout = %v, %t", layout, ok)
	}
	for _, tt := range []struct {
		name string
		args []Width
		want []Mismatch
	}{
		{"correct", []Width{{8, true}, {4, true}}, nil},
		{"short", []Width{{8, true}}, []Mismatch{{-1, 1, 2}}},
		{"wide", []Width{{8, true}, {8, true}}, []Mismatch{{1, 8, 4}}},
		{"unknown width", []Width{{8, true}, {Fixed: true}}, nil},
		{"partition", []Width{{}, {8, true}, {8, true}}, nil},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if got := Compare(tt.args, layout); !reflect.DeepEqual(got, tt.want) {
				t.Fatalf("mismatches = %+v, want %+v", got, tt.want)
			}
		})
	}
	for _, k := range []elf.Kernel{
		{},
		{Params: []elf.Param{{Ordinal: 1, Size: 4}}},
		{Params: []elf.Param{{Ordinal: 0, Size: 4}, {Ordinal: 0, Size: 4}}},
		{ParamBytes: 8, Params: []elf.Param{{Ordinal: 0, Size: 4, Offset: 7}}},
	} {
		if layout, ok := Layout(k); ok {
			t.Fatalf("accepted incomplete layout %v from %+v", layout, k)
		}
	}
}
