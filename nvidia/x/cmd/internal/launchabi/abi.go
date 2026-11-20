// Package launchabi compares statically known launch storage widths with
// parameter layouts recorded by the CUDA compiler.
package launchabi

import (
	"go/types"

	"github.com/tmc/lib/nvidia/x/host/elf"
)

// Width describes a single argument after launcher packing. Bytes is zero if
// the width cannot be inferred. Fixed reports whether the static argument is
// known to produce exactly one parameter slot.
type Width struct {
	Bytes int64
	Fixed bool
}

// PackedWidth models cuda.Launcher.Launch value packing. sizes describes the
// target Go package. Dynamic interface values and possible partitions may
// expand into a different number of slots.
func PackedWidth(t types.Type, sizes types.Sizes) Width {
	if t == nil || sizes == nil {
		return Width{}
	}
	t = types.Unalias(t)
	if _, ok := t.(*types.TypeParam); ok || types.IsInterface(t) {
		return Width{}
	}
	if devptr, ok := devicePointerResult(t); ok {
		// A PartitionArg is also a device pointer provider. Its strides
		// and tile extents depend on the value of the partition.
		methods := types.NewMethodSet(t)
		if methods.Lookup(nil, "PartitionShape") != nil &&
			methods.Lookup(nil, "Strides") != nil &&
			methods.Lookup(nil, "ValidateDisjoint") != nil &&
			methods.Lookup(nil, "Grid") != nil {
			return Width{}
		}
		return Width{Bytes: sizes.Sizeof(devptr), Fixed: true}
	}

	switch u := t.Underlying().(type) {
	case *types.Pointer:
		// The packer passes the address as the parameter storage itself.
		return Width{Bytes: max(0, storageWidth(u.Elem(), sizes)), Fixed: true}
	case *types.Struct:
		return Width{Bytes: max(0, storageWidth(t, sizes)), Fixed: true}
	case *types.Basic:
		if t != u && !isDevicePointer(t) {
			break
		}
		switch u.Kind() {
		case types.Bool:
			return Width{Bytes: 1, Fixed: true}
		case types.Int, types.Uint:
			return Width{Bytes: 8, Fixed: true}
		case types.Int8, types.Int16, types.Int32, types.Int64,
			types.Uint8, types.Uint16, types.Uint32, types.Uint64,
			types.Uintptr, types.Float32, types.Float64:
			return Width{Bytes: sizes.Sizeof(t), Fixed: true}
		}
	}
	return Width{Fixed: true}
}

// StorageBytes returns the target size of a raw argument storage object.
// An unresolved or empty layout returns zero.
func StorageBytes(t types.Type, sizes types.Sizes) int64 {
	if t == nil || sizes == nil {
		return 0
	}
	return max(0, storageWidth(t, sizes))
}

// storageWidth rejects unresolved size parameters before calling go/types.
func storageWidth(t types.Type, sizes types.Sizes) int64 {
	if _, ok := types.Unalias(t).(*types.TypeParam); ok {
		return -1
	}
	switch u := t.Underlying().(type) {
	case *types.Array:
		if storageWidth(u.Elem(), sizes) < 0 {
			return -1
		}
	case *types.Struct:
		for field := range u.Fields() {
			if storageWidth(field.Type(), sizes) < 0 {
				return -1
			}
		}
	}
	return sizes.Sizeof(t)
}

func devicePointerResult(t types.Type) (types.Type, bool) {
	m := types.NewMethodSet(t).Lookup(nil, "Ptr")
	if m == nil {
		return nil, false
	}
	sig, ok := m.Obj().Type().(*types.Signature)
	if !ok || sig.Params().Len() != 0 || sig.Results().Len() != 1 {
		return nil, false
	}
	result := sig.Results().At(0).Type()
	return result, isDevicePointer(result)
}

func isDevicePointer(t types.Type) bool {
	n, ok := types.Unalias(t).(*types.Named)
	return ok && n.Obj().Pkg() != nil &&
		n.Obj().Pkg().Path() == "github.com/tmc/lib/nvidia/driver" &&
		n.Obj().Name() == "DevicePtr"
}

// Layout returns parameter widths in ordinal order from a complete, usable
// ELF parameter table. An empty table carries no count evidence.
func Layout(k elf.Kernel) ([]int, bool) {
	if len(k.Params) == 0 {
		return nil, false
	}
	widths := make([]int, len(k.Params))
	for _, p := range k.Params {
		if p.Ordinal < 0 || p.Ordinal >= len(widths) || widths[p.Ordinal] != 0 ||
			p.Size <= 0 || p.Offset < 0 ||
			(k.ParamBytes > 0 && (p.Offset > k.ParamBytes || p.Size > k.ParamBytes-p.Offset)) {
			return nil, false
		}
		widths[p.Ordinal] = p.Size
	}
	return widths, true
}

// Mismatch describes a count mismatch (Ordinal == -1) or a width mismatch
// at the given zero-based parameter ordinal.
type Mismatch struct {
	Ordinal   int
	Got, Want int64
}

// Compare returns mismatches supported by the available packing and layout
// evidence. A variable slot count prevents comparison of later ordinals.
func Compare(args []Width, layout []int) []Mismatch {
	if layout == nil {
		return nil
	}
	for _, arg := range args {
		if !arg.Fixed {
			return nil
		}
	}
	if len(args) != len(layout) {
		return []Mismatch{{Ordinal: -1, Got: int64(len(args)), Want: int64(len(layout))}}
	}
	var mismatches []Mismatch
	for i, arg := range args {
		if arg.Bytes > 0 && layout[i] > 0 && arg.Bytes != int64(layout[i]) {
			mismatches = append(mismatches, Mismatch{Ordinal: i, Got: arg.Bytes, Want: int64(layout[i])})
		}
	}
	return mismatches
}
