package tileir_test

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/cuda/kernel"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// fp8NativeGitCommit is injected via -ldflags in device qualification runs.
var fp8NativeGitCommit = "uncommitted"

const fp8NativeEnv = "TILEIR_FP8_DEVICE"

var errFP8NativePending = fmt.Errorf("native qualification pending: %s=1 required: %w", fp8NativeEnv, cuda.ErrHardwarePending)

func admitFP8NativeGate(getenv func(string) string) (lock.Owner, int, error) {
	v := getenv(fp8NativeEnv)
	if v == "" {
		return lock.Owner{}, 0, errFP8NativePending
	}
	if v != "1" {
		return lock.Owner{}, 0, fmt.Errorf("%s=%q, want 1", fp8NativeEnv, v)
	}
	owner, err := lock.Inherited(getenv)
	if err != nil {
		return lock.Owner{}, 0, fmt.Errorf("native gate enabled without gpu-lock: %w", err)
	}
	ordinal := 0
	if raw := getenv("TILEIR_DEVICE"); raw != "" {
		n, err := strconv.Atoi(raw)
		if err != nil || n < 0 {
			return lock.Owner{}, 0, fmt.Errorf("invalid TILEIR_DEVICE=%q", raw)
		}
		ordinal = n
	}
	return owner, ordinal, nil
}

// TestFP8NativeGateClosed is the closed-gate control required for native tests.
func TestFP8NativeGateClosed(t *testing.T) {
	if os.Getenv(fp8NativeEnv) == "1" {
		t.Skip("closed-gate control skipped when gate is open")
	}
	_, _, err := admitFP8NativeGate(func(string) string { return "" })
	if !errors.Is(err, cuda.ErrHardwarePending) {
		t.Fatalf("closed gate returned %v, want ErrHardwarePending", err)
	}
}

type fp8ProbeSpec struct {
	name     string
	minVer   tileir.BytecodeVersion
	buildMod func() *tileir.Module
}

func fp8RoundtripModule(negateBeforeConvert bool) *tileir.Module {
	const n int64 = 64
	shape := []int64{n}
	ptrF32 := tileir.NewTile(nil, tileir.NewPointer(tileir.Float32))
	ptrF8 := tileir.NewTile(nil, tileir.NewPointer(tileir.Float8E4M3))
	vPtrF32 := tileir.NewTile(shape, tileir.NewPointer(tileir.Float32))
	vPtrF8 := tileir.NewTile(shape, tileir.NewPointer(tileir.Float8E4M3))
	vi64 := tileir.NewTile(shape, tileir.Int64)
	vf32 := tileir.NewTile(shape, tileir.Float32)
	vf8 := tileir.NewTile(shape, tileir.Float8E4M3)
	const weak = "{memory_ordering_semantics = weak}"
	const nearest = "{rounding_mode = nearest_even}"

	fn := &tileir.Function{
		Name:  "fp8_roundtrip",
		Entry: true,
		Params: []*tileir.Param{
			{Name: "%in", TypeVal: ptrF32, Type: ptrF32.String()},
			{Name: "%out8", TypeVal: ptrF8, Type: ptrF8.String()},
			{Name: "%out32", TypeVal: ptrF32, Type: ptrF32.String()},
		},
	}
	op := func(code string, typ tileir.Type, res, ops []string, attrs string) {
		var ts string
		if typ != nil {
			ts = typ.String()
		}
		fn.Operations = append(fn.Operations, &tileir.Operation{
			OpCode:     "cuda_tile." + code,
			TypeVal:    typ,
			Type:       ts,
			Results:    res,
			Operands:   ops,
			Attributes: attrs,
		})
	}
	op("make_token", tileir.Token, []string{"%t0"}, nil, "")
	op("iota", vi64, []string{"%idx"}, nil, "")

	op("reshape", tileir.NewTile([]int64{1}, tileir.NewPointer(tileir.Float32)), []string{"%in1"}, []string{"%in"}, "")
	op("broadcast", vPtrF32, []string{"%inb"}, []string{"%in1"}, "")
	op("offset", vPtrF32, []string{"%inp"}, []string{"%inb", "%idx"}, "")

	op("reshape", tileir.NewTile([]int64{1}, tileir.NewPointer(tileir.Float8E4M3)), []string{"%o8_1"}, []string{"%out8"}, "")
	op("broadcast", vPtrF8, []string{"%o8_b"}, []string{"%o8_1"}, "")
	op("offset", vPtrF8, []string{"%o8_p"}, []string{"%o8_b", "%idx"}, "")

	op("reshape", tileir.NewTile([]int64{1}, tileir.NewPointer(tileir.Float32)), []string{"%o32_1"}, []string{"%out32"}, "")
	op("broadcast", vPtrF32, []string{"%o32_b"}, []string{"%o32_1"}, "")
	op("offset", vPtrF32, []string{"%o32_p"}, []string{"%o32_b", "%idx"}, "")

	op("load_ptr_tko", tileir.NewFunction(nil, []tileir.Type{vf32, tileir.Token}), []string{"%v", "%t1"}, []string{"%inp", "%t0"}, weak)
	src := "%v"
	if negateBeforeConvert {
		op("negf", vf32, []string{"%vneg"}, []string{"%v"}, "")
		src = "%vneg"
	}
	op("ftof", vf8, []string{"%f8"}, []string{src}, nearest)
	op("store_ptr_tko", tileir.Token, []string{"%t2"}, []string{"%o8_p", "%f8", "%t1"}, weak)
	op("ftof", vf32, []string{"%back"}, []string{"%f8"}, nearest)
	op("store_ptr_tko", tileir.Token, []string{"%t3"}, []string{"%o32_p", "%back", "%t2"}, weak)
	op("return", nil, nil, nil, "")
	return &tileir.Module{Name: "fp8_roundtrip_mod", Producer: "lib/nvidia/x/tileir", Functions: []*tileir.Function{fn}}
}

func fp8Decode256Module() *tileir.Module {
	const n int64 = 256
	shape := []int64{n}
	ptrF8 := tileir.NewTile(nil, tileir.NewPointer(tileir.Float8E4M3))
	ptrF32 := tileir.NewTile(nil, tileir.NewPointer(tileir.Float32))
	vPtrF8 := tileir.NewTile(shape, tileir.NewPointer(tileir.Float8E4M3))
	vPtrF32 := tileir.NewTile(shape, tileir.NewPointer(tileir.Float32))
	vi64 := tileir.NewTile(shape, tileir.Int64)
	vf8 := tileir.NewTile(shape, tileir.Float8E4M3)
	vf32 := tileir.NewTile(shape, tileir.Float32)
	const weak = "{memory_ordering_semantics = weak}"
	const nearest = "{rounding_mode = nearest_even}"

	fn := &tileir.Function{
		Name:  "fp8_decode256",
		Entry: true,
		Params: []*tileir.Param{
			{Name: "%in8", TypeVal: ptrF8, Type: ptrF8.String()},
			{Name: "%out32", TypeVal: ptrF32, Type: ptrF32.String()},
		},
	}
	op := func(code string, typ tileir.Type, res, ops []string, attrs string) {
		var ts string
		if typ != nil {
			ts = typ.String()
		}
		fn.Operations = append(fn.Operations, &tileir.Operation{
			OpCode:     "cuda_tile." + code,
			TypeVal:    typ,
			Type:       ts,
			Results:    res,
			Operands:   ops,
			Attributes: attrs,
		})
	}
	op("make_token", tileir.Token, []string{"%t0"}, nil, "")
	op("iota", vi64, []string{"%idx"}, nil, "")

	op("reshape", tileir.NewTile([]int64{1}, tileir.NewPointer(tileir.Float8E4M3)), []string{"%i1"}, []string{"%in8"}, "")
	op("broadcast", vPtrF8, []string{"%ib"}, []string{"%i1"}, "")
	op("offset", vPtrF8, []string{"%ip"}, []string{"%ib", "%idx"}, "")

	op("reshape", tileir.NewTile([]int64{1}, tileir.NewPointer(tileir.Float32)), []string{"%o1"}, []string{"%out32"}, "")
	op("broadcast", vPtrF32, []string{"%ob"}, []string{"%o1"}, "")
	op("offset", vPtrF32, []string{"%op"}, []string{"%ob", "%idx"}, "")

	op("load_ptr_tko", tileir.NewFunction(nil, []tileir.Type{vf8, tileir.Token}), []string{"%f8", "%t1"}, []string{"%ip", "%t0"}, weak)
	op("ftof", vf32, []string{"%f32"}, []string{"%f8"}, nearest)
	op("store_ptr_tko", tileir.Token, []string{"%t2"}, []string{"%op", "%f32", "%t1"}, weak)
	op("return", nil, nil, nil, "")
	return &tileir.Module{Name: "fp8_decode256_mod", Producer: "lib/nvidia/x/tileir", Functions: []*tileir.Function{fn}}
}

func probeFToFModule(name string, from, to tileir.Type, mode string) *tileir.Module {
	const n int64 = 16
	shape := []int64{n}
	ptrIn := tileir.NewTile(nil, tileir.NewPointer(from))
	ptrOut := tileir.NewTile(nil, tileir.NewPointer(to))
	vPtrIn := tileir.NewTile(shape, tileir.NewPointer(from))
	vPtrOut := tileir.NewTile(shape, tileir.NewPointer(to))
	vi64 := tileir.NewTile(shape, tileir.Int64)
	vIn := tileir.NewTile(shape, from)
	vOut := tileir.NewTile(shape, to)
	const weak = "{memory_ordering_semantics = weak}"

	fn := &tileir.Function{
		Name:  name,
		Entry: true,
		Params: []*tileir.Param{
			{Name: "%in", TypeVal: ptrIn, Type: ptrIn.String()},
			{Name: "%out", TypeVal: ptrOut, Type: ptrOut.String()},
		},
	}
	op := func(code string, typ tileir.Type, res, ops []string, attrs string) {
		var ts string
		if typ != nil {
			ts = typ.String()
		}
		fn.Operations = append(fn.Operations, &tileir.Operation{
			OpCode:     "cuda_tile." + code,
			TypeVal:    typ,
			Type:       ts,
			Results:    res,
			Operands:   ops,
			Attributes: attrs,
		})
	}
	op("make_token", tileir.Token, []string{"%t0"}, nil, "")
	op("iota", vi64, []string{"%idx"}, nil, "")
	op("reshape", tileir.NewTile([]int64{1}, tileir.NewPointer(from)), []string{"%i1"}, []string{"%in"}, "")
	op("broadcast", vPtrIn, []string{"%ib"}, []string{"%i1"}, "")
	op("offset", vPtrIn, []string{"%ip"}, []string{"%ib", "%idx"}, "")
	op("reshape", tileir.NewTile([]int64{1}, tileir.NewPointer(to)), []string{"%o1"}, []string{"%out"}, "")
	op("broadcast", vPtrOut, []string{"%ob"}, []string{"%o1"}, "")
	op("offset", vPtrOut, []string{"%op"}, []string{"%ob", "%idx"}, "")
	op("load_ptr_tko", tileir.NewFunction(nil, []tileir.Type{vIn, tileir.Token}), []string{"%v", "%t1"}, []string{"%ip", "%t0"}, weak)
	op("ftof", vOut, []string{"%c"}, []string{"%v"}, fmt.Sprintf("{rounding_mode = %s}", mode))
	op("store_ptr_tko", tileir.Token, []string{"%t2"}, []string{"%op", "%c", "%t1"}, weak)
	op("return", nil, nil, nil, "")
	return &tileir.Module{Name: name + "_mod", Producer: "lib/nvidia/x/tileir", Functions: []*tileir.Function{fn}}
}

func probePtrLoadStoreModule(name string, elem tileir.Type) *tileir.Module {
	const n int64 = 16
	shape := []int64{n}
	ptr := tileir.NewTile(nil, tileir.NewPointer(elem))
	vPtr := tileir.NewTile(shape, tileir.NewPointer(elem))
	vi64 := tileir.NewTile(shape, tileir.Int64)
	vElem := tileir.NewTile(shape, elem)
	const weak = "{memory_ordering_semantics = weak}"
	fn := &tileir.Function{
		Name:  name,
		Entry: true,
		Params: []*tileir.Param{
			{Name: "%in", TypeVal: ptr, Type: ptr.String()},
			{Name: "%out", TypeVal: ptr, Type: ptr.String()},
		},
	}
	op := func(code string, typ tileir.Type, res, ops []string, attrs string) {
		var ts string
		if typ != nil {
			ts = typ.String()
		}
		fn.Operations = append(fn.Operations, &tileir.Operation{
			OpCode:     "cuda_tile." + code,
			TypeVal:    typ,
			Type:       ts,
			Results:    res,
			Operands:   ops,
			Attributes: attrs,
		})
	}
	op("make_token", tileir.Token, []string{"%t0"}, nil, "")
	op("iota", vi64, []string{"%idx"}, nil, "")
	op("reshape", tileir.NewTile([]int64{1}, tileir.NewPointer(elem)), []string{"%i1"}, []string{"%in"}, "")
	op("broadcast", vPtr, []string{"%ib"}, []string{"%i1"}, "")
	op("offset", vPtr, []string{"%ip"}, []string{"%ib", "%idx"}, "")
	op("reshape", tileir.NewTile([]int64{1}, tileir.NewPointer(elem)), []string{"%o1"}, []string{"%out"}, "")
	op("broadcast", vPtr, []string{"%ob"}, []string{"%o1"}, "")
	op("offset", vPtr, []string{"%op"}, []string{"%ob", "%idx"}, "")
	op("load_ptr_tko", tileir.NewFunction(nil, []tileir.Type{vElem, tileir.Token}), []string{"%v", "%t1"}, []string{"%ip", "%t0"}, weak)
	op("store_ptr_tko", tileir.Token, []string{"%t2"}, []string{"%op", "%v", "%t1"}, weak)
	op("return", nil, nil, nil, "")
	return &tileir.Module{Name: name + "_mod", Producer: "lib/nvidia/x/tileir", Functions: []*tileir.Function{fn}}
}

func probeViewCopyModule(name string, elem tileir.Type, m, n int64) *tileir.Module {
	return probeViewCopyCustomModule(name, elem, []int64{m, n}, []int64{n, 1}, []int64{m, n})
}

func probeViewCopyCustomModule(name string, elem tileir.Type, shape, strides, tileShape []int64) *tileir.Module {
	ptr := tileir.NewTile(nil, tileir.NewPointer(elem))
	tv := &tileir.TensorViewType{Shape: slices.Clone(shape), Strides: slices.Clone(strides), ElementType: elem}
	pv := &tileir.PartitionViewType{TileShape: slices.Clone(tileShape), View: tv}
	i32 := tileir.NewTile(nil, tileir.Int32)
	const weak = "{memory_ordering_semantics = weak}"
	fn := &tileir.Function{
		Name:  name,
		Entry: true,
		Params: []*tileir.Param{
			{Name: "%in", TypeVal: ptr, Type: ptr.String()},
			{Name: "%out", TypeVal: ptr, Type: ptr.String()},
		},
	}
	op := func(code string, typ tileir.Type, res, ops []string, attrs string) {
		var ts string
		if typ != nil {
			ts = typ.String()
		}
		fn.Operations = append(fn.Operations, &tileir.Operation{
			OpCode:     "cuda_tile." + code,
			TypeVal:    typ,
			Type:       ts,
			Results:    res,
			Operands:   ops,
			Attributes: attrs,
		})
	}
	op("make_token", tileir.Token, []string{"%t0"}, nil, "")
	op("constant", i32, []string{"%c0"}, nil, "{value = 0}")
	op("make_tensor_view", tv, []string{"%tvin"}, []string{"%in"}, "")
	op("make_partition_view", pv, []string{"%pvin"}, []string{"%tvin"}, "")
	op("make_tensor_view", tv, []string{"%tvout"}, []string{"%out"}, "")
	op("make_partition_view", pv, []string{"%pvout"}, []string{"%tvout"}, "")
	op("load_view_tko", tileir.NewFunction(nil, []tileir.Type{pv.TileType(), tileir.Token}), []string{"%tile", "%t1"}, []string{"%pvin", "%c0", "%c0", "%t0"}, weak)
	op("store_view_tko", tileir.Token, []string{"%t2"}, []string{"%tile", "%pvout", "%c0", "%c0", "%t1"}, weak)
	op("return", nil, nil, nil, "")
	return &tileir.Module{Name: name + "_mod", Producer: "lib/nvidia/x/tileir", Functions: []*tileir.Function{fn}}
}

func probeMmafScaledModule(name string, inElem, scaleElem tileir.Type, m, n, k, ks int64) *tileir.Module {
	ptrA := tileir.NewTile(nil, tileir.NewPointer(inElem))
	ptrB := tileir.NewTile(nil, tileir.NewPointer(inElem))
	ptrSA := tileir.NewTile(nil, tileir.NewPointer(scaleElem))
	ptrSB := tileir.NewTile(nil, tileir.NewPointer(scaleElem))
	ptrOut := tileir.NewTile(nil, tileir.NewPointer(tileir.Float32))

	tvA := &tileir.TensorViewType{Shape: []int64{m, k}, Strides: []int64{k, 1}, ElementType: inElem}
	pvA := &tileir.PartitionViewType{TileShape: []int64{m, k}, View: tvA}
	tvB := &tileir.TensorViewType{Shape: []int64{k, n}, Strides: []int64{n, 1}, ElementType: inElem}
	pvB := &tileir.PartitionViewType{TileShape: []int64{k, n}, View: tvB}
	tvSA := &tileir.TensorViewType{Shape: []int64{m, ks}, Strides: []int64{ks, 1}, ElementType: scaleElem}
	pvSA := &tileir.PartitionViewType{TileShape: []int64{m, ks}, View: tvSA}
	tvSB := &tileir.TensorViewType{Shape: []int64{ks, n}, Strides: []int64{n, 1}, ElementType: scaleElem}
	pvSB := &tileir.PartitionViewType{TileShape: []int64{ks, n}, View: tvSB}
	tvOut := &tileir.TensorViewType{Shape: []int64{m, n}, Strides: []int64{n, 1}, ElementType: tileir.Float32}
	pvOut := &tileir.PartitionViewType{TileShape: []int64{m, n}, View: tvOut}

	i32 := tileir.NewTile(nil, tileir.Int32)
	accTile := tileir.NewTile([]int64{m, n}, tileir.Float32)
	const weak = "{memory_ordering_semantics = weak}"

	fn := &tileir.Function{
		Name:  name,
		Entry: true,
		Params: []*tileir.Param{
			{Name: "%a", TypeVal: ptrA, Type: ptrA.String()},
			{Name: "%b", TypeVal: ptrB, Type: ptrB.String()},
			{Name: "%sa", TypeVal: ptrSA, Type: ptrSA.String()},
			{Name: "%sb", TypeVal: ptrSB, Type: ptrSB.String()},
			{Name: "%out", TypeVal: ptrOut, Type: ptrOut.String()},
		},
	}
	op := func(code string, typ tileir.Type, res, ops []string, attrs string) {
		var ts string
		if typ != nil {
			ts = typ.String()
		}
		fn.Operations = append(fn.Operations, &tileir.Operation{
			OpCode:     "cuda_tile." + code,
			TypeVal:    typ,
			Type:       ts,
			Results:    res,
			Operands:   ops,
			Attributes: attrs,
		})
	}
	op("make_token", tileir.Token, []string{"%t0"}, nil, "")
	op("constant", i32, []string{"%c0"}, nil, "{value = 0}")
	op("constant", accTile, []string{"%acc"}, nil, "{value = 0.0}")

	op("make_tensor_view", tvA, []string{"%tva"}, []string{"%a"}, "")
	op("make_partition_view", pvA, []string{"%pva"}, []string{"%tva"}, "")
	op("load_view_tko", tileir.NewFunction(nil, []tileir.Type{pvA.TileType(), tileir.Token}), []string{"%ta", "%t1"}, []string{"%pva", "%c0", "%c0", "%t0"}, weak)

	op("make_tensor_view", tvB, []string{"%tvb"}, []string{"%b"}, "")
	op("make_partition_view", pvB, []string{"%pvb"}, []string{"%tvb"}, "")
	op("load_view_tko", tileir.NewFunction(nil, []tileir.Type{pvB.TileType(), tileir.Token}), []string{"%tb", "%t2"}, []string{"%pvb", "%c0", "%c0", "%t1"}, weak)

	op("make_tensor_view", tvSA, []string{"%tvsa"}, []string{"%sa"}, "")
	op("make_partition_view", pvSA, []string{"%pvsa"}, []string{"%tvsa"}, "")
	op("load_view_tko", tileir.NewFunction(nil, []tileir.Type{pvSA.TileType(), tileir.Token}), []string{"%tsa", "%t3"}, []string{"%pvsa", "%c0", "%c0", "%t2"}, weak)

	op("make_tensor_view", tvSB, []string{"%tvsb"}, []string{"%sb"}, "")
	op("make_partition_view", pvSB, []string{"%pvsb"}, []string{"%tvsb"}, "")
	op("load_view_tko", tileir.NewFunction(nil, []tileir.Type{pvSB.TileType(), tileir.Token}), []string{"%tsb", "%t4"}, []string{"%pvsb", "%c0", "%c0", "%t3"}, weak)

	op("mmaf_scaled", accTile, []string{"%res"}, []string{"%ta", "%tb", "%acc", "%tsa", "%tsb"}, "")

	op("make_tensor_view", tvOut, []string{"%tvout"}, []string{"%out"}, "")
	op("make_partition_view", pvOut, []string{"%pvout"}, []string{"%tvout"}, "")
	op("store_view_tko", tileir.Token, []string{"%t5"}, []string{"%res", "%pvout", "%c0", "%c0", "%t4"}, weak)
	op("return", nil, nil, nil, "")
	return &tileir.Module{Name: name + "_mod", Producer: "lib/nvidia/x/tileir", Functions: []*tileir.Function{fn}}
}

func fp8ProbeSpecs() []fp8ProbeSpec {
	v132 := tileir.BytecodeVersion{Major: 13, Minor: 2}
	v133 := tileir.BytecodeVersion{Major: 13, Minor: 3}
	return []fp8ProbeSpec{
		{"e4m3_ftof", v132, func() *tileir.Module {
			return probeFToFModule("probe_e4m3", tileir.Float32, tileir.Float8E4M3, "nearest_even")
		}},
		{"e5m2_ftof", v132, func() *tileir.Module {
			return probeFToFModule("probe_e5m2", tileir.Float32, tileir.Float8E5M2, "nearest_even")
		}},
		{"e8m0_load_store", v132, func() *tileir.Module { return probePtrLoadStoreModule("probe_e8m0_ls", tileir.Float8E8M0) }},
		{"e8m0_ftof_zero", v132, func() *tileir.Module {
			return probeFToFModule("probe_e8m0_z", tileir.Float32, tileir.Float8E8M0, "zero")
		}},
		{"e8m0_ftof_posinf", v132, func() *tileir.Module {
			return probeFToFModule("probe_e8m0_pi", tileir.Float32, tileir.Float8E8M0, "positive_inf")
		}},
		{"f4_view_16x16", v132, func() *tileir.Module { return probeViewCopyModule("probe_f4_view", tileir.Float4E2M1, 16, 16) }},
		{"mmaf_scaled_e4m3_e8m0_v32", v133, func() *tileir.Module {
			return probeMmafScaledModule("probe_mmaf_e4m3_v32", tileir.Float8E4M3, tileir.Float8E8M0, 64, 64, 64, 2)
		}},
		{"mmaf_scaled_e5m2_e8m0_v32", v133, func() *tileir.Module {
			return probeMmafScaledModule("probe_mmaf_e5m2_v32", tileir.Float8E5M2, tileir.Float8E8M0, 64, 64, 64, 2)
		}},
		{"mmaf_scaled_f4_e4m3_v16", v133, func() *tileir.Module {
			return probeMmafScaledModule("probe_mmaf_f4_e4m3_v16", tileir.Float4E2M1, tileir.Float8E4M3, 64, 64, 64, 4)
		}},
		{"mmaf_scaled_f4_e8m0_v16", v133, func() *tileir.Module {
			return probeMmafScaledModule("probe_mmaf_f4_e8m0_v16", tileir.Float4E2M1, tileir.Float8E8M0, 64, 64, 64, 4)
		}},
		{"mmaf_scaled_f4_e8m0_v32", v133, func() *tileir.Module {
			return probeMmafScaledModule("probe_mmaf_f4_e8m0_v32", tileir.Float4E2M1, tileir.Float8E8M0, 64, 64, 64, 2)
		}},
	}
}

func rewriteTypeElems(t tileir.Type, repl map[tileir.Type]tileir.Type) tileir.Type {
	if t == nil {
		return nil
	}
	if dst, ok := repl[t]; ok {
		return dst
	}
	switch v := t.(type) {
	case *tileir.PointerType:
		np := *v
		np.Pointee = rewriteTypeElems(v.Pointee, repl)
		return &np
	case *tileir.TileType:
		nt := *v
		nt.ElementType = rewriteTypeElems(v.ElementType, repl)
		return &nt
	case *tileir.TensorViewType:
		nv := *v
		nv.ElementType = rewriteTypeElems(v.ElementType, repl)
		return &nv
	case *tileir.PartitionViewType:
		np := *v
		if v.View != nil {
			np.View = rewriteTypeElems(v.View, repl).(*tileir.TensorViewType)
		}
		return &np
	case *tileir.StridedViewType:
		ns := *v
		if v.View != nil {
			ns.View = rewriteTypeElems(v.View, repl).(*tileir.TensorViewType)
		}
		return &ns
	case *tileir.GatherScatterViewType:
		ng := *v
		if v.View != nil {
			ng.View = rewriteTypeElems(v.View, repl).(*tileir.TensorViewType)
		}
		return &ng
	case *tileir.FunctionType:
		nf := &tileir.FunctionType{
			Inputs:  make([]tileir.Type, len(v.Inputs)),
			Results: make([]tileir.Type, len(v.Results)),
		}
		for i, p := range v.Inputs {
			nf.Inputs[i] = rewriteTypeElems(p, repl)
		}
		for i, r := range v.Results {
			nf.Results[i] = rewriteTypeElems(r, repl)
		}
		return nf
	default:
		return t
	}
}

func rawEncodeWithVersion(m *tileir.Module, encodeVer, rawVer tileir.BytecodeVersion) ([]byte, error) {
	bm, err := m.ToBytecodeVersion(encodeVer)
	if err != nil {
		return nil, err
	}
	bm.Version = rawVer
	return tileir.EncodeBytecode(bm)
}

func rawEncodeWithElemSubst(m *tileir.Module, ver tileir.BytecodeVersion, repl map[tileir.Type]tileir.Type) ([]byte, error) {
	bm, err := m.ToBytecodeVersion(ver)
	if err != nil {
		return nil, err
	}
	for i, t := range bm.Types {
		bm.Types[i] = rewriteTypeElems(t, repl)
	}
	for _, fn := range bm.Functions {
		fn.Signature = rewriteTypeElems(fn.Signature, repl)
	}
	return tileir.EncodeBytecode(bm)
}

type fp8RawProbeSpec struct {
	name     string
	ver      tileir.BytecodeVersion
	buildRaw func() ([]byte, error)
}

func fp8RawProbeSpecs() []fp8RawProbeSpec {
	v131 := tileir.BytecodeVersion{Major: 13, Minor: 1}
	v132 := tileir.BytecodeVersion{Major: 13, Minor: 2}
	v135 := tileir.BytecodeVersion{Major: 13, Minor: 5}
	return []fp8RawProbeSpec{
		// 3a: explicit bc=13.2 ftof -> f8E8M0FNU probes.
		{"raw_13_2_e8m0_ftof_zero", v132, func() ([]byte, error) {
			return probeFToFModule("probe_raw_e8m0_z", tileir.Float32, tileir.Float8E8M0, "zero").EncodeBytecodeVersion(v132)
		}},
		{"raw_13_2_e8m0_ftof_posinf", v132, func() ([]byte, error) {
			return probeFToFModule("probe_raw_e8m0_pi", tileir.Float32, tileir.Float8E8M0, "positive_inf").EncodeBytecodeVersion(v132)
		}},
		// 3b: header version 13.1 downgrades + f4_view at 13.2 (Types.td:68-69).
		{"raw_13_1_e4m3_ftof", v131, func() ([]byte, error) {
			return rawEncodeWithVersion(probeFToFModule("probe_raw131_e4m3", tileir.Float32, tileir.Float8E4M3, "nearest_even"), v132, v131)
		}},
		{"raw_13_1_e5m2_ftof", v131, func() ([]byte, error) {
			return rawEncodeWithVersion(probeFToFModule("probe_raw131_e5m2", tileir.Float32, tileir.Float8E5M2, "nearest_even"), v132, v131)
		}},
		{"raw_13_1_e8m0_load_store", v131, func() ([]byte, error) {
			return rawEncodeWithVersion(probePtrLoadStoreModule("probe_raw131_e8m0", tileir.Float8E8M0), v132, v131)
		}},
		{"raw_13_1_f4_view_16x16", v131, func() ([]byte, error) {
			return rawEncodeWithVersion(probeViewCopyModule("probe_raw131_f4", tileir.Float4E2M1, 16, 16), v132, v131)
		}},
		{"raw_13_2_f4_view_16x16", v132, func() ([]byte, error) {
			return probeViewCopyModule("probe_raw132_f4", tileir.Float4E2M1, 16, 16).EncodeBytecodeVersion(v132)
		}},
		// 3c: raw 13.5 modules bypassing Go's AST refusal checks.
		{"raw_13_5_mmaf_scaled_e4_e4_v32", v135, func() ([]byte, error) {
			base := probeMmafScaledModule("probe_raw_mmaf_e4_e4_v32", tileir.Float4E2M1, tileir.Float8E8M0, 64, 64, 64, 2)
			return rawEncodeWithElemSubst(base, v135, map[tileir.Type]tileir.Type{tileir.Float4E2M1: tileir.Float8E4M3, tileir.Float8E8M0: tileir.Float8E4M3})
		}},
		{"raw_13_5_mmaf_scaled_e5_e4_v32", v135, func() ([]byte, error) {
			base := probeMmafScaledModule("probe_raw_mmaf_e5_e4_v32", tileir.Float4E2M1, tileir.Float8E8M0, 64, 64, 64, 2)
			return rawEncodeWithElemSubst(base, v135, map[tileir.Type]tileir.Type{tileir.Float4E2M1: tileir.Float8E5M2, tileir.Float8E8M0: tileir.Float8E4M3})
		}},
		{"raw_13_5_mmaf_scaled_e4_e8m0_v16", v135, func() ([]byte, error) {
			base := probeMmafScaledModule("probe_raw_mmaf_e4_e8m0_v16", tileir.Float4E2M1, tileir.Float8E8M0, 64, 64, 64, 4)
			return rawEncodeWithElemSubst(base, v135, map[tileir.Type]tileir.Type{tileir.Float4E2M1: tileir.Float8E4M3})
		}},
		{"raw_13_5_mmaf_scaled_i8_e8m0_v32", v135, func() ([]byte, error) {
			base := probeMmafScaledModule("probe_raw_mmaf_i8_e8m0_v32", tileir.Float4E2M1, tileir.Float8E8M0, 64, 64, 64, 2)
			return rawEncodeWithElemSubst(base, v135, map[tileir.Type]tileir.Type{tileir.Float4E2M1: tileir.Int8})
		}},
		{"raw_13_5_f4_view_odd_nonunit_4x16_s1x3", v135, func() ([]byte, error) {
			base := probeViewCopyCustomModule("probe_raw_f4_s1x3", tileir.Int8, []int64{4, 16}, []int64{1, 3}, []int64{2, 4})
			return rawEncodeWithElemSubst(base, v135, map[tileir.Type]tileir.Type{tileir.Int8: tileir.Float4E2M1})
		}},
		{"raw_13_5_f4_view_odd_unit_16x3_s16x1", v135, func() ([]byte, error) {
			base := probeViewCopyCustomModule("probe_raw_f4_16x3", tileir.Int8, []int64{16, 3}, []int64{16, 1}, []int64{4, 2})
			return rawEncodeWithElemSubst(base, v135, map[tileir.Type]tileir.Type{tileir.Int8: tileir.Float4E2M1})
		}},
		{"raw_13_5_f4_view_odd_tile_2x1", v135, func() ([]byte, error) {
			base := probeViewCopyCustomModule("probe_raw_f4_2x1", tileir.Int8, []int64{8, 16}, []int64{16, 1}, []int64{2, 1})
			return rawEncodeWithElemSubst(base, v135, map[tileir.Type]tileir.Type{tileir.Int8: tileir.Float4E2M1})
		}},
	}
}

// TestFP8ProbeModulesEncode verifies on every host that the roundtrip, decode,
// and tileiras probe modules encode and decode cleanly before touching a GPU.
func TestFP8ProbeModulesEncode(t *testing.T) {
	for _, m := range []*tileir.Module{fp8RoundtripModule(false), fp8RoundtripModule(true), fp8Decode256Module()} {
		for _, v := range tileir.ASTBytecodeVersions() {
			bc, err := m.EncodeBytecodeVersion(v)
			if err != nil {
				t.Fatalf("%s at %s: encode: %v", m.Name, v, err)
			}
			bm, err := tileir.DecodeBytecodeBytes(bc)
			if err != nil || bm.Functions[0].BodyDecodeError != nil {
				t.Fatalf("%s at %s: decode: %v, %v", m.Name, v, err, bm.Functions[0].BodyDecodeError)
			}
		}
	}
	for _, spec := range fp8ProbeSpecs() {
		t.Run(spec.name, func(t *testing.T) {
			m := spec.buildMod()
			for _, v := range tileir.ASTBytecodeVersions() {
				if v.Major < spec.minVer.Major || (v.Major == spec.minVer.Major && v.Minor < spec.minVer.Minor) {
					continue
				}
				bc, err := m.EncodeBytecodeVersion(v)
				if err != nil {
					t.Fatalf("encode %s: %v", v, err)
				}
				bm, err := tileir.DecodeBytecodeBytes(bc)
				if err != nil || bm.Functions[0].BodyDecodeError != nil {
					t.Fatalf("decode %s: %v, %v", v, err, bm.Functions[0].BodyDecodeError)
				}
			}
		})
	}
	for _, spec := range fp8RawProbeSpecs() {
		t.Run("raw/"+spec.name, func(t *testing.T) {
			bc, err := spec.buildRaw()
			if err != nil {
				t.Fatalf("buildRaw: %v", err)
			}
			bm, err := tileir.DecodeBytecodeBytes(bc)
			if err != nil {
				t.Fatalf("DecodeBytecodeBytes: %v", err)
			}
			if bm.Version != spec.ver {
				t.Fatalf("version = %s, want %s", bm.Version, spec.ver)
			}
		})
	}
	v135 := tileir.BytecodeVersion{Major: 13, Minor: 5}
	for _, tc := range f4RuleMatrixCases() {
		t.Run("f4_matrix/"+tc.name, func(t *testing.T) {
			_, err := tc.buildF4Mod().EncodeBytecodeVersion(v135)
			if got := err == nil; got != tc.libAdmits13_5 {
				t.Fatalf("EncodeBytecodeVersion(13.5) admitted=%v (err=%v), want libAdmits13_5=%v", got, err, tc.libAdmits13_5)
			}
			bc, err := tc.buildBytes()
			if err != nil {
				t.Fatalf("buildBytes: %v", err)
			}
			if _, err := tileir.DecodeBytecodeBytes(bc); err != nil {
				t.Fatalf("DecodeBytecodeBytes: %v", err)
			}
		})
	}
}

func float32sDigest(vals []float32) string {
	h := sha256.New()
	var buf [4]byte
	for _, v := range vals {
		binary.LittleEndian.PutUint32(buf[:], math.Float32bits(v))
		h.Write(buf[:])
	}
	return fmt.Sprintf("%x", h.Sum(nil))
}

func TestFP8DeviceAndAssembler(t *testing.T) {
	owner, ordinal, err := admitFP8NativeGate(os.Getenv)
	if errors.Is(err, errFP8NativePending) {
		t.Skip(err.Error())
	}
	if err != nil {
		t.Fatal(err)
	}
	nvccPath, nvccVer := cudatest.NVCC(t)

	if err := driver.Load(""); err != nil {
		t.Fatalf("driver.Load: %v", err)
	}
	if err := cuda.Init(); err != nil {
		t.Fatalf("cuda.Init: %v", err)
	}
	drvVer, err := driver.DriverGetVersion()
	if err != nil {
		t.Fatalf("DriverGetVersion: %v", err)
	}
	dev, err := cuda.NewDevice(ordinal)
	if err != nil {
		t.Fatalf("cuda.NewDevice(%d): %v", ordinal, err)
	}
	t.Cleanup(func() {
		if err := dev.Close(); err != nil {
			t.Errorf("dev.Close: %v", err)
		}
	})
	devName, err := dev.Name()
	if err != nil {
		t.Fatalf("dev.Name: %v", err)
	}
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatalf("dev.ComputeCapability: %v", err)
	}
	target := fmt.Sprintf("sm_%d%d", major, minor)

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	asPath, asVer, err := tileir.Version(ctx)
	if err != nil {
		t.Fatalf("tileiras.Version: %v", err)
	}
	readable, err := tileir.BytecodeVersions(ctx)
	if err != nil {
		t.Fatalf("tileiras.BytecodeVersions: %v", err)
	}
	chosen, err := tileir.ChooseBytecodeVersion(readable)
	if err != nil {
		t.Fatalf("ChooseBytecodeVersion(%v): %v", readable, err)
	}
	t.Logf("provenance: git_commit=%s device=%d name=%q arch=%s driver=%d nvcc=%s (%s) tileiras=%s (%q) chosen_bc=%s lease_pid=%d",
		fp8NativeGitCommit, ordinal, devName, target, drvVer, nvccPath, nvccVer, asPath, asVer, chosen, owner.PID)

	stream, err := dev.NewStream()
	if err != nil {
		t.Fatalf("NewStream: %v", err)
	}
	t.Cleanup(func() {
		if err := stream.Close(); err != nil {
			t.Errorf("stream.Close: %v", err)
		}
	})

	assembleKernel := func(t *testing.T, mod *tileir.Module, entry string) (*cuda.Module, *cuda.Kernel) {
		t.Helper()
		bc, err := mod.EncodeBytecodeVersion(chosen)
		if err != nil {
			t.Fatalf("encode %s: %v", entry, err)
		}
		res, err := tileir.Assemble(ctx, bc, tileir.WithGPUName(target))
		if err != nil {
			t.Fatalf("STOP: assembler %s (%s) refused 8-bit module %s: %v", asPath, asVer, entry, err)
		}
		info, err := kernel.ParseCUBIN(res.CUBIN)
		if err != nil {
			t.Fatalf("ParseCUBIN(%s): %v", entry, err)
		}
		if info.Arch != target || !slices.Contains(info.Symbols, entry) {
			t.Fatalf("CUBIN(%s): arch=%q symbols=%v, want arch=%q entry=%q", entry, info.Arch, info.Symbols, target, entry)
		}
		cmod, err := cuda.LoadModule(dev, res.CUBIN)
		if err != nil {
			t.Fatalf("LoadModule(%s): %v", entry, err)
		}
		t.Cleanup(func() {
			if err := cmod.Close(); err != nil {
				t.Errorf("cmod.Close(%s): %v", entry, err)
			}
		})
		fn, err := cmod.Function(entry)
		if err != nil {
			t.Fatalf("Function(%s): %v", entry, err)
		}
		return cmod, fn
	}

	t.Run("e4m3_roundtrip_on_device", func(t *testing.T) {
		_, fnOK := assembleKernel(t, fp8RoundtripModule(false), "fp8_roundtrip")
		_, fnMut := assembleKernel(t, fp8RoundtripModule(true), "fp8_roundtrip")
		_, fn256 := assembleKernel(t, fp8Decode256Module(), "fp8_decode256")

		type probeVal struct {
			label string
			bits  uint32
		}
		probes := []probeVal{
			{"pos_zero", 0x00000000},
			{"neg_zero", 0x80000000},
			{"min_subnormal", math.Float32bits(float32(math.Ldexp(1, -9)))},
			{"half_below_sub", math.Float32bits(float32(math.Ldexp(1, -10)))},
			{"above_half_sub", math.Float32bits(float32(math.Ldexp(1, -10) + math.Ldexp(1, -12)))},
			{"one", math.Float32bits(1.0)},
			{"neg_one", math.Float32bits(-1.0)},
			{"1.5", math.Float32bits(1.5)},
			{"240", math.Float32bits(240)},
			{"256", math.Float32bits(256)},
			{"320", math.Float32bits(320)},
			{"416", math.Float32bits(416)},
			{"448_max_finite", math.Float32bits(448)},
			{"neg_448_min_finite", math.Float32bits(-448)},
			{"448.01", math.Float32bits(448.01)},
			{"464_half_to_480", math.Float32bits(464)},
			{"464_minus_eps", math.Float32bits(463.99)},
			{"464_plus_eps", math.Float32bits(464.01)},
			{"480", math.Float32bits(480)},
			{"512", math.Float32bits(512)},
			{"1024", math.Float32bits(1024)},
			{"neg_464", math.Float32bits(-464)},
			{"neg_480", math.Float32bits(-480)},
			{"neg_512", math.Float32bits(-512)},
			{"max_f32", math.Float32bits(math.MaxFloat32)},
			{"neg_max_f32", math.Float32bits(-math.MaxFloat32)},
			{"pos_inf", 0x7f800000},
			{"neg_inf", 0xff800000},
			{"pos_qnan_canon", 0x7fc00000},
			{"neg_qnan_canon", 0xffc00000},
			{"pos_qnan_payload", 0x7fc00001},
			{"neg_qnan_payload", 0xffc00001},
			{"pos_snan_low", 0x7f800001},
			{"neg_snan_low", 0xff800001},
			{"pos_snan_mid", 0x7fa00000},
			{"neg_snan_mid", 0xffa00000},
		}
		const n = 64
		in32 := make([]float32, n)
		for i, p := range probes {
			in32[i] = math.Float32frombits(p.bits)
		}
		for i := len(probes); i < n; i++ {
			in32[i] = float32(i - len(probes) + 1)
		}

		dIn, err := cuda.Alloc[float32](dev, n)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = dIn.Close() })
		dOut8, err := cuda.Alloc[uint8](dev, n)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = dOut8.Close() })
		dOut32, err := cuda.Alloc[float32](dev, n)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = dOut32.Close() })

		if err := dev.WithContext(func() error { return dIn.CopyFromHost(in32) }); err != nil {
			t.Fatal(err)
		}
		runRT := func(fn *cuda.Kernel) ([]uint8, []float32) {
			poison8 := make([]uint8, n)
			for i := range poison8 {
				poison8[i] = 0xaa
			}
			poison32 := make([]float32, n)
			for i := range poison32 {
				poison32[i] = math.Float32frombits(0x7fc0beef)
			}
			if err := dev.WithContext(func() error {
				if err := dOut8.CopyFromHost(poison8); err != nil {
					return err
				}
				return dOut32.CopyFromHost(poison32)
			}); err != nil {
				t.Fatal(err)
			}
			if err := cuda.OwnedKernel(fn).Grid(1, 1, 1).Block(1, 1, 1).On(stream).Launch(dIn, dOut8, dOut32); err != nil {
				t.Fatalf("launch: %v", err)
			}
			syncCtx, stopSync := context.WithTimeout(ctx, 15*time.Second)
			err := stream.Synchronize(syncCtx)
			stopSync()
			if err != nil {
				t.Fatalf("synchronize: %v", err)
			}
			out8 := make([]uint8, n)
			out32 := make([]float32, n)
			if err := dev.WithContext(func() error {
				if err := dOut8.CopyToHost(out8); err != nil {
					return err
				}
				return dOut32.CopyToHost(out32)
			}); err != nil {
				t.Fatal(err)
			}
			return out8, out32
		}

		out8, out32 := runRT(fnOK)
		mut8, mut32 := runRT(fnMut)
		// Verify liveness: negating before E4M3 flips index of "one" (1.0 -> -1.0).
		if err := cudatest.Assert(
			cudatest.Planted{
				Site: "fp8_roundtrip negf before ftof",
				Reported: func() int {
					if out32[5] != mut32[5] {
						return 1
					}
					return 0
				}(),
				Ran: true,
			},
			cudatest.Adjacent{
				Site: "fp8_roundtrip normal pos_zero",
				Reported: func() int {
					if out8[0] != 0x00 {
						return 1
					}
					return 0
				}(),
				Ran: true,
			},
			cudatest.Executed{
				Site:      "fp8_roundtrip negf patch",
				Predicted: float32sDigest([]float32{-1.0}),
				Why:       "inserting negf before ftof negates input 1.0 (probe[5]) to -1.0 (0xb8 -> -1.0)",
				Unpatched: float32sDigest([]float32{out32[5]}),
				Patched:   float32sDigest([]float32{mut32[5]}),
				Ran:       true,
			},
		); err != nil {
			t.Fatalf("cudaliveness.Assert: %v (mut8[5]=0x%02x mut32[5]=%v)", err, mut8[5], mut32[5])
		}

		var satDiffs int
		for i, p := range probes {
			want8 := cuda.E4M3bits(in32[i])
			want32 := cuda.E4M3frombits(out8[i])
			same32 := math.Float32bits(out32[i]) == math.Float32bits(want32) || (math.IsNaN(float64(out32[i])) && math.IsNaN(float64(want32)))
			diffMark := ""
			if out8[i] != want8 {
				satDiffs++
				diffMark = fmt.Sprintf(" [diff_vs_cuda: want8=0x%02x]", want8)
			}
			t.Logf("PROBE[%02d] %-18s in32=0x%08x (%g) -> dev_e4m3=0x%02x -> dev_out32=0x%08x (%g) decode_match=%v%s",
				i, p.label, p.bits, in32[i], out8[i], math.Float32bits(out32[i]), out32[i], same32, diffMark)
			if math.IsNaN(float64(in32[i])) {
				if out8[i] != 0x7f {
					t.Errorf("PROBE[%02d] %s: dev_e4m3=0x%02x, want canonical 0x7f", i, p.label, out8[i])
				}
				if !math.IsNaN(float64(out32[i])) || math.Signbit(float64(out32[i])) {
					t.Errorf("PROBE[%02d] %s: dev_out32=0x%08x (%v), want positive NaN", i, p.label, math.Float32bits(out32[i]), out32[i])
				}
			} else {
				if out8[i] != want8 {
					t.Errorf("PROBE[%02d] %s: dev_e4m3=0x%02x, want 0x%02x", i, p.label, out8[i], want8)
				}
				if math.Float32bits(out32[i]) != math.Float32bits(want32) {
					t.Errorf("PROBE[%02d] %s: dev_out32=0x%08x (%g), want 0x%08x (%g)", i, p.label, math.Float32bits(out32[i]), out32[i], math.Float32bits(want32), want32)
				}
			}
		}
		t.Logf("roundtrip summary: probes=%d cuda_diffs=%d", len(probes), satDiffs)
		if satDiffs != 0 {
			t.Errorf("cuda_diffs=%d, want 0 (cuda.E4M3bits matches GB10 across all probes)", satDiffs)
		}

		// Exhaustive 256-code decode check on device.
		dAll8, err := cuda.Alloc[uint8](dev, 256)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = dAll8.Close() })
		dAll32, err := cuda.Alloc[float32](dev, 256)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = dAll32.Close() })
		allCodes := make([]uint8, 256)
		for i := range allCodes {
			allCodes[i] = uint8(i)
		}
		if err := dev.WithContext(func() error { return dAll8.CopyFromHost(allCodes) }); err != nil {
			t.Fatal(err)
		}
		if err := cuda.OwnedKernel(fn256).Grid(1, 1, 1).Block(1, 1, 1).On(stream).Launch(dAll8, dAll32); err != nil {
			t.Fatalf("launch decode256: %v", err)
		}
		syncCtx, stopSync := context.WithTimeout(ctx, 15*time.Second)
		err = stream.Synchronize(syncCtx)
		stopSync()
		if err != nil {
			t.Fatalf("sync decode256: %v", err)
		}
		devDec := make([]float32, 256)
		if err := dev.WithContext(func() error { return dAll32.CopyToHost(devDec) }); err != nil {
			t.Fatal(err)
		}
		exactMatches := 0
		for b := range 256 {
			want := cuda.E4M3frombits(uint8(b))
			gotBits := math.Float32bits(devDec[b])
			wantBits := math.Float32bits(want)
			if gotBits == wantBits {
				exactMatches++
			}
			if (b >= 0x78 && b <= 0x7f) || (b >= 0xf8 && b <= 0xff) || gotBits != wantBits {
				t.Logf("DECODE256 code=0x%02x dev_f32=0x%08x (%g) cuda=0x%08x (%g) exact=%v",
					b, gotBits, devDec[b], wantBits, want, gotBits == wantBits)
			}
			if b == 0x7f || b == 0xff {
				if !math.IsNaN(float64(devDec[b])) || math.Signbit(float64(devDec[b])) {
					t.Errorf("DECODE256 code=0x%02x: dev_f32=0x%08x (%v), want positive NaN", b, gotBits, devDec[b])
				}
			} else if gotBits != wantBits {
				t.Errorf("DECODE256 code=0x%02x: dev_f32=0x%08x (%g), want 0x%08x (%g)", b, gotBits, devDec[b], wantBits, want)
			}
		}
		t.Logf("DECODE256 summary: exact_bit_matches=%d/256", exactMatches)
		if exactMatches != 254 {
			t.Errorf("DECODE256 exact_bit_matches=%d, want 254 (all non-NaN codes exact)", exactMatches)
		}
	})

	t.Run("tileiras_matrix", func(t *testing.T) {
		tools, err := filepath.Glob("/usr/local/cuda-*/bin/tileiras")
		if err != nil {
			t.Fatal(err)
		}
		sort.Strings(tools)
		if len(tools) == 0 {
			tools = []string{asPath}
		}
		for _, tool := range tools {
			t.Run(filepath.Base(filepath.Dir(filepath.Dir(tool))), func(t *testing.T) {
				_, tver, verr := tileir.Version(ctx, tileir.WithPath(tool))
				treadable, rerr := tileir.BytecodeVersions(ctx, tileir.WithPath(tool))
				t.Logf("tool=%s version=%q ver_err=%v readable=%v read_err=%v", tool, tver, verr, treadable, rerr)
				for _, spec := range fp8ProbeSpecs() {
					m := spec.buildMod()
					// Choose highest common version readable by this tool, or tool/spec version if --list-versions fails.
					encVer := spec.minVer
					if rerr == nil {
						if chosenVer, cerr := tileir.ChooseBytecodeVersion(treadable); cerr == nil {
							if !strings.HasPrefix(spec.name, "mmaf_scaled") || chosenVer.Minor >= 3 {
								encVer = chosenVer
							}
						}
					} else if strings.Contains(tver, "release 13.2") && !strings.HasPrefix(spec.name, "mmaf_scaled") {
						encVer = tileir.BytecodeVersion{Major: 13, Minor: 2}
					}
					bc, eerr := m.EncodeBytecodeVersion(encVer)
					if eerr != nil {
						t.Logf("MATRIX tool=%s ver=%q probe=%-26s bc=%s status=ENCODE_REFUSED err=%q",
							tool, tver, spec.name, encVer, eerr.Error())
						continue
					}
					res, aerr := tileir.Assemble(ctx, bc, tileir.WithGPUName("sm_121"), tileir.WithPath(tool))
					if aerr != nil {
						t.Logf("MATRIX tool=%s ver=%q probe=%-26s bc=%s status=REFUSED err=%q",
							tool, tver, spec.name, encVer, strings.TrimSpace(aerr.Error()))
						continue
					}
					t.Logf("MATRIX tool=%s ver=%q probe=%-26s bc=%s status=ACCEPTED cubin_bytes=%d",
						tool, tver, spec.name, encVer, len(res.CUBIN))
				}

				for _, rspec := range fp8RawProbeSpecs() {
					is131 := strings.Contains(tver, "release 13.1")
					is132 := strings.Contains(tver, "release 13.2")
					is133 := strings.Contains(tver, "release 13.3")
					is134 := strings.Contains(tver, "release 13.4")
					is135 := strings.Contains(tver, "release 13.5")
					if strings.HasPrefix(rspec.name, "raw_13_5_") && !is135 {
						continue
					}
					bc, berr := rspec.buildRaw()
					if berr != nil {
						t.Errorf("RAW tool=%s ver=%q probe=%s buildRaw error: %v", tool, tver, rspec.name, berr)
						continue
					}
					gpuName := "sm_121"
					if is131 {
						gpuName = "sm_100"
					}
					res, aerr := tileir.Assemble(ctx, bc, tileir.WithGPUName(gpuName), tileir.WithPath(tool))
					status := "ACCEPTED"
					var detail string
					if aerr != nil {
						status, detail = "REFUSED", fmt.Sprintf("err=%q", strings.TrimSpace(aerr.Error()))
					} else {
						detail = fmt.Sprintf("cubin_bytes=%d", len(res.CUBIN))
					}
					t.Logf("RAW_MATRIX tool=%s ver=%q gpu=%s probe=%-36s bc=%s status=%s %s",
						tool, tver, gpuName, rspec.name, rspec.ver, status, detail)

					switch rspec.name {
					case "raw_13_2_e8m0_ftof_zero", "raw_13_2_e8m0_ftof_posinf":
						if (is131 || is132) && aerr == nil {
							t.Errorf("%s on %s unexpectedly accepted", rspec.name, tver)
						}
						if (is133 || is134 || is135) && aerr != nil {
							t.Errorf("%s on %s unexpectedly refused: %v", rspec.name, tver, aerr)
						}
					case "raw_13_1_e4m3_ftof", "raw_13_1_e5m2_ftof":
						if aerr != nil {
							t.Errorf("%s on %s unexpectedly refused: %v", rspec.name, tver, aerr)
						}
					case "raw_13_1_e8m0_load_store", "raw_13_1_f4_view_16x16", "raw_13_2_f4_view_16x16":
						if (is131 || is133 || is134 || is135) && aerr == nil {
							t.Errorf("%s on %s unexpectedly accepted", rspec.name, tver)
						}
						if is132 && aerr != nil {
							t.Errorf("%s on %s unexpectedly refused: %v", rspec.name, tver, aerr)
						}
					case "raw_13_5_mmaf_scaled_e4_e4_v32", "raw_13_5_mmaf_scaled_e5_e4_v32",
						"raw_13_5_mmaf_scaled_e4_e8m0_v16", "raw_13_5_mmaf_scaled_i8_e8m0_v32",
						"raw_13_5_f4_view_odd_nonunit_4x16_s1x3":
						if aerr == nil {
							t.Errorf("%s on %s unexpectedly accepted", rspec.name, tver)
						}
					case "raw_13_5_f4_view_odd_unit_16x3_s16x1", "raw_13_5_f4_view_odd_tile_2x1":
						if aerr == nil {
							t.Logf("NOTE: %s accepted by tileiras %s (Types.cpp:608,807 at cuda-tile v13.5.0)", rspec.name, tver)
						}
					}
				}
			})
		}
	})
}

func buildF4DynamicDim1ViewModule(name string, elem tileir.Type) *tileir.Module {
	ptr := tileir.NewTile(nil, tileir.NewPointer(elem))
	i64 := tileir.NewTile(nil, tileir.Int64)
	i32 := tileir.NewTile(nil, tileir.Int32)
	tv := &tileir.TensorViewType{
		Shape:       []int64{16, tileir.DynamicDim},
		Strides:     []int64{16, tileir.DynamicDim},
		ElementType: elem,
	}
	pv := &tileir.PartitionViewType{TileShape: []int64{2, 2}, View: tv}
	const weak = "{memory_ordering_semantics = weak}"
	fn := &tileir.Function{
		Name:  name,
		Entry: true,
		Params: []*tileir.Param{
			{Name: "%in", TypeVal: ptr, Type: ptr.String()},
			{Name: "%out", TypeVal: ptr, Type: ptr.String()},
			{Name: "%n", TypeVal: i64, Type: i64.String()},
			{Name: "%s", TypeVal: i64, Type: i64.String()},
		},
	}
	op := func(code string, typ tileir.Type, res, ops []string, attrs string) {
		var ts string
		if typ != nil {
			ts = typ.String()
		}
		fn.Operations = append(fn.Operations, &tileir.Operation{
			OpCode:     "cuda_tile." + code,
			TypeVal:    typ,
			Type:       ts,
			Results:    res,
			Operands:   ops,
			Attributes: attrs,
		})
	}
	op("make_token", tileir.Token, []string{"%t0"}, nil, "")
	op("constant", i32, []string{"%c0"}, nil, "{value = 0}")
	op("make_tensor_view", tv, []string{"%tvin"}, []string{"%in", "%n", "%s"}, "")
	op("make_partition_view", pv, []string{"%pvin"}, []string{"%tvin"}, "")
	op("make_tensor_view", tv, []string{"%tvout"}, []string{"%out", "%n", "%s"}, "")
	op("make_partition_view", pv, []string{"%pvout"}, []string{"%tvout"}, "")
	op("load_view_tko", tileir.NewFunction(nil, []tileir.Type{pv.TileType(), tileir.Token}), []string{"%tile", "%t1"}, []string{"%pvin", "%c0", "%c0", "%t0"}, weak)
	op("store_view_tko", tileir.Token, []string{"%t2"}, []string{"%tile", "%pvout", "%c0", "%c0", "%t1"}, weak)
	op("return", nil, nil, nil, "")
	return &tileir.Module{Name: name + "_mod", Producer: "lib/nvidia/x/tileir", Functions: []*tileir.Function{fn}}
}

func buildF4OddViewPadZeroModule(name string, inShape, inStrides, outStrides []int64, idx0, idx1 int) *tileir.Module {
	ptr := tileir.NewTile(nil, tileir.NewPointer(tileir.Float4E2M1))
	i32 := tileir.NewTile(nil, tileir.Int32)
	tvIn := &tileir.TensorViewType{Shape: slices.Clone(inShape), Strides: slices.Clone(inStrides), ElementType: tileir.Float4E2M1}
	pvIn := &tileir.PartitionViewType{TileShape: []int64{2, 2}, Padding: tileir.PadZero, View: tvIn}
	tvOut := &tileir.TensorViewType{Shape: []int64{2, 2}, Strides: slices.Clone(outStrides), ElementType: tileir.Float4E2M1}
	pvOut := &tileir.PartitionViewType{TileShape: []int64{2, 2}, View: tvOut}
	const weak = "{memory_ordering_semantics = weak}"
	fn := &tileir.Function{
		Name:  name,
		Entry: true,
		Params: []*tileir.Param{
			{Name: "%in", TypeVal: ptr, Type: ptr.String()},
			{Name: "%out", TypeVal: ptr, Type: ptr.String()},
		},
	}
	op := func(code string, typ tileir.Type, res, ops []string, attrs string) {
		var ts string
		if typ != nil {
			ts = typ.String()
		}
		fn.Operations = append(fn.Operations, &tileir.Operation{
			OpCode:     "cuda_tile." + code,
			TypeVal:    typ,
			Type:       ts,
			Results:    res,
			Operands:   ops,
			Attributes: attrs,
		})
	}
	op("make_token", tileir.Token, []string{"%t0"}, nil, "")
	op("constant", i32, []string{"%i0"}, nil, fmt.Sprintf("{value = %d}", idx0))
	op("constant", i32, []string{"%i1"}, nil, fmt.Sprintf("{value = %d}", idx1))
	op("constant", i32, []string{"%z0"}, nil, "{value = 0}")
	op("make_tensor_view", tvIn, []string{"%tvin"}, []string{"%in"}, "")
	op("make_partition_view", pvIn, []string{"%pvin"}, []string{"%tvin"}, "")
	op("make_tensor_view", tvOut, []string{"%tvout"}, []string{"%out"}, "")
	op("make_partition_view", pvOut, []string{"%pvout"}, []string{"%tvout"}, "")
	op("load_view_tko", tileir.NewFunction(nil, []tileir.Type{pvIn.TileType(), tileir.Token}), []string{"%tile", "%t1"}, []string{"%pvin", "%i0", "%i1", "%t0"}, weak)
	op("store_view_tko", tileir.Token, []string{"%t2"}, []string{"%tile", "%pvout", "%z0", "%z0", "%t1"}, weak)
	op("return", nil, nil, nil, "")
	return &tileir.Module{Name: name + "_mod", Producer: "lib/nvidia/x/tileir", Functions: []*tileir.Function{fn}}
}

type f4RuleMatrixCase struct {
	name          string
	libAdmits13_5 bool
	buildF4Mod    func() *tileir.Module
	buildBytes    func() ([]byte, error)
}

func f4RuleMatrixCases() []f4RuleMatrixCase {
	v133 := tileir.BytecodeVersion{Major: 13, Minor: 3}
	substF4 := map[tileir.Type]tileir.Type{tileir.Int8: tileir.Float4E2M1}
	return []f4RuleMatrixCase{
		{
			name:          "1_valid_even_16x16_s16x1_t2x2",
			libAdmits13_5: true,
			buildF4Mod: func() *tileir.Module {
				return probeViewCopyCustomModule("f4_16x16_s16x1", tileir.Float4E2M1, []int64{16, 16}, []int64{16, 1}, []int64{2, 2})
			},
			buildBytes: func() ([]byte, error) {
				return probeViewCopyCustomModule("f4_16x16_s16x1", tileir.Float4E2M1, []int64{16, 16}, []int64{16, 1}, []int64{2, 2}).EncodeBytecodeVersion(v133)
			},
		},
		{
			name:          "2a_odd_view_16x3_s16x1_t2x2",
			libAdmits13_5: true,
			buildF4Mod: func() *tileir.Module {
				return probeViewCopyCustomModule("f4_16x3_s16x1", tileir.Float4E2M1, []int64{16, 3}, []int64{16, 1}, []int64{2, 2})
			},
			buildBytes: func() ([]byte, error) {
				return rawEncodeWithElemSubst(probeViewCopyCustomModule("f4_16x3_s16x1", tileir.Int8, []int64{16, 3}, []int64{16, 1}, []int64{2, 2}), v133, substF4)
			},
		},
		{
			name:          "2b_odd_view_3x16_s1x16_t2x2",
			libAdmits13_5: true,
			buildF4Mod: func() *tileir.Module {
				return probeViewCopyCustomModule("f4_3x16_s1x16", tileir.Float4E2M1, []int64{3, 16}, []int64{1, 16}, []int64{2, 2})
			},
			buildBytes: func() ([]byte, error) {
				return rawEncodeWithElemSubst(probeViewCopyCustomModule("f4_3x16_s1x16", tileir.Int8, []int64{3, 16}, []int64{1, 16}, []int64{2, 2}), v133, substF4)
			},
		},
		{
			name:          "3a_multi_unit_16x16_s1x1_t2x2",
			libAdmits13_5: false,
			buildF4Mod: func() *tileir.Module {
				return probeViewCopyCustomModule("f4_16x16_s1x1", tileir.Float4E2M1, []int64{16, 16}, []int64{1, 1}, []int64{2, 2})
			},
			buildBytes: func() ([]byte, error) {
				return rawEncodeWithElemSubst(probeViewCopyCustomModule("f4_16x16_s1x1", tileir.Int8, []int64{16, 16}, []int64{1, 1}, []int64{2, 2}), v133, substF4)
			},
		},
		{
			name:          "3b_multi_unit_degen_1x16_s1x1_t2x2",
			libAdmits13_5: false,
			buildF4Mod: func() *tileir.Module {
				return probeViewCopyCustomModule("f4_1x16_s1x1", tileir.Float4E2M1, []int64{1, 16}, []int64{1, 1}, []int64{2, 2})
			},
			buildBytes: func() ([]byte, error) {
				return rawEncodeWithElemSubst(probeViewCopyCustomModule("f4_1x16_s1x1", tileir.Int8, []int64{1, 16}, []int64{1, 1}, []int64{2, 2}), v133, substF4)
			},
		},
		{
			name:          "4a_zero_unit_16x16_s32x2_t2x2",
			libAdmits13_5: false,
			buildF4Mod: func() *tileir.Module {
				return probeViewCopyCustomModule("f4_16x16_s32x2", tileir.Float4E2M1, []int64{16, 16}, []int64{32, 2}, []int64{2, 2})
			},
			buildBytes: func() ([]byte, error) {
				return rawEncodeWithElemSubst(probeViewCopyCustomModule("f4_16x16_s32x2", tileir.Int8, []int64{16, 16}, []int64{32, 2}, []int64{2, 2}), v133, substF4)
			},
		},
		{
			name:          "4b_zero_unit_dyn_16xdyn_s16xdyn_t2x2",
			libAdmits13_5: false,
			buildF4Mod: func() *tileir.Module {
				return buildF4DynamicDim1ViewModule("f4_16xdyn_s16xdyn", tileir.Float4E2M1)
			},
			buildBytes: func() ([]byte, error) {
				return rawEncodeWithElemSubst(buildF4DynamicDim1ViewModule("f4_16xdyn_s16xdyn", tileir.Int8), v133, substF4)
			},
		},
		{
			name:          "5_odd_nonunit_4x16_s3x1_t2x2",
			libAdmits13_5: false,
			buildF4Mod: func() *tileir.Module {
				return probeViewCopyCustomModule("f4_4x16_s3x1", tileir.Float4E2M1, []int64{4, 16}, []int64{3, 1}, []int64{2, 2})
			},
			buildBytes: func() ([]byte, error) {
				return rawEncodeWithElemSubst(probeViewCopyCustomModule("f4_4x16_s3x1", tileir.Int8, []int64{4, 16}, []int64{3, 1}, []int64{2, 2}), v133, substF4)
			},
		},
		{
			name:          "6_odd_tile_16x16_s16x1_t2x1",
			libAdmits13_5: false,
			buildF4Mod: func() *tileir.Module {
				return probeViewCopyCustomModule("f4_16x16_s16x1_t2x1", tileir.Float4E2M1, []int64{16, 16}, []int64{16, 1}, []int64{2, 1})
			},
			buildBytes: func() ([]byte, error) {
				return rawEncodeWithElemSubst(probeViewCopyCustomModule("f4_16x16_s16x1_t2x1", tileir.Int8, []int64{16, 16}, []int64{16, 1}, []int64{2, 1}), v133, substF4)
			},
		},
	}
}

// TestF4ViewRulesTileirasAndDevice probes every cuda-tile v13.5.0 f4E2M1FN view
// packing rule case (Types.td:619-635, 868-874 at cuda-tile v13.5.0) against
// tileiras 13.3, 13.4, and 13.5 at bytecode 13.3, and executes odd-extent
// packing-dimension views (16x3 and 3x16) with PadZero on GB10.
func TestF4ViewRulesTileirasAndDevice(t *testing.T) {
	owner, ordinal, err := admitFP8NativeGate(os.Getenv)
	if errors.Is(err, cuda.ErrHardwarePending) {
		t.Skip(err.Error())
	}
	if err != nil {
		t.Fatal(err)
	}
	nvccPath, nvccVer := cudatest.NVCC(t)

	if err := driver.Load(""); err != nil {
		t.Fatalf("driver.Load: %v", err)
	}
	if err := cuda.Init(); err != nil {
		t.Fatalf("cuda.Init: %v", err)
	}
	drvVer, err := driver.DriverGetVersion()
	if err != nil {
		t.Fatalf("DriverGetVersion: %v", err)
	}
	dev, err := cuda.NewDevice(ordinal)
	if err != nil {
		t.Fatalf("cuda.NewDevice(%d): %v", ordinal, err)
	}
	t.Cleanup(func() {
		if err := dev.Close(); err != nil {
			t.Errorf("dev.Close: %v", err)
		}
	})
	devName, err := dev.Name()
	if err != nil {
		t.Fatalf("dev.Name: %v", err)
	}
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatalf("dev.ComputeCapability: %v", err)
	}
	target := fmt.Sprintf("sm_%d%d", major, minor)

	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
	defer cancel()
	asPath, asVer, err := tileir.Version(ctx)
	if err != nil {
		t.Fatalf("tileiras.Version: %v", err)
	}
	t.Logf("provenance: git_commit=%s device=%d name=%q arch=%s driver=%d nvcc=%s (%s) tileiras=%s (%q) lease_pid=%d",
		fp8NativeGitCommit, ordinal, devName, target, drvVer, nvccPath, nvccVer, asPath, asVer, owner.PID)

	v133 := tileir.BytecodeVersion{Major: 13, Minor: 3}
	v134 := tileir.BytecodeVersion{Major: 13, Minor: 4}
	v135 := tileir.BytecodeVersion{Major: 13, Minor: 5}

	for _, oddSpec := range []struct {
		name           string
		shape, strides []int64
	}{
		{"f4_16x3_s16x1", []int64{16, 3}, []int64{16, 1}},
		{"f4_3x16_s1x16", []int64{3, 16}, []int64{1, 16}},
	} {
		mod := probeViewCopyCustomModule(oddSpec.name, tileir.Float4E2M1, oddSpec.shape, oddSpec.strides, []int64{2, 2})
		for _, oldVer := range []tileir.BytecodeVersion{v133, v134} {
			if err := mod.CheckTarget(tileir.Target{Version: oldVer, Arch: target}); !errors.Is(err, tileir.ErrTarget) {
				t.Fatalf("%s CheckTarget(%s): got %v, want ErrTarget", oddSpec.name, oldVer, err)
			}
			if _, err := mod.EncodeBytecodeVersion(oldVer); !errors.Is(err, tileir.ErrUnsupportedASTEncoding) {
				t.Fatalf("%s EncodeBytecodeVersion(%s): got %v, want ErrUnsupportedASTEncoding", oddSpec.name, oldVer, err)
			}
		}
		if err := mod.CheckTarget(tileir.Target{Version: v135, Arch: target}); err != nil {
			t.Fatalf("%s CheckTarget(13.5): %v", oddSpec.name, err)
		}
		bc135, err := mod.EncodeBytecodeVersion(v135)
		if err != nil {
			t.Fatalf("%s EncodeBytecodeVersion(13.5): %v", oddSpec.name, err)
		}
		if _, err := tileir.Assemble(ctx, bc135, tileir.WithGPUName(target)); err != nil {
			t.Fatalf("%s Assemble(bc=13.5): %v", oddSpec.name, err)
		}
	}

	cases := f4RuleMatrixCases()
	for _, tc := range cases {
		_, err := tc.buildF4Mod().EncodeBytecodeVersion(v135)
		if got := err == nil; got != tc.libAdmits13_5 {
			t.Fatalf("%s EncodeBytecodeVersion(13.5) admitted=%v (err=%v), want libAdmits13_5=%v", tc.name, got, err, tc.libAdmits13_5)
		}
	}

	tools, err := filepath.Glob("/usr/local/cuda-13.[345]/bin/tileiras")
	if err != nil {
		t.Fatal(err)
	}
	sort.Strings(tools)
	if len(tools) == 0 {
		tools = []string{asPath}
	}
	for _, tool := range tools {
		_, tver, verr := tileir.Version(ctx, tileir.WithPath(tool))
		if verr != nil {
			t.Fatalf("tileiras.Version(%s): %v", tool, verr)
		}
		is135 := strings.Contains(tver, "release 13.5")
		for _, tc := range cases {
			bc, berr := tc.buildBytes()
			if berr != nil {
				t.Fatalf("%s buildBytes: %v", tc.name, berr)
			}
			res, aerr := tileir.Assemble(ctx, bc, tileir.WithGPUName(target), tileir.WithPath(tool))
			status := "ACCEPTED"
			detail := ""
			if aerr != nil {
				status = "REFUSED"
				detail = fmt.Sprintf("err=%q", strings.TrimSpace(aerr.Error()))
			} else {
				detail = fmt.Sprintf("cubin_bytes=%d", len(res.CUBIN))
			}
			t.Logf("F4_RULE_MATRIX tool=%s ver=%q lib_admits_13_5=%v case=%-38s bc=13.3 status=%s %s",
				tool, tver, tc.libAdmits13_5, tc.name, status, detail)
			wantAccept := tc.name == "1_valid_even_16x16_s16x1_t2x2"
			if is135 {
				wantAccept = tc.libAdmits13_5 || tc.name == "6_odd_tile_16x16_s16x1_t2x1"
			}
			if wantAccept && aerr != nil {
				t.Errorf("%s unexpectedly refused by %s (%s): %v", tc.name, tool, tver, aerr)
			}
			if !wantAccept && aerr == nil {
				t.Errorf("%s unexpectedly accepted by %s (%s)", tc.name, tool, tver)
			}
		}
	}

	// Execute both admitted odd-view-extent PadZero cases on GB10 and verify
	// in-bounds nibble 0x5 + out-of-bounds PadZero nibble 0x0 -> byte 0x05.
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatalf("NewStream: %v", err)
	}
	t.Cleanup(func() { _ = stream.Close() })

	runOddPadZero := func(mod *tileir.Module, entry string) ([]uint8, error) {
		bc, err := mod.EncodeBytecodeVersion(v135)
		if err != nil {
			return nil, fmt.Errorf("encode: %w", err)
		}
		res, err := tileir.Assemble(ctx, bc, tileir.WithGPUName(target))
		if err != nil {
			return nil, fmt.Errorf("assemble: %w", err)
		}
		cmod, err := cuda.LoadModule(dev, res.CUBIN)
		if err != nil {
			return nil, fmt.Errorf("load: %w", err)
		}
		defer func() { _ = cmod.Close() }()
		fn, err := cmod.Function(entry)
		if err != nil {
			return nil, fmt.Errorf("function: %w", err)
		}
		dIn, err := cuda.Alloc[uint8](dev, 128)
		if err != nil {
			return nil, err
		}
		defer func() { _ = dIn.Close() }()
		dOut, err := cuda.Alloc[uint8](dev, 16)
		if err != nil {
			return nil, err
		}
		defer func() { _ = dOut.Close() }()
		inBytes := make([]uint8, 128)
		for i := range inBytes {
			inBytes[i] = 0x75 // low nibble 0x5 (in-bounds idx 2), high nibble 0x7 (poison at idx 3)
		}
		outPoison := make([]uint8, 16)
		for i := range outPoison {
			outPoison[i] = 0xaa
		}
		if err := dev.WithContext(func() error {
			if err := dIn.CopyFromHost(inBytes); err != nil {
				return err
			}
			return dOut.CopyFromHost(outPoison)
		}); err != nil {
			return nil, err
		}
		if err := cuda.OwnedKernel(fn).Grid(1, 1, 1).Block(1, 1, 1).On(stream).Launch(dIn, dOut); err != nil {
			return nil, err
		}
		syncCtx, stopSync := context.WithTimeout(ctx, 15*time.Second)
		defer stopSync()
		if err := stream.Synchronize(syncCtx); err != nil {
			return nil, err
		}
		got := make([]uint8, 16)
		if err := dev.WithContext(func() error { return dOut.CopyToHost(got) }); err != nil {
			return nil, err
		}
		return got, nil
	}

	// Execute admitted odd packing-dimension views on GB10:
	// - in-bounds paired elements at tile (0,0) on 16x3 (strides=[16,1]) and
	//   3x16 (strides=[1,16]) copy both packed nibbles (0x75, 0x75);
	// - out-of-bounds PadZero along the non-packing axis on 3x3 (strides=[4,1],
	//   tile=(1,0)) and 3x3 (strides=[1,4], tile=(0,1)) keeps paired packing-dim
	//   elements [0,1] in-bounds (0x75) and zero-pads the out-of-bounds row/col
	//   (0x00), avoiding the unpaired final packing-dim element declared
	//   undefined behavior at Types.td:633-635 (cuda-tile v13.5.0).
	got16x3, err := runOddPadZero(buildF4OddViewPadZeroModule("f4_in_16x3", []int64{16, 3}, []int64{16, 1}, []int64{2, 1}, 0, 0), "f4_in_16x3")
	if err != nil {
		t.Fatalf("f4_in_16x3: %v", err)
	}
	got3x16, err := runOddPadZero(buildF4OddViewPadZeroModule("f4_in_3x16", []int64{3, 16}, []int64{1, 16}, []int64{1, 2}, 0, 0), "f4_in_3x16")
	if err != nil {
		t.Fatalf("f4_in_3x16: %v", err)
	}
	got3x3RowPad, err := runOddPadZero(buildF4OddViewPadZeroModule("f4_pad_3x3_row", []int64{3, 3}, []int64{4, 1}, []int64{2, 1}, 1, 0), "f4_pad_3x3_row")
	if err != nil {
		t.Fatalf("f4_pad_3x3_row: %v", err)
	}
	got4x3Ctrl, err := runOddPadZero(buildF4OddViewPadZeroModule("f4_pad_4x3_ctrl", []int64{4, 3}, []int64{4, 1}, []int64{2, 1}, 1, 0), "f4_pad_4x3_ctrl")
	if err != nil {
		t.Fatalf("f4_pad_4x3_ctrl: %v", err)
	}
	got3x3ColPad, err := runOddPadZero(buildF4OddViewPadZeroModule("f4_pad_3x3_col", []int64{3, 3}, []int64{1, 4}, []int64{1, 2}, 0, 1), "f4_pad_3x3_col")
	if err != nil {
		t.Fatalf("f4_pad_3x3_col: %v", err)
	}
	t.Logf("F4_ODD_VIEW_DEV 16x3_in=[0x%02x, 0x%02x] 3x16_in=[0x%02x, 0x%02x] 3x3_row_pad=[0x%02x, 0x%02x] 4x3_ctrl=[0x%02x, 0x%02x] 3x3_col_pad=[0x%02x, 0x%02x]",
		got16x3[0], got16x3[1], got3x16[0], got3x16[1], got3x3RowPad[0], got3x3RowPad[1], got4x3Ctrl[0], got4x3Ctrl[1], got3x3ColPad[0], got3x3ColPad[1])
	if got16x3[0] != 0x75 || got16x3[1] != 0x75 {
		t.Errorf("16x3 tile(0,0) load got [0x%02x, 0x%02x], want [0x75, 0x75]", got16x3[0], got16x3[1])
	}
	if got3x16[0] != 0x75 || got3x16[1] != 0x75 {
		t.Errorf("3x16 tile(0,0) load got [0x%02x, 0x%02x], want [0x75, 0x75]", got3x16[0], got3x16[1])
	}
	if got3x3RowPad[0] != 0x75 || got3x3RowPad[1] != 0x00 {
		t.Errorf("3x3 strides=[4,1] PadZero tile(1,0) load got [0x%02x, 0x%02x], want [0x75, 0x00]", got3x3RowPad[0], got3x3RowPad[1])
	}
	if got3x3ColPad[0] != 0x75 || got3x3ColPad[1] != 0x00 {
		t.Errorf("3x3 strides=[1,4] PadZero tile(0,1) load got [0x%02x, 0x%02x], want [0x75, 0x00]", got3x3ColPad[0], got3x3ColPad[1])
	}
	if err := cudatest.Assert(
		cudatest.Planted{
			Site:     "f4_pad_3x3_row vs 4x3_ctrl PadZero row[3]",
			Reported: btoi(got3x3RowPad[1] != got4x3Ctrl[1]),
			Ran:      true,
		},
		cudatest.Adjacent{
			Site:     "f4_pad_3x3_row untouched byte[2] poison",
			Reported: btoi(got3x3RowPad[2] != 0xaa),
			Ran:      true,
		},
		cudatest.Executed{
			Site:      "f4_pad_3x3_row extent 3->4 control",
			Predicted: fmt.Sprintf("%x", sha256.Sum256([]byte{0x75, 0x75})),
			Why:       "widening non-packing extent from 3 to 4 exposes in-bounds row 3 byte 0x75 instead of PadZero 0x00",
			Unpatched: fmt.Sprintf("%x", sha256.Sum256(got3x3RowPad[:2])),
			Patched:   fmt.Sprintf("%x", sha256.Sum256(got4x3Ctrl[:2])),
			Ran:       true,
		},
	); err != nil {
		t.Errorf("f4_pad_3x3_row cudaliveness.Assert: %v", err)
	}
}

func btoi(b bool) int {
	if b {
		return 1
	}
	return 0
}
