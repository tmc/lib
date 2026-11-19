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
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/cuda/kernel"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

func buildF4DecodeViewModule(name string, n int64, dst tileir.Type) *tileir.Module {
	ptrF4 := tileir.NewTile(nil, tileir.NewPointer(tileir.Float4E2M1))
	ptrDst := tileir.NewTile(nil, tileir.NewPointer(dst))
	tvIn := &tileir.TensorViewType{Shape: []int64{n}, Strides: []int64{1}, ElementType: tileir.Float4E2M1}
	pvIn := &tileir.PartitionViewType{TileShape: []int64{n}, View: tvIn, Padding: tileir.PadZero}
	tvOut := &tileir.TensorViewType{Shape: []int64{n}, Strides: []int64{1}, ElementType: dst}
	pvOut := &tileir.PartitionViewType{TileShape: []int64{n}, View: tvOut}
	i32 := tileir.NewTile(nil, tileir.Int32)
	const weak = "{memory_ordering_semantics = weak}"
	const nearest = "{rounding_mode = nearest_even}"
	fn := &tileir.Function{
		Name:  name,
		Entry: true,
		Params: []*tileir.Param{
			{Name: "%in", TypeVal: ptrF4, Type: ptrF4.String()},
			{Name: "%out", TypeVal: ptrDst, Type: ptrDst.String()},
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
	op("make_tensor_view", tvIn, []string{"%tvin"}, []string{"%in"}, "")
	op("make_partition_view", pvIn, []string{"%pvin"}, []string{"%tvin"}, "")
	op("make_tensor_view", tvOut, []string{"%tvout"}, []string{"%out"}, "")
	op("make_partition_view", pvOut, []string{"%pvout"}, []string{"%tvout"}, "")
	op("load_view_tko", tileir.NewFunction(nil, []tileir.Type{pvIn.TileType(), tileir.Token}), []string{"%f4", "%t1"}, []string{"%pvin", "%c0", "%t0"}, weak)
	op("ftof", pvOut.TileType(), []string{"%dst"}, []string{"%f4"}, nearest)
	op("store_view_tko", tileir.Token, []string{"%t2"}, []string{"%dst", "%pvout", "%c0", "%t1"}, weak)
	op("return", nil, nil, nil, "")
	return &tileir.Module{Name: name + "_mod", Producer: "lib/nvidia/x/tileir", Functions: []*tileir.Function{fn}}
}

func buildF4EncodeViewModule(name string, n int64, src tileir.Type, negateSrc bool) *tileir.Module {
	ptrSrc := tileir.NewTile(nil, tileir.NewPointer(src))
	ptrF4 := tileir.NewTile(nil, tileir.NewPointer(tileir.Float4E2M1))
	tvIn := &tileir.TensorViewType{Shape: []int64{n}, Strides: []int64{1}, ElementType: src}
	pvIn := &tileir.PartitionViewType{TileShape: []int64{n}, View: tvIn, Padding: tileir.PadZero}
	tvOut := &tileir.TensorViewType{Shape: []int64{n}, Strides: []int64{1}, ElementType: tileir.Float4E2M1}
	pvOut := &tileir.PartitionViewType{TileShape: []int64{n}, View: tvOut}
	i32 := tileir.NewTile(nil, tileir.Int32)
	const weak = "{memory_ordering_semantics = weak}"
	const nearest = "{rounding_mode = nearest_even}"
	fn := &tileir.Function{
		Name:  name,
		Entry: true,
		Params: []*tileir.Param{
			{Name: "%in", TypeVal: ptrSrc, Type: ptrSrc.String()},
			{Name: "%out", TypeVal: ptrF4, Type: ptrF4.String()},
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
	op("make_tensor_view", tvIn, []string{"%tvin"}, []string{"%in"}, "")
	op("make_partition_view", pvIn, []string{"%pvin"}, []string{"%tvin"}, "")
	op("make_tensor_view", tvOut, []string{"%tvout"}, []string{"%out"}, "")
	op("make_partition_view", pvOut, []string{"%pvout"}, []string{"%tvout"}, "")
	op("load_view_tko", tileir.NewFunction(nil, []tileir.Type{pvIn.TileType(), tileir.Token}), []string{"%src", "%t1"}, []string{"%pvin", "%c0", "%t0"}, weak)
	inName := "%src"
	if negateSrc {
		op("negf", pvIn.TileType(), []string{"%neg"}, []string{"%src"}, "")
		inName = "%neg"
	}
	op("ftof", pvOut.TileType(), []string{"%f4"}, []string{inName}, nearest)
	op("store_view_tko", tileir.Token, []string{"%t2"}, []string{"%f4", "%pvout", "%c0", "%t1"}, weak)
	op("return", nil, nil, nil, "")
	return &tileir.Module{Name: name + "_mod", Producer: "lib/nvidia/x/tileir", Functions: []*tileir.Function{fn}}
}

func buildF4DynamicRankCopyModule(name string, tileShape []int64) *tileir.Module {
	r := len(tileShape)
	ptrF4 := tileir.NewTile(nil, tileir.NewPointer(tileir.Float4E2M1))
	i64 := tileir.NewTile(nil, tileir.Int64)
	tv := &tileir.TensorViewType{
		Shape:       slices.Repeat([]int64{tileir.DynamicDim}, r),
		Strides:     slices.Repeat([]int64{tileir.DynamicDim}, r),
		ElementType: tileir.Float4E2M1,
	}
	tv.Strides[r-1] = 1
	pvIn := &tileir.PartitionViewType{TileShape: slices.Clone(tileShape), View: tv, Padding: tileir.PadZero}
	pvOut := &tileir.PartitionViewType{TileShape: slices.Clone(tileShape), View: tv}
	const weak = "{memory_ordering_semantics = weak}"

	params := []*tileir.Param{
		{Name: "%in", TypeVal: ptrF4, Type: ptrF4.String()},
		{Name: "%out", TypeVal: ptrF4, Type: ptrF4.String()},
	}
	for d := range r {
		dn := fmt.Sprintf("%%d%d", d)
		params = append(params, &tileir.Param{Name: dn, TypeVal: i64, Type: i64.String()})
	}
	fn := &tileir.Function{Name: name, Entry: true, Params: params}
	op := func(code string, typ tileir.Type, res, ops []string, attrs string) {
		var ts string
		if typ != nil {
			ts = typ.String()
		}
		fn.Operations = append(fn.Operations, &tileir.Operation{
			OpCode: "cuda_tile." + code, TypeVal: typ, Type: ts,
			Results: res, Operands: ops, Attributes: attrs,
		})
	}
	op("make_token", tileir.Token, []string{"%t0"}, nil, "")
	op("constant", i64, []string{"%z64"}, nil, "{value = 0}")
	dims := make([]string, r)
	for d := range r {
		dims[d] = fmt.Sprintf("%%d%d", d)
	}
	lastB := fmt.Sprintf("%%db%d", r-1)
	lastE := fmt.Sprintf("%%de%d", r-1)
	op("assume", i64, []string{lastB}, []string{dims[r-1]}, "{predicate = bounded<2, ?>}")
	op("assume", i64, []string{lastE}, []string{lastB}, "{predicate = div_by<2>}")
	dims[r-1] = lastE

	strides := make([]string, r-1)
	for d := r - 2; d >= 0; d-- {
		s := dims[d+1]
		if d < r-2 {
			mul := fmt.Sprintf("%%smul%d", d)
			op("muli", i64, []string{mul}, []string{dims[d+1], strides[d+1]}, "{overflow = none}")
			sb := fmt.Sprintf("%%sb%d", d)
			se := fmt.Sprintf("%%se%d", d)
			op("assume", i64, []string{sb}, []string{mul}, "{predicate = bounded<2, ?>}")
			op("assume", i64, []string{se}, []string{sb}, "{predicate = div_by<2>}")
			s = se
		}
		strides[d] = s
	}
	dynArgs := append(slices.Clone(dims), strides...)
	op("make_tensor_view", tv, []string{"%tvin"}, append([]string{"%in"}, dynArgs...), "")
	op("make_partition_view", pvIn, []string{"%pvin"}, []string{"%tvin"}, "")
	op("make_tensor_view", tv, []string{"%tvout"}, append([]string{"%out"}, dynArgs...), "")
	op("make_partition_view", pvOut, []string{"%pvout"}, []string{"%tvout"}, "")
	idx := slices.Repeat([]string{"%z64"}, r)
	op("load_view_tko", tileir.NewFunction(nil, []tileir.Type{pvIn.TileType(), tileir.Token}), []string{"%x", "%t1"}, append(append([]string{"%pvin"}, idx...), "%t0"), weak)
	op("store_view_tko", tileir.Token, []string{"%t2"}, append(append([]string{"%x", "%pvout"}, idx...), "%t1"), weak)
	op("return", nil, nil, nil, "")
	return &tileir.Module{Name: name + "_mod", Producer: "lib/nvidia/x/tileir", Functions: []*tileir.Function{fn}}
}

func f4AcceptedToolProbeSpecs() []fp8ProbeSpec {
	v133 := tileir.BytecodeVersion{Major: 13, Minor: 3}
	v134 := tileir.BytecodeVersion{Major: 13, Minor: 4}
	ptrF4 := tileir.NewTile(nil, tileir.NewPointer(tileir.Float4E2M1))
	ptrI32 := tileir.NewTile(nil, tileir.NewPointer(tileir.Int32))
	i32 := tileir.NewTile(nil, tileir.Int32)
	const weak = "{memory_ordering_semantics = weak}"

	makeF4OpProbe := func(name string, build func(op func(code string, typ tileir.Type, res, ops []string, attrs string)) []*tileir.Param) *tileir.Module {
		fn := &tileir.Function{Name: name, Entry: true}
		op := func(code string, typ tileir.Type, res, ops []string, attrs string) {
			var ts string
			if typ != nil {
				ts = typ.String()
			}
			fn.Operations = append(fn.Operations, &tileir.Operation{
				OpCode: "cuda_tile." + code, TypeVal: typ, Type: ts,
				Results: res, Operands: ops, Attributes: attrs,
			})
		}
		fn.Params = build(op)
		return &tileir.Module{Name: name + "_mod", Producer: "lib/nvidia/x/tileir", Functions: []*tileir.Function{fn}}
	}

	return []fp8ProbeSpec{
		{"f4_ftof_from_f32", v133, func() *tileir.Module { return buildF4EncodeViewModule("f4_from_f32", 16, tileir.Float32, false) }},
		{"f4_ftof_from_f64", v133, func() *tileir.Module { return buildF4EncodeViewModule("f4_from_f64", 16, tileir.Float64, false) }},
		{"f4_ftof_from_f16", v133, func() *tileir.Module { return buildF4EncodeViewModule("f4_from_f16", 16, tileir.Float16, false) }},
		{"f4_ftof_from_bf16", v133, func() *tileir.Module { return buildF4EncodeViewModule("f4_from_bf16", 16, tileir.BFloat16, false) }},
		{"f4_ftof_from_e4m3", v133, func() *tileir.Module { return buildF4EncodeViewModule("f4_from_e4m3", 16, tileir.Float8E4M3, false) }},
		{"f4_ftof_from_e5m2", v133, func() *tileir.Module { return buildF4EncodeViewModule("f4_from_e5m2", 16, tileir.Float8E5M2, false) }},
		{"f4_ftof_from_e8m0", v133, func() *tileir.Module { return buildF4EncodeViewModule("f4_from_e8m0", 16, tileir.Float8E8M0, false) }},
		{"f4_ftof_to_f32", v133, func() *tileir.Module { return buildF4DecodeViewModule("f4_to_f32", 16, tileir.Float32) }},
		{"f4_ftof_to_e4m3", v133, func() *tileir.Module { return buildF4DecodeViewModule("f4_to_e4m3", 16, tileir.Float8E4M3) }},
		{"f4_ftof_to_e5m2", v133, func() *tileir.Module { return buildF4DecodeViewModule("f4_to_e5m2", 16, tileir.Float8E5M2) }},
		{"f4_itof_i32", v133, func() *tileir.Module {
			return makeF4OpProbe("f4_itof_i32", func(op func(string, tileir.Type, []string, []string, string)) []*tileir.Param {
				tvIn := &tileir.TensorViewType{Shape: []int64{16}, Strides: []int64{1}, ElementType: tileir.Int32}
				pvIn := &tileir.PartitionViewType{TileShape: []int64{16}, View: tvIn, Padding: tileir.PadZero}
				tvOut := &tileir.TensorViewType{Shape: []int64{16}, Strides: []int64{1}, ElementType: tileir.Float4E2M1}
				pvOut := &tileir.PartitionViewType{TileShape: []int64{16}, View: tvOut}
				op("make_token", tileir.Token, []string{"%t0"}, nil, "")
				op("constant", i32, []string{"%c0"}, nil, "{value = 0}")
				op("make_tensor_view", tvIn, []string{"%tvin"}, []string{"%in"}, "")
				op("make_partition_view", pvIn, []string{"%pvin"}, []string{"%tvin"}, "")
				op("make_tensor_view", tvOut, []string{"%tvout"}, []string{"%out"}, "")
				op("make_partition_view", pvOut, []string{"%pvout"}, []string{"%tvout"}, "")
				op("load_view_tko", tileir.NewFunction(nil, []tileir.Type{pvIn.TileType(), tileir.Token}), []string{"%x", "%t1"}, []string{"%pvin", "%c0", "%t0"}, weak)
				op("itof", pvOut.TileType(), []string{"%y"}, []string{"%x"}, "{signedness = signed, rounding_mode = nearest_even}")
				op("store_view_tko", tileir.Token, []string{"%t2"}, []string{"%y", "%pvout", "%c0", "%t1"}, weak)
				op("return", nil, nil, nil, "")
				return []*tileir.Param{{Name: "%in", TypeVal: ptrI32, Type: ptrI32.String()}, {Name: "%out", TypeVal: ptrF4, Type: ptrF4.String()}}
			})
		}},
		{"f4_ftoi_direct_sat", v134, func() *tileir.Module {
			return makeF4OpProbe("f4_ftoi_direct", func(op func(string, tileir.Type, []string, []string, string)) []*tileir.Param {
				tvIn := &tileir.TensorViewType{Shape: []int64{16}, Strides: []int64{1}, ElementType: tileir.Float4E2M1}
				pvIn := &tileir.PartitionViewType{TileShape: []int64{16}, View: tvIn, Padding: tileir.PadZero}
				tvOut := &tileir.TensorViewType{Shape: []int64{16}, Strides: []int64{1}, ElementType: tileir.Int32}
				pvOut := &tileir.PartitionViewType{TileShape: []int64{16}, View: tvOut}
				op("make_token", tileir.Token, []string{"%t0"}, nil, "")
				op("constant", i32, []string{"%c0"}, nil, "{value = 0}")
				op("make_tensor_view", tvIn, []string{"%tvin"}, []string{"%in"}, "")
				op("make_partition_view", pvIn, []string{"%pvin"}, []string{"%tvin"}, "")
				op("make_tensor_view", tvOut, []string{"%tvout"}, []string{"%out"}, "")
				op("make_partition_view", pvOut, []string{"%pvout"}, []string{"%tvout"}, "")
				op("load_view_tko", tileir.NewFunction(nil, []tileir.Type{pvIn.TileType(), tileir.Token}), []string{"%x", "%t1"}, []string{"%pvin", "%c0", "%t0"}, weak)
				op("ftoi", pvOut.TileType(), []string{"%y"}, []string{"%x"}, "{signedness = signed, rounding_mode = nearest_int_to_zero, saturating}")
				op("store_view_tko", tileir.Token, []string{"%t2"}, []string{"%y", "%pvout", "%c0", "%t1"}, weak)
				op("return", nil, nil, nil, "")
				return []*tileir.Param{{Name: "%in", TypeVal: ptrF4, Type: ptrF4.String()}, {Name: "%out", TypeVal: ptrI32, Type: ptrI32.String()}}
			})
		}},
		{"f4_part_dyn_1d_assume", v133, func() *tileir.Module { return buildF4DynamicRankCopyModule("f4_dyn1", []int64{8}) }},
		{"f4_part_dyn_2d_assume", v133, func() *tileir.Module { return buildF4DynamicRankCopyModule("f4_dyn2", []int64{2, 4}) }},
		{"f4_part_dyn_3d_assume", v133, func() *tileir.Module { return buildF4DynamicRankCopyModule("f4_dyn3", []int64{2, 2, 4}) }},
		{"f4_part_dyn_4d_assume", v133, func() *tileir.Module { return buildF4DynamicRankCopyModule("f4_dyn4", []int64{2, 2, 2, 4}) }},
		{"f4_strided_even_step", v133, func() *tileir.Module {
			return makeF4OpProbe("f4_strided_even", func(op func(string, tileir.Type, []string, []string, string)) []*tileir.Param {
				tv := &tileir.TensorViewType{Shape: []int64{8, 16}, Strides: []int64{16, 1}, ElementType: tileir.Float4E2M1}
				svIn := &tileir.StridedViewType{TileShape: []int64{4, 8}, TraversalStrides: []int64{2, 8}, View: tv, Padding: tileir.PadZero}
				svOut := &tileir.StridedViewType{TileShape: []int64{4, 4}, TraversalStrides: []int64{4, 8}, View: tv}
				sub := tileir.NewTile([]int64{4, 4}, tileir.Float4E2M1)
				op("make_token", tileir.Token, []string{"%t0"}, nil, "")
				op("constant", i32, []string{"%c0"}, nil, "{value = 0}")
				op("make_tensor_view", tv, []string{"%tvin"}, []string{"%in"}, "")
				op("make_strided_view", svIn, []string{"%svin"}, []string{"%tvin"}, "")
				op("make_tensor_view", tv, []string{"%tvout"}, []string{"%out"}, "")
				op("make_strided_view", svOut, []string{"%svout"}, []string{"%tvout"}, "")
				op("load_view_tko", tileir.NewFunction(nil, []tileir.Type{svIn.TileType(), tileir.Token}), []string{"%x", "%t1"}, []string{"%svin", "%c0", "%c0", "%t0"}, weak)
				op("extract", sub, []string{"%s"}, []string{"%x", "%c0", "%c0"}, "")
				op("store_view_tko", tileir.Token, []string{"%t2"}, []string{"%s", "%svout", "%c0", "%c0", "%t1"}, weak)
				op("return", nil, nil, nil, "")
				return []*tileir.Param{{Name: "%in", TypeVal: ptrF4, Type: ptrF4.String()}, {Name: "%out", TypeVal: ptrF4, Type: ptrF4.String()}}
			})
		}},
		{"f4_shapes_permute_insert", v134, func() *tileir.Module {
			return makeF4OpProbe("f4_shapes", func(op func(string, tileir.Type, []string, []string, string)) []*tileir.Param {
				tv := &tileir.TensorViewType{Shape: []int64{2, 4, 8}, Strides: []int64{32, 8, 1}, ElementType: tileir.Float4E2M1}
				pv := &tileir.PartitionViewType{TileShape: []int64{2, 4, 8}, View: tv, Padding: tileir.PadZero}
				pvOut := &tileir.PartitionViewType{TileShape: []int64{2, 4, 8}, View: tv}
				permTy := tileir.NewTile([]int64{8, 4, 2}, tileir.Float4E2M1)
				subTy := tileir.NewTile([]int64{2, 2, 4}, tileir.Float4E2M1)
				op("make_token", tileir.Token, []string{"%t0"}, nil, "")
				op("constant", i32, []string{"%c0"}, nil, "{value = 0}")
				op("constant", i32, []string{"%c1"}, nil, "{value = 1}")
				op("make_tensor_view", tv, []string{"%tvin"}, []string{"%in"}, "")
				op("make_partition_view", pv, []string{"%pvin"}, []string{"%tvin"}, "")
				op("make_tensor_view", tv, []string{"%tvout"}, []string{"%out"}, "")
				op("make_partition_view", pvOut, []string{"%pvout"}, []string{"%tvout"}, "")
				op("load_view_tko", tileir.NewFunction(nil, []tileir.Type{pv.TileType(), tileir.Token}), []string{"%x", "%t1"}, []string{"%pvin", "%c0", "%c0", "%c0", "%t0"}, weak)
				op("permute", permTy, []string{"%p"}, []string{"%x"}, "{permutation = [2, 1, 0]}")
				op("reshape", pv.TileType(), []string{"%r"}, []string{"%p"}, "")
				op("extract", subTy, []string{"%sub"}, []string{"%r", "%c0", "%c0", "%c0"}, "")
				op("insert", pv.TileType(), []string{"%ins"}, []string{"%sub", "%r", "%c0", "%c1", "%c1"}, "")
				op("store_view_tko", tileir.Token, []string{"%t2"}, []string{"%ins", "%pvout", "%c0", "%c0", "%c0", "%t1"}, weak)
				op("return", nil, nil, nil, "")
				return []*tileir.Param{{Name: "%in", TypeVal: ptrF4, Type: ptrF4.String()}, {Name: "%out", TypeVal: ptrF4, Type: ptrF4.String()}}
			})
		}},
	}
}

func TestF4NativeGateClosed(t *testing.T) {
	if os.Getenv(fp8NativeEnv) == "1" {
		t.Skip("closed-gate control skipped when gate is open")
	}
	_, _, err := admitFP8NativeGate(func(string) string { return "" })
	if !errors.Is(err, cuda.ErrHardwarePending) {
		t.Fatalf("closed gate returned %v, want ErrHardwarePending", err)
	}
}

func TestF4ConversionsDeviceAndAssembler(t *testing.T) {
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
	t.Cleanup(func() { _ = dev.Close() })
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
		t.Fatalf("ChooseBytecodeVersion: %v", err)
	}
	t.Logf("provenance: git_commit=%s device=%d name=%q arch=%s driver=%d nvcc=%s (%s) tileiras=%s (%q) chosen_bc=%s lease_pid=%d",
		fp8NativeGitCommit, ordinal, devName, target, drvVer, nvccPath, nvccVer, asPath, asVer, chosen, owner.PID)

	stream, err := dev.NewStream()
	if err != nil {
		t.Fatalf("NewStream: %v", err)
	}
	t.Cleanup(func() { _ = stream.Close() })

	// 1. Verify tileiras 13.3, 13.4, and 13.5 accept every admitted f4 conversion, view, and shape probe.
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
			t.Fatalf("Version(%s): %v", tool, verr)
		}
		treadable, rerr := tileir.BytecodeVersions(ctx, tileir.WithPath(tool))
		if rerr != nil {
			t.Fatalf("BytecodeVersions(%s): %v", tool, rerr)
		}
		encVer, cerr := tileir.ChooseBytecodeVersion(treadable)
		if cerr != nil {
			t.Fatalf("ChooseBytecodeVersion(%s): %v", tool, cerr)
		}
		for _, spec := range f4AcceptedToolProbeSpecs() {
			if encVer.Major < spec.minVer.Major || (encVer.Major == spec.minVer.Major && encVer.Minor < spec.minVer.Minor) {
				continue
			}
			bc, eerr := spec.buildMod().EncodeBytecodeVersion(encVer)
			if eerr != nil {
				t.Fatalf("%s (%s) encode %s: %v", tool, tver, spec.name, eerr)
			}
			res, aerr := tileir.Assemble(ctx, bc, tileir.WithGPUName(target), tileir.WithPath(tool))
			if aerr != nil {
				t.Errorf("F4_TOOL_MATRIX tool=%s ver=%q bc=%s probe=%-28s status=REFUSED err=%q",
					tool, tver, encVer, spec.name, strings.TrimSpace(aerr.Error()))
				continue
			}
			t.Logf("F4_TOOL_MATRIX tool=%s ver=%q bc=%s probe=%-28s status=ACCEPTED cubin_bytes=%d",
				tool, tver, encVer, spec.name, len(res.CUBIN))
		}
	}

	assemble := func(t *testing.T, mod *tileir.Module, entry string) *cuda.Kernel {
		t.Helper()
		bc, err := mod.EncodeBytecodeVersion(chosen)
		if err != nil {
			t.Fatalf("encode %s: %v", entry, err)
		}
		res, err := tileir.Assemble(ctx, bc, tileir.WithGPUName(target))
		if err != nil {
			t.Fatalf("assemble %s: %v", entry, err)
		}
		info, err := kernel.ParseCUBIN(res.CUBIN)
		if err != nil || info.Arch != target || !slices.Contains(info.Symbols, entry) {
			t.Fatalf("ParseCUBIN(%s): err=%v arch=%q symbols=%v", entry, err, info.Arch, info.Symbols)
		}
		cmod, err := cuda.LoadModule(dev, res.CUBIN)
		if err != nil {
			t.Fatalf("LoadModule(%s): %v", entry, err)
		}
		t.Cleanup(func() { _ = cmod.Close() })
		fn, err := cmod.Function(entry)
		if err != nil {
			t.Fatalf("Function(%s): %v", entry, err)
		}
		return fn
	}

	// 2. Decode all 16 codes + nibble-order check on GB10.
	t.Run("decode16_and_nibble_order", func(t *testing.T) {
		fnDec := assemble(t, buildF4DecodeViewModule("f4_dec16", 16, tileir.Float32), "f4_dec16")
		packed := []uint8{0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe}
		dIn, err := cuda.Alloc[uint8](dev, len(packed))
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = dIn.Close() })
		dOut, err := cuda.Alloc[float32](dev, 16)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = dOut.Close() })
		if err := dev.WithContext(func() error { return dIn.CopyFromHost(packed) }); err != nil {
			t.Fatal(err)
		}
		if err := cuda.OwnedKernel(fnDec).Grid(1, 1, 1).Block(1, 1, 1).On(stream).Launch(dIn, dOut); err != nil {
			t.Fatal(err)
		}
		syncCtx, stop := context.WithTimeout(ctx, 15*time.Second)
		err = stream.Synchronize(syncCtx)
		stop()
		if err != nil {
			t.Fatal(err)
		}
		got := make([]float32, 16)
		if err := dev.WithContext(func() error { return dOut.CopyToHost(got) }); err != nil {
			t.Fatal(err)
		}
		for i := range 16 {
			want := cuda.E2M1frombits(uint8(i))
			t.Logf("F4_DECODE16 elem=%02d nibble=0x%x dev_f32=0x%08x (%g) want=0x%08x (%g)",
				i, i, math.Float32bits(got[i]), got[i], math.Float32bits(want), want)
			if math.Float32bits(got[i]) != math.Float32bits(want) {
				t.Errorf("elem %d (code 0x%x): got %v (0x%08x), want %v (0x%08x)", i, i, got[i], math.Float32bits(got[i]), want, math.Float32bits(want))
			}
		}
	})

	// 3. Encode midpoints, neighbors, overflow, ±Inf, and ±NaN from f32/f64/f16/bf16 -> f4E2M1FN.
	t.Run("encode_f32_f64_f16_bf16_nan_and_midpoints", func(t *testing.T) {
		const n = 32
		probes := []struct {
			label string
			bits  uint32
		}{
			{"pos_zero", 0x00000000},
			{"neg_zero", 0x80000000},
			{"tie_0_25", math.Float32bits(0.25)},
			{"above_0_25", math.Float32bits(math.Nextafter32(0.25, 1))},
			{"neg_tie_0_25", math.Float32bits(-0.25)},
			{"neg_below_0_25", math.Float32bits(math.Nextafter32(-0.25, -1))},
			{"tie_0_75", math.Float32bits(0.75)},
			{"below_0_75", math.Float32bits(math.Nextafter32(0.75, 0))},
			{"tie_1_25", math.Float32bits(1.25)},
			{"above_1_25", math.Float32bits(math.Nextafter32(1.25, 2))},
			{"tie_1_75", math.Float32bits(1.75)},
			{"below_1_75", math.Float32bits(math.Nextafter32(1.75, 1))},
			{"tie_2_5", math.Float32bits(2.5)},
			{"above_2_5", math.Float32bits(math.Nextafter32(2.5, 4))},
			{"tie_3_5", math.Float32bits(3.5)},
			{"below_3_5", math.Float32bits(math.Nextafter32(3.5, 3))},
			{"tie_5_0", math.Float32bits(5.0)},
			{"above_5_0", math.Float32bits(math.Nextafter32(5.0, 6))},
			{"neg_tie_5_0", math.Float32bits(-5.0)},
			{"neg_below_5_0", math.Float32bits(math.Nextafter32(-5.0, -6))},
			{"max_6_0", math.Float32bits(6.0)},
			{"neg_6_0", math.Float32bits(-6.0)},
			{"overflow_7_0", math.Float32bits(7.0)},
			{"neg_overflow_7_0", math.Float32bits(-7.0)},
			{"pos_inf", 0x7f800000},
			{"neg_inf", 0xff800000},
			{"pos_qnan_canon", 0x7fc00000},
			{"neg_qnan_canon", 0xffc00000},
			{"pos_qnan_payload", 0x7fc00001},
			{"neg_qnan_payload", 0xffc00001},
			{"pos_snan_low", 0x7f800001},
			{"neg_snan_low", 0xff800001},
		}

		fnOK := assemble(t, buildF4EncodeViewModule("f4_enc_f32", n, tileir.Float32, false), "f4_enc_f32")
		fnMut := assemble(t, buildF4EncodeViewModule("f4_enc_f32_neg", n, tileir.Float32, true), "f4_enc_f32_neg")

		in32 := make([]float32, n)
		for i, p := range probes {
			in32[i] = math.Float32frombits(p.bits)
		}
		dIn, err := cuda.Alloc[float32](dev, n)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = dIn.Close() })
		dOut, err := cuda.Alloc[uint8](dev, n/2)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = dOut.Close() })
		if err := dev.WithContext(func() error { return dIn.CopyFromHost(in32) }); err != nil {
			t.Fatal(err)
		}

		runEnc := func(fn *cuda.Kernel) []uint8 {
			poison := bytesRepeat(0xaa, n/2)
			if err := dev.WithContext(func() error { return dOut.CopyFromHost(poison) }); err != nil {
				t.Fatal(err)
			}
			if err := cuda.OwnedKernel(fn).Grid(1, 1, 1).Block(1, 1, 1).On(stream).Launch(dIn, dOut); err != nil {
				t.Fatal(err)
			}
			syncCtx, stop := context.WithTimeout(ctx, 15*time.Second)
			err := stream.Synchronize(syncCtx)
			stop()
			if err != nil {
				t.Fatal(err)
			}
			packed := make([]uint8, n/2)
			if err := dev.WithContext(func() error { return dOut.CopyToHost(packed) }); err != nil {
				t.Fatal(err)
			}
			nibbles := make([]uint8, n)
			for i, b := range packed {
				nibbles[2*i] = b & 0x0f
				nibbles[2*i+1] = b >> 4
			}
			return nibbles
		}

		got := runEnc(fnOK)
		mut := runEnc(fnMut)
		if err := cudatest.Assert(
			cudatest.Planted{
				Site:     "f4_enc_f32 negf before ftof",
				Reported: btoi(got[20] != mut[20]),
				Ran:      true,
			},
			cudatest.Adjacent{
				Site:     "f4_enc_f32 pos_zero nibble",
				Reported: btoi(got[0] != 0x0),
				Ran:      true,
			},
			cudatest.Executed{
				Site:      "f4_enc_f32 negf patch on +6.0",
				Predicted: fmt.Sprintf("%x", sha256.Sum256([]byte{0xf})),
				Why:       "inserting negf before ftof turns +6.0 (0x7) into -6.0 (0xf)",
				Unpatched: fmt.Sprintf("%x", sha256.Sum256([]byte{got[20]})),
				Patched:   fmt.Sprintf("%x", sha256.Sum256([]byte{mut[20]})),
				Ran:       true,
			},
		); err != nil {
			t.Fatalf("cudaliveness.Assert: %v", err)
		}

		for i, p := range probes {
			want := cuda.E2M1bits(in32[i])
			t.Logf("F4_ENC_F32[%02d] %-18s in=0x%08x (%g) -> dev_f4=0x%x want=0x%x",
				i, p.label, p.bits, in32[i], got[i], want)
			if got[i] != want {
				t.Errorf("F4_ENC_F32[%02d] %s: got 0x%x, want 0x%x", i, p.label, got[i], want)
			}
		}

		checkNaNSource := func(name string, src tileir.Type, elemBytes int, put func([]byte, int, bool)) {
			const m = 8
			fn := assemble(t, buildF4EncodeViewModule(name, m, src, false), name)
			host := make([]byte, m*elemBytes)
			for i := range m {
				put(host, i, i%2 == 1)
			}
			dSrc, err := cuda.Alloc[byte](dev, len(host))
			if err != nil {
				t.Fatal(err)
			}
			defer func() { _ = dSrc.Close() }()
			dDst, err := cuda.Alloc[uint8](dev, m/2)
			if err != nil {
				t.Fatal(err)
			}
			defer func() { _ = dDst.Close() }()
			if err := dev.WithContext(func() error { return dSrc.CopyFromHost(host) }); err != nil {
				t.Fatal(err)
			}
			if err := cuda.OwnedKernel(fn).Grid(1, 1, 1).Block(1, 1, 1).On(stream).Launch(dSrc, dDst); err != nil {
				t.Fatal(err)
			}
			syncCtx, stop := context.WithTimeout(ctx, 15*time.Second)
			err = stream.Synchronize(syncCtx)
			stop()
			if err != nil {
				t.Fatal(err)
			}
			outBytes := make([]uint8, m/2)
			if err := dev.WithContext(func() error { return dDst.CopyToHost(outBytes) }); err != nil {
				t.Fatal(err)
			}
			t.Logf("F4_NAN_SRC %-16s packed_bytes=%x", name, outBytes)
			for i, b := range outBytes {
				if lo, hi := b&0x0f, b>>4; lo != 0x7 || hi != 0x7 {
					t.Errorf("%s byte[%d] = 0x%02x (lo=0x%x hi=0x%x), want both 0x7", name, i, b, lo, hi)
				}
			}
		}
		checkNaNSource("f4_nan_f64", tileir.Float64, 8, func(buf []byte, i int, neg bool) {
			u := uint64(0x7ff8000000000000)
			if i >= 4 {
				u = 0x7ff0000000000001
			}
			if neg {
				u |= 1 << 63
			}
			binary.LittleEndian.PutUint64(buf[i*8:], u)
		})
		checkNaNSource("f4_nan_f16", tileir.Float16, 2, func(buf []byte, i int, neg bool) {
			u := uint16(0x7e00)
			if i >= 4 {
				u = 0x7c01
			}
			if neg {
				u |= 0x8000
			}
			binary.LittleEndian.PutUint16(buf[i*2:], u)
		})
		checkNaNSource("f4_nan_bf16", tileir.BFloat16, 2, func(buf []byte, i int, neg bool) {
			u := uint16(0x7fc0)
			if i >= 4 {
				u = 0x7f81
			}
			if neg {
				u |= 0x8000
			}
			binary.LittleEndian.PutUint16(buf[i*2:], u)
		})
	})
}

func bytesRepeat(b byte, n int) []byte {
	out := make([]byte, n)
	for i := range out {
		out[i] = b
	}
	return out
}
