package tileir_test

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
	"slices"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/cuda/kernel"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

type fp8TypedLane struct {
	label string
	bits  uint64
}

type fp8CrossPairSpec struct {
	name     string
	src      tileir.PrimitiveType
	dst      tileir.PrimitiveType
	rounding string
	lanes    []fp8TypedLane
}

func fp8PrimitiveForKind(k tileir.TypeKind) tileir.PrimitiveType {
	switch k {
	case tileir.KindFloat16:
		return tileir.Float16
	case tileir.KindBFloat16:
		return tileir.BFloat16
	case tileir.KindFloat32:
		return tileir.Float32
	case tileir.KindFloat64:
		return tileir.Float64
	case tileir.KindFloat8E4M3:
		return tileir.Float8E4M3
	case tileir.KindFloat8E5M2:
		return tileir.Float8E5M2
	case tileir.KindFloat8E8M0:
		return tileir.Float8E8M0
	default:
		panic(fmt.Sprintf("unsupported float primitive kind %v", k))
	}
}

func buildFP8CrossPairModule(spec fp8CrossPairSpec, n int64) *tileir.Module {
	shape := []int64{n}
	ptrSrc := tileir.NewTile(nil, tileir.NewPointer(spec.src))
	ptrDst := tileir.NewTile(nil, tileir.NewPointer(spec.dst))
	vPtrSrc := tileir.NewTile(shape, tileir.NewPointer(spec.src))
	vPtrDst := tileir.NewTile(shape, tileir.NewPointer(spec.dst))
	vi64 := tileir.NewTile(shape, tileir.Int64)
	vSrc := tileir.NewTile(shape, spec.src)
	vDst := tileir.NewTile(shape, spec.dst)
	const weak = "{memory_ordering_semantics = weak}"
	rmAttr := fmt.Sprintf("{rounding_mode = %s}", spec.rounding)

	fn := &tileir.Function{
		Name:  spec.name,
		Entry: true,
		Params: []*tileir.Param{
			{Name: "%in", TypeVal: ptrSrc, Type: ptrSrc.String()},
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
	op("iota", vi64, []string{"%idx"}, nil, "")

	op("reshape", tileir.NewTile([]int64{1}, tileir.NewPointer(spec.src)), []string{"%i1"}, []string{"%in"}, "")
	op("broadcast", vPtrSrc, []string{"%ib"}, []string{"%i1"}, "")
	op("offset", vPtrSrc, []string{"%ip"}, []string{"%ib", "%idx"}, "")

	op("reshape", tileir.NewTile([]int64{1}, tileir.NewPointer(spec.dst)), []string{"%o1"}, []string{"%out"}, "")
	op("broadcast", vPtrDst, []string{"%ob"}, []string{"%o1"}, "")
	op("offset", vPtrDst, []string{"%op"}, []string{"%ob", "%idx"}, "")

	op("load_ptr_tko", tileir.NewFunction(nil, []tileir.Type{vSrc, tileir.Token}), []string{"%in_tile", "%t1"}, []string{"%ip", "%t0"}, weak)
	op("ftof", vDst, []string{"%out_tile"}, []string{"%in_tile"}, rmAttr)
	op("store_ptr_tko", tileir.Token, []string{"%t2"}, []string{"%op", "%out_tile", "%t1"}, weak)
	op("return", nil, nil, nil, "")
	return &tileir.Module{Name: spec.name + "_mod", Producer: "lib/nvidia/x/tileir", Functions: []*tileir.Function{fn}}
}

func buildFP8RoundtripForKindModule(entry string, narrowKind tileir.TypeKind, negateBeforeConvert bool, n int64) *tileir.Module {
	narrow := fp8PrimitiveForKind(narrowKind)
	shape := []int64{n}
	ptrF32 := tileir.NewTile(nil, tileir.NewPointer(tileir.Float32))
	ptrF8 := tileir.NewTile(nil, tileir.NewPointer(narrow))
	vPtrF32 := tileir.NewTile(shape, tileir.NewPointer(tileir.Float32))
	vPtrF8 := tileir.NewTile(shape, tileir.NewPointer(narrow))
	vi64 := tileir.NewTile(shape, tileir.Int64)
	vf32 := tileir.NewTile(shape, tileir.Float32)
	vf8 := tileir.NewTile(shape, narrow)
	const weak = "{memory_ordering_semantics = weak}"
	const nearest = "{rounding_mode = nearest_even}"

	fn := &tileir.Function{
		Name:  entry,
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

	op("reshape", tileir.NewTile([]int64{1}, tileir.NewPointer(narrow)), []string{"%o8_1"}, []string{"%out8"}, "")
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
	return &tileir.Module{Name: entry + "_mod", Producer: "lib/nvidia/x/tileir", Functions: []*tileir.Function{fn}}
}

func fp8E4M3CrossPairSpecs() []fp8CrossPairSpec {
	e4m3Lanes := []fp8TypedLane{
		{"pos_zero", 0x00},
		{"neg_zero", 0x80},
		{"min_sub", 0x01},
		{"neg_min_sub", 0x81},
		{"max_sub", 0x07},
		{"min_norm", 0x08},
		{"norm_1_125_low", 0x09},
		{"one", 0x38},
		{"1_125", 0x39},
		{"1_875", 0x3f},
		{"2_125", 0x41},
		{"neg_one", 0xb8},
		{"256", 0x78},
		{"288", 0x79},
		{"416", 0x7d},
		{"448", 0x7e},
		{"neg_448", 0xfe},
		{"pos_nan", 0x7f},
		{"neg_nan", 0xff},
	}
	return []fp8CrossPairSpec{
		{
			name:     "f16_to_f8E4M3FN",
			src:      tileir.Float16,
			dst:      tileir.Float8E4M3,
			rounding: "nearest_even",
			lanes: []fp8TypedLane{
				{"pos_zero", 0x0000},
				{"neg_zero", 0x8000},
				{"f16_min_sub", 0x0001},
				{"half_below_sub", uint64(cuda.F16bits(float32(math.Ldexp(1, -10))))},
				{"above_half_sub", uint64(cuda.F16bits(float32(math.Ldexp(1, -10) + math.Ldexp(1, -12))))},
				{"min_sub", uint64(cuda.F16bits(float32(math.Ldexp(1, -9))))},
				{"one", 0x3c00},
				{"neg_one", 0xbc00},
				{"1_5", 0x3e00},
				{"448", uint64(cuda.F16bits(448))},
				{"neg_448", uint64(cuda.F16bits(-448))},
				{"449", uint64(cuda.F16bits(449))},
				{"463_5", uint64(cuda.F16bits(463.5))},
				{"464", uint64(cuda.F16bits(464))},
				{"464_5", uint64(cuda.F16bits(464.5))},
				{"480", uint64(cuda.F16bits(480))},
				{"max_f16", 0x7bff},
				{"neg_max_f16", 0xfbff},
				{"pos_inf", 0x7c00},
				{"neg_inf", 0xfc00},
				{"pos_qnan", 0x7e00},
				{"neg_qnan", 0xfe00},
				{"pos_qnan_payload", 0x7e01},
				{"neg_qnan_payload", 0xfe01},
				{"pos_snan", 0x7c01},
				{"neg_snan", 0xfc01},
			},
		},
		{
			name:     "bf16_to_f8E4M3FN",
			src:      tileir.BFloat16,
			dst:      tileir.Float8E4M3,
			rounding: "nearest_even",
			lanes: []fp8TypedLane{
				{"pos_zero", 0x0000},
				{"neg_zero", 0x8000},
				{"bf16_min_sub", 0x0001},
				{"half_below_sub", uint64(cuda.BF16bits(float32(math.Ldexp(1, -10))))},
				{"above_half_sub", uint64(cuda.BF16bits(float32(math.Ldexp(1, -10) + math.Ldexp(1, -12))))},
				{"min_sub", uint64(cuda.BF16bits(float32(math.Ldexp(1, -9))))},
				{"one", 0x3f80},
				{"neg_one", 0xbf80},
				{"1_5", 0x3fc0},
				{"448", 0x43e0},
				{"neg_448", 0xc3e0},
				{"450", 0x43e1},
				{"462", 0x43e7},
				{"464", 0x43e8},
				{"466", 0x43e9},
				{"480", 0x43f0},
				{"512", 0x4400},
				{"max_bf16", 0x7f7f},
				{"neg_max_bf16", 0xff7f},
				{"pos_inf", 0x7f80},
				{"neg_inf", 0xff80},
				{"pos_qnan", 0x7fc0},
				{"neg_qnan", 0xffc0},
				{"pos_qnan_payload", 0x7fc1},
				{"neg_qnan_payload", 0xffc1},
				{"pos_snan", 0x7f81},
				{"neg_snan", 0xff81},
			},
		},
		{
			name:     "f64_to_f8E4M3FN",
			src:      tileir.Float64,
			dst:      tileir.Float8E4M3,
			rounding: "nearest_even",
			lanes: []fp8TypedLane{
				{"pos_zero", 0x0000000000000000},
				{"neg_zero", 0x8000000000000000},
				{"f64_min_sub", 0x0000000000000001},
				{"half_below_sub", math.Float64bits(math.Ldexp(1, -10))},
				{"above_half_sub_f64", math.Float64bits(math.Ldexp(1, -10) + math.Ldexp(1, -40))},
				{"min_sub", math.Float64bits(math.Ldexp(1, -9))},
				{"one", math.Float64bits(1.0)},
				{"neg_one", math.Float64bits(-1.0)},
				{"1_5", math.Float64bits(1.5)},
				{"448", math.Float64bits(448)},
				{"neg_448", math.Float64bits(-448)},
				{"448_plus_eps", math.Float64bits(448.0001)},
				{"464_minus_eps", math.Float64bits(464 - 1e-6)},
				{"464", math.Float64bits(464)},
				{"464_plus_eps", math.Float64bits(464 + 1e-6)},
				{"480", math.Float64bits(480)},
				{"max_f64", math.Float64bits(math.MaxFloat64)},
				{"neg_max_f64", math.Float64bits(-math.MaxFloat64)},
				{"pos_inf", math.Float64bits(math.Inf(1))},
				{"neg_inf", math.Float64bits(math.Inf(-1))},
				{"pos_qnan", 0x7ff8000000000000},
				{"neg_qnan", 0xfff8000000000000},
				{"pos_qnan_payload", 0x7ff8000000000001},
				{"neg_qnan_payload", 0xfff8000000000001},
				{"pos_snan", 0x7ff0000000000001},
				{"neg_snan", 0xfff0000000000001},
				{"half_next", math.Float64bits(math.Nextafter(0x1p-10, 1))},
				{"neg_half_next", math.Float64bits(-math.Nextafter(0x1p-10, 1))},
				{"even_tie_next", math.Float64bits(math.Nextafter(1.0625, 2))},
				{"odd_tie_prev", math.Float64bits(math.Nextafter(1.1875, 1))},
			},
		},
		{
			name:     "f64_to_f8E4M3FN_sticky",
			src:      tileir.Float64,
			dst:      tileir.Float8E4M3,
			rounding: "nearest_even",
			lanes: []fp8TypedLane{
				{"neg_above_half_sub", math.Float64bits(-(0x1p-10 + 0x1p-40))},
				{"neg_half_tie", math.Float64bits(-0x1p-10)},
				{"neg_even_tie_next", math.Float64bits(-math.Nextafter(1.0625, 2))},
				{"neg_odd_tie_prev", math.Float64bits(-math.Nextafter(1.1875, 1))},
				{"even_tie", math.Float64bits(1.0625)},
				{"odd_tie", math.Float64bits(1.1875)},
				{"neg_even_tie", math.Float64bits(-1.0625)},
				{"neg_odd_tie", math.Float64bits(-1.1875)},
			},
		},
		{
			name:     "f8E5M2_to_f8E4M3FN",
			src:      tileir.Float8E5M2,
			dst:      tileir.Float8E4M3,
			rounding: "nearest_even",
			lanes: []fp8TypedLane{
				{"pos_zero", 0x00},
				{"neg_zero", 0x80},
				{"e5m2_min_sub", 0x01},
				{"half_below_sub", uint64(cuda.E5M2bits(float32(math.Ldexp(1, -10))))},
				{"min_sub", uint64(cuda.E5M2bits(float32(math.Ldexp(1, -9))))},
				{"min_norm_e4m3", uint64(cuda.E5M2bits(float32(math.Ldexp(1, -6))))},
				{"one", 0x3c},
				{"neg_one", 0xbc},
				{"1_5", 0x3e},
				{"448", uint64(cuda.E5M2bits(448))},
				{"neg_448", uint64(cuda.E5M2bits(-448))},
				{"512", uint64(cuda.E5M2bits(512))},
				{"neg_512", uint64(cuda.E5M2bits(-512))},
				{"57344_max", 0x7b},
				{"neg_57344_min", 0xfb},
				{"pos_inf", 0x7c},
				{"neg_inf", 0xfc},
				{"pos_nan_7d", 0x7d},
				{"pos_nan_7e", 0x7e},
				{"pos_nan_7f", 0x7f},
				{"neg_nan_fd", 0xfd},
				{"neg_nan_fe", 0xfe},
				{"neg_nan_ff", 0xff},
			},
		},
		{
			name:     "f8E8M0FNU_to_f8E4M3FN",
			src:      tileir.Float8E8M0,
			dst:      tileir.Float8E4M3,
			rounding: "nearest_even",
			lanes: []fp8TypedLane{
				{"2_neg127", 0x00},
				{"2_neg11", 0x74},
				{"2_neg10_half", 0x75},
				{"2_neg9_sub", 0x76},
				{"2_neg6_norm", 0x79},
				{"0_5", 0x7e},
				{"1_0", 0x7f},
				{"2_0", 0x80},
				{"128", 0x86},
				{"256", 0x87},
				{"512_sat", 0x88},
				{"2_127_sat", 0xfe},
				{"nan_ff", 0xff},
			},
		},
		{name: "f8E4M3FN_to_f16", src: tileir.Float8E4M3, dst: tileir.Float16, rounding: "nearest_even", lanes: e4m3Lanes},
		{name: "f8E4M3FN_to_bf16", src: tileir.Float8E4M3, dst: tileir.BFloat16, rounding: "nearest_even", lanes: e4m3Lanes},
		{name: "f8E4M3FN_to_f64", src: tileir.Float8E4M3, dst: tileir.Float64, rounding: "nearest_even", lanes: e4m3Lanes},
		{name: "f8E4M3FN_to_f8E5M2", src: tileir.Float8E4M3, dst: tileir.Float8E5M2, rounding: "nearest_even", lanes: e4m3Lanes},
		{name: "f8E4M3FN_to_f8E8M0FNU_zero", src: tileir.Float8E4M3, dst: tileir.Float8E8M0, rounding: "zero", lanes: e4m3Lanes},
		{name: "f8E4M3FN_to_f8E8M0FNU_posinf", src: tileir.Float8E4M3, dst: tileir.Float8E8M0, rounding: "positive_inf", lanes: e4m3Lanes},
	}
}

func fp8E5M2E8M0CrossPairSpecs() []fp8CrossPairSpec {
	e5m2Lanes := []fp8TypedLane{
		{"pos_zero", 0x00},
		{"neg_zero", 0x80},
		{"min_sub", 0x01},
		{"neg_min_sub", 0x81},
		{"max_sub", 0x03},
		{"min_norm", 0x04},
		{"one", 0x3c},
		{"neg_one", 0xbc},
		{"1_5", 0x3e},
		{"49152", 0x7a},
		{"57344_max", 0x7b},
		{"pos_inf", 0x7c},
		{"pos_nan_7d", 0x7d},
		{"pos_nan_7e", 0x7e},
		{"pos_nan_7f", 0x7f},
		{"neg_57344_min", 0xfb},
		{"neg_inf", 0xfc},
		{"neg_nan_fd", 0xfd},
		{"neg_nan_fe", 0xfe},
		{"neg_nan_ff", 0xff},
	}
	e8m0Lanes := []fp8TypedLane{
		{"2_neg127", 0x00},
		{"2_neg25", 0x66},
		{"2_neg24_f16sub", 0x67},
		{"2_neg16_e5m2sub", 0x6f},
		{"2_neg14_norm", 0x71},
		{"0_5", 0x7e},
		{"1_0", 0x7f},
		{"2_0", 0x80},
		{"32768", 0x8e},
		{"65536_f16sat", 0x8f},
		{"2_127_max", 0xfe},
		{"nan_ff", 0xff},
	}
	f16ToE8M0Lanes := []fp8TypedLane{
		{"pos_zero", 0x0000},
		{"neg_zero", 0x8000},
		{"f16_min_sub", 0x0001},
		{"neg_f16_min_sub", 0x8001},
		{"one", 0x3c00},
		{"1_plus_ulp", 0x3c01},
		{"2_minus_ulp", 0x3fff},
		{"2_0", 0x4000},
		{"neg_one", 0xbc00},
		{"neg_1_5", 0xbe00},
		{"448", uint64(cuda.F16bits(448))},
		{"neg_448", uint64(cuda.F16bits(-448))},
		{"max_f16", 0x7bff},
		{"neg_max_f16", 0xfbff},
		{"pos_inf", 0x7c00},
		{"neg_inf", 0xfc00},
		{"pos_qnan", 0x7e00},
		{"neg_qnan", 0xfe00},
		{"pos_snan", 0x7c01},
		{"neg_snan", 0xfc01},
	}
	bf16ToE8M0Lanes := []fp8TypedLane{
		{"pos_zero", 0x0000},
		{"neg_zero", 0x8000},
		{"bf16_min_sub", 0x0001},
		{"neg_bf16_min_sub", 0x8001},
		{"2_neg127", 0x0040},
		{"neg_2_neg127", 0x8040},
		{"one", 0x3f80},
		{"1_plus_ulp", 0x3f81},
		{"2_minus_ulp", 0x3fff},
		{"2_0", 0x4000},
		{"neg_one", 0xbf80},
		{"neg_1_5", 0xbfc0},
		{"448", 0x43e0},
		{"neg_448", 0xc3e0},
		{"2_127", 0x7f00},
		{"max_bf16", 0x7f7f},
		{"neg_max_bf16", 0xff7f},
		{"pos_inf", 0x7f80},
		{"neg_inf", 0xff80},
		{"pos_qnan", 0x7fc0},
		{"neg_qnan", 0xffc0},
		{"pos_snan", 0x7f81},
		{"neg_snan", 0xff81},
	}
	f32ToE8M0Lanes := []fp8TypedLane{
		{"pos_zero", 0x00000000},
		{"neg_zero", 0x80000000},
		{"f32_min_sub", 0x00000001},
		{"neg_f32_min_sub", 0x80000001},
		{"2_neg127", 0x00200000},
		{"neg_2_neg127", 0x80200000},
		{"one", 0x3f800000},
		{"1_plus_ulp", 0x3f800001},
		{"2_minus_ulp", 0x3fffffff},
		{"2_0", 0x40000000},
		{"neg_one", 0xbf800000},
		{"neg_1_5", 0xbfc00000},
		{"neg_448", 0xc3e00000},
		{"2_127", 0x7f000000},
		{"max_f32", 0x7f7fffff},
		{"neg_max_f32", 0xff7fffff},
		{"pos_inf", 0x7f800000},
		{"neg_inf", 0xff800000},
		{"pos_qnan_canon", 0x7fc00000},
		{"neg_qnan_canon", 0xffc00000},
		{"pos_snan_low", 0x7f800001},
		{"neg_snan_low", 0xff800001},
	}
	f64ToE8M0Lanes := []fp8TypedLane{
		{"pos_zero", 0x0000000000000000},
		{"neg_zero", 0x8000000000000000},
		{"f64_min_sub", 0x0000000000000001},
		{"neg_f64_min_sub", 0x8000000000000001},
		{"2_neg127", math.Float64bits(math.Ldexp(1, -127))},
		{"neg_2_neg127", math.Float64bits(-math.Ldexp(1, -127))},
		{"one", math.Float64bits(1.0)},
		{"1_plus_eps", math.Float64bits(1.0 + 1e-12)},
		{"2_minus_eps", math.Float64bits(2.0 - 1e-12)},
		{"2_0", math.Float64bits(2.0)},
		{"neg_one", math.Float64bits(-1.0)},
		{"neg_1_5", math.Float64bits(-1.5)},
		{"neg_448", math.Float64bits(-448)},
		{"2_127", math.Float64bits(math.Ldexp(1, 127))},
		{"1_5_x_2_127", math.Float64bits(math.Ldexp(1.5, 127))},
		{"2_128", math.Float64bits(math.Ldexp(1, 128))},
		{"max_f64", math.Float64bits(math.MaxFloat64)},
		{"neg_max_f64", math.Float64bits(-math.MaxFloat64)},
		{"pos_inf", math.Float64bits(math.Inf(1))},
		{"neg_inf", math.Float64bits(math.Inf(-1))},
		{"pos_qnan", 0x7ff8000000000000},
		{"neg_qnan", 0xfff8000000000000},
		{"pos_snan", 0x7ff0000000000001},
		{"neg_snan", 0xfff0000000000001},
	}
	return []fp8CrossPairSpec{
		{
			name:     "f16_to_f8E5M2",
			src:      tileir.Float16,
			dst:      tileir.Float8E5M2,
			rounding: "nearest_even",
			lanes: []fp8TypedLane{
				{"pos_zero", 0x0000},
				{"neg_zero", 0x8000},
				{"f16_min_sub", 0x0001},
				{"half_below_sub", uint64(cuda.F16bits(float32(math.Ldexp(1, -17))))},
				{"above_half_sub", uint64(cuda.F16bits(float32(math.Ldexp(1, -17) + math.Ldexp(1, -20))))},
				{"min_sub", uint64(cuda.F16bits(float32(math.Ldexp(1, -16))))},
				{"min_norm", uint64(cuda.F16bits(float32(math.Ldexp(1, -14))))},
				{"one", 0x3c00},
				{"neg_one", 0xbc00},
				{"1_5", 0x3e00},
				{"49152", uint64(cuda.F16bits(49152))},
				{"57344", uint64(cuda.F16bits(57344))},
				{"neg_57344", uint64(cuda.F16bits(-57344))},
				{"61408", uint64(cuda.F16bits(61408))},
				{"61440", uint64(cuda.F16bits(61440))},
				{"neg_61440", uint64(cuda.F16bits(-61440))},
				{"max_f16", 0x7bff},
				{"neg_max_f16", 0xfbff},
				{"pos_inf", 0x7c00},
				{"neg_inf", 0xfc00},
				{"pos_qnan", 0x7e00},
				{"neg_qnan", 0xfe00},
				{"pos_qnan_payload", 0x7e01},
				{"neg_qnan_payload", 0xfe01},
				{"pos_snan", 0x7c01},
				{"neg_snan", 0xfc01},
			},
		},
		{
			name:     "bf16_to_f8E5M2",
			src:      tileir.BFloat16,
			dst:      tileir.Float8E5M2,
			rounding: "nearest_even",
			lanes: []fp8TypedLane{
				{"pos_zero", 0x0000},
				{"neg_zero", 0x8000},
				{"bf16_min_sub", 0x0001},
				{"half_below_sub", uint64(cuda.BF16bits(float32(math.Ldexp(1, -17))))},
				{"above_half_sub", uint64(cuda.BF16bits(float32(math.Ldexp(1, -17) + math.Ldexp(1, -20))))},
				{"min_sub", uint64(cuda.BF16bits(float32(math.Ldexp(1, -16))))},
				{"one", 0x3f80},
				{"neg_one", 0xbf80},
				{"1_5", 0x3fc0},
				{"49152", 0x4740},
				{"57344", 0x4760},
				{"neg_57344", 0xc760},
				{"61184", 0x476f},
				{"61440", 0x4770},
				{"neg_61440", 0xc770},
				{"65536", 0x4780},
				{"neg_65536", 0xc780},
				{"1e6", uint64(cuda.BF16bits(1e6))},
				{"max_bf16", 0x7f7f},
				{"neg_max_bf16", 0xff7f},
				{"pos_inf", 0x7f80},
				{"neg_inf", 0xff80},
				{"pos_qnan", 0x7fc0},
				{"neg_qnan", 0xffc0},
				{"pos_qnan_payload", 0x7fc1},
				{"neg_qnan_payload", 0xffc1},
				{"pos_snan", 0x7f81},
				{"neg_snan", 0xff81},
			},
		},
		{
			name:     "f64_to_f8E5M2",
			src:      tileir.Float64,
			dst:      tileir.Float8E5M2,
			rounding: "nearest_even",
			lanes: []fp8TypedLane{
				{"pos_zero", 0x0000000000000000},
				{"neg_zero", 0x8000000000000000},
				{"f64_min_sub", 0x0000000000000001},
				{"half_below_sub", math.Float64bits(math.Ldexp(1, -17))},
				{"above_half_sub_f64", math.Float64bits(math.Ldexp(1, -17) + math.Ldexp(1, -40))},
				{"min_sub", math.Float64bits(math.Ldexp(1, -16))},
				{"one", math.Float64bits(1.0)},
				{"neg_one", math.Float64bits(-1.0)},
				{"1_5", math.Float64bits(1.5)},
				{"57343", math.Float64bits(57343)},
				{"57344", math.Float64bits(57344)},
				{"57344_plus_eps", math.Float64bits(57344.1)},
				{"61440_minus_eps", math.Float64bits(61440.0 - 1e-6)},
				{"61440", math.Float64bits(61440)},
				{"61440_plus_eps", math.Float64bits(61440.0 + 1e-6)},
				{"neg_61440_m_eps", math.Float64bits(-(61440.0 - 1e-6))},
				{"neg_61440", math.Float64bits(-61440)},
				{"65536", math.Float64bits(65536)},
				{"max_f64", math.Float64bits(math.MaxFloat64)},
				{"neg_max_f64", math.Float64bits(-math.MaxFloat64)},
				{"pos_inf", math.Float64bits(math.Inf(1))},
				{"neg_inf", math.Float64bits(math.Inf(-1))},
				{"pos_qnan", 0x7ff8000000000000},
				{"neg_qnan", 0xfff8000000000000},
				{"pos_qnan_payload", 0x7ff8000000000001},
				{"neg_qnan_payload", 0xfff8000000000001},
				{"pos_snan", 0x7ff0000000000001},
				{"neg_snan", 0xfff0000000000001},
				{"half_next", math.Float64bits(math.Nextafter(0x1p-17, 1))},
				{"neg_half_next", math.Float64bits(-math.Nextafter(0x1p-17, 1))},
				{"even_tie_next", math.Float64bits(math.Nextafter(1.125, 2))},
				{"odd_tie_prev", math.Float64bits(math.Nextafter(1.375, 1))},
			},
		},
		{
			name:     "f64_to_f8E5M2_sticky",
			src:      tileir.Float64,
			dst:      tileir.Float8E5M2,
			rounding: "nearest_even",
			lanes: []fp8TypedLane{
				{"neg_above_half_sub", math.Float64bits(-(0x1p-17 + 0x1p-40))},
				{"neg_half_tie", math.Float64bits(-0x1p-17)},
				{"neg_even_tie_next", math.Float64bits(-math.Nextafter(1.125, 2))},
				{"neg_odd_tie_prev", math.Float64bits(-math.Nextafter(1.375, 1))},
				{"even_tie", math.Float64bits(1.125)},
				{"odd_tie", math.Float64bits(1.375)},
				{"neg_even_tie", math.Float64bits(-1.125)},
				{"neg_odd_tie", math.Float64bits(-1.375)},
			},
		},
		{name: "f8E8M0FNU_to_f8E5M2", src: tileir.Float8E8M0, dst: tileir.Float8E5M2, rounding: "nearest_even", lanes: e8m0Lanes},
		{name: "f8E5M2_to_f16", src: tileir.Float8E5M2, dst: tileir.Float16, rounding: "nearest_even", lanes: e5m2Lanes},
		{name: "f8E5M2_to_bf16", src: tileir.Float8E5M2, dst: tileir.BFloat16, rounding: "nearest_even", lanes: e5m2Lanes},
		{name: "f8E5M2_to_f64", src: tileir.Float8E5M2, dst: tileir.Float64, rounding: "nearest_even", lanes: e5m2Lanes},
		{name: "f8E5M2_to_f8E8M0FNU_zero", src: tileir.Float8E5M2, dst: tileir.Float8E8M0, rounding: "zero", lanes: e5m2Lanes},
		{name: "f8E5M2_to_f8E8M0FNU_posinf", src: tileir.Float8E5M2, dst: tileir.Float8E8M0, rounding: "positive_inf", lanes: e5m2Lanes},
		{name: "f16_to_f8E8M0FNU_zero", src: tileir.Float16, dst: tileir.Float8E8M0, rounding: "zero", lanes: f16ToE8M0Lanes},
		{name: "f16_to_f8E8M0FNU_posinf", src: tileir.Float16, dst: tileir.Float8E8M0, rounding: "positive_inf", lanes: f16ToE8M0Lanes},
		{name: "bf16_to_f8E8M0FNU_zero", src: tileir.BFloat16, dst: tileir.Float8E8M0, rounding: "zero", lanes: bf16ToE8M0Lanes},
		{name: "bf16_to_f8E8M0FNU_posinf", src: tileir.BFloat16, dst: tileir.Float8E8M0, rounding: "positive_inf", lanes: bf16ToE8M0Lanes},
		{name: "f32_to_f8E8M0FNU_zero", src: tileir.Float32, dst: tileir.Float8E8M0, rounding: "zero", lanes: f32ToE8M0Lanes},
		{name: "f32_to_f8E8M0FNU_posinf", src: tileir.Float32, dst: tileir.Float8E8M0, rounding: "positive_inf", lanes: f32ToE8M0Lanes},
		{name: "f64_to_f8E8M0FNU_zero", src: tileir.Float64, dst: tileir.Float8E8M0, rounding: "zero", lanes: f64ToE8M0Lanes},
		{name: "f64_to_f8E8M0FNU_posinf", src: tileir.Float64, dst: tileir.Float8E8M0, rounding: "positive_inf", lanes: f64ToE8M0Lanes},
		{name: "f8E8M0FNU_to_f16", src: tileir.Float8E8M0, dst: tileir.Float16, rounding: "nearest_even", lanes: e8m0Lanes},
		{name: "f8E8M0FNU_to_bf16", src: tileir.Float8E8M0, dst: tileir.BFloat16, rounding: "nearest_even", lanes: e8m0Lanes},
		{name: "f8E8M0FNU_to_f32", src: tileir.Float8E8M0, dst: tileir.Float32, rounding: "nearest_even", lanes: e8m0Lanes},
		{name: "f8E8M0FNU_to_f64", src: tileir.Float8E8M0, dst: tileir.Float64, rounding: "nearest_even", lanes: e8m0Lanes},
	}
}

type fp8E5M2Probe struct {
	label string
	bits  uint32
}

func fp8E5M2RoundtripProbes() []fp8E5M2Probe {
	return []fp8E5M2Probe{
		{"pos_zero", 0x00000000},
		{"neg_zero", 0x80000000},
		{"min_subnormal", math.Float32bits(float32(math.Ldexp(1, -16)))},
		{"neg_min_sub", math.Float32bits(float32(-math.Ldexp(1, -16)))},
		{"half_below_sub", math.Float32bits(float32(math.Ldexp(1, -17)))},
		{"above_half_sub", math.Float32bits(float32(math.Ldexp(1, -17) + math.Ldexp(1, -19)))},
		{"min_normal", math.Float32bits(float32(math.Ldexp(1, -14)))},
		{"one", math.Float32bits(1.0)},
		{"neg_one", math.Float32bits(-1.0)},
		{"1.5", math.Float32bits(1.5)},
		{"49152", math.Float32bits(49152)},
		{"57343", math.Float32bits(57343)},
		{"57344_max", math.Float32bits(57344)},
		{"57344.1", math.Float32bits(57344.1)},
		{"61439", math.Float32bits(61439)},
		{"61440", math.Float32bits(61440)},
		{"61440.1", math.Float32bits(61440.1)},
		{"65536", math.Float32bits(65536)},
		{"1e6", math.Float32bits(1e6)},
		{"max_f32", math.Float32bits(math.MaxFloat32)},
		{"neg_57343", math.Float32bits(-57343)},
		{"neg_57344_min", math.Float32bits(-57344)},
		{"neg_57344.1", math.Float32bits(-57344.1)},
		{"neg_61439", math.Float32bits(-61439)},
		{"neg_61440", math.Float32bits(-61440)},
		{"neg_61440.1", math.Float32bits(-61440.1)},
		{"neg_65536", math.Float32bits(-65536)},
		{"neg_1e6", math.Float32bits(-1e6)},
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
}

func fp8E5M2RoundtripInputs() ([]fp8E5M2Probe, []float32, int) {
	probes := fp8E5M2RoundtripProbes()
	const n = 64
	in32 := make([]float32, n)
	oneIdx := -1
	for i, p := range probes {
		in32[i] = math.Float32frombits(p.bits)
		if p.label == "one" {
			oneIdx = i
		}
	}
	for i := len(probes); i < n; i++ {
		in32[i] = float32(i - len(probes) + 1)
	}
	return probes, in32, oneIdx
}

func TestFP8CrossPairAndE5M2ModulesEncode(t *testing.T) {
	v135 := tileir.BytecodeVersion{Major: 13, Minor: 5}
	for _, spec := range slices.Concat(fp8E4M3CrossPairSpecs(), fp8E5M2E8M0CrossPairSpecs()) {
		mod := buildFP8CrossPairModule(spec, 32)
		if err := mod.CheckOpTableVersion(v135); err != nil {
			t.Errorf("%s CheckOpTableVersion: %v", spec.name, err)
			continue
		}
		if _, err := mod.EncodeBytecodeVersion(v135); err != nil {
			t.Errorf("%s EncodeBytecodeVersion(13.5): %v", spec.name, err)
		}
	}
	for _, neg := range []bool{false, true} {
		mod := buildFP8RoundtripForKindModule("fp8_e5m2_roundtrip", tileir.KindFloat8E5M2, neg, 64)
		if err := mod.CheckOpTableVersion(v135); err != nil {
			t.Fatalf("fp8_e5m2_roundtrip neg=%v CheckOpTableVersion: %v", neg, err)
		}
		if _, err := mod.EncodeBytecodeVersion(v135); err != nil {
			t.Fatalf("fp8_e5m2_roundtrip neg=%v EncodeBytecodeVersion(13.5): %v", neg, err)
		}
	}
}

func sha256Float32s(vals []float32) string {
	h := sha256.New()
	var buf [4]byte
	for _, v := range vals {
		binary.LittleEndian.PutUint32(buf[:], math.Float32bits(v))
		h.Write(buf[:])
	}
	return fmt.Sprintf("%x", h.Sum(nil))
}

func formatFloatKindHex(k tileir.TypeKind, raw uint64) string {
	switch k {
	case tileir.KindFloat8E4M3, tileir.KindFloat8E5M2, tileir.KindFloat8E8M0:
		return fmt.Sprintf("0x%02x", uint8(raw))
	case tileir.KindFloat16, tileir.KindBFloat16:
		return fmt.Sprintf("0x%04x", uint16(raw))
	case tileir.KindFloat32:
		return fmt.Sprintf("0x%08x", uint32(raw))
	case tileir.KindFloat64:
		return fmt.Sprintf("0x%016x", raw)
	default:
		return fmt.Sprintf("0x%x", raw)
	}
}

func allocAndRunPairKernel(ctx context.Context, dev *cuda.Device, stream *cuda.Stream, fn *cuda.Kernel, spec fp8CrossPairSpec, n int) ([]uint64, error) {
	inLanes := make([]uint64, n)
	for i, l := range spec.lanes {
		inLanes[i] = l.bits
	}
	var argIn, argOut any
	var copyIn func() error
	var copyOut func() ([]uint64, error)
	var frees []func() error
	defer func() {
		for _, f := range frees {
			_ = f()
		}
	}()

	switch spec.src.Kind() {
	case tileir.KindFloat8E4M3, tileir.KindFloat8E5M2, tileir.KindFloat8E8M0:
		buf := make([]uint8, n)
		for i := range inLanes {
			buf[i] = uint8(inLanes[i])
		}
		d, err := cuda.Alloc[uint8](dev, n)
		if err != nil {
			return nil, err
		}
		frees = append(frees, d.Close)
		argIn = d
		copyIn = func() error { return d.CopyFromHost(buf) }
	case tileir.KindFloat16, tileir.KindBFloat16:
		buf := make([]uint16, n)
		for i := range inLanes {
			buf[i] = uint16(inLanes[i])
		}
		d, err := cuda.Alloc[uint16](dev, n)
		if err != nil {
			return nil, err
		}
		frees = append(frees, d.Close)
		argIn = d
		copyIn = func() error { return d.CopyFromHost(buf) }
	case tileir.KindFloat32:
		buf := make([]float32, n)
		for i := range inLanes {
			buf[i] = math.Float32frombits(uint32(inLanes[i]))
		}
		d, err := cuda.Alloc[float32](dev, n)
		if err != nil {
			return nil, err
		}
		frees = append(frees, d.Close)
		argIn = d
		copyIn = func() error { return d.CopyFromHost(buf) }
	case tileir.KindFloat64:
		buf := make([]float64, n)
		for i := range inLanes {
			buf[i] = math.Float64frombits(inLanes[i])
		}
		d, err := cuda.Alloc[float64](dev, n)
		if err != nil {
			return nil, err
		}
		frees = append(frees, d.Close)
		argIn = d
		copyIn = func() error { return d.CopyFromHost(buf) }
	default:
		return nil, fmt.Errorf("unsupported pair src %v", spec.src)
	}

	switch spec.dst.Kind() {
	case tileir.KindFloat8E4M3, tileir.KindFloat8E5M2, tileir.KindFloat8E8M0:
		d, err := cuda.Alloc[uint8](dev, n)
		if err != nil {
			return nil, err
		}
		frees = append(frees, d.Close)
		poison := make([]uint8, n)
		for i := range poison {
			poison[i] = 0xa5
		}
		if err := dev.WithContext(func() error { return d.CopyFromHost(poison) }); err != nil {
			return nil, err
		}
		argOut = d
		copyOut = func() ([]uint64, error) {
			got := make([]uint8, n)
			if err := d.CopyToHost(got); err != nil {
				return nil, err
			}
			res := make([]uint64, n)
			for i, v := range got {
				res[i] = uint64(v)
			}
			return res, nil
		}
	case tileir.KindFloat16, tileir.KindBFloat16:
		d, err := cuda.Alloc[uint16](dev, n)
		if err != nil {
			return nil, err
		}
		frees = append(frees, d.Close)
		poison := make([]uint16, n)
		for i := range poison {
			poison[i] = 0xbeef
		}
		if err := dev.WithContext(func() error { return d.CopyFromHost(poison) }); err != nil {
			return nil, err
		}
		argOut = d
		copyOut = func() ([]uint64, error) {
			got := make([]uint16, n)
			if err := d.CopyToHost(got); err != nil {
				return nil, err
			}
			res := make([]uint64, n)
			for i, v := range got {
				res[i] = uint64(v)
			}
			return res, nil
		}
	case tileir.KindFloat32:
		d, err := cuda.Alloc[float32](dev, n)
		if err != nil {
			return nil, err
		}
		frees = append(frees, d.Close)
		poison := make([]float32, n)
		for i := range poison {
			poison[i] = math.Float32frombits(0x7fc0beef)
		}
		if err := dev.WithContext(func() error { return d.CopyFromHost(poison) }); err != nil {
			return nil, err
		}
		argOut = d
		copyOut = func() ([]uint64, error) {
			got := make([]float32, n)
			if err := d.CopyToHost(got); err != nil {
				return nil, err
			}
			res := make([]uint64, n)
			for i, v := range got {
				res[i] = uint64(math.Float32bits(v))
			}
			return res, nil
		}
	case tileir.KindFloat64:
		d, err := cuda.Alloc[float64](dev, n)
		if err != nil {
			return nil, err
		}
		frees = append(frees, d.Close)
		poison := make([]float64, n)
		for i := range poison {
			poison[i] = math.Float64frombits(0x7ff8deadbeefcafe)
		}
		if err := dev.WithContext(func() error { return d.CopyFromHost(poison) }); err != nil {
			return nil, err
		}
		argOut = d
		copyOut = func() ([]uint64, error) {
			got := make([]float64, n)
			if err := d.CopyToHost(got); err != nil {
				return nil, err
			}
			res := make([]uint64, n)
			for i, v := range got {
				res[i] = math.Float64bits(v)
			}
			return res, nil
		}
	default:
		return nil, fmt.Errorf("unsupported pair dst %v", spec.dst)
	}

	if err := dev.WithContext(copyIn); err != nil {
		return nil, err
	}
	if err := cuda.OwnedKernel(fn).Grid(1, 1, 1).Block(1, 1, 1).On(stream).Launch(argIn, argOut); err != nil {
		return nil, err
	}
	syncCtx, stopSync := context.WithTimeout(ctx, 15*time.Second)
	defer stopSync()
	if err := stream.Synchronize(syncCtx); err != nil {
		return nil, err
	}
	var out []uint64
	if err := dev.WithContext(func() error {
		var err error
		out, err = copyOut()
		return err
	}); err != nil {
		return nil, err
	}
	return out, nil
}

// TestFP8CrossPairsAndE5M2Device measures all remaining cross-type ftof pairs
// touching f8E4M3FN plus f32 <-> f8E5M2 roundtrip and 256-code decode on GB10.
func TestFP8CrossPairsAndE5M2Device(t *testing.T) {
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

	tryAssemble := func(mod *tileir.Module, entry string) (*cuda.Kernel, string, error) {
		bc, err := mod.EncodeBytecodeVersion(chosen)
		if err != nil {
			return nil, "encode", err
		}
		res, err := tileir.Assemble(ctx, bc, tileir.WithGPUName(target))
		if err != nil {
			return nil, "tileiras", err
		}
		info, err := kernel.ParseCUBIN(res.CUBIN)
		if err != nil {
			return nil, "cubin", err
		}
		if info.Arch != target || !slices.Contains(info.Symbols, entry) {
			return nil, "cubin", fmt.Errorf("arch=%q symbols=%v, want arch=%q entry=%q", info.Arch, info.Symbols, target, entry)
		}
		cmod, err := cuda.LoadModule(dev, res.CUBIN)
		if err != nil {
			return nil, "load", err
		}
		t.Cleanup(func() {
			if err := cmod.Close(); err != nil {
				t.Errorf("cmod.Close(%s): %v", entry, err)
			}
		})
		fn, err := cmod.Function(entry)
		if err != nil {
			return nil, "function", err
		}
		return fn, "", nil
	}

	t.Run("e4m3_cross_pairs", func(t *testing.T) {
		const n = 32
		for _, spec := range fp8E4M3CrossPairSpecs() {
			mod := buildFP8CrossPairModule(spec, int64(n))
			fn, stage, aerr := tryAssemble(mod, spec.name)
			if aerr != nil {
				t.Errorf("pair=%s assemble (%s) failed: %v", spec.name, stage, aerr)
				continue
			}
			out, rerr := allocAndRunPairKernel(ctx, dev, stream, fn, spec, n)
			if rerr != nil {
				t.Errorf("pair=%s launch/run failed: %v", spec.name, rerr)
				continue
			}
			for i, l := range spec.lanes {
				t.Logf("PROBE_E4M3_PAIR_DEV pair=%s idx=%02d label=%-18s in=%s dev=%s",
					spec.name, i, l.label, formatFloatKindHex(spec.src.Kind(), l.bits), formatFloatKindHex(spec.dst.Kind(), out[i]))
			}
		}
	})

	t.Run("e5m2_e8m0_cross_pairs", func(t *testing.T) {
		const n = 32
		for _, spec := range fp8E5M2E8M0CrossPairSpecs() {
			mod := buildFP8CrossPairModule(spec, int64(n))
			fn, stage, aerr := tryAssemble(mod, spec.name)
			if aerr != nil {
				t.Errorf("pair=%s assemble (%s) failed: %v", spec.name, stage, aerr)
				continue
			}
			out, rerr := allocAndRunPairKernel(ctx, dev, stream, fn, spec, n)
			if rerr != nil {
				t.Errorf("pair=%s launch/run failed: %v", spec.name, rerr)
				continue
			}
			for i, l := range spec.lanes {
				t.Logf("PROBE_FP8_PAIR_DEV pair=%s idx=%02d label=%-18s in=%s dev=%s",
					spec.name, i, l.label, formatFloatKindHex(spec.src.Kind(), l.bits), formatFloatKindHex(spec.dst.Kind(), out[i]))
			}
		}
	})

	t.Run("e5m2_roundtrip_on_device", func(t *testing.T) {
		const n = 64
		probes, in32, oneIdx := fp8E5M2RoundtripInputs()
		modOK := buildFP8RoundtripForKindModule("fp8_e5m2_roundtrip", tileir.KindFloat8E5M2, false, int64(n))
		modMut := buildFP8RoundtripForKindModule("fp8_e5m2_roundtrip", tileir.KindFloat8E5M2, true, int64(n))
		fnOK, stage, err := tryAssemble(modOK, "fp8_e5m2_roundtrip")
		if err != nil {
			t.Errorf("e5m2_roundtrip %s failed: %v", stage, err)
			return
		}
		fnMut, stage, err := tryAssemble(modMut, "fp8_e5m2_roundtrip")
		if err != nil {
			t.Errorf("e5m2_roundtrip negf %s failed: %v", stage, err)
			return
		}

		dIn, err := cuda.Alloc[float32](dev, n)
		if err != nil {
			t.Errorf("alloc dIn: %v", err)
			return
		}
		t.Cleanup(func() { _ = dIn.Close() })
		dOut8, err := cuda.Alloc[uint8](dev, n)
		if err != nil {
			t.Errorf("alloc dOut8: %v", err)
			return
		}
		t.Cleanup(func() { _ = dOut8.Close() })
		dOut32, err := cuda.Alloc[float32](dev, n)
		if err != nil {
			t.Errorf("alloc dOut32: %v", err)
			return
		}
		t.Cleanup(func() { _ = dOut32.Close() })

		if err := dev.WithContext(func() error { return dIn.CopyFromHost(in32) }); err != nil {
			t.Errorf("copy dIn: %v", err)
			return
		}
		runRT := func(fn *cuda.Kernel) ([]uint8, []float32, error) {
			poison8 := make([]uint8, n)
			for i := range poison8 {
				poison8[i] = 0xa5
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
				return nil, nil, err
			}
			if err := cuda.OwnedKernel(fn).Grid(1, 1, 1).Block(1, 1, 1).On(stream).Launch(dIn, dOut8, dOut32); err != nil {
				return nil, nil, err
			}
			syncCtx, stopSync := context.WithTimeout(ctx, 15*time.Second)
			defer stopSync()
			if err := stream.Synchronize(syncCtx); err != nil {
				return nil, nil, err
			}
			out8 := make([]uint8, n)
			out32 := make([]float32, n)
			if err := dev.WithContext(func() error {
				if err := dOut8.CopyToHost(out8); err != nil {
					return err
				}
				return dOut32.CopyToHost(out32)
			}); err != nil {
				return nil, nil, err
			}
			return out8, out32, nil
		}

		devOut8, devOut32, err := runRT(fnOK)
		if err != nil {
			t.Errorf("run fp8_e5m2_roundtrip: %v", err)
			return
		}
		mut8, mut32, err := runRT(fnMut)
		if err != nil {
			t.Errorf("run fp8_e5m2_roundtrip negf: %v", err)
			return
		}

		if err := cudatest.Assert(
			cudatest.Planted{
				Site: "fp8_e5m2_roundtrip negf before ftof",
				Reported: func() int {
					if devOut32[oneIdx] != mut32[oneIdx] {
						return 1
					}
					return 0
				}(),
				Ran: true,
			},
			cudatest.Adjacent{
				Site: "fp8_e5m2_roundtrip normal pos_zero",
				Reported: func() int {
					if devOut8[0] != 0x00 {
						return 1
					}
					return 0
				}(),
				Ran: true,
			},
			cudatest.Executed{
				Site:      "fp8_e5m2_roundtrip negf patch",
				Predicted: sha256Float32s([]float32{-1.0}),
				Why:       "inserting negf before ftof negates input 1.0 to -1.0 (0xbc -> -1.0)",
				Unpatched: sha256Float32s([]float32{devOut32[oneIdx]}),
				Patched:   sha256Float32s([]float32{mut32[oneIdx]}),
				Ran:       true,
			},
		); err != nil {
			t.Errorf("cudaliveness.Assert: %v (mut8=0x%02x mut32=%v)", err, mut8[oneIdx], mut32[oneIdx])
		}

		for i, p := range probes {
			want8 := cuda.E5M2bits(in32[i])
			want32FromDev8 := cuda.E5M2frombits(devOut8[i])
			got32Bits := math.Float32bits(devOut32[i])
			t.Logf("PROBE_E5M2[%02d] %-18s in32=0x%08x dev_e5m2=0x%02x want_sat=0x%02x dev_f32=0x%08x (%g)",
				i, p.label, p.bits, devOut8[i], want8, got32Bits, devOut32[i])
			if devOut8[i] != want8 {
				t.Errorf("PROBE_E5M2[%02d] %s: dev_e5m2=0x%02x != cuda=0x%02x", i, p.label, devOut8[i], want8)
			}
			if math.IsNaN(float64(want32FromDev8)) {
				if !math.IsNaN(float64(devOut32[i])) || math.Signbit(float64(devOut32[i])) {
					t.Errorf("PROBE_E5M2[%02d] %s: dev_f32=0x%08x (%v), want positive NaN for e5m2=0x%02x", i, p.label, got32Bits, devOut32[i], devOut8[i])
				}
			} else if got32Bits != math.Float32bits(want32FromDev8) {
				t.Errorf("PROBE_E5M2[%02d] %s: dev_f32=0x%08x (%g) != E5M2frombits(0x%02x)=0x%08x (%g)",
					i, p.label, got32Bits, devOut32[i], devOut8[i], math.Float32bits(want32FromDev8), want32FromDev8)
			}
		}
	})

	t.Run("e5m2_decode256", func(t *testing.T) {
		const n = 256
		mod := buildFP8CrossPairModule(fp8CrossPairSpec{
			name:     "fp8_e5m2_decode256",
			src:      tileir.Float8E5M2,
			dst:      tileir.Float32,
			rounding: "nearest_even",
		}, int64(n))

		kfn, stage, err := tryAssemble(mod, "fp8_e5m2_decode256")
		if err != nil {
			t.Errorf("e5m2_decode256 %s failed: %v", stage, err)
			return
		}
		dAll8, err := cuda.Alloc[uint8](dev, n)
		if err != nil {
			t.Errorf("alloc dAll8: %v", err)
			return
		}
		t.Cleanup(func() { _ = dAll8.Close() })
		dAll32, err := cuda.Alloc[float32](dev, n)
		if err != nil {
			t.Errorf("alloc dAll32: %v", err)
			return
		}
		t.Cleanup(func() { _ = dAll32.Close() })
		allCodes := make([]uint8, n)
		for i := range allCodes {
			allCodes[i] = uint8(i)
		}
		if err := dev.WithContext(func() error { return dAll8.CopyFromHost(allCodes) }); err != nil {
			t.Errorf("copy dAll8: %v", err)
			return
		}
		if err := cuda.OwnedKernel(kfn).Grid(1, 1, 1).Block(1, 1, 1).On(stream).Launch(dAll8, dAll32); err != nil {
			t.Errorf("launch e5m2_decode256: %v", err)
			return
		}
		syncCtx, stopSync := context.WithTimeout(ctx, 15*time.Second)
		defer stopSync()
		if err := stream.Synchronize(syncCtx); err != nil {
			t.Errorf("sync e5m2_decode256: %v", err)
			return
		}
		devDec := make([]float32, n)
		if err := dev.WithContext(func() error { return dAll32.CopyToHost(devDec) }); err != nil {
			t.Errorf("copy dAll32: %v", err)
			return
		}
		exact := 0
		for b := range n {
			want := cuda.E5M2frombits(uint8(b))
			gotBits := math.Float32bits(devDec[b])
			wantBits := math.Float32bits(want)
			if gotBits == wantBits {
				exact++
			}
			isSpec := (b >= 0x78 && b <= 0x7f) || (b >= 0xf8 && b <= 0xff)
			if isSpec || gotBits != wantBits {
				t.Logf("DECODE256_E5M2 code=0x%02x dev_f32=0x%08x (%g) cuda=0x%08x (%g) exact=%v",
					b, gotBits, devDec[b], wantBits, want, gotBits == wantBits)
			}
			if (b & 0x7f) > 0x7c {
				// GB10 cuda_tile.ftof decodes all 6 E5M2 NaN codes (including negative NaN 0xfd..0xff)
				// to positive canonical quiet NaN (0x7fffffff).
				if !math.IsNaN(float64(devDec[b])) || math.Signbit(float64(devDec[b])) {
					t.Errorf("DECODE256_E5M2 code=0x%02x: dev_f32=0x%08x (%v), want positive NaN", b, gotBits, devDec[b])
				}
			} else if gotBits != wantBits {
				t.Errorf("DECODE256_E5M2 code=0x%02x: dev_f32=0x%08x (%g) != cuda=0x%08x (%g)", b, gotBits, devDec[b], wantBits, want)
			}
		}
		t.Logf("DECODE256_E5M2 summary: exact_bit_matches=%d/256", exact)
	})

	t.Run("e5m2_view_padding_on_device", func(t *testing.T) {
		runPad := func(entry, padding string, inLen int64) []uint8 {
			mod := buildE5M2ViewPadModule(entry, padding, inLen)
			kfn, stage, err := tryAssemble(mod, entry)
			if err != nil {
				t.Fatalf("%s %s failed: %v", entry, stage, err)
			}
			dIn, err := cuda.Alloc[uint8](dev, 8)
			if err != nil {
				t.Fatalf("alloc dIn: %v", err)
			}
			t.Cleanup(func() { _ = dIn.Close() })
			dOut, err := cuda.Alloc[uint8](dev, 8)
			if err != nil {
				t.Fatalf("alloc dOut: %v", err)
			}
			t.Cleanup(func() { _ = dOut.Close() })
			inBytes := []uint8{0x3c, 0x40, 0x55, 0x55, 0x55, 0x55, 0x55, 0x55}
			outPoison := []uint8{0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa}
			if err := dev.WithContext(func() error {
				if err := dIn.CopyFromHost(inBytes); err != nil {
					return err
				}
				return dOut.CopyFromHost(outPoison)
			}); err != nil {
				t.Fatalf("copy in: %v", err)
			}
			if err := cuda.OwnedKernel(kfn).Grid(1, 1, 1).Block(1, 1, 1).On(stream).Launch(dIn, dOut); err != nil {
				t.Fatalf("launch %s: %v", entry, err)
			}
			syncCtx, stopSync := context.WithTimeout(ctx, 15*time.Second)
			defer stopSync()
			if err := stream.Synchronize(syncCtx); err != nil {
				t.Fatalf("sync %s: %v", entry, err)
			}
			got := make([]uint8, 8)
			if err := dev.WithContext(func() error { return dOut.CopyToHost(got) }); err != nil {
				t.Fatalf("copy out: %v", err)
			}
			return got
		}
		gotPos := runPad("e5m2_pad_pos_inf", tileir.PadPosInf, 2)
		gotNeg := runPad("e5m2_pad_neg_inf", tileir.PadNegInf, 2)
		gotCtrl := runPad("e5m2_pad_pos_ctrl", tileir.PadPosInf, 4)
		t.Logf("E5M2_VIEW_PAD_DEV pos_inf=0x%02x neg_inf=0x%02x inbounds=[0x%02x, 0x%02x]",
			gotPos[2], gotNeg[2], gotPos[0], gotPos[1])
		if gotPos[0] != 0x3c || gotPos[1] != 0x40 || gotPos[2] != 0x7c || gotPos[3] != 0x7c {
			t.Errorf("e5m2 PadPosInf got %#v, want [0x3c, 0x40, 0x7c, 0x7c]", gotPos[:4])
		}
		if gotNeg[0] != 0x3c || gotNeg[1] != 0x40 || gotNeg[2] != 0xfc || gotNeg[3] != 0xfc {
			t.Errorf("e5m2 PadNegInf got %#v, want [0x3c, 0x40, 0xfc, 0xfc]", gotNeg[:4])
		}
		if err := cudatest.Assert(
			cudatest.Planted{
				Site:     "e5m2_pad_pos_inf OOB lane[2] vs in-bounds control",
				Reported: btoi(gotPos[2] != gotCtrl[2]),
				Ran:      true,
			},
			cudatest.Adjacent{
				Site:     "e5m2_pad_pos_inf untouched byte[4] poison",
				Reported: btoi(gotPos[4] != 0xaa),
				Ran:      true,
			},
			cudatest.Executed{
				Site:      "e5m2_pad_pos_inf extent 2->4 control",
				Predicted: fmt.Sprintf("%x", sha256.Sum256([]byte{0x3c, 0x40, 0x55, 0x55})),
				Why:       "widening tensor_view extent from 2 to 4 exposes in-bounds bytes 0x55 instead of IEEE +Inf 0x7c",
				Unpatched: fmt.Sprintf("%x", sha256.Sum256(gotPos[:4])),
				Patched:   fmt.Sprintf("%x", sha256.Sum256(gotCtrl[:4])),
				Ran:       true,
			},
		); err != nil {
			t.Errorf("e5m2_pad_pos_inf cudatest.Assert: %v", err)
		}
	})
}

func buildE5M2ViewPadModule(name, padding string, inLen int64) *tileir.Module {
	ptr := tileir.NewTile(nil, tileir.NewPointer(tileir.Float8E5M2))
	i32 := tileir.NewTile(nil, tileir.Int32)
	tvIn := &tileir.TensorViewType{Shape: []int64{inLen}, Strides: []int64{1}, ElementType: tileir.Float8E5M2}
	pvIn := &tileir.PartitionViewType{TileShape: []int64{4}, Padding: padding, View: tvIn}
	tvOut := &tileir.TensorViewType{Shape: []int64{4}, Strides: []int64{1}, ElementType: tileir.Float8E5M2}
	pvOut := &tileir.PartitionViewType{TileShape: []int64{4}, View: tvOut}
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
	op("make_tensor_view", tvIn, []string{"%tvin"}, []string{"%in"}, "")
	op("make_partition_view", pvIn, []string{"%pvin"}, []string{"%tvin"}, "")
	op("make_tensor_view", tvOut, []string{"%tvout"}, []string{"%out"}, "")
	op("make_partition_view", pvOut, []string{"%pvout"}, []string{"%tvout"}, "")
	op("load_view_tko", tileir.NewFunction(nil, []tileir.Type{pvIn.TileType(), tileir.Token}), []string{"%tile", "%t1"}, []string{"%pvin", "%c0", "%t0"}, weak)
	op("store_view_tko", tileir.Token, []string{"%t2"}, []string{"%tile", "%pvout", "%c0", "%t1"}, weak)
	op("return", nil, nil, nil, "")
	return &tileir.Module{Name: name + "_mod", Producer: "lib/nvidia/x/tileir", Functions: []*tileir.Function{fn}}
}

type fp8ItofSpec struct {
	name       string
	src        tileir.PrimitiveType
	dst        tileir.PrimitiveType
	signedness string
	lanes      []fp8TypedLane
}

func buildFP8ItofModule(spec fp8ItofSpec, doubleBeforeConvert bool, n int64) *tileir.Module {
	shape := []int64{n}
	ptrSrc := tileir.NewTile(nil, tileir.NewPointer(spec.src))
	ptrDst := tileir.NewTile(nil, tileir.NewPointer(spec.dst))
	vPtrSrc := tileir.NewTile(shape, tileir.NewPointer(spec.src))
	vPtrDst := tileir.NewTile(shape, tileir.NewPointer(spec.dst))
	vi64 := tileir.NewTile(shape, tileir.Int64)
	vSrc := tileir.NewTile(shape, spec.src)
	vDst := tileir.NewTile(shape, spec.dst)
	const weak = "{memory_ordering_semantics = weak}"
	itofAttr := fmt.Sprintf("{signedness = %s, rounding_mode = nearest_even}", spec.signedness)

	fn := &tileir.Function{
		Name:  spec.name,
		Entry: true,
		Params: []*tileir.Param{
			{Name: "%in", TypeVal: ptrSrc, Type: ptrSrc.String()},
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
	op("iota", vi64, []string{"%idx"}, nil, "")

	op("reshape", tileir.NewTile([]int64{1}, tileir.NewPointer(spec.src)), []string{"%i1"}, []string{"%in"}, "")
	op("broadcast", vPtrSrc, []string{"%ib"}, []string{"%i1"}, "")
	op("offset", vPtrSrc, []string{"%ip"}, []string{"%ib", "%idx"}, "")

	op("reshape", tileir.NewTile([]int64{1}, tileir.NewPointer(spec.dst)), []string{"%o1"}, []string{"%out"}, "")
	op("broadcast", vPtrDst, []string{"%ob"}, []string{"%o1"}, "")
	op("offset", vPtrDst, []string{"%op"}, []string{"%ob", "%idx"}, "")

	op("load_ptr_tko", tileir.NewFunction(nil, []tileir.Type{vSrc, tileir.Token}), []string{"%in_tile", "%t1"}, []string{"%ip", "%t0"}, weak)
	srcTile := "%in_tile"
	if doubleBeforeConvert {
		op("addi", vSrc, []string{"%in_dbl"}, []string{"%in_tile", "%in_tile"}, "{overflow = none}")
		srcTile = "%in_dbl"
	}
	op("itof", vDst, []string{"%out_tile"}, []string{srcTile}, itofAttr)
	op("store_ptr_tko", tileir.Token, []string{"%t2"}, []string{"%op", "%out_tile", "%t1"}, weak)
	op("return", nil, nil, nil, "")
	return &tileir.Module{Name: spec.name + "_mod", Producer: "lib/nvidia/x/tileir", Functions: []*tileir.Function{fn}}
}

func fp8ItofSpecs() []fp8ItofSpec {
	s8 := []fp8TypedLane{
		{"zero", 0},
		{"one", 1},
		{"neg_one", uint64(uint8(0xff))},
		{"two", 2},
		{"neg_two", uint64(uint8(0xfe))},
		{"15", 15},
		{"16", 16},
		{"17", 17},
		{"31", 31},
		{"33", 33},
		{"64", 64},
		{"120", 120},
		{"127_max_s8", 127},
		{"neg_64", uint64(uint8(0xc0))},
		{"neg_127", uint64(uint8(0x81))},
		{"neg_128_min_s8", uint64(uint8(0x80))},
	}
	u8 := []fp8TypedLane{
		{"zero", 0},
		{"one", 1},
		{"two", 2},
		{"15", 15},
		{"17", 17},
		{"33", 33},
		{"127", 127},
		{"128", 128},
		{"240", 240},
		{"247", 247},
		{"248", 248},
		{"249", 249},
		{"255_max_u8", 255},
	}
	s16 := []fp8TypedLane{
		{"zero", 0},
		{"one", 1},
		{"neg_one", uint64(uint16(0xffff))},
		{"240", 240},
		{"248", 248},
		{"447", 447},
		{"448_e4m3_max", 448},
		{"449_over_e4m3", 449},
		{"464", 464},
		{"465", 465},
		{"512", 512},
		{"neg_448", uint64(uint16(0xfe40))},
		{"neg_449", uint64(uint16(0xfe3f))},
		{"neg_512", uint64(uint16(0xfe00))},
		{"32767_max_s16", 32767},
		{"neg_32768_min_s16", uint64(uint16(0x8000))},
	}
	u16 := []fp8TypedLane{
		{"zero", 0},
		{"one", 1},
		{"447", 447},
		{"448_e4m3_max", 448},
		{"449_over_e4m3", 449},
		{"464", 464},
		{"512", 512},
		{"57343", 57343},
		{"57344_e5m2_max", 57344},
		{"59391", 59391},
		{"59392", 59392},
		{"61439", 61439},
		{"61440_e5m2_tie_inf", 61440},
		{"61441", 61441},
		{"65535_max_u16", 65535},
	}
	s32 := []fp8TypedLane{
		{"zero", 0},
		{"one", 1},
		{"neg_one", uint64(uint32(0xffffffff))},
		{"448_e4m3_max", 448},
		{"449_over_e4m3", 449},
		{"neg_448", uint64(uint32(0xfffffe40))},
		{"neg_449", uint64(uint32(0xfffffe3f))},
		{"57343", 57343},
		{"57344_e5m2_max", 57344},
		{"61439", 61439},
		{"61440", 61440},
		{"65536", 65536},
		{"neg_57344", uint64(uint32(0xffff2000))},
		{"neg_61439", uint64(uint32(0xffff1001))},
		{"neg_61440", uint64(uint32(0xffff1000))},
		{"neg_65536", uint64(uint32(0xffff0000))},
		{"1e6", 1000000},
		{"neg_1e6", uint64(uint32(0xfff0bdc0))},
		{"max_s32", 0x7fffffff},
		{"min_s32", 0x80000000},
	}
	u32 := []fp8TypedLane{
		{"zero", 0},
		{"one", 1},
		{"448", 448},
		{"449", 449},
		{"57344", 57344},
		{"61439", 61439},
		{"61440", 61440},
		{"65536", 65536},
		{"1e6", 1000000},
		{"max_s32", 0x7fffffff},
		{"2_31", 0x80000000},
		{"max_u32", 0xffffffff},
	}
	s64 := []fp8TypedLane{
		{"zero", 0},
		{"one", 1},
		{"neg_one", 0xffffffffffffffff},
		{"448", 448},
		{"449", 449},
		{"neg_448", uint64(^uint64(448) + 1)},
		{"neg_449", uint64(^uint64(449) + 1)},
		{"57344", 57344},
		{"61439", 61439},
		{"61440", 61440},
		{"65536", 65536},
		{"neg_57344", uint64(^uint64(57344) + 1)},
		{"neg_61439", uint64(^uint64(61439) + 1)},
		{"neg_61440", uint64(^uint64(61440) + 1)},
		{"max_s64", 0x7fffffffffffffff},
		{"min_s64", 0x8000000000000000},
	}
	u64 := []fp8TypedLane{
		{"zero", 0},
		{"one", 1},
		{"448", 448},
		{"449", 449},
		{"57344", 57344},
		{"61439", 61439},
		{"61440", 61440},
		{"65536", 65536},
		{"max_s64", 0x7fffffffffffffff},
		{"2_63", 0x8000000000000000},
		{"max_u64", 0xffffffffffffffff},
	}

	var out []fp8ItofSpec
	for _, dst := range []struct {
		p   tileir.PrimitiveType
		tag string
	}{
		{tileir.Float8E4M3, "f8E4M3FN"},
		{tileir.Float8E5M2, "f8E5M2"},
	} {
		out = append(out,
			fp8ItofSpec{"itof_s8_to_" + dst.tag, tileir.Int8, dst.p, "signed", s8},
			fp8ItofSpec{"itof_u8_to_" + dst.tag, tileir.Int8, dst.p, "unsigned", u8},
			fp8ItofSpec{"itof_s16_to_" + dst.tag, tileir.Int16, dst.p, "signed", s16},
			fp8ItofSpec{"itof_u16_to_" + dst.tag, tileir.Int16, dst.p, "unsigned", u16},
			fp8ItofSpec{"itof_s32_to_" + dst.tag, tileir.Int32, dst.p, "signed", s32},
			fp8ItofSpec{"itof_u32_to_" + dst.tag, tileir.Int32, dst.p, "unsigned", u32},
			fp8ItofSpec{"itof_s64_to_" + dst.tag, tileir.Int64, dst.p, "signed", s64},
			fp8ItofSpec{"itof_u64_to_" + dst.tag, tileir.Int64, dst.p, "unsigned", u64},
		)
	}
	return out
}

func itofLaneFloat32(srcKind tileir.TypeKind, signedness string, raw uint64) float32 {
	if signedness == "signed" {
		var s int64
		switch srcKind {
		case tileir.KindInt8:
			s = int64(int8(raw))
		case tileir.KindInt16:
			s = int64(int16(raw))
		case tileir.KindInt32:
			s = int64(int32(raw))
		case tileir.KindInt64:
			s = int64(raw)
		}
		return float32(float64(s))
	}
	switch srcKind {
	case tileir.KindInt8:
		return float32(uint8(raw))
	case tileir.KindInt16:
		return float32(uint16(raw))
	case tileir.KindInt32:
		return float32(uint32(raw))
	case tileir.KindInt64:
		return float32(float64(raw))
	}
	return 0
}

func TestFP8ItofModulesEncode(t *testing.T) {
	v132 := tileir.BytecodeVersion{Major: 13, Minor: 2}
	v135 := tileir.BytecodeVersion{Major: 13, Minor: 5}
	for _, spec := range fp8ItofSpecs() {
		mod := buildFP8ItofModule(spec, false, 32)
		if err := mod.CheckOpTableVersion(v132); err != nil {
			t.Errorf("%s CheckOpTableVersion(13.2): %v", spec.name, err)
			continue
		}
		if _, err := mod.EncodeBytecodeVersion(v132); err != nil {
			t.Errorf("%s EncodeBytecodeVersion(13.2): %v", spec.name, err)
		}
		if _, err := mod.EncodeBytecodeVersion(v135); err != nil {
			t.Errorf("%s EncodeBytecodeVersion(13.5): %v", spec.name, err)
		}
	}
	for _, pad := range []string{tileir.PadPosInf, tileir.PadNegInf} {
		m := buildE5M2ViewPadModule("e5m2_pad_"+pad, pad, 2)
		for _, v := range tileir.ASTBytecodeVersions() {
			bc, err := m.EncodeBytecodeVersion(v)
			if err != nil {
				t.Fatalf("e5m2_pad_%s encode %s: %v", pad, v, err)
			}
			bm, err := tileir.DecodeBytecodeBytes(bc)
			if err != nil || bm.Functions[0].BodyDecodeError != nil {
				t.Fatalf("e5m2_pad_%s decode %s: %v, %v", pad, v, err, bm.Functions[0].BodyDecodeError)
			}
		}
	}
}

func allocAndRunItofKernel(ctx context.Context, dev *cuda.Device, stream *cuda.Stream, fn *cuda.Kernel, srcKind tileir.TypeKind, lanes []fp8TypedLane, n int) ([]uint8, error) {
	inLanes := make([]uint64, n)
	for i, l := range lanes {
		inLanes[i] = l.bits
	}
	var argIn any
	var copyIn func() error
	var frees []func() error
	defer func() {
		for _, f := range frees {
			_ = f()
		}
	}()

	switch srcKind {
	case tileir.KindInt8:
		buf := make([]uint8, n)
		for i, v := range inLanes {
			buf[i] = uint8(v)
		}
		d, err := cuda.Alloc[uint8](dev, n)
		if err != nil {
			return nil, err
		}
		frees = append(frees, d.Close)
		argIn = d
		copyIn = func() error { return d.CopyFromHost(buf) }
	case tileir.KindInt16:
		buf := make([]uint16, n)
		for i, v := range inLanes {
			buf[i] = uint16(v)
		}
		d, err := cuda.Alloc[uint16](dev, n)
		if err != nil {
			return nil, err
		}
		frees = append(frees, d.Close)
		argIn = d
		copyIn = func() error { return d.CopyFromHost(buf) }
	case tileir.KindInt32:
		buf := make([]uint32, n)
		for i, v := range inLanes {
			buf[i] = uint32(v)
		}
		d, err := cuda.Alloc[uint32](dev, n)
		if err != nil {
			return nil, err
		}
		frees = append(frees, d.Close)
		argIn = d
		copyIn = func() error { return d.CopyFromHost(buf) }
	case tileir.KindInt64:
		buf := make([]uint64, n)
		copy(buf, inLanes)
		d, err := cuda.Alloc[uint64](dev, n)
		if err != nil {
			return nil, err
		}
		frees = append(frees, d.Close)
		argIn = d
		copyIn = func() error { return d.CopyFromHost(buf) }
	default:
		return nil, fmt.Errorf("unsupported itof src kind %v", srcKind)
	}

	dOut, err := cuda.Alloc[uint8](dev, n)
	if err != nil {
		return nil, err
	}
	frees = append(frees, dOut.Close)
	poison := make([]uint8, n)
	for i := range poison {
		poison[i] = 0xa5
	}
	if err := dev.WithContext(func() error { return dOut.CopyFromHost(poison) }); err != nil {
		return nil, err
	}
	if err := dev.WithContext(copyIn); err != nil {
		return nil, err
	}
	if err := cuda.OwnedKernel(fn).Grid(1, 1, 1).Block(1, 1, 1).On(stream).Launch(argIn, dOut); err != nil {
		return nil, err
	}
	syncCtx, stopSync := context.WithTimeout(ctx, 15*time.Second)
	defer stopSync()
	if err := stream.Synchronize(syncCtx); err != nil {
		return nil, err
	}
	got := make([]uint8, n)
	if err := dev.WithContext(func() error { return dOut.CopyToHost(got) }); err != nil {
		return nil, err
	}
	return got, nil
}

// TestFP8ItofDevice measures signed and unsigned itof from i8, i16, i32, and
// i64 into f8E4M3FN and f8E5M2 on GB10 (plus tileiras 13.2 assembly acceptance
// when TILEIRAS_13_2 is set).
func TestFP8ItofDevice(t *testing.T) {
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

	p132 := os.Getenv("TILEIRAS_13_2")
	v132 := tileir.BytecodeVersion{Major: 13, Minor: 2}

	stream, err := dev.NewStream()
	if err != nil {
		t.Fatalf("NewStream: %v", err)
	}
	t.Cleanup(func() {
		if err := stream.Close(); err != nil {
			t.Errorf("stream.Close: %v", err)
		}
	})

	assembleKernel := func(mod *tileir.Module, entry string) (*cuda.Kernel, error) {
		bc, err := mod.EncodeBytecodeVersion(chosen)
		if err != nil {
			return nil, fmt.Errorf("encode: %w", err)
		}
		res, err := tileir.Assemble(ctx, bc, tileir.WithGPUName(target))
		if err != nil {
			return nil, fmt.Errorf("tileiras: %w", err)
		}
		cmod, err := cuda.LoadModule(dev, res.CUBIN)
		if err != nil {
			return nil, fmt.Errorf("load: %w", err)
		}
		t.Cleanup(func() { _ = cmod.Close() })
		return cmod.Function(entry)
	}

	const n = 32
	specs := fp8ItofSpecs()
	var satMatchesAll, ieeeDiffsAll int
	for _, spec := range specs {
		mod := buildFP8ItofModule(spec, false, n)
		if p132 != "" {
			bc132, encErr := mod.EncodeBytecodeVersion(v132)
			if encErr != nil {
				t.Logf("ITOF_13_2 pair=%-22s status=ENCODE_ERR err=%v", spec.name, encErr)
			} else if res132, asErr := tileir.Assemble(ctx, bc132, tileir.WithPath(p132), tileir.WithGPUName(target)); asErr != nil {
				t.Logf("ITOF_13_2 pair=%-22s status=REFUSED err=%q", spec.name, asErr.Error())
			} else {
				t.Logf("ITOF_13_2 pair=%-22s status=ACCEPTED cubin_bytes=%d", spec.name, len(res132.CUBIN))
			}
		}

		fn, err := assembleKernel(mod, spec.name)
		if err != nil {
			t.Errorf("ITOF_13_5 pair=%s failed: %v", spec.name, err)
			continue
		}
		got, err := allocAndRunItofKernel(ctx, dev, stream, fn, spec.src.Kind(), spec.lanes, n)
		if err != nil {
			t.Errorf("ITOF_RUN pair=%s failed: %v", spec.name, err)
			continue
		}
		for idx, lane := range spec.lanes {
			f := itofLaneFloat32(spec.src.Kind(), spec.signedness, lane.bits)
			var want uint8
			if spec.dst.Kind() == tileir.KindFloat8E4M3 {
				want = cuda.E4M3bits(f)
			} else {
				want = cuda.E5M2bits(f)
				if math.Abs(float64(f)) >= 61440 {
					ieeeDiffsAll++
				}
			}
			if got[idx] == want {
				satMatchesAll++
			} else {
				t.Errorf("ITOF_DEV_MISMATCH pair=%s idx=%02d label=%s in=0x%x (f32=%g): dev=0x%02x != cuda=0x%02x",
					spec.name, idx, lane.label, lane.bits, f, got[idx], want)
			}
			t.Logf("ITOF_DEV pair=%-22s idx=%02d label=%-20s in=0x%x dev=0x%02x cuda=0x%02x",
				spec.name, idx, lane.label, lane.bits, got[idx], want)
		}

		// Liveness control on itof_s32_to_f8E5M2: doubling input before itof turns 1 (0x3c) into 2 (0x40).
		if spec.name == "itof_s32_to_f8E5M2" {
			mutSpec := spec
			mutSpec.name = "itof_s32_to_f8E5M2_dbl"
			mutMod := buildFP8ItofModule(mutSpec, true, n)
			mutFn, err := assembleKernel(mutMod, mutSpec.name)
			if err != nil {
				t.Fatalf("assemble %s: %v", mutSpec.name, err)
			}
			mutGot, err := allocAndRunItofKernel(ctx, dev, stream, mutFn, spec.src.Kind(), spec.lanes, n)
			if err != nil {
				t.Fatalf("run %s: %v", mutSpec.name, err)
			}
			if err := cudatest.Assert(
				cudatest.Planted{
					Site:     "itof_s32_to_f8E5M2 addi mutant lane[1]",
					Reported: btoi(got[1] != mutGot[1]),
					Ran:      true,
				},
				cudatest.Adjacent{
					Site:     "itof_s32_to_f8E5M2 lane[0]=0",
					Reported: btoi(got[0] != 0x00),
					Ran:      true,
				},
				cudatest.Executed{
					Site:      "itof_s32_to_f8E5M2 addi patch",
					Predicted: fmt.Sprintf("%x", sha256.Sum256([]byte{0x40})),
					Why:       "doubling input 1 before itof converts 2 -> 0x40 instead of 1 -> 0x3c",
					Unpatched: fmt.Sprintf("%x", sha256.Sum256([]byte{got[1]})),
					Patched:   fmt.Sprintf("%x", sha256.Sum256([]byte{mutGot[1]})),
					Ran:       true,
				},
			); err != nil {
				t.Errorf("itof cudaliveness.Assert: %v", err)
			}
		}
	}
	t.Logf("ITOF_SUMMARY pairs=%d satfinite_matches=%d ieee_diffs=%d", len(specs), satMatchesAll, ieeeDiffsAll)
}
