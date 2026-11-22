package tileir_test

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
	"os/exec"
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

func buildMmaFScaledViewModule(name string, inElem, scaleElem tileir.Type, aShape, bShape, saShape, sbShape, outShape []int64, negateOut bool) *tileir.Module {
	ptrIn := tileir.NewTile(nil, tileir.NewPointer(inElem))
	ptrScale := tileir.NewTile(nil, tileir.NewPointer(scaleElem))
	ptrF32 := tileir.NewTile(nil, tileir.NewPointer(tileir.Float32))
	i32 := tileir.NewTile(nil, tileir.Int32)
	const weak = "{memory_ordering_semantics = weak}"

	rowMajor := func(shape []int64) []int64 {
		st := make([]int64, len(shape))
		p := int64(1)
		for i := len(shape) - 1; i >= 0; i-- {
			st[i] = p
			p *= shape[i]
		}
		return st
	}

	tvA := &tileir.TensorViewType{Shape: slices.Clone(aShape), Strides: rowMajor(aShape), ElementType: inElem}
	pvA := &tileir.PartitionViewType{TileShape: slices.Clone(aShape), View: tvA, Padding: tileir.PadZero}
	tvB := &tileir.TensorViewType{Shape: slices.Clone(bShape), Strides: rowMajor(bShape), ElementType: inElem}
	pvB := &tileir.PartitionViewType{TileShape: slices.Clone(bShape), View: tvB, Padding: tileir.PadZero}
	tvAcc := &tileir.TensorViewType{Shape: slices.Clone(outShape), Strides: rowMajor(outShape), ElementType: tileir.Float32}
	pvAcc := &tileir.PartitionViewType{TileShape: slices.Clone(outShape), View: tvAcc, Padding: tileir.PadZero}
	tvSA := &tileir.TensorViewType{Shape: slices.Clone(saShape), Strides: rowMajor(saShape), ElementType: scaleElem}
	pvSA := &tileir.PartitionViewType{TileShape: slices.Clone(saShape), View: tvSA, Padding: tileir.PadZero}
	tvSB := &tileir.TensorViewType{Shape: slices.Clone(sbShape), Strides: rowMajor(sbShape), ElementType: scaleElem}
	pvSB := &tileir.PartitionViewType{TileShape: slices.Clone(sbShape), View: tvSB, Padding: tileir.PadZero}
	tvOut := &tileir.TensorViewType{Shape: slices.Clone(outShape), Strides: rowMajor(outShape), ElementType: tileir.Float32}
	pvOut := &tileir.PartitionViewType{TileShape: slices.Clone(outShape), View: tvOut}

	fn := &tileir.Function{
		Name:  name,
		Entry: true,
		Loc:   tileir.Location{File: "mmaf_scaled_probe.go", Line: 10, Column: 1},
		Params: []*tileir.Param{
			{Name: "%a", TypeVal: ptrIn, Type: ptrIn.String()},
			{Name: "%b", TypeVal: ptrIn, Type: ptrIn.String()},
			{Name: "%acc", TypeVal: ptrF32, Type: ptrF32.String()},
			{Name: "%sa", TypeVal: ptrScale, Type: ptrScale.String()},
			{Name: "%sb", TypeVal: ptrScale, Type: ptrScale.String()},
			{Name: "%out", TypeVal: ptrF32, Type: ptrF32.String()},
		},
	}
	op := func(line int, code string, typ tileir.Type, res, ops []string, attrs string) {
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
			Loc:        tileir.Location{File: "mmaf_scaled_probe.go", Line: line, Column: 2},
		})
	}
	zeros := slices.Repeat([]string{"%c0"}, len(outShape))
	op(11, "make_token", tileir.Token, []string{"%t0"}, nil, "")
	op(12, "constant", i32, []string{"%c0"}, nil, "{value = 0}")

	op(13, "make_tensor_view", tvA, []string{"%tva"}, []string{"%a"}, "")
	op(14, "make_partition_view", pvA, []string{"%pva"}, []string{"%tva"}, "")
	op(15, "load_view_tko", tileir.NewFunction(nil, []tileir.Type{pvA.TileType(), tileir.Token}), []string{"%ta", "%t1"}, append(append([]string{"%pva"}, zeros...), "%t0"), weak)

	op(16, "make_tensor_view", tvB, []string{"%tvb"}, []string{"%b"}, "")
	op(17, "make_partition_view", pvB, []string{"%pvb"}, []string{"%tvb"}, "")
	op(18, "load_view_tko", tileir.NewFunction(nil, []tileir.Type{pvB.TileType(), tileir.Token}), []string{"%tb", "%t2"}, append(append([]string{"%pvb"}, zeros...), "%t1"), weak)

	op(19, "make_tensor_view", tvAcc, []string{"%tvacc"}, []string{"%acc"}, "")
	op(20, "make_partition_view", pvAcc, []string{"%pvacc"}, []string{"%tvacc"}, "")
	op(21, "load_view_tko", tileir.NewFunction(nil, []tileir.Type{pvAcc.TileType(), tileir.Token}), []string{"%tacc", "%t3"}, append(append([]string{"%pvacc"}, zeros...), "%t2"), weak)

	op(22, "make_tensor_view", tvSA, []string{"%tvsa"}, []string{"%sa"}, "")
	op(23, "make_partition_view", pvSA, []string{"%pvsa"}, []string{"%tvsa"}, "")
	op(24, "load_view_tko", tileir.NewFunction(nil, []tileir.Type{pvSA.TileType(), tileir.Token}), []string{"%tsa", "%t4"}, append(append([]string{"%pvsa"}, zeros...), "%t3"), weak)

	op(25, "make_tensor_view", tvSB, []string{"%tvsb"}, []string{"%sb"}, "")
	op(26, "make_partition_view", pvSB, []string{"%pvsb"}, []string{"%tvsb"}, "")
	op(27, "load_view_tko", tileir.NewFunction(nil, []tileir.Type{pvSB.TileType(), tileir.Token}), []string{"%tsb", "%t5"}, append(append([]string{"%pvsb"}, zeros...), "%t4"), weak)

	outTile := pvOut.TileType()
	op(28, "mmaf_scaled", outTile, []string{"%res"}, []string{"%ta", "%tb", "%tacc", "%tsa", "%tsb"}, "")
	resName := "%res"
	if negateOut {
		op(29, "negf", outTile, []string{"%neg"}, []string{"%res"}, "")
		resName = "%neg"
	}

	op(30, "make_tensor_view", tvOut, []string{"%tvout"}, []string{"%out"}, "")
	op(31, "make_partition_view", pvOut, []string{"%pvout"}, []string{"%tvout"}, "")
	op(32, "store_view_tko", tileir.Token, []string{"%t6"}, append(append([]string{resName, "%pvout"}, zeros...), "%t5"), weak)
	op(33, "return", nil, nil, nil, "")

	return &tileir.Module{
		Name:      name + "_mod",
		Producer:  "lib/nvidia/x/tileir",
		Functions: []*tileir.Function{fn},
	}
}

func buildMmaFScaledExtractConstModule(name string, inElem, scaleElem tileir.Type, n, ks int64) *tileir.Module {
	ptrIn := tileir.NewTile(nil, tileir.NewPointer(inElem))
	ptrF32 := tileir.NewTile(nil, tileir.NewPointer(tileir.Float32))
	i32 := tileir.NewTile(nil, tileir.Int32)
	const weak = "{memory_ordering_semantics = weak}"
	rowMajor := func(shape []int64) []int64 {
		st := make([]int64, len(shape))
		p := int64(1)
		for i := len(shape) - 1; i >= 0; i-- {
			st[i] = p
			p *= shape[i]
		}
		return st
	}
	aShape := []int64{n, n}
	saShape := []int64{n, ks}
	sbShape := []int64{ks, n}
	tvA := &tileir.TensorViewType{Shape: aShape, Strides: rowMajor(aShape), ElementType: inElem}
	pvA := &tileir.PartitionViewType{TileShape: aShape, View: tvA, Padding: tileir.PadZero}
	tvB := &tileir.TensorViewType{Shape: aShape, Strides: rowMajor(aShape), ElementType: inElem}
	pvB := &tileir.PartitionViewType{TileShape: aShape, View: tvB, Padding: tileir.PadZero}
	tvAcc := &tileir.TensorViewType{Shape: aShape, Strides: rowMajor(aShape), ElementType: tileir.Float32}
	pvAcc := &tileir.PartitionViewType{TileShape: aShape, View: tvAcc, Padding: tileir.PadZero}
	tvOut := &tileir.TensorViewType{Shape: aShape, Strides: rowMajor(aShape), ElementType: tileir.Float32}
	pvOut := &tileir.PartitionViewType{TileShape: aShape, View: tvOut}

	fn := &tileir.Function{
		Name:  name,
		Entry: true,
		Params: []*tileir.Param{
			{Name: "%a", TypeVal: ptrIn, Type: ptrIn.String()},
			{Name: "%b", TypeVal: ptrIn, Type: ptrIn.String()},
			{Name: "%acc", TypeVal: ptrF32, Type: ptrF32.String()},
			{Name: "%out", TypeVal: ptrF32, Type: ptrF32.String()},
		},
	}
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
	op("constant", i32, []string{"%c0"}, nil, "{value = 0}")
	op("make_tensor_view", tvA, []string{"%tva"}, []string{"%a"}, "")
	op("make_partition_view", pvA, []string{"%pva"}, []string{"%tva"}, "")
	op("load_view_tko", tileir.NewFunction(nil, []tileir.Type{pvA.TileType(), tileir.Token}), []string{"%ta", "%t1"}, []string{"%pva", "%c0", "%c0", "%t0"}, weak)
	op("make_tensor_view", tvB, []string{"%tvb"}, []string{"%b"}, "")
	op("make_partition_view", pvB, []string{"%pvb"}, []string{"%tvb"}, "")
	op("load_view_tko", tileir.NewFunction(nil, []tileir.Type{pvB.TileType(), tileir.Token}), []string{"%tb", "%t2"}, []string{"%pvb", "%c0", "%c0", "%t1"}, weak)
	op("make_tensor_view", tvAcc, []string{"%tvacc"}, []string{"%acc"}, "")
	op("make_partition_view", pvAcc, []string{"%pvacc"}, []string{"%tvacc"}, "")
	op("load_view_tko", tileir.NewFunction(nil, []tileir.Type{pvAcc.TileType(), tileir.Token}), []string{"%tacc", "%t3"}, []string{"%pvacc", "%c0", "%c0", "%t2"}, weak)

	flatI64 := tileir.NewTile([]int64{n * n}, tileir.Int64)
	flatI32 := tileir.NewTile([]int64{n * n}, tileir.Int32)
	gridI32 := tileir.NewTile(aShape, tileir.Int32)
	gridI8 := tileir.NewTile(aShape, tileir.Int8)
	fullScale := tileir.NewTile(aShape, scaleElem)
	saTile := tileir.NewTile(saShape, scaleElem)
	sbTile := tileir.NewTile(sbShape, scaleElem)
	op("iota", flatI64, []string{"%io64"}, nil, "")
	op("trunci", flatI32, []string{"%io"}, []string{"%io64"}, "{overflow = none}")
	op("reshape", gridI32, []string{"%idx"}, []string{"%io"}, "")
	op("constant", gridI32, []string{"%m5"}, nil, "{value = 5}")
	op("constant", gridI32, []string{"%m3"}, nil, "{value = 3}")
	if scaleElem.Kind() == tileir.KindFloat8E8M0 {
		op("constant", gridI32, []string{"%bias"}, nil, "{value = 126}")
		op("remi", gridI32, []string{"%ra"}, []string{"%idx", "%m5"}, "{signedness = unsigned}")
		op("addi", gridI32, []string{"%ea"}, []string{"%ra", "%bias"}, "{overflow = none}")
		op("trunci", gridI8, []string{"%ba"}, []string{"%ea"}, "{overflow = none}")
		op("bitcast", fullScale, []string{"%fsa"}, []string{"%ba"}, "")
		op("remi", gridI32, []string{"%rb"}, []string{"%idx", "%m3"}, "{signedness = unsigned}")
		op("addi", gridI32, []string{"%eb"}, []string{"%rb", "%bias"}, "{overflow = none}")
		op("trunci", gridI8, []string{"%bb"}, []string{"%eb"}, "{overflow = none}")
		op("bitcast", fullScale, []string{"%fsb"}, []string{"%bb"}, "")
	} else {
		op("constant", gridI32, []string{"%one"}, nil, "{value = 1}")
		op("remi", gridI32, []string{"%ra"}, []string{"%idx", "%m5"}, "{signedness = signed}")
		op("addi", gridI32, []string{"%ea"}, []string{"%ra", "%one"}, "{overflow = none}")
		op("itof", fullScale, []string{"%fsa"}, []string{"%ea"}, "{signedness = signed, rounding_mode = nearest_even}")
		op("remi", gridI32, []string{"%rb"}, []string{"%idx", "%m3"}, "{signedness = signed}")
		op("addi", gridI32, []string{"%eb"}, []string{"%rb", "%one"}, "{overflow = none}")
		op("itof", fullScale, []string{"%fsb"}, []string{"%eb"}, "{signedness = signed, rounding_mode = nearest_even}")
	}
	op("extract", saTile, []string{"%tsa"}, []string{"%fsa", "%c0", "%c0"}, "")
	op("extract", sbTile, []string{"%tsb"}, []string{"%fsb", "%c0", "%c0"}, "")

	outTile := pvOut.TileType()
	op("mmaf_scaled", outTile, []string{"%res"}, []string{"%ta", "%tb", "%tacc", "%tsa", "%tsb"}, "")
	op("make_tensor_view", tvOut, []string{"%tvout"}, []string{"%out"}, "")
	op("make_partition_view", pvOut, []string{"%pvout"}, []string{"%tvout"}, "")
	op("store_view_tko", tileir.Token, []string{"%t4"}, []string{"%res", "%pvout", "%c0", "%c0", "%t3"}, weak)
	op("return", nil, nil, nil, "")
	return &tileir.Module{Name: name + "_mod", Producer: "lib/nvidia/x/tileir", Functions: []*tileir.Function{fn}}
}

func packF4Nibbles(src []uint8) []uint8 {
	out := make([]uint8, (len(src)+1)/2)
	for i := 0; i+1 < len(src); i += 2 {
		out[i/2] = (src[i] & 0x0f) | ((src[i+1] & 0x0f) << 4)
	}
	if len(src)%2 == 1 {
		out[len(out)-1] = src[len(src)-1] & 0x0f
	}
	return out
}

func hostMmaFScaledRef(batch, m, k, n, ks int, a, b, sa, sb []uint8, acc []float32, decIn, decScale func(uint8) float32) []float32 {
	v := k / ks
	out := make([]float32, len(acc))
	for p := range batch {
		ao, bo, co := p*m*k, p*k*n, p*m*n
		sao, sbo := p*m*ks, p*ks*n
		for i := range m {
			for j := range n {
				s := acc[co+i*n+j]
				for l := range k {
					av := float64(decIn(a[ao+i*k+l])) * float64(decScale(sa[sao+i*ks+l/v]))
					bv := float64(decIn(b[bo+l*n+j])) * float64(decScale(sb[sbo+(l/v)*n+j]))
					s += float32(av * bv)
				}
				out[co+i*n+j] = s
			}
		}
	}
	return out
}

func TestMmaFScaledNativeGateClosed(t *testing.T) {
	if os.Getenv(fp8NativeEnv) == "1" {
		t.Skip("closed-gate control skipped when gate is open")
	}
	_, _, err := admitFP8NativeGate(func(string) string { return "" })
	if !errors.Is(err, cuda.ErrHardwarePending) {
		t.Fatalf("closed gate returned %v, want ErrHardwarePending", err)
	}
}

func TestMmaFScaledDeviceAndAssembler(t *testing.T) {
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

	type comboSpec struct {
		name      string
		inElem    tileir.Type
		scaleElem tileir.Type
		v         int
		isF4      bool
		encIn     func(float32) uint8
		decIn     func(uint8) float32
		encScale  func(float32) uint8
		decScale  func(uint8) float32
	}
	combos := []comboSpec{
		{"mxfp8_e4m3_v32", tileir.Float8E4M3, tileir.Float8E8M0, 32, false, cuda.E4M3bits, cuda.E4M3frombits, cuda.E8M0bits, cuda.E8M0frombits},
		{"mxfp8_e5m2_v32", tileir.Float8E5M2, tileir.Float8E8M0, 32, false, cuda.E5M2bits, cuda.E5M2frombits, cuda.E8M0bits, cuda.E8M0frombits},
		{"mxfp4_e2m1_e8m0_v32", tileir.Float4E2M1, tileir.Float8E8M0, 32, true, cuda.E2M1bits, cuda.E2M1frombits, cuda.E8M0bits, cuda.E8M0frombits},
		{"mxfp4_e2m1_e8m0_v16", tileir.Float4E2M1, tileir.Float8E8M0, 16, true, cuda.E2M1bits, cuda.E2M1frombits, cuda.E8M0bits, cuda.E8M0frombits},
		{"nvfp4_e2m1_e4m3_v16", tileir.Float4E2M1, tileir.Float8E4M3, 16, true, cuda.E2M1bits, cuda.E2M1frombits, cuda.E4M3bits, cuda.E4M3frombits},
	}

	// 1. Assembler matrix across tileiras 13.3, 13.4, 13.5 + nvdisasm lineinfo check.
	t.Run("tool_matrix_and_lineinfo", func(t *testing.T) {
		v133 := tileir.BytecodeVersion{Major: 13, Minor: 3}
		var probes []fp8ProbeSpec
		for _, c := range combos {
			cc := c
			probes = append(probes,
				fp8ProbeSpec{cc.name + "_sq32", v133, func() *tileir.Module {
					ks := int64(32 / cc.v)
					return buildMmaFScaledViewModule("p_"+cc.name+"_32", cc.inElem, cc.scaleElem, []int64{32, 32}, []int64{32, 32}, []int64{32, ks}, []int64{ks, 32}, []int64{32, 32}, false)
				}},
				fp8ProbeSpec{cc.name + "_sq64", v133, func() *tileir.Module {
					ks := int64(64 / cc.v)
					return buildMmaFScaledViewModule("p_"+cc.name+"_64", cc.inElem, cc.scaleElem, []int64{64, 64}, []int64{64, 64}, []int64{64, ks}, []int64{ks, 64}, []int64{64, 64}, false)
				}},
				fp8ProbeSpec{cc.name + "_batch2x32x32", v133, func() *tileir.Module {
					ks := int64(32 / cc.v)
					return buildMmaFScaledViewModule("p_"+cc.name+"_b32", cc.inElem, cc.scaleElem, []int64{2, 32, 32}, []int64{2, 32, 32}, []int64{2, 32, ks}, []int64{2, ks, 32}, []int64{2, 32, 32}, false)
				}},
			)
			if cc.v == 16 {
				probes = append(probes,
					fp8ProbeSpec{cc.name + "_sq16", v133, func() *tileir.Module {
						return buildMmaFScaledViewModule("p_"+cc.name+"_16", cc.inElem, cc.scaleElem, []int64{16, 16}, []int64{16, 16}, []int64{16, 1}, []int64{1, 16}, []int64{16, 16}, false)
					}},
					fp8ProbeSpec{cc.name + "_batch2x16x16", v133, func() *tileir.Module {
						return buildMmaFScaledViewModule("p_"+cc.name+"_b16", cc.inElem, cc.scaleElem, []int64{2, 16, 16}, []int64{2, 16, 16}, []int64{2, 16, 1}, []int64{2, 1, 16}, []int64{2, 16, 16}, false)
					}},
				)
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
		var lastCubin []byte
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
			for _, p := range probes {
				bc, eerr := p.buildMod().EncodeBytecodeVersion(encVer)
				if eerr != nil {
					t.Fatalf("%s encode %s: %v", tool, p.name, eerr)
				}
				res, aerr := tileir.Assemble(ctx, bc, tileir.WithGPUName(target), tileir.WithLineInfo(), tileir.WithPath(tool))
				if aerr != nil {
					t.Errorf("MMAF_SCALED_TOOL tool=%s ver=%q bc=%s probe=%-32s status=REFUSED err=%q",
						tool, tver, encVer, p.name, strings.TrimSpace(aerr.Error()))
					continue
				}
				lastCubin = res.CUBIN
				t.Logf("MMAF_SCALED_TOOL tool=%s ver=%q bc=%s probe=%-32s status=ACCEPTED cubin_bytes=%d",
					tool, tver, encVer, p.name, len(res.CUBIN))
			}
		}

		// F1 expected-refusal sentinel: on tileiras 13.4 (V13.4.59) and 13.5
		// (V13.5.37) targeting sm_121, 32x32 f4E2M1FN mmaf_scaled with scales
		// extracted from a register-computed 32x32 grid fails assembly with
		// exit status 5, while 16x16, 64x64, loaded scales, extract of loaded
		// scales, and constant splats all assemble. Pin the refusal so a future
		// assembler accepting this shape is noticed.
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
			for _, c := range combos {
				if !c.isF4 {
					continue
				}
				mod32 := buildMmaFScaledExtractConstModule("refuse_extconst32_"+c.name, c.inElem, c.scaleElem, 32, int64(32/c.v))
				bc32, eerr := mod32.EncodeBytecodeVersion(encVer)
				if eerr != nil {
					t.Fatalf("encode %s 32x32 extract_const: %v", c.name, eerr)
				}
				_, aerr := tileir.Assemble(ctx, bc32, tileir.WithGPUName(target), tileir.WithPath(tool))
				if encVer.Major == 13 && encVer.Minor == 3 {
					if aerr != nil {
						t.Errorf("MMAF_SCALED_F1_SENTINEL tool=%s ver=%q combo=%s 32x32 extract_const refused on 13.3: %v", tool, tver, c.name, aerr)
					} else {
						t.Logf("MMAF_SCALED_F1_SENTINEL tool=%s ver=%q combo=%s 32x32 extract_const accepted on 13.3 as expected", tool, tver, c.name)
					}
				} else if aerr == nil {
					t.Errorf("MMAF_SCALED_F1_SENTINEL tool=%s ver=%q combo=%s 32x32 extract_const unexpectedly succeeded (assembler fixed?)", tool, tver, c.name)
				} else {
					t.Logf("MMAF_SCALED_F1_SENTINEL tool=%s ver=%q combo=%s 32x32 extract_const refused as expected: %s", tool, tver, c.name, strings.TrimSpace(aerr.Error()))
				}
			}
		}

		if nvdisasm, err := exec.LookPath("nvdisasm"); err == nil && len(lastCubin) > 0 {
			home, _ := os.UserHomeDir()
			tmpDir, merr := os.MkdirTemp(filepath.Join(home, "tmp"), "mmaf-scaled-disasm-")
			if merr == nil {
				defer os.RemoveAll(tmpDir)
				cubinPath := filepath.Join(tmpDir, "k.cubin")
				if err := os.WriteFile(cubinPath, lastCubin, 0o600); err == nil {
					out, derr := exec.CommandContext(ctx, nvdisasm, "--print-line-info", cubinPath).CombinedOutput()
					if derr == nil {
						for _, line := range strings.Split(string(out), "\n") {
							if strings.Contains(line, "## File") || strings.Contains(line, "MMA") || strings.Contains(line, "OMMA") || strings.Contains(line, "QMMA") {
								t.Logf("MMAF_SCALED_SASS: %s", strings.TrimSpace(line))
							}
						}
					}
				}
			}
		}
	})

	runModule := func(t *testing.T, mod *tileir.Module, entry string, bcVer tileir.BytecodeVersion, directJIT bool, isF4 bool, a, b, sa, sb []uint8, acc []float32) []float32 {
		t.Helper()
		bc, err := mod.EncodeBytecodeVersion(bcVer)
		if err != nil {
			t.Fatalf("EncodeBytecodeVersion(%s): %v", bcVer, err)
		}
		bin := bc
		if !directJIT {
			res, err := tileir.Assemble(ctx, bc, tileir.WithGPUName(target))
			if err != nil {
				t.Fatalf("Assemble(%s): %v", entry, err)
			}
			info, err := kernel.ParseCUBIN(res.CUBIN)
			if err != nil || info.Arch != target || !slices.Contains(info.Symbols, entry) {
				t.Fatalf("ParseCUBIN(%s): err=%v arch=%q symbols=%v", entry, err, info.Arch, info.Symbols)
			}
			bin = res.CUBIN
		}
		cmod, err := cuda.LoadModule(dev, bin)
		if err != nil {
			t.Fatalf("LoadModule(%s, directJIT=%v, bc=%s): %v", entry, directJIT, bcVer, err)
		}
		defer func() { _ = cmod.Close() }()
		fn, err := cmod.Function(entry)
		if err != nil {
			t.Fatalf("Function(%s): %v", entry, err)
		}

		aHost, bHost := a, b
		if isF4 {
			aHost = packF4Nibbles(a)
			bHost = packF4Nibbles(b)
		}
		allocBytes := func(src []uint8) cuda.Slice[uint8] {
			buf, err := cuda.Alloc[uint8](dev, len(src))
			if err != nil {
				t.Fatal(err)
			}
			if err := dev.WithContext(func() error { return buf.CopyFromHost(src) }); err != nil {
				_ = buf.Close()
				t.Fatal(err)
			}
			return buf
		}
		dA := allocBytes(aHost)
		defer func() { _ = dA.Close() }()
		dB := allocBytes(bHost)
		defer func() { _ = dB.Close() }()
		dSA := allocBytes(sa)
		defer func() { _ = dSA.Close() }()
		dSB := allocBytes(sb)
		defer func() { _ = dSB.Close() }()
		dAcc, err := cuda.Alloc[float32](dev, len(acc))
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = dAcc.Close() }()
		if err := dev.WithContext(func() error { return dAcc.CopyFromHost(acc) }); err != nil {
			t.Fatal(err)
		}
		dOut, err := cuda.Alloc[float32](dev, len(acc))
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = dOut.Close() }()
		poison := make([]float32, len(acc))
		for i := range poison {
			poison[i] = float32(math.NaN())
		}
		if err := dev.WithContext(func() error { return dOut.CopyFromHost(poison) }); err != nil {
			t.Fatal(err)
		}

		if err := cuda.OwnedKernel(fn).Grid(1, 1, 1).Block(1, 1, 1).On(stream).Launch(dA, dB, dAcc, dSA, dSB, dOut); err != nil {
			t.Fatal(err)
		}
		syncCtx, stop := context.WithTimeout(ctx, 15*time.Second)
		err = stream.Synchronize(syncCtx)
		stop()
		if err != nil {
			t.Fatal(err)
		}
		got := make([]float32, len(acc))
		if err := dev.WithContext(func() error { return dOut.CopyToHost(got) }); err != nil {
			t.Fatal(err)
		}
		return got
	}

	// 2. Execute all 5 combinations (64x64 multi-block + 2x32x32 batched + Driver JIT 13.3/13.4/13.5) with planted mutant control.
	t.Run("all_five_exact_asymmetric_and_mutant", func(t *testing.T) {
		vals := []float32{0.5, 1.0, 1.5, -0.5, -1.0, 2.0, -2.0, 0.0}
		scalePows := []float32{0.25, 0.5, 1.0, 2.0, 4.0}
		for idx, c := range combos {
			m, k, n := 64, 64, 64
			ks := k / c.v
			entry := "exec_" + c.name
			mod := buildMmaFScaledViewModule(entry, c.inElem, c.scaleElem,
				[]int64{int64(m), int64(k)}, []int64{int64(k), int64(n)},
				[]int64{int64(m), int64(ks)}, []int64{int64(ks), int64(n)},
				[]int64{int64(m), int64(n)}, false)

			a := make([]uint8, m*k)
			b := make([]uint8, k*n)
			for i := range m {
				for l := range k {
					blk := l / c.v
					a[i*k+l] = c.encIn(vals[(3*i+5*blk+l)%len(vals)])
				}
			}
			for l := range k {
				for j := range n {
					blk := l / c.v
					b[l*n+j] = c.encIn(vals[(7*j+2*blk+l+1)%len(vals)])
				}
			}
			sa := make([]uint8, m*ks)
			for i := range m {
				for blk := range ks {
					sf := scalePows[(i+2*blk)%len(scalePows)]
					if c.scaleElem == tileir.Float8E4M3 && (i+blk)%3 == 0 {
						sf = 1.5
					}
					sa[i*ks+blk] = c.encScale(sf)
				}
			}
			sb := make([]uint8, ks*n)
			for blk := range ks {
				for j := range n {
					sf := scalePows[(3*blk+j+1)%len(scalePows)]
					if c.scaleElem == tileir.Float8E4M3 && (blk+j)%4 == 0 {
						sf = 3.0
					}
					sb[blk*n+j] = c.encScale(sf)
				}
			}
			acc := make([]float32, m*n)
			for i := range acc {
				acc[i] = float32((i%11)-5) * 0.5
			}
			want := hostMmaFScaledRef(1, m, k, n, ks, a, b, sa, sb, acc, c.decIn, c.decScale)
			got := runModule(t, mod, entry, chosen, false, c.isF4, a, b, sa, sb, acc)
			mismatches := 0
			for i := range want {
				if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
					if mismatches < 5 {
						t.Errorf("%s cubin[%d]: got %v (0x%08x), want %v (0x%08x)", c.name, i, got[i], math.Float32bits(got[i]), want[i], math.Float32bits(want[i]))
					}
					mismatches++
				}
			}
			t.Logf("MMAF_SCALED_EXEC combo=%-22s mode=cubin shape=64x64 ks=%d elems=%d mismatches=%d sample0=%g",
				c.name, ks, len(want), mismatches, got[0])

			// Verify Driver JIT direct bytecode loading across 13.3, 13.4, 13.5!
			for _, minorVer := range []uint8{3, 4, 5} {
				v := tileir.BytecodeVersion{Major: 13, Minor: minorVer}
				jitGot := runModule(t, mod, entry, v, true, c.isF4, a, b, sa, sb, acc)
				for i := range want {
					if math.Float32bits(jitGot[i]) != math.Float32bits(want[i]) {
						t.Fatalf("%s jit bc=%s[%d]: got %v (0x%08x), want %v (0x%08x)", c.name, v, i, jitGot[i], math.Float32bits(jitGot[i]), want[i], math.Float32bits(want[i]))
					}
				}
				t.Logf("MMAF_SCALED_JIT combo=%-22s bc=%s status=PASS elems=%d", c.name, v, len(want))
			}

			// Planted mutant control on the first combination (cudaliveness).
			if idx == 0 {
				mutMod := buildMmaFScaledViewModule(entry+"_mut", c.inElem, c.scaleElem,
					[]int64{int64(m), int64(k)}, []int64{int64(k), int64(n)},
					[]int64{int64(m), int64(ks)}, []int64{int64(ks), int64(n)},
					[]int64{int64(m), int64(n)}, true)
				mutGot := runModule(t, mutMod, entry+"_mut", chosen, false, c.isF4, a, b, sa, sb, acc)
				f32Bytes := func(xs []float32) []byte {
					buf := make([]byte, 4*len(xs))
					for i, x := range xs {
						binary.LittleEndian.PutUint32(buf[4*i:], math.Float32bits(x))
					}
					return buf
				}
				pred := make([]float32, len(want))
				for i, w := range want {
					pred[i] = -w
				}
				if err := cudatest.Assert(
					cudatest.Planted{
						Site:     "mmaf_scaled negf after mmaf_scaled",
						Reported: btoi(math.Float32bits(got[0]) != math.Float32bits(mutGot[0])),
						Ran:      true,
					},
					cudatest.Adjacent{
						Site:     "mmaf_scaled unmutated element 0 exact match",
						Reported: btoi(math.Float32bits(got[0]) != math.Float32bits(want[0])),
						Ran:      true,
					},
					cudatest.Executed{
						Site:      "mmaf_scaled negf output digest",
						Predicted: fmt.Sprintf("%x", sha256.Sum256(f32Bytes(pred))),
						Why:       "negf after mmaf_scaled negates every output element",
						Unpatched: fmt.Sprintf("%x", sha256.Sum256(f32Bytes(got))),
						Patched:   fmt.Sprintf("%x", sha256.Sum256(f32Bytes(mutGot))),
						Ran:       true,
					},
				); err != nil {
					t.Fatalf("cudatest.Assert: %v", err)
				}
			}
		}

		// Batched 3D execution check (2 x 32 x 32) across all 5 combinations.
		for _, c := range combos {
			batch, m, k, n := 2, 32, 32, 32
			ks := k / c.v
			entry := "exec_b3d_" + c.name
			mod := buildMmaFScaledViewModule(entry, c.inElem, c.scaleElem,
				[]int64{int64(batch), int64(m), int64(k)}, []int64{int64(batch), int64(k), int64(n)},
				[]int64{int64(batch), int64(m), int64(ks)}, []int64{int64(batch), int64(ks), int64(n)},
				[]int64{int64(batch), int64(m), int64(n)}, false)
			a := make([]uint8, batch*m*k)
			b := make([]uint8, batch*k*n)
			for i := range a {
				a[i] = c.encIn(vals[i%len(vals)])
			}
			for i := range b {
				b[i] = c.encIn(vals[(3*i+1)%len(vals)])
			}
			sa := make([]uint8, batch*m*ks)
			for i := range sa {
				sa[i] = c.encScale(scalePows[i%len(scalePows)])
			}
			sb := make([]uint8, batch*ks*n)
			for i := range sb {
				sb[i] = c.encScale(scalePows[(i+2)%len(scalePows)])
			}
			acc := make([]float32, batch*m*n)
			for i := range acc {
				acc[i] = float32(i%7 - 3)
			}
			want := hostMmaFScaledRef(batch, m, k, n, ks, a, b, sa, sb, acc, c.decIn, c.decScale)
			got := runModule(t, mod, entry, chosen, false, c.isF4, a, b, sa, sb, acc)
			for i := range want {
				if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
					t.Fatalf("%s batched 3D[%d]: got %v, want %v", c.name, i, got[i], want[i])
				}
			}
			t.Logf("MMAF_SCALED_BATCH3D combo=%-22s shape=2x32x32 status=PASS", c.name)
		}
	})

	// 3. Measure GB10 internal accumulation precision (intra-block & inter-block) and special-value behavior.
	t.Run("precision_and_special_probes", func(t *testing.T) {
		// Probe A: Inter-block accumulation precision (block 0 contributes 1.0, block 1 contributes 2^-d for row d=0..25)
		// across E8M0-scaled formats (64x64, V=32, Ks=2: row d has sa[d,0]=1, sa[d,1]=2^-d).
		for _, c := range combos {
			m, k, n := 64, 64, 64
			ks := k / c.v
			entry := "prec_" + c.name
			mod := buildMmaFScaledViewModule(entry, c.inElem, c.scaleElem,
				[]int64{int64(m), int64(k)}, []int64{int64(k), int64(n)},
				[]int64{int64(m), int64(ks)}, []int64{int64(ks), int64(n)},
				[]int64{int64(m), int64(n)}, false)

			a := make([]uint8, m*k)
			b := make([]uint8, k*n)
			sa := make([]uint8, m*ks)
			sb := make([]uint8, ks*n)
			acc := make([]float32, m*n)
			for i := range sa {
				sa[i] = c.encScale(1.0)
			}
			for i := range sb {
				sb[i] = c.encScale(1.0)
			}
			maxShift := 25
			if c.scaleElem == tileir.Float8E4M3 {
				maxShift = 9 // E4M3 smallest subnormal is 2^-9
			}
			for d := 0; d <= maxShift; d++ {
				// Row d, col 0: k=0 (block 0) has a=1, b=1 -> 1.0; k=V (block 1) has a=1, b=1, sa[d,1]=2^-d -> 2^-d.
				a[d*k+0] = c.encIn(1.0)
				a[d*k+c.v] = c.encIn(1.0)
				sa[d*ks+1] = c.encScale(float32(math.Ldexp(1, -d)))
			}
			b[0*n+0] = c.encIn(1.0)
			b[c.v*n+0] = c.encIn(1.0)

			// Row 30..55: acc[row, 0] = 1.0, k=0 contributes 2^-d via sa (or E4M3/E5M2 operand).
			for d := 0; d <= maxShift; d++ {
				row := 30 + d
				acc[row*n+0] = 1.0
				a[row*k+0] = c.encIn(1.0)
				sa[row*ks+0] = c.encScale(float32(math.Ldexp(1, -d)))
			}

			got1 := runModule(t, mod, entry, chosen, false, c.isF4, a, b, sa, sb, acc)
			got2 := runModule(t, mod, entry, chosen, false, c.isF4, a, b, sa, sb, acc)
			for i := range got1 {
				if math.Float32bits(got1[i]) != math.Float32bits(got2[i]) {
					t.Errorf("%s non-deterministic at %d: %08x vs %08x", c.name, i, math.Float32bits(got1[i]), math.Float32bits(got2[i]))
				}
			}
			keptInter, keptAcc := -1, -1
			for d := 0; d <= maxShift; d++ {
				want := float32(1.0 + math.Ldexp(1, -d))
				if got1[d*n+0] == want && d < 24 {
					keptInter = d
				}
				if got1[(30+d)*n+0] == want && d < 24 {
					keptAcc = d
				}
				t.Logf("MMAF_PREC combo=%-22s d=%02d blk0+blk1=0x%08x (want_f32=0x%08x) acc+blk0=0x%08x",
					c.name, d, math.Float32bits(got1[d*n+0]), math.Float32bits(want), math.Float32bits(got1[(30+d)*n+0]))
			}
			t.Logf("MMAF_PREC_SUMMARY combo=%-22s max_shift_tested=%d kept_inter_d=%d kept_acc_d=%d", c.name, maxShift, keptInter, keptAcc)
			wantKept := min(23, maxShift)
			if keptInter != wantKept || keptAcc != wantKept {
				t.Errorf("%s precision: kept_inter_d=%d kept_acc_d=%d, want %d (24-bit f32 accumulation)", c.name, keptInter, keptAcc, wantKept)
			}
		}

		// Probe B: Intra-block precision for MXFP8 E4M3 (within block 0: k=0 has 64*64=2^12, k=1 has 2^(12-shift)).
		{
			m, k, n, ks := 32, 32, 32, 1
			mod := buildMmaFScaledViewModule("prec_intra_e4m3", tileir.Float8E4M3, tileir.Float8E8M0,
				[]int64{32, 32}, []int64{32, 32}, []int64{32, 1}, []int64{1, 32}, []int64{32, 32}, false)
			a := make([]uint8, m*k)
			b := make([]uint8, k*n)
			sa := bytesRepeat(127, m*ks)
			sb := bytesRepeat(127, ks*n)
			acc := make([]float32, m*n)
			for j := 0; j <= 15; j++ {
				a[j*k+0] = cuda.E4M3bits(64)
				b[0*n+j] = cuda.E4M3bits(64)
				shiftBelowTop := j + 10 // 10..25 bits below 2^12
				targetExp := 12 - shiftBelowTop
				eA := max(-9, targetExp/2)
				eB := targetExp - eA
				a[j*k+1] = cuda.E4M3bits(float32(math.Ldexp(1, eA)))
				b[1*n+j] = cuda.E4M3bits(float32(math.Ldexp(1, eB)))
			}
			got := runModule(t, mod, "prec_intra_e4m3", chosen, false, false, a, b, sa, sb, acc)
			for j := 0; j <= 15; j++ {
				shiftBelowTop := j + 10
				p1 := float64(cuda.E4M3frombits(a[j*k+1])) * float64(cuda.E4M3frombits(b[1*n+j]))
				wantF32 := float32(4096.0 + p1)
				t.Logf("MMAF_INTRA_E4M3 shift=%02d prod1=%g dev=0x%08x (%v) f32_exact=0x%08x (%v)",
					shiftBelowTop, p1, math.Float32bits(got[j*n+j]), got[j*n+j], math.Float32bits(wantF32), wantF32)
				if math.Float32bits(got[j*n+j]) != math.Float32bits(wantF32) {
					t.Errorf("intra-block E4M3 shift=%d: got 0x%08x (%v), want 0x%08x (%v)",
						shiftBelowTop, math.Float32bits(got[j*n+j]), got[j*n+j], math.Float32bits(wantF32), wantF32)
				}
			}
		}

		// Probe C: Special values (E8M0 NaN scale with 0 vs 1, E8M0 2^-127 * 2^127, E8M0 subnormal product, E5M2 Inf*0 & Inf*1, NVFP4 E4M3 0x00/0x80/0x7f/0xff).
		{
			m, k, n := 32, 32, 32
			modE4 := buildMmaFScaledViewModule("spec_e4", tileir.Float8E4M3, tileir.Float8E8M0,
				[]int64{32, 32}, []int64{32, 32}, []int64{32, 1}, []int64{1, 32}, []int64{32, 32}, false)
			a := make([]uint8, m*k)
			b := make([]uint8, k*n)
			sa := bytesRepeat(127, m)
			sb := bytesRepeat(127, n)
			acc := make([]float32, m*n)
			sa[0] = 0xff // Row 0, col 0: E8M0 NaN (0xff) with a=0, b=0 -> NaN.
			sa[1] = 0xff // Row 1, col 1: E8M0 NaN (0xff) with a=1, b=1 -> NaN.
			a[1*k+0] = 0x38
			b[0*n+1] = 0x38
			// Row 2, col 2: sa=2^-127 (0x00), sb=2^+127 (0xfe), a=0.5 (0x30), b=1.0 (0x38) -> 0.5.
			sa[2] = 0x00
			sb[2] = 0xfe
			a[2*k+0] = 0x30
			b[0*n+2] = 0x38
			// Row 3, col 3: sa=2^-127 (0x00), sb=1.0 (127), a=0.5 (0x30), b=1.0 (0x38) -> 2^-128 (0x00200000).
			sa[3] = 0x00
			sb[3] = 127
			a[3*k+0] = 0x30
			b[0*n+3] = 0x38
			// Row 4, col 4: sa=2^127 (0xfe), sb=2^127 (0xfe), a=0, b=0 -> 0.
			sa[4] = 0xfe
			sb[4] = 0xfe
			// Row 5, col 5: E4M3 NaN operand (0x7f) with scale 1.0 and b=0 -> NaN.
			a[5*k+0] = 0x7f
			gotE4 := runModule(t, modE4, "spec_e4", chosen, false, false, a, b, sa, sb, acc)
			for r := range 6 {
				t.Logf("MMAF_SPEC_E4M3 case=%d out=0x%08x (%v)", r, math.Float32bits(gotE4[r*n+r]), gotE4[r*n+r])
			}
			if !math.IsNaN(float64(gotE4[0*n+0])) || !math.IsNaN(float64(gotE4[1*n+1])) || !math.IsNaN(float64(gotE4[5*n+5])) {
				t.Errorf("E4M3 NaN cases = [%v, %v, %v], want all NaN", gotE4[0*n+0], gotE4[1*n+1], gotE4[5*n+5])
			}
			if math.Float32bits(gotE4[2*n+2]) != 0x3f000000 || math.Float32bits(gotE4[3*n+3]) != 0x00200000 || math.Float32bits(gotE4[4*n+4]) != 0 {
				t.Errorf("E4M3 scale-extreme cases = [0x%08x, 0x%08x, 0x%08x], want [0x3f000000, 0x00200000, 0x00000000]",
					math.Float32bits(gotE4[2*n+2]), math.Float32bits(gotE4[3*n+3]), math.Float32bits(gotE4[4*n+4]))
			}

			// E5M2 Inf/NaN specials.
			modE5 := buildMmaFScaledViewModule("spec_e5", tileir.Float8E5M2, tileir.Float8E8M0,
				[]int64{32, 32}, []int64{32, 32}, []int64{32, 1}, []int64{1, 32}, []int64{32, 32}, false)
			a5 := make([]uint8, m*k)
			b5 := make([]uint8, k*n)
			sa5 := bytesRepeat(127, m)
			sb5 := bytesRepeat(127, n)
			a5[0*k+0] = 0x7c // +Inf * 0.0 -> NaN
			a5[1*k+0] = 0x7c // +Inf * 1.0 -> +Inf
			b5[0*n+1] = 0x3c
			a5[2*k+0] = 0x7c // +Inf * 1.0 + -Inf * 1.0 -> NaN
			b5[0*n+2] = 0x3c
			a5[2*k+1] = 0xfc
			b5[1*n+2] = 0x3c
			gotE5 := runModule(t, modE5, "spec_e5", chosen, false, false, a5, b5, sa5, sb5, acc)
			for r := range 3 {
				t.Logf("MMAF_SPEC_E5M2 case=%d out=0x%08x (%v)", r, math.Float32bits(gotE5[r*n+r]), gotE5[r*n+r])
			}
			if !math.IsNaN(float64(gotE5[0*n+0])) || !math.IsInf(float64(gotE5[1*n+1]), 1) || !math.IsNaN(float64(gotE5[2*n+2])) {
				t.Errorf("E5M2 Inf cases = [%v, %v, %v], want [NaN, +Inf, NaN]", gotE5[0*n+0], gotE5[1*n+1], gotE5[2*n+2])
			}

			// NVFP4 non-negative E4M3 scale edge bytes: 0x00 (+0), 0x80 (-0), 0x7f (+NaN), 0xff (-NaN).
			modNV := buildMmaFScaledViewModule("spec_nvfp4", tileir.Float4E2M1, tileir.Float8E4M3,
				[]int64{16, 16}, []int64{16, 16}, []int64{16, 1}, []int64{1, 16}, []int64{16, 16}, false)
			af := make([]uint8, 16*16)
			bf := make([]uint8, 16*16)
			saf := bytesRepeat(0x38, 16)
			sbf := bytesRepeat(0x38, 16)
			accf := make([]float32, 16*16)
			saf[0] = 0x00
			af[0*16+0] = 0x4
			bf[0*16+0] = 0x4
			saf[1] = 0x80
			af[1*16+0] = 0x4
			bf[0*16+1] = 0x4
			saf[2] = 0x7f
			saf[3] = 0x7f
			af[3*16+0] = 0x4
			bf[0*16+3] = 0x4
			saf[4] = 0xff
			af[4*16+0] = 0x4
			bf[0*16+4] = 0x4
			gotNV := runModule(t, modNV, "spec_nvfp4", chosen, false, true, af, bf, saf, sbf, accf)
			for r := range 5 {
				t.Logf("MMAF_SPEC_NVFP4 case=%d sa=0x%02x out=0x%08x (%v)", r, saf[r], math.Float32bits(gotNV[r*16+r]), gotNV[r*16+r])
			}
			if gotNV[0*16+0] != 0 || gotNV[1*16+1] != 0 {
				t.Errorf("NVFP4 ±0 scale cases = [%v, %v], want [0, 0]", gotNV[0*16+0], gotNV[1*16+1])
			}
			if !math.IsNaN(float64(gotNV[2*16+2])) || !math.IsNaN(float64(gotNV[3*16+3])) || !math.IsNaN(float64(gotNV[4*16+4])) {
				t.Errorf("NVFP4 NaN scale cases = [%v, %v, %v], want all NaN", gotNV[2*16+2], gotNV[3*16+3], gotNV[4*16+4])
			}
		}

		// Probe D (F3a): NVFP4 full 24-bit float32 accumulation precision:
		// acc = 8.0 (0x41000000, 1 ulp = 2^-20) plus (0.5*2^-9)*(0.5*2^-9) = 2^-20
		// yields 0x41000001; inter-block 2^19 + 2^-4 yields 0x49000001.
		{
			m, k, n, ks := 64, 64, 64, 4
			modNV24 := buildMmaFScaledViewModule("prec_nvfp4_24bit", tileir.Float4E2M1, tileir.Float8E4M3,
				[]int64{64, 64}, []int64{64, 64}, []int64{64, 4}, []int64{4, 64}, []int64{64, 64}, false)
			a := make([]uint8, m*k)
			b := make([]uint8, k*n)
			sa := bytesRepeat(0x38, m*ks)
			sb := bytesRepeat(0x38, ks*n)
			acc := make([]float32, m*n)
			acc[0] = 8.0
			a[0] = cuda.E2M1bits(0.5)
			sa[0] = 0x01 // 2^-9
			b[0] = cuda.E2M1bits(0.5)
			sb[0] = 0x01 // 2^-9
			// Inter-block (row 1, col 1): blk0 = 2*256 * 4*256 = 2^19, blk1 = 2*32 * 0.5*2^-9 = 2^-4 (23 bits below 2^19).
			a[1*k+0] = cuda.E2M1bits(2.0)
			sa[1*ks+0] = cuda.E4M3bits(256.0)
			b[0*n+1] = cuda.E2M1bits(4.0)
			sb[0*n+1] = cuda.E4M3bits(256.0)
			a[1*k+16] = cuda.E2M1bits(2.0)
			sa[1*ks+1] = cuda.E4M3bits(32.0)
			b[16*n+1] = cuda.E2M1bits(0.5)
			sb[1*n+1] = 0x01
			gotNV24 := runModule(t, modNV24, "prec_nvfp4_24bit", chosen, false, true, a, b, sa, sb, acc)
			t.Logf("MMAF_NVFP4_24BIT acc_plus_2m20=0x%08x inter_2p19_plus_2m4=0x%08x",
				math.Float32bits(gotNV24[0]), math.Float32bits(gotNV24[1*n+1]))
			if math.Float32bits(gotNV24[0]) != 0x41000001 {
				t.Errorf("NVFP4 24-bit acc+prod = 0x%08x, want 0x41000001", math.Float32bits(gotNV24[0]))
			}
			if math.Float32bits(gotNV24[1*n+1]) != 0x49000001 {
				t.Errorf("NVFP4 24-bit inter-block = 0x%08x, want 0x49000001", math.Float32bits(gotNV24[1*n+1]))
			}
		}

		// Probe E (F3c): Intermediate a*as float32 overflow on GB10 (sm_121).
		// Tile IR leaves intermediate evaluation precision implementation-dependent
		// (Ops.td:1680-1686). Bit-exact host/GB10 parity in subtest 2 holds on
		// exact dyadic non-overflowing inputs; here we characterize GB10's
		// extreme-scale behavior against the generic Tile IR reference in
		// lower.EvalBuffers (which forms a*sa in float64 and returns [448, 0],
		// [57344, 0], and [6, 0]): MXFP8 agrees on GB10 (448*2^127 * 1*2^-127 = 448,
		// 57344*2^127 * 1*2^-127 = 57344, max*0 = 0), while MXFP4 diverges on GB10
		// by overflowing intermediate a*as > float32 max (6*2^127 * 1*2^-127 = +Inf,
		// 6*2^127 * 0*2^-127 = NaN).
		for _, c := range combos {
			if c.scaleElem != tileir.Float8E8M0 {
				continue
			}
			m, k, n := 32, 32, 32
			ks := k / c.v
			modOv := buildMmaFScaledViewModule("ovf_"+c.name, c.inElem, c.scaleElem,
				[]int64{32, 32}, []int64{32, 32}, []int64{32, int64(ks)}, []int64{int64(ks), 32}, []int64{32, 32}, false)
			a := make([]uint8, m*k)
			b := make([]uint8, k*n)
			sa := bytesRepeat(127, m*ks)
			sb := bytesRepeat(127, ks*n)
			acc := make([]float32, m*n)
			maxIn, oneIn := uint8(0x7e), uint8(0x38)
			wantFinite := float32(448)
			switch c.inElem.Kind() {
			case tileir.KindFloat8E5M2:
				maxIn, oneIn, wantFinite = 0x7b, 0x3c, 57344
			case tileir.KindFloat4E2M1:
				maxIn, oneIn, wantFinite = 0x07, 0x02, 6
			}
			// Row 0, col 0: a=maxIn, sa=2^127 (0xfe), b=1.0, sb=2^-127 (0x00)
			a[0*k+0], sa[0*ks+0], b[0*n+0], sb[0*n+0] = maxIn, 0xfe, oneIn, 0x00
			// Row 1, col 1: a=maxIn, sa=2^127 (0xfe), b=0.0, sb=2^-127 (0x00)
			a[1*k+0], sa[1*ks+0], b[0*n+1], sb[0*n+1] = maxIn, 0xfe, 0, 0x00
			gotOv := runModule(t, modOv, "ovf_"+c.name, chosen, false, c.isF4, a, b, sa, sb, acc)
			t.Logf("MMAF_INTERM_OVF combo=%-22s max_x_1=0x%08x (%v) max_x_0=0x%08x (%v)",
				c.name, math.Float32bits(gotOv[0]), gotOv[0], math.Float32bits(gotOv[1*n+1]), gotOv[1*n+1])
			if c.isF4 {
				if !math.IsInf(float64(gotOv[0]), 1) || !math.IsNaN(float64(gotOv[1*n+1])) {
					t.Errorf("%s intermediate a*as overflow = [%v, %v], want [+Inf, NaN] on sm_121", c.name, gotOv[0], gotOv[1*n+1])
				}
			} else {
				if gotOv[0] != wantFinite || gotOv[1*n+1] != 0 {
					t.Errorf("%s intermediate a*as overflow = [%v, %v], want [%v, 0] on sm_121", c.name, gotOv[0], gotOv[1*n+1], wantFinite)
				}
			}
		}
	})
}
