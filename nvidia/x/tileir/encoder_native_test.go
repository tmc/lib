package tileir

import (
	"bytes"
	"context"
	"crypto/sha256"
	"fmt"
	"os"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cudair"
	"github.com/tmc/lib/nvidia/x/cudakernel"
	"github.com/tmc/lib/nvidia/x/tileiras"
)

// encoderNativeEnv opens the gate that hands this package's own bytecode to
// the real tileiras. It is compile-only: nothing is loaded or launched, so it
// takes no GPU lease.
const encoderNativeEnv = "TILEIRAS_ENCODER_NATIVE"

// encoderNativeToolsEnv lists tileiras executables to run, separated by
// commas. Empty means the one tileiras.Assemble resolves.
const encoderNativeToolsEnv = "TILEIRAS_ENCODER_TOOLS"

// encoderNativeTargets are the architectures the gate assembles for: Ada,
// consumer Blackwell (GB10) and datacenter Blackwell.
var encoderNativeTargets = []string{"sm_89", "sm_121", "sm_100"}

type encoderFixture struct {
	name   string
	entry  string
	module func(t *testing.T) *Module
}

func encoderNativeFixtures() []encoderFixture {
	return []encoderFixture{
		{"rmsnorm", "tile_rmsnorm", func(t *testing.T) *Module { return rmsNormModule(t, 8, 1e-5) }},
		{"gemv", "tile_gemv", func(t *testing.T) *Module { return matmulModule(t, "tile_gemv", 1, 4, 4) }},
		{"matmul", "tile_matmul", func(t *testing.T) *Module { return matmulModule(t, "tile_matmul", 2, 3, 4) }},
		{"mmaf", "tile_mmaf", func(t *testing.T) *Module { return mmafModule(t, 16) }},
	}
}

// matmulModule lowers an m×k by k×n FP32 matmul through LowerSemanticRegion.
// With m=1 it is a GEMV.
func matmulModule(t *testing.T, name string, m, k, n int) *Module {
	t.Helper()
	g := cudair.NewGraph()
	a := g.AddInput("a", []int{m, k}, cudair.Float32)
	b := g.AddInput("b", []int{k, n}, cudair.Float32)
	p := g.AddMatMul(a, b)
	p.Name = "out"
	if err := g.SetOutputs(p); err != nil {
		t.Fatal(err)
	}
	snap, err := g.Snapshot()
	if err != nil {
		t.Fatal(err)
	}
	r, err := LowerSemanticRegion(snap, LowerOptions{KernelName: name})
	if err != nil {
		t.Fatal(err)
	}
	return r.Module
}

// rmsNormModule builds out[i] = x[i] * w[i] * rsqrt(mean(x*x) + eps) over n
// FP32 elements as scalar straight-line Tile IR, in the form the semantic
// lowerings emit: scalar pointer offsets, masked loads on one token chain.
func rmsNormModule(t *testing.T, n int, eps float32) *Module {
	t.Helper()
	ptr := NewTile(nil, NewPointer(Float32))
	f32, i64, i1 := NewTile(nil, Float32), NewTile(nil, Int64), NewTile(nil, Int1)
	fn := &Function{Name: "tile_rmsnorm", Entry: true, Params: []*Param{
		{Name: "%x", TypeVal: ptr}, {Name: "%w", TypeVal: ptr}, {Name: "%out", TypeVal: ptr},
	}}
	next := 0
	emit := func(code string, typ Type, operands []string, attrs string, count int) []string {
		res := make([]string, count)
		for i := range res {
			res[i] = fmt.Sprintf("%%v%d", next)
			next++
		}
		fn.Operations = append(fn.Operations, &Operation{OpCode: "cuda_tile." + code, TypeVal: typ, Results: res, Operands: operands, Attributes: attrs})
		return res
	}
	one := func(code string, typ Type, operands []string, attrs string) string {
		return emit(code, typ, operands, attrs, 1)[0]
	}
	const weak = "{memory_ordering_semantics = weak}"
	const nearest = "{rounding_mode = nearest_even}"
	mask := one("constant", i1, nil, `{value = dense<"0x01">}`)
	padding := one("constant", f32, nil, "{value = 0.0}")
	token := one("make_token", Token, nil, "")
	address := func(base string, i int) string {
		off := one("constant", i64, nil, "{value = "+strconv.Itoa(i)+"}")
		return one("offset", ptr, []string{base, off}, "")
	}
	load := func(base string, i int) string {
		v := emit("load_ptr_tko", NewFunction(nil, []Type{f32, Token}), []string{address(base, i), mask, padding, token}, weak, 2)
		token = v[1]
		return v[0]
	}
	xs := make([]string, n)
	ws := make([]string, n)
	for i := range n {
		xs[i] = load("%x", i)
		ws[i] = load("%w", i)
	}
	sum := one("constant", f32, nil, "{value = 0.0}")
	for _, x := range xs {
		sq := one("mulf", f32, []string{x, x}, nearest)
		sum = one("addf", f32, []string{sum, sq}, nearest)
	}
	count := one("constant", f32, nil, "{value = "+strconv.FormatFloat(float64(n), 'f', 1, 32)+"}")
	mean := one("divf", f32, []string{sum, count}, nearest)
	epsilon := one("constant", f32, nil, "{value = "+strconv.FormatFloat(float64(eps), 'e', -1, 32)+"}")
	variance := one("addf", f32, []string{mean, epsilon}, nearest)
	scale := one("rsqrt", f32, []string{variance}, "")
	for i := range n {
		y := one("mulf", f32, []string{xs[i], scale}, nearest)
		y = one("mulf", f32, []string{y, ws[i]}, nearest)
		token = one("store_ptr_tko", Token, []string{address("%out", i), y, mask, token}, weak)
	}
	emit("return", nil, nil, "", 0)
	return &Module{Name: "tile_rmsnorm_mod", Producer: "lib/nvidia/x/tileir", Functions: []*Function{fn}}
}

// mmafModule builds C = A·B for n×n FP32 row-major matrices as one tile
// mmaf: each operand is loaded as a rank-one tile of n*n elements through
// iota offsets and reshaped to n×n, and the product is reshaped back to
// rank one for the store.
func mmafModule(t *testing.T, n int64) *Module {
	t.Helper()
	ptr := NewTile(nil, NewPointer(Float32))
	flat := []int64{n * n}
	vptr, vi64, vf32, mask := NewTile(flat, NewPointer(Float32)), NewTile(flat, Int64), NewTile(flat, Float32), NewTile(flat, Int1)
	square := NewTile([]int64{n, n}, Float32)
	fn := &Function{Name: "tile_mmaf", Entry: true, Params: []*Param{
		{Name: "%a", TypeVal: ptr}, {Name: "%b", TypeVal: ptr}, {Name: "%c", TypeVal: ptr},
	}}
	op := func(code string, typ Type, results, operands []string, attrs string) {
		fn.Operations = append(fn.Operations, &Operation{OpCode: "cuda_tile." + code, TypeVal: typ, Results: results, Operands: operands, Attributes: attrs})
	}
	const weak = "{memory_ordering_semantics = weak}"
	op("iota", vi64, []string{"%idx"}, nil, "")
	op("constant", mask, []string{"%mask"}, nil, `{value = dense<"0xFF">}`)
	op("constant", vf32, []string{"%pad"}, nil, "{value = 0.0}")
	op("make_token", Token, []string{"%t0"}, nil, "")
	for _, p := range []string{"a", "b", "c"} {
		op("reshape", NewTile([]int64{1}, NewPointer(Float32)), []string{"%" + p + "1"}, []string{"%" + p}, "")
		op("broadcast", vptr, []string{"%" + p + "base"}, []string{"%" + p + "1"}, "")
		op("offset", vptr, []string{"%" + p + "ptr"}, []string{"%" + p + "base", "%idx"}, "")
	}
	op("load_ptr_tko", NewFunction(nil, []Type{vf32, Token}), []string{"%av", "%t1"}, []string{"%aptr", "%mask", "%pad", "%t0"}, weak)
	op("load_ptr_tko", NewFunction(nil, []Type{vf32, Token}), []string{"%bv", "%t2"}, []string{"%bptr", "%mask", "%pad", "%t1"}, weak)
	op("reshape", square, []string{"%am"}, []string{"%av"}, "")
	op("reshape", square, []string{"%bm"}, []string{"%bv"}, "")
	op("constant", square, []string{"%acc"}, nil, "{value = 0.0}")
	op("mmaf", square, []string{"%cm"}, []string{"%am", "%bm", "%acc"}, "")
	op("reshape", vf32, []string{"%cv"}, []string{"%cm"}, "")
	op("store_ptr_tko", Token, []string{"%t3"}, []string{"%cptr", "%cv", "%mask", "%t2"}, weak)
	op("return", nil, nil, nil, "")
	return &Module{Name: "tile_mmaf_mod", Producer: "lib/nvidia/x/tileir", Functions: []*Function{fn}}
}

// checkGateModule enforces the gate's input rules: every operation is one
// NVIDIA's opcode table defines, and the module carries no comments, so
// nothing but its operations can reach the assembler.
func checkGateModule(m *Module) error {
	for _, fn := range m.Functions {
		for _, op := range fn.Operations {
			if _, ok := lookupOpSpec(op.OpCode); !ok {
				return fmt.Errorf("operation %q is not in opspec", op.OpCode)
			}
			if strings.Contains(op.Attributes, "//") {
				return fmt.Errorf("operation %q carries a comment in its attributes", op.OpCode)
			}
		}
	}
	if strings.Contains(m.String(), "//") {
		return fmt.Errorf("module text contains a comment")
	}
	return nil
}

// TestEncoderNativeFixturesEncode runs on every host: the gate's inputs
// satisfy its own rules and encode, so a native run fails only at the
// assembler.
func TestEncoderNativeFixturesEncode(t *testing.T) {
	for _, fx := range encoderNativeFixtures() {
		t.Run(fx.name, func(t *testing.T) {
			m := fx.module(t)
			if err := checkGateModule(m); err != nil {
				t.Fatal(err)
			}
			data, err := m.EncodeBytecode()
			if err != nil {
				t.Fatal(err)
			}
			if !tileiras.IsBytecode(data) {
				t.Fatal("encoder output lacks the Tile IR magic")
			}
		})
	}
}

// TestCheckGateModuleRefuses is the gate's mutation control: an invented
// operation and a comment are both refused.
func TestCheckGateModuleRefuses(t *testing.T) {
	m := rmsNormModule(t, 2, 1e-5)
	m.Functions[0].Operations[0].OpCode = "cuda_tile.reduce_sum"
	if err := checkGateModule(m); err == nil {
		t.Error("invented operation accepted")
	}
	m = rmsNormModule(t, 2, 1e-5)
	m.Functions[0].Operations[0].Attributes += " // hopper.reduce"
	if err := checkGateModule(m); err == nil {
		t.Error("comment accepted")
	}
}

// TestEncoderNativeAssembly hands this package's encoder output for rmsnorm,
// GEMV, a scalar matmul and a tile mmaf matmul to the real tileiras for each
// target in encoderNativeTargets, and requires a CUBIN for that target that
// defines the entry.
//
// Each fixture is encoded at every version in ASTBytecodeVersions. The
// assembler must accept exactly the versions its --list-versions names and
// refuse the others, so a tool that reads anything, or the wrong thing,
// fails. A body with an opcode no release defines must also be refused.
//
// With TILEIRAS_ENCODER_NATIVE unset it skips; set, an absent assembler
// fails. TILEIRAS_ENCODER_TOOLS lists the tileiras executables to run.
func TestEncoderNativeAssembly(t *testing.T) {
	switch os.Getenv(encoderNativeEnv) {
	case "":
		t.Skipf("%s=1 enables the real-tileiras encoder gate", encoderNativeEnv)
	case "1":
	default:
		t.Fatalf("%s must be 1", encoderNativeEnv)
	}
	tools := []string{""}
	if s := os.Getenv(encoderNativeToolsEnv); s != "" {
		tools = strings.Split(s, ",")
	}
	for _, tool := range tools {
		t.Run(toolLabel(tool), func(t *testing.T) {
			var base []tileiras.Option
			if tool != "" {
				base = append(base, tileiras.WithPath(tool))
			}
			readable, err := tileiras.BytecodeVersions(t.Context(), base...)
			if err != nil {
				t.Fatal(err)
			}
			chosen, err := ChooseBytecodeVersion(readable)
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("tileiras reads %v; chosen encoding %s", readable, chosen)
			assemble := func(t *testing.T, data []byte, target string) (*tileiras.Result, error) {
				ctx, cancel := context.WithTimeout(t.Context(), 2*time.Minute)
				defer cancel()
				return tileiras.Assemble(ctx, data, append([]tileiras.Option{tileiras.WithGPUName(target)}, base...)...)
			}
			for _, fx := range encoderNativeFixtures() {
				m := fx.module(t)
				if err := checkGateModule(m); err != nil {
					t.Fatalf("%s: %v", fx.name, err)
				}
				for _, v := range ASTBytecodeVersions() {
					data, err := m.EncodeBytecodeVersion(v)
					if err != nil {
						t.Fatalf("%s: encode %s: %v", fx.name, v, err)
					}
					want := slices.Contains(readable, v.String())
					for _, target := range encoderNativeTargets {
						t.Run(fx.name+"/"+v.String()+"/"+target, func(t *testing.T) {
							res, err := assemble(t, data, target)
							switch {
							case want && err != nil:
								t.Fatalf("tileiras rejected %d bytes (sha256 %x): %v", len(data), sha256.Sum256(data), err)
							case !want && err == nil:
								t.Fatalf("tileiras accepted version %s, which it does not list", v)
							case !want:
								t.Logf("refused as expected: %v", err)
								return
							}
							if err := checkGateCUBIN(res.CUBIN, fx.entry, target); err != nil {
								t.Fatal(err)
							}
							t.Logf("accepted: %d bytes in, %d byte CUBIN", len(data), len(res.CUBIN))
						})
					}
				}
			}
			t.Run("unknown_opcode", func(t *testing.T) {
				data, err := rmsNormModule(t, 2, 1e-5).EncodeBytecodeVersion(chosen)
				if err != nil {
					t.Fatal(err)
				}
				bad, err := corruptFirstOpcode(data)
				if err != nil {
					t.Fatal(err)
				}
				if _, err := assemble(t, bad, encoderNativeTargets[0]); err == nil {
					t.Fatal("tileiras accepted a body whose first opcode no release defines")
				} else {
					t.Logf("refused as expected: %v", err)
				}
			})
		})
	}
}

// corruptFirstOpcode replaces the first operation's opcode in the first
// function body with one past every opcode the table defines.
func corruptFirstOpcode(data []byte) ([]byte, error) {
	bm, err := DecodeBytecodeBytes(data)
	if err != nil {
		return nil, err
	}
	body := bm.Functions[0].BodyBytes
	if bytes.Count(data, body) != 1 {
		return nil, fmt.Errorf("function body is not unique in the file")
	}
	unused := uint32(0)
	for code := range OpcodeNames {
		unused = max(unused, code+1)
	}
	if unused >= 0x80 {
		return nil, fmt.Errorf("unused opcode 0x%x needs a multi-byte varint", unused)
	}
	bad := bytes.Clone(data)
	bad[bytes.Index(data, body)] = byte(unused)
	return bad, nil
}

func toolLabel(path string) string {
	if path == "" {
		return "default"
	}
	return strings.NewReplacer("/", "_").Replace(strings.Trim(path, "/"))
}

// checkGateCUBIN requires a CUBIN built for target that defines entry.
func checkGateCUBIN(cubin []byte, entry, target string) error {
	info, err := cudakernel.ParseCUBIN(cubin)
	if err != nil {
		return err
	}
	if info.Arch != target {
		return fmt.Errorf("cubin built for %q, want %s", info.Arch, target)
	}
	if !slices.Contains(info.Symbols, entry) {
		return fmt.Errorf("cubin symbols %q do not include %s", info.Symbols, entry)
	}
	return nil
}
