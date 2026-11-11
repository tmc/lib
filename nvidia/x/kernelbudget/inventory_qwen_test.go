package kernelbudget

import (
	"fmt"
	"go/ast"
	"go/constant"
	"go/parser"
	"go/token"
	"go/types"
	"path/filepath"
	"strconv"
)

// qwen is the qwen-egraph-infer example, package main of the examples
// module. OptimizeAndCompileQwen (egraph_opt.go, called from main.go:109)
// compiles the text generateQwenMegakernels builds from the plan it
// extracts. The text depends only on the plan, and the example's
// TestCensusSources holds it in testdata/census, failing when the
// generator's output differs; the units read those files.
const qwen = exNVIDIA + "/qwen-egraph-infer"

var qwenPackage = &goPackage{dir: qwen, goos: "linux"}

// qwenProgram is the NVRTC program name OptimizeAndCompileQwen gives.
const qwenProgram = "qwen_megakernels.cu"

// qwenUnit returns the unit compiling testdata/census/file of qwen as
// OptimizeAndCompileQwen does: nvrtcx.Compile with no headers and the
// options shippedOptions reads from it, nvrtcx.WithDeviceArch among them,
// so the targets are allArchs.
func qwenUnit(name, file string) unit {
	return unit{
		name:   "qwen-egraph-infer/" + name,
		archs:  allArchs,
		source: readFile(qwen + "/testdata/census/" + file),
		nvrtc: &nvrtcProgram{
			name:    qwenProgram,
			headers: func() (map[string]string, error) { return nil, nil },
			options: shippedOptions(qwenPackage, "egraph_opt.go", "OptimizeAndCompileQwen", qwenProgram),
		},
		kernels:    qwenKernels(),
		exceptions: exceptionsOn(allArchs, qwenTrigFrame, "QwenFusedRoPEStoreKV"),
	}
}

// qwenTrigFrame is the RoPE kernel's frame, in both variants and on every
// target: the slow path of the cosf and sinf of pos*freq. Past
// |x| >= 105615 (FSETP.GE ... 105615 in the SASS) each reduces its
// argument by Payne-Hanek: it multiplies the mantissa by the words of 2/pi
// (IMAD.WIDE.U32 by 0x3c439041 and the rest), stores the seven product
// words to a local array (STL.64 [R1], [R1+0x8], [R1+0x10], STL
// [R1+0x18]: 28 bytes, a 32-byte frame) and loads back the ones the
// exponent selects (LDL [R17], [R17+0x4], [R17+0x8]): a runtime-indexed
// local array in the CUDA math library, not a spill. The kernel calls
// cosf and sinf rather than sincosf, so the path appears twice, sharing
// the frame.
var qwenTrigFrame = exception{frame: 32, why: "cosf and sinf Payne-Hanek slow path: runtime-indexed 7-word local array (STL/LDL in SASS), no spill"}

func qwenUnits() []unit {
	return []unit{
		// The plan OptimizeAndCompileQwen extracts: fused RoPE and
		// SwiGLU. It is the only text the program compiles.
		qwenUnit("fused", "fused.cu"),
		// The same layer with no rewrite applied: the baseline RoPE,
		// GateUp and DownAdd variants, which generateQwenMegakernels
		// emits when the plan does not fuse them.
		qwenUnit("unfused", "unfused.cu"),
	}
}

// qwenKernels returns the seven entry functions with the largest block
// ForwardToken launches each with. The inventory is built without a
// testing.T, so a launch it cannot read panics.
func qwenKernels() []kernel {
	blocks, err := qwenLaunchBlocks()
	if err != nil {
		panic(fmt.Sprintf("%s: %v", qwen, err))
	}
	var ks []kernel
	for _, entry := range sortedKeys(blocks) {
		ks = append(ks, kernel{entry: entry, block: blocks[entry], launcher: qwen + "/gpu_engine.go QwenInferenceRuntime.ForwardToken"})
	}
	return ks
}

// qwenLaunchBlocks returns, by entry name, the largest threads per block
// QwenInferenceRuntime.ForwardToken launches each kernel with. It maps
// each FusedQwenEngine field to the function OptimizeAndCompileQwen
// loads into it, then evaluates the x argument of each
// cudalaunch.Kernel(rt.engine.field)...Block(x, 1, 1) chain, with headDim
// the HeadDimVal of DefaultQwenConfig (config.go): the RoPE launch uses
// headDim/2 threads, which a model's config.json can change. A chain
// requesting dynamic shared memory, or a loaded function with no launch,
// is an error.
func qwenLaunchBlocks() (map[string]int, error) {
	fields, err := qwenEngineFields()
	if err != nil {
		return nil, err
	}
	headDim, err := qwenDefaultHeadDim()
	if err != nil {
		return nil, err
	}
	body, err := qwenPackage.funcBody("gpu_engine.go", "QwenInferenceRuntime.ForwardToken")
	if err != nil {
		return nil, err
	}
	pkg := types.NewPackage(qwen, "main")
	pkg.Scope().Insert(types.NewConst(token.NoPos, pkg, "headDim", types.Typ[types.UntypedInt], constant.MakeInt64(int64(headDim))))

	blocks := make(map[string]int)
	ast.Inspect(body, func(n ast.Node) bool {
		if err != nil {
			return false
		}
		call, ok := n.(*ast.CallExpr)
		if !ok {
			return true
		}
		sel, ok := call.Fun.(*ast.SelectorExpr)
		if !ok || sel.Sel.Name != "Block" || len(call.Args) != 3 {
			return true
		}
		field, ok := qwenLaunchedField(sel.X)
		if !ok {
			err = fmt.Errorf("Block(%s) is not on cudalaunch.Kernel(rt.engine.field) with no SharedMem", exprString(call.Args[0]))
			return false
		}
		entry, ok := fields[field]
		if !ok {
			err = fmt.Errorf("launch of rt.engine.%s, which OptimizeAndCompileQwen does not load", field)
			return false
		}
		for _, a := range call.Args[1:] {
			if lit, ok := a.(*ast.BasicLit); !ok || lit.Value != "1" {
				err = fmt.Errorf("launch of %s: Block(%s, ...) is not one-dimensional", entry, exprString(call.Args[0]))
				return false
			}
		}
		tv, e := types.Eval(token.NewFileSet(), pkg, token.NoPos, exprString(call.Args[0]))
		if e != nil || tv.Value == nil {
			err = fmt.Errorf("launch of %s: cannot evaluate Block(%s, ...): %v", entry, exprString(call.Args[0]), e)
			return false
		}
		b, exact := constant.Int64Val(tv.Value)
		if !exact {
			err = fmt.Errorf("launch of %s: block %s", entry, tv.Value)
			return false
		}
		blocks[entry] = max(blocks[entry], int(b))
		return true
	})
	if err != nil {
		return nil, err
	}
	for _, entry := range fields {
		if _, ok := blocks[entry]; !ok {
			return nil, fmt.Errorf("%s is loaded and not launched by ForwardToken", entry)
		}
	}
	return blocks, nil
}

// qwenLaunchedField reports the field F of the launch chain x, which must
// be cudalaunch.Kernel(rt.engine.F) followed by Grid calls only.
func qwenLaunchedField(x ast.Expr) (string, bool) {
	for {
		call, ok := x.(*ast.CallExpr)
		if !ok {
			return "", false
		}
		if name, ok := selector(call.Fun, "cudalaunch"); ok {
			if name != "Kernel" || len(call.Args) != 1 {
				return "", false
			}
			f, ok := call.Args[0].(*ast.SelectorExpr)
			if !ok {
				return "", false
			}
			eng, ok := f.X.(*ast.SelectorExpr)
			if !ok || eng.Sel.Name != "engine" {
				return "", false
			}
			return f.Sel.Name, true
		}
		sel, ok := call.Fun.(*ast.SelectorExpr)
		if !ok || sel.Sel.Name != "Grid" {
			return "", false
		}
		x = sel.X
	}
}

// qwenEngineFields returns, by FusedQwenEngine field, the name of the
// function OptimizeAndCompileQwen loads into it: v, _ :=
// loaded.Function("Name") and then field: v in the returned literal.
func qwenEngineFields() (map[string]string, error) {
	body, err := qwenPackage.funcBody("egraph_opt.go", "OptimizeAndCompileQwen")
	if err != nil {
		return nil, err
	}
	vars := make(map[string]string)
	fields := make(map[string]string)
	ast.Inspect(body, func(n ast.Node) bool {
		switch n := n.(type) {
		case *ast.AssignStmt:
			if len(n.Lhs) == 0 || len(n.Rhs) != 1 {
				break
			}
			id, ok := n.Lhs[0].(*ast.Ident)
			call, ok2 := n.Rhs[0].(*ast.CallExpr)
			if !ok || !ok2 || len(call.Args) != 1 {
				break
			}
			if sel, ok := call.Fun.(*ast.SelectorExpr); !ok || sel.Sel.Name != "Function" {
				break
			}
			if s, ok := qwenPackage.evalString(call.Args[0]); ok {
				vars[id.Name] = s
			}
		case *ast.KeyValueExpr:
			k, ok := n.Key.(*ast.Ident)
			v, ok2 := n.Value.(*ast.Ident)
			if ok && ok2 {
				if name, ok := vars[v.Name]; ok {
					fields[k.Name] = name
				}
			}
		}
		return true
	})
	if len(vars) == 0 || len(fields) != len(vars) {
		return nil, fmt.Errorf("OptimizeAndCompileQwen: %d functions loaded, %d stored in engine fields", len(vars), len(fields))
	}
	return fields, nil
}

// qwenDefaultHeadDim returns HeadDimVal of the literal DefaultQwenConfig
// returns (config.go).
func qwenDefaultHeadDim() (int, error) {
	f, err := parser.ParseFile(token.NewFileSet(), filepath.Join(root, qwen, "config.go"), nil, parser.SkipObjectResolution)
	if err != nil {
		return 0, err
	}
	for _, d := range f.Decls {
		fd, ok := d.(*ast.FuncDecl)
		if !ok || fd.Recv != nil || fd.Name.Name != "DefaultQwenConfig" {
			continue
		}
		v := -1
		ast.Inspect(fd.Body, func(n ast.Node) bool {
			kv, ok := n.(*ast.KeyValueExpr)
			if !ok {
				return true
			}
			if k, ok := kv.Key.(*ast.Ident); ok && k.Name == "HeadDimVal" {
				if lit, ok := kv.Value.(*ast.BasicLit); ok && lit.Kind == token.INT {
					if n, err := strconv.Atoi(lit.Value); err == nil {
						v = n
					}
				}
			}
			return true
		})
		if v < 0 {
			break
		}
		return v, nil
	}
	return 0, fmt.Errorf("no integer HeadDimVal in DefaultQwenConfig")
}
