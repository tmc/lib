//go:build !tpu

package main

import (
	"bufio"
	"encoding/json"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/egraph/stepplan"
)

type serveCUDAOracleParams struct {
	splitBlocks        int
	maxSplits          int
	normThreadsDivisor int
	attnKernGroup4     string
	attnKernGroup8     string
}

func parseServeCUDAOracleParams(t *testing.T, f *ast.File) serveCUDAOracleParams {
	t.Helper()
	var p serveCUDAOracleParams
	kernelTagByField := map[string]string{}

	for _, decl := range f.Decls {
		switch d := decl.(type) {
		case *ast.GenDecl:
			for _, spec := range d.Specs {
				switch s := spec.(type) {
				case *ast.ValueSpec:
					for i, name := range s.Names {
						if i >= len(s.Values) {
							continue
						}
						lit, ok := s.Values[i].(*ast.BasicLit)
						if !ok || lit.Kind != token.INT {
							continue
						}
						val, err := strconv.Atoi(lit.Value)
						if err != nil {
							continue
						}
						switch name.Name {
						case "serveSplitBlocks":
							p.splitBlocks = val
						case "serveMaxSplits":
							p.maxSplits = val
						}
					}
				case *ast.TypeSpec:
					if s.Name.Name != "serveKernels" {
						continue
					}
					st, ok := s.Type.(*ast.StructType)
					if !ok {
						continue
					}
					for _, fld := range st.Fields.List {
						if fld.Tag == nil || len(fld.Names) == 0 {
							continue
						}
						tag := reflect.StructTag(strings.Trim(fld.Tag.Value, "`"))
						if c := tag.Get("cuda"); c != "" {
							kernelTagByField[fld.Names[0].Name] = c
						}
					}
				}
			}
		case *ast.FuncDecl:
			switch d.Name.Name {
			case "newServeStep", "newServeStepWithSettings":
				var defaultField, group4Field string
				ast.Inspect(d.Body, func(n ast.Node) bool {
					if iff, ok := n.(*ast.IfStmt); ok {
						if bin, ok := iff.Cond.(*ast.BinaryExpr); ok && bin.Op == token.LEQ {
							if id, ok := bin.X.(*ast.Ident); ok && id.Name == "group" {
								ast.Inspect(iff.Body, func(in ast.Node) bool {
									if as, ok := in.(*ast.AssignStmt); ok && len(as.Lhs) == 1 && len(as.Rhs) == 1 {
										if selL, ok := as.Lhs[0].(*ast.SelectorExpr); ok && selL.Sel.Name == "attention" {
											if selR, ok := as.Rhs[0].(*ast.SelectorExpr); ok {
												group4Field = selR.Sel.Name
											}
										}
									}
									return true
								})
								return false
							}
						}
					}
					if as, ok := n.(*ast.AssignStmt); ok && len(as.Lhs) == 1 && len(as.Rhs) == 1 {
						if selL, ok := as.Lhs[0].(*ast.SelectorExpr); ok && selL.Sel.Name == "attention" {
							if selR, ok := as.Rhs[0].(*ast.SelectorExpr); ok && defaultField == "" {
								defaultField = selR.Sel.Name
							}
						}
					}
					return true
				})
				p.attnKernGroup8 = kernelTagByField[defaultField]
				p.attnKernGroup4 = kernelTagByField[group4Field]
			case "ops":
				if d.Recv == nil {
					continue
				}
				ast.Inspect(d.Body, func(n ast.Node) bool {
					as, ok := n.(*ast.AssignStmt)
					if !ok || len(as.Lhs) != 1 || len(as.Rhs) != 1 {
						return true
					}
					id, ok := as.Lhs[0].(*ast.Ident)
					if !ok || id.Name != "normThreads" {
						return true
					}
					call, ok := as.Rhs[0].(*ast.CallExpr)
					if !ok || len(call.Args) != 1 {
						return true
					}
					bin, ok := call.Args[0].(*ast.BinaryExpr)
					if !ok || bin.Op != token.QUO {
						return true
					}
					lit, ok := bin.Y.(*ast.BasicLit)
					if !ok || lit.Kind != token.INT {
						return true
					}
					if div, err := strconv.Atoi(lit.Value); err == nil {
						p.normThreadsDivisor = div
					}
					return true
				})
			}
		}
	}
	if p.splitBlocks <= 0 || p.maxSplits <= 0 || p.normThreadsDivisor <= 0 || p.attnKernGroup4 == "" || p.attnKernGroup8 == "" {
		t.Fatalf("incomplete serve_cuda.go oracle params: %+v", p)
	}
	return p
}

func TestStepPlanExpressivenessServeCUDA(t *testing.T) {
	// 1. Verify ServeRows and ServeWidths match serve_plan_cache.go:serveRows and serveWidths identically.
	for n := 1; n <= 4096; n++ {
		got := stepplan.ServeRows(n)
		want := serveRows(n)
		if got != want {
			t.Fatalf("ServeRows(%d) = %d, want %d", n, got, want)
		}
	}
	for _, maxRows := range []int{64, 512, 2048, 4096} {
		gotW := stepplan.ServeWidths(maxRows)
		wantW := serveWidths(maxRows)
		if !slices.Equal(gotW, wantW) {
			t.Fatalf("ServeWidths(%d) = %v, want %v", maxRows, gotW, wantW)
		}
	}

	// 2. Parse serve_cuda.go AST to verify the stage/kernel structure and launch constants of (*serveStep).ops(sh).
	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, "serve_cuda.go", nil, 0)
	if err != nil {
		t.Fatalf("parse serve_cuda.go: %v", err)
	}
	oracleParams := parseServeCUDAOracleParams(t, f)

	var foundOpsMethod bool
	var stageLiterals []string
	for _, decl := range f.Decls {
		fn, ok := decl.(*ast.FuncDecl)
		if !ok || fn.Name.Name != "ops" || fn.Recv == nil {
			continue
		}
		foundOpsMethod = true
		ast.Inspect(fn.Body, func(n ast.Node) bool {
			if lit, ok := n.(*ast.BasicLit); ok && lit.Kind == token.STRING {
				stageLiterals = append(stageLiterals, strings.Trim(lit.Value, `"`))
			}
			return true
		})
	}
	if !foundOpsMethod {
		t.Fatal("failed to locate (*serveStep).ops in serve_cuda.go")
	}
	wantStages := []string{
		"embed", "norm", "qkv", "rope-store", "attention", "attention-combine",
		"tile-attention", "attn-quant", "o", "norm", "gate-up", "swiglu", "down",
		"final-norm", "lm-head", "argmax",
	}
	if !slices.Equal(stageLiterals, wantStages) {
		t.Fatalf("serve_cuda.go:ops stage literals = %v, want %v", stageLiterals, wantStages)
	}

	// 3. Zero-diff comparison between stepplan.LowerServeOps and referenceServeOps(dims, sh, oracleParams)
	// across BF16 (GQA group=4 and group=8) and FP8 buckets, plus 1-kernel planted mutant control.
	dimsBF16 := stepplan.DefaultLlama1BModelDims()
	dimsGQA8 := dimsBF16
	dimsGQA8.Heads = 64
	dimsFP8 := dimsBF16
	dimsFP8.DType = "fp8"
	dimsFP8.ScaleLogits = true

	shapes := []serveShape{
		{rows: 1, outputs: 1, singles: 1, tiles: false},
		{rows: 4, outputs: 4, singles: 4, tiles: false},
		{rows: 16, outputs: 16, singles: 16, tiles: false},
		{rows: 64, outputs: 64, singles: 64, tiles: false},
		{rows: 416, outputs: 1, singles: 0, tiles: true},
		{rows: 512, outputs: 2, singles: 1, tiles: true},
		{rows: 2048, outputs: 1, singles: 0, tiles: true},
		{rows: 4096, outputs: 1, singles: 0, tiles: true},
	}

	for _, dims := range []stepplan.ModelDims{dimsBF16, dimsGQA8, dimsFP8} {
		for _, sh := range shapes {
			bk := stepplan.BucketKey{
				DecodeRows: sh.singles,
				PromptRows: max(0, sh.rows-sh.singles),
				PaddedRows: sh.rows,
				OutputRows: sh.outputs,
				SingleRows: sh.singles,
				Tiles:      sh.tiles,
			}
			got := stepplan.LowerServeOps(dims, bk)
			want := referenceServeOps(dims, sh, oracleParams)
			if diffs := stepplan.DiffLaunchOps(got, want); len(diffs) != 0 {
				t.Fatalf("DiffLaunchOps(dtype=%s, heads=%d, sh=%+v) mismatch: %+v", dims.DType, dims.Heads, sh, diffs)
			}

			// 1-kernel planted mutant control: mutating 1 kernel name must report exactly 1 diff.
			mutant := append([]stepplan.LaunchOp(nil), got...)
			mutant[len(mutant)/2].Kernel = "MutantServeKernel"
			mDiffs := stepplan.DiffLaunchOps(mutant, want)
			if len(mDiffs) != 1 || mDiffs[0].Field != "Kernel" {
				t.Fatalf("planted mutant on sh=%+v produced %d diffs (%+v), want 1", sh, len(mDiffs), mDiffs)
			}
		}
	}

	// 4. Replay the embedded 48-step L4 sample in nvidia/x/egraph/stepplan/testdata
	// and optional external trace logs when LLAMA_STEPPLAN_TRACE_GLOB is set.
	embeddedTrace := filepath.Join("..", "..", "nvidia", "x", "egraph", "stepplan", "testdata", "lane58_l4_recorded_steps.jsonl")
	verifiedEmbedded := verifyStepTraceFile(t, embeddedTrace)
	if verifiedEmbedded < 40 {
		t.Fatalf("verified %d steps in %s, want >= 40", verifiedEmbedded, embeddedTrace)
	}

	if traceGlob := strings.TrimSpace(os.Getenv("LLAMA_STEPPLAN_TRACE_GLOB")); traceGlob != "" {
		matches, _ := filepath.Glob(traceGlob)
		if len(matches) > 0 {
			totalSteps := 0
			for _, p := range matches {
				totalSteps += verifyStepTraceFile(t, p)
			}
			t.Logf("verified %d recorded L4 serving steps across %d files with 0 mismatches", totalSteps, len(matches))
		}
	}
}

func verifyStepTraceFile(t *testing.T, path string) int {
	t.Helper()
	f, err := os.Open(path)
	if err != nil {
		t.Fatalf("open %s: %v", path, err)
	}
	defer f.Close()

	dims := stepplan.DefaultLlama1BModelDims()
	count := 0
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		var rec serveStepRecord
		if err := json.Unmarshal([]byte(line), &rec); err != nil {
			t.Fatalf("%s: unmarshal %q: %v", path, line, err)
		}
		count++
		var gotLaunches int
		if rec.GraphOrEager == "graph_hit" {
			gotLaunches = 1
		} else {
			ops := stepplan.LowerServeOps(dims, stepplan.BucketKey{
				DecodeRows: rec.DecodeRows,
				PromptRows: rec.PromptRows,
				PaddedRows: rec.PaddedRows,
				OutputRows: rec.OutputRows,
				SingleRows: rec.SingleRows,
				Tiles:      rec.HasTiles,
			})
			gotLaunches = len(ops)
		}
		if gotLaunches != rec.LaunchCount {
			t.Fatalf("%s step %d (%+v): got %d launches, want %d", path, rec.StepID, rec, gotLaunches, rec.LaunchCount)
		}
	}
	if err := sc.Err(); err != nil {
		t.Fatalf("scan %s: %v", path, err)
	}
	return count
}

func referenceServeOps(dims stepplan.ModelDims, sh serveShape, oracle serveCUDAOracleParams) []stepplan.LaunchOp {
	m := sh.rows
	mo := sh.outputs
	ms := sh.singles
	fp8 := dims.DType == "fp8"
	splits := min(oracle.maxSplits, max(1, oracle.splitBlocks/(dims.KVHeads*m)))
	if fp8 {
		splits = 1
	}
	normKern := "ServeRMSNorm"
	if fp8 {
		normKern = "ServeRMSNormFP8"
	}
	normBlock := [3]uint32{uint32(dims.Hidden / oracle.normThreadsDivisor), 1, 1}
	attnKern := oracle.attnKernGroup8
	if dims.Heads/dims.KVHeads <= 4 {
		attnKern = oracle.attnKernGroup4
	}
	swigluKern := "ServeSwiGLU"
	swigluGrid := [3]uint32{uint32((dims.Intermediate/4 + 255) / 256), uint32(m), 1}
	if fp8 {
		swigluKern = "ServeSwiGLUFP8"
		swigluGrid = [3]uint32{uint32(m), 1, 1}
	}

	var ops []stepplan.LaunchOp
	ops = append(ops, stepplan.LaunchOp{
		Stage: "embed", Kernel: "ServeEmbed", Layer: -1, Rows: m,
		Grid: [3]uint32{uint32(m), 1, 1}, Block: [3]uint32{256, 1, 1}, DType: dims.DType,
	})
	for i := 0; i < dims.Layers; i++ {
		ops = append(ops,
			stepplan.LaunchOp{Stage: "norm", Kernel: normKern, Layer: i, Rows: m, Grid: [3]uint32{uint32(m), 1, 1}, Block: normBlock, DType: dims.DType},
			stepplan.LaunchOp{Stage: "qkv", Kernel: "cublaslt:qkv", Layer: i, Rows: m, Grid: [3]uint32{uint32(m), 1, 1}, Block: [3]uint32{1, 1, 1}, DType: dims.DType},
			stepplan.LaunchOp{Stage: "rope-store", Kernel: "ServeRoPEStore", Layer: i, Rows: m, Grid: [3]uint32{uint32(m), 1, 1}, Block: [3]uint32{uint32(dims.Heads * dims.HeadDim / 2), 1, 1}, DType: dims.DType},
		)
		if ms > 0 {
			ops = append(ops, stepplan.LaunchOp{
				Stage: "attention", Kernel: attnKern, Layer: i, Rows: ms,
				Grid: [3]uint32{uint32(dims.KVHeads), uint32(ms), uint32(splits)}, Block: [3]uint32{128, 1, 1}, DType: dims.DType,
			})
			if splits > 1 {
				ops = append(ops, stepplan.LaunchOp{
					Stage: "attention-combine", Kernel: "ServeAttentionCombine", Layer: i, Rows: ms,
					Grid: [3]uint32{uint32(dims.KVHeads), uint32(ms), 1}, Block: [3]uint32{128, 1, 1}, DType: dims.DType,
				})
			}
		}
		if sh.tiles {
			ops = append(ops, stepplan.LaunchOp{
				Stage: "tile-attention", Kernel: "ServePrefillAttention", Layer: i, Rows: m,
				Grid: [3]uint32{uint32(dims.KVHeads), uint32(m / 2), 1}, Block: [3]uint32{128, 1, 1}, DType: dims.DType,
			})
		}
		if fp8 {
			ops = append(ops, stepplan.LaunchOp{
				Stage: "attn-quant", Kernel: "ServeQuantRowsBF16ToFP8", Layer: i, Rows: m,
				Grid: [3]uint32{uint32(m), 1, 1}, Block: [3]uint32{256, 1, 1}, DType: dims.DType,
			})
		}
		ops = append(ops,
			stepplan.LaunchOp{Stage: "o", Kernel: "cublaslt:o", Layer: i, Rows: m, Grid: [3]uint32{uint32(m), 1, 1}, Block: [3]uint32{1, 1, 1}, DType: dims.DType},
			stepplan.LaunchOp{Stage: "norm", Kernel: normKern, Layer: i, Rows: m, Grid: [3]uint32{uint32(m), 1, 1}, Block: normBlock, DType: dims.DType},
			stepplan.LaunchOp{Stage: "gate-up", Kernel: "cublaslt:gate-up", Layer: i, Rows: m, Grid: [3]uint32{uint32(m), 1, 1}, Block: [3]uint32{1, 1, 1}, DType: dims.DType},
			stepplan.LaunchOp{Stage: "swiglu", Kernel: swigluKern, Layer: i, Rows: m, Grid: swigluGrid, Block: [3]uint32{256, 1, 1}, DType: dims.DType},
			stepplan.LaunchOp{Stage: "down", Kernel: "cublaslt:down", Layer: i, Rows: m, Grid: [3]uint32{uint32(m), 1, 1}, Block: [3]uint32{1, 1, 1}, DType: dims.DType},
		)
	}
	if mo > 0 {
		ops = append(ops,
			stepplan.LaunchOp{Stage: "final-norm", Kernel: normKern, Layer: -1, Rows: mo, Grid: [3]uint32{uint32(mo), 1, 1}, Block: normBlock, DType: dims.DType},
			stepplan.LaunchOp{Stage: "lm-head", Kernel: "cublaslt:lm-head", Layer: -1, Rows: mo, Grid: [3]uint32{uint32(mo), 1, 1}, Block: [3]uint32{1, 1, 1}, DType: dims.DType},
		)
		if fp8 && dims.ScaleLogits {
			ops = append(ops, stepplan.LaunchOp{
				Stage: "scale-logits", Kernel: "ServeScaleLogitsFP8", Layer: -1, Rows: mo,
				Grid: [3]uint32{uint32((dims.Vocab/4 + 255) / 256), uint32(mo), 1}, Block: [3]uint32{256, 1, 1}, DType: dims.DType,
			})
		}
		ops = append(ops, stepplan.LaunchOp{
			Stage: "argmax", Kernel: "ServeArgmax", Layer: -1, Rows: mo,
			Grid: [3]uint32{uint32(mo), 1, 1}, Block: [3]uint32{256, 1, 1}, DType: dims.DType,
		})
	}
	return ops
}
