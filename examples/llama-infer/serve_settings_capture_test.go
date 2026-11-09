//go:build !tpu

package main

import (
	"go/ast"
	"go/parser"
	"go/token"
	"slices"
	"testing"
)

func TestServeStepAllocRowsAndPlannedWarmShapes(t *testing.T) {
	def := defaultServeSettingsSnapshot()
	if got := serveStepAllocRows(def); got != 512 {
		t.Fatalf("default serveStepAllocRows = %d, want 512", got)
	}
	if got := len(serveWidths(serveStepAllocRows(def))); got != 26 {
		t.Fatalf("default GEMM plan widths = %d, want 26", got)
	}
	wide := *def
	wide.Model.MaxAllocRows = 2048
	if got := serveStepAllocRows(&wide); got != 2048 {
		t.Fatalf("wide serveStepAllocRows = %d, want 2048", got)
	}
	if shouldPreCaptureGraphs(def) {
		t.Fatal("default shouldPreCaptureGraphs = true, want false")
	}

	// Default bf16 and fp8 initial attach preserve existing graphs (so FP8
	// decode graphs captured by newServeStepWithSettings are not destroyed by
	// setSettings -> warmSettings) and pre-capture 0 new shapes.
	for _, fp8 := range []bool{false, true} {
		shapes, preserve := plannedWarmShapes(def, fp8, true, 64, true)
		if len(shapes) != 0 || !preserve {
			t.Fatalf("initialAttach fp8=%v: shapes=%d preserve=%v, want 0 shapes and preserve=true", fp8, len(shapes), preserve)
		}
	}

	// Live transition with PreCaptureGraphs=false: bf16 captures 0 shapes on
	// the transition path; fp8 re-captures the 9 decode shapes.
	if shapes, preserve := plannedWarmShapes(def, false, true, 64, false); len(shapes) != 0 || preserve {
		t.Fatalf("bf16 live transition: shapes=%d preserve=%v, want 0 and false", len(shapes), preserve)
	}
	fp8Shapes, preserve := plannedWarmShapes(def, true, true, 64, false)
	if preserve || !slices.Equal(fp8Shapes, fp8DecodeWarmShapes()) || len(fp8Shapes) != 9 {
		t.Fatalf("fp8 live transition: shapes=%v preserve=%v, want %v and false", fp8Shapes, preserve, fp8DecodeWarmShapes())
	}

	// Opt-in PreCaptureGraphs=true captures the full warm shape set unless Eager=true.
	precapture := *def
	precapture.Prefill.PreCaptureGraphs = true
	warm, preserve := plannedWarmShapes(&precapture, false, true, 64, true)
	if preserve || len(warm) == 0 || len(warm) != len(settingsWarmShapes(&precapture, true, 64)) {
		t.Fatalf("opt-in PreCaptureGraphs: shapes=%d preserve=%v", len(warm), preserve)
	}
	precapture.Prefill.Eager = true
	if shapes, preserve := plannedWarmShapes(&precapture, true, true, 64, true); len(shapes) != 0 || preserve {
		t.Fatalf("eager mode: shapes=%d preserve=%v, want 0 and false", len(shapes), preserve)
	}
}

// Darwin cannot execute CUDA capture. This source gate checks that:
//  1. newServeStepWithSettings sizes maxRows via serveStepAllocRows(snapshot),
//  2. warmSettings plans graph capture via plannedWarmShapes and never calls
//     settingsWarmShapes directly, and
//  3. runTraced calls s.graph(sh) unconditionally on first use without any
//     s.managed branch or enclosing if/switch statement.
func TestStepCapturesMissingShapeOnFirstUse(t *testing.T) {
	if s := defaultServeSettingsSnapshot(); s.Prefill.PreCaptureGraphs {
		t.Fatal("default PreCaptureGraphs = true, want false so startup does not pre-capture 1,718 graphs")
	}
	f, err := parser.ParseFile(token.NewFileSet(), "serve_cuda.go", nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	foundAllocCall := false
	foundGraphCall := false
	ast.Inspect(f, func(n ast.Node) bool {
		fn, ok := n.(*ast.FuncDecl)
		if !ok {
			return true
		}
		if fn.Name.Name == "newServeStepWithSettings" {
			ast.Inspect(fn.Body, func(n ast.Node) bool {
				a, ok := n.(*ast.AssignStmt)
				if !ok || len(a.Lhs) != 1 || len(a.Rhs) != 1 {
					return true
				}
				lhs, ok := a.Lhs[0].(*ast.Ident)
				if !ok || lhs.Name != "maxRows" {
					return true
				}
				call, ok := a.Rhs[0].(*ast.CallExpr)
				if !ok || len(call.Args) != 1 {
					t.Errorf("newServeStepWithSettings maxRows assignment must be serveStepAllocRows(snapshot)")
					return false
				}
				callee, ok := call.Fun.(*ast.Ident)
				arg, argOK := call.Args[0].(*ast.Ident)
				if !ok || callee.Name != "serveStepAllocRows" || !argOK || arg.Name != "snapshot" {
					t.Errorf("newServeStepWithSettings maxRows must call serveStepAllocRows(snapshot)")
				} else {
					foundAllocCall = true
				}
				return false
			})
			return false
		}
		if fn.Name.Name != "run" && fn.Name.Name != "runTraced" {
			return true
		}
		var stack []ast.Node
		ast.Inspect(fn.Body, func(n ast.Node) bool {
			if n == nil {
				stack = stack[:len(stack)-1]
				return false
			}
			stack = append(stack, n)
			if sel, ok := n.(*ast.SelectorExpr); ok && sel.Sel.Name == "managed" {
				t.Errorf("%s references s.managed", fn.Name.Name)
			}
			call, ok := n.(*ast.CallExpr)
			if !ok {
				return true
			}
			sel, ok := call.Fun.(*ast.SelectorExpr)
			if !ok || sel.Sel.Name != "graph" {
				return true
			}
			foundGraphCall = true
			// Inside the s.dev.WithContextfunc literal, s.graph(sh) must not be
			// guarded by any enclosing IfStmt or SwitchStmt.
			for i := len(stack) - 1; i >= 0; i-- {
				if _, isFuncLit := stack[i].(*ast.FuncLit); isFuncLit {
					break
				}
				switch stack[i].(type) {
				case *ast.IfStmt, *ast.SwitchStmt, *ast.TypeSwitchStmt:
					t.Errorf("%s guards s.graph(sh) inside a conditional statement", fn.Name.Name)
				}
			}
			return true
		})
		return false
	})
	if !foundAllocCall {
		t.Fatal("newServeStepWithSettings does not assign maxRows := serveStepAllocRows(snapshot)")
	}
	if !foundGraphCall {
		t.Fatal("runTraced does not call s.graph(sh) for first-use capture/replay")
	}

	sf, err := parser.ParseFile(token.NewFileSet(), "serve_settings_cuda.go", nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	foundPlannedCall := false
	ast.Inspect(sf, func(n ast.Node) bool {
		fn, ok := n.(*ast.FuncDecl)
		if !ok || fn.Name.Name != "warmSettings" {
			return true
		}
		ast.Inspect(fn.Body, func(n ast.Node) bool {
			call, ok := n.(*ast.CallExpr)
			if !ok {
				return true
			}
			if ident, ok := call.Fun.(*ast.Ident); ok {
				switch ident.Name {
				case "plannedWarmShapes":
					foundPlannedCall = true
				case "settingsWarmShapes":
					t.Error("warmSettings calls settingsWarmShapes directly instead of plannedWarmShapes")
				}
			}
			return true
		})
		return false
	})
	if !foundPlannedCall {
		t.Fatal("warmSettings does not call plannedWarmShapes")
	}
}
