//go:build !tpu

package main

import (
	"go/ast"
	"go/parser"
	"go/token"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/stepdesc"
)

func TestServeStepAllocRowsAndPlannedWarmShapes(t *testing.T) {
	def := defaultServeSettingsSnapshot()
	if got := serveStepAllocRows(def); got != 512 {
		t.Fatalf("default serveStepAllocRows = %d, want 512", got)
	}
	if got := len(stepdesc.PadWidths(serveStepAllocRows(def))); got != 26 {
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
//  3. the step core, runWith, calls s.graphFor(sh, eager) on first use with
//     no enclosing if/switch statement, no return before it and no later
//     assignment to its result; eager is only ever s.eager or ctl.eager;
//     run, runTraced and runSampled only return s.runWith(...) with a nil
//     control (and, for run, a nil sampler and plan); graph only returns s.graphFor(sh, s.eager); and
//     none of these reference s.managed.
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
		switch fn.Name.Name {
		case "run", "runTraced", "runSampled":
			// run passes no sampler and no plan, runTraced and runSampled
			// their own; none passes a control.
			nils := map[string]int{"run": 3, "runTraced": 1, "runSampled": 1}[fn.Name.Name]
			call := returnedCall(fn, "runWith")
			if call == nil || len(call.Args) < nils {
				t.Errorf("%s does more than return s.runWith(...)", fn.Name.Name)
				break
			}
			for _, a := range call.Args[len(call.Args)-nils:] {
				if id, ok := a.(*ast.Ident); !ok || id.Name != "nil" {
					t.Errorf("%s passes s.runWith a non-nil plan or control", fn.Name.Name)
				}
			}
		case "graph":
			call := returnedCall(fn, "graphFor")
			if call == nil || len(call.Args) != 2 || !isSelector(call.Args[1], "eager") {
				t.Error("graph does more than return s.graphFor(sh, s.eager)")
			}
		case "graphFor":
		case "runWith":
			foundGraphCall = checkStepCapture(t, fn)
		default:
			return false
		}
		ast.Inspect(fn.Body, func(n ast.Node) bool {
			if isSelector(n, "managed") {
				t.Errorf("%s references s.managed", fn.Name.Name)
			}
			return true
		})
		return false
	})
	if !foundAllocCall {
		t.Fatal("newServeStepWithSettings does not assign maxRows := serveStepAllocRows(snapshot)")
	}
	if !foundGraphCall {
		t.Fatal("runWith does not call s.graphFor(sh, eager) for first-use capture/replay")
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

// returnedCall returns the call of method name when fn's body is a single
// return of that call, and nil otherwise.
func returnedCall(fn *ast.FuncDecl, name string) *ast.CallExpr {
	if len(fn.Body.List) != 1 {
		return nil
	}
	ret, ok := fn.Body.List[0].(*ast.ReturnStmt)
	if !ok || len(ret.Results) != 1 {
		return nil
	}
	call, ok := ret.Results[0].(*ast.CallExpr)
	if !ok || !isSelector(call.Fun, name) {
		return nil
	}
	return call
}

func isSelector(n ast.Node, name string) bool {
	sel, ok := n.(*ast.SelectorExpr)
	return ok && sel.Sel.Name == name
}

// checkStepCapture checks the s.graphFor call in runWith and reports
// whether there is one.
func checkStepCapture(t *testing.T, fn *ast.FuncDecl) bool {
	t.Helper()
	found := false
	var stack []ast.Node
	ast.Inspect(fn.Body, func(n ast.Node) bool {
		if n == nil {
			stack = stack[:len(stack)-1]
			return false
		}
		stack = append(stack, n)
		if a, ok := n.(*ast.AssignStmt); ok {
			for i, lhs := range a.Lhs {
				if id, ok := lhs.(*ast.Ident); ok && id.Name == "eager" && (len(a.Rhs) != len(a.Lhs) || !isSelector(a.Rhs[i], "eager")) {
					t.Error("runWith sets eager from something other than s.eager or ctl.eager")
				}
			}
		}
		call, ok := n.(*ast.CallExpr)
		if !ok || !isSelector(call.Fun, "graphFor") {
			return true
		}
		found = true
		if len(call.Args) != 2 {
			t.Error("runWith calls s.graphFor without (sh, eager)")
		} else if id, ok := call.Args[1].(*ast.Ident); !ok || id.Name != "eager" {
			t.Error("runWith calls s.graphFor with an eager argument other than eager")
		}
		var lit *ast.FuncLit
		for i := len(stack) - 1; i >= 0 && lit == nil; i-- {
			switch x := stack[i].(type) {
			case *ast.FuncLit:
				lit = x
			case *ast.IfStmt, *ast.SwitchStmt, *ast.TypeSwitchStmt, *ast.SelectStmt:
				t.Error("runWith guards s.graphFor inside a conditional statement")
			}
		}
		if lit == nil {
			t.Error("runWith calls s.graphFor outside the device context closure")
			return true
		}
		def, ok := stack[len(stack)-2].(*ast.AssignStmt)
		if !ok || def.Tok != token.DEFINE || len(def.Lhs) == 0 {
			t.Error("runWith does not define the s.graphFor result in place")
			return true
		}
		exec, ok := def.Lhs[0].(*ast.Ident)
		if !ok {
			return true
		}
		// Every path through the closure must reach the capture, and its
		// result must be the step's graph from there on.
		ast.Inspect(lit.Body, func(n ast.Node) bool {
			switch x := n.(type) {
			case *ast.FuncLit:
				return false
			case *ast.ReturnStmt:
				if x.Pos() < call.Pos() {
					t.Error("runWith returns before calling s.graphFor")
				}
			case *ast.AssignStmt:
				if x == def {
					return true
				}
				for _, lhs := range x.Lhs {
					if id, ok := lhs.(*ast.Ident); ok && id.Name == exec.Name {
						t.Errorf("runWith reassigns %s after s.graphFor", exec.Name)
					}
				}
			case *ast.UnaryExpr:
				if id, ok := x.X.(*ast.Ident); ok && x.Op == token.AND && id.Name == exec.Name {
					t.Errorf("runWith takes the address of %s", exec.Name)
				}
			}
			return true
		})
		return true
	})
	return found
}
