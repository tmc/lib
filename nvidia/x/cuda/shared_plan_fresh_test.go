package cuda

import (
	"go/ast"
	"go/parser"
	"go/token"
	"testing"
)

type stubSharedPlan struct {
	staticBytes  int64
	dynamicBytes int64
}

func (p stubSharedPlan) StaticBytes() int64  { return p.staticBytes }
func (p stubSharedPlan) DynamicBytes() int64 { return p.dynamicBytes }

func TestSharedPlanCheckedFreshBeforeDispatch(t *testing.T) {
	p := &stubSharedPlan{dynamicBytes: 8}
	l := RawKernel(0)
	l.sharedPlan = p
	l.shmem = 8

	p.dynamicBytes = 16
	if err := l.Launch(); err == nil {
		t.Fatal("Launch accepted a shared plan mutated after binding")
	}
}

func TestLaunchCallsFreshPlanCheckBeforeDispatch(t *testing.T) {
	f, err := parser.ParseFile(token.NewFileSet(), "launch.go", nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	var launchBody, checkBody *ast.BlockStmt
	for _, decl := range f.Decls {
		fn, ok := decl.(*ast.FuncDecl)
		if !ok || fn.Recv == nil || fn.Body == nil {
			continue
		}
		switch fn.Name.Name {
		case "Launch":
			launchBody = fn.Body
		case "checkSharedPlan":
			checkBody = fn.Body
		}
	}
	if launchBody == nil || checkBody == nil {
		t.Fatalf("Launcher.Launch=%v checkSharedPlan=%v", launchBody != nil, checkBody != nil)
	}
	checkPos, dispatchPos := token.NoPos, token.NoPos
	ast.Inspect(launchBody, func(n ast.Node) bool {
		call, ok := n.(*ast.CallExpr)
		if !ok {
			return true
		}
		sel, ok := call.Fun.(*ast.SelectorExpr)
		if !ok {
			return true
		}
		switch sel.Sel.Name {
		case "checkSharedPlan":
			if checkPos == token.NoPos {
				checkPos = call.Pos()
			}
		case "LaunchKernel", "LaunchKernelEx":
			if dispatchPos == token.NoPos || call.Pos() < dispatchPos {
				dispatchPos = call.Pos()
			}
		}
		return true
	})
	if checkPos == token.NoPos || dispatchPos == token.NoPos || checkPos >= dispatchPos {
		t.Fatalf("checkSharedPlan pos=%d must precede driver dispatch pos=%d", checkPos, dispatchPos)
	}

	foundHeadroom := false
	ast.Inspect(checkBody, func(n ast.Node) bool {
		call, ok := n.(*ast.CallExpr)
		if !ok {
			return true
		}
		if id, ok := call.Fun.(*ast.Ident); ok && id.Name == "CheckSharedPlan" {
			foundHeadroom = true
		}
		return true
	})
	if !foundHeadroom {
		t.Fatal("checkSharedPlan must re-evaluate the plan through CheckSharedPlan")
	}
}
