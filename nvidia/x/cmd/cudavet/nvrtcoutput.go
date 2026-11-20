package main

import (
	"go/ast"
	"go/types"
	"strings"

	"golang.org/x/tools/go/analysis"
)

var nvrtcOutputAnalyzer = &analysis.Analyzer{
	Name: "nvrtcoutput",
	Doc:  "check that NVRTC cubin output is not requested for a virtual architecture",
	Run:  runNVRTCOutput,
}

func runNVRTCOutput(pass *analysis.Pass) (any, error) {
	info := pass.TypesInfo
	eachFunc(pass, func(body *ast.BlockStmt) {
		inspectShallow(body, func(n ast.Node) bool {
			block, ok := n.(*ast.BlockStmt)
			if !ok {
				return true
			}
			for i := 1; i < len(block.List); i++ {
				prev := block.List[i-1]
				if branch, ok := prev.(*ast.IfStmt); ok {
					// Match a compile in the initializer of an error check
					// whose body cannot rejoin the enclosing block.
					if branch.Else != nil || len(branch.Body.List) == 0 {
						continue
					}
					if _, ok := branch.Body.List[len(branch.Body.List)-1].(*ast.ReturnStmt); !ok {
						continue
					}
					prev = branch.Init
				}
				compile := statementCall(prev)
				if compile == nil || !methodOf(callee(info, compile), "nvrtc", "Program", "Compile") {
					continue
				}
				get := statementCall(block.List[i])
				fn := calleeOfCall(info, get)
				if !methodOf(fn, "nvrtc", "Program", "CUBIN") && !methodOf(fn, "nvrtc", "Program", "CUBINSize") {
					continue
				}
				program := receiverVar(info, compile)
				if program == nil || program != receiverVar(info, get) {
					continue
				}
				if arch := nvrtcVirtualArch(info, compile); arch != "" {
					pass.Reportf(get.Pos(), "NVRTC virtual architecture %s has no cubin output; read PTX or compile for an sm_ target", arch)
				}
			}
			return true
		})
	})
	return nil, nil
}

func calleeOfCall(info *types.Info, call *ast.CallExpr) *types.Func {
	if call == nil {
		return nil
	}
	return callee(info, call)
}

func statementCall(stmt ast.Stmt) *ast.CallExpr {
	var e ast.Expr
	switch s := stmt.(type) {
	case *ast.ExprStmt:
		e = s.X
	case *ast.AssignStmt:
		if len(s.Rhs) == 1 {
			e = s.Rhs[0]
		}
	case *ast.ReturnStmt:
		if len(s.Results) == 1 {
			e = s.Results[0]
		}
	}
	c, _ := ast.Unparen(e).(*ast.CallExpr)
	return c
}

// nvrtcVirtualArch accepts one explicit architecture in a fully constant
// option list. A dynamic argument or a second architecture defeats the proof.
func nvrtcVirtualArch(info *types.Info, compile *ast.CallExpr) string {
	if compile.Ellipsis.IsValid() {
		return ""
	}
	var arch string
	for i, arg := range compile.Args {
		flag, ok := constString(info, arg)
		if !ok {
			return ""
		}
		m := archRE.FindStringSubmatch(flag)
		if len(m) == 0 {
			continue
		}
		if m[1] == flag {
			if i == 0 {
				continue
			}
			prev, _ := constString(info, compile.Args[i-1])
			if prev != "-arch" && prev != "--gpu-architecture" {
				continue
			}
		}
		if arch != "" {
			return ""
		}
		arch = m[1]
	}
	if strings.HasPrefix(arch, "compute_") {
		return arch
	}
	return ""
}
