package main

import (
	"go/ast"
	"go/token"
	"go/types"
	"strings"

	"golang.org/x/tools/go/analysis"
	"golang.org/x/tools/go/cfg"
)

var legacyWriteAnalyzer = &analysis.Analyzer{
	Name: "legacywrite",
	Doc: `check that legacy-stream writes finish before non-blocking launches

legacywrite follows synchronous driver DevicePtr memsets and host-to-device
copies to launches using the same buffer. It reports only streams whose
non-blocking creation is visible in the same function. A context or legacy
stream synchronization must separate the write from the launch on every
control-flow path. Deferred synchronizations do not count. Synchronizing
helpers are recognized through syncs facts. Fields, cross-function buffer
aliases, event dependencies, and indirect argument packing are not followed.`,
	Run:      runLegacyWrite,
	Requires: []*analysis.Analyzer{syncsAnalyzer},
}

func runLegacyWrite(pass *analysis.Pass) (any, error) {
	info := pass.TypesInfo
	syncs := pass.ResultOf[syncsAnalyzer].(syncSet)
	eachFunc(pass, func(body *ast.BlockStmt) {
		defs := legacyDefinitions(info, body)
		g := cfg.New(body, func(c *ast.CallExpr) bool { return !noReturn(info, c) })
		reported := make(map[*ast.CallExpr]map[*types.Var]bool)
		for _, b := range g.Blocks {
			if !b.Live {
				continue
			}
			for i, n := range b.Nodes {
				if _, ok := n.(*ast.DeferStmt); ok {
					continue
				}
				if _, ok := n.(*ast.GoStmt); ok {
					continue
				}
				for _, write := range calls(n) {
					fn := callee(info, write)
					if fn == nil || !(methodOf(fn, "driver", "DevicePtr", fn.Name()) && legacyDeviceWrite(fn.Name()) || methodOf(fn, "x/cuda", "Slice", "CopyFromHost")) {
						continue
					}
					buf := objOf(info, receiverExpr(write))
					if buf == nil {
						continue
					}
					seen := make(map[*cfg.Block]bool)
					var visit func(*cfg.Block, int)
					visit = func(block *cfg.Block, start int) {
						for _, node := range block.Nodes[start:] {
							switch node.(type) {
							case *ast.DeferStmt, *ast.GoStmt:
								continue
							}
							for _, call := range calls(node) {
								if legacyWriteSync(info, syncs, call) {
									return
								}
								stream, args := legacyLaunch(info, defs, call)
								if stream == nil {
									stream = legacyLibraryStream(info, body, call)
									args = call.Args
								}
								if stream == nil || !legacyNonBlocking(pass, defs, stream, call.Pos()) {
									continue
								}
								for _, arg := range args {
									if !legacyUses(info, defs, arg, buf, make(map[*types.Var]bool)) {
										continue
									}
									if reported[call] == nil {
										reported[call] = make(map[*types.Var]bool)
									}
									if !reported[call][buf] {
										pass.Reportf(call.Pos(), "%s is written on the legacy stream before a launch on a non-blocking stream; synchronize the legacy stream or use an asynchronous write on the launch stream", buf.Name())
										reported[call][buf] = true
									}
								}
							}
						}
						for _, succ := range block.Succs {
							if !seen[succ] {
								seen[succ] = true
								visit(succ, 0)
							}
						}
					}
					visit(b, i+1)
				}
			}
		}
	})
	return nil, nil
}

func legacyDeviceWrite(name string) bool {
	switch name {
	case "MemsetD8", "MemsetD16", "MemsetD32", "MemsetD2D8", "MemsetD2D16", "MemsetD2D32", "CopyFromHost", "CopyFromHostPtr":
		return true
	}
	return false
}

// legacyDefinitions records sole assignments, including the first result of a
// stream constructor. Multiple assignments deliberately make a value unknown.
func legacyDefinitions(info *types.Info, body *ast.BlockStmt) map[*types.Var][]ast.Expr {
	defs := make(map[*types.Var][]ast.Expr)
	inspectShallow(body, func(n ast.Node) bool {
		switch n := n.(type) {
		case *ast.AssignStmt:
			for i, lhs := range n.Lhs {
				v := objOf(info, lhs)
				if v == nil {
					continue
				}
				var rhs ast.Expr
				if len(n.Lhs) == len(n.Rhs) {
					rhs = n.Rhs[i]
				} else if i == 0 && len(n.Rhs) == 1 {
					rhs = n.Rhs[0]
				}
				defs[v] = append(defs[v], rhs)
			}
		case *ast.ValueSpec:
			for i, id := range n.Names {
				v, _ := info.Defs[id].(*types.Var)
				var rhs ast.Expr
				if len(n.Names) == len(n.Values) {
					rhs = n.Values[i]
				} else if i == 0 && len(n.Values) == 1 {
					rhs = n.Values[0]
				}
				defs[v] = append(defs[v], rhs)
			}
		}
		return true
	})
	return defs
}

func legacyResolve(info *types.Info, defs map[*types.Var][]ast.Expr, e ast.Expr) ast.Expr {
	seen := make(map[*types.Var]bool)
	for e != nil {
		e = unconvert(info, e)
		v := objOf(info, e)
		if v == nil || seen[v] || len(defs[v]) != 1 || defs[v][0] == nil {
			return e
		}
		seen[v] = true
		e = defs[v][0]
	}
	return e
}

func legacyNonBlocking(pass *analysis.Pass, defs map[*types.Var][]ast.Expr, e ast.Expr, before token.Pos) bool {
	e = legacyResolve(pass.TypesInfo, defs, e)
	c, ok := e.(*ast.CallExpr)
	if !ok || c.Pos() >= before {
		return false
	}
	fn := callee(pass.TypesInfo, c)
	if fn == nil {
		return false
	}
	if methodOf(fn, "x/cuda", "Stream", "Raw") {
		return legacyNonBlocking(pass, defs, receiverExpr(c), before)
	}
	if methodOf(fn, "x/cuda", "Device", "NewGreenStream") {
		return true
	}
	if !(inPkg(fn.Pkg(), "driver") && (fn.Name() == "NewStream" || fn.Name() == "StreamCreate" || fn.Name() == "StreamCreateWithPriority") || methodOf(fn, "x/cuda", "Device", "NewStreamWithFlags")) || len(c.Args) == 0 {
		return false
	}
	flags, ok := constInt(pass, c.Args[0])
	// StreamNonBlocking = 0x1 in driver/enums.gen.go.
	return ok && flags&1 != 0
}

func legacyLaunch(info *types.Info, defs map[*types.Var][]ast.Expr, c *ast.CallExpr) (ast.Expr, []ast.Expr) {
	fn := callee(info, c)
	if methodOf(fn, "driver", "Function", "LaunchKernel") && len(c.Args) == 5 {
		return c.Args[3], c.Args[4:]
	}
	if (methodOf(fn, "driver", "Function", "LaunchKernelEx") || methodOf(fn, "x/cuda", "Kernel", "LaunchEx")) && len(c.Args) == 2 {
		e := legacyResolve(info, defs, c.Args[0])
		if u, ok := e.(*ast.UnaryExpr); ok && u.Op == token.AND {
			e = legacyResolve(info, defs, u.X)
		}
		if lit, ok := e.(*ast.CompositeLit); ok {
			for _, elt := range lit.Elts {
				if kv, ok := elt.(*ast.KeyValueExpr); ok {
					if id, ok := kv.Key.(*ast.Ident); ok && id.Name == "HStream" {
						return kv.Value, c.Args[1:]
					}
				}
			}
		}
	}
	if !methodOf(fn, "x/cuda", "Launcher", "Launch") {
		return nil, nil
	}
	e := receiverExpr(c)
	seen := make(map[ast.Expr]bool)
	for e != nil {
		if seen[e] {
			return nil, nil
		}
		seen[e] = true
		e = legacyResolve(info, defs, e)
		link, ok := e.(*ast.CallExpr)
		if !ok {
			break
		}
		if methodOf(callee(info, link), "x/cuda", "Launcher", "On") && len(link.Args) == 1 {
			return link.Args[0], c.Args
		}
		e = receiverExpr(link)
	}
	return nil, nil
}

func legacyWriteSync(info *types.Info, syncs syncSet, c *ast.CallExpr) bool {
	fn := callee(info, c)
	if fn == nil || !syncs.isSync(info, c) {
		return false
	}
	if recvNamed(fn) == nil {
		return true
	}
	if strings.Contains(recvNamed(fn).Obj().Name(), "Context") {
		return true
	}
	// A non-blocking stream or unrelated event cannot wait for a legacy write.
	return methodOf(fn, "driver", "Stream", "Synchronize") && isDefaultStream(info, receiverExpr(c))
}

func legacyUses(info *types.Info, defs map[*types.Var][]ast.Expr, e ast.Expr, want *types.Var, seen map[*types.Var]bool) bool {
	found := false
	inspectShallow(e, func(n ast.Node) bool {
		if found {
			return false
		}
		id, ok := n.(*ast.Ident)
		if !ok {
			return !found
		}
		v := objOf(info, id)
		if v == want {
			found = true
			return false
		}
		if v != nil && !seen[v] && len(defs[v]) == 1 && defs[v][0] != nil {
			seen[v] = true
			found = legacyUses(info, defs, defs[v][0], want, seen)
		}
		return !found
	})
	return found
}

// legacyLibraryStream accepts a single visible SetStream binding. A binding
// changed elsewhere in the function is left unknown.
func legacyLibraryStream(info *types.Info, body *ast.BlockStmt, call *ast.CallExpr) ast.Expr {
	fn := callee(info, call)
	if fn == nil || !isBinding(fn.Pkg()) || inPkg(fn.Pkg(), "driver") || fn.Name() == "SetStream" {
		return nil
	}
	recv := objOf(info, receiverExpr(call))
	if recv == nil {
		return nil
	}
	var stream ast.Expr
	for _, c := range calls(body) {
		f := callee(info, c)
		if f == nil || f.Name() != "SetStream" || !isBinding(f.Pkg()) || objOf(info, receiverExpr(c)) != recv || len(c.Args) != 1 {
			continue
		}
		if stream != nil || c.Pos() >= call.Pos() {
			return nil
		}
		stream = c.Args[0]
	}
	return stream
}
