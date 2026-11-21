package main

import (
	"bytes"
	"fmt"
	"go/ast"
	"go/token"
	"go/types"
	"os"

	"github.com/tmc/lib/nvidia/x/cmd/internal/launchabi"
	"github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/obs/cudacallgraph/launchgo"

	"golang.org/x/tools/go/analysis"
)

var launchArgsAnalyzer = &analysis.Analyzer{
	Name: "launchargs",
	Doc:  "check argument counts and widths against resolved CUDA parameter layouts",
	Run:  runLaunchArgs,
}

func runLaunchArgs(pass *analysis.Pass) (any, error) {
	var unvalidated, inline, total, layoutSites, checked, partial, mismatched int
	images := make(map[string]map[string][]int)
	for _, site := range launchgo.Scan(pass.Fset, pass.Files, pass.TypesInfo) {
		total++
		if site.Form == launchgo.Launcher {
			if known, guarded := inlineLaunchValidation(pass, site.Call); known {
				inline++
				if !guarded {
					unvalidated++
				}
			}
		}
		target := site.Target
		if site.Reason != "" {
			continue
		}
		var layout []int
		authority := "cubin"
		switch {
		case target.Kind == "cubin" && target.Path != "":
			layouts, ok := images[target.Path]
			if !ok {
				layouts = cubinParamLayouts(target.Path)
				images[target.Path] = layouts
			}
			layout = layouts[target.Symbol]
		case target.Kind == "ptx":
			layout = recordedPTXLayout(target, peerReduceABI)
			authority = "recorded PTX schema"
		}
		if layout == nil {
			continue
		}
		layoutSites++
		args, ok := launchWidths(pass, site)
		if !ok {
			continue
		}
		complete := true
		for _, arg := range args {
			complete = complete && arg.Fixed && arg.Bytes > 0
		}
		mismatches := launchabi.Compare(args, layout)
		if len(mismatches) > 0 {
			mismatched++
		} else if complete {
			checked++
		} else {
			partial++
		}
		for _, m := range mismatches {
			if m.Ordinal < 0 {
				pass.Reportf(site.Pos, "launchargs: kernel %s has %d launch arguments, %s expects %d", target.Symbol, m.Got, authority, m.Want)
				continue
			}
			pass.Reportf(site.Pos, "launchargs: kernel %s argument %d packs %d bytes, %s expects %d", target.Symbol, m.Ordinal+1, m.Got, authority, m.Want)
		}
	}
	if inline > 0 {
		fmt.Fprintf(os.Stderr, "%s: inline launches without visible argument validation: %d/%d\n", pass.Pkg.Path(), unvalidated, inline)
	}
	if total > 0 {
		fmt.Fprintf(os.Stderr, "%s: launch ABI: %d sites, %d layouts, %d matched, %d mismatched, %d partial, %d unvalidated\n",
			pass.Pkg.Path(), total, layoutSites, checked, mismatched, partial, total-checked-mismatched-partial)
	}
	return nil, nil
}

func inlineLaunchValidation(pass *analysis.Pass, launch *ast.CallExpr) (known, checked bool) {
	// Forwarded arguments may already have been checked by the caller.
	if launch.Ellipsis.IsValid() {
		return false, false
	}
	for e := receiverExpr(launch); e != nil; {
		c, ok := ast.Unparen(e).(*ast.CallExpr)
		if !ok {
			return false, false
		}
		switch calleeIn(pass.TypesInfo, c, "x/cuda") {
		case "WithSignature", "WithCheck":
			checked = true
		case "RawKernel", "OwnedKernel":
			return true, checked
		default:
			fn := callee(pass.TypesInfo, c)
			if fn == nil || !methodOf(fn, "x/cuda", "Launcher", fn.Name()) {
				return false, false
			}
		}
		e = receiverExpr(c)
	}
	return false, false
}

func cubinParamLayouts(path string) map[string][]int {
	data, err := readCubin(path)
	if err != nil {
		return nil
	}
	f, err := elf.OpenCubin(bytes.NewReader(data))
	if err != nil {
		return nil
	}
	defer f.Close()
	kernels, err := elf.Kernels(f)
	if err != nil {
		return nil
	}
	layouts := make(map[string][]int)
	for _, k := range kernels {
		if layout, ok := launchabi.Layout(k); ok {
			layouts[k.Name] = layout
		}
	}
	return layouts
}

func launchWidths(pass *analysis.Pass, site launchgo.Site) ([]launchabi.Width, bool) {
	call := site.Call
	var args []ast.Expr
	var index int
	raw := false
	switch site.Form {
	case launchgo.Launcher, launchgo.Kernel:
		if call.Ellipsis.IsValid() {
			return nil, false
		}
		args = call.Args
		index = -1
	case launchgo.GraphLauncher, launchgo.GraphLaunch:
		index = 1
	case launchgo.DriverKernel, launchgo.KernelRaw:
		index, raw = 4, true
	case launchgo.DriverKernelEx, launchgo.KernelEx:
		index, raw = 1, true
	default:
		return nil, false
	}
	if index >= 0 {
		if index >= len(call.Args) {
			return nil, false
		}
		lit, ok := launchArgLiteral(pass, call.Args[index])
		if !ok {
			return nil, false
		}
		args = lit.Elts
	}
	widths := make([]launchabi.Width, 0, len(args))
	for _, arg := range args {
		if _, keyed := arg.(*ast.KeyValueExpr); keyed {
			return nil, false
		}
		if raw {
			widths = append(widths, rawParamWidth(pass, arg))
			continue
		}
		t := pass.TypesInfo.TypeOf(arg)
		if _, tuple := t.(*types.Tuple); tuple {
			return nil, false
		}
		width := launchabi.PackedWidth(t, pass.TypesSizes)
		if !width.Fixed {
			return nil, false
		}
		widths = append(widths, width)
	}
	return widths, true
}

// rawParamWidth recognizes a pointer slot backed by an explicit Go object.
// An arbitrary unsafe.Pointer provides no evidence of its storage extent.
func rawParamWidth(pass *analysis.Pass, e ast.Expr) launchabi.Width {
	width := launchabi.Width{Fixed: true}
	conversion, ok := ast.Unparen(e).(*ast.CallExpr)
	if !ok || len(conversion.Args) != 1 || !pass.TypesInfo.Types[conversion.Fun].IsType() ||
		!types.Identical(pass.TypesInfo.TypeOf(conversion), types.Typ[types.UnsafePointer]) {
		return width
	}
	addr, ok := ast.Unparen(conversion.Args[0]).(*ast.UnaryExpr)
	if !ok || addr.Op != token.AND {
		return width
	}
	width.Bytes = launchabi.StorageBytes(pass.TypesInfo.TypeOf(addr.X), pass.TypesSizes)
	return width
}

// launchArgLiteral finds a literal that is either directly passed or bound
// once by :=. The slice must have no other uses except runtime.KeepAlive,
// which cannot mutate its contents. This excludes assignments, aliasing,
// helper calls, element writes, and escapes through a closure.
func launchArgLiteral(pass *analysis.Pass, arg ast.Expr) (*ast.CompositeLit, bool) {
	arg = ast.Unparen(arg)
	if literal, ok := arg.(*ast.CompositeLit); ok {
		return literal, true
	}
	id, ok := arg.(*ast.Ident)
	if !ok {
		return nil, false
	}
	v, ok := pass.TypesInfo.Uses[id].(*types.Var)
	if !ok || v.Parent() == pass.Pkg.Scope() {
		return nil, false
	}
	allowed := map[*ast.Ident]bool{id: true}
	var literal *ast.CompositeLit
	for _, file := range pass.Files {
		ast.Inspect(file, func(node ast.Node) bool {
			switch n := node.(type) {
			case *ast.AssignStmt:
				if n.Tok == token.DEFINE && n.Pos() < id.Pos() && len(n.Lhs) == len(n.Rhs) {
					for i, lhs := range n.Lhs {
						if def, ok := lhs.(*ast.Ident); ok && pass.TypesInfo.Defs[def] == v {
							literal, _ = ast.Unparen(n.Rhs[i]).(*ast.CompositeLit)
						}
					}
				}
			case *ast.CallExpr:
				f := callee(pass.TypesInfo, n)
				if f != nil && f.Pkg() != nil && f.Pkg().Path() == "runtime" &&
					f.Name() == "KeepAlive" && len(n.Args) == 1 {
					if ref, ok := ast.Unparen(n.Args[0]).(*ast.Ident); ok {
						allowed[ref] = true
					}
				}
			}
			return true
		})
	}
	for ref, obj := range pass.TypesInfo.Uses {
		if obj == v && !allowed[ref] {
			return nil, false
		}
	}
	return literal, literal != nil
}
