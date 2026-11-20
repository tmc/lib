package main

import (
	"fmt"
	"go/ast"
	"os"
	"path/filepath"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"golang.org/x/tools/go/analysis"
)

var clusterDimAnalyzer = &analysis.Analyzer{
	Name: "clusterdim",
	Doc:  "check explicit launch cluster overrides against linked PTX requirements",
	Run:  runClusterDim,
}

// A //cuda:ptx <relative-file> <entry> comment links the one inline launch
// in its function to a recorded PTX entry. Compare explicit constant
// overrides only. The compiled entry can supply its own cluster shape.
func runClusterDim(pass *analysis.Pass) (any, error) {
	info := pass.TypesInfo
	for _, f := range srcFiles(pass) {
		for _, d := range f.Decls {
			fn, ok := d.(*ast.FuncDecl)
			if !ok || fn.Body == nil || fn.Doc == nil {
				continue
			}
			var file, entry string
			for _, comment := range fn.Doc.List {
				directive, ok := strings.CutPrefix(comment.Text, "//cuda:ptx ")
				if !ok {
					continue
				}
				fields := strings.Fields(directive)
				if len(fields) == 2 && filepath.IsLocal(fields[0]) && filepath.Ext(fields[0]) == ".ptx" {
					if file != "" {
						file = ""
						break
					}
					file, entry = fields[0], fields[1]
				}
			}
			if file == "" {
				continue
			}
			var launches []*ast.CallExpr
			inspectShallow(fn.Body, func(n ast.Node) bool {
				if call, ok := n.(*ast.CallExpr); ok && methodOf(callee(info, call), "x/cuda", "Launcher", "Launch") {
					launches = append(launches, call)
				}
				return true
			})
			if len(launches) != 1 {
				continue
			}
			got, ok := launchClusterDim(pass, launches[0])
			if !ok {
				continue
			}
			path := filepath.Join(filepath.Dir(pass.Fset.Position(f.Pos()).Filename), file)
			data, err := os.ReadFile(path)
			if err != nil {
				return nil, fmt.Errorf("read linked PTX: %w", err)
			}
			m, err := ptx.ParseBytes(data)
			if err != nil {
				return nil, fmt.Errorf("parse linked PTX %s: %w", path, err)
			}
			k := m.Kernel(entry)
			if k == nil || !k.Entry || !k.Body {
				continue
			}
			want := k.Tuning.ReqNCTAPerCluster
			if want[0] > 0 && want[1] > 0 && want[2] > 0 && got != want {
				pass.Reportf(launches[0].Pos(), "launch cluster dimensions %v differ from linked PTX requirement %v", got, want)
			}
		}
	}
	return nil, nil
}

func launchClusterDim(pass *analysis.Pass, launch *ast.CallExpr) ([3]int, bool) {
	info := pass.TypesInfo
	var dims [3]int
	var found bool
	for expr := receiverExpr(launch); expr != nil; {
		call, ok := ast.Unparen(expr).(*ast.CallExpr)
		if !ok {
			return dims, false
		}
		switch calleeIn(info, call, "x/cuda") {
		case "WithClusterDim":
			if len(call.Args) != 1 || found {
				return dims, false
			}
			args, ok := launchDims(info, call.Args[0])
			if !ok {
				return dims, false
			}
			for i, arg := range args {
				val, ok := constInt(pass, arg)
				if !ok {
					return dims, false
				}
				dims[i] = val
			}
			found = true
		case "RawKernel", "OwnedKernel":
			return dims, found
		case "Grid", "Block", "SharedMem", "On", "Count":
		default:
			// Configuration or arbitrary attributes may supersede this setting.
			return dims, false
		}
		expr = receiverExpr(call)
	}
	return dims, false
}
