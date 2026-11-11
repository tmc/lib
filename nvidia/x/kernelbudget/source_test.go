package kernelbudget

import (
	"fmt"
	"go/ast"
	"go/constant"
	"go/parser"
	"go/token"
	"go/types"
	"os"
	"path/filepath"
	"strings"
)

// goConst returns a source that is the value of the string constant name,
// declared at package level in the Go files of the package in dir under
// root. It reads an unexported kernel source without exporting it.
func goConst(dir, name string) func() (string, error) {
	return func() (string, error) {
		fset := token.NewFileSet()
		entries, err := os.ReadDir(filepath.Join(root, dir))
		if err != nil {
			return "", err
		}
		var files []*ast.File
		for _, e := range entries {
			n := e.Name()
			if !strings.HasSuffix(n, ".go") || strings.HasSuffix(n, "_test.go") {
				continue
			}
			f, err := parser.ParseFile(fset, filepath.Join(root, dir, n), nil, parser.SkipObjectResolution)
			if err != nil {
				return "", err
			}
			files = append(files, f)
		}
		conf := types.Config{
			Importer: nil,
			Error:    func(error) {}, // imports are not resolved; only constants matter
		}
		info := &types.Info{Defs: make(map[*ast.Ident]types.Object)}
		conf.Check(dir, fset, files, info)
		for id, obj := range info.Defs {
			if id.Name != name || obj == nil || obj.Parent() == nil || obj.Parent().Parent() != types.Universe {
				continue
			}
			c, ok := obj.(*types.Const)
			if !ok {
				return "", fmt.Errorf("%s.%s is not a constant", dir, name)
			}
			if c.Val().Kind() != constant.String {
				return "", fmt.Errorf("%s.%s is not a string constant", dir, name)
			}
			return constant.StringVal(c.Val()), nil
		}
		return "", fmt.Errorf("no constant %s in %s", name, dir)
	}
}
