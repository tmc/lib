package flagcheck

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
)

// A Set is the flags a binary defines, by name. The value reports whether
// the flag is a boolean, which may be given without a value.
type Set map[string]bool

// Has reports whether s defines name.
func (s Set) Has(name string) bool {
	_, ok := s[name]
	return ok
}

// A Kind is the kind of binary whose flags [Load] reads.
type Kind int

const (
	Command Kind = iota // a main package
	Test                // a package's test binary
)

// A Target is the build a binary's flags are read for.
type Target struct {
	Dir    string   // directory go list runs in, inside the module
	GOOS   string   // empty means the host's
	GOARCH string   // empty means the host's
	Env    []string // more environment, such as CGO_ENABLED=0 or GOFLAGS=-tags=cuda
	Tags   string   // the -tags build flag, if any
}

// Load returns the flags of the binary of kind k built from pkg for t,
// keyed by import path; pkg may be a pattern such as ./x/... that names
// several packages. A package with no test files has no test binary and
// no Test set. A Command's set holds every flag its source registers,
// on flag.CommandLine or on any FlagSet. A Test set holds the flags
// registered on flag.CommandLine by the package, its tests, the testing
// package and every non-standard package they import.
func Load(ctx context.Context, t Target, k Kind, pkg string) (map[string]Set, error) {
	roots, err := list(ctx, t, false, false, pkg)
	if err != nil {
		return nil, err
	}
	sets := make(map[string]Set)
	for _, r := range roots {
		if k == Command && r.Name != "main" {
			return nil, fmt.Errorf("load %s: package %s is not a command", pkg, r.ImportPath)
		}
		if k == Test && len(r.TestGoFiles)+len(r.XTestGoFiles) == 0 {
			continue // go test builds no binary for it
		}
		pkgs, err := list(ctx, t, true, k == Test, r.ImportPath)
		if err != nil {
			return nil, err
		}
		s := make(Set)
		for _, p := range pkgs {
			base, _, _ := strings.Cut(p.ImportPath, " ")
			if p.Standard && base != "testing" || strings.HasSuffix(base, ".test") {
				continue
			}
			// With -test, the package's test variant and its external
			// test package list their test files among GoFiles.
			files := slices.Concat(p.GoFiles, p.CgoFiles)
			for i, f := range files {
				files[i] = filepath.Join(p.Dir, f)
			}
			if err := scan(s, files, k == Command); err != nil {
				return nil, fmt.Errorf("load %s: %w", r.ImportPath, err)
			}
		}
		if k == Test {
			// testing.Init registers the test flags inside a function
			// that a test binary always runs.
			if !s.Has("test.run") {
				return nil, fmt.Errorf("load %s: no test.run flag found in the testing package", r.ImportPath)
			}
		}
		sets[r.ImportPath] = s
	}
	return sets, nil
}

type listPackage struct {
	ImportPath, Dir, Name     string
	Standard                  bool
	GoFiles, CgoFiles         []string
	TestGoFiles, XTestGoFiles []string
	Error                     *struct{ Err string }
}

// list runs go list -json for pattern, with -deps and -test as asked.
func list(ctx context.Context, t Target, deps, test bool, pattern string) ([]listPackage, error) {
	args := []string{"list", "-json"}
	if deps {
		args = append(args, "-deps")
	}
	if test {
		args = append(args, "-test")
	}
	if t.Tags != "" {
		args = append(args, "-tags", t.Tags)
	}
	args = append(args, "--", pattern)
	cmd := exec.CommandContext(ctx, "go", args...)
	cmd.Dir = t.Dir
	cmd.Env = append(os.Environ(), t.Env...)
	if t.GOOS != "" {
		cmd.Env = append(cmd.Env, "GOOS="+t.GOOS)
	}
	if t.GOARCH != "" {
		cmd.Env = append(cmd.Env, "GOARCH="+t.GOARCH)
	}
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	out, err := cmd.Output()
	if err != nil {
		return nil, fmt.Errorf("go list %s: %w: %s", pattern, err, bytes.TrimSpace(stderr.Bytes()))
	}
	var pkgs []listPackage
	dec := json.NewDecoder(bytes.NewReader(out))
	for {
		var p listPackage
		if err := dec.Decode(&p); err == io.EOF {
			break
		} else if err != nil {
			return nil, fmt.Errorf("go list %s: %w", pattern, err)
		}
		if p.Error != nil {
			return nil, fmt.Errorf("go list %s: %s", pattern, p.Error.Err)
		}
		pkgs = append(pkgs, p)
	}
	if len(pkgs) == 0 {
		return nil, fmt.Errorf("go list %s: no packages", pattern)
	}
	return pkgs, nil
}

// nameArg gives, for each flag registration method, the index of the
// argument holding the flag's name, and whether the flag is a boolean.
var nameArg = map[string]struct {
	index int
	bool  bool
}{
	"Bool": {0, true}, "BoolVar": {1, true}, "BoolFunc": {0, true},
	"Int": {0, false}, "IntVar": {1, false},
	"Int64": {0, false}, "Int64Var": {1, false},
	"Uint": {0, false}, "UintVar": {1, false},
	"Uint64": {0, false}, "Uint64Var": {1, false},
	"String": {0, false}, "StringVar": {1, false},
	"Float64": {0, false}, "Float64Var": {1, false},
	"Duration": {0, false}, "DurationVar": {1, false},
	"Func": {0, false}, "Var": {1, false}, "TextVar": {1, false},
}

// scan adds to s the flags registered in files. With sets, registrations
// on any receiver count, not only on the flag package's CommandLine. A
// name given by a constant declared in the files is resolved; any other
// name that is not a string literal is an error, since the set would be
// incomplete.
func scan(s Set, files []string, sets bool) error {
	fset := token.NewFileSet()
	consts := make(map[string]string)
	type reg struct {
		file string
		pos  token.Pos
		name ast.Expr
		bool bool
	}
	var regs []reg
	for _, name := range files {
		f, err := parser.ParseFile(fset, name, nil, parser.SkipObjectResolution)
		if err != nil {
			return err
		}
		flagName := ""
		for _, imp := range f.Imports {
			if imp.Path.Value == `"flag"` {
				flagName = "flag"
				if imp.Name != nil {
					flagName = imp.Name.Name
				}
			}
		}
		ast.Inspect(f, func(n ast.Node) bool {
			switch n := n.(type) {
			case *ast.GenDecl:
				if n.Tok == token.CONST {
					for _, spec := range n.Specs {
						vs := spec.(*ast.ValueSpec)
						for i, id := range vs.Names {
							if i < len(vs.Values) {
								if v, ok := stringLit(vs.Values[i]); ok {
									consts[id.Name] = v
								}
							}
						}
					}
				}
			case *ast.CallExpr:
				sel, ok := n.Fun.(*ast.SelectorExpr)
				if !ok {
					return true
				}
				m, ok := nameArg[sel.Sel.Name]
				if !ok || m.index >= len(n.Args) {
					return true
				}
				onCommandLine := false
				switch x := sel.X.(type) {
				case *ast.Ident:
					onCommandLine = flagName != "" && x.Name == flagName
				case *ast.SelectorExpr:
					id, ok := x.X.(*ast.Ident)
					onCommandLine = ok && flagName != "" && id.Name == flagName && x.Sel.Name == "CommandLine"
				}
				if !onCommandLine && (!sets || flagName == "") {
					return true
				}
				regs = append(regs, reg{name, n.Pos(), n.Args[m.index], m.bool})
			}
			return true
		})
	}
	var errs []error
	for _, r := range regs {
		name, ok := stringLit(r.name)
		if !ok {
			if id, isID := r.name.(*ast.Ident); isID {
				name, ok = consts[id.Name]
			}
		}
		if !ok {
			// A method of the same name on a type that is not a
			// FlagSet, such as strings.Builder.String, takes no name.
			if !sets {
				errs = append(errs, fmt.Errorf("%s: flag name is not a constant string", fset.Position(r.pos)))
			}
			continue
		}
		s[name] = r.bool
	}
	return errors.Join(errs...)
}

func stringLit(e ast.Expr) (string, bool) {
	lit, ok := e.(*ast.BasicLit)
	if !ok || lit.Kind != token.STRING {
		return "", false
	}
	v, err := strconv.Unquote(lit.Value)
	return v, err == nil
}
