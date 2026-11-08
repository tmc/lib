package main

import (
	"bytes"
	"fmt"
	"go/ast"
	"go/build"
	"go/importer"
	"go/parser"
	"go/token"
	"go/types"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

var (
	sharedImporterFset = token.NewFileSet()
	defaultImporter    = importer.Default()
	sourceImporter     = importer.ForCompiler(sharedImporterFset, "source", nil)
	importedPkgCache   = make(map[string]*types.Package)
)

type cachedFallbackImporter struct{}

func (cachedFallbackImporter) Import(path string) (*types.Package, error) {
	if pkg, ok := importedPkgCache[path]; ok {
		return pkg, nil
	}
	if rest, ok := strings.CutPrefix(path, "github.com/tmc/lib/"); ok {
		dir := filepath.Join("..", "..", filepath.FromSlash(rest))
		pkg, err := importLocalPackageFromSource(path, dir)
		if err == nil {
			importedPkgCache[path] = pkg
			return pkg, nil
		}
		return nil, fmt.Errorf("importLocalPackageFromSource(%s): %w", path, err)
	}
	if pkg, err := defaultImporter.Import(path); err == nil {
		importedPkgCache[path] = pkg
		return pkg, nil
	}
	pkg, err := sourceImporter.Import(path)
	if err == nil {
		importedPkgCache[path] = pkg
	}
	return pkg, err
}

func importLocalPackageFromSource(pkgPath, dir string) (*types.Package, error) {
	bp, err := build.Default.ImportDir(dir, 0)
	if err != nil || len(bp.GoFiles) == 0 {
		return nil, fmt.Errorf("no go files in %s: %w", dir, err)
	}
	var files []*ast.File
	for _, name := range bp.GoFiles {
		f, err := parser.ParseFile(sharedImporterFset, filepath.Join(dir, name), nil, 0)
		if err != nil {
			return nil, err
		}
		files = append(files, f)
	}
	conf := types.Config{
		Importer: cachedFallbackImporter{},
	}
	return conf.Check(pkgPath, sharedImporterFset, files, nil)
}

// nonTestGoFiles parses all non-test .go files in dir alongside any synthetic
// extraFiles map[filename]source.
func parseNonTestPackage(dir string, extraFiles map[string]string) (*token.FileSet, []*ast.File, *types.Info, error) {
	paths, err := filepath.Glob(filepath.Join(dir, "*.go"))
	if err != nil {
		return nil, nil, nil, err
	}
	slices.Sort(paths)

	fset := token.NewFileSet()
	var files []*ast.File
	for _, p := range paths {
		if strings.HasSuffix(p, "_test.go") {
			continue
		}
		f, err := parser.ParseFile(fset, p, nil, parser.ParseComments)
		if err != nil {
			return nil, nil, nil, err
		}
		files = append(files, f)
	}

	extraNames := make([]string, 0, len(extraFiles))
	for name := range extraFiles {
		extraNames = append(extraNames, name)
	}
	slices.Sort(extraNames)
	for _, name := range extraNames {
		f, err := parser.ParseFile(fset, name, extraFiles[name], parser.ParseComments)
		if err != nil {
			return nil, nil, nil, err
		}
		files = append(files, f)
	}

	info := &types.Info{
		Types:      make(map[ast.Expr]types.TypeAndValue),
		Defs:       make(map[*ast.Ident]types.Object),
		Uses:       make(map[*ast.Ident]types.Object),
		Selections: make(map[*ast.SelectorExpr]*types.Selection),
	}
	conf := types.Config{
		Importer: cachedFallbackImporter{},
	}
	if _, err := conf.Check("main", fset, files, info); err != nil {
		return nil, nil, nil, err
	}
	return fset, files, info, nil
}

// isErrorType reports whether t is or implements the built-in error interface.
func isErrorType(t types.Type) bool {
	if t == nil {
		return false
	}
	errObj := types.Universe.Lookup("error")
	if errObj == nil {
		return false
	}
	errIface, ok := errObj.Type().Underlying().(*types.Interface)
	if !ok {
		return false
	}
	return types.Implements(t, errIface)
}

// checkBlankErrors inspects parsed AST files with type information and returns
// a violation string for every assignment (:= or =) that discards an error
// value (either a single-value call `_ = fnReturningErr()` or a blank
// identifier `_` at an error position of a multi-value call `x, _ := fn()`).
func checkBlankErrors(fset *token.FileSet, files []*ast.File, info *types.Info) []string {
	var violations []string

	for _, f := range files {
		ast.Inspect(f, func(n ast.Node) bool {
			as, ok := n.(*ast.AssignStmt)
			if !ok {
				return true
			}

			hasBlank := false
			for _, lhs := range as.Lhs {
				if id, ok := lhs.(*ast.Ident); ok && id.Name == "_" {
					hasBlank = true
					break
				}
			}
			if !hasBlank {
				return true
			}

			// Case 1: N-to-1 multi-value assignment (`a, _ := fn()`).
			if len(as.Rhs) == 1 && len(as.Lhs) > 1 {
				rhs := as.Rhs[0]
				tv, ok := info.Types[rhs]
				if ok && tv.Type != nil {
					if tup, ok := tv.Type.(*types.Tuple); ok {
						for i, lhs := range as.Lhs {
							id, isIdent := lhs.(*ast.Ident)
							if !isIdent || id.Name != "_" {
								continue
							}
							if i < tup.Len() && isErrorType(tup.At(i).Type()) {
								pos := fset.Position(id.Pos())
								violations = append(violations, fmt.Sprintf("%s: blank identifier '_' discards error return value at position %d", pos, i+1))
							}
						}
						return true
					}
				}
			}

			// Case 2: 1-to-1 or N-to-N assignment (`_ = fnReturningErr()`).
			for i, lhs := range as.Lhs {
				id, isIdent := lhs.(*ast.Ident)
				if !isIdent || id.Name != "_" {
					continue
				}
				if i < len(as.Rhs) {
					rhs := as.Rhs[i]
					if tv, ok := info.Types[rhs]; ok && isErrorType(tv.Type) {
						pos := fset.Position(id.Pos())
						violations = append(violations, fmt.Sprintf("%s: blank identifier '_' discards error value", pos))
					}
				}
			}
			return true
		})
	}
	return violations
}

func TestMKNoBlankErrors(t *testing.T) {
	fset, files, info, err := parseNonTestPackage(".", nil)
	if err != nil {
		t.Fatalf("parseNonTestPackage: %v", err)
	}
	if len(files) == 0 {
		t.Fatal("expected non-test .go files in examples/mk")
	}
	if violations := checkBlankErrors(fset, files, info); len(violations) > 0 {
		for _, v := range violations {
			t.Errorf("blank error violation: %s", v)
		}
	}

	// Must-fail synthetic controls proving the check catches discarded errors
	// and blank identifiers on multi-value calls returning an error.
	controls := []struct {
		name string
		src  string
		want bool
	}{
		{
			name: "discard_single_error",
			src: `package main
import "errors"
func fnReturningErr() error { return errors.New("boom") }
func badSingle() {
	_ = fnReturningErr()
}
`,
			want: true,
		},
		{
			name: "discard_multi_error_rhs",
			src: `package main
func badMultiErr() {
	topo, _ := PresetTopology("small")
	_ = topo
}
`,
			want: true,
		},
		{
			name: "discard_multi_error_assign",
			src: `package main
func badMultiAssign() {
	var topo *Topology
	topo, _ = PresetTopology("small")
	_ = topo
}
`,
			want: true,
		},
		{
			name: "valid_checked_error",
			src: `package main
func goodCall() (*Topology, error) {
	topo, err := PresetTopology("small")
	if err != nil {
		return nil, err
	}
	return topo, nil
}
`,
			want: false,
		},
	}

	for _, tc := range controls {
		t.Run(tc.name, func(t *testing.T) {
			cfset, cfiles, cinfo, err := parseNonTestPackage(".", map[string]string{
				"synthetic_control.go": tc.src,
			})
			if err != nil {
				t.Fatalf("parse synthetic control %s: %v", tc.name, err)
			}
			got := checkBlankErrors(cfset, cfiles, cinfo)
			hasViolation := len(got) > 0
			if hasViolation != tc.want {
				t.Errorf("control %s: violations=%v, want violation=%v", tc.name, got, tc.want)
			}
		})
	}
}

// forbiddenModelTokens returns the banned model-family and unreleased
// architecture tokens constructed dynamically so this test file itself stays
// 100% free of literal forbidden identifiers.
func forbiddenModelTokens() []string {
	parts := [][2]string{
		{"af", "moe"},
		{"tri", "nity"},
		{"lla", "ma"},
		{"20", "6b"},
		{"dsp", "ark"},
		{"qw", "en"},
		{"deep", "seek"},
		{"mis", "tral"},
		{"mix", "tral"},
		{"gem", "ma"},
		{"so", "ta"},
	}
	out := make([]string, len(parts))
	for i, p := range parts {
		out[i] = p[0] + p[1]
	}
	return out
}

func scanCleanRoomViolations(dir string, extra map[string]string) ([]string, int, error) {
	goPaths, err := filepath.Glob(filepath.Join(dir, "*.go"))
	if err != nil {
		return nil, 0, err
	}
	cuPaths, err := filepath.Glob(filepath.Join(dir, "*.cu"))
	if err != nil {
		return nil, 0, err
	}
	allPaths := slices.Concat(goPaths, cuPaths)
	slices.Sort(allPaths)

	banned := forbiddenModelTokens()
	var violations []string
	scanned := 0

	checkContent := func(name, content string) {
		scanned++
		lines := strings.Split(content, "\n")
		for lineIdx, line := range lines {
			lower := strings.ToLower(line)
			for _, tok := range banned {
				if strings.Contains(lower, tok) {
					violations = append(violations, fmt.Sprintf("%s:%d: contains forbidden identifier %q", name, lineIdx+1, tok))
				}
			}
		}
	}

	for _, p := range allPaths {
		raw, err := os.ReadFile(p)
		if err != nil {
			return nil, 0, err
		}
		checkContent(filepath.Base(p), string(raw))
	}

	extraNames := make([]string, 0, len(extra))
	for k := range extra {
		extraNames = append(extraNames, k)
	}
	slices.Sort(extraNames)
	for _, name := range extraNames {
		checkContent(name, extra[name])
	}

	return violations, scanned, nil
}

func TestMKCleanRoomModelAgnostic(t *testing.T) {
	violations, scanned, err := scanCleanRoomViolations(".", nil)
	if err != nil {
		t.Fatalf("scanCleanRoomViolations: %v", err)
	}
	if scanned == 0 {
		t.Fatal("expected to scan .go and .cu files in examples/mk")
	}
	for _, v := range violations {
		t.Errorf("clean-room violation: %s", v)
	}

	// Positive/must-fail control check: verify every forbidden identifier is
	// caught in both Go comments/strings/code and CUDA .cu source.
	for _, tok := range forbiddenModelTokens() {
		vGo, _, err := scanCleanRoomViolations(".", map[string]string{
			"synthetic_bad.go": "package main\n// comment mentioning " + tok + "\n",
		})
		if err != nil {
			t.Fatalf("control scan for %q: %v", tok, err)
		}
		if len(vGo) == 0 {
			t.Errorf("must-fail control failed to catch forbidden token %q in .go file", tok)
		}

		vCU, _, err := scanCleanRoomViolations(".", map[string]string{
			"synthetic_bad.cu": "extern \"C\" __global__ void kernel_" + tok + "() {}\n",
		})
		if err != nil {
			t.Fatalf("control scan for %q in .cu: %v", tok, err)
		}
		if len(vCU) == 0 {
			t.Errorf("must-fail control failed to catch forbidden token %q in .cu file", tok)
		}
	}
}

// checkResourceAndModuleOwnership inspects ASTs of .go files for:
//  1. StagingRing.Acquire() paired with a Release() in the same function or defer.
//  2. cudatest.CompileSource / driver.ModuleLoadData / nvrtcx compile or load
//     checking its returned error and registering module cleanup (Close / ModuleUnload).
//  3. No struct >16 bytes passed by value across purego (RegisterFunc / RegisterLibFunc / SyscallN).
func checkResourceAndModuleOwnership(name, src string) ([]string, error) {
	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, name, src, parser.ParseComments)
	if err != nil {
		return nil, err
	}

	// Collect struct declarations and variable function types for purego by-value check.
	structSizes := make(map[string]int64)
	for _, decl := range f.Decls {
		gd, ok := decl.(*ast.GenDecl)
		if !ok || gd.Tok != token.TYPE {
			continue
		}
		for _, spec := range gd.Specs {
			ts, ok := spec.(*ast.TypeSpec)
			if !ok {
				continue
			}
			if st, ok := ts.Type.(*ast.StructType); ok {
				structSizes[ts.Name.Name] = estimateStructBytes(st, structSizes)
			}
		}
	}

	funcVarTypes := make(map[string]*ast.FuncType)
	ast.Inspect(f, func(n ast.Node) bool {
		vs, ok := n.(*ast.ValueSpec)
		if !ok {
			return true
		}
		if ft, ok := vs.Type.(*ast.FuncType); ok {
			for _, id := range vs.Names {
				funcVarTypes[id.Name] = ft
			}
		}
		return true
	})

	var problems []string

	// Walk all function declarations and function literals to verify scoped
	// resource invariants.
	checkBody := func(fnName string, body *ast.BlockStmt) {
		if body == nil {
			return
		}

		var acquirePositions []token.Pos
		hasRelease := false

		ast.Inspect(body, func(n ast.Node) bool {
			// Do not merge nested FuncLit scopes into outer function acquire/release pairing;
			// each FuncLit is inspected separately.
			if _, isLit := n.(*ast.FuncLit); isLit {
				return false
			}
			call, ok := n.(*ast.CallExpr)
			if !ok {
				return true
			}
			sel, ok := call.Fun.(*ast.SelectorExpr)
			if !ok {
				return true
			}
			switch sel.Sel.Name {
			case "Acquire":
				if len(call.Args) == 0 {
					acquirePositions = append(acquirePositions, call.Pos())
				}
			case "Release":
				if len(call.Args) == 1 {
					hasRelease = true
				}
			}
			return true
		})

		if len(acquirePositions) > 0 && !hasRelease {
			for _, pos := range acquirePositions {
				problems = append(problems, fmt.Sprintf("%s: %s: StagingRing.Acquire() without paired Release in same function or defer", fset.Position(pos), fnName))
			}
		}

		// Inspect blocks for cudatest.CompileSource, driver.ModuleLoadData, or nvrtcx.Compile* / Load*
		ast.Inspect(body, func(n ast.Node) bool {
			if _, isLit := n.(*ast.FuncLit); isLit {
				return false
			}
			block, ok := n.(*ast.BlockStmt)
			if !ok {
				return true
			}
			for i, stmt := range block.List {
				// Detect standalone expression statements dropping CompileSource / ModuleLoadData / nvrtcx calls.
				if es, ok := stmt.(*ast.ExprStmt); ok {
					if call, ok := es.X.(*ast.CallExpr); ok && isModuleAcquireCall(call) {
						problems = append(problems, fmt.Sprintf("%s: %s: module load/compile call result and error ignored", fset.Position(call.Pos()), fnName))
					}
					continue
				}

				as, ok := stmt.(*ast.AssignStmt)
				if !ok || len(as.Rhs) != 1 {
					continue
				}
				call, ok := as.Rhs[0].(*ast.CallExpr)
				if !ok || !isModuleAcquireCall(call) {
					continue
				}
				pos := fset.Position(call.Pos())
				if len(as.Lhs) < 2 {
					problems = append(problems, fmt.Sprintf("%s: %s: module load/compile does not capture (owner, err)", pos, fnName))
					continue
				}
				ownerIdent, _ := as.Lhs[0].(*ast.Ident)
				errIdent, _ := as.Lhs[1].(*ast.Ident)
				if ownerIdent == nil || ownerIdent.Name == "_" || errIdent == nil || errIdent.Name == "_" {
					problems = append(problems, fmt.Sprintf("%s: %s: module load/compile discards owner or error", pos, fnName))
					continue
				}

				hasErrCheck := false
				hasCleanup := false
				for _, rem := range block.List[i+1:] {
					if checksErrorVar(rem, errIdent.Name) {
						hasErrCheck = true
					}
					if registersModuleCleanup(rem, ownerIdent.Name) {
						hasCleanup = true
					}
				}
				if !hasErrCheck {
					problems = append(problems, fmt.Sprintf("%s: %s: module load/compile error %q is not checked", pos, fnName, errIdent.Name))
				}
				if !hasCleanup {
					problems = append(problems, fmt.Sprintf("%s: %s: module owner %q does not register Close/Unload cleanup", pos, fnName, ownerIdent.Name))
				}
			}
			return true
		})
	}

	ast.Inspect(f, func(n ast.Node) bool {
		switch fn := n.(type) {
		case *ast.FuncDecl:
			checkBody(fn.Name.Name, fn.Body)
		case *ast.FuncLit:
			checkBody("funcLit", fn.Body)
		case *ast.CallExpr:
			if violation := checkPuregoStructByValue(fset, fn, structSizes, funcVarTypes); violation != "" {
				problems = append(problems, violation)
			}
		}
		return true
	})

	return problems, nil
}

func isModuleAcquireCall(call *ast.CallExpr) bool {
	sel, ok := call.Fun.(*ast.SelectorExpr)
	if !ok {
		return false
	}
	pkgIdent, ok := sel.X.(*ast.Ident)
	if !ok {
		return false
	}
	pkg := pkgIdent.Name
	fn := sel.Sel.Name
	switch pkg {
	case "driver":
		return strings.HasPrefix(fn, "ModuleLoad")
	case "cudatest":
		return fn == "CompileSource"
	case "nvrtcx":
		return strings.HasPrefix(fn, "Compile") || strings.HasPrefix(fn, "Load") || fn == "SpliceAndCompile"
	}
	return false
}

func checksErrorVar(stmt ast.Stmt, errName string) bool {
	found := false
	ast.Inspect(stmt, func(n ast.Node) bool {
		is, ok := n.(*ast.IfStmt)
		if !ok {
			return true
		}
		ast.Inspect(is.Cond, func(cn ast.Node) bool {
			if id, ok := cn.(*ast.Ident); ok && id.Name == errName {
				found = true
			}
			return !found
		})
		return !found
	})
	return found
}

func registersModuleCleanup(stmt ast.Stmt, ownerName string) bool {
	found := false
	ast.Inspect(stmt, func(n ast.Node) bool {
		switch s := n.(type) {
		case *ast.DeferStmt:
			if callMentionsCleanup(s.Call, ownerName) {
				found = true
			}
		case *ast.CallExpr:
			if sel, ok := s.Fun.(*ast.SelectorExpr); ok && sel.Sel.Name == "Cleanup" {
				if callMentionsCleanup(s, ownerName) {
					found = true
				}
			}
		}
		return !found
	})
	return found
}

func callMentionsCleanup(call *ast.CallExpr, ownerName string) bool {
	found := false
	ast.Inspect(call, func(n ast.Node) bool {
		c, ok := n.(*ast.CallExpr)
		if !ok {
			return true
		}
		if sel, ok := c.Fun.(*ast.SelectorExpr); ok {
			if (sel.Sel.Name == "Close" || sel.Sel.Name == "Free" || sel.Sel.Name == "ModuleUnload" || sel.Sel.Name == "Unload") &&
				(exprMentionsIdent(sel.X, ownerName) || argsMentionIdent(c.Args, ownerName)) {
				found = true
			}
		}
		return !found
	})
	return found
}

func exprMentionsIdent(e ast.Expr, name string) bool {
	found := false
	ast.Inspect(e, func(n ast.Node) bool {
		if id, ok := n.(*ast.Ident); ok && id.Name == name {
			found = true
		}
		return !found
	})
	return found
}

func argsMentionIdent(args []ast.Expr, name string) bool {
	for _, a := range args {
		if exprMentionsIdent(a, name) {
			return true
		}
	}
	return false
}

func estimateStructBytes(st *ast.StructType, known map[string]int64) int64 {
	if st == nil || st.Fields == nil {
		return 0
	}
	var total int64
	for _, field := range st.Fields.List {
		count := int64(len(field.Names))
		if count == 0 {
			count = 1
		}
		total += count * estimateExprBytes(field.Type, known)
	}
	return total
}

func estimateExprBytes(e ast.Expr, known map[string]int64) int64 {
	switch t := e.(type) {
	case *ast.Ident:
		switch t.Name {
		case "bool", "uint8", "int8", "byte":
			return 1
		case "uint16", "int16":
			return 2
		case "uint32", "int32", "float32", "rune":
			return 4
		case "uint64", "int64", "float64", "uint", "int", "uintptr", "complex64":
			return 8
		case "string", "complex128":
			return 16
		case "TMADescriptor":
			return 128
		default:
			if sz, ok := known[t.Name]; ok {
				return sz
			}
			return 8
		}
	case *ast.ArrayType:
		if t.Len == nil {
			return 24 // slice header
		}
		if lit, ok := t.Len.(*ast.BasicLit); ok && lit.Kind == token.INT {
			var n int64
			for _, ch := range lit.Value {
				if ch >= '0' && ch <= '9' {
					n = n*10 + int64(ch-'0')
				}
			}
			return n * estimateExprBytes(t.Elt, known)
		}
		return 24
	case *ast.StructType:
		return estimateStructBytes(t, known)
	case *ast.StarExpr, *ast.FuncType, *ast.MapType, *ast.ChanType:
		return 8
	default:
		return 8
	}
}

func checkPuregoStructByValue(fset *token.FileSet, call *ast.CallExpr, structSizes map[string]int64, funcVarTypes map[string]*ast.FuncType) string {
	sel, ok := call.Fun.(*ast.SelectorExpr)
	if !ok {
		return ""
	}
	pkgIdent, ok := sel.X.(*ast.Ident)
	if !ok || pkgIdent.Name != "purego" {
		return ""
	}
	checkFuncType := func(ft *ast.FuncType) string {
		if ft == nil || ft.Params == nil {
			return ""
		}
		for _, p := range ft.Params.List {
			if _, isPtr := p.Type.(*ast.StarExpr); isPtr {
				continue
			}
			if isStructTypeOrKnownStruct(p.Type, structSizes) && estimateExprBytes(p.Type, structSizes) > 16 {
				return fmt.Sprintf("%s: purego.%s passes struct >16B (%d bytes) by value",
					fset.Position(p.Pos()), sel.Sel.Name, estimateExprBytes(p.Type, structSizes))
			}
		}
		return ""
	}
	switch sel.Sel.Name {
	case "RegisterFunc", "RegisterLibFunc":
		for _, arg := range call.Args {
			if ue, ok := arg.(*ast.UnaryExpr); ok && ue.Op == token.AND {
				if id, ok := ue.X.(*ast.Ident); ok {
					if ft, exists := funcVarTypes[id.Name]; exists {
						if v := checkFuncType(ft); v != "" {
							return v
						}
					}
				}
			}
			var foundLarge string
			ast.Inspect(arg, func(n ast.Node) bool {
				if ft, ok := n.(*ast.FuncType); ok {
					if v := checkFuncType(ft); v != "" {
						foundLarge = v
						return false
					}
				}
				return true
			})
			if foundLarge != "" {
				return foundLarge
			}
		}
	case "SyscallN":
		for _, arg := range call.Args {
			if cl, ok := arg.(*ast.CompositeLit); ok {
				if isStructTypeOrKnownStruct(cl.Type, structSizes) && estimateExprBytes(cl.Type, structSizes) > 16 {
					return fmt.Sprintf("%s: purego.SyscallN passes struct >16B (%d bytes) by value",
						fset.Position(cl.Pos()), estimateExprBytes(cl.Type, structSizes))
				}
			}
		}
	}
	return ""
}

func isStructTypeOrKnownStruct(e ast.Expr, structSizes map[string]int64) bool {
	switch t := e.(type) {
	case *ast.StructType:
		return true
	case *ast.Ident:
		if t.Name == "TMADescriptor" {
			return true
		}
		_, ok := structSizes[t.Name]
		return ok
	}
	return false
}

func TestMKResourceAndModuleOwnership(t *testing.T) {
	paths, err := filepath.Glob("*.go")
	if err != nil {
		t.Fatalf("glob *.go: %v", err)
	}
	slices.Sort(paths)

	acquireFilesChecked := 0
	for _, p := range paths {
		if p == "ownership_test.go" {
			continue
		}
		raw, err := os.ReadFile(p)
		if err != nil {
			t.Fatalf("read %s: %v", p, err)
		}
		src := string(raw)
		if strings.Contains(src, "Acquire") ||
			strings.Contains(src, "ModuleLoadData") ||
			strings.Contains(src, "CompileSource") ||
			strings.Contains(src, "nvrtcx") ||
			strings.Contains(src, "purego") {
			acquireFilesChecked++
		}
		problems, err := checkResourceAndModuleOwnership(p, src)
		if err != nil {
			t.Fatalf("checkResourceAndModuleOwnership(%s): %v", p, err)
		}
		for _, prob := range problems {
			t.Errorf("resource/module ownership violation: %s", prob)
		}
	}
	if acquireFilesChecked == 0 {
		t.Fatal("expected at least one .go file referencing StagingRing.Acquire")
	}

	// Must-fail and positive controls for all 3 invariants in TestMKResourceAndModuleOwnership.
	controls := []struct {
		name string
		src  string
		bad  bool
	}{
		{
			name: "staging_ring_acquire_with_defer_release_ok",
			src: `package main
func goodRing(r *StagingRing) {
	buf := r.Acquire()
	defer r.Release(buf)
}
`,
			bad: false,
		},
		{
			name: "staging_ring_acquire_missing_release_fails",
			src: `package main
func leakedRing(r *StagingRing) []byte {
	buf := r.Acquire()
	return buf
}
`,
			bad: true,
		},
		{
			name: "compile_source_checked_and_closed_ok",
			src: `package main
func goodModule() error {
	mod, err := cudatest.CompileSource("kernel.cu")
	if err != nil {
		return err
	}
	defer mod.Close()
	return nil
}
`,
			bad: false,
		},
		{
			name: "module_load_data_missing_close_fails",
			src: `package main
func leakedModule(ptx []byte) error {
	mod, err := driver.ModuleLoadData(ptx)
	if err != nil {
		return err
	}
	_ = mod
	return nil
}
`,
			bad: true,
		},
		{
			name: "nvrtcx_compile_unchecked_error_fails",
			src: `package main
func uncheckedCompile(src string) {
	mod, _ := nvrtcx.Compile(src)
	defer mod.Close()
}
`,
			bad: true,
		},
		{
			name: "purego_struct_over_16b_by_value_fails",
			src: `package main
type BigParam struct {
	A uint64
	B uint64
	C uint64
}
func badPurego(lib uintptr) {
	var fn func(BigParam)
	purego.RegisterLibFunc(&fn, lib, "launch")
}
`,
			bad: true,
		},
		{
			name: "purego_struct_over_16b_by_pointer_ok",
			src: `package main
type BigParam struct {
	A uint64
	B uint64
	C uint64
}
func goodPurego(lib uintptr) {
	var fn func(*BigParam)
	purego.RegisterLibFunc(&fn, lib, "launch")
}
`,
			bad: false,
		},
	}

	for _, tc := range controls {
		t.Run(tc.name, func(t *testing.T) {
			probs, err := checkResourceAndModuleOwnership("control.go", tc.src)
			if err != nil {
				t.Fatalf("parse control %s: %v", tc.name, err)
			}
			gotBad := len(probs) > 0
			if gotBad != tc.bad {
				t.Errorf("control %s: problems=%v, want bad=%v", tc.name, probs, tc.bad)
			}
		})
	}
}

func TestMKSubcommandDeterminism(t *testing.T) {
	if len(subcommands) == 0 {
		t.Fatal("expected registered subcommands in subcommands map")
	}

	for _, helpArg := range []string{"help", "-h", "-help", "--help"} {
		var stdout, stderr bytes.Buffer
		code := run([]string{helpArg}, &stdout, &stderr)
		if code != 0 {
			t.Fatalf("run([%q]) exit code = %d, want 0 (stderr=%s)", helpArg, code, stderr.String())
		}
		if stderr.Len() != 0 {
			t.Errorf("run([%q]) wrote unexpected stderr: %s", helpArg, stderr.String())
		}
		helpText := stdout.String()
		if !strings.Contains(helpText, "Usage: mk <subcommand> [flags]") {
			t.Errorf("run([%q]) missing usage header:\n%s", helpArg, helpText)
		}

		for name := range subcommands {
			fallback := "Run " + name + " subcommand"
			if strings.Contains(helpText, fallback) {
				t.Errorf("subcommand %q uses generic fallback description %q in printUsage", name, fallback)
			}
			foundLine := false
			for _, line := range strings.Split(helpText, "\n") {
				fields := strings.Fields(line)
				if len(fields) >= 2 && fields[0] == name {
					foundLine = true
					break
				}
			}
			if !foundLine {
				t.Errorf("subcommand %q missing description line in mk %s output:\n%s", name, helpArg, helpText)
			}
		}
	}

	// Verify deterministic byte-identical output across repeated invocations.
	var first bytes.Buffer
	if err := printUsage(&first); err != nil {
		t.Fatalf("printUsage: %v", err)
	}
	for i := 0; i < 5; i++ {
		var next bytes.Buffer
		if err := printUsage(&next); err != nil {
			t.Fatalf("printUsage iter %d: %v", i, err)
		}
		if first.String() != next.String() {
			t.Fatalf("printUsage output is non-deterministic on iteration %d", i)
		}
	}

	// Verify every registered subcommand accepts -h and -help cleanly without
	// panicking and emits flag usage.
	names := make([]string, 0, len(subcommands))
	for name := range subcommands {
		names = append(names, name)
	}
	slices.Sort(names)

	for _, name := range names {
		for _, flagArg := range []string{"-h", "-help"} {
			var stdout, stderr bytes.Buffer
			err := subcommands[name]([]string{flagArg}, &stdout, &stderr)
			if err == nil {
				t.Errorf("subcommand %q %s: expected flag.ErrHelp, got nil", name, flagArg)
			}
			if !strings.Contains(stderr.String(), "Usage of "+name+":") {
				t.Errorf("subcommand %q %s stderr missing 'Usage of %s:': %q", name, flagArg, name, stderr.String())
			}
		}
	}
}
