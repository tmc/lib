package cudalsp

import (
	"errors"
	"fmt"
	"go/ast"
	"go/importer"
	"go/parser"
	"go/scanner"
	"go/token"
	"go/types"
	"path/filepath"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudacallgraph/launchgo"
)

func analyzeGoDocs(docs []*Document, snap *Snapshot) {
	if len(docs) == 0 {
		return
	}
	groups := make(map[string][]*Document)
	for _, d := range docs {
		dir := filepath.Dir(d.Path)
		groups[dir] = append(groups[dir], d)
	}
	for _, grp := range groups {
		analyzeGoGroup(grp, snap)
	}
}

func analyzeGoGroup(grp []*Document, snap *Snapshot) {
	fset := token.NewFileSet()
	files := make([]*ast.File, 0, len(grp))
	byFile := make(map[*ast.File]*Document, len(grp))

	for _, doc := range grp {
		doc.goData = &goDocAnalysis{}
		f, err := parser.ParseFile(fset, doc.Path, doc.Text, parser.ParseComments)
		if err != nil {
			addGoParseErrors(doc, err)
		}
		if f != nil {
			files = append(files, f)
			byFile[f] = doc
			collectGoSymbols(fset, f, doc)
		}
	}
	if len(files) == 0 {
		return
	}

	info := &types.Info{
		Types:      make(map[ast.Expr]types.TypeAndValue),
		Defs:       make(map[*ast.Ident]types.Object),
		Uses:       make(map[*ast.Ident]types.Object),
		Selections: make(map[*ast.SelectorExpr]*types.Selection),
	}
	conf := types.Config{
		Importer: importer.Default(),
		Error:    func(error) {}, // best-effort partial type info
	}
	pkgName := files[0].Name.Name
	_, _ = conf.Check(pkgName, fset, files, info)

	// Run launchgo.Scan on type-checked package.
	typedLines := make(map[string]map[int]bool)
	for _, site := range launchgo.Scan(fset, files, info) {
		p := fset.Position(site.Pos)
		doc := findDocByPath(grp, p.Filename)
		if doc == nil {
			continue
		}
		line := max(0, p.Line-1)
		col := max(0, p.Column-1)
		endCol := col + 1
		if site.Call != nil {
			ep := fset.Position(site.Call.End())
			if ep.Line == p.Line && ep.Column > p.Column {
				endCol = ep.Column - 1
			}
		}
		l := lineAt(doc.Text, line)
		col, endCol = utf16Column(l, col), utf16Column(l, endCol)
		argCount := 0
		if site.Call != nil {
			argCount = len(site.Call.Args)
		}
		li := goLaunchInfo{
			Line:       line,
			Column:     col,
			EndColumn:  endCol,
			Caller:     site.Caller,
			Form:       string(site.Form),
			Symbol:     site.Target.Symbol,
			Kind:       site.Target.Kind,
			Path:       site.Target.Path,
			Digest:     site.Target.Digest,
			Provenance: site.Target.Provenance,
			Reason:     site.Reason,
			ArgCount:   argCount,
		}
		doc.goData.Launches = append(doc.goData.Launches, li)
		if typedLines[doc.URI] == nil {
			typedLines[doc.URI] = make(map[int]bool)
		}
		typedLines[doc.URI][line] = true

		if site.Reason != "" {
			doc.Diagnostics = append(doc.Diagnostics, Diagnostic{
				Range:    Range{Start: Position{Line: line, Character: col}, End: Position{Line: line, Character: endCol}},
				Severity: SeverityHint,
				Code:     "launchgo.unresolved",
				Source:   "cudalsp/go",
				Message:  fmt.Sprintf("launch site (%s) unresolved: %s", site.Form, site.Reason),
			})
		}
		checkGoLaunchABI(doc, li, snap)
	}

	// Best-effort syntactic launch discovery for standalone Go snippets where
	// external driver/cuda types are unavailable to go/types. Never fabricates
	// provenance: marks unresolved unless an explicit ProvenanceLink exists.
	for _, f := range files {
		doc := byFile[f]
		if doc == nil {
			continue
		}
		ast.Inspect(f, func(n ast.Node) bool {
			call, ok := n.(*ast.CallExpr)
			if !ok {
				return true
			}
			sel, ok := call.Fun.(*ast.SelectorExpr)
			if !ok {
				return true
			}
			methodName := sel.Sel.Name
			if !isKnownLaunchMethod(methodName) {
				return true
			}
			p := fset.Position(call.Pos())
			line := max(0, p.Line-1)
			if typedLines[doc.URI][line] {
				return true
			}
			col := max(0, p.Column-1)
			endCol := col + len(methodName)
			ep := fset.Position(call.End())
			if ep.Line == p.Line && ep.Column > p.Column {
				endCol = ep.Column - 1
			}
			l := lineAt(doc.Text, line)
			col, endCol = utf16Column(l, col), utf16Column(l, endCol)
			caller := enclosingGoFunc(doc.goData.Funcs, line)
			li := goLaunchInfo{
				Line:      line,
				Column:    col,
				EndColumn: endCol,
				Caller:    caller,
				Form:      methodName,
				ArgCount:  len(call.Args),
				Reason:    "type-checked launch target unavailable; explicit provenance link required",
			}
			// Check if an explicit ProvenanceLink attaches this Go file.
			for _, link := range snap.Links {
				if link.Kind == "go-launch" && link.FromURI == doc.URI && link.FromDigest == doc.SHA256 {
					li.Symbol = link.Entry
					li.Digest = link.ToDigest
					li.Provenance = link.Provenance
					li.Reason = ""
					break
				}
			}
			doc.goData.Launches = append(doc.goData.Launches, li)
			if li.Reason != "" {
				doc.Diagnostics = append(doc.Diagnostics, Diagnostic{
					Range:    Range{Start: Position{Line: line, Character: col}, End: Position{Line: line, Character: endCol}},
					Severity: SeverityHint,
					Code:     "launchgo.unverified",
					Source:   "cudalsp/go",
					Message:  fmt.Sprintf("CUDA launch call %q: %s. Supply artifact URIs and SHA-256 digests via cudalsp/linkArtifacts or lsp_link_artifacts", methodName, li.Reason),
				})
			}
			checkGoLaunchABI(doc, li, snap)
			return true
		})
	}
}

func isKnownLaunchMethod(name string) bool {
	switch name {
	case "LaunchKernel", "LaunchKernelEx", "LaunchEx", "LaunchRaw", "Launch", "AddLaunch", "AddLauncher":
		return true
	}
	return false
}

func enclosingGoFunc(funcs []goFuncInfo, line int) string {
	for _, fn := range funcs {
		if line >= fn.Line && line <= fn.EndLine {
			return fn.Name
		}
	}
	return ""
}

func addGoParseErrors(doc *Document, err error) {
	var list scanner.ErrorList
	if errors.As(err, &list) {
		for _, e := range list {
			line := max(0, e.Pos.Line-1)
			col := max(0, e.Pos.Column-1)
			doc.Diagnostics = append(doc.Diagnostics, Diagnostic{
				Range:    byteRange(lineAt(doc.Text, line), line, col, col+1),
				Severity: SeverityError,
				Code:     "go.parse",
				Source:   "cudalsp/go",
				Message:  e.Msg,
			})
		}
		return
	}
	doc.Diagnostics = append(doc.Diagnostics, Diagnostic{
		Range:    Range{Start: Position{}, End: Position{Character: 1}},
		Severity: SeverityError,
		Code:     "go.parse",
		Source:   "cudalsp/go",
		Message:  err.Error(),
	})
}

func collectGoSymbols(fset *token.FileSet, f *ast.File, doc *Document) {
	for _, decl := range f.Decls {
		fn, ok := decl.(*ast.FuncDecl)
		if !ok {
			continue
		}
		start := fset.Position(fn.Pos())
		end := fset.Position(fn.End())
		name := fn.Name.Name
		if fn.Recv != nil && len(fn.Recv.List) > 0 {
			name = "(" + exprName(fn.Recv.List[0].Type) + ")." + name
		}
		doc.goData.Funcs = append(doc.goData.Funcs, goFuncInfo{
			Name:    name,
			Line:    max(0, start.Line-1),
			EndLine: max(0, end.Line-1),
		})
		if fn.Body != nil {
			ast.Inspect(fn.Body, func(n ast.Node) bool {
				call, ok := n.(*ast.CallExpr)
				if !ok {
					return true
				}
				p := fset.Position(call.Pos())
				callee := exprName(call.Fun)
				if callee != "" {
					doc.goData.Calls = append(doc.goData.Calls, goCallInfo{
						Caller: name,
						Callee: callee,
						Line:   max(0, p.Line-1),
						Col:    max(0, p.Column-1),
					})
				}
				return true
			})
		}
	}
}

func exprName(e ast.Expr) string {
	switch x := e.(type) {
	case *ast.Ident:
		return x.Name
	case *ast.StarExpr:
		return "*" + exprName(x.X)
	case *ast.SelectorExpr:
		return exprName(x.X) + "." + x.Sel.Name
	default:
		return ""
	}
}

func findDocByPath(grp []*Document, filename string) *Document {
	for _, d := range grp {
		if d.Path == filename {
			return d
		}
	}
	return nil
}

func checkGoLaunchABI(doc *Document, li goLaunchInfo, snap *Snapshot) {
	// Only inspect ABI against provenance-linked PTX artifacts.
	for _, link := range snap.Links {
		if link.FromURI != doc.URI || link.FromDigest != doc.SHA256 {
			continue
		}
		target := snap.Docs[link.ToURI]
		if target == nil || target.SHA256 != link.ToDigest || target.Language != LangPTX || target.ptxData == nil || target.ptxData.Module == nil {
			continue
		}
		entry := link.Entry
		if entry == "" {
			entry = li.Symbol
		}
		k := target.ptxData.Module.Kernel(entry)
		if k == nil {
			doc.Diagnostics = append(doc.Diagnostics, Diagnostic{
				Range:    Range{Start: Position{Line: li.Line, Character: li.Column}, End: Position{Line: li.Line, Character: li.EndColumn}},
				Severity: SeverityError,
				Code:     "launch.abi.missing_entry",
				Source:   "cudalsp/go",
				Message:  fmt.Sprintf("provenance-linked PTX %s has no entry %q", filepath.Base(target.Path), entry),
			})
			continue
		}
		if contract, ok := target.ptxData.Contracts[k.Name]; ok && len(contract.Alignments) > 0 {
			doc.Diagnostics = append(doc.Diagnostics, Diagnostic{
				Range:    Range{Start: Position{Line: li.Line, Character: li.Column}, End: Position{Line: li.Line, Character: li.EndColumn}},
				Severity: SeverityInformation,
				Code:     "launch.contract.alignment",
				Source:   "cudalsp/go",
				Message:  fmt.Sprintf("kernel %s requires device alignment: %s (provenance: %s)", k.Name, strings.Join(contract.Alignments, ", "), link.Provenance),
			})
		}
	}
}
