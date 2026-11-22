package cudalsp

import (
	"bytes"
	"errors"
	"fmt"
	"go/ast"
	"go/importer"
	"go/parser"
	"go/scanner"
	"go/token"
	"go/types"
	"path/filepath"
	"regexp"
	"slices"
	"sort"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/compile/hotswap"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/obs/cudacallgraph"
	"github.com/tmc/lib/nvidia/x/obs/cudacallgraph/launchgo"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
	"github.com/tmc/lib/nvidia/x/obs/diag/obsevidence"
)

// Semantic token type and modifier legends advertised in initialize.
var (
	semanticTokenTypes = []string{
		"namespace", // 0
		"type",      // 1
		"function",  // 2
		"variable",  // 3
		"keyword",   // 4
		"number",    // 5
		"string",    // 6
		"operator",  // 7
		"comment",   // 8
		"macro",     // 9
		"label",     // 10
		"register",  // 11
	}
	semanticTokenModifiers = []string{
		"declaration", // bit 0
		"definition",  // bit 1
		"readonly",    // bit 2
	}
)

const (
	tokNamespace = 0
	tokType      = 1
	tokFunction  = 2
	tokVariable  = 3
	tokKeyword   = 4
	tokNumber    = 5
	tokString    = 6
	tokOperator  = 7
	tokComment   = 8
	tokMacro     = 9
	tokLabel     = 10
	tokRegister  = 11
)

// rebuildLocked constructs a fresh immutable Snapshot from e's current state.
// Caller must hold e.mu.
func (e *Engine) rebuildLocked() {
	e.rev++
	snap := &Snapshot{
		Rev:         e.rev,
		Docs:        make(map[string]*Document, len(e.docs)),
		Virtual:     make(map[string]*VirtualDocument, len(e.virtual)),
		Links:       slices.Clone(e.links),
		Profiles:    slices.Clone(e.profiles),
		BudgetFacts: e.budgetFacts,
		Options:     e.opts,
	}
	for k, v := range e.virtual {
		cp := *v
		snap.Virtual[k] = &cp
	}

	// Pass 1: materialize documents and run independent single-file analyzers
	// (PTX, TileIR, SASS, CUDA) so Go and cross-layer checks can inspect them.
	var goDocs []*Document
	var cudaDocs []*Document
	for _, uri := range sortedRawURIs(e.docs) {
		rd := e.docs[uri]
		doc := &Document{
			URI:            rd.uri,
			Path:           PathFromURI(rd.uri),
			Language:       rd.language,
			Version:        rd.version,
			Text:           rd.text,
			SHA256:         rd.sha256,
			Virtual:        rd.virtual,
			Provenance:     rd.provenance,
			CubinResources: slices.Clone(rd.cubinRes),
		}
		snap.Docs[uri] = doc
		switch doc.Language {
		case LangPTX:
			analyzePTXDoc(doc, snap.Options)
		case LangTileIR:
			analyzeTileIRDoc(doc)
		case LangSASS:
			analyzeSASSDoc(doc, snap.Options)
		case LangCUDA:
			cudaDocs = append(cudaDocs, doc)
		case LangGo:
			goDocs = append(goDocs, doc)
		}
	}

	// Pass 2: CUDA (uses PTX links + budget facts) and Go (grouped by dir).
	for _, doc := range cudaDocs {
		analyzeCUDADoc(doc, snap)
	}
	analyzeGoDocs(goDocs, snap)

	// Pass 3: project validated cudaprof/advise findings onto provenance-matched docs.
	for _, uri := range snap.URIs() {
		projectProfileDiagnostics(snap.Docs[uri], snap)
	}

	e.snap = snap
}

func sortedRawURIs(m map[string]*rawDoc) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

// ---------------------------------------------------------------------------
// 1. Go Analyzer (go/parser + go/types + launchgo.Scan)
// ---------------------------------------------------------------------------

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
				Range:    Range{Start: Position{Line: line, Character: col}, End: Position{Line: line, Character: col + 1}},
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

// ---------------------------------------------------------------------------
// 2. CUDA C/C++ Analyzer (pluggable CUDAFrontend + cudacallgraph + budget + hotswap)
// ---------------------------------------------------------------------------

var (
	reCUDAInclude = regexp.MustCompile(`^\s*#\s*include\s*([<"])([^>"\n]+)[>"]`)
	reCUDACall    = regexp.MustCompile(`\b([A-Za-z_][A-Za-z_0-9]*)\s*(?:<<<[^>]*>>>)?\s*\(`)
)

type fallbackCUDAFrontend struct{}

func (fallbackCUDAFrontend) ParseCUDA(uri string, src []byte) (*CUDAAnalysis, error) {
	out := &CUDAAnalysis{Frontend: "cudacallgraph-fallback"}
	lines := strings.Split(string(src), "\n")
	for i, line := range lines {
		if m := reCUDAInclude.FindStringSubmatch(line); len(m) == 3 {
			out.Includes = append(out.Includes, CUDAInclude{
				Path:   m[2],
				System: m[1] == "<",
				Line:   i + 1,
			})
		}
	}

	// Check balanced braces (outside comments and strings) to surface syntax errors.
	if errLine, msg := checkBalancedBraces(src); errLine > 0 {
		out.Errors = append(out.Errors, CUDASyntaxError{
			Line:    errLine,
			Column:  1,
			Message: msg,
		})
	}

	// Use cudacallgraph's CUDA parser to recognize __global__ and __device__ functions.
	name := PathFromURI(uri)
	if !strings.HasSuffix(strings.ToLower(name), ".cu") && !strings.HasSuffix(strings.ToLower(name), ".cuh") {
		name += ".cu"
	}
	g, err := cudacallgraph.Read(name, bytes.NewReader(src))
	if err != nil {
		// "no recognized CUDA functions" is normal for headers or host C/C++ files.
		if !strings.Contains(err.Error(), "no recognized CUDA functions") {
			out.Errors = append(out.Errors, CUDASyntaxError{
				Line:    extractLineNumber(err.Error(), 1),
				Column:  1,
				Message: err.Error(),
			})
		}
		return out, nil
	}

	defined := make(map[string]bool, len(g.Kernels))
	for _, k := range g.Kernels {
		defined[k.Name] = true
	}
	for _, k := range g.Kernels {
		qual := "__device__"
		if k.Entry {
			qual = "__global__"
		}
		body := ""
		if k.Source != nil {
			body = k.Source.Text
		}
		lineCount := strings.Count(body, "\n")
		sig, _, _ := strings.Cut(body, "{")
		fn := CUDAFunction{
			Name:      k.Name,
			Entry:     k.Entry,
			Qualifier: qual,
			Signature: strings.TrimSpace(sig),
			Line:      max(1, k.Pos.Line),
			EndLine:   max(1, k.Pos.Line+lineCount),
			Body:      body,
		}
		// Scan calls to other recognized functions in the same TU.
		bodyLines := strings.Split(body, "\n")
		for idx, bl := range bodyLines {
			if idx == 0 {
				continue // skip signature line
			}
			for _, m := range reCUDACall.FindAllStringSubmatchIndex(bl, -1) {
				callee := bl[m[2]:m[3]]
				if callee != k.Name && defined[callee] {
					fn.Calls = append(fn.Calls, CUDACall{
						Callee: callee,
						Line:   fn.Line + idx,
						Column: m[2] + 1,
					})
				}
			}
		}
		out.Functions = append(out.Functions, fn)
	}
	return out, nil
}

func checkBalancedBraces(src []byte) (int, string) {
	depth := 0
	line := 1
	openLine := 1
	for i := 0; i < len(src); {
		c := src[i]
		if c == '\n' {
			line++
			i++
			continue
		}
		if i+1 < len(src) && c == '/' && src[i+1] == '/' {
			for i < len(src) && src[i] != '\n' {
				i++
			}
			continue
		}
		if i+1 < len(src) && c == '/' && src[i+1] == '*' {
			i += 2
			for i+1 < len(src) && !(src[i] == '*' && src[i+1] == '/') {
				if src[i] == '\n' {
					line++
				}
				i++
			}
			i = min(i+2, len(src))
			continue
		}
		if c == '"' || c == '\'' {
			q := c
			i++
			for i < len(src) {
				if src[i] == '\\' {
					i = min(i+2, len(src))
					continue
				}
				if src[i] == '\n' {
					line++
				}
				if src[i] == q {
					i++
					break
				}
				i++
			}
			continue
		}
		switch c {
		case '{':
			if depth == 0 {
				openLine = line
			}
			depth++
		case '}':
			depth--
			if depth < 0 {
				return line, "unexpected closing brace '}'"
			}
		}
		i++
	}
	if depth > 0 {
		return openLine, "unclosed brace '{'"
	}
	return 0, ""
}

func analyzeCUDADoc(doc *Document, snap *Snapshot) {
	fe := snap.Options.CUDAFrontend
	if fe == nil {
		fe = fallbackCUDAFrontend{}
	}
	parsed, err := fe.ParseCUDA(doc.URI, []byte(doc.Text))
	if err != nil {
		doc.Diagnostics = append(doc.Diagnostics, Diagnostic{
			Range:    Range{Start: Position{}, End: Position{Character: 1}},
			Severity: SeverityError,
			Code:     "cuda.frontend",
			Source:   "cudalsp/cuda",
			Message:  err.Error(),
		})
		return
	}
	if parsed == nil {
		parsed = &CUDAAnalysis{Frontend: "unknown"}
	}
	cd := &cudaDocAnalysis{Parsed: parsed}
	doc.cudaData = cd

	for _, se := range parsed.Errors {
		line := max(0, se.Line-1)
		col := max(0, se.Column-1)
		doc.Diagnostics = append(doc.Diagnostics, Diagnostic{
			Range:    Range{Start: Position{Line: line, Character: col}, End: Position{Line: line, Character: col + 1}},
			Severity: SeverityError,
			Code:     "cuda.syntax",
			Source:   "cudalsp/cuda",
			Message:  se.Message,
		})
	}

	// Match embedded budget.KernelFacts ONLY by exact SourceSHA256 provenance.
	for _, fact := range snap.BudgetFacts {
		if fact.SourceSHA256 == "" || !strings.EqualFold(fact.SourceSHA256, doc.SHA256) {
			continue
		}
		cd.MatchedFacts = append(cd.MatchedFacts, fact)
		if fact.CompileError != "" {
			doc.Diagnostics = append(doc.Diagnostics, Diagnostic{
				Range:    Range{Start: Position{}, End: Position{Character: 1}},
				Severity: SeverityWarning,
				Code:     "budget.compile_error",
				Source:   "cudalsp/budget",
				Message:  fmt.Sprintf("recorded budget census error for %s@%s: %s", fact.Unit, fact.Arch, fact.CompileError),
			})
		}
	}

	// If a provenance-linked PTX document exists for this CUDA source, run
	// hotswap ABI and derived contract checks and project them onto the kernel.
	for _, link := range snap.Links {
		if link.FromURI != doc.URI || link.FromDigest != doc.SHA256 {
			continue
		}
		ptxDoc := snap.Docs[link.ToURI]
		if ptxDoc == nil || ptxDoc.SHA256 != link.ToDigest || ptxDoc.Language != LangPTX || ptxDoc.ptxData == nil || ptxDoc.ptxData.Module == nil {
			continue
		}
		for _, fn := range parsed.Functions {
			if !fn.Entry {
				continue
			}
			if link.Entry != "" && link.Entry != fn.Name {
				continue
			}
			k := ptxDoc.ptxData.Module.Kernel(fn.Name)
			if k == nil {
				continue
			}
			line := max(0, fn.Line-1)
			if baseSig, ok := snap.Options.BaselineSignatures[fn.Name]; ok {
				candSig := ptxKernelSignature(k)
				if err := hotswap.CheckABI(baseSig, candSig); err != nil {
					doc.Diagnostics = append(doc.Diagnostics, Diagnostic{
						Range:    Range{Start: Position{Line: line, Character: 0}, End: Position{Line: line, Character: len(fn.Signature)}},
						Severity: SeverityError,
						Code:     "hotswap.abi",
						Source:   "cudalsp/hotswap",
						Message:  err.Error(),
					})
				}
			}
			if c, ok := ptxDoc.ptxData.Contracts[fn.Name]; ok && c.YieldNote != "" {
				doc.Diagnostics = append(doc.Diagnostics, Diagnostic{
					Range:    Range{Start: Position{Line: line, Character: 0}, End: Position{Line: line, Character: len(fn.Signature)}},
					Severity: SeverityWarning,
					Code:     "hotswap.yield",
					Source:   "cudalsp/hotswap",
					Message:  c.YieldNote,
				})
			}
		}
	}
}

// ---------------------------------------------------------------------------
// 3. Tile IR Analyzer (isa/tileir)
// ---------------------------------------------------------------------------

var tileShape = regexp.MustCompile(`\btile<((?:[0-9]+x)+)`)

func tileIRSyntaxDiagnostics(doc *Document, mod *tileir.Module) []Diagnostic {
	var diags []Diagnostic
	add := func(line int, code, message string) {
		diags = append(diags, Diagnostic{
			Range: lineRange(doc.Text, line), Severity: SeverityError,
			Code: code, Source: "cudalsp/tileir", Message: message,
		})
	}
	for _, op := range mod.AllOperations() {
		if strings.HasPrefix(op.OpCode, "cuda_tile.") && tileir.LookupDoc(op.OpCode) == nil {
			add(op.Line-1, "tileir.unknown_op", fmt.Sprintf("unknown Tile IR operation %q", op.OpCode))
		}
	}
	for i, line := range strings.Split(doc.Text, "\n") {
		code, _, _ := strings.Cut(line, "//")
		for _, m := range tileShape.FindAllStringSubmatch(code, -1) {
			for _, dim := range strings.Split(strings.TrimSuffix(m[1], "x"), "x") {
				n, err := strconv.ParseUint(dim, 10, 64)
				if err != nil || n == 0 || n&(n-1) != 0 {
					add(i, "tileir.shape", fmt.Sprintf("tile dimension %s must be a power of two", dim))
				}
			}
		}
	}
	return diags
}

func analyzeTileIRDoc(doc *Document) {
	mod, err := tileir.ParseString(doc.Text)
	if err != nil {
		line := max(0, extractLineNumber(err.Error(), 1)-1)
		doc.Diagnostics = append(doc.Diagnostics, Diagnostic{
			Range:    Range{Start: Position{Line: line, Character: 0}, End: Position{Line: line, Character: 1}},
			Severity: SeverityError,
			Code:     "tileir.parse",
			Source:   "cudalsp/tileir",
			Message:  err.Error(),
		})
		return
	}
	doc.tileirData = &tileirDocAnalysis{Module: mod}
	doc.Diagnostics = append(doc.Diagnostics, tileIRSyntaxDiagnostics(doc, mod)...)

	hazards, shapeErrs := mod.Verify()
	for _, h := range hazards {
		line := 0
		if h.Op != nil && h.Op.Line > 0 {
			line = h.Op.Line - 1
		}
		doc.Diagnostics = append(doc.Diagnostics, Diagnostic{
			Range:    lineRange(doc.Text, line),
			Severity: SeverityError,
			Code:     "tileir.token." + h.Kind.String(),
			Source:   "cudalsp/tileir",
			Message:  h.String(),
		})
	}
	for _, se := range shapeErrs {
		line := 0
		if se.Op != nil && se.Op.Line > 0 {
			line = se.Op.Line - 1
		}
		doc.Diagnostics = append(doc.Diagnostics, Diagnostic{
			Range:    lineRange(doc.Text, line),
			Severity: SeverityError,
			Code:     "tileir.shape",
			Source:   "cudalsp/tileir",
			Message:  se.String(),
		})
	}

	// Audit for scalar memory fallback hazards and attached compiler remarks.
	for _, fn := range mod.Functions {
		for _, op := range fn.AllOperations() {
			line := max(0, op.Line-1)
			clean := strings.TrimPrefix(strings.ToLower(op.OpCode), "cuda_tile.")
			for _, forbid := range tileir.ForbidScalarMemoryFallbacks {
				forbidClean := strings.TrimPrefix(strings.ToLower(forbid), "cuda_tile.")
				if clean == forbidClean {
					doc.Diagnostics = append(doc.Diagnostics, Diagnostic{
						Range:    lineRange(doc.Text, line),
						Severity: SeverityWarning,
						Code:     "tileir.audit.scalar_fallback",
						Source:   "cudalsp/tileir",
						Message:  fmt.Sprintf("scalar memory fallback opcode %q bypasses TMA bulk view pipeline", op.OpCode),
					})
				}
			}
			for _, r := range op.Remarks {
				sev := SeverityInformation
				if strings.EqualFold(r.Kind, "missed") || strings.EqualFold(r.Kind, "failed") || strings.EqualFold(r.Kind, "warning") {
					sev = SeverityWarning
				}
				msg := r.Remark
				if msg == "" {
					msg = r.Reason
				}
				if msg == "" {
					msg = r.Name
				}
				doc.Diagnostics = append(doc.Diagnostics, Diagnostic{
					Range:    lineRange(doc.Text, line),
					Severity: sev,
					Code:     "tileir.remark",
					Source:   "cudalsp/tileir",
					Message:  fmt.Sprintf("%s: %s", r.Pass, msg),
				})
			}
		}
	}
}

// ---------------------------------------------------------------------------
// 4. PTX Analyzer (isa/ptx/ptxast + isa/ptx + hotswap)
// ---------------------------------------------------------------------------

func analyzePTXDoc(doc *Document, opts EngineOptions) {
	pd := &ptxDocAnalysis{
		Contracts: make(map[string]ptxContractInfo),
	}
	doc.ptxData = pd

	astMod, astErr := ptxast.ParseString(doc.Text)
	if astErr != nil {
		line := max(0, extractLineNumber(astErr.Error(), 1)-1)
		doc.Diagnostics = append(doc.Diagnostics, Diagnostic{
			Range:    lineRange(doc.Text, line),
			Severity: SeverityError,
			Code:     "ptx.parse",
			Source:   "cudalsp/ptx",
			Message:  astErr.Error(),
		})
	} else {
		pd.AST = astMod
	}

	mod, err := ptx.ParseString(doc.Text)
	if err != nil {
		if astErr == nil {
			line := max(0, extractLineNumber(err.Error(), 1)-1)
			doc.Diagnostics = append(doc.Diagnostics, Diagnostic{
				Range:    lineRange(doc.Text, line),
				Severity: SeverityError,
				Code:     "ptx.parse",
				Source:   "cudalsp/ptx",
				Message:  err.Error(),
			})
		}
		return
	}
	pd.Module = mod

	if mod.Target != "" {
		if err := mod.AuditArchitecture(""); err != nil {
			doc.Diagnostics = append(doc.Diagnostics, Diagnostic{
				Range:    Range{Start: Position{}, End: Position{Character: 1}},
				Severity: SeverityWarning,
				Code:     "ptx.arch",
				Source:   "cudalsp/ptx",
				Message:  err.Error(),
			})
		}
	}

	for _, k := range mod.Kernels {
		if !k.Entry || !k.Body {
			continue
		}
		line := max(0, k.StartLine-1)
		contract, err := hotswap.DeriveContract(doc.Text, k.Name)
		if err == nil {
			ci := ptxContractInfo{}
			for _, a := range contract.Alignment {
				ci.Alignments = append(ci.Alignments, fmt.Sprintf("param[%d]:%dB", a.Param, a.Bytes))
			}
			for _, ac := range contract.Access {
				if ac.Read {
					ci.Reads = append(ci.Reads, ac.Param)
				}
				if ac.Write {
					ci.Writes = append(ci.Writes, ac.Param)
				}
			}
			if opts.YieldParam != nil && *opts.YieldParam >= 0 && *opts.YieldParam < len(k.Params) {
				yc, yerr := hotswap.DeriveYield(doc.Text, k.Name, *opts.YieldParam)
				if yerr != nil {
					ci.YieldNote = yerr.Error()
					sev := SeverityWarning
					if errors.Is(yerr, ptx.ErrUnboundedRun) {
						sev = SeverityError
					}
					doc.Diagnostics = append(doc.Diagnostics, Diagnostic{
						Range:    lineRange(doc.Text, line),
						Severity: sev,
						Code:     "hotswap.yield",
						Source:   "cudalsp/hotswap",
						Message:  yerr.Error(),
					})
				} else {
					ci.YieldNote = fmt.Sprintf("yield param[%d]: %d stop points, max_run=%d", yc.Param, yc.StopPoints, yc.MaxRun)
				}
			}
			pd.Contracts[k.Name] = ci
		}

		if baseSig, ok := opts.BaselineSignatures[k.Name]; ok {
			candSig := ptxKernelSignature(k)
			if err := hotswap.CheckABI(baseSig, candSig); err != nil {
				doc.Diagnostics = append(doc.Diagnostics, Diagnostic{
					Range:    lineRange(doc.Text, line),
					Severity: SeverityError,
					Code:     "hotswap.abi",
					Source:   "cudalsp/hotswap",
					Message:  err.Error(),
				})
			}
		}
	}
}

func ptxKernelSignature(k *ptx.Kernel) cuda.Signature {
	sig := cuda.Signature{KernelName: k.Name}
	for _, p := range k.Params {
		sz := p.Size
		if sz <= 0 {
			sz = ptxTypeByteSize(p.Type)
		}
		sig.Params = append(sig.Params, cuda.Param{
			Name: p.Name,
			Type: p.Type,
			Size: sz,
		})
	}
	return sig
}

func ptxTypeByteSize(typ string) int {
	switch typ {
	case "b8", "u8", "s8", "pred":
		return 1
	case "b16", "u16", "s16", "f16", "bf16":
		return 2
	case "b32", "u32", "s32", "f32", "tf32", "f16x2", "bf16x2":
		return 4
	case "b64", "u64", "s64", "f64":
		return 8
	case "b128":
		return 16
	default:
		return 0
	}
}

// ---------------------------------------------------------------------------
// 5. SASS Analyzer (isa/sass)
// ---------------------------------------------------------------------------

var sassComments = regexp.MustCompile(`(?s)//[^\n]*|/\*.*?\*/`)

var reSASSAddr = regexp.MustCompile(`/\*\s*([0-9a-fA-F]+)\s*\*/`)

func analyzeSASSDoc(doc *Document, opts EngineOptions) {
	dis, err := sass.Parse(strings.NewReader(doc.Text))
	if err == nil && !doc.Virtual && len(dis.Functions) == 0 && strings.TrimSpace(sassComments.ReplaceAllString(doc.Text, "")) != "" {
		err = fmt.Errorf("no SASS functions or instructions found")
	}
	if err != nil {
		// Virtual cubin summary fallback comments have no functions; only report
		// parse error on real SASS files.
		if !doc.Virtual {
			line := max(0, extractLineNumber(err.Error(), 1)-1)
			doc.Diagnostics = append(doc.Diagnostics, Diagnostic{
				Range:    lineRange(doc.Text, line),
				Severity: SeverityError,
				Code:     "sass.parse",
				Source:   "cudalsp/sass",
				Message:  err.Error(),
			})
		}
		return
	}

	sd := &sassDocAnalysis{
		Disassembly: dis,
		LineByPC:    make(map[string]map[uint64]int),
		PCByLine:    make(map[int]sassLineRef),
		CFGs:        make(map[string]*sass.CFG),
	}
	doc.sassData = sd

	// Map each instruction PC to its exact 0-based line in doc.Text.
	indexSASSLines(doc.Text, dis, sd)

	sharedLim := sass.SharedLimit{Bytes: 48 * 1024, MaxBlockX: 1024}
	if opts.SharedLimit != nil {
		sharedLim = *opts.SharedLimit
	}
	block := opts.BlockDims
	maxThreads := opts.MaxThreads
	if maxThreads <= 0 {
		maxThreads = 1024
	}

	for _, fn := range dis.Functions {
		if cfg, err := sass.NewCFG(fn); err == nil {
			sd.CFGs[fn.Name] = cfg
		}
		if accesses, err := sass.CheckSharedBounds(fn, sharedLim); err == nil {
			for _, a := range accesses {
				line := sd.lineFor(fn.Name, a.Address)
				switch a.Verdict {
				case sass.SharedOutOfBounds:
					doc.Diagnostics = append(doc.Diagnostics, Diagnostic{
						Range:    lineRange(doc.Text, line),
						Severity: SeverityError,
						Code:     "sass.shared_oob",
						Source:   "cudalsp/sass",
						Message:  a.String(),
					})
				case sass.SharedUnknown:
					doc.Diagnostics = append(doc.Diagnostics, Diagnostic{
						Range:    lineRange(doc.Text, line),
						Severity: SeverityHint,
						Code:     "sass.shared_unknown",
						Source:   "cudalsp/sass",
						Message:  a.String(),
					})
				}
			}
		}
		if issues, err := sass.CheckBarriers(fn, block, maxThreads); err == nil {
			for _, is := range issues {
				line := sd.lineFor(fn.Name, is.Address)
				sev := SeverityHint
				code := "sass.barrier_undecided"
				if is.Proved {
					sev = SeverityError
					code = "sass.barrier_divergent"
				}
				doc.Diagnostics = append(doc.Diagnostics, Diagnostic{
					Range:    lineRange(doc.Text, line),
					Severity: sev,
					Code:     code,
					Source:   "cudalsp/sass",
					Message:  is.String(),
				})
			}
		}
	}
}

func (sd *sassDocAnalysis) lineFor(fnName string, addr uint64) int {
	if m := sd.LineByPC[fnName]; m != nil {
		if line, ok := m[addr]; ok {
			return line
		}
	}
	return 0
}

func indexSASSLines(text string, dis *sass.Disassembly, sd *sassDocAnalysis) {
	lines := strings.Split(text, "\n")
	curFn := ""
	if len(dis.Functions) == 1 {
		curFn = dis.Functions[0].Name
	}
	fnByName := make(map[string]*sass.Function, len(dis.Functions))
	instByFnPC := make(map[string]map[uint64]sass.Instruction, len(dis.Functions))
	for _, fn := range dis.Functions {
		fnByName[fn.Name] = fn
		sd.LineByPC[fn.Name] = make(map[uint64]int, len(fn.Instructions))
		im := make(map[uint64]sass.Instruction, len(fn.Instructions))
		for _, in := range fn.Instructions {
			im[in.Address] = in
		}
		instByFnPC[fn.Name] = im
	}

	for lineIdx, raw := range lines {
		trimmed := strings.TrimSpace(raw)
		if rest, ok := strings.CutPrefix(trimmed, ".text."); ok {
			if name, _, ok := strings.Cut(rest, ":"); ok {
				name = strings.TrimSpace(name)
				if _, exists := fnByName[name]; exists {
					curFn = name
					continue
				}
			}
		}
		if rest, ok := strings.CutPrefix(trimmed, "Function :"); ok {
			name := strings.TrimSpace(rest)
			if _, exists := fnByName[name]; exists {
				curFn = name
				continue
			}
		}
		if curFn == "" {
			continue
		}
		if m := reSASSAddr.FindStringSubmatch(trimmed); len(m) == 2 {
			addr, err := strconv.ParseUint(m[1], 16, 64)
			if err != nil {
				continue
			}
			if _, exists := sd.LineByPC[curFn][addr]; !exists {
				sd.LineByPC[curFn][addr] = lineIdx
				if inst, ok := instByFnPC[curFn][addr]; ok {
					sd.PCByLine[lineIdx] = sassLineRef{Func: fnByName[curFn], Inst: inst}
				}
			}
		}
	}
}

// ---------------------------------------------------------------------------
// 6. cudaprof / advise Projection (strict provenance + obsevidence.Class)
// ---------------------------------------------------------------------------

type projectedAdvice struct {
	Profile *AttachedProfile
	Item    advise.Item
	Line    int // 0-based
	Class   obsevidence.Class
}

func evidenceClassOf(item advise.Item) obsevidence.Class {
	if item.ClassifiedShare != nil {
		cls := item.ClassifiedShare.Record().Class
		if cls == obsevidence.Unread {
			return "unread"
		}
		return cls
	}
	switch item.EvidenceLevel {
	case advise.EvidenceObserved:
		return obsevidence.EvidenceMeasured
	case advise.EvidenceSuspected:
		return obsevidence.Inferred
	case advise.EvidenceUnmeasured:
		return "unread"
	default:
		return "unread"
	}
}

func profileMatchesDoc(p *AttachedProfile, doc *Document, snap *Snapshot) bool {
	if p == nil || doc == nil {
		return false
	}
	if p.Provenance.ArtifactDigest != "" {
		digestOK := strings.EqualFold(p.Provenance.ArtifactDigest, doc.SHA256) ||
			digestsLinked(snap, doc.SHA256, p.Provenance.ArtifactDigest)
		if !digestOK {
			return false
		}
		if p.Provenance.TargetURI != "" && p.Provenance.TargetURI != doc.URI {
			return digestsLinked(snap, doc.SHA256, p.Provenance.ArtifactDigest)
		}
		return true
	}
	return p.Provenance.TargetURI != "" && p.Provenance.TargetURI == doc.URI
}

func itemMatchesDoc(p *AttachedProfile, item advise.Item, doc *Document, snap *Snapshot) bool {
	if profileMatchesDoc(p, doc, snap) {
		return true
	}
	if item.ClassifiedShare != nil {
		id := item.ClassifiedShare.Record().Source.Identity
		if id.ArtifactDigest != "" {
			if strings.EqualFold(id.ArtifactDigest, doc.SHA256) || digestsLinked(snap, doc.SHA256, id.ArtifactDigest) {
				return true
			}
		}
	}
	return false
}

func digestsLinked(snap *Snapshot, digestA, digestB string) bool {
	a := strings.ToLower(digestA)
	b := strings.ToLower(digestB)
	if a == "" || b == "" {
		return false
	}
	if a == b {
		return true
	}
	visited := map[string]bool{a: true}
	queue := []string{a}
	for len(queue) > 0 {
		cur := queue[0]
		queue = queue[1:]
		for _, link := range snap.Links {
			var next string
			if link.FromDigest == cur {
				next = link.ToDigest
			} else if link.ToDigest == cur {
				next = link.FromDigest
			}
			if next == "" || visited[next] {
				continue
			}
			if next == b {
				return true
			}
			visited[next] = true
			queue = append(queue, next)
		}
	}
	return false
}

func projectedAdviceForDoc(doc *Document, snap *Snapshot) []projectedAdvice {
	if doc == nil || snap == nil || len(snap.Profiles) == 0 {
		return nil
	}
	var out []projectedAdvice
	for _, p := range snap.Profiles {
		if p == nil || p.Report == nil {
			continue
		}
		for _, item := range p.Report.Items {
			if !itemMatchesDoc(p, item, doc, snap) {
				continue
			}
			line, ok := resolveAdviceLine(doc, item)
			if !ok {
				continue
			}
			out = append(out, projectedAdvice{
				Profile: p,
				Item:    item,
				Line:    line,
				Class:   evidenceClassOf(item),
			})
		}
	}
	return out
}

func resolveAdviceLine(doc *Document, item advise.Item) (int, bool) {
	loc := item.Location
	switch doc.Language {
	case LangSASS:
		if doc.sassData != nil {
			if loc.PC > 0 {
				if loc.Kernel != "" {
					if m := doc.sassData.LineByPC[loc.Kernel]; m != nil {
						if l, ok := m[loc.PC]; ok {
							return l, true
						}
					}
				}
				for _, m := range doc.sassData.LineByPC {
					if l, ok := m[loc.PC]; ok {
						return l, true
					}
				}
			}
			if loc.Kernel != "" {
				if fn := doc.sassData.Disassembly.Function(loc.Kernel); fn != nil && len(fn.Instructions) > 0 {
					return doc.sassData.lineFor(fn.Name, fn.Instructions[0].Address), true
				}
			}
		}
	case LangPTX:
		if doc.ptxData != nil && doc.ptxData.Module != nil {
			if loc.Kernel != "" {
				if k := doc.ptxData.Module.Kernel(loc.Kernel); k != nil {
					if loc.File != "" && loc.Line > 0 {
						for _, in := range k.Instructions {
							if sameBase(in.Loc.File, loc.File) && in.Loc.Line == loc.Line {
								return max(0, in.Line-1), true
							}
						}
					}
					return max(0, k.StartLine-1), true
				}
			}
		}
	case LangCUDA:
		if loc.File != "" && loc.Line > 0 && sameBase(doc.Path, loc.File) {
			return max(0, loc.Line-1), true
		}
		if doc.cudaData != nil && doc.cudaData.Parsed != nil && loc.Kernel != "" {
			for _, fn := range doc.cudaData.Parsed.Functions {
				if fn.Name == loc.Kernel {
					return max(0, fn.Line-1), true
				}
			}
		}
	case LangGo:
		if loc.File != "" && loc.Line > 0 && sameBase(doc.Path, loc.File) {
			return max(0, loc.Line-1), true
		}
		if doc.goData != nil && loc.Kernel != "" {
			for _, l := range doc.goData.Launches {
				if l.Symbol == loc.Kernel {
					return l.Line, true
				}
			}
		}
	case LangTileIR:
		if doc.tileirData != nil && doc.tileirData.Module != nil && loc.Kernel != "" {
			if fn := doc.tileirData.Module.FindFunction(loc.Kernel); fn != nil {
				return max(0, fn.StartLine-1), true
			}
		}
	}
	if loc.Line > 0 && (loc.File == "" || sameBase(doc.Path, loc.File)) {
		return max(0, loc.Line-1), true
	}
	return 0, true
}

func projectProfileDiagnostics(doc *Document, snap *Snapshot) {
	for _, pa := range projectedAdviceForDoc(doc, snap) {
		sev := SeverityInformation
		switch pa.Item.Severity {
		case advise.SeverityReadFirst:
			sev = SeverityWarning
		case advise.SeverityCost:
			sev = SeverityInformation
		case advise.SeverityContext:
			sev = SeverityHint
		}
		msg := fmt.Sprintf("[%s] %s: %s", pa.Class, pa.Item.Rule, pa.Item.Finding)
		if pa.Item.ActionableRecommendation != "" {
			msg += " — " + pa.Item.ActionableRecommendation
		}
		doc.Diagnostics = append(doc.Diagnostics, Diagnostic{
			Range:    lineRange(doc.Text, pa.Line),
			Severity: sev,
			Code:     pa.Item.Rule,
			Source:   "cudalsp/cudaprof",
			Message:  msg,
			Data: map[string]any{
				"evidence_class": string(pa.Class),
				"evidence_level": string(pa.Item.EvidenceLevel),
				"profile_uri":    pa.Profile.VirtualURI,
			},
		})
	}
}

// ---------------------------------------------------------------------------
// LSP Feature Queries on Snapshot
// ---------------------------------------------------------------------------

// Hover returns markdown hover information at (uri, pos), or nil if none.
func (s *Snapshot) Hover(uri string, pos Position) *Hover {
	doc := s.Document(uri)
	if doc == nil {
		return nil
	}
	var sections []string

	switch doc.Language {
	case LangGo:
		if h := hoverGo(doc, pos, s); h != "" {
			sections = append(sections, h)
		}
	case LangCUDA:
		if h := hoverCUDA(doc, pos, s); h != "" {
			sections = append(sections, h)
		}
	case LangTileIR:
		if h := hoverTileIR(doc, pos); h != "" {
			sections = append(sections, h)
		}
	case LangPTX:
		if h := hoverPTX(doc, pos); h != "" {
			sections = append(sections, h)
		}
	case LangSASS:
		if h := hoverSASS(doc, pos, s); h != "" {
			sections = append(sections, h)
		}
	}

	// Append provenance-bound cudaprof/advise findings on this line.
	for _, pa := range projectedAdviceForDoc(doc, s) {
		if pa.Line != pos.Line {
			continue
		}
		share := "unmeasured"
		if pa.Item.ClassifiedShare != nil {
			rec := pa.Item.ClassifiedShare.Record()
			if rec.Number != nil {
				share = fmt.Sprintf("%.2f%% (%s)", *rec.Number, pa.Class)
			} else {
				share = fmt.Sprintf("unread (%s)", rec.Reason)
			}
		}
		sections = append(sections, fmt.Sprintf(
			"### Profile Advice `%s` `[%s]`\n- **Evidence Level:** `%s`\n- **Share:** %s\n- **Finding:** %s",
			pa.Item.Rule, pa.Class, pa.Item.EvidenceLevel, share, pa.Item.Finding,
		))
	}

	if len(sections) == 0 {
		return nil
	}
	r := lineRange(doc.Text, pos.Line)
	return &Hover{
		Contents: MarkupContent{Kind: "markdown", Value: strings.Join(sections, "\n\n---\n\n")},
		Range:    &r,
	}
}

func hoverGo(doc *Document, pos Position, snap *Snapshot) string {
	if doc.goData == nil {
		return ""
	}
	for _, li := range doc.goData.Launches {
		if li.Line != pos.Line {
			continue
		}
		var b strings.Builder
		fmt.Fprintf(&b, "### CUDA Launch `%s`\n", li.Form)
		if li.Caller != "" {
			fmt.Fprintf(&b, "- **Caller:** `%s`\n", li.Caller)
		}
		if li.Symbol != "" {
			fmt.Fprintf(&b, "- **Kernel Symbol:** `%s`\n", li.Symbol)
		}
		if li.Provenance != "" {
			fmt.Fprintf(&b, "- **Provenance:** `%s`", li.Provenance)
			if li.Digest != "" {
				fmt.Fprintf(&b, " (sha256 `%s`)", shortDigest(li.Digest))
			}
			b.WriteByte('\n')
		} else if li.Reason != "" {
			fmt.Fprintf(&b, "- **Status:** unresolved (%s)\n", li.Reason)
		}
		// Attach provenance-linked PTX contract summary if present.
		for _, link := range snap.Links {
			if link.FromURI == doc.URI && link.FromDigest == doc.SHA256 {
				if ptxDoc := snap.Docs[link.ToURI]; ptxDoc != nil && ptxDoc.SHA256 == link.ToDigest && ptxDoc.ptxData != nil {
					if ci, ok := ptxDoc.ptxData.Contracts[link.Entry]; ok && len(ci.Alignments) > 0 {
						fmt.Fprintf(&b, "- **PTX Alignment Contract:** %s\n", strings.Join(ci.Alignments, ", "))
					}
				}
			}
		}
		return strings.TrimRight(b.String(), "\n")
	}
	return ""
}

func hoverCUDA(doc *Document, pos Position, snap *Snapshot) string {
	if doc.cudaData == nil || doc.cudaData.Parsed == nil {
		return ""
	}
	line1 := pos.Line + 1
	for _, fn := range doc.cudaData.Parsed.Functions {
		if line1 < fn.Line || line1 > fn.EndLine {
			continue
		}
		var b strings.Builder
		fmt.Fprintf(&b, "### CUDA `%s %s`\n", fn.Qualifier, fn.Name)
		if fn.Signature != "" {
			fmt.Fprintf(&b, "\n```cuda\n%s\n```\n", fn.Signature)
		}
		fmt.Fprintf(&b, "- **Lines:** %d–%d\n", fn.Line, fn.EndLine)
		fmt.Fprintf(&b, "- **Frontend:** `%s`\n", doc.cudaData.Parsed.Frontend)
		fmt.Fprintf(&b, "- **Source SHA-256:** `%s`\n", shortDigest(doc.SHA256))
		for _, fact := range doc.cudaData.MatchedFacts {
			if fact.Entry == fn.Name || strings.Contains(fact.Entry, fn.Name) {
				fmt.Fprintf(&b, "- **Budget Census (%s):** block=%d smem=%dB\n", fact.Arch, fact.Block, fact.SharedMem)
				for _, pl := range fact.PTXAS {
					fmt.Fprintf(&b, "  - `%s`\n", pl)
				}
			}
		}
		// Provenance-linked PTX contract info.
		for _, link := range snap.Links {
			if link.FromURI == doc.URI && link.FromDigest == doc.SHA256 {
				if ptxDoc := snap.Docs[link.ToURI]; ptxDoc != nil && ptxDoc.SHA256 == link.ToDigest && ptxDoc.ptxData != nil {
					if ci, ok := ptxDoc.ptxData.Contracts[fn.Name]; ok {
						if len(ci.Alignments) > 0 {
							fmt.Fprintf(&b, "- **Derived Alignment:** %s\n", strings.Join(ci.Alignments, ", "))
						}
						if ci.YieldNote != "" {
							fmt.Fprintf(&b, "- **Yield:** %s\n", ci.YieldNote)
						}
					}
				}
			}
		}
		return strings.TrimRight(b.String(), "\n")
	}
	return ""
}

func hoverTileIR(doc *Document, pos Position) string {
	lineText := lineAt(doc.Text, pos.Line)
	if doc.tileirData != nil && doc.tileirData.Module != nil {
		line1 := pos.Line + 1
		for _, fn := range doc.tileirData.Module.Functions {
			if op := fn.OperationAtLine(line1); op != nil {
				var b strings.Builder
				b.WriteString(tileir.HoverInfo(op.OpCode))
				if op.Type != "" {
					fmt.Fprintf(&b, "\n\n- **Type:** `%s`", op.Type)
				}
				if op.Loc.File != "" {
					fmt.Fprintf(&b, "\n- **Source Loc:** `%s`", op.Loc.String())
				}
				for _, r := range op.Remarks {
					msg := r.Remark
					if msg == "" {
						msg = r.Reason
					}
					fmt.Fprintf(&b, "\n- **Remark (%s):** %s", r.Pass, msg)
				}
				return b.String()
			}
		}
	}
	tok := tokenAt(lineText, pos.Character)
	if tok != "" {
		if d := tileir.LookupDoc(tok); d != nil {
			return tileir.HoverInfo(d.OpCode)
		}
	}
	return ""
}

func hoverPTX(doc *Document, pos Position) string {
	lineText := strings.TrimSpace(lineAt(doc.Text, pos.Line))
	if lineText == "" || strings.HasPrefix(lineText, "//") {
		return ""
	}
	// Check if hovering on a .entry kernel header with derived contract.
	if doc.ptxData != nil && doc.ptxData.Module != nil {
		line1 := pos.Line + 1
		for _, k := range doc.ptxData.Module.Kernels {
			if k.StartLine == line1 {
				var b strings.Builder
				kind := ".func"
				if k.Entry {
					kind = ".entry"
				}
				fmt.Fprintf(&b, "### PTX `%s %s`\n", kind, k.Name)
				fmt.Fprintf(&b, "- **Params:** %d | **Instructions:** %d\n", len(k.Params), len(k.Instructions))
				if ci, ok := doc.ptxData.Contracts[k.Name]; ok {
					if len(ci.Alignments) > 0 {
						fmt.Fprintf(&b, "- **Derived Alignment:** %s\n", strings.Join(ci.Alignments, ", "))
					}
					if len(ci.Reads) > 0 || len(ci.Writes) > 0 {
						fmt.Fprintf(&b, "- **Derived Access:** reads=%v writes=%v\n", ci.Reads, ci.Writes)
					}
					if ci.YieldNote != "" {
						fmt.Fprintf(&b, "- **Yield:** %s\n", ci.YieldNote)
					}
				}
				return strings.TrimRight(b.String(), "\n")
			}
		}
	}

	tok := tokenAt(lineAt(doc.Text, pos.Line), pos.Character)
	if tok != "" {
		if d := ptx.LookupDoc(tok); d != nil {
			h := &ptx.HoverInfo{Opcode: d.Name, Mnemonic: d.Name, Doc: d, MinPTX: d.MinPTX, MinTarget: d.MinTarget}
			return strings.TrimRight(h.Markdown(), "\n")
		}
	}
	if info := ptx.Explain(lineText); info != nil && (info.Doc != nil || len(info.Modifiers) > 0) {
		return strings.TrimRight(info.Markdown(), "\n")
	}
	return ""
}

func hoverSASS(doc *Document, pos Position, snap *Snapshot) string {
	if doc.sassData == nil {
		return ""
	}
	ref, ok := doc.sassData.PCByLine[pos.Line]
	if !ok {
		return ""
	}
	inst := ref.Inst
	var b strings.Builder
	fmt.Fprintf(&b, "### SASS `%s` at `0x%04x`\n", inst.Opcode, inst.Address)
	fmt.Fprintf(&b, "- **Function:** `%s`\n", ref.Func.Name)
	fmt.Fprintf(&b, "- **Role:** `%s`\n", sass.ClassifyRole(inst.Opcode))
	if inst.Predicate != "" {
		fmt.Fprintf(&b, "- **Predicate:** `%s`\n", inst.Predicate)
	}
	if inst.LiveGPR > 0 || inst.LiveUGPR > 0 {
		fmt.Fprintf(&b, "- **Live Pressure:** GPR=%d Pred=%d UGPR=%d UPred=%d\n", inst.LiveGPR, inst.LivePred, inst.LiveUGPR, inst.LiveUPred)
	}
	if inst.SourceFile != "" && inst.SourceLine > 0 {
		fmt.Fprintf(&b, "- **Source LineInfo:** `%s:%d`\n", inst.SourceFile, inst.SourceLine)
	}
	if inst.PTXLine > 0 {
		fmt.Fprintf(&b, "- **PTX Line:** `%d`\n", inst.PTXLine)
	}
	// Static occupancy calculation only when CUBIN resource metadata + arch are known.
	arch := doc.sassData.Disassembly.Target
	if arch == "" {
		arch = snap.Options.TargetArch
	}
	occReported := false
	for _, r := range doc.CubinResources {
		if r.Name == ref.Func.Name && arch != "" {
			threads := snap.Options.BlockDims[0]
			if threads <= 0 {
				threads = 256
			}
			if rep, err := r.Calculate(arch, threads, 0); err == nil && rep.Available {
				fmt.Fprintf(&b, "- **Theoretical Occupancy (%s, %d threads):** %.1f%% (%d/%d warps, limit=%s) `[modeled]`\n",
					rep.Architecture, threads, rep.Occupancy*100, rep.TheoreticalWarps, rep.MaxWarps, rep.LimitingFactor)
				occReported = true
			}
			break
		}
	}
	if !occReported {
		b.WriteString("- **Occupancy:** unmeasured (no compiled cubin resource metadata attached)\n")
	}
	return strings.TrimRight(b.String(), "\n")
}

// Definition resolves Go-to-Definition within a document or across
// provenance-linked layers. Bare symbol names never join separate files.
func (s *Snapshot) Definition(uri string, pos Position) []Location {
	doc := s.Document(uri)
	if doc == nil {
		return nil
	}
	var locs []Location

	switch doc.Language {
	case LangGo:
		if doc.goData != nil {
			for _, li := range doc.goData.Launches {
				if li.Line != pos.Line {
					continue
				}
				// Jump to provenance-linked GPU kernel entry.
				corr := s.Correlate(uri, pos)
				for _, site := range append(append(append(corr.CUDA, corr.TileIR...), corr.PTX...), corr.SASS...) {
					locs = append(locs, Location{URI: site.URI, Range: site.Range})
				}
			}
		}
	case LangCUDA:
		if doc.cudaData != nil && doc.cudaData.Parsed != nil {
			line1 := pos.Line + 1
			// 1. #include "..." -> open workspace document matching include path.
			for _, inc := range doc.cudaData.Parsed.Includes {
				if inc.Line == line1 && !inc.System {
					for _, other := range s.Docs {
						if other.URI != doc.URI && (strings.HasSuffix(filepath.ToSlash(other.Path), filepath.ToSlash(inc.Path)) || sameBase(other.Path, inc.Path)) {
							locs = append(locs, Location{URI: other.URI, Range: Range{}})
						}
					}
				}
			}
			// 2. Device helper call within the same translation unit.
			tok := tokenAt(lineAt(doc.Text, pos.Line), pos.Character)
			if tok != "" {
				for _, fn := range doc.cudaData.Parsed.Functions {
					if fn.Name == tok && fn.Line != line1 {
						locs = append(locs, Location{URI: doc.URI, Range: lineRange(doc.Text, fn.Line-1)})
					}
				}
			}
			// 3. Provenance-linked lowered PTX / SASS virtual doc.
			if len(locs) == 0 {
				corr := s.Correlate(uri, pos)
				for _, site := range append(corr.PTX, corr.SASS...) {
					locs = append(locs, Location{URI: site.URI, Range: site.Range})
				}
			}
		}
	case LangPTX:
		if doc.ptxData != nil && doc.ptxData.Module != nil {
			tok := tokenAt(lineAt(doc.Text, pos.Line), pos.Character)
			if tok != "" {
				// Jump to label or .entry/.func within the same PTX module.
				for _, k := range doc.ptxData.Module.Kernels {
					if k.Name == tok {
						locs = append(locs, Location{URI: doc.URI, Range: lineRange(doc.Text, max(0, k.StartLine-1))})
					}
					for _, lbl := range k.Labels {
						if lbl.Name == tok {
							locs = append(locs, Location{URI: doc.URI, Range: lineRange(doc.Text, max(0, lbl.Line-1))})
						}
					}
				}
			}
			if len(locs) == 0 {
				corr := s.Correlate(uri, pos)
				for _, site := range append(corr.CUDA, corr.SASS...) {
					locs = append(locs, Location{URI: site.URI, Range: site.Range})
				}
			}
		}
	case LangSASS:
		if doc.sassData != nil {
			if ref, ok := doc.sassData.PCByLine[pos.Line]; ok {
				// Branch target PC or label jump within the same SASS function.
				if targetAddr, found := parseSASSBranchTarget(ref.Func, ref.Inst); found {
					if line, ok := doc.sassData.LineByPC[ref.Func.Name][targetAddr]; ok {
						locs = append(locs, Location{URI: doc.URI, Range: lineRange(doc.Text, line)})
					}
				}
			}
			if len(locs) == 0 {
				corr := s.Correlate(uri, pos)
				for _, site := range append(corr.CUDA, corr.PTX...) {
					locs = append(locs, Location{URI: site.URI, Range: site.Range})
				}
			}
		}
	case LangTileIR:
		corr := s.Correlate(uri, pos)
		for _, site := range append(corr.CUDA, corr.SASS...) {
			locs = append(locs, Location{URI: site.URI, Range: site.Range})
		}
	}

	return dedupLocations(locs)
}

var (
	reHexTarget   = regexp.MustCompile(`0x([0-9a-fA-F]+)`)
	reLabelTarget = regexp.MustCompile(`\(\.([A-Za-z0-9_]+)\)`)
)

func parseSASSBranchTarget(fn *sass.Function, inst sass.Instruction) (uint64, bool) {
	base := sass.BaseOpcode(inst.Opcode)
	if base != "BRA" && base != "JMP" && base != "CALL" {
		return 0, false
	}
	if m := reLabelTarget.FindStringSubmatch(inst.Operands); len(m) == 2 {
		lbl := "." + m[1]
		if addr, ok := fn.Labels[lbl]; ok {
			return addr, true
		}
	}
	if m := reHexTarget.FindStringSubmatch(inst.Operands); len(m) == 2 {
		if addr, err := strconv.ParseUint(m[1], 16, 64); err == nil {
			return addr, true
		}
	}
	return 0, false
}

// References returns references to the symbol under pos within doc and across
// provenance-linked documents.
func (s *Snapshot) References(uri string, pos Position, includeDecl bool) []Location {
	doc := s.Document(uri)
	if doc == nil {
		return nil
	}
	tok := identifierAt(lineAt(doc.Text, pos.Line), pos.Character)
	if tok == "" {
		return nil
	}
	var locs []Location
	re := regexp.MustCompile(regexp.QuoteMeta(tok))
	scanDoc := func(d *Document) {
		lines := strings.Split(d.Text, "\n")
		for idx, l := range lines {
			for _, m := range re.FindAllStringIndex(l, -1) {
				if (m[0] > 0 && isIdentifierByte(l[m[0]-1])) || (m[1] < len(l) && isIdentifierByte(l[m[1]])) {
					continue
				}
				if !includeDecl && d.URI == doc.URI && idx == pos.Line && pos.Character >= m[0] && pos.Character < m[1] {
					continue
				}
				locs = append(locs, Location{
					URI: d.URI,
					Range: Range{
						Start: Position{Line: idx, Character: m[0]},
						End:   Position{Line: idx, Character: m[1]},
					},
				})
			}
		}
	}
	scanDoc(doc)
	// Also scan provenance-linked documents (never unlinked documents).
	for _, otherURI := range s.URIs() {
		if otherURI == doc.URI {
			continue
		}
		other := s.Docs[otherURI]
		if digestsLinked(s, doc.SHA256, other.SHA256) {
			scanDoc(other)
		}
	}
	return dedupLocations(locs)
}

// DocumentSymbols returns hierarchical symbols for uri.
func (s *Snapshot) DocumentSymbols(uri string) []DocumentSymbol {
	doc := s.Document(uri)
	if doc == nil {
		return nil
	}
	var out []DocumentSymbol
	switch doc.Language {
	case LangGo:
		if doc.goData != nil {
			for _, fn := range doc.goData.Funcs {
				r := Range{Start: Position{Line: fn.Line}, End: Position{Line: fn.EndLine, Character: len(lineAt(doc.Text, fn.EndLine))}}
				out = append(out, DocumentSymbol{
					Name:           fn.Name,
					Kind:           SymbolKindFunction,
					Range:          r,
					SelectionRange: lineRange(doc.Text, fn.Line),
				})
			}
		}
	case LangCUDA:
		if doc.cudaData != nil && doc.cudaData.Parsed != nil {
			for _, fn := range doc.cudaData.Parsed.Functions {
				start := max(0, fn.Line-1)
				end := max(start, fn.EndLine-1)
				r := Range{Start: Position{Line: start}, End: Position{Line: end, Character: len(lineAt(doc.Text, end))}}
				out = append(out, DocumentSymbol{
					Name:           fn.Name,
					Detail:         fn.Qualifier,
					Kind:           SymbolKindFunction,
					Range:          r,
					SelectionRange: lineRange(doc.Text, start),
				})
			}
		}
	case LangTileIR:
		if doc.tileirData != nil && doc.tileirData.Module != nil {
			for _, fn := range doc.tileirData.Module.Functions {
				start := max(0, fn.StartLine-1)
				end := max(start, fn.EndLine-1)
				detail := "cuda_tile.func"
				if fn.Entry {
					detail = "cuda_tile.entry"
				}
				r := Range{Start: Position{Line: start}, End: Position{Line: end, Character: len(lineAt(doc.Text, end))}}
				out = append(out, DocumentSymbol{
					Name:           fn.Name,
					Detail:         detail,
					Kind:           SymbolKindFunction,
					Range:          r,
					SelectionRange: lineRange(doc.Text, start),
				})
			}
		}
	case LangPTX:
		if doc.ptxData != nil && doc.ptxData.Module != nil {
			for _, k := range doc.ptxData.Module.Kernels {
				start := max(0, k.StartLine-1)
				end := max(start, k.EndLine-1)
				detail := ".func"
				if k.Entry {
					detail = ".entry"
				}
				sym := DocumentSymbol{
					Name:           k.Name,
					Detail:         detail,
					Kind:           SymbolKindFunction,
					Range:          Range{Start: Position{Line: start}, End: Position{Line: end, Character: len(lineAt(doc.Text, end))}},
					SelectionRange: lineRange(doc.Text, start),
				}
				for _, lbl := range k.Labels {
					ll := max(0, lbl.Line-1)
					sym.Children = append(sym.Children, DocumentSymbol{
						Name:           lbl.Name,
						Kind:           SymbolKindKey,
						Range:          lineRange(doc.Text, ll),
						SelectionRange: lineRange(doc.Text, ll),
					})
				}
				out = append(out, sym)
			}
		}
	case LangSASS:
		if doc.sassData != nil && doc.sassData.Disassembly != nil {
			for _, fn := range doc.sassData.Disassembly.Functions {
				startLine := 0
				endLine := 0
				if len(fn.Instructions) > 0 {
					startLine = doc.sassData.lineFor(fn.Name, fn.Instructions[0].Address)
					endLine = doc.sassData.lineFor(fn.Name, fn.Instructions[len(fn.Instructions)-1].Address)
				}
				sym := DocumentSymbol{
					Name:           fn.Name,
					Detail:         fmt.Sprintf("%d instructions", len(fn.Instructions)),
					Kind:           SymbolKindFunction,
					Range:          Range{Start: Position{Line: startLine}, End: Position{Line: endLine, Character: len(lineAt(doc.Text, endLine))}},
					SelectionRange: lineRange(doc.Text, startLine),
				}
				for i, bb := range sass.BasicBlocks(fn) {
					bbStart := doc.sassData.lineFor(fn.Name, bb.Start)
					bbEnd := bbStart
					if len(bb.Instructions) > 0 {
						bbEnd = doc.sassData.lineFor(fn.Name, bb.Instructions[len(bb.Instructions)-1].Address)
					}
					sym.Children = append(sym.Children, DocumentSymbol{
						Name:           fmt.Sprintf("BB%d (0x%04x)", i, bb.Start),
						Detail:         fmt.Sprintf("%d insts", len(bb.Instructions)),
						Kind:           SymbolKindNamespace,
						Range:          Range{Start: Position{Line: bbStart}, End: Position{Line: bbEnd, Character: len(lineAt(doc.Text, bbEnd))}},
						SelectionRange: lineRange(doc.Text, bbStart),
					})
				}
				out = append(out, sym)
			}
		}
	}
	return out
}

// WorkspaceSymbols returns symbols across all documents matching query.
func (s *Snapshot) WorkspaceSymbols(query string) []SymbolInformation {
	q := strings.ToLower(strings.TrimSpace(query))
	var out []SymbolInformation
	for _, uri := range s.URIs() {
		for _, sym := range s.DocumentSymbols(uri) {
			if q == "" || strings.Contains(strings.ToLower(sym.Name), q) {
				out = append(out, SymbolInformation{
					Name:     sym.Name,
					Kind:     sym.Kind,
					Location: Location{URI: uri, Range: sym.SelectionRange},
				})
			}
			for _, child := range sym.Children {
				if q == "" || strings.Contains(strings.ToLower(child.Name), q) {
					out = append(out, SymbolInformation{
						Name:          child.Name,
						Kind:          child.Kind,
						ContainerName: sym.Name,
						Location:      Location{URI: uri, Range: child.SelectionRange},
					})
				}
			}
		}
	}
	return out
}

// InlayHints returns inline contract, resource, and evidence-tagged profile
// hints overlapping r.
func (s *Snapshot) InlayHints(uri string, r Range) []InlayHint {
	doc := s.Document(uri)
	if doc == nil {
		return nil
	}
	inRange := func(line int) bool {
		if r.End.Line == 0 && r.End.Character == 0 && r.Start.Line == 0 && r.Start.Character == 0 {
			return true
		}
		return line >= r.Start.Line && line <= r.End.Line
	}

	var hints []InlayHint
	switch doc.Language {
	case LangPTX:
		if doc.ptxData != nil && doc.ptxData.Module != nil {
			for _, k := range doc.ptxData.Module.Kernels {
				line := max(0, k.StartLine-1)
				if !inRange(line) {
					continue
				}
				if ci, ok := doc.ptxData.Contracts[k.Name]; ok && len(ci.Alignments) > 0 {
					hints = append(hints, InlayHint{
						Position:    Position{Line: line, Character: len(lineAt(doc.Text, line))},
						Label:       "align: " + strings.Join(ci.Alignments, ", "),
						Kind:        InlayHintType,
						PaddingLeft: true,
					})
				}
			}
		}
	case LangCUDA:
		if doc.cudaData != nil && doc.cudaData.Parsed != nil {
			for _, fn := range doc.cudaData.Parsed.Functions {
				line := max(0, fn.Line-1)
				if !inRange(line) {
					continue
				}
				for _, fact := range doc.cudaData.MatchedFacts {
					if fact.Entry == fn.Name {
						hints = append(hints, InlayHint{
							Position:    Position{Line: line, Character: len(lineAt(doc.Text, line))},
							Label:       fmt.Sprintf("budget(%s): block=%d smem=%dB", fact.Arch, fact.Block, fact.SharedMem),
							Kind:        InlayHintType,
							PaddingLeft: true,
						})
					}
				}
			}
		}
	case LangGo:
		if doc.goData != nil {
			for _, li := range doc.goData.Launches {
				if !inRange(li.Line) {
					continue
				}
				label := "kernel: unresolved"
				if li.Symbol != "" && li.Provenance != "" {
					label = fmt.Sprintf("kernel: %s (%s)", li.Symbol, li.Provenance)
				}
				hints = append(hints, InlayHint{
					Position:    Position{Line: li.Line, Character: li.EndColumn},
					Label:       label,
					Kind:        InlayHintParameter,
					PaddingLeft: true,
				})
			}
		}
	}

	for _, pa := range projectedAdviceForDoc(doc, s) {
		if !inRange(pa.Line) {
			continue
		}
		label := fmt.Sprintf("[%s] %s", pa.Class, pa.Item.Rule)
		if pa.Item.ClassifiedShare != nil {
			if rec := pa.Item.ClassifiedShare.Record(); rec.Number != nil {
				label = fmt.Sprintf("[%s %.1f%%] %s", pa.Class, *rec.Number, pa.Item.Rule)
			}
		}
		hints = append(hints, InlayHint{
			Position:    Position{Line: pa.Line, Character: len(lineAt(doc.Text, pa.Line))},
			Label:       label,
			Kind:        InlayHintType,
			PaddingLeft: true,
			Tooltip:     &MarkupContent{Kind: "markdown", Value: pa.Item.Finding},
		})
	}
	return hints
}

// CodeLenses returns actionable code lenses for launch sites and GPU kernels.
func (s *Snapshot) CodeLenses(uri string) []CodeLens {
	doc := s.Document(uri)
	if doc == nil {
		return nil
	}
	var lenses []CodeLens
	addKernelLenses := func(line int, name string) {
		r := lineRange(doc.Text, line)
		lenses = append(lenses,
			CodeLens{
				Range: r,
				Command: &Command{
					Title:     "Correlate Layers",
					Command:   "cudalsp.correlate",
					Arguments: []any{CorrelateParams{URI: uri, Line: line, Column: 0}},
				},
			},
			CodeLens{
				Range: r,
				Command: &Command{
					Title:     "Export Bundle",
					Command:   "cudalsp.exportBundle",
					Arguments: []any{ExportBundleParams{Scope: name, URI: uri}},
				},
			},
		)
	}
	switch doc.Language {
	case LangGo:
		if doc.goData != nil {
			for _, li := range doc.goData.Launches {
				addKernelLenses(li.Line, li.Symbol)
			}
		}
	case LangCUDA:
		if doc.cudaData != nil && doc.cudaData.Parsed != nil {
			for _, fn := range doc.cudaData.Parsed.Functions {
				if fn.Entry {
					addKernelLenses(max(0, fn.Line-1), fn.Name)
				}
			}
		}
	case LangTileIR:
		if doc.tileirData != nil && doc.tileirData.Module != nil {
			for _, fn := range doc.tileirData.Module.Functions {
				addKernelLenses(max(0, fn.StartLine-1), fn.Name)
			}
		}
	case LangPTX:
		if doc.ptxData != nil && doc.ptxData.Module != nil {
			for _, k := range doc.ptxData.Module.Kernels {
				if k.Entry {
					addKernelLenses(max(0, k.StartLine-1), k.Name)
				}
			}
		}
	case LangSASS:
		if doc.sassData != nil && doc.sassData.Disassembly != nil {
			for _, fn := range doc.sassData.Disassembly.Functions {
				line := 0
				if len(fn.Instructions) > 0 {
					line = doc.sassData.lineFor(fn.Name, fn.Instructions[0].Address)
				}
				addKernelLenses(line, fn.Name)
			}
		}
	}
	return lenses
}

// Completion returns language-aware ISA, opcode, register, and keyword items.
func (s *Snapshot) Completion(uri string, pos Position) *CompletionList {
	doc := s.Document(uri)
	if doc == nil {
		return &CompletionList{}
	}
	prefix := strings.ToLower(prefixAt(lineAt(doc.Text, pos.Line), pos.Character))
	var items []CompletionItem

	switch doc.Language {
	case LangPTX:
		for _, d := range ptx.AllDocs() {
			if prefix != "" && !strings.Contains(strings.ToLower(d.Name), prefix) {
				continue
			}
			kind := CompletionKeyword
			switch d.Kind {
			case ptx.DocKindInstruction:
				kind = CompletionOperator
			case ptx.DocKindRegister:
				kind = CompletionVariable
			}
			items = append(items, CompletionItem{
				Label:         d.Name,
				Kind:          kind,
				Detail:        string(d.Kind),
				Documentation: &MarkupContent{Kind: "markdown", Value: d.Summary},
			})
			if len(items) >= 64 {
				break
			}
		}
	case LangTileIR:
		tileOps := []string{
			"cuda_tile.make_tensor_view", "cuda_tile.make_partition_view",
			"cuda_tile.load_view_tko", "cuda_tile.store_view_tko",
			"cuda_tile.load_ptr_tko", "cuda_tile.atomic_cas_tko",
			"cuda_tile.atomic_rmw_tko", "cuda_tile.mmaf", "cuda_tile.mmai",
			"cuda_tile.addf", "cuda_tile.mulf", "cuda_tile.fma",
			"cuda_tile.reshape", "cuda_tile.permute", "cuda_tile.broadcast",
			"cuda_tile.reduce", "cuda_tile.scan", "cuda_tile.select",
			"cuda_tile.cmpf", "cuda_tile.cmpi", "cuda_tile.constant",
			"cuda_tile.make_token", "cuda_tile.join_tokens",
			"cuda_tile.for", "cuda_tile.if", "cuda_tile.return",
			"cuda_tile.get_tile_block_id", "cuda_tile.iota",
		}
		for _, op := range tileOps {
			if prefix != "" && !strings.Contains(strings.ToLower(op), prefix) {
				continue
			}
			detail := "Tile IR op"
			docText := ""
			if d := tileir.LookupDoc(op); d != nil {
				detail = d.Category.String()
				docText = d.Summary
			}
			items = append(items, CompletionItem{
				Label:         op,
				Kind:          CompletionFunction,
				Detail:        detail,
				Documentation: &MarkupContent{Kind: "markdown", Value: docText},
			})
		}
	case LangCUDA:
		cudaKeywords := []struct{ label, detail string }{
			{"__global__", "CUDA kernel entry qualifier"},
			{"__device__", "CUDA device function qualifier"},
			{"__host__", "CUDA host function qualifier"},
			{"__shared__", "CTA shared memory qualifier"},
			{"__constant__", "Constant memory qualifier"},
			{"__syncthreads()", "Whole-CTA execution barrier"},
			{"__syncwarp()", "Warp-level barrier"},
			{"threadIdx.x", "Thread X index within CTA"},
			{"blockIdx.x", "Block X index within grid"},
			{"blockDim.x", "Threads per CTA along X"},
			{"gridDim.x", "CTAs per grid along X"},
		}
		for _, kw := range cudaKeywords {
			if prefix != "" && !strings.Contains(strings.ToLower(kw.label), prefix) {
				continue
			}
			items = append(items, CompletionItem{
				Label:  kw.label,
				Kind:   CompletionKeyword,
				Detail: kw.detail,
			})
		}
	case LangSASS:
		sassOps := []string{"FFMA", "FADD", "FMUL", "IADD3", "IMAD", "LDG", "STG", "LDS", "STS", "BAR.SYNC", "BRA", "ISETP", "S2R", "MOV", "EXIT"}
		for _, op := range sassOps {
			if prefix != "" && !strings.Contains(strings.ToLower(op), prefix) {
				continue
			}
			items = append(items, CompletionItem{
				Label:  op,
				Kind:   CompletionOperator,
				Detail: string(sass.ClassifyRole(op)),
			})
		}
	}

	return &CompletionList{Items: items}
}

// Format formats PTX (via ptxast.Print) and Tile IR (via tileir.Module.String).
func (s *Snapshot) Format(uri string) ([]TextEdit, error) {
	doc := s.Document(uri)
	if doc == nil {
		return nil, fmt.Errorf("cudalsp: document not open: %s", uri)
	}
	var formatted string
	switch doc.Language {
	case LangPTX:
		m, err := ptxast.ParseString(doc.Text)
		if err != nil {
			return nil, fmt.Errorf("cudalsp: format ptx: %w", err)
		}
		var b bytes.Buffer
		if err := ptxast.Print(&b, m); err != nil {
			return nil, fmt.Errorf("cudalsp: print ptx: %w", err)
		}
		formatted = b.String()
	case LangTileIR:
		m, err := tileir.ParseString(doc.Text)
		if err != nil {
			return nil, fmt.Errorf("cudalsp: format tileir: %w", err)
		}
		if diags := tileIRSyntaxDiagnostics(doc, m); len(diags) != 0 {
			return nil, fmt.Errorf("cudalsp: format tileir: %s", diags[0].Message)
		}
		formatted = m.String()
		check, err := tileir.ParseString(formatted)
		if err != nil || len(check.Functions) != len(m.Functions) {
			return nil, fmt.Errorf("cudalsp: format tileir: formatted functions do not round-trip")
		}
	default:
		return nil, nil
	}
	if formatted == doc.Text {
		return nil, nil
	}
	return []TextEdit{{
		Range:   fullDocumentRange(doc.Text),
		NewText: formatted,
	}}, nil
}

type semanticTok struct {
	line, start, length int
	typ, mod            uint32
}

// SemanticTokens computes LSP relative-encoded semantic tokens for uri.
func (s *Snapshot) SemanticTokens(uri string) *SemanticTokens {
	doc := s.Document(uri)
	if doc == nil {
		return &SemanticTokens{Data: []uint32{}}
	}
	var toks []semanticTok
	lines := strings.Split(doc.Text, "\n")

	for lineIdx, line := range lines {
		if idx := strings.Index(line, "//"); idx >= 0 {
			toks = append(toks, semanticTok{lineIdx, idx, len(line) - idx, tokComment, 0})
			line = line[:idx]
		}
		switch doc.Language {
		case LangPTX:
			scanRegexTokens(lineIdx, line, rePTXDirective, tokKeyword, 0, &toks)
			scanRegexTokens(lineIdx, line, rePTXReg, tokRegister, 0, &toks)
		case LangTileIR:
			scanRegexTokens(lineIdx, line, reTileOp, tokFunction, 0, &toks)
			scanRegexTokens(lineIdx, line, reTileSSA, tokVariable, 0, &toks)
			scanRegexTokens(lineIdx, line, reTileType, tokType, 0, &toks)
		case LangSASS:
			scanRegexTokens(lineIdx, line, reSASSAddr, tokNumber, 0, &toks)
			scanRegexTokens(lineIdx, line, reSASSPred, tokOperator, 0, &toks)
			scanRegexTokens(lineIdx, line, reSASSReg, tokRegister, 0, &toks)
		case LangCUDA:
			scanRegexTokens(lineIdx, line, reCUDAQual, tokKeyword, 0, &toks)
			scanRegexTokens(lineIdx, line, reCUDAPreproc, tokMacro, 0, &toks)
		case LangGo:
			scanRegexTokens(lineIdx, line, reGoKeyword, tokKeyword, 0, &toks)
		}
	}

	sort.SliceStable(toks, func(i, j int) bool {
		if toks[i].line != toks[j].line {
			return toks[i].line < toks[j].line
		}
		if toks[i].start != toks[j].start {
			return toks[i].start < toks[j].start
		}
		return toks[i].length > toks[j].length
	})

	data := make([]uint32, 0, len(toks)*5)
	prevLine, prevStart, prevEnd := 0, 0, 0
	for _, t := range toks {
		if t.length <= 0 {
			continue
		}
		if t.line == prevLine && t.start < prevEnd {
			continue // drop overlapping tokens
		}
		deltaLine := t.line - prevLine
		deltaStart := t.start
		if deltaLine == 0 {
			deltaStart = t.start - prevStart
		}
		data = append(data, uint32(deltaLine), uint32(deltaStart), uint32(t.length), t.typ, t.mod)
		prevLine = t.line
		prevStart = t.start
		prevEnd = t.start + t.length
	}
	return &SemanticTokens{
		ResultID: fmt.Sprintf("%d", s.Rev),
		Data:     data,
	}
}

var (
	rePTXDirective = regexp.MustCompile(`\.[a-zA-Z_][a-zA-Z0-9_]*`)
	rePTXReg       = regexp.MustCompile(`%[a-zA-Z_][a-zA-Z0-9_.]*`)
	reTileOp       = regexp.MustCompile(`cuda_tile\.[a-zA-Z0-9_]+`)
	reTileSSA      = regexp.MustCompile(`%[a-zA-Z0-9_]+`)
	reTileType     = regexp.MustCompile(`!cuda_tile\.[a-zA-Z0-9_<>]+`)
	reSASSPred     = regexp.MustCompile(`@!?P[0-9T]`)
	reSASSReg      = regexp.MustCompile(`\bU?(?:R[0-9]+|RZ|URZ)\b`)
	reCUDAQual     = regexp.MustCompile(`\b(?:__global__|__device__|__host__|__shared__|__constant__|extern)\b`)
	reCUDAPreproc  = regexp.MustCompile(`#\s*[a-zA-Z_]+`)
	reGoKeyword    = regexp.MustCompile(`\b(?:package|import|func|type|struct|return|if|for|var|const)\b`)
)

func scanRegexTokens(lineIdx int, line string, re *regexp.Regexp, typ, mod uint32, out *[]semanticTok) {
	for _, m := range re.FindAllStringIndex(line, -1) {
		*out = append(*out, semanticTok{lineIdx, m[0], m[1] - m[0], typ, mod})
	}
}

// CodeActions returns quick fixes and inspection actions for uri and range r.
func (s *Snapshot) CodeActions(uri string, r Range) []CodeAction {
	doc := s.Document(uri)
	if doc == nil {
		return nil
	}
	var actions []CodeAction
	if doc.Language == LangPTX || doc.Language == LangTileIR {
		if edits, err := s.Format(uri); err == nil && len(edits) > 0 {
			actions = append(actions, CodeAction{
				Title: fmt.Sprintf("Format %s document", doc.Language),
				Kind:  "source.formatDocument",
				Edit:  &WorkspaceEdit{Changes: map[string][]TextEdit{uri: edits}},
			})
		}
	}
	actions = append(actions,
		CodeAction{
			Title: "Correlate across GPU layers",
			Kind:  "refactor.inspect",
			Command: &Command{
				Title:     "Correlate Layers",
				Command:   "cudalsp.correlate",
				Arguments: []any{CorrelateParams{URI: uri, Line: r.Start.Line, Column: r.Start.Character}},
			},
		},
		CodeAction{
			Title: "Export kernel bundle",
			Kind:  "source.exportBundle",
			Command: &Command{
				Title:     "Export Bundle",
				Command:   "cudalsp.exportBundle",
				Arguments: []any{ExportBundleParams{URI: uri}},
			},
		},
	)
	return actions
}

// PrepareCallHierarchy resolves a CallHierarchyItem at (uri, pos).
func (s *Snapshot) PrepareCallHierarchy(uri string, pos Position) []CallHierarchyItem {
	doc := s.Document(uri)
	if doc == nil {
		return nil
	}
	for _, sym := range s.DocumentSymbols(uri) {
		if pos.Line >= sym.Range.Start.Line && pos.Line <= sym.Range.End.Line {
			return []CallHierarchyItem{{
				Name:           sym.Name,
				Kind:           sym.Kind,
				Detail:         string(doc.Language),
				URI:            uri,
				Range:          sym.Range,
				SelectionRange: sym.SelectionRange,
			}}
		}
	}
	return nil
}

// OutgoingCalls returns provenance-verified outgoing calls from item (including
// Go host function -> GPU kernel entries and device-to-device calls).
func (s *Snapshot) OutgoingCalls(item CallHierarchyItem) []CallHierarchyOutgoingCall {
	doc := s.Document(item.URI)
	if doc == nil {
		return nil
	}
	var out []CallHierarchyOutgoingCall

	switch doc.Language {
	case LangGo:
		if doc.goData != nil {
			for _, li := range doc.goData.Launches {
				if li.Line < item.Range.Start.Line || li.Line > item.Range.End.Line {
					continue
				}
				corr := s.Correlate(doc.URI, Position{Line: li.Line, Character: li.Column})
				for _, site := range append(append(append(corr.CUDA, corr.TileIR...), corr.PTX...), corr.SASS...) {
					out = append(out, CallHierarchyOutgoingCall{
						To: CallHierarchyItem{
							Name:           site.Symbol,
							Kind:           SymbolKindFunction,
							Detail:         site.Layer,
							URI:            site.URI,
							Range:          site.Range,
							SelectionRange: site.Range,
						},
						FromRanges: []Range{{
							Start: Position{Line: li.Line, Character: li.Column},
							End:   Position{Line: li.Line, Character: li.EndColumn},
						}},
					})
				}
			}
		}
	case LangCUDA:
		if doc.cudaData != nil && doc.cudaData.Parsed != nil {
			for _, fn := range doc.cudaData.Parsed.Functions {
				if fn.Name != item.Name {
					continue
				}
				for _, c := range fn.Calls {
					for _, target := range doc.cudaData.Parsed.Functions {
						if target.Name == c.Callee {
							r := lineRange(doc.Text, max(0, target.Line-1))
							out = append(out, CallHierarchyOutgoingCall{
								To: CallHierarchyItem{
									Name:           target.Name,
									Kind:           SymbolKindFunction,
									Detail:         "cuda",
									URI:            doc.URI,
									Range:          r,
									SelectionRange: r,
								},
								FromRanges: []Range{lineRange(doc.Text, max(0, c.Line-1))},
							})
						}
					}
				}
			}
		}
	case LangPTX:
		if doc.ptxData != nil && doc.ptxData.Module != nil {
			if k := doc.ptxData.Module.Kernel(item.Name); k != nil {
				for _, ins := range k.Instructions {
					if ins.Mnemonic != "call" {
						continue
					}
					for _, target := range doc.ptxData.Module.Kernels {
						if target.Name != k.Name && strings.Contains(ins.Operands, target.Name) {
							r := lineRange(doc.Text, max(0, target.StartLine-1))
							out = append(out, CallHierarchyOutgoingCall{
								To: CallHierarchyItem{
									Name:           target.Name,
									Kind:           SymbolKindFunction,
									Detail:         "ptx",
									URI:            doc.URI,
									Range:          r,
									SelectionRange: r,
								},
								FromRanges: []Range{lineRange(doc.Text, max(0, ins.Line-1))},
							})
						}
					}
				}
			}
		}
	}
	return out
}

// IncomingCalls returns provenance-verified callers of item (such as Go launch
// sites invoking a GPU kernel, or CUDA/PTX callers of a device function).
func (s *Snapshot) IncomingCalls(item CallHierarchyItem) []CallHierarchyIncomingCall {
	var out []CallHierarchyIncomingCall
	for _, uri := range s.URIs() {
		for _, sym := range s.DocumentSymbols(uri) {
			caller := CallHierarchyItem{
				Name:           sym.Name,
				Kind:           sym.Kind,
				Detail:         string(s.Docs[uri].Language),
				URI:            uri,
				Range:          sym.Range,
				SelectionRange: sym.SelectionRange,
			}
			for _, call := range s.OutgoingCalls(caller) {
				if call.To.URI == item.URI && call.To.Name == item.Name {
					out = append(out, CallHierarchyIncomingCall{
						From:       caller,
						FromRanges: call.FromRanges,
					})
				}
			}
		}
	}
	return out
}

// ---------------------------------------------------------------------------
// Text & Range Helpers
// ---------------------------------------------------------------------------

func lineAt(text string, line int) string {
	if line < 0 {
		return ""
	}
	lines := strings.Split(text, "\n")
	if line >= len(lines) {
		return ""
	}
	return strings.TrimSuffix(lines[line], "\r")
}

func lineRange(text string, line int) Range {
	if line < 0 {
		line = 0
	}
	l := lineAt(text, line)
	end := len(l)
	if end == 0 {
		end = 1
	}
	return Range{
		Start: Position{Line: line, Character: 0},
		End:   Position{Line: line, Character: end},
	}
}

func fullDocumentRange(text string) Range {
	lines := strings.Split(text, "\n")
	lastLine := max(0, len(lines)-1)
	return Range{
		Start: Position{Line: 0, Character: 0},
		End:   Position{Line: lastLine, Character: len(lines[lastLine])},
	}
}

func isIdentifierByte(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9') ||
		b == '_' || b == '.' || b == '%' || b == '$'
}

func tokenAt(line string, col int) string {
	return strings.Trim(identifierAt(line, col), ".")
}

func identifierAt(line string, col int) string {
	if len(line) == 0 {
		return ""
	}
	if col < 0 {
		col = 0
	}
	if col >= len(line) {
		col = len(line) - 1
	}
	if !isIdentifierByte(line[col]) && col > 0 && isIdentifierByte(line[col-1]) {
		col--
	}
	if !isIdentifierByte(line[col]) {
		return ""
	}
	start := col
	for start > 0 && isIdentifierByte(line[start-1]) {
		start--
	}
	end := col + 1
	for end < len(line) && isIdentifierByte(line[end]) {
		end++
	}
	return line[start:end]
}

func prefixAt(line string, col int) string {
	if col <= 0 || len(line) == 0 {
		return ""
	}
	if col > len(line) {
		col = len(line)
	}
	start := col
	for start > 0 {
		b := line[start-1]
		if (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9') ||
			b == '_' || b == '.' || b == '%' {
			start--
		} else {
			break
		}
	}
	return line[start:col]
}

var reLineNum = regexp.MustCompile(`line\s+(\d+)`)

func extractLineNumber(msg string, fallback int) int {
	if m := reLineNum.FindStringSubmatch(msg); len(m) == 2 {
		if n, err := strconv.Atoi(m[1]); err == nil && n > 0 {
			return n
		}
	}
	return fallback
}

func shortDigest(d string) string {
	if len(d) > 12 {
		return d[:12]
	}
	return d
}

func sameBase(a, b string) bool {
	if a == "" || b == "" {
		return false
	}
	return filepath.Base(filepath.ToSlash(a)) == filepath.Base(filepath.ToSlash(b))
}

func dedupLocations(in []Location) []Location {
	seen := make(map[Location]bool, len(in))
	out := make([]Location, 0, len(in))
	for _, loc := range in {
		if !seen[loc] {
			seen[loc] = true
			out = append(out, loc)
		}
	}
	return out
}
