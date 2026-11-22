package main

import (
	"bytes"
	"errors"
	"fmt"
	"go/parser"
	"go/scanner"
	"go/token"
	"path"
	"regexp"
	"slices"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/compile/cudakorrect"
	"github.com/tmc/lib/nvidia/x/compile/cudalsp"
	"github.com/tmc/lib/nvidia/x/host/txtar"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/obs/cudacallgraph"
	"github.com/tmc/lib/treesitter/astedit"
)

var (
	reIncludeDirective = regexp.MustCompile(`^\s*#\s*include\s*([<"])([^>"\n]+)[>"]`)
	reCallExpr         = regexp.MustCompile(`\b([A-Za-z_][A-Za-z_0-9]*)\s*(?:<<<[^>]*>>>)?\s*\(`)
)

// tsCUDAFrontend implements [cudalsp.CUDAFrontend] backed by [astedit.Editor],
// falling back gracefully to cudacallgraph scanning when libtree-sitter or the
// requested grammar is not installed.
type tsCUDAFrontend struct {
	editor *astedit.Editor
}

func newTSCUDAFrontend(ed *astedit.Editor) *tsCUDAFrontend {
	if ed == nil {
		ed = astedit.New(nil)
	}
	return &tsCUDAFrontend{editor: ed}
}

func (f *tsCUDAFrontend) ParseCUDA(uri string, src []byte) (*cudalsp.CUDAAnalysis, error) {
	p := cudalsp.PathFromURI(uri)
	lang := astLangForPath(p, "")
	if lang == "" || lang == "go" {
		lang = "cuda"
	}

	nodes, err := f.editor.Outline(lang, src)
	if err != nil {
		if errors.Is(err, astedit.ErrUnavailable) || errors.Is(err, astedit.ErrUnsupportedLanguage) {
			return fallbackParseCUDA(uri, src), nil
		}
		return nil, err
	}

	out := &cudalsp.CUDAAnalysis{
		Frontend: "treesitter/" + lang,
		Includes: scanCUDAIncludes(src),
	}

	// Collect syntax errors via a zero-edit parse.
	if res, perr := f.editor.Apply(lang, src, nil, astedit.ApplyOptions{SyntaxGate: astedit.GateOff}); perr == nil {
		for _, se := range res.SyntaxErrors {
			msg := se.Kind
			if se.Snippet != "" {
				msg += ": " + se.Snippet
			}
			out.Errors = append(out.Errors, cudalsp.CUDASyntaxError{
				Line:    se.StartLine,
				Column:  se.StartCol,
				Message: msg,
			})
		}
	}

	defined := make(map[string]bool)
	for _, n := range nodes {
		if (n.Kind == "function_definition" || n.Kind == "template_declaration") && n.Name != "" {
			defined[n.Name] = true
		}
	}

	for _, n := range nodes {
		if n.Kind != "function_definition" && n.Kind != "template_declaration" {
			continue
		}
		if n.Name == "" || n.StartByte < 0 || n.EndByte > len(src) || n.EndByte < n.StartByte {
			continue
		}
		text := string(src[n.StartByte:n.EndByte])
		header := cudaHeader(text)
		qual := "host"
		entry := false
		switch {
		case strings.Contains(header, "__global__"):
			qual = "__global__"
			entry = true
		case strings.Contains(header, "__device__"):
			qual = "__device__"
		case strings.Contains(header, "__host__"):
			qual = "__host__"
		}
		fn := cudalsp.CUDAFunction{
			Name:      n.Name,
			Entry:     entry,
			Qualifier: qual,
			Signature: header,
			Line:      n.StartLine,
			EndLine:   n.EndLine,
			Body:      text,
			Calls:     scanCUDACalls(n.Name, n.StartLine, text, defined),
		}
		out.Functions = append(out.Functions, fn)
	}
	return out, nil
}

func fallbackParseCUDA(uri string, src []byte) *cudalsp.CUDAAnalysis {
	out := &cudalsp.CUDAAnalysis{
		Frontend: "cudacallgraph-fallback",
		Includes: scanCUDAIncludes(src),
	}
	if errLine, msg := checkBalancedBraces(src); errLine > 0 {
		out.Errors = append(out.Errors, cudalsp.CUDASyntaxError{
			Line:    errLine,
			Column:  1,
			Message: msg,
		})
	}

	name := cudalsp.PathFromURI(uri)
	if !strings.HasSuffix(strings.ToLower(name), ".cu") && !strings.HasSuffix(strings.ToLower(name), ".cuh") {
		name += ".cu"
	}
	g, err := cudacallgraph.Read(name, bytes.NewReader(src))
	if err != nil {
		if !strings.Contains(err.Error(), "no recognized CUDA functions") {
			out.Errors = append(out.Errors, cudalsp.CUDASyntaxError{
				Line:    1,
				Column:  1,
				Message: err.Error(),
			})
		}
		return out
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
		startLine := max(1, k.Pos.Line)
		endLine := max(startLine, startLine+strings.Count(body, "\n"))
		out.Functions = append(out.Functions, cudalsp.CUDAFunction{
			Name:      k.Name,
			Entry:     k.Entry,
			Qualifier: qual,
			Signature: cudaHeader(body),
			Line:      startLine,
			EndLine:   endLine,
			Body:      body,
			Calls:     scanCUDACalls(k.Name, startLine, body, defined),
		})
	}
	return out
}

func scanCUDAIncludes(src []byte) []cudalsp.CUDAInclude {
	var out []cudalsp.CUDAInclude
	lines := strings.Split(string(src), "\n")
	for i, line := range lines {
		if m := reIncludeDirective.FindStringSubmatch(line); len(m) == 3 {
			out = append(out, cudalsp.CUDAInclude{
				Path:   m[2],
				System: m[1] == "<",
				Line:   i + 1,
			})
		}
	}
	return out
}

func scanCUDACalls(self string, startLine int, body string, defined map[string]bool) []cudalsp.CUDACall {
	var calls []cudalsp.CUDACall
	lines := strings.Split(body, "\n")
	for idx, l := range lines {
		if idx == 0 {
			continue
		}
		for _, m := range reCallExpr.FindAllStringSubmatchIndex(l, -1) {
			callee := l[m[2]:m[3]]
			if callee != self && defined[callee] {
				calls = append(calls, cudalsp.CUDACall{
					Callee: callee,
					Line:   startLine + idx,
					Column: m[2] + 1,
				})
			}
		}
	}
	return calls
}

func cudaHeader(source string) string {
	header, _, _ := strings.Cut(source, "{")
	return strings.TrimSpace(header)
}

// astHelper combines treesitter/astedit with cudalsp symbol fallbacks so tools
// work natively when grammars are installed and degrade cleanly otherwise.
type astHelper struct {
	editor *astedit.Editor
}

func newASTHelper(ed *astedit.Editor) *astHelper {
	if ed == nil {
		ed = astedit.New(nil)
	}
	return &astHelper{editor: ed}
}

func astLangForPath(p, vfsLang string) string {
	switch strings.ToLower(strings.TrimSpace(vfsLang)) {
	case "c":
		return "c"
	case "cpp", "c++":
		return "cpp"
	case "cuda":
		return "cuda"
	case "go":
		return "go"
	}
	switch strings.ToLower(path.Ext(p)) {
	case ".c", ".h":
		return "c"
	case ".cc", ".cpp", ".cxx", ".hpp", ".hxx", ".hh":
		return "cpp"
	case ".cu", ".cuh":
		return "cuda"
	case ".go":
		return "go"
	default:
		return ""
	}
}

// Outline returns structural AST nodes for path using treesitter/astedit when
// available, or cudalsp DocumentSymbols for PTX, TileIR, SASS, and fallback.
func (a *astHelper) Outline(p, vfsLang string, src []byte, snap *cudalsp.Snapshot) ([]astedit.NodeSummary, string, error) {
	if tsLang := astLangForPath(p, vfsLang); tsLang != "" {
		nodes, err := a.editor.Outline(tsLang, src)
		if err == nil {
			return nodes, "treesitter/" + tsLang, nil
		}
		if !errors.Is(err, astedit.ErrUnavailable) && !errors.Is(err, astedit.ErrUnsupportedLanguage) {
			return nil, "", err
		}
	}
	nodes := fallbackOutlineFromLSP(p, src, snap)
	return nodes, "cudalsp/symbols", nil
}

// QueryOutline runs a bounded tree-sitter S-expression query over src.
func (a *astHelper) QueryOutline(p, vfsLang string, src []byte, query string, maxMatches int) ([]astedit.QueryMatch, string, error) {
	tsLang := astLangForPath(p, vfsLang)
	if tsLang == "" {
		return nil, "", fmt.Errorf("treesitter query unsupported for %q: %w", p, astedit.ErrUnsupportedLanguage)
	}
	matches, err := a.editor.QueryOutline(tsLang, src, query, maxMatches)
	if err != nil {
		return nil, "", err
	}
	return matches, "treesitter/" + tsLang, nil
}

// ReadSymbol extracts a symbol's whole declaration or body from src.
func (a *astHelper) ReadSymbol(p, vfsLang string, src []byte, symbol, part string, snap *cudalsp.Snapshot) (astedit.SymbolSlice, string, error) {
	normPart := strings.ToLower(strings.TrimSpace(part))
	if normPart == "" {
		normPart = "whole"
	}
	if normPart != "whole" && normPart != "body" {
		return astedit.SymbolSlice{}, "", fmt.Errorf("invalid symbol part %q (want whole or body)", part)
	}
	if strings.TrimSpace(symbol) == "" {
		return astedit.SymbolSlice{}, "", errors.New("empty symbol name")
	}

	if tsLang := astLangForPath(p, vfsLang); tsLang != "" {
		sl, err := a.editor.ReadSymbol(tsLang, src, symbol, normPart)
		if err == nil {
			return sl, "treesitter/" + tsLang, nil
		}
		if !errors.Is(err, astedit.ErrUnavailable) && !errors.Is(err, astedit.ErrUnsupportedLanguage) {
			return astedit.SymbolSlice{}, "", err
		}
	}

	sl, err := fallbackReadSymbol(p, src, symbol, normPart, snap)
	if err != nil {
		return astedit.SymbolSlice{}, "", err
	}
	return sl, "cudalsp/symbols", nil
}

// ApplyEdits applies structural or line-anchored edits using treesitter/astedit
// when available, falling back cleanly for languages without an installed grammar.
func (a *astHelper) ApplyEdits(p, vfsLang string, src []byte, edits []astedit.Edit, opts astedit.ApplyOptions, snap *cudalsp.Snapshot) (astedit.ApplyResult, string, error) {
	if len(edits) == 0 {
		return astedit.ApplyResult{}, "", errors.New("edits must not be empty")
	}
	if tsLang := astLangForPath(p, vfsLang); tsLang != "" {
		res, err := a.editor.Apply(tsLang, src, edits, opts)
		if err == nil || (!errors.Is(err, astedit.ErrUnavailable) && !errors.Is(err, astedit.ErrUnsupportedLanguage)) {
			return res, "treesitter/" + tsLang, err
		}
	}
	res, err := a.applyEditsFallback(p, vfsLang, src, edits, opts, snap)
	return res, "fallback", err
}

// CheckSyntax implements [txtar.CheckFunc] for VFS syntax gating.
func (a *astHelper) CheckSyntax(p, vfsLang string, _ []byte, newSrc []byte) (txtar.CheckReport, error) {
	if tsLang := astLangForPath(p, vfsLang); tsLang != "" {
		res, err := a.editor.Apply(tsLang, newSrc, nil, astedit.ApplyOptions{SyntaxGate: astedit.GateOff})
		if err == nil {
			var rep txtar.CheckReport
			for _, se := range res.SyntaxErrors {
				msg := se.Kind
				if se.Snippet != "" {
					msg += ": " + se.Snippet
				}
				rep.Errors = append(rep.Errors, txtar.CheckFinding{
					Line:     se.StartLine,
					Column:   se.StartCol,
					Severity: txtar.SeverityError,
					Code:     "treesitter.syntax",
					Message:  msg,
				})
			}
			return rep, nil
		}
		if !errors.Is(err, astedit.ErrUnavailable) && !errors.Is(err, astedit.ErrUnsupportedLanguage) {
			return txtar.CheckReport{}, err
		}
	}
	return fallbackSyntaxCheck(p, vfsLang, newSrc), nil
}

type byteSpan struct {
	start   int
	end     int
	newText string
	editIdx int
}

func (a *astHelper) applyEditsFallback(p, vfsLang string, src []byte, edits []astedit.Edit, opts astedit.ApplyOptions, snap *cudalsp.Snapshot) (astedit.ApplyResult, error) {
	outlineNodes := fallbackOutlineFromLSP(p, src, snap)
	nodeByID := make(map[string]astedit.NodeSummary, len(outlineNodes))
	for _, n := range outlineNodes {
		nodeByID[n.ID] = n
	}

	var spans []byteSpan
	for i, ed := range edits {
		switch ed.Op {
		case astedit.ReplaceText:
			ranges, err := astedit.TextMatches(src, ed.ExpectedOld, ed.ExpectMatches)
			if err != nil {
				return astedit.ApplyResult{}, fmt.Errorf("edit[%d] (%s): %w", i, ed.Op, err)
			}
			for _, r := range ranges {
				spans = append(spans, byteSpan{start: r[0], end: r[1], newText: ed.NewText, editIdx: i})
			}

		case astedit.ReplaceLines:
			s, e, err := resolveFallbackLineRange(src, ed.StartLine, ed.EndLine, ed.ExpectedOld)
			if err != nil {
				return astedit.ApplyResult{}, fmt.Errorf("edit[%d] (%s): %w", i, ed.Op, err)
			}
			spans = append(spans, byteSpan{start: s, end: e, newText: ed.NewText, editIdx: i})

		case astedit.ReplaceSymbolBody:
			sl, err := fallbackReadSymbol(p, src, ed.Symbol, "body", snap)
			if err != nil {
				return astedit.ApplyResult{}, fmt.Errorf("edit[%d] (%s): %w", i, ed.Op, err)
			}
			if ed.ExpectedOld != "" && sl.Text != ed.ExpectedOld {
				return astedit.ApplyResult{}, fmt.Errorf("edit[%d] (%s): symbol %q body: %w", i, ed.Op, ed.Symbol, astedit.ErrAnchorMismatch)
			}
			spans = append(spans, byteSpan{start: sl.Node.StartByte, end: sl.Node.EndByte, newText: ed.NewText, editIdx: i})

		case astedit.ReplaceNode:
			n, ok := nodeByID[strings.TrimSpace(ed.NodeID)]
			if !ok {
				return astedit.ApplyResult{}, fmt.Errorf("edit[%d] (%s): node %q: %w", i, ed.Op, ed.NodeID, astedit.ErrInvalidNodeID)
			}
			if ed.ExpectedOld != "" && string(src[n.StartByte:n.EndByte]) != ed.ExpectedOld {
				return astedit.ApplyResult{}, fmt.Errorf("edit[%d] (%s): node %s: %w", i, ed.Op, ed.NodeID, astedit.ErrAnchorMismatch)
			}
			spans = append(spans, byteSpan{start: n.StartByte, end: n.EndByte, newText: ed.NewText, editIdx: i})

		case astedit.InsertBeforeNode:
			n, ok := nodeByID[strings.TrimSpace(ed.NodeID)]
			if !ok {
				return astedit.ApplyResult{}, fmt.Errorf("edit[%d] (%s): node %q: %w", i, ed.Op, ed.NodeID, astedit.ErrInvalidNodeID)
			}
			spans = append(spans, byteSpan{start: n.StartByte, end: n.StartByte, newText: ed.NewText, editIdx: i})

		case astedit.InsertAfterNode:
			n, ok := nodeByID[strings.TrimSpace(ed.NodeID)]
			if !ok {
				return astedit.ApplyResult{}, fmt.Errorf("edit[%d] (%s): node %q: %w", i, ed.Op, ed.NodeID, astedit.ErrInvalidNodeID)
			}
			spans = append(spans, byteSpan{start: n.EndByte, end: n.EndByte, newText: ed.NewText, editIdx: i})

		case astedit.ReplaceQueryMatch:
			return astedit.ApplyResult{}, fmt.Errorf("edit[%d] (%s): requires installed tree-sitter grammar for %q: %w", i, ed.Op, p, astedit.ErrUnavailable)

		default:
			return astedit.ApplyResult{}, fmt.Errorf("edit[%d]: unknown edit op %q", i, ed.Op)
		}
	}

	slices.SortFunc(spans, func(x, y byteSpan) int {
		if x.start != y.start {
			return x.start - y.start
		}
		if x.end != y.end {
			return x.end - y.end
		}
		return x.editIdx - y.editIdx
	})
	for i := 1; i < len(spans); i++ {
		prev, cur := spans[i-1], spans[i]
		sameInsert := prev.start == prev.end && cur.start == cur.end && prev.start == cur.start
		if sameInsert || prev.end > cur.start {
			return astedit.ApplyResult{}, fmt.Errorf("edits %d and %d overlap: %w", prev.editIdx, cur.editIdx, astedit.ErrOverlappingEdits)
		}
	}

	var buf bytes.Buffer
	cursor := 0
	for _, s := range spans {
		buf.Write(src[cursor:s.start])
		buf.WriteString(s.newText)
		cursor = s.end
	}
	buf.Write(src[cursor:])
	newSrc := buf.Bytes()

	if len(opts.LockedCUDAEntries) > 0 {
		if err := a.editor.CheckCUDASignatureLock(src, newSrc, opts.LockedCUDAEntries); err != nil {
			return astedit.ApplyResult{}, err
		}
	}

	diffPath := opts.DiffPath
	if diffPath == "" {
		diffPath = p
	}
	diff := cudakorrect.UnifiedDiff("a/"+diffPath, "b/"+diffPath, string(src), string(newSrc))

	rep := fallbackSyntaxCheck(p, vfsLang, newSrc)
	var synErrs []astedit.SyntaxError
	for _, f := range rep.Errors {
		synErrs = append(synErrs, astedit.SyntaxError{
			Kind:      f.Code,
			StartLine: f.Line,
			EndLine:   f.Line,
			StartCol:  f.Column,
			EndCol:    f.Column,
			Snippet:   f.Message,
		})
	}

	gate := opts.SyntaxGate
	if gate == "" {
		gate = astedit.GateStrict
	}
	if gate == astedit.GateStrict && !opts.AllowSyntaxError && len(synErrs) > 0 {
		return astedit.ApplyResult{
			SyntaxErrors: synErrs,
			Diff:         diff,
		}, fmt.Errorf("edit introduced %d syntax error(s): %w", len(synErrs), astedit.ErrSyntaxError)
	}

	return astedit.ApplyResult{
		NewSource:    newSrc,
		SyntaxErrors: synErrs,
		Diff:         diff,
	}, nil
}

func fallbackOutlineFromLSP(p string, src []byte, snap *cudalsp.Snapshot) []astedit.NodeSummary {
	if snap == nil {
		return nil
	}
	syms := snap.DocumentSymbols(vfsURI(p))
	starts := lineStarts(src)
	var out []astedit.NodeSummary
	var walk func(prefix string, list []cudalsp.DocumentSymbol)
	walk = func(prefix string, list []cudalsp.DocumentSymbol) {
		for i, sym := range list {
			id := fmt.Sprintf("sym:%s%d", prefix, i)
			startLine := max(1, sym.Range.Start.Line+1)
			endLine := max(startLine, sym.Range.End.Line+1)
			sb, eb := lineSpanBytes(src, starts, startLine, endLine)
			kind := symbolKindName(sym.Kind, sym.Detail)
			out = append(out, astedit.NodeSummary{
				ID:        id,
				Kind:      kind,
				Name:      sym.Name,
				StartLine: startLine,
				EndLine:   endLine,
				StartByte: sb,
				EndByte:   eb,
				Preview:   previewLine(src[sb:eb]),
			})
			if len(sym.Children) > 0 {
				walk(fmt.Sprintf("%s%d.", prefix, i), sym.Children)
			}
		}
	}
	walk("", syms)
	return out
}

func fallbackReadSymbol(p string, src []byte, symbol, part string, snap *cudalsp.Snapshot) (astedit.SymbolSlice, error) {
	nodes := fallbackOutlineFromLSP(p, src, snap)
	var matched []astedit.NodeSummary
	for _, n := range nodes {
		if n.Name == symbol {
			matched = append(matched, n)
		}
	}
	if len(matched) == 0 {
		return astedit.SymbolSlice{}, fmt.Errorf("symbol %q in %q: %w", symbol, p, astedit.ErrSymbolNotFound)
	}
	if len(matched) > 1 {
		return astedit.SymbolSlice{}, fmt.Errorf("symbol %q in %q matched %d definitions: %w", symbol, p, len(matched), astedit.ErrAmbiguousSymbol)
	}
	node := matched[0]
	if part == "whole" {
		return astedit.SymbolSlice{
			Symbol: symbol,
			Part:   "whole",
			Node:   node,
			Text:   string(src[node.StartByte:node.EndByte]),
		}, nil
	}

	// Extract brace-delimited body { ... } within [node.StartByte:node.EndByte].
	sub := src[node.StartByte:node.EndByte]
	openOff, closeOff, ok := findOuterBraceSpan(sub)
	if !ok {
		return astedit.SymbolSlice{}, fmt.Errorf("symbol %q in %q: %w", symbol, p, astedit.ErrNoBody)
	}
	absStart := node.StartByte + openOff
	absEnd := node.StartByte + closeOff + 1
	startLine := 1 + bytes.Count(src[:absStart], []byte{'\n'})
	endLine := 1 + bytes.Count(src[:absEnd], []byte{'\n'})
	bodyNode := astedit.NodeSummary{
		ID:        node.ID + ".body",
		Kind:      "compound_statement",
		Name:      symbol,
		StartLine: startLine,
		EndLine:   endLine,
		StartByte: absStart,
		EndByte:   absEnd,
		Preview:   previewLine(src[absStart:absEnd]),
	}
	return astedit.SymbolSlice{
		Symbol: symbol,
		Part:   "body",
		Node:   bodyNode,
		Text:   string(src[absStart:absEnd]),
	}, nil
}

func findOuterBraceSpan(src []byte) (openIdx, closeIdx int, ok bool) {
	depth := 0
	openIdx = -1
	for i := 0; i < len(src); {
		c := src[i]
		if i+1 < len(src) && c == '/' && src[i+1] == '/' {
			for i < len(src) && src[i] != '\n' {
				i++
			}
			continue
		}
		if i+1 < len(src) && c == '/' && src[i+1] == '*' {
			i += 2
			for i+1 < len(src) && !(src[i] == '*' && src[i+1] == '/') {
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
				if src[i] == q {
					i++
					break
				}
				i++
			}
			continue
		}
		if c == '{' {
			if depth == 0 {
				openIdx = i
			}
			depth++
		} else if c == '}' {
			depth--
			if depth == 0 && openIdx >= 0 {
				return openIdx, i, true
			}
		}
		i++
	}
	return 0, 0, false
}

func fallbackSyntaxCheck(p, vfsLang string, src []byte) txtar.CheckReport {
	var rep txtar.CheckReport
	lang := vfsLang
	if lang == "" {
		lang = string(cudalsp.DetectLanguage(vfsURI(p), ""))
	}
	switch strings.ToLower(lang) {
	case "go":
		fset := token.NewFileSet()
		_, err := parser.ParseFile(fset, p, src, parser.ParseComments)
		if err != nil {
			var list scanner.ErrorList
			if errors.As(err, &list) {
				for _, e := range list {
					rep.Errors = append(rep.Errors, txtar.CheckFinding{
						Line:     e.Pos.Line,
						Column:   e.Pos.Column,
						Severity: txtar.SeverityError,
						Code:     "go.parse",
						Message:  e.Msg,
					})
				}
			} else {
				rep.Errors = append(rep.Errors, txtar.CheckFinding{
					Line:     1,
					Column:   1,
					Severity: txtar.SeverityError,
					Code:     "go.parse",
					Message:  err.Error(),
				})
			}
		}
	case "cuda", "c", "cpp":
		if line, msg := checkBalancedBraces(src); line > 0 {
			rep.Errors = append(rep.Errors, txtar.CheckFinding{
				Line:     line,
				Column:   1,
				Severity: txtar.SeverityError,
				Code:     "cuda.syntax",
				Message:  msg,
			})
		}
	case "ptx":
		if _, err := ptxast.Parse(src); err != nil {
			rep.Errors = append(rep.Errors, txtar.CheckFinding{
				Line:     1,
				Column:   1,
				Severity: txtar.SeverityError,
				Code:     "ptx.parse",
				Message:  err.Error(),
			})
		}
	case "tileir":
		if _, err := tileir.ParseString(string(src)); err != nil {
			rep.Errors = append(rep.Errors, txtar.CheckFinding{
				Line:     1,
				Column:   1,
				Severity: txtar.SeverityError,
				Code:     "tileir.parse",
				Message:  err.Error(),
			})
		}
	case "sass":
		if _, err := sass.Parse(bytes.NewReader(src)); err != nil {
			rep.Errors = append(rep.Errors, txtar.CheckFinding{
				Line:     1,
				Column:   1,
				Severity: txtar.SeverityError,
				Code:     "sass.parse",
				Message:  err.Error(),
			})
		}
	}
	return rep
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

func resolveFallbackLineRange(src []byte, startLine, endLine int, expectedOld string) (int, int, error) {
	if startLine < 1 || endLine < startLine {
		return 0, 0, fmt.Errorf("invalid line range %d..%d", startLine, endLine)
	}
	starts := lineStarts(src)
	total := len(starts)
	if startLine > total || endLine > total {
		return 0, 0, fmt.Errorf("line range %d..%d out of bounds (file has %d lines)", startLine, endLine, total)
	}
	sb := starts[startLine-1]
	ebWithNL := len(src)
	if endLine < total {
		ebWithNL = starts[endLine]
	}
	ebNoNL := ebWithNL
	if ebNoNL > sb && src[ebNoNL-1] == '\n' {
		ebNoNL--
		if ebNoNL > sb && src[ebNoNL-1] == '\r' {
			ebNoNL--
		}
	}
	if expectedOld == "" {
		return sb, ebNoNL, nil
	}
	if string(src[sb:ebWithNL]) == expectedOld {
		return sb, ebWithNL, nil
	}
	if string(src[sb:ebNoNL]) == expectedOld {
		return sb, ebNoNL, nil
	}
	return 0, 0, fmt.Errorf("lines %d..%d: %w", startLine, endLine, astedit.ErrAnchorMismatch)
}

func lineStarts(src []byte) []int {
	if len(src) == 0 {
		return nil
	}
	starts := []int{0}
	for i := 0; i < len(src); i++ {
		if src[i] == '\n' && i+1 < len(src) {
			starts = append(starts, i+1)
		}
	}
	return starts
}

func lineSpanBytes(src []byte, starts []int, startLine, endLine int) (int, int) {
	if len(starts) == 0 {
		return 0, 0
	}
	sl := max(1, min(startLine, len(starts)))
	el := max(sl, min(endLine, len(starts)))
	sb := starts[sl-1]
	eb := len(src)
	if el < len(starts) {
		eb = starts[el]
	}
	if eb > sb && src[eb-1] == '\n' {
		eb--
	}
	return sb, eb
}

func symbolKindName(k cudalsp.SymbolKind, detail string) string {
	if detail != "" {
		return detail
	}
	switch k {
	case cudalsp.SymbolKindFunction:
		return "function_definition"
	case cudalsp.SymbolKindMethod:
		return "method_declaration"
	case cudalsp.SymbolKindStruct:
		return "struct_specifier"
	case cudalsp.SymbolKindNamespace:
		return "namespace"
	case cudalsp.SymbolKindKey:
		return "label"
	default:
		return "symbol_" + strconv.Itoa(int(k))
	}
}

func previewLine(b []byte) string {
	s := strings.TrimSpace(string(b))
	if nl := strings.IndexByte(s, '\n'); nl >= 0 {
		s = strings.TrimSpace(s[:nl])
	}
	s = strings.Join(strings.Fields(s), " ")
	if len(s) > 120 {
		return s[:117] + "..."
	}
	return s
}
