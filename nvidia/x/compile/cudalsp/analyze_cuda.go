package cudalsp

import (
	"bytes"
	"fmt"
	"regexp"
	"strings"

	"github.com/tmc/lib/nvidia/x/compile/hotswap"
	"github.com/tmc/lib/nvidia/x/obs/cudacallgraph"
)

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
			Range:    byteRange(lineAt(doc.Text, line), line, col, col+1),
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
						Range:    Range{Start: Position{Line: line, Character: 0}, End: Position{Line: line, Character: lineWidth(doc.Text, line)}},
						Severity: SeverityError,
						Code:     "hotswap.abi",
						Source:   "cudalsp/hotswap",
						Message:  err.Error(),
					})
				}
			}
			if c, ok := ptxDoc.ptxData.Contracts[fn.Name]; ok && c.YieldNote != "" {
				doc.Diagnostics = append(doc.Diagnostics, Diagnostic{
					Range:    Range{Start: Position{Line: line, Character: 0}, End: Position{Line: line, Character: lineWidth(doc.Text, line)}},
					Severity: SeverityWarning,
					Code:     "hotswap.yield",
					Source:   "cudalsp/hotswap",
					Message:  c.YieldNote,
				})
			}
		}
	}
}
