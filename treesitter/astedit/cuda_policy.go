package astedit

import (
	"errors"
	"fmt"
	"slices"
	"strings"

	"github.com/tmc/lib/treesitter"
)

// cudaKernelSig is the normalized ABI-relevant signature of a __global__ CUDA
// kernel entry.
type cudaKernelSig struct {
	Name       string
	ExternC    bool
	Template   []string
	Qualifiers []string
	ReturnType []string
	Params     []string
	HasBody    bool
}

// CheckCUDASignatureLock verifies that every kernel named in lockedEntries
// remains a __global__ entry in newSrc with the same linkage, template
// parameters, qualifiers, return type, and parameter list as in oldSrc.
//
// It parses both sources with the "cuda" tree-sitter grammar when installed
// and falls back to a C/C++ token scanner when tree-sitter or the CUDA grammar
// is unavailable.
func CheckCUDASignatureLock(oldSrc, newSrc []byte, lockedEntries []string) error {
	return defaultEditor.CheckCUDASignatureLock(oldSrc, newSrc, lockedEntries)
}

// CheckCUDASignatureLock verifies locked __global__ CUDA kernel signatures
// using e's language loader when the "cuda" grammar is available, falling back
// to token scanning when it is unavailable.
func (e *Editor) CheckCUDASignatureLock(oldSrc, newSrc []byte, lockedEntries []string) error {
	if len(lockedEntries) == 0 {
		return nil
	}

	oldSigs, err := e.extractCUDAEntries(oldSrc)
	if err != nil {
		return err
	}
	newSigs, err := e.extractCUDAEntries(newSrc)
	if err != nil {
		return err
	}
	return compareCUDASignatures(oldSigs, newSigs, lockedEntries)
}

func (e *Editor) extractCUDAEntries(src []byte) (map[string]cudaKernelSig, error) {
	_, _, p, tree, err := e.parse("cuda", src)
	if err != nil {
		if errors.Is(err, ErrUnavailable) {
			return extractCUDAEntriesFallback(src), nil
		}
		return nil, err
	}
	defer p.Close()
	defer tree.Close()
	return extractCUDAEntriesAST(tree.RootNode(), src), nil
}

func compareCUDASignatures(oldSigs, newSigs map[string]cudaKernelSig, lockedEntries []string) error {
	for _, entry := range lockedEntries {
		name := strings.TrimSpace(entry)
		if name == "" {
			continue
		}
		oldSig, ok := oldSigs[name]
		if !ok {
			return fmt.Errorf("astedit: locked CUDA entry %q not found as __global__ in original source: %w", name, ErrSignatureDrift)
		}
		newSig, ok := newSigs[name]
		if !ok {
			return fmt.Errorf("astedit: locked CUDA entry %q missing or no longer __global__ in new source: %w", name, ErrSignatureDrift)
		}
		if oldSig.ExternC != newSig.ExternC {
			return fmt.Errorf("astedit: locked CUDA entry %q extern \"C\" linkage changed (%v -> %v): %w",
				name, oldSig.ExternC, newSig.ExternC, ErrSignatureDrift)
		}
		if !slices.Equal(oldSig.Template, newSig.Template) {
			return fmt.Errorf("astedit: locked CUDA entry %q template parameters changed (%q -> %q): %w",
				name, strings.Join(oldSig.Template, " "), strings.Join(newSig.Template, " "), ErrSignatureDrift)
		}
		if !slices.Equal(oldSig.Qualifiers, newSig.Qualifiers) {
			return fmt.Errorf("astedit: locked CUDA entry %q qualifiers changed (%q -> %q): %w",
				name, strings.Join(oldSig.Qualifiers, " "), strings.Join(newSig.Qualifiers, " "), ErrSignatureDrift)
		}
		if !slices.Equal(oldSig.ReturnType, newSig.ReturnType) {
			return fmt.Errorf("astedit: locked CUDA entry %q return type changed (%q -> %q): %w",
				name, strings.Join(oldSig.ReturnType, " "), strings.Join(newSig.ReturnType, " "), ErrSignatureDrift)
		}
		if !slices.Equal(oldSig.Params, newSig.Params) {
			return fmt.Errorf("astedit: locked CUDA entry %q parameter list changed (%q -> %q): %w",
				name, strings.Join(oldSig.Params, " "), strings.Join(newSig.Params, " "), ErrSignatureDrift)
		}
	}
	return nil
}

func extractCUDAEntriesAST(root treesitter.Node, src []byte) map[string]cudaKernelSig {
	out := make(map[string]cudaKernelSig)
	var walk func(n treesitter.Node, externC bool, tmpl []string)
	walk = func(n treesitter.Node, externC bool, tmpl []string) {
		for c := range n.NamedChildren() {
			switch c.Type() {
			case "linkage_specification":
				isC := isExternCNode(c)
				walk(c, externC || isC, tmpl)
			case "declaration_list", "namespace_definition",
				"preproc_if", "preproc_ifdef", "preproc_else", "preproc_elif", "preproc_elifdef":
				walk(c, externC, tmpl)
			case "template_declaration":
				tParams := extractTemplateParamsAST(c)
				walk(c, externC, tParams)
			case "function_definition", "declaration":
				sig, ok := parseCUDAEntryAST(c, src, externC, tmpl)
				if !ok {
					continue
				}
				// Prefer a definition with a body over a forward declaration.
				if prev, exists := out[sig.Name]; !exists || (!prev.HasBody && sig.HasBody) {
					out[sig.Name] = sig
				}
			}
		}
	}
	walk(root, false, nil)
	return out
}

func isExternCNode(n treesitter.Node) bool {
	toks := scanCUDATokens(n.Text())
	return len(toks) >= 2 && toks[0] == "extern" && toks[1] == `"C"`
}

func extractTemplateParamsAST(n treesitter.Node) []string {
	if p := n.ChildByFieldName("parameters"); !p.IsNull() {
		return scanCUDATokens(p.Text())
	}
	for c := range n.NamedChildren() {
		if c.Type() == "template_parameter_list" {
			return scanCUDATokens(c.Text())
		}
	}
	return nil
}

func parseCUDAEntryAST(n treesitter.Node, src []byte, externC bool, tmpl []string) (cudaKernelSig, bool) {
	decl := n.ChildByFieldName("declarator")
	if decl.IsNull() {
		return cudaKernelSig{}, false
	}
	fnDecl := findFunctionDeclarator(decl)
	if fnDecl.IsNull() {
		return cudaKernelSig{}, false
	}
	paramsNode := fnDecl.ChildByFieldName("parameters")
	if paramsNode.IsNull() {
		return cudaKernelSig{}, false
	}
	name := extractCDeclaratorName(decl)
	if name == "" {
		return cudaKernelSig{}, false
	}

	// Header tokens cover everything from the start of the definition up to
	// the start of the function declarator's name/parameters.
	headerEnd := decl.StartByte()
	if headerEnd < n.StartByte() || headerEnd > len(src) {
		return cudaKernelSig{}, false
	}
	headerTokens := scanCUDATokens(src[n.StartByte():headerEnd])
	// Also inspect any trailing specifiers between params and body (e.g.
	// attributes placed after the parameter list).
	var suffixTokens []string
	body := n.ChildByFieldName("body")
	suffixEnd := n.EndByte()
	if !body.IsNull() {
		suffixEnd = body.StartByte()
	}
	if paramsNode.EndByte() < suffixEnd && suffixEnd <= len(src) {
		suffixTokens = scanCUDATokens(src[paramsNode.EndByte():suffixEnd])
	}

	isGlobal, quals, ret := splitCUDAHeaderTokens(headerTokens, suffixTokens)
	if !isGlobal {
		return cudaKernelSig{}, false
	}
	return cudaKernelSig{
		Name:       name,
		ExternC:    externC,
		Template:   tmpl,
		Qualifiers: quals,
		ReturnType: ret,
		Params:     scanCUDATokens(paramsNode.Text()),
		HasBody:    !body.IsNull(),
	}, true
}

func findFunctionDeclarator(n treesitter.Node) treesitter.Node {
	if n.IsNull() {
		return treesitter.Node{}
	}
	if n.Type() == "function_declarator" {
		return n
	}
	for c := range n.NamedChildren() {
		if f := findFunctionDeclarator(c); !f.IsNull() {
			return f
		}
	}
	return treesitter.Node{}
}

// extractCUDAEntriesFallback scans C/C++/CUDA tokens without tree-sitter to
// extract every top-level / extern-"C" __global__ entry signature.
func extractCUDAEntriesFallback(src []byte) map[string]cudaKernelSig {
	out := make(map[string]cudaKernelSig)
	toks := scanCUDATokens(src)

	var externStack []bool // tracks whether each open '{' is an extern "C" block
	braceDepth := 0
	inExternCBlock := func() bool {
		for _, v := range externStack {
			if v {
				return true
			}
		}
		return false
	}

	i := 0
	for i < len(toks) {
		// Track brace depth for bodies we skip over.
		if toks[i] == "{" {
			braceDepth++
			externStack = append(externStack, false)
			i++
			continue
		}
		if toks[i] == "}" {
			if braceDepth > 0 {
				braceDepth--
			}
			if len(externStack) > 0 {
				externStack = externStack[:len(externStack)-1]
			}
			i++
			continue
		}

		// Handle extern "C" { ... } block opener.
		if toks[i] == "extern" && i+2 < len(toks) && toks[i+1] == `"C"` && toks[i+2] == "{" {
			braceDepth++
			externStack = append(externStack, true)
			i += 3
			continue
		}

		// Only scan declarations at namespace/extern-"C"/file scope (ignore
		// function bodies, which we skip cleanly below).
		stmtStart := i
		hasGlobal := false
		externC := inExternCBlock()
		var tmpl []string

		j := i
		// Optional leading extern "C" on a single declaration.
		if j+1 < len(toks) && toks[j] == "extern" && toks[j+1] == `"C"` {
			externC = true
			j += 2
		}
		// Optional leading template <...>.
		if j < len(toks) && toks[j] == "template" && j+1 < len(toks) && toks[j+1] == "<" {
			end := matchBalanced(toks, j+1, "<", ">")
			if end > j+1 {
				tmpl = slices.Clone(toks[j+1 : end+1])
				j = end + 1
			}
		}
		// Also handle extern "C" after template (uncommon) or before __global__.
		if j+1 < len(toks) && toks[j] == "extern" && toks[j+1] == `"C"` {
			externC = true
			j += 2
		}

		// Scan forward until we hit '(' of a function parameter list, or ';' / '{' / '}'.
		headerStart := j
		paramStart := -1
		for j < len(toks) {
			tok := toks[j]
			if tok == "__global__" {
				hasGlobal = true
				j++
				continue
			}
			// Skip balanced parenthesized arguments of qualifiers/attributes
			// like __launch_bounds__(256, 2) or __attribute__((...)) or alignas(...).
			if tok == "__launch_bounds__" || tok == "__attribute__" || tok == "__declspec" || tok == "alignas" || tok == "__cluster_dims__" {
				j++
				if j < len(toks) && toks[j] == "(" {
					end := matchBalanced(toks, j, "(", ")")
					if end < 0 {
						break
					}
					j = end + 1
				}
				continue
			}
			if tok == "[" && j+1 < len(toks) && toks[j+1] == "[" {
				// C++11 attribute [[...]]
				end := matchDoubleBracket(toks, j)
				if end < 0 {
					break
				}
				j = end + 1
				continue
			}
			if tok == "(" {
				paramStart = j
				break
			}
			if tok == ";" || tok == "{" || tok == "}" {
				break
			}
			j++
		}

		if !hasGlobal || paramStart < 0 || paramStart <= headerStart {
			// Advance past this statement/token.
			if j < len(toks) && toks[j] == "{" {
				// Skip balanced block if it's a non-global function/struct body,
				// unless it's a namespace block.
				if isNamespaceHeader(toks[stmtStart:j]) {
					braceDepth++
					externStack = append(externStack, false)
					i = j + 1
					continue
				}
				end := matchBalanced(toks, j, "{", "}")
				if end > j {
					i = end + 1
					continue
				}
			}
			if j < len(toks) && toks[j] == ";" {
				i = j + 1
			} else if j > i {
				i = j
			} else {
				i++
			}
			continue
		}

		paramEnd := matchBalanced(toks, paramStart, "(", ")")
		if paramEnd < 0 {
			i = paramStart + 1
			continue
		}

		// The function name is the identifier (possibly qualified) immediately
		// preceding '('.
		nameEnd := paramStart
		nameStart := nameEnd - 1
		if nameStart < headerStart || !isIdentToken(toks[nameStart]) {
			i = paramEnd + 1
			continue
		}
		for nameStart >= headerStart+2 && toks[nameStart-1] == "::" && isIdentToken(toks[nameStart-2]) {
			nameStart -= 2
		}
		name := strings.Join(toks[nameStart:nameEnd], "")

		// Collect suffix tokens between ')' and '{' or ';'.
		k := paramEnd + 1
		for k < len(toks) && toks[k] != "{" && toks[k] != ";" {
			k++
		}
		hasBody := k < len(toks) && toks[k] == "{"
		suffixTokens := toks[paramEnd+1 : k]

		_, quals, ret := splitCUDAHeaderTokens(toks[headerStart:nameStart], suffixTokens)
		sig := cudaKernelSig{
			Name:       name,
			ExternC:    externC,
			Template:   tmpl,
			Qualifiers: quals,
			ReturnType: ret,
			Params:     slices.Clone(toks[paramStart : paramEnd+1]),
			HasBody:    hasBody,
		}
		if prev, exists := out[sig.Name]; !exists || (!prev.HasBody && sig.HasBody) {
			out[sig.Name] = sig
		}

		if hasBody {
			end := matchBalanced(toks, k, "{", "}")
			if end > k {
				i = end + 1
				continue
			}
		}
		if k < len(toks) {
			i = k + 1
		} else {
			i = k
		}
	}
	return out
}

func isNamespaceHeader(toks []string) bool {
	return slices.Contains(toks, "namespace")
}

// splitCUDAHeaderTokens partitions header tokens (before the kernel name) and
// trailing suffix tokens (after parameters) into canonical qualifiers and
// return type tokens, and reports whether __global__ is present.
func splitCUDAHeaderTokens(header, suffix []string) (isGlobal bool, quals []string, ret []string) {
	var qualItems []string
	var retToks []string

	consume := func(toks []string, isSuffix bool) {
		for i := 0; i < len(toks); {
			tok := toks[i]
			switch tok {
			case "__global__":
				isGlobal = true
				qualItems = append(qualItems, tok)
				i++
			case "__device__", "__host__", "__forceinline__", "__noinline__",
				"static", "inline", "constexpr", "consteval", "noexcept", "extern":
				qualItems = append(qualItems, tok)
				i++
			case "__launch_bounds__", "__cluster_dims__", "__attribute__", "__declspec", "alignas":
				end := i
				if i+1 < len(toks) && toks[i+1] == "(" {
					if m := matchBalanced(toks, i+1, "(", ")"); m > i+1 {
						end = m
					}
				}
				qualItems = append(qualItems, strings.Join(toks[i:end+1], " "))
				i = end + 1
			case "[":
				if i+1 < len(toks) && toks[i+1] == "[" {
					if m := matchDoubleBracket(toks, i); m > i {
						qualItems = append(qualItems, strings.Join(toks[i:m+1], " "))
						i = m + 1
						continue
					}
				}
				if !isSuffix {
					retToks = append(retToks, tok)
				} else {
					qualItems = append(qualItems, tok)
				}
				i++
			default:
				if isSuffix {
					if tok != ";" {
						qualItems = append(qualItems, tok)
					}
				} else {
					retToks = append(retToks, tok)
				}
				i++
			}
		}
	}

	consume(header, false)
	consume(suffix, true)
	slices.Sort(qualItems)
	return isGlobal, qualItems, retToks
}

func matchBalanced(toks []string, start int, open, close string) int {
	if start < 0 || start >= len(toks) || toks[start] != open {
		return -1
	}
	depth := 0
	for i := start; i < len(toks); i++ {
		if toks[i] == open {
			depth++
		} else if toks[i] == close {
			depth--
			if depth == 0 {
				return i
			}
		}
	}
	return -1
}

func matchDoubleBracket(toks []string, start int) int {
	for i := start + 2; i+1 < len(toks); i++ {
		if toks[i] == "]" && toks[i+1] == "]" {
			return i + 1
		}
	}
	return -1
}

func isIdentToken(tok string) bool {
	if tok == "" {
		return false
	}
	c := tok[0]
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'
}

// scanCUDATokens lexes C/C++/CUDA source into normalized tokens, stripping
// comments, preprocessor directives (other than code), and insignificant
// whitespace.
func scanCUDATokens(src []byte) []string {
	var toks []string
	n := len(src)
	i := 0
	atLineStart := true

	for i < n {
		c := src[i]
		if c == ' ' || c == '\t' || c == '\r' {
			i++
			continue
		}
		if c == '\n' {
			atLineStart = true
			i++
			continue
		}
		// Line comment.
		if c == '/' && i+1 < n && src[i+1] == '/' {
			i += 2
			for i < n && src[i] != '\n' {
				i++
			}
			continue
		}
		// Block comment.
		if c == '/' && i+1 < n && src[i+1] == '*' {
			i += 2
			for i+1 < n && !(src[i] == '*' && src[i+1] == '/') {
				if src[i] == '\n' {
					atLineStart = true
				}
				i++
			}
			if i+1 < n {
				i += 2
			}
			continue
		}
		// Skip preprocessor directive lines (#include, #define, #pragma, ...).
		if atLineStart && c == '#' {
			i++
			for i < n {
				if src[i] == '\\' && i+1 < n && src[i+1] == '\n' {
					i += 2
					continue
				}
				if src[i] == '\\' && i+2 < n && src[i+1] == '\r' && src[i+2] == '\n' {
					i += 3
					continue
				}
				if src[i] == '\n' {
					break
				}
				i++
			}
			continue
		}
		atLineStart = false

		// String or char literal.
		if c == '"' || c == '\'' {
			quote := c
			start := i
			i++
			for i < n && src[i] != quote {
				if src[i] == '\\' && i+1 < n {
					i += 2
					continue
				}
				i++
			}
			if i < n {
				i++
			}
			toks = append(toks, string(src[start:i]))
			continue
		}

		// Identifier or keyword.
		if isIdentStart(c) {
			start := i
			i++
			for i < n && isIdentCont(src[i]) {
				i++
			}
			toks = append(toks, string(src[start:i]))
			continue
		}

		// Number literal.
		if c >= '0' && c <= '9' {
			start := i
			i++
			for i < n && (isIdentCont(src[i]) || src[i] == '.') {
				i++
			}
			toks = append(toks, string(src[start:i]))
			continue
		}

		// Multi-character operators relevant to C++/CUDA signatures.
		if i+2 < n && string(src[i:i+3]) == "..." {
			toks = append(toks, "...")
			i += 3
			continue
		}
		if i+1 < n {
			two := string(src[i : i+2])
			switch two {
			case "::", "&&", "->", "<=", ">=", "==", "!=", "<<", ">>":
				toks = append(toks, two)
				i += 2
				continue
			}
		}

		toks = append(toks, string(c))
		i++
	}
	return toks
}

func isIdentStart(c byte) bool {
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'
}

func isIdentCont(c byte) bool {
	return isIdentStart(c) || (c >= '0' && c <= '9')
}
