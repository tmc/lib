package main

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"

	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/internal/libclang"
)

// instantiationSpec describes one explicit C++ function template instantiation
// requested via -instantiate or a // cudabind:instantiate directive.
type instantiationSpec struct {
	alias         string // C/Go identifier for the bound kernel method
	explicitAlias bool   // true when alias=expr was written explicitly
	expr          string // C++ template specialization expression, e.g. "kern<float, 32>"
	base          string // qualified template name before '<', e.g. "kern" or "ns::kern"
	rawComment    string // contiguous comment lines preceding // cudabind:instantiate
}

// fileDigest records the byte count and SHA-256 of one embedded source/header file.
type fileDigest struct {
	path       string
	bytes      int
	sha256     string
	spans      [][2]int
	insertions []insertion
	once       bool
}

// provenanceData holds deterministic compile-time provenance and hashes for a module.
type provenanceData struct {
	source            string
	parseArch         string
	outputKind        string
	std               string
	defaultDevice     bool
	deviceOnly        bool
	defines           []string
	nvrtcFlags        []string
	includes          []string
	globals           []string
	unions            []string
	nullable          []string
	projectionSHA256  string
	kernels           []string
	synthesizedSHA256 string
	filesSHA256       string
	files             []fileDigest
	moduleSHA256      string
}

// parseInstantiateSpec parses "[alias=]qualified_template<args...>".
func parseInstantiateSpec(raw string) (instantiationSpec, error) {
	s := strings.TrimSpace(raw)
	if s == "" {
		return instantiationSpec{}, fmt.Errorf("empty template instantiation")
	}
	if strings.ContainsRune(s, 0) {
		return instantiationSpec{}, fmt.Errorf("instantiate %q: contains NUL", raw)
	}
	for _, bad := range []rune{';', '{', '}'} {
		if strings.ContainsRune(s, bad) {
			return instantiationSpec{}, fmt.Errorf("instantiate %q: unexpected %q", raw, bad)
		}
	}

	var spec instantiationSpec
	ltIdx := strings.IndexByte(s, '<')
	eqIdx := strings.IndexByte(s, '=')
	if eqIdx >= 0 && (ltIdx < 0 || eqIdx < ltIdx) {
		spec.alias = strings.TrimSpace(s[:eqIdx])
		spec.explicitAlias = true
		if !isASCIIIdent(spec.alias) {
			return instantiationSpec{}, fmt.Errorf("instantiate %q: invalid alias %q (want ASCII identifier)", raw, spec.alias)
		}
		s = strings.TrimSpace(s[eqIdx+1:])
		ltIdx = strings.IndexByte(s, '<')
	}
	if ltIdx <= 0 {
		return instantiationSpec{}, fmt.Errorf("instantiate %q: missing template arguments <...>", raw)
	}

	base := strings.TrimSpace(s[:ltIdx])
	base = strings.TrimPrefix(base, "::")
	if !isQualifiedIdent(base) {
		return instantiationSpec{}, fmt.Errorf("instantiate %q: invalid template name %q", raw, s[:ltIdx])
	}

	// Verify balanced parentheses and angle brackets across the argument list,
	// ignoring '<' and '>' inside parenthesized expressions like (1 << 4).
	argsPart := strings.TrimSpace(s[ltIdx:])
	angleDepth, parenDepth := 0, 0
	closedAt := -1
	innerNonSpace := false
	for i := 0; i < len(argsPart); i++ {
		ch := argsPart[i]
		switch ch {
		case '(':
			if angleDepth == 0 {
				return instantiationSpec{}, fmt.Errorf("instantiate %q: unexpected '(' outside <...>", raw)
			}
			parenDepth++
			innerNonSpace = true
		case ')':
			parenDepth--
			if parenDepth < 0 {
				return instantiationSpec{}, fmt.Errorf("instantiate %q: unbalanced ')'", raw)
			}
			innerNonSpace = true
		case '<':
			if parenDepth == 0 {
				if closedAt >= 0 {
					return instantiationSpec{}, fmt.Errorf("instantiate %q: trailing tokens after closing '>'", raw)
				}
				angleDepth++
				if angleDepth > 1 {
					innerNonSpace = true
				}
			} else {
				innerNonSpace = true
			}
		case '>':
			if parenDepth == 0 {
				angleDepth--
				if angleDepth < 0 {
					return instantiationSpec{}, fmt.Errorf("instantiate %q: unbalanced '>'", raw)
				}
				if angleDepth == 0 {
					closedAt = i
				} else {
					innerNonSpace = true
				}
			} else {
				innerNonSpace = true
			}
		default:
			if closedAt >= 0 && ch != ' ' && ch != '\t' && ch != '\r' && ch != '\n' {
				return instantiationSpec{}, fmt.Errorf("instantiate %q: unexpected trailing %q", raw, argsPart[i:])
			}
			if angleDepth >= 1 && ch != ' ' && ch != '\t' && ch != '\r' && ch != '\n' {
				innerNonSpace = true
			}
		}
	}
	if parenDepth != 0 || angleDepth != 0 || closedAt != len(argsPart)-1 {
		return instantiationSpec{}, fmt.Errorf("instantiate %q: unbalanced template arguments", raw)
	}
	if !innerNonSpace {
		return instantiationSpec{}, fmt.Errorf("instantiate %q: empty template argument list <>", raw)
	}

	spec.base = base
	spec.expr = strings.TrimSpace(s)
	if spec.alias == "" {
		spec.alias = deriveInstantiationAlias(spec.expr)
		if !isASCIIIdent(spec.alias) {
			return instantiationSpec{}, fmt.Errorf("instantiate %q: cannot derive valid identifier; specify alias=expr", raw)
		}
	}
	return spec, nil
}

func deriveInstantiationAlias(expr string) string {
	var sb strings.Builder
	prevUnderscore := false
	for i := 0; i < len(expr); i++ {
		c := expr[i]
		if 'a' <= c && c <= 'z' || 'A' <= c && c <= 'Z' || '0' <= c && c <= '9' {
			sb.WriteByte(c)
			prevUnderscore = false
		} else if !prevUnderscore && sb.Len() > 0 {
			sb.WriteByte('_')
			prevUnderscore = true
		}
	}
	out := strings.Trim(sb.String(), "_")
	if out != "" && '0' <= out[0] && out[0] <= '9' {
		out = "inst_" + out
	}
	return out
}

// splitCommaList splits s on commas that are outside <...> and (...).
func splitCommaList(s string) ([]string, error) {
	if strings.TrimSpace(s) == "" {
		return nil, fmt.Errorf("list cannot be empty")
	}
	var out []string
	angleDepth, parenDepth := 0, 0
	start := 0
	for i := 0; i < len(s); i++ {
		switch s[i] {
		case '(':
			parenDepth++
		case ')':
			if parenDepth > 0 {
				parenDepth--
			}
		case '<':
			if parenDepth == 0 {
				angleDepth++
			}
		case '>':
			if parenDepth == 0 && angleDepth > 0 {
				angleDepth--
			}
		case ',':
			if angleDepth == 0 && parenDepth == 0 {
				item := strings.TrimSpace(s[start:i])
				if item == "" {
					return nil, fmt.Errorf("empty item in %q", s)
				}
				out = append(out, item)
				start = i + 1
			}
		}
	}
	last := strings.TrimSpace(s[start:])
	if last == "" {
		return nil, fmt.Errorf("empty item in %q", s)
	}
	out = append(out, last)
	return out, nil
}

// isASCIIIdent reports whether s is a valid C/Go ASCII identifier.
func isASCIIIdent(s string) bool {
	if s == "" {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if i == 0 {
			if !('a' <= c && c <= 'z' || 'A' <= c && c <= 'Z' || c == '_') {
				return false
			}
		} else if !('a' <= c && c <= 'z' || 'A' <= c && c <= 'Z' || '0' <= c && c <= '9' || c == '_') {
			return false
		}
	}
	return true
}

func isQualifiedIdent(s string) bool {
	if s == "" {
		return false
	}
	parts := strings.Split(s, "::")
	for _, p := range parts {
		if !isASCIIIdent(p) {
			return false
		}
	}
	return true
}

// extractSourceInstantiations scans CUDA C++ source text for
// "// cudabind:instantiate <spec>" directives, attaching any immediately
// preceding contiguous comment lines (such as // cudabind: contracts or
// // cudabind:shared) to the directive's rawComment.
func extractSourceInstantiations(src string) ([]instantiationSpec, error) {
	var out []instantiationSpec
	var commentBlock []string
	lineNo := 0
	for line := range strings.Lines(src) {
		lineNo++
		trimmed := strings.TrimSpace(line)
		if trimmed == "" {
			commentBlock = nil
			continue
		}
		isComment := strings.HasPrefix(trimmed, "//") || (strings.HasPrefix(trimmed, "/*") && strings.HasSuffix(trimmed, "*/"))
		if !isComment {
			commentBlock = nil
			continue
		}
		if body, ok := contractLine(trimmed); ok {
			kind, arg, isDir, err := classifyDirective(body)
			if isDir && kind == "instantiate" {
				if err != nil {
					return nil, fmt.Errorf("line %d: %w", lineNo, err)
				}
				spec, err := parseInstantiateSpec(arg)
				if err != nil {
					return nil, fmt.Errorf("line %d: %w", lineNo, err)
				}
				spec.rawComment = strings.Join(commentBlock, "\n")
				out = append(out, spec)
				commentBlock = nil
				continue
			}
		}
		commentBlock = append(commentBlock, strings.TrimRight(line, "\r\n"))
	}
	return out, nil
}

// validateNVRTCFlag validates one -nvrtc-flag argument.
func validateNVRTCFlag(flag string) error {
	trimmed := strings.TrimSpace(flag)
	if trimmed == "" {
		return fmt.Errorf("invalid -nvrtc-flag %q: flag cannot be empty", flag)
	}
	if strings.ContainsRune(flag, 0) {
		return fmt.Errorf("invalid -nvrtc-flag %q: flag contains NUL", flag)
	}
	if trimmed != flag {
		return fmt.Errorf("invalid -nvrtc-flag %q: leading or trailing whitespace", flag)
	}
	switch {
	case trimmed == "-arch" || trimmed == "--gpu-architecture" ||
		strings.HasPrefix(trimmed, "-arch=") || strings.HasPrefix(trimmed, "--gpu-architecture="):
		return fmt.Errorf("invalid -nvrtc-flag %q: target architecture is selected from the device at compile time", flag)
	case trimmed == "-D" || trimmed == "--define-macro" ||
		strings.HasPrefix(trimmed, "-D") || strings.HasPrefix(trimmed, "--define-macro="):
		return fmt.Errorf("invalid -nvrtc-flag %q: use -D so libclang and NVRTC see the same macro definitions", flag)
	case trimmed == "-I" || trimmed == "--include-path" ||
		strings.HasPrefix(trimmed, "-I") || strings.HasPrefix(trimmed, "--include-path="):
		return fmt.Errorf("invalid -nvrtc-flag %q: use -I so headers are embedded for NVRTC", flag)
	case trimmed == "-std" || trimmed == "--std" ||
		strings.HasPrefix(trimmed, "-std=") || strings.HasPrefix(trimmed, "--std="):
		return fmt.Errorf("invalid -nvrtc-flag %q: use -std so libclang and NVRTC use the same C++ standard", flag)
	}
	return nil
}

const provenanceSchema = "cudabind-module-v2"

// computeProvenance computes per-file SHA-256 digests and the deterministic
// domain-separated module SHA-256 over generation-time compile inputs.
func computeProvenance(cfg *config, m *module, outKind, filesSum string) (provenanceData, error) {
	p := provenanceData{
		source:        cfg.file,
		parseArch:     m.parseArch,
		outputKind:    outKind,
		std:           cfg.std,
		defaultDevice: cfg.defaultDevice,
		deviceOnly:    cfg.deviceOnly,
		defines:       append([]string(nil), cfg.defines...),
		nvrtcFlags:    append([]string(nil), cfg.nvrtcFlags...),
		includes:      slices.Clone(cfg.includes),
		unions:        slices.Clone(cfg.unions),
		nullable:      slices.Clone(cfg.nullable),
		filesSHA256:   filesSum,
	}
	for _, k := range m.kernels {
		p.kernels = append(p.kernels, k.name)
	}
	for _, gl := range m.globals {
		p.globals = append(p.globals, gl.name)
	}
	if m.synthesized != "" {
		sum := sha256.Sum256([]byte(m.synthesized))
		p.synthesizedSHA256 = hex.EncodeToString(sum[:])
	}
	projHash := sha256.New()
	if cfg.deviceOnly {
		fmt.Fprintf(projHash, "%d\x00%s", len(deviceOnlyPreamble), deviceOnlyPreamble)
		for _, h := range deviceStdHeaders() {
			fmt.Fprintf(projHash, "%s\x00%d\x00%s", h[0], len(h[1]), h[1])
		}
	}
	for _, name := range m.files {
		b, err := os.ReadFile(filepath.Join(cfg.dir, filepath.FromSlash(name)))
		if err != nil {
			return provenanceData{}, err
		}
		sum := sha256.Sum256(b)
		var projected projection
		once := false
		if cfg.deviceOnly {
			f, ok := m.projected[name]
			if ok && f.digest != sum {
				return provenanceData{}, fmt.Errorf("%s changed during generation", name)
			}
			if !ok {
				f = filterCUDA(string(b), nil)
			}
			projected = f
			once = hasPragmaOnce(f.text)
			fmt.Fprintf(projHash, "%s\x00%t\x00%d\x00%s", name, once, len(f.text), f.text)
		}
		p.files = append(p.files, fileDigest{
			path: name, spans: projected.spans, insertions: projected.insertions, once: once,
			bytes:  len(b),
			sha256: hex.EncodeToString(sum[:]),
		})
	}
	if cfg.deviceOnly {
		p.projectionSHA256 = hex.EncodeToString(projHash.Sum(nil))
	}
	p.moduleSHA256 = hashProvenance(p)
	return p, nil
}

func hashProvenance(p provenanceData) string {
	h := sha256.New()
	writeStr := func(tag, v string) {
		fmt.Fprintf(h, "%s\x00%d\x00%s\x00", tag, len(v), v)
	}
	writeList := func(tag string, xs []string) {
		fmt.Fprintf(h, "%s\x00%d\x00", tag, len(xs))
		for _, x := range xs {
			fmt.Fprintf(h, "%d\x00%s\x00", len(x), x)
		}
	}
	writeStr("schema", provenanceSchema)
	writeStr("source", p.source)
	writeStr("parse_arch", p.parseArch)
	writeStr("output_kind", p.outputKind)
	writeStr("std", p.std)
	if p.defaultDevice {
		writeStr("default_device", "1")
	} else {
		writeStr("default_device", "0")
	}
	if p.deviceOnly {
		writeStr("device_only", "1")
	}
	writeList("defines", p.defines)
	writeList("nvrtc_flags", p.nvrtcFlags)
	writeList("includes", p.includes)
	writeList("globals", p.globals)
	writeList("unions", p.unions)
	writeList("nullable", p.nullable)
	writeStr("projection_sha256", p.projectionSHA256)
	writeList("kernels", p.kernels)
	writeStr("synthesized_sha256", p.synthesizedSHA256)
	writeStr("files_sha256", p.filesSHA256)
	fmt.Fprintf(h, "files\x00%d\x00", len(p.files))
	for _, f := range p.files {
		fmt.Fprintf(h, "%d\x00%s\x00%d\x00%s\x00", len(f.path), f.path, f.bytes, f.sha256)
	}
	return hex.EncodeToString(h.Sum(nil))
}

// detectExternSharedKernels scans stripped CUDA C++ source for __global__
// function definitions whose brace-delimited body contains "extern __shared__".
func detectExternSharedKernels(src string) map[string]bool {
	clean := stripCommentsAndStrings(src)
	out := make(map[string]bool)
	i := 0
	for i < len(clean) {
		idx := strings.Index(clean[i:], "__global__")
		if idx < 0 {
			break
		}
		pos := i + idx
		// Ensure word boundary around __global__.
		if pos > 0 && isIdentChar(clean[pos-1]) {
			i = pos + len("__global__")
			continue
		}
		after := pos + len("__global__")
		if after < len(clean) && isIdentChar(clean[after]) {
			i = after
			continue
		}
		// Scan forward to either ';' (prototype) or '{' (definition), tracking '(' ')'
		// for __launch_bounds__(...) and parameter lists.
		paren := 0
		openParenBeforeBrace := -1
		j := after
		foundBrace := false
		isPrototype := false
		for j < len(clean) && !foundBrace && !isPrototype {
			switch clean[j] {
			case '(':
				if paren == 0 {
					if id := lastIdentifierBefore(clean[after:j]); id != "__attribute__" && id != "__launch_bounds__" && id != "alignas" && id != "__align__" {
						openParenBeforeBrace = j
					}
				}
				paren++
			case ')':
				if paren > 0 {
					paren--
				}
			case ';':
				if paren == 0 {
					isPrototype = true
				}
			case '{':
				if paren == 0 {
					foundBrace = true
					continue
				}
			}
			j++
		}
		if isPrototype {
			i = j
			continue
		}
		if !foundBrace || openParenBeforeBrace < 0 {
			i = after
			continue
		}
		name := lastIdentifierBefore(clean[after:openParenBeforeBrace])
		// Find matching '}' for body starting at j.
		depth := 1
		bodyStart := j + 1
		j++
		for j < len(clean) && depth > 0 {
			switch clean[j] {
			case '{':
				depth++
			case '}':
				depth--
			}
			j++
		}
		body := clean[bodyStart : j-1]
		if name != "" && hasExternSharedDecl(body) {
			out[name] = true
		}
		i = j
	}
	return out
}

func isIdentChar(b byte) bool {
	return 'a' <= b && b <= 'z' || 'A' <= b && b <= 'Z' || '0' <= b && b <= '9' || b == '_'
}

func lastIdentifierBefore(s string) string {
	end := len(s)
	for end > 0 && !isIdentChar(s[end-1]) {
		end--
	}
	start := end
	for start > 0 && isIdentChar(s[start-1]) {
		start--
	}
	return s[start:end]
}

func hasExternSharedDecl(body string) bool {
	// Tokenize words in body and look for "extern" followed on the same
	// statement (before ';') by "__shared__".
	for stmt := range strings.SplitSeq(body, ";") {
		words := fieldsIdent(stmt)
		externPos := -1
		for idx, w := range words {
			if w == "extern" {
				externPos = idx
			} else if w == "__shared__" && externPos >= 0 {
				return true
			}
		}
	}
	return false
}

func fieldsIdent(s string) []string {
	var out []string
	i := 0
	for i < len(s) {
		for i < len(s) && !isIdentChar(s[i]) {
			i++
		}
		start := i
		for i < len(s) && isIdentChar(s[i]) {
			i++
		}
		if i > start {
			out = append(out, s[start:i])
		}
	}
	return out
}

func stripCommentsAndStrings(src string) string {
	b := make([]byte, 0, len(src))
	i := 0
	for i < len(src) {
		if i+1 < len(src) && src[i] == '/' && src[i+1] == '/' {
			i += 2
			for i < len(src) && src[i] != '\n' {
				i++
			}
			continue
		}
		if i+1 < len(src) && src[i] == '/' && src[i+1] == '*' {
			i += 2
			for i+1 < len(src) && !(src[i] == '*' && src[i+1] == '/') {
				if src[i] == '\n' {
					b = append(b, '\n')
				}
				i++
			}
			i += 2
			b = append(b, ' ')
			continue
		}
		if src[i] == '"' || src[i] == '\'' {
			quote := src[i]
			b = append(b, ' ')
			i++
			for i < len(src) && src[i] != quote {
				if src[i] == '\\' && i+1 < len(src) {
					i += 2
					continue
				}
				i++
			}
			i++
			continue
		}
		b = append(b, src[i])
		i++
	}
	return string(b)
}

func collectInstantiations(src string, cliSpecs []string) ([]instantiationSpec, error) {
	fileInsts, err := extractSourceInstantiations(src)
	if err != nil {
		return nil, err
	}
	all := make([]instantiationSpec, 0, len(fileInsts)+len(cliSpecs))
	all = append(all, fileInsts...)
	for _, raw := range cliSpecs {
		spec, err := parseInstantiateSpec(raw)
		if err != nil {
			return nil, fmt.Errorf("-instantiate: %w", err)
		}
		all = append(all, spec)
	}
	seenAlias := make(map[string]string, len(all))
	for _, spec := range all {
		if prev, ok := seenAlias[spec.alias]; ok {
			return nil, fmt.Errorf("duplicate template instantiation alias %q (%s and %s)", spec.alias, prev, spec.expr)
		}
		seenAlias[spec.alias] = spec.expr
	}
	return all, nil
}

func (b *binder) probeIndex(c libclang.Cursor, prefix string) (int, bool) {
	index, ok := strings.CutPrefix(c.Spelling(), prefix)
	if !ok {
		return 0, false
	}
	n, err := strconv.Atoi(index)
	if err != nil || n < 0 || n >= len(b.instSpecs) || strconv.Itoa(n) != index {
		return 0, false
	}
	file, _, _ := c.Location()
	return n, filepath.Clean(file) == filepath.Clean(b.mainPath)
}

func (b *binder) kernelsNone() bool {
	return len(b.cfg.kernels) == 1 && b.cfg.kernels[0] == "none"
}

func (b *binder) globalsNone() bool {
	return len(b.cfg.globals) == 1 && b.cfg.globals[0] == "none"
}

func (b *binder) macrosNone() bool {
	return len(b.cfg.macros) == 1 && b.cfg.macros[0] == "none"
}

func (b *binder) hasInstantiationFor(qname string) bool {
	for _, spec := range b.instSpecs {
		if spec.base == qname || strings.HasSuffix(qname, "::"+spec.base) {
			return true
		}
	}
	return false
}

func parmDeclsOf(c libclang.Cursor) []libclang.Cursor {
	var out []libclang.Cursor
	for _, ch := range c.Children() {
		if ch.Kind() == libclang.ParmDecl {
			out = append(out, ch)
		}
	}
	return out
}

// The address probe selects a specialization. Stop at the outer declaration
// reference so a template argument cannot supply a different function.
func referencedTemplate(c libclang.Cursor) libclang.Cursor {
	if c.Kind() == libclang.DeclRefExpr {
		if f := c.Referenced(); !f.IsNull() && f.Kind() == libclang.FunctionDecl {
			return f.Template()
		}
		return libclang.Cursor{}
	}
	for _, child := range c.Children() {
		if t := referencedTemplate(child); !t.IsNull() {
			return t
		}
	}
	return libclang.Cursor{}
}

func (b *binder) findTemplate(probe libclang.Cursor) (libclang.Cursor, string, error) {
	if probe.IsNull() {
		return libclang.Cursor{}, "", fmt.Errorf("missing template address probe")
	}
	tmpl := referencedTemplate(probe)
	if tmpl.IsNull() {
		return libclang.Cursor{}, "", fmt.Errorf("cannot resolve specialization to its function template")
	}
	var selected decl
	for _, d := range b.templates[tmpl.Spelling()] {
		if !tmpl.SameEntity(d.c) {
			continue
		}
		if selected.c.IsNull() {
			selected = d
			continue
		}
		a, b := selected.c.RawComment(), d.c.RawComment()
		if hasLaunchContract(a) && hasLaunchContract(b) && a != b {
			return libclang.Cursor{}, "", fmt.Errorf("template %s has different contracts at %s and %s", d.name, location(selected.c), location(d.c))
		}
		if !hasLaunchContract(a) {
			selected = d
		}
	}
	if selected.c.IsNull() {
		return libclang.Cursor{}, "", fmt.Errorf("cannot find declaration of template %s", tmpl.Spelling())
	}
	return selected.c, selected.name, nil
}

func joinComments(a, b string) string {
	a, b = strings.TrimSpace(a), strings.TrimSpace(b)
	switch {
	case a == "":
		return b
	case b == "":
		return a
	default:
		return a + "\n" + b
	}
}

func shortQualified(name string) string {
	if lt := strings.IndexByte(name, '<'); lt >= 0 {
		name = name[:lt]
	}
	if idx := strings.LastIndex(name, "::"); idx >= 0 {
		return name[idx+2:]
	}
	return name
}

func kernelMatchesSelector(k *kernel, sel string) bool {
	if k.name == sel || k.alias == sel || k.method == sel {
		return true
	}
	if k.templateBase != "" && (k.templateBase == sel || shortQualified(k.templateBase) == sel) {
		return true
	}
	return false
}

func (b *binder) resolveSharedKernels() error {
	for _, k := range b.m.kernels {
		if hasSharedDirective(k.rawComment) {
			k.shared = true
		}
	}
	var errs []error
	for _, sel := range b.cfg.shared {
		switch sel {
		case "*":
			matchedSIMT := 0
			for _, k := range b.m.kernels {
				if !k.tile {
					k.shared = true
					matchedSIMT++
				}
			}
			if matchedSIMT == 0 {
				errs = append(errs, fmt.Errorf("-shared=*: module has no SIMT (__global__) kernels"))
			}
		case "auto":
			autoShared := make(map[string]bool)
			for _, rel := range b.m.files {
				data, err := os.ReadFile(filepath.Join(b.cfg.dir, filepath.FromSlash(rel)))
				if err != nil {
					errs = append(errs, err)
					continue
				}
				for name := range detectExternSharedKernels(string(data)) {
					autoShared[name] = true
				}
			}
			for _, k := range b.m.kernels {
				if k.tile {
					continue
				}
				base := shortQualified(k.name)
				if k.templateBase != "" {
					base = shortQualified(k.templateBase)
				}
				if autoShared[base] {
					k.shared = true
				}
			}
		default:
			matched := 0
			for _, k := range b.m.kernels {
				if kernelMatchesSelector(k, sel) {
					if k.tile {
						errs = append(errs, fmt.Errorf("-shared: kernel %s is __tile_global__ and does not take SIMT dynamic shared memory", k.name))
						matched++
						continue
					}
					k.shared = true
					matched++
				}
			}
			if matched == 0 {
				errs = append(errs, fmt.Errorf("-shared: no kernel %s", sel))
			}
		}
	}
	return errors.Join(errs...)
}

func (b *binder) resolveAllowFPAtomic() error {
	for _, k := range b.m.kernels {
		if hasAllowFPAtomicDirective(k.rawComment) {
			k.allowFPAtomic = true
		}
	}
	var errs []error
	for _, sel := range b.cfg.allowFPAtomic {
		if sel == "*" {
			for _, k := range b.m.kernels {
				k.allowFPAtomic = true
			}
			continue
		}
		matched := 0
		for _, k := range b.m.kernels {
			if kernelMatchesSelector(k, sel) {
				k.allowFPAtomic = true
				matched++
			}
		}
		if matched == 0 {
			errs = append(errs, fmt.Errorf("-allow-fp-atomic: no kernel %s", sel))
		}
	}
	return errors.Join(errs...)
}
