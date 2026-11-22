package astedit

import (
	"bytes"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"

	"github.com/tmc/lib/treesitter"
)

// Sentinel errors returned by this package. Callers should inspect them
// with [errors.Is].
var (
	ErrUnavailable         = errors.New("astedit: tree-sitter unavailable")
	ErrUnsupportedLanguage = errors.New("astedit: unsupported language")
	ErrSymbolNotFound      = errors.New("astedit: symbol not found")
	ErrAmbiguousSymbol     = errors.New("astedit: ambiguous symbol")
	ErrNoBody              = errors.New("astedit: symbol has no body")
	ErrInvalidNodeID       = errors.New("astedit: invalid node id")
	ErrOverlappingEdits    = errors.New("astedit: overlapping edits")
	ErrAnchorMismatch      = errors.New("astedit: expected text does not match")
	ErrMatchCountMismatch  = errors.New("astedit: unexpected query match count")
	ErrSyntaxError         = errors.New("astedit: edit introduced syntax errors")
	ErrSignatureDrift      = errors.New("astedit: locked CUDA signature changed")
)

// DefaultMaxMatches is the default match cap used by [QueryOutline] when
// maxMatches <= 0.
const DefaultMaxMatches = 256

// SupportedLanguages returns the canonical language names supported by
// this package in sorted order.
func SupportedLanguages() []string {
	return []string{"c", "cpp", "cuda", "go"}
}

// canonicalLanguage normalizes common language aliases to a grammar name
// accepted by [treesitter.FindLanguage].
func canonicalLanguage(lang string) (string, error) {
	switch strings.ToLower(strings.TrimSpace(lang)) {
	case "c":
		return "c", nil
	case "cpp", "c++", "cc", "cxx", "hpp", "hh":
		return "cpp", nil
	case "cuda", "cu", "cuh":
		return "cuda", nil
	case "go", "golang":
		return "go", nil
	default:
		return "", fmt.Errorf("language %q: %w", lang, ErrUnsupportedLanguage)
	}
}

// LanguageLoader resolves a canonical grammar name ("c", "cpp", "cuda",
// or "go") to a loaded tree-sitter [treesitter.Language].
type LanguageLoader interface {
	LoadLanguage(name string) (*treesitter.Language, error)
}

// LanguageLoaderFunc adapts a function to a [LanguageLoader].
type LanguageLoaderFunc func(name string) (*treesitter.Language, error)

// LoadLanguage calls f(name).
func (f LanguageLoaderFunc) LoadLanguage(name string) (*treesitter.Language, error) {
	return f(name)
}

// DefaultLoader returns a [LanguageLoader] backed by [treesitter.FindLanguage].
// If libtree-sitter or the requested grammar is not installed, LoadLanguage
// returns an error wrapping [ErrUnavailable].
func DefaultLoader() LanguageLoader {
	return defaultLoader{}
}

type defaultLoader struct{}

func (defaultLoader) LoadLanguage(name string) (*treesitter.Language, error) {
	canon, err := canonicalLanguage(name)
	if err != nil {
		return nil, err
	}
	if err := ensureLibrary(); err != nil {
		return nil, fmt.Errorf("load %s: %w: %w", canon, ErrUnavailable, err)
	}
	lang, err := treesitter.FindLanguage(canon)
	if err != nil {
		return nil, fmt.Errorf("load %s grammar: %w: %w", canon, ErrUnavailable, err)
	}
	return lang, nil
}

var (
	libProbeOnce sync.Once
	libProbePath string
)

// ensureLibrary loads libtree-sitter via [treesitter.Load], falling back
// to pkg-config or HOMEBREW_PREFIX when TREE_SITTER_LIB_PATH is unset and
// the default search path does not contain the library.
func ensureLibrary() error {
	if treesitter.Loaded() {
		return nil
	}
	err := treesitter.Load("")
	if err == nil {
		return nil
	}
	if os.Getenv("TREE_SITTER_LIB_PATH") != "" || os.Getenv("CODEGEN_SKIP_BINDINGS") != "" {
		return err
	}
	libProbeOnce.Do(func() {
		libProbePath = findLibraryFallback()
	})
	if libProbePath != "" {
		if err2 := treesitter.Load(libProbePath); err2 == nil {
			return nil
		}
	}
	return err
}

func findLibraryFallback() string {
	var names []string
	switch runtime.GOOS {
	case "darwin":
		names = []string{"libtree-sitter.0.dylib", "libtree-sitter.dylib"}
	case "linux":
		names = []string{"libtree-sitter.so.0", "libtree-sitter.so"}
	default:
		return ""
	}
	var dirs []string
	if prefix := os.Getenv("HOMEBREW_PREFIX"); prefix != "" {
		dirs = append(dirs, filepath.Join(prefix, "lib"))
	}
	if home, err := os.UserHomeDir(); err == nil {
		dirs = append(dirs, filepath.Join(home, ".local", "homebrew", "lib"))
	}
	if exe, err := exec.LookPath("pkg-config"); err == nil {
		if out, err := exec.Command(exe, "--variable=libdir", "tree-sitter").Output(); err == nil {
			if dir := strings.TrimSpace(string(out)); dir != "" {
				dirs = append(dirs, dir)
			}
		}
	}
	for _, dir := range dirs {
		for _, name := range names {
			candidate := filepath.Join(dir, name)
			if fi, err := os.Stat(candidate); err == nil && !fi.IsDir() {
				return candidate
			}
		}
	}
	return ""
}

// Editor performs structural AST queries and edits using a configured
// [LanguageLoader]. The zero value uses [DefaultLoader].
type Editor struct {
	Loader LanguageLoader
}

// New returns an [Editor] using loader, or [DefaultLoader] when loader is nil.
func New(loader LanguageLoader) *Editor {
	if loader == nil {
		loader = DefaultLoader()
	}
	return &Editor{Loader: loader}
}

func (e *Editor) loader() LanguageLoader {
	if e != nil && e.Loader != nil {
		return e.Loader
	}
	return DefaultLoader()
}

var defaultEditor = &Editor{}

// NodeSummary describes one AST node in a parsed source file.
//
// ID is a deterministic child-index path from the tree root (such as "0.2.1",
// or "root" for the root node) valid for the exact source bytes that produced
// it. StartLine and EndLine are 1-based inclusive line numbers.
type NodeSummary struct {
	ID        string `json:"id"`
	Kind      string `json:"kind"`
	Name      string `json:"name,omitempty"`
	StartLine int    `json:"start_line"`
	EndLine   int    `json:"end_line"`
	StartByte int    `json:"start_byte"`
	EndByte   int    `json:"end_byte"`
	Preview   string `json:"preview"`
}

// QueryCapture is one named capture within a [QueryMatch].
type QueryCapture struct {
	Name string      `json:"name"`
	Node NodeSummary `json:"node"`
}

// QueryMatch is one match returned by [QueryOutline].
type QueryMatch struct {
	Pattern  int            `json:"pattern"`
	Captures []QueryCapture `json:"captures"`
}

// SymbolSlice is the source slice extracted by [ReadSymbol].
type SymbolSlice struct {
	Symbol string      `json:"symbol"`
	Part   string      `json:"part"` // "whole" or "body"
	Node   NodeSummary `json:"node"`
	Text   string      `json:"text"`
}

// EditOp identifies an edit operation for [Apply].
type EditOp string

// Edit operations supported by [Apply].
const (
	ReplaceNode       EditOp = "replace_node"
	InsertBeforeNode  EditOp = "insert_before_node"
	InsertAfterNode   EditOp = "insert_after_node"
	ReplaceSymbolBody EditOp = "replace_symbol_body"
	ReplaceQueryMatch EditOp = "replace_query_match"
	ReplaceText       EditOp = "replace_text"
	ReplaceLines      EditOp = "replace_lines"
)

// Edit describes a single structural or line-anchored edit for [Apply].
type Edit struct {
	Op EditOp `json:"op"`

	// NodeID targets a node by its [NodeSummary.ID] for ReplaceNode,
	// InsertBeforeNode, and InsertAfterNode.
	NodeID string `json:"node_id,omitempty"`

	// Symbol names the function, kernel, or method for ReplaceSymbolBody.
	Symbol string `json:"symbol,omitempty"`

	// Query is a tree-sitter S-expression for ReplaceQueryMatch.
	Query string `json:"query,omitempty"`

	// Capture selects which capture name in Query to replace. When empty,
	// the first capture in each match is replaced.
	Capture string `json:"capture,omitempty"`

	// ExpectMatches guards ReplaceQueryMatch. When > 0, the query must match
	// exactly ExpectMatches spans; when 0, at least one span must match.
	ExpectMatches int `json:"expect_matches,omitempty"`

	// StartLine and EndLine are 1-based inclusive line numbers for ReplaceLines.
	StartLine int `json:"start_line,omitempty" jsonschema:"1-based inclusive line for replace_lines"`
	EndLine   int `json:"end_line,omitempty" jsonschema:"1-based inclusive line for replace_lines"`

	// ExpectedOld anchors ReplaceLines against the current lines and, when
	// non-empty on replacement ops, verifies the existing target text.
	ExpectedOld string `json:"expected_old,omitempty"`

	// NewText is the replacement or inserted text.
	NewText string `json:"new_text"`
}

// SyntaxGate controls how [Apply] handles syntax errors after an edit.
type SyntaxGate string

const (
	GateStrict SyntaxGate = "strict"
	GateWarn   SyntaxGate = "warn"
	GateOff    SyntaxGate = "off"
)

// ApplyOptions configures [Apply].
type ApplyOptions struct {
	// SyntaxGate controls post-edit syntax error handling. The zero value
	// defaults to [GateStrict].
	SyntaxGate SyntaxGate

	// AllowSyntaxError permits edits introducing new syntax errors even when
	// SyntaxGate is [GateStrict].
	AllowSyntaxError bool

	// LockedCUDAEntries, when non-empty, verifies with [CheckCUDASignatureLock]
	// that the named __global__ CUDA kernels keep their signature intact.
	LockedCUDAEntries []string

	// DiffPath sets the filename shown in unified diff headers (defaults to "file").
	DiffPath string
}

// SyntaxError describes a syntax error or missing token reported by tree-sitter.
type SyntaxError struct {
	Kind      string `json:"kind"`
	StartLine int    `json:"start_line"`
	EndLine   int    `json:"end_line"`
	StartCol  int    `json:"start_col"`
	EndCol    int    `json:"end_col"`
	StartByte int    `json:"start_byte"`
	EndByte   int    `json:"end_byte"`
	Snippet   string `json:"snippet,omitempty"`
}

// ApplyResult is returned by [Apply].
type ApplyResult struct {
	NewSource     []byte             `json:"new_source"`
	ChangedRanges []treesitter.Range `json:"changed_ranges,omitempty"`
	SyntaxErrors  []SyntaxError      `json:"syntax_errors,omitempty"`
	Diff          string             `json:"diff"`
}

// Outline extracts structural nodes (functions, CUDA kernels, structs/types,
// #define directives, loops, and top-level declarations) from src.
func Outline(lang string, src []byte) ([]NodeSummary, error) {
	return defaultEditor.Outline(lang, src)
}

// QueryOutline runs a bounded S-expression query over src and returns matching
// nodes with deterministic IDs and spans.
func QueryOutline(lang string, src []byte, query string, maxMatches int) ([]QueryMatch, error) {
	return defaultEditor.QueryOutline(lang, src, query, maxMatches)
}

// ReadSymbol extracts a named symbol from src. part must be "", "whole", or
// "body".
func ReadSymbol(lang string, src []byte, symbol string, part string) (SymbolSlice, error) {
	return defaultEditor.ReadSymbol(lang, src, symbol, part)
}

// Apply atomically applies non-overlapping edits to src, runs an incremental
// tree-sitter reparse, enforces opts.SyntaxGate, and returns the updated source,
// changed ranges, syntax errors, and unified diff.
func Apply(lang string, src []byte, edits []Edit, opts ApplyOptions) (ApplyResult, error) {
	return defaultEditor.Apply(lang, src, edits, opts)
}

func (e *Editor) parse(lang string, src []byte) (string, *treesitter.Language, *treesitter.Parser, *treesitter.Tree, error) {
	canon, err := canonicalLanguage(lang)
	if err != nil {
		return "", nil, nil, nil, err
	}
	tsLang, err := e.loader().LoadLanguage(canon)
	if err != nil {
		return "", nil, nil, nil, err
	}
	if tsLang == nil {
		return "", nil, nil, nil, fmt.Errorf("load %s: %w: nil language", canon, ErrUnavailable)
	}
	p, err := treesitter.NewParser()
	if err != nil {
		return "", nil, nil, nil, fmt.Errorf("new parser: %w: %w", ErrUnavailable, err)
	}
	if err := p.SetLanguage(tsLang); err != nil {
		p.Close()
		return "", nil, nil, nil, fmt.Errorf("set language %s: %w", canon, err)
	}
	tree, err := p.Parse(src, nil)
	if err != nil {
		p.Close()
		return "", nil, nil, nil, fmt.Errorf("parse %s: %w", canon, err)
	}
	return canon, tsLang, p, tree, nil
}

// Outline extracts structural nodes from src using e's language loader.
func (e *Editor) Outline(lang string, src []byte) ([]NodeSummary, error) {
	canon, _, p, tree, err := e.parse(lang, src)
	if err != nil {
		return nil, err
	}
	defer p.Close()
	defer tree.Close()

	var out []NodeSummary
	var path []int
	walkOutline(canon, tree.RootNode(), true, &path, &out)
	return out, nil
}

func walkOutline(lang string, n treesitter.Node, topLevel bool, path *[]int, out *[]NodeSummary) {
	if n.IsNull() {
		return
	}
	count := n.ChildCount()
	for i := 0; i < count; i++ {
		c := n.Child(i)
		if !c.IsNamed() {
			continue
		}
		*path = append(*path, i)
		include, name, descend, childTop := classifyOutlineNode(lang, c, topLevel)
		if include {
			*out = append(*out, summarizeNode(c, formatPath(*path), name))
		}
		if descend {
			walkOutline(lang, c, childTop, path, out)
		}
		*path = (*path)[:len(*path)-1]
	}
}

// classifyOutlineNode decides whether n belongs in Outline, its display name,
// whether to recurse into its children, and whether its children are considered
// top-level declarations.
func classifyOutlineNode(lang string, n treesitter.Node, topLevel bool) (include bool, name string, descend bool, childTop bool) {
	kind := n.Type()
	if lang == "go" {
		switch kind {
		case "function_declaration":
			return true, goNodeName(n), true, false
		case "method_declaration":
			return true, goNodeName(n), true, false
		case "type_declaration":
			// Emit each type_spec/type_alias child individually.
			return false, "", true, topLevel
		case "type_spec", "type_alias":
			return true, goNodeName(n), false, false
		case "const_declaration", "var_declaration":
			if topLevel {
				return true, goVarConstName(n), false, false
			}
			return false, "", false, false
		case "for_statement":
			return true, "", true, false
		default:
			return false, "", true, false
		}
	}

	// C / C++ / CUDA
	switch kind {
	case "template_declaration":
		inner := templateInnerNode(n)
		if !inner.IsNull() {
			name := cNodeName(inner)
			return true, name, true, false
		}
		return true, "", true, false
	case "function_definition":
		// If this function_definition is the direct inner node of a
		// template_declaration, the template_declaration already recorded it;
		// still descend into its body to pick up loops.
		if p := n.Parent(); !p.IsNull() && p.Type() == "template_declaration" {
			return false, "", true, false
		}
		return true, cNodeName(n), true, false
	case "struct_specifier", "class_specifier", "union_specifier", "enum_specifier":
		hasBody := !cTypeBody(n).IsNull()
		if !hasBody {
			return false, "", false, false
		}
		// Avoid duplicating when directly wrapped by template_declaration or
		// type_definition (which already emits the typedef name).
		if p := n.Parent(); !p.IsNull() && (p.Type() == "template_declaration" || p.Type() == "type_definition") {
			return false, "", true, false
		}
		return true, cNodeName(n), true, false
	case "type_definition", "alias_declaration":
		if p := n.Parent(); !p.IsNull() && p.Type() == "template_declaration" {
			return false, "", false, false
		}
		return true, cNodeName(n), false, false
	case "namespace_definition":
		return true, cNodeName(n), true, true
	case "linkage_specification":
		// extern "C" { ... } or extern "C" __global__ void ...
		return false, "", true, topLevel
	case "declaration_list":
		// Body of namespace_definition or linkage_specification.
		return false, "", true, topLevel
	case "preproc_def", "preproc_function_def":
		return true, cNodeName(n), false, false
	case "preproc_if", "preproc_ifdef", "preproc_else", "preproc_elif", "preproc_elifdef":
		return false, "", true, topLevel
	case "for_statement", "for_range_loop", "while_statement", "do_statement":
		return true, "", true, false
	case "declaration":
		if !topLevel {
			return false, "", true, false
		}
		if p := n.Parent(); !p.IsNull() && p.Type() == "template_declaration" {
			return false, "", false, false
		}
		// A bare "struct Foo { ... };" is parsed as a declaration containing
		// a struct_specifier with a body and no declarator; let the specifier
		// represent it without duplication.
		if n.ChildByFieldName("declarator").IsNull() && hasTypedBodyChild(n) {
			return false, "", true, false
		}
		return true, cNodeName(n), true, false
	default:
		return false, "", true, false
	}
}

func hasTypedBodyChild(n treesitter.Node) bool {
	for c := range n.NamedChildren() {
		switch c.Type() {
		case "struct_specifier", "class_specifier", "union_specifier", "enum_specifier":
			if !cTypeBody(c).IsNull() {
				return true
			}
		}
	}
	return false
}

func templateInnerNode(n treesitter.Node) treesitter.Node {
	for c := range n.NamedChildren() {
		switch c.Type() {
		case "function_definition", "declaration", "struct_specifier", "class_specifier", "alias_declaration", "type_definition", "template_declaration":
			return c
		}
	}
	return treesitter.Node{}
}

func cTypeBody(n treesitter.Node) treesitter.Node {
	if b := n.ChildByFieldName("body"); !b.IsNull() {
		return b
	}
	for c := range n.NamedChildren() {
		switch c.Type() {
		case "field_declaration_list", "enumerator_list":
			return c
		}
	}
	return treesitter.Node{}
}

func goNodeName(n treesitter.Node) string {
	switch n.Type() {
	case "function_declaration", "type_spec", "type_alias":
		return strings.TrimSpace(string(n.ChildByFieldName("name").Text()))
	case "method_declaration":
		name := strings.TrimSpace(string(n.ChildByFieldName("name").Text()))
		recv := goReceiverTypeName(n.ChildByFieldName("receiver"))
		if recv != "" && name != "" {
			return recv + "." + name
		}
		return name
	}
	return ""
}

func goReceiverTypeName(recv treesitter.Node) string {
	if recv.IsNull() {
		return ""
	}
	for c := range recv.Descendants() {
		switch c.Type() {
		case "type_identifier":
			return strings.TrimSpace(string(c.Text()))
		}
	}
	return ""
}

func goVarConstName(n treesitter.Node) string {
	var names []string
	for c := range n.NamedChildren() {
		if c.Type() == "const_spec" || c.Type() == "var_spec" {
			if name := c.ChildByFieldName("name"); !name.IsNull() {
				names = append(names, strings.TrimSpace(string(name.Text())))
			}
		}
	}
	return strings.Join(names, ", ")
}

func cNodeName(n treesitter.Node) string {
	if n.IsNull() {
		return ""
	}
	switch n.Type() {
	case "template_declaration":
		return cNodeName(templateInnerNode(n))
	case "function_definition", "declaration":
		return extractCDeclaratorName(n.ChildByFieldName("declarator"))
	case "type_definition":
		if d := n.ChildByFieldName("declarator"); !d.IsNull() {
			if name := extractCDeclaratorName(d); name != "" {
				return name
			}
		}
		// Fallback: last type_identifier child.
		var last string
		for c := range n.NamedChildren() {
			if c.Type() == "type_identifier" {
				last = strings.TrimSpace(string(c.Text()))
			}
		}
		return last
	case "alias_declaration":
		return strings.TrimSpace(string(n.ChildByFieldName("name").Text()))
	case "struct_specifier", "class_specifier", "union_specifier", "enum_specifier", "namespace_definition", "preproc_def", "preproc_function_def":
		return strings.TrimSpace(string(n.ChildByFieldName("name").Text()))
	default:
		if name := n.ChildByFieldName("name"); !name.IsNull() {
			return strings.TrimSpace(string(name.Text()))
		}
		return ""
	}
}

func extractCDeclaratorName(n treesitter.Node) string {
	if n.IsNull() {
		return ""
	}
	switch n.Type() {
	case "identifier", "field_identifier", "type_identifier", "operator_name", "destructor_name":
		return strings.TrimSpace(string(n.Text()))
	case "qualified_identifier":
		return strings.TrimSpace(string(n.Text()))
	case "template_function":
		if name := n.ChildByFieldName("name"); !name.IsNull() {
			return strings.TrimSpace(string(name.Text()))
		}
	case "function_declarator", "pointer_declarator", "reference_declarator", "array_declarator", "parenthesized_declarator", "init_declarator", "attributed_declarator":
		if d := n.ChildByFieldName("declarator"); !d.IsNull() {
			return extractCDeclaratorName(d)
		}
	}
	// Fallback: inspect named children.
	for c := range n.NamedChildren() {
		if name := extractCDeclaratorName(c); name != "" {
			return name
		}
	}
	return ""
}

// QueryOutline runs a bounded S-expression query over src using e's loader.
func (e *Editor) QueryOutline(lang string, src []byte, query string, maxMatches int) ([]QueryMatch, error) {
	if strings.TrimSpace(query) == "" {
		return nil, errors.New("astedit: empty query")
	}
	limit := maxMatches
	if limit <= 0 {
		limit = DefaultMaxMatches
	}
	canon, tsLang, p, tree, err := e.parse(lang, src)
	if err != nil {
		return nil, err
	}
	defer p.Close()
	defer tree.Close()

	q, err := treesitter.NewQuery(tsLang, query)
	if err != nil {
		return nil, fmt.Errorf("compile query: %w", err)
	}
	defer q.Close()

	var out []QueryMatch
	for m := range q.Matches(tree.RootNode()) {
		if len(out) >= limit {
			break
		}
		qm := QueryMatch{
			Pattern:  m.Pattern,
			Captures: make([]QueryCapture, len(m.Captures)),
		}
		for i, cap := range m.Captures {
			name := symbolNameForNode(canon, cap.Node)
			qm.Captures[i] = QueryCapture{
				Name: cap.Name,
				Node: summarizeNode(cap.Node, nodeID(cap.Node), name),
			}
		}
		out = append(out, qm)
	}
	return out, nil
}

func symbolNameForNode(lang string, n treesitter.Node) string {
	if lang == "go" {
		return goNodeName(n)
	}
	return cNodeName(n)
}

// ReadSymbol extracts a named symbol (whole declaration or body) from src.
func (e *Editor) ReadSymbol(lang string, src []byte, symbol string, part string) (SymbolSlice, error) {
	normPart, err := normalizePart(part)
	if err != nil {
		return SymbolSlice{}, err
	}
	if strings.TrimSpace(symbol) == "" {
		return SymbolSlice{}, errors.New("astedit: empty symbol name")
	}
	canon, _, p, tree, err := e.parse(lang, src)
	if err != nil {
		return SymbolSlice{}, err
	}
	defer p.Close()
	defer tree.Close()

	target, err := findSymbolNode(canon, tree.RootNode(), symbol)
	if err != nil {
		return SymbolSlice{}, err
	}
	node := target
	if normPart == "body" {
		body := symbolBodyNode(canon, target)
		if body.IsNull() {
			return SymbolSlice{}, fmt.Errorf("symbol %q: %w", symbol, ErrNoBody)
		}
		node = body
	}
	return SymbolSlice{
		Symbol: symbol,
		Part:   normPart,
		Node:   summarizeNode(node, nodeID(node), symbol),
		Text:   string(node.Text()),
	}, nil
}

func normalizePart(part string) (string, error) {
	switch strings.ToLower(strings.TrimSpace(part)) {
	case "", "whole":
		return "whole", nil
	case "body":
		return "body", nil
	default:
		return "", fmt.Errorf("invalid symbol part %q (want whole or body)", part)
	}
}

type symbolCandidate struct {
	node    treesitter.Node
	exact   bool
	hasBody bool
}

func findSymbolNode(lang string, root treesitter.Node, symbol string) (treesitter.Node, error) {
	var cands []symbolCandidate
	var walk func(n treesitter.Node, topLevel bool)
	walk = func(n treesitter.Node, topLevel bool) {
		for c := range n.NamedChildren() {
			kind := c.Type()
			if lang == "go" {
				switch kind {
				case "function_declaration":
					if goNodeName(c) == symbol {
						cands = append(cands, symbolCandidate{node: c, exact: true, hasBody: !symbolBodyNode(lang, c).IsNull()})
					}
				case "method_declaration":
					full := goNodeName(c)
					bare := strings.TrimSpace(string(c.ChildByFieldName("name").Text()))
					if full == symbol {
						cands = append(cands, symbolCandidate{node: c, exact: true, hasBody: !symbolBodyNode(lang, c).IsNull()})
					} else if bare == symbol {
						cands = append(cands, symbolCandidate{node: c, exact: false, hasBody: !symbolBodyNode(lang, c).IsNull()})
					}
				case "type_declaration":
					walk(c, topLevel)
				case "type_spec", "type_alias":
					if goNodeName(c) == symbol {
						cands = append(cands, symbolCandidate{node: c, exact: true, hasBody: !symbolBodyNode(lang, c).IsNull()})
					}
				case "const_declaration", "var_declaration":
					if topLevel && goVarConstMatches(c, symbol) {
						cands = append(cands, symbolCandidate{node: c, exact: true, hasBody: false})
					}
				}
				continue
			}

			// C / C++ / CUDA
			switch kind {
			case "template_declaration":
				inner := templateInnerNode(c)
				if !inner.IsNull() && cNameMatches(cNodeName(inner), symbol) {
					cands = append(cands, symbolCandidate{
						node:    c,
						exact:   cNodeName(inner) == symbol,
						hasBody: !symbolBodyNode(lang, c).IsNull(),
					})
				}
			case "function_definition":
				if p := c.Parent(); !p.IsNull() && p.Type() == "template_declaration" {
					continue
				}
				name := cNodeName(c)
				if cNameMatches(name, symbol) {
					cands = append(cands, symbolCandidate{node: c, exact: name == symbol, hasBody: !symbolBodyNode(lang, c).IsNull()})
				}
			case "struct_specifier", "class_specifier", "union_specifier", "enum_specifier":
				name := cNodeName(c)
				if name != "" && cNameMatches(name, symbol) {
					cands = append(cands, symbolCandidate{node: c, exact: name == symbol, hasBody: !cTypeBody(c).IsNull()})
				}
			case "type_definition", "alias_declaration", "preproc_def", "preproc_function_def":
				name := cNodeName(c)
				if name != "" && name == symbol {
					cands = append(cands, symbolCandidate{node: c, exact: true, hasBody: false})
				}
			case "namespace_definition", "linkage_specification", "declaration_list",
				"preproc_if", "preproc_ifdef", "preproc_else", "preproc_elif", "preproc_elifdef":
				walk(c, topLevel)
			case "declaration":
				if topLevel {
					name := cNodeName(c)
					if name != "" && cNameMatches(name, symbol) {
						cands = append(cands, symbolCandidate{node: c, exact: name == symbol, hasBody: false})
					}
					// Also inspect nested struct/class definitions inside a declaration.
					walk(c, false)
				}
			}
		}
	}
	walk(root, true)

	if len(cands) == 0 {
		return treesitter.Node{}, fmt.Errorf("symbol %q: %w", symbol, ErrSymbolNotFound)
	}
	// Prefer exact matches over unqualified matches.
	if exact := filterCandidates(cands, func(c symbolCandidate) bool { return c.exact }); len(exact) > 0 {
		cands = exact
	}
	// Prefer definitions (nodes with a body) over forward declarations.
	if defs := filterCandidates(cands, func(c symbolCandidate) bool { return c.hasBody }); len(defs) > 0 {
		cands = defs
	}
	if len(cands) > 1 {
		return treesitter.Node{}, fmt.Errorf("symbol %q matched %d definitions: %w", symbol, len(cands), ErrAmbiguousSymbol)
	}
	return cands[0].node, nil
}

func filterCandidates(in []symbolCandidate, keep func(symbolCandidate) bool) []symbolCandidate {
	var out []symbolCandidate
	for _, c := range in {
		if keep(c) {
			out = append(out, c)
		}
	}
	return out
}

func cNameMatches(nodeName, symbol string) bool {
	if nodeName == symbol {
		return true
	}
	// Allow bare name to match a qualified C++ name like "Ns::foo".
	if idx := strings.LastIndex(nodeName, "::"); idx >= 0 && nodeName[idx+2:] == symbol {
		return true
	}
	return false
}

func goVarConstMatches(n treesitter.Node, symbol string) bool {
	for c := range n.NamedChildren() {
		if c.Type() == "const_spec" || c.Type() == "var_spec" {
			if strings.TrimSpace(string(c.ChildByFieldName("name").Text())) == symbol {
				return true
			}
		}
	}
	return false
}

func symbolBodyNode(lang string, n treesitter.Node) treesitter.Node {
	if n.IsNull() {
		return treesitter.Node{}
	}
	if lang == "go" {
		switch n.Type() {
		case "function_declaration", "method_declaration":
			return n.ChildByFieldName("body")
		case "type_spec":
			typ := n.ChildByFieldName("type")
			if !typ.IsNull() && (typ.Type() == "struct_type" || typ.Type() == "interface_type") {
				return typ
			}
		}
		return treesitter.Node{}
	}

	switch n.Type() {
	case "template_declaration":
		return symbolBodyNode(lang, templateInnerNode(n))
	case "function_definition":
		return n.ChildByFieldName("body")
	case "struct_specifier", "class_specifier", "union_specifier", "enum_specifier":
		return cTypeBody(n)
	}
	return treesitter.Node{}
}

type resolvedSpan struct {
	start     int
	end       int
	newText   string
	editIndex int
}

// Apply atomically applies edits to src using e's language loader.
func (e *Editor) Apply(lang string, src []byte, edits []Edit, opts ApplyOptions) (ApplyResult, error) {
	canon, tsLang, p, oldTree, err := e.parse(lang, src)
	if err != nil {
		return ApplyResult{}, err
	}
	defer p.Close()
	defer oldTree.Close()

	gate := opts.SyntaxGate
	if gate == "" {
		gate = GateStrict
	}
	if gate != GateStrict && gate != GateWarn && gate != GateOff {
		return ApplyResult{}, fmt.Errorf("invalid syntax gate %q", gate)
	}

	oldErrors := collectSyntaxErrors(oldTree)

	if len(edits) == 0 {
		out := bytes.Clone(src)
		return ApplyResult{
			NewSource:    out,
			SyntaxErrors: oldErrors,
		}, nil
	}

	var spans []resolvedSpan
	root := oldTree.RootNode()
	for i, ed := range edits {
		s, err := resolveEdit(canon, tsLang, root, src, ed, i)
		if err != nil {
			return ApplyResult{}, fmt.Errorf("edit[%d] (%s): %w", i, ed.Op, err)
		}
		spans = append(spans, s...)
	}

	// Sort spans by (start, end) and atomically reject any overlap.
	slices.SortFunc(spans, func(a, b resolvedSpan) int {
		if a.start != b.start {
			return a.start - b.start
		}
		if a.end != b.end {
			return a.end - b.end
		}
		return a.editIndex - b.editIndex
	})
	for i := 1; i < len(spans); i++ {
		prev, cur := spans[i-1], spans[i]
		sameZeroWidth := prev.start == prev.end && cur.start == cur.end && prev.start == cur.start
		if sameZeroWidth || prev.end > cur.start {
			return ApplyResult{}, fmt.Errorf("edits %d [%d:%d] and %d [%d:%d]: %w",
				prev.editIndex, prev.start, prev.end, cur.editIndex, cur.start, cur.end, ErrOverlappingEdits)
		}
	}

	// Build the new source in a single forward pass.
	newSrc := applySpans(src, spans)

	// Enforce optional CUDA signature lock before accepting.
	if len(opts.LockedCUDAEntries) > 0 {
		if err := e.CheckCUDASignatureLock(src, newSrc, opts.LockedCUDAEntries); err != nil {
			return ApplyResult{}, err
		}
	}

	// Apply InputEdits to oldTree in reverse offset order so earlier byte
	// offsets and points remain exact.
	for i := len(spans) - 1; i >= 0; i-- {
		s := spans[i]
		startPt := pointAt(src, s.start)
		oldEndPt := pointAt(src, s.end)
		newEndPt := advancePoint(startPt, s.newText)
		oldTree.Edit(treesitter.InputEdit{
			StartByte:   s.start,
			OldEndByte:  s.end,
			NewEndByte:  s.start + len(s.newText),
			StartPoint:  startPt,
			OldEndPoint: oldEndPt,
			NewEndPoint: newEndPt,
		})
	}

	newTree, err := p.Parse(newSrc, oldTree)
	if err != nil {
		return ApplyResult{}, fmt.Errorf("incremental reparse %s: %w", canon, err)
	}
	defer newTree.Close()

	changed := oldTree.ChangedRanges(newTree)
	newErrors := collectSyntaxErrors(newTree)

	diffPath := opts.DiffPath
	if diffPath == "" {
		diffPath = "file"
	}
	diff := unifiedDiff(diffPath, src, newSrc)

	if gate == GateStrict && !opts.AllowSyntaxError && hasNewSyntaxErrors(oldErrors, newErrors) {
		return ApplyResult{
			ChangedRanges: changed,
			SyntaxErrors:  newErrors,
			Diff:          diff,
		}, fmt.Errorf("%d syntax error(s) after edit: %w", len(newErrors), ErrSyntaxError)
	}

	return ApplyResult{
		NewSource:     newSrc,
		ChangedRanges: changed,
		SyntaxErrors:  newErrors,
		Diff:          diff,
	}, nil
}

func resolveEdit(lang string, tsLang *treesitter.Language, root treesitter.Node, src []byte, ed Edit, idx int) ([]resolvedSpan, error) {
	switch ed.Op {
	case ReplaceNode:
		n, err := resolveNodeID(root, ed.NodeID)
		if err != nil {
			return nil, err
		}
		if ed.ExpectedOld != "" && string(n.Text()) != ed.ExpectedOld {
			return nil, fmt.Errorf("node %s: %w", ed.NodeID, ErrAnchorMismatch)
		}
		return []resolvedSpan{{start: n.StartByte(), end: n.EndByte(), newText: ed.NewText, editIndex: idx}}, nil

	case InsertBeforeNode:
		n, err := resolveNodeID(root, ed.NodeID)
		if err != nil {
			return nil, err
		}
		return []resolvedSpan{{start: n.StartByte(), end: n.StartByte(), newText: ed.NewText, editIndex: idx}}, nil

	case InsertAfterNode:
		n, err := resolveNodeID(root, ed.NodeID)
		if err != nil {
			return nil, err
		}
		return []resolvedSpan{{start: n.EndByte(), end: n.EndByte(), newText: ed.NewText, editIndex: idx}}, nil

	case ReplaceSymbolBody:
		if strings.TrimSpace(ed.Symbol) == "" {
			return nil, errors.New("empty symbol")
		}
		target, err := findSymbolNode(lang, root, ed.Symbol)
		if err != nil {
			return nil, err
		}
		body := symbolBodyNode(lang, target)
		if body.IsNull() {
			return nil, fmt.Errorf("symbol %q: %w", ed.Symbol, ErrNoBody)
		}
		if ed.ExpectedOld != "" && string(body.Text()) != ed.ExpectedOld {
			return nil, fmt.Errorf("symbol %q body: %w", ed.Symbol, ErrAnchorMismatch)
		}
		return []resolvedSpan{{start: body.StartByte(), end: body.EndByte(), newText: ed.NewText, editIndex: idx}}, nil

	case ReplaceQueryMatch:
		if strings.TrimSpace(ed.Query) == "" {
			return nil, errors.New("empty query")
		}
		if ed.ExpectMatches < 0 {
			return nil, fmt.Errorf("negative expect_matches %d", ed.ExpectMatches)
		}
		q, err := treesitter.NewQuery(tsLang, ed.Query)
		if err != nil {
			return nil, fmt.Errorf("compile query: %w", err)
		}
		defer q.Close()

		var spans []resolvedSpan
		for m := range q.Matches(root) {
			var n treesitter.Node
			if ed.Capture != "" {
				n = m.Node(ed.Capture)
			} else if len(m.Captures) > 0 {
				n = m.Captures[0].Node
			}
			if n.IsNull() {
				continue
			}
			if ed.ExpectedOld != "" && string(n.Text()) != ed.ExpectedOld {
				return nil, fmt.Errorf("query capture at byte %d: %w", n.StartByte(), ErrAnchorMismatch)
			}
			spans = append(spans, resolvedSpan{
				start:     n.StartByte(),
				end:       n.EndByte(),
				newText:   ed.NewText,
				editIndex: idx,
			})
		}
		if ed.ExpectMatches > 0 && len(spans) != ed.ExpectMatches {
			return nil, fmt.Errorf("matched %d, want %d: %w", len(spans), ed.ExpectMatches, ErrMatchCountMismatch)
		}
		if ed.ExpectMatches == 0 && len(spans) == 0 {
			return nil, fmt.Errorf("matched 0, want at least 1: %w", ErrMatchCountMismatch)
		}
		return spans, nil

	case ReplaceText:
		ranges, err := TextMatches(src, ed.ExpectedOld, ed.ExpectMatches)
		if err != nil {
			return nil, err
		}
		spans := make([]resolvedSpan, 0, len(ranges))
		for _, r := range ranges {
			spans = append(spans, resolvedSpan{start: r[0], end: r[1], newText: ed.NewText, editIndex: idx})
		}
		return spans, nil

	case ReplaceLines:
		start, end, err := resolveLineRange(src, ed.StartLine, ed.EndLine, ed.ExpectedOld)
		if err != nil {
			return nil, err
		}
		return []resolvedSpan{{start: start, end: end, newText: ed.NewText, editIndex: idx}}, nil

	default:
		return nil, fmt.Errorf("unknown edit op %q", ed.Op)
	}
}

// TextMatches returns non-overlapping byte ranges for exactly count literal
// matches. A zero count defaults to one.
func TextMatches(src []byte, old string, count int) ([][2]int, error) {
	if old == "" || count < 0 {
		return nil, fmt.Errorf("replace_text requires non-empty expected_old and nonnegative expect_matches")
	}
	if count == 0 {
		count = 1
	}
	needle := []byte(old)
	var ranges [][2]int
	for offset := 0; offset < len(src); {
		i := bytes.Index(src[offset:], needle)
		if i < 0 {
			break
		}
		start := offset + i
		offset = start + len(needle)
		ranges = append(ranges, [2]int{start, offset})
	}
	if len(ranges) != count {
		return nil, fmt.Errorf("matched %d, want %d: %w", len(ranges), count, ErrMatchCountMismatch)
	}
	return ranges, nil
}

func resolveLineRange(src []byte, startLine, endLine int, expectedOld string) (int, int, error) {
	if startLine < 1 || endLine < startLine {
		return 0, 0, fmt.Errorf("invalid line range %d..%d", startLine, endLine)
	}
	starts := lineByteStarts(src)
	totalLines := len(starts)
	if startLine > totalLines || endLine > totalLines {
		return 0, 0, fmt.Errorf("line range %d..%d out of bounds (file has %d lines)", startLine, endLine, totalLines)
	}
	byteStart := starts[startLine-1]
	byteEndWithNL := len(src)
	if endLine < totalLines {
		byteEndWithNL = starts[endLine]
	}
	byteEndNoNL := byteEndWithNL
	if byteEndNoNL > byteStart && src[byteEndNoNL-1] == '\n' {
		byteEndNoNL--
		if byteEndNoNL > byteStart && src[byteEndNoNL-1] == '\r' {
			byteEndNoNL--
		}
	}

	rawWithNL := string(src[byteStart:byteEndWithNL])
	rawNoNL := string(src[byteStart:byteEndNoNL])
	if expectedOld == rawWithNL {
		return byteStart, byteEndWithNL, nil
	}
	if expectedOld == rawNoNL {
		return byteStart, byteEndNoNL, nil
	}
	return 0, 0, fmt.Errorf("lines %d..%d: %w", startLine, endLine, ErrAnchorMismatch)
}

// lineByteStarts returns the starting byte offset of each 1-based line in src.
// A trailing newline terminates the final line rather than creating an extra
// empty line after it.
func lineByteStarts(src []byte) []int {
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

func applySpans(src []byte, sorted []resolvedSpan) []byte {
	delta := 0
	for _, s := range sorted {
		delta += len(s.newText) - (s.end - s.start)
	}
	out := make([]byte, 0, max(0, len(src)+delta))
	cursor := 0
	for _, s := range sorted {
		out = append(out, src[cursor:s.start]...)
		out = append(out, s.newText...)
		cursor = s.end
	}
	out = append(out, src[cursor:]...)
	return out
}

func collectSyntaxErrors(tree *treesitter.Tree) []SyntaxError {
	if tree == nil || !tree.HasError() {
		return nil
	}
	var errs []SyntaxError
	for n := range tree.Errors() {
		kind := "ERROR"
		if n.IsMissing() {
			kind = "MISSING " + n.Type()
		}
		sp := n.StartPoint()
		ep := n.EndPoint()
		startLine, endLine := nodeLines(n)
		errs = append(errs, SyntaxError{
			Kind:      kind,
			StartLine: startLine,
			EndLine:   endLine,
			StartCol:  sp.Column + 1,
			EndCol:    ep.Column + 1,
			StartByte: n.StartByte(),
			EndByte:   n.EndByte(),
			Snippet:   nodePreview(n.Text(), 80),
		})
	}
	return errs
}

type errorKey struct {
	kind    string
	snippet string
}

// hasNewSyntaxErrors reports whether newErrs introduces any syntax error not
// already accounted for by oldErrs.
func hasNewSyntaxErrors(oldErrs, newErrs []SyntaxError) bool {
	if len(newErrs) == 0 {
		return false
	}
	if len(oldErrs) == 0 || len(newErrs) > len(oldErrs) {
		return true
	}
	counts := make(map[errorKey]int, len(oldErrs))
	for _, e := range oldErrs {
		counts[errorKey{kind: e.Kind, snippet: e.Snippet}]++
	}
	for _, e := range newErrs {
		k := errorKey{kind: e.Kind, snippet: e.Snippet}
		if counts[k] == 0 {
			return true
		}
		counts[k]--
	}
	return false
}

func summarizeNode(n treesitter.Node, id, name string) NodeSummary {
	startLine, endLine := nodeLines(n)
	return NodeSummary{
		ID:        id,
		Kind:      n.Type(),
		Name:      name,
		StartLine: startLine,
		EndLine:   endLine,
		StartByte: n.StartByte(),
		EndByte:   n.EndByte(),
		Preview:   nodePreview(n.Text(), 120),
	}
}

func nodeLines(n treesitter.Node) (startLine, endLine int) {
	sp := n.StartPoint()
	ep := n.EndPoint()
	startLine = sp.Row + 1
	endLine = ep.Row + 1
	// Nodes like #define often include their terminating newline, placing
	// EndPoint at column 0 of the next line.
	if ep.Column == 0 && ep.Row > sp.Row {
		endLine = ep.Row
	}
	if endLine < startLine {
		endLine = startLine
	}
	return startLine, endLine
}

func nodePreview(text []byte, maxLen int) string {
	s := strings.TrimSpace(string(text))
	if nl := strings.IndexByte(s, '\n'); nl >= 0 {
		s = strings.TrimSpace(s[:nl])
	}
	s = strings.Join(strings.Fields(s), " ")
	if maxLen > 3 && len(s) > maxLen {
		return s[:maxLen-3] + "..."
	}
	return s
}

func formatPath(path []int) string {
	if len(path) == 0 {
		return "root"
	}
	var b strings.Builder
	for i, idx := range path {
		if i > 0 {
			b.WriteByte('.')
		}
		b.WriteString(strconv.Itoa(idx))
	}
	return b.String()
}

func nodeID(n treesitter.Node) string {
	if n.IsNull() {
		return ""
	}
	var rev []int
	for cur := n; ; {
		parent := cur.Parent()
		if parent.IsNull() {
			break
		}
		found := -1
		count := parent.ChildCount()
		for i := 0; i < count; i++ {
			if parent.Child(i).Equal(cur) {
				found = i
				break
			}
		}
		if found < 0 {
			return ""
		}
		rev = append(rev, found)
		cur = parent
	}
	slices.Reverse(rev)
	return formatPath(rev)
}

func resolveNodeID(root treesitter.Node, id string) (treesitter.Node, error) {
	id = strings.TrimSpace(id)
	if id == "" {
		return treesitter.Node{}, fmt.Errorf("empty node id: %w", ErrInvalidNodeID)
	}
	if id == "root" {
		return root, nil
	}
	cur := root
	for _, part := range strings.Split(id, ".") {
		idx, err := strconv.Atoi(part)
		if err != nil || idx < 0 || idx >= cur.ChildCount() {
			return treesitter.Node{}, fmt.Errorf("node id %q: %w", id, ErrInvalidNodeID)
		}
		cur = cur.Child(idx)
		if cur.IsNull() {
			return treesitter.Node{}, fmt.Errorf("node id %q: %w", id, ErrInvalidNodeID)
		}
	}
	return cur, nil
}

func pointAt(src []byte, offset int) treesitter.Point {
	if offset < 0 {
		offset = 0
	}
	if offset > len(src) {
		offset = len(src)
	}
	prefix := src[:offset]
	row := bytes.Count(prefix, []byte{'\n'})
	lastNL := bytes.LastIndexByte(prefix, '\n')
	col := offset - (lastNL + 1)
	return treesitter.Point{Row: row, Column: col}
}

func advancePoint(start treesitter.Point, text string) treesitter.Point {
	nl := strings.Count(text, "\n")
	if nl == 0 {
		return treesitter.Point{Row: start.Row, Column: start.Column + len(text)}
	}
	lastNL := strings.LastIndexByte(text, '\n')
	return treesitter.Point{Row: start.Row + nl, Column: len(text) - lastNL - 1}
}
