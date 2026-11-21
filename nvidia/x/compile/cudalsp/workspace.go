package cudalsp

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net/url"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"sync"
	"unicode/utf16"

	"github.com/tmc/lib/nvidia/x/compile/budget"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/host/cubin"
	"github.com/tmc/lib/nvidia/x/isa/lineinfo"
	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
)

// Language identifies one of the supported GPU/host analysis domains.
type Language string

const (
	LangGo      Language = "go"
	LangCUDA    Language = "cuda"
	LangTileIR  Language = "tileir"
	LangPTX     Language = "ptx"
	LangSASS    Language = "sass"
	LangProfile Language = "profile"
	LangCubin   Language = "cubin"
	LangUnknown Language = "unknown"
)

// DetectLanguage infers the domain from a URI extension or LSP languageId.
func DetectLanguage(uri, languageID string) Language {
	switch strings.ToLower(strings.TrimSpace(languageID)) {
	case "go":
		return LangGo
	case "cuda", "cuda-cpp", "c", "cpp", "c++":
		return LangCUDA
	case "tileir", "mlir", "cuda_tile":
		return LangTileIR
	case "ptx":
		return LangPTX
	case "sass":
		return LangSASS
	case "cudaprof", "cudaprof-json":
		return LangProfile
	case "cubin":
		return LangCubin
	}

	lower := strings.ToLower(PathFromURI(uri))
	if strings.HasSuffix(lower, ".cudaprof.json") || strings.HasSuffix(lower, ".prof.json") || strings.HasSuffix(lower, ".prof") {
		return LangProfile
	}
	switch strings.ToLower(filepath.Ext(lower)) {
	case ".go":
		return LangGo
	case ".cu", ".cuh", ".c", ".h", ".cc", ".cpp", ".hpp", ".hxx", ".hh":
		return LangCUDA
	case ".tileir", ".mlir":
		return LangTileIR
	case ".ptx":
		return LangPTX
	case ".sass":
		return LangSASS
	case ".cubin":
		return LangCubin
	default:
		return LangUnknown
	}
}

// CUDAFrontend is a pluggable parser for CUDA C/C++ translation units.
// External callers (such as a tree-sitter frontend outside nvidia/go.mod)
// can supply an implementation via [EngineOptions.CUDAFrontend].
type CUDAFrontend interface {
	ParseCUDA(uri string, src []byte) (*CUDAAnalysis, error)
}

// CUDAAnalysis holds structural information extracted from a CUDA C/C++ source.
type CUDAAnalysis struct {
	Frontend  string
	Functions []CUDAFunction
	Includes  []CUDAInclude
	Errors    []CUDASyntaxError
}

// CUDAFunction describes a recognized __global__, __device__, or host function.
type CUDAFunction struct {
	Name      string
	Entry     bool // true for __global__
	Qualifier string
	Signature string
	Line      int // 1-based start line
	EndLine   int // 1-based end line
	Body      string
	Calls     []CUDACall
}

// CUDACall records a call expression inside a CUDA function.
type CUDACall struct {
	Callee string
	Line   int // 1-based
	Column int // 1-based
}

// CUDAInclude describes a preprocessor #include directive.
type CUDAInclude struct {
	Path   string
	System bool
	Line   int // 1-based
}

// CUDASyntaxError reports a lexical or syntactic issue in CUDA source.
type CUDASyntaxError struct {
	Line    int // 1-based
	Column  int // 1-based
	Message string
}

// BundleExporter handles cudalsp/exportBundle requests so CLI and MCP layers
// can wire txtar or correctness bundle generation without coupling this
// package to external workflows.
type BundleExporter interface {
	ExportBundle(ctx context.Context, snap *Snapshot, params ExportBundleParams) (*ExportBundleResult, error)
}

// BundleExporterFunc adapts a function to [BundleExporter].
type BundleExporterFunc func(ctx context.Context, snap *Snapshot, params ExportBundleParams) (*ExportBundleResult, error)

// ExportBundle calls f.
func (f BundleExporterFunc) ExportBundle(ctx context.Context, snap *Snapshot, params ExportBundleParams) (*ExportBundleResult, error) {
	return f(ctx, snap, params)
}

// EngineOptions configures a [Engine]. Zero values use safe host-only defaults.
type EngineOptions struct {
	CUDAFrontend       CUDAFrontend
	BundleExporter     BundleExporter
	SharedLimit        *sass.SharedLimit
	BlockDims          [3]int
	MaxThreads         int
	TargetArch         string
	YieldParam         *int
	BaselineSignatures map[string]cuda.Signature
}

// ProvenanceLink records an explicit provenance relationship between two
// workspace artifacts identified by both URI and SHA-256 content digest.
// Bare symbol names never establish a link.
type ProvenanceLink struct {
	FromURI     string                `json:"from_uri"`
	FromDigest  string                `json:"from_digest"`
	ToURI       string                `json:"to_uri"`
	ToDigest    string                `json:"to_digest"`
	Kind        string                `json:"kind"`
	Entry       string                `json:"entry,omitempty"`
	Provenance  string                `json:"provenance"`
	Attribution *lineinfo.Attribution `json:"-"`
}

// VirtualDocument is a read-only generated artifact exposed under cudalsp://.
type VirtualDocument struct {
	URI        string   `json:"uri"`
	Language   Language `json:"language"`
	Text       string   `json:"text"`
	SHA256     string   `json:"sha256"`
	Provenance string   `json:"provenance,omitempty"`
}

// ProfileProvenance binds an attached advise.Report to an explicit artifact
// digest or URI. Without provenance, findings are never projected onto source
// buffers by bare kernel name.
type ProfileProvenance struct {
	ArtifactDigest string `json:"artifact_digest,omitempty"`
	TargetURI      string `json:"target_uri,omitempty"`
	Provenance     string `json:"provenance,omitempty"`
}

// AttachedProfile holds a validated advise.Report and its provenance binding.
type AttachedProfile struct {
	ID         string
	Name       string
	VirtualURI string
	Report     *advise.Report
	Provenance ProfileProvenance
	SHA256     string
}

// Document is an immutable analyzed view of one open or virtual file inside a
// [Snapshot].
type Document struct {
	URI            string
	Path           string
	Language       Language
	Version        int
	Text           string
	SHA256         string
	Virtual        bool
	Provenance     string
	CubinResources []sass.KernelResource

	goData     *goDocAnalysis
	cudaData   *cudaDocAnalysis
	tileirData *tileirDocAnalysis
	ptxData    *ptxDocAnalysis
	sassData   *sassDocAnalysis

	Diagnostics []Diagnostic
}

// Snapshot is an immutable point-in-time workspace index covering all six
// domains for one workspace revision.
type Snapshot struct {
	Rev         uint64
	Docs        map[string]*Document
	Virtual     map[string]*VirtualDocument
	Links       []ProvenanceLink
	Profiles    []*AttachedProfile
	BudgetFacts []budget.KernelFact
	Options     EngineOptions
}

// Document returns the analyzed document for uri, or nil if absent.
func (s *Snapshot) Document(uri string) *Document {
	if s == nil {
		return nil
	}
	return s.Docs[uri]
}

// VirtualDocument returns the virtual document for uri, or nil if absent.
func (s *Snapshot) VirtualDocument(uri string) *VirtualDocument {
	if s == nil {
		return nil
	}
	return s.Virtual[uri]
}

// Diagnostics returns a copy of diagnostics computed for uri in s.
func (s *Snapshot) Diagnostics(uri string) []Diagnostic {
	doc := s.Document(uri)
	if doc == nil {
		return nil
	}
	return slices.Clone(doc.Diagnostics)
}

// URIs returns all open document URIs in sorted order.
func (s *Snapshot) URIs() []string {
	if s == nil {
		return nil
	}
	out := make([]string, 0, len(s.Docs))
	for uri := range s.Docs {
		out = append(out, uri)
	}
	sort.Strings(out)
	return out
}

type rawDoc struct {
	uri        string
	language   Language
	version    int
	text       string
	sha256     string
	virtual    bool
	provenance string
	cubinRes   []sass.KernelResource
}

// Engine maintains workspace state and builds an immutable [Snapshot] on every
// document, provenance, or profile update. All exported methods are safe for
// concurrent use.
type Engine struct {
	mu          sync.RWMutex
	opts        EngineOptions
	rev         uint64
	docs        map[string]*rawDoc
	virtual     map[string]*VirtualDocument
	links       []ProvenanceLink
	profiles    []*AttachedProfile
	budgetFacts []budget.KernelFact
	snap        *Snapshot
}

var loadBudgetFacts = sync.OnceValues(func() ([]budget.KernelFact, error) {
	return budget.KernelFacts()
})

// NewEngine creates an Engine with opts. Budget census facts are loaded once
// from embedded package data without invoking external compilers or devices.
func NewEngine(opts EngineOptions) *Engine {
	facts, _ := loadBudgetFacts()
	if opts.BaselineSignatures != nil {
		cp := make(map[string]cuda.Signature, len(opts.BaselineSignatures))
		for k, v := range opts.BaselineSignatures {
			cp[k] = v
		}
		opts.BaselineSignatures = cp
	}
	e := &Engine{
		opts:        opts,
		docs:        make(map[string]*rawDoc),
		virtual:     make(map[string]*VirtualDocument),
		budgetFacts: facts,
	}
	e.rebuildLocked()
	return e
}

// Snapshot returns the current immutable workspace snapshot.
func (e *Engine) Snapshot() *Snapshot {
	e.mu.RLock()
	defer e.mu.RUnlock()
	return e.snap
}

// SetBaselineSignature registers an expected baseline PTX parameter signature
// for entry so PTX and provenance-linked CUDA analyzers run [hotswap.CheckABI].
func (e *Engine) SetBaselineSignature(entry string, sig cuda.Signature) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.opts.BaselineSignatures == nil {
		e.opts.BaselineSignatures = make(map[string]cuda.Signature)
	}
	e.opts.BaselineSignatures[entry] = sig
	e.rebuildLocked()
}

// OpenDocument opens or replaces a document in the workspace and rebuilds the
// immutable snapshot.
func (e *Engine) OpenDocument(uri, languageID string, version int, text string) *Snapshot {
	e.mu.Lock()
	defer e.mu.Unlock()
	lang := DetectLanguage(uri, languageID)
	e.docs[uri] = &rawDoc{
		uri:      uri,
		language: lang,
		version:  version,
		text:     text,
		sha256:   sha256Hex([]byte(text)),
	}
	e.rebuildLocked()
	return e.snap
}

// ChangeDocument applies full or incremental LSP changes to an open document.
func (e *Engine) ChangeDocument(uri string, version int, changes []TextDocumentContentChangeEvent) (*Snapshot, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	d, ok := e.docs[uri]
	if !ok {
		return nil, fmt.Errorf("cudalsp: document not open: %s", uri)
	}
	updated, err := ApplyTextChanges(d.text, changes)
	if err != nil {
		return nil, fmt.Errorf("cudalsp: change %s: %w", uri, err)
	}
	cp := *d
	cp.version = version
	cp.text = updated
	cp.sha256 = sha256Hex([]byte(updated))
	e.docs[uri] = &cp
	e.rebuildLocked()
	return e.snap, nil
}

// SaveDocument optionally updates document text on didSave and refreshes the
// snapshot.
func (e *Engine) SaveDocument(uri string, text *string) *Snapshot {
	e.mu.Lock()
	defer e.mu.Unlock()
	d, ok := e.docs[uri]
	if ok && text != nil {
		cp := *d
		cp.text = *text
		cp.sha256 = sha256Hex([]byte(*text))
		e.docs[uri] = &cp
	}
	e.rebuildLocked()
	return e.snap
}

// CloseDocument removes a non-virtual document from the workspace.
func (e *Engine) CloseDocument(uri string) *Snapshot {
	e.mu.Lock()
	defer e.mu.Unlock()
	delete(e.docs, uri)
	e.rebuildLocked()
	return e.snap
}

// PutVirtualDocument stores a read-only virtual document (cudalsp://...) and
// indexes it in the workspace snapshot.
func (e *Engine) PutVirtualDocument(uri string, lang Language, text, provenance string) (*VirtualDocument, *Snapshot, error) {
	if !strings.HasPrefix(uri, "cudalsp://") {
		return nil, nil, fmt.Errorf("cudalsp: virtual document URI must use cudalsp:// scheme: %q", uri)
	}
	if lang == "" || lang == LangUnknown {
		lang = DetectLanguage(uri, "")
	}
	digest := sha256Hex([]byte(text))
	vd := &VirtualDocument{
		URI:        uri,
		Language:   lang,
		Text:       text,
		SHA256:     digest,
		Provenance: provenance,
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	e.virtual[uri] = vd
	e.docs[uri] = &rawDoc{
		uri:        uri,
		language:   lang,
		version:    1,
		text:       text,
		sha256:     digest,
		virtual:    true,
		provenance: provenance,
	}
	e.rebuildLocked()
	return vd, e.snap, nil
}

// OpenCubin validates a CUBIN binary with [cubin.Parse], extracts kernel
// resources with [sass.InspectCubin], decodes SASS via [sass.DecodeCUBIN] when
// supported, and publishes a virtual cudalsp://cubin/<digest>/<name>.sass
// document.
func (e *Engine) OpenCubin(name string, data []byte, provenance string) (*VirtualDocument, *Snapshot, error) {
	if len(data) == 0 {
		return nil, nil, fmt.Errorf("cudalsp: empty cubin %q", name)
	}
	if _, err := cubin.Parse(data); err != nil {
		return nil, nil, fmt.Errorf("cudalsp: parse cubin %q: %w", name, err)
	}
	resources, _ := sass.InspectCubin(data)
	digest := sha256Hex(data)
	base := filepath.Base(name)
	if base == "" || base == "." || base == "/" {
		base = "kernel"
	}
	base = strings.TrimSuffix(base, filepath.Ext(base))
	uri := VirtualURI("cubin", digest, base+".sass")

	var text string
	if dis, err := sass.DecodeCUBIN(data); err == nil && dis != nil && len(dis.Functions) > 0 {
		text = formatDisassemblyText(dis)
	} else {
		var b strings.Builder
		fmt.Fprintf(&b, "// Virtual CUBIN view for %s (sha256=%s)\n", name, digest)
		if err != nil {
			fmt.Fprintf(&b, "// Native SASS decode unavailable: %v\n", err)
		}
		for _, r := range resources {
			fmt.Fprintf(&b, "// Kernel %s: regs=%d static_smem=%d stack=%d\n", r.Name, r.Registers, r.StaticSharedMem, r.StackFrameBytes)
		}
		text = b.String()
	}

	if provenance == "" {
		provenance = "cubin:" + digest
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	textDigest := sha256Hex([]byte(text))
	vd := &VirtualDocument{
		URI:        uri,
		Language:   LangSASS,
		Text:       text,
		SHA256:     textDigest,
		Provenance: provenance,
	}
	e.virtual[uri] = vd
	e.docs[uri] = &rawDoc{
		uri:        uri,
		language:   LangSASS,
		version:    1,
		text:       text,
		sha256:     textDigest,
		virtual:    true,
		provenance: provenance,
		cubinRes:   resources,
	}
	e.rebuildLocked()
	return vd, e.snap, nil
}

// LinkArtifacts registers an explicit provenance link between two artifacts.
// Both digests, URIs, kind, and provenance description must be non-empty.
func (e *Engine) LinkArtifacts(link ProvenanceLink) (*Snapshot, error) {
	if strings.TrimSpace(link.FromURI) == "" || strings.TrimSpace(link.ToURI) == "" {
		return nil, fmt.Errorf("cudalsp: provenance link requires both from_uri and to_uri")
	}
	if strings.TrimSpace(link.FromDigest) == "" || strings.TrimSpace(link.ToDigest) == "" {
		return nil, fmt.Errorf("cudalsp: provenance link requires explicit sha256 digests")
	}
	if strings.TrimSpace(link.Kind) == "" || strings.TrimSpace(link.Provenance) == "" {
		return nil, fmt.Errorf("cudalsp: provenance link requires kind and provenance")
	}
	link.FromDigest = strings.ToLower(strings.TrimSpace(link.FromDigest))
	link.ToDigest = strings.ToLower(strings.TrimSpace(link.ToDigest))

	e.mu.Lock()
	defer e.mu.Unlock()
	for i, existing := range e.links {
		if existing.FromURI == link.FromURI && existing.ToURI == link.ToURI &&
			existing.FromDigest == link.FromDigest && existing.ToDigest == link.ToDigest &&
			existing.Kind == link.Kind && existing.Entry == link.Entry {
			e.links[i] = link
			e.rebuildLocked()
			return e.snap, nil
		}
	}
	e.links = append(e.links, link)
	e.rebuildLocked()
	return e.snap, nil
}

// AttachProfile decodes an [advise.Report] JSON payload, enforces
// [advise.Report.ValidateEvidence], registers a virtual summary document under
// cudalsp://profile/..., and rebuilds the snapshot so provenance-matching
// documents receive diagnostics, inlay hints, and hover annotations.
func (e *Engine) AttachProfile(name string, reportJSON []byte, prov ProfileProvenance) (*AttachedProfile, *Snapshot, error) {
	if len(reportJSON) == 0 {
		return nil, nil, fmt.Errorf("cudalsp: empty profile report")
	}
	var report advise.Report
	if err := json.Unmarshal(reportJSON, &report); err != nil {
		return nil, nil, fmt.Errorf("cudalsp: decode advise report: %w", err)
	}
	if err := report.ValidateEvidence(); err != nil {
		return nil, nil, fmt.Errorf("cudalsp: profile evidence validation failed: %w", err)
	}
	if name == "" {
		name = "profile.cudaprof.json"
	}
	digest := sha256Hex(reportJSON)
	prov.ArtifactDigest = strings.ToLower(strings.TrimSpace(prov.ArtifactDigest))
	if prov.Provenance == "" && prov.ArtifactDigest != "" {
		prov.Provenance = "artifact-digest:" + prov.ArtifactDigest
	}
	vuri := VirtualURI("profile", digest, filepath.Base(name)+".prof")
	summary := renderProfileSummary(name, &report, prov)

	prof := &AttachedProfile{
		ID:         digest[:16],
		Name:       name,
		VirtualURI: vuri,
		Report:     &report,
		Provenance: prov,
		SHA256:     digest,
	}

	e.mu.Lock()
	defer e.mu.Unlock()
	replaced := false
	for i, existing := range e.profiles {
		if existing.ID == prof.ID && existing.Provenance == prof.Provenance {
			e.profiles[i] = prof
			replaced = true
			break
		}
	}
	if !replaced {
		e.profiles = append(e.profiles, prof)
	}
	e.virtual[vuri] = &VirtualDocument{
		URI:        vuri,
		Language:   LangProfile,
		Text:       summary,
		SHA256:     sha256Hex([]byte(summary)),
		Provenance: prov.Provenance,
	}
	e.rebuildLocked()
	return prof, e.snap, nil
}

// VirtualURI constructs a deterministic cudalsp:// URI.
func VirtualURI(kind, digest, name string) string {
	short := digest
	if len(short) > 16 {
		short = short[:16]
	}
	if short == "" {
		short = "unknown"
	}
	name = strings.TrimLeft(name, "/")
	if name == "" {
		name = "artifact"
	}
	return fmt.Sprintf("cudalsp://%s/%s/%s", kind, short, name)
}

// URIForPath converts a filesystem path to a file:// URI.
func URIForPath(p string) string {
	abs, err := filepath.Abs(p)
	if err == nil {
		p = abs
	}
	u := &url.URL{Scheme: "file", Path: filepath.ToSlash(p)}
	return u.String()
}

// PathFromURI converts a file:// or cudalsp:// URI into a slash-separated path.
func PathFromURI(uri string) string {
	if uri == "" {
		return ""
	}
	u, err := url.Parse(uri)
	if err != nil {
		return uri
	}
	if u.Scheme == "file" {
		return filepath.FromSlash(u.Path)
	}
	if u.Scheme == "cudalsp" {
		return strings.TrimPrefix(u.Path, "/")
	}
	return uri
}

func sha256Hex(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

// ApplyTextChanges applies LSP full or incremental edits to text.
func ApplyTextChanges(text string, changes []TextDocumentContentChangeEvent) (string, error) {
	cur := text
	for _, ch := range changes {
		if ch.Range == nil {
			cur = ch.Text
			continue
		}
		startOff, err := positionToOffset(cur, ch.Range.Start)
		if err != nil {
			return "", err
		}
		endOff, err := positionToOffset(cur, ch.Range.End)
		if err != nil {
			return "", err
		}
		if endOff < startOff {
			return "", fmt.Errorf("invalid range: end before start")
		}
		cur = cur[:startOff] + ch.Text + cur[endOff:]
	}
	return cur, nil
}

func positionToOffset(text string, pos Position) (int, error) {
	if pos.Line < 0 || pos.Character < 0 {
		return 0, fmt.Errorf("negative position %d:%d", pos.Line, pos.Character)
	}
	line := 0
	lineStart := 0
	for i := 0; i < len(text) && line < pos.Line; i++ {
		if text[i] == '\n' {
			line++
			lineStart = i + 1
		}
	}
	if line < pos.Line {
		return len(text), nil
	}
	lineEnd := len(text)
	for i := lineStart; i < len(text); i++ {
		if text[i] == '\n' {
			lineEnd = i
			break
		}
	}
	segment := text[lineStart:lineEnd]
	col := 0
	for byteIdx, r := range segment {
		if col >= pos.Character {
			return lineStart + byteIdx, nil
		}
		col += utf16.RuneLen(r)
	}
	return lineEnd, nil
}

func formatDisassemblyText(dis *sass.Disassembly) string {
	var b strings.Builder
	if dis.Target != "" {
		fmt.Fprintf(&b, "// target %s\n", dis.Target)
	}
	for _, fn := range dis.Functions {
		fmt.Fprintf(&b, ".text.%s:\n", fn.Name)
		for _, inst := range fn.Instructions {
			if inst.SourceFile != "" && inst.SourceLine > 0 {
				fmt.Fprintf(&b, "\t//## File %q, line %d\n", inst.SourceFile, inst.SourceLine)
			}
			pred := ""
			if inst.Predicate != "" {
				pred = inst.Predicate + " "
			}
			if inst.Operands != "" {
				fmt.Fprintf(&b, "\t/*%04x*/ %s%s %s ;\n", inst.Address, pred, inst.Opcode, inst.Operands)
			} else {
				fmt.Fprintf(&b, "\t/*%04x*/ %s%s ;\n", inst.Address, pred, inst.Opcode)
			}
		}
	}
	return b.String()
}

func renderProfileSummary(name string, report *advise.Report, prov ProfileProvenance) string {
	var b strings.Builder
	fmt.Fprintf(&b, "# cudaprof / advise summary: %s\n", name)
	if prov.ArtifactDigest != "" {
		fmt.Fprintf(&b, "# artifact_digest: %s\n", prov.ArtifactDigest)
	}
	if prov.TargetURI != "" {
		fmt.Fprintf(&b, "# target_uri: %s\n", prov.TargetURI)
	}
	if prov.Provenance != "" {
		fmt.Fprintf(&b, "# provenance: %s\n", prov.Provenance)
	}
	fmt.Fprintf(&b, "# items: %d\n\n", len(report.Items))
	for i, item := range report.Items {
		cls := evidenceClassOf(item)
		fmt.Fprintf(&b, "%d. [%s][%s] %s (%s): %s\n", i+1, cls, item.EvidenceLevel, item.Rule, item.Location.String(), item.Finding)
		if item.ActionableRecommendation != "" {
			fmt.Fprintf(&b, "   recommendation: %s\n", item.ActionableRecommendation)
		}
	}
	return b.String()
}

// Per-domain analysis payloads stored on immutable Documents.

type goLaunchInfo struct {
	Line       int // 0-based
	Column     int // 0-based
	EndColumn  int // 0-based
	Caller     string
	Form       string
	Symbol     string
	Kind       string
	Path       string
	Digest     string
	Provenance string
	Reason     string
	ArgCount   int
}

type goFuncInfo struct {
	Name    string
	Line    int // 0-based
	EndLine int // 0-based
}

type goDocAnalysis struct {
	Launches []goLaunchInfo
	Funcs    []goFuncInfo
	Calls    []goCallInfo
}

type goCallInfo struct {
	Caller string
	Callee string
	Line   int
	Col    int
}

type cudaDocAnalysis struct {
	Parsed       *CUDAAnalysis
	MatchedFacts []budget.KernelFact
}

type tileirDocAnalysis struct {
	Module *tileir.Module
}

type ptxDocAnalysis struct {
	AST       *ptxast.Module
	Module    *ptx.Module
	Contracts map[string]ptxContractInfo
}

type ptxContractInfo struct {
	Alignments []string
	Reads      []int
	Writes     []int
	YieldNote  string
}

type sassDocAnalysis struct {
	Disassembly *sass.Disassembly
	LineByPC    map[string]map[uint64]int // func -> pc -> 0-based line
	PCByLine    map[int]sassLineRef       // 0-based line -> func+inst
	CFGs        map[string]*sass.CFG
}

type sassLineRef struct {
	Func *sass.Function
	Inst sass.Instruction
}
