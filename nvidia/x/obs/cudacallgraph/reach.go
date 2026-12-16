package cudacallgraph

import (
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/ianlancetaylor/demangle"
)

// ReachStatus classifies whether a compiled kernel is reachable from observed
// runtime launches or static call-graph roots.
type ReachStatus string

const (
	ReachActive     ReachStatus = "active"
	ReachLinkedOnly ReachStatus = "linked-only"
	ReachUnknown    ReachStatus = "unknown"
)

// KernelContext summarizes reachability and sound multi-launch geometry for one
// compiled kernel.
type KernelContext struct {
	Status      ReachStatus `json:"status"`
	Evidence    string      `json:"evidence"`
	LaunchCount int         `json:"launch_count,omitempty"`
	Block       [3]ConstInt `json:"block,omitzero"`
	BlockMax    [3]int      `json:"block_max,omitzero"`
	DynSmemMin  ConstInt    `json:"dyn_smem_min,omitzero"`
	DynSmemMax  ConstInt    `json:"dyn_smem_max,omitzero"`
}

// ReachSummary counts kernels and findings by reachability class.
type ReachSummary struct {
	ActiveKernels      int `json:"active_kernels"`
	LinkedOnlyKernels  int `json:"linked_only_kernels"`
	UnknownKernels     int `json:"unknown_kernels,omitempty"`
	ActiveFindings     int `json:"active_findings"`
	LinkedOnlyFindings int `json:"linked_only_findings"`
	UnknownFindings    int `json:"unknown_findings,omitempty"`
}

// ReachOptions configures reachability loading and filtering for CLI tools.
type ReachOptions struct {
	ActiveFrom string   // cudaprof capture (.pprof / dir) or .trace.json(.gz)
	Callgraph  string   // cudacallgraph JSON, .cu/.cuh, or Go pkg pattern
	Entries    []string // optional caller/NVTX roots for static BFS
	ActiveOnly bool     // gate/emit active kernels only
}

// Enabled reports whether any reachability input source was configured.
func (opts ReachOptions) Enabled() bool {
	return strings.TrimSpace(opts.ActiveFrom) != "" || strings.TrimSpace(opts.Callgraph) != ""
}

type entryListFlag struct {
	dst *[]string
}

func (f entryListFlag) String() string {
	if f.dst == nil {
		return ""
	}
	return strings.Join(*f.dst, ",")
}

func (f entryListFlag) Set(s string) error {
	var added int
	for part := range strings.SplitSeq(s, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		*f.dst = append(*f.dst, part)
		added++
	}
	if added == 0 {
		return errors.New("entry cannot be empty")
	}
	return nil
}

// RegisterReachFlags registers -active-from, -callgraph, -entry, and
// -active-only on fs.
func RegisterReachFlags(fs *flag.FlagSet, opts *ReachOptions) {
	fs.StringVar(&opts.ActiveFrom, "active-from", "", "cudaprof capture (.pprof or dir) or Chrome trace (.trace.json[.gz])")
	fs.StringVar(&opts.Callgraph, "callgraph", "", "cudacallgraph JSON, CUDA source (.cu/.cuh), or Go package/file")
	fs.Var(entryListFlag{dst: &opts.Entries}, "entry", "caller or NVTX root for static reachability (repeatable or comma-separated)")
	fs.BoolVar(&opts.ActiveOnly, "active-only", false, "check and gate active kernels only")
}

type indexedLaunch struct {
	site      *LaunchSite
	modSHA    string
	isRuntime bool
	fromEntry bool
}

type indexedKernel struct {
	modSHA    string
	name      string
	fromEntry bool
	evidence  string
}

// ReachIndex resolves compiled kernels against observed runtime profiles and
// static host/device call graphs.
type ReachIndex struct {
	entries           []string
	hasRuntimeProfile bool
	launches          []indexedLaunch
	reachedKernels    []indexedKernel
	moduleSymbols     map[string]map[string]bool
	allSymbols        map[string]bool
}

// NewReachIndex indexes g with optional caller/NVTX BFS roots. When entries is
// empty, every launch site in g is active.
func NewReachIndex(g *Graph, entries []string) *ReachIndex {
	idx := newReachIndex(entries)
	if g != nil {
		idx.addGraph(g)
	}
	return idx
}

func newReachIndex(entries []string) *ReachIndex {
	var clean []string
	for _, e := range entries {
		if e = strings.TrimSpace(e); e != "" {
			clean = append(clean, e)
		}
	}
	return &ReachIndex{
		entries:       clean,
		moduleSymbols: make(map[string]map[string]bool),
		allSymbols:    make(map[string]bool),
	}
}

// LoadReachIndex loads the runtime profile and/or static call graph named in
// opts. When no reachability flags are set, LoadReachIndex returns (nil, nil).
func LoadReachIndex(opts ReachOptions) (*ReachIndex, error) {
	activeFrom := strings.TrimSpace(opts.ActiveFrom)
	callgraph := strings.TrimSpace(opts.Callgraph)
	if activeFrom == "" && callgraph == "" {
		if opts.ActiveOnly {
			return nil, errors.New("reachability: -active-only requires -active-from or -callgraph")
		}
		if len(opts.Entries) > 0 {
			return nil, errors.New("reachability: -entry requires -active-from or -callgraph")
		}
		return nil, nil
	}

	idx := newReachIndex(opts.Entries)
	if activeFrom != "" {
		g, err := loadActiveSource(activeFrom)
		if err != nil {
			return nil, fmt.Errorf("-active-from: %w", err)
		}
		idx.hasRuntimeProfile = true
		idx.addGraph(g)
	}
	if callgraph != "" {
		g, err := loadCallgraphSource(callgraph)
		if err != nil {
			return nil, fmt.Errorf("-callgraph: %w", err)
		}
		idx.addGraph(g)
	}
	return idx, nil
}

func loadActiveSource(path string) (*Graph, error) {
	lower := strings.ToLower(path)
	if strings.HasSuffix(lower, ".trace.json") || strings.HasSuffix(lower, ".trace.json.gz") {
		f, err := os.Open(path)
		if err != nil {
			return nil, err
		}
		defer f.Close()
		return ReadChromeTrace(path, f)
	}
	return readProfilePath(path, true)
}

func loadCallgraphSource(path string) (*Graph, error) {
	lower := strings.ToLower(path)
	switch {
	case strings.HasSuffix(lower, ".trace.json") || strings.HasSuffix(lower, ".trace.json.gz"):
		f, err := os.Open(path)
		if err != nil {
			return nil, err
		}
		defer f.Close()
		return ReadChromeTrace(path, f)
	case strings.HasSuffix(lower, ".json"):
		f, err := os.Open(path)
		if err != nil {
			return nil, err
		}
		defer f.Close()
		return ReadJSON(f)
	case strings.HasSuffix(lower, ".pprof"):
		return readProfilePath(path, true)
	case strings.HasSuffix(lower, ".go") || strings.HasSuffix(path, "/...") || path == "...":
		return readGoPath(path)
	case hasKnownArtifactExt(lower):
		return ReadFile(path)
	}
	fi, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	if fi.IsDir() {
		if _, pErr := os.Stat(filepath.Join(path, "profile.pprof")); pErr == nil {
			return readProfilePath(path, true)
		}
		return readGoPath(path)
	}
	return ReadFile(path)
}

func hasKnownArtifactExt(lower string) bool {
	if strings.HasSuffix(lower, ".cubin.hex") {
		return true
	}
	switch filepath.Ext(lower) {
	case ".cu", ".cuh", ".ptx", ".cubin", ".fatbin", ".sass", ".mlir", ".tileir", ".tilebc":
		return true
	}
	return false
}

// ObserveModule registers the kernel symbols present in a compiled module so
// that source-only C++ demangling can detect overloaded or multi-instantiation
// ambiguity across sibling symbols in the same cubin.
func (idx *ReachIndex) ObserveModule(cubinSHA256 string, symbols []string) {
	if idx == nil {
		return
	}
	sha := strings.ToLower(strings.TrimSpace(cubinSHA256))
	set := idx.moduleSymbols[sha]
	if set == nil {
		set = make(map[string]bool, len(symbols))
		idx.moduleSymbols[sha] = set
	}
	for _, sym := range symbols {
		if sym == "" {
			continue
		}
		set[sym] = true
		idx.allSymbols[sym] = true
	}
}

func (idx *ReachIndex) addGraph(g *Graph) {
	for _, in := range g.Inputs {
		if in.Format == "pprof" || in.Format == "chrome-trace" {
			idx.hasRuntimeProfile = true
		}
	}
	kernelByID := make(map[string]*Kernel, len(g.Kernels))
	for _, k := range g.Kernels {
		if k == nil {
			continue
		}
		kernelByID[k.ID] = k
		idx.ObserveModule(kernelCubinSHA(k), []string{k.Name})
	}

	adj := make(map[string][]string)
	for _, e := range g.Edges {
		switch e.Kind {
		case "launch", "go-launch", "device-call":
			adj[e.From] = append(adj[e.From], e.To)
		}
	}
	for _, l := range g.Launches {
		if l != nil && l.ID != "" && l.KernelID != "" {
			adj[l.ID] = append(adj[l.ID], l.KernelID)
		}
	}

	fromEntry := len(idx.entries) > 0
	var queue []string
	visited := make(map[string]bool)
	enqueue := func(id string) {
		if id != "" && !visited[id] {
			visited[id] = true
			queue = append(queue, id)
		}
	}

	for _, l := range g.Launches {
		if l == nil {
			continue
		}
		if l.Language == "profile" {
			idx.hasRuntimeProfile = true
		}
		if fromEntry && !idx.launchMatchesEntries(l) {
			continue
		}
		modSHA := launchCubinSHA(l, kernelByID)
		idx.launches = append(idx.launches, indexedLaunch{
			site:      l,
			modSHA:    modSHA,
			isRuntime: l.Language == "profile",
			fromEntry: fromEntry,
		})
		if l.ID != "" {
			enqueue(l.ID)
		} else if l.KernelID != "" {
			enqueue(l.KernelID)
		}
	}

	if fromEntry {
		for _, k := range g.Kernels {
			if k != nil && idx.kernelMatchesEntries(k) {
				enqueue(k.ID)
			}
		}
	}

	for len(queue) > 0 {
		cur := queue[0]
		queue = queue[1:]
		for _, next := range adj[cur] {
			enqueue(next)
		}
	}

	for _, k := range g.Kernels {
		if k == nil || !visited[k.ID] {
			continue
		}
		ev := "callgraph:device-call"
		if fromEntry {
			ev = "callgraph:entry"
		}
		idx.reachedKernels = append(idx.reachedKernels, indexedKernel{
			modSHA:    kernelCubinSHA(k),
			name:      k.Name,
			fromEntry: fromEntry,
			evidence:  ev,
		})
	}
}

func kernelCubinSHA(k *Kernel) string {
	if k == nil {
		return ""
	}
	if rest, ok := strings.CutPrefix(k.ID, "cubin:"); ok {
		if sha, _, ok := strings.Cut(rest, ":"); ok && len(sha) == 64 {
			return strings.ToLower(sha)
		}
	}
	return ""
}

func launchCubinSHA(l *LaunchSite, kernelByID map[string]*Kernel) string {
	if l == nil {
		return ""
	}
	if l.ModuleSHA256 != "" {
		return strings.ToLower(l.ModuleSHA256)
	}
	if l.KernelID != "" {
		if k := kernelByID[l.KernelID]; k != nil {
			if sha := kernelCubinSHA(k); sha != "" {
				return sha
			}
		}
		if rest, ok := strings.CutPrefix(l.KernelID, "cubin:"); ok {
			if sha, _, ok := strings.Cut(rest, ":"); ok && len(sha) == 64 {
				return strings.ToLower(sha)
			}
		}
	}
	if l.Compile != nil && l.Compile.OutputSHA256 != "" {
		return strings.ToLower(l.Compile.OutputSHA256)
	}
	return ""
}

func (idx *ReachIndex) launchMatchesEntries(l *LaunchSite) bool {
	for _, root := range idx.entries {
		if callerMatchesRoot(l.Caller, root) {
			return true
		}
		for _, f := range l.HostFrames {
			if callerMatchesRoot(f.Name, root) || callerMatchesRoot(f.Symbol, root) {
				return true
			}
		}
		if slices.Contains(l.NVTX, root) {
			return true
		}
		if len(l.NVTX) > 0 {
			if strings.Join(l.NVTX, " / ") == root || strings.Join(l.NVTX, "/") == root {
				return true
			}
		}
	}
	return false
}

func (idx *ReachIndex) kernelMatchesEntries(k *Kernel) bool {
	for _, root := range idx.entries {
		if k.ID == root || k.Name == root {
			return true
		}
		if noParams, base, ok := demangleParts(k.Name); ok {
			if noParams == root || unqualifyCPP(noParams) == root || base == root || unqualifyCPP(base) == root {
				return true
			}
		}
	}
	return false
}

func callerMatchesRoot(caller, root string) bool {
	caller = strings.TrimSpace(caller)
	root = strings.TrimSpace(root)
	if caller == "" || root == "" {
		return false
	}
	if caller == root {
		return true
	}
	// Strip trailing C++ parameter signature: "app::run(int)" -> "app::run".
	clean := caller
	if idx := strings.IndexByte(clean, '('); idx > 0 && !strings.HasPrefix(clean, "(") {
		clean = strings.TrimSpace(clean[:idx])
	}
	// Normalize Go method receiver: "(*pkg.Type).Method" -> "pkg.Type.Method".
	if strings.HasPrefix(clean, "(") {
		if end := strings.IndexByte(clean, ')'); end > 0 {
			recv := strings.TrimPrefix(clean[1:end], "*")
			clean = recv + clean[end+1:]
		}
	}
	if clean == root {
		return true
	}
	for _, sep := range []string{"::", ".", "/"} {
		if strings.HasSuffix(clean, sep+root) {
			return true
		}
	}
	return false
}

// Lookup resolves reachability and aggregated launch facts for symbol in the
// module identified by cubinSHA256 (or "" when inspecting a standalone .sass
// listing without cubin bytes).
func (idx *ReachIndex) Lookup(cubinSHA256, symbol string) KernelContext {
	if idx == nil {
		return KernelContext{}
	}
	sha := strings.ToLower(strings.TrimSpace(cubinSHA256))
	if symbol != "" {
		idx.ObserveModule(sha, []string{symbol})
	}

	// 1. Exact provenance join: (cubinSHA256, symbol).
	if sha != "" {
		var exact []indexedLaunch
		for _, il := range idx.launches {
			if il.modSHA == sha && il.site.KernelName == symbol {
				exact = append(exact, il)
			}
		}
		var reached *indexedKernel
		for i := range idx.reachedKernels {
			rk := &idx.reachedKernels[i]
			if rk.modSHA == sha && rk.name == symbol {
				reached = rk
				break
			}
		}
		if len(exact) > 0 || reached != nil {
			ev := "callgraph:sha256"
			if len(idx.entries) > 0 {
				ev = "callgraph:entry"
			} else if hasRuntimeLaunch(exact) {
				ev = "pprof:sha256"
			} else if reached != nil && len(exact) == 0 {
				ev = reached.evidence
			}
			return buildKernelContext(ReachActive, ev, exact)
		}
	}

	// 2. Exact symbol join when module SHA-256 is absent on either side (e.g.
	// Chrome trace, pprof without module_sha256, .sass listing, or extern "C"
	// kernel launched from CUDA/Go source). Launches carrying a conflicting
	// non-empty module SHA-256 never match.
	var bySymbol []indexedLaunch
	for _, il := range idx.launches {
		if sha != "" && il.modSHA != "" && il.modSHA != sha {
			continue
		}
		if il.site.KernelName == symbol {
			bySymbol = append(bySymbol, il)
		}
	}
	var reachedSym *indexedKernel
	for i := range idx.reachedKernels {
		rk := &idx.reachedKernels[i]
		if sha != "" && rk.modSHA != "" && rk.modSHA != sha {
			continue
		}
		if rk.name == symbol {
			reachedSym = rk
			break
		}
	}
	if len(bySymbol) > 0 || reachedSym != nil {
		ev := "source:symbol"
		switch {
		case len(idx.entries) > 0:
			ev = "callgraph:entry"
		case hasRuntimeLaunch(bySymbol):
			if sha == "" && hasHashedLaunch(bySymbol) {
				ev = "pprof:sha256"
			} else {
				ev = "pprof:symbol"
			}
		case reachedSym != nil && len(bySymbol) == 0:
			ev = reachedSym.evidence
		}
		return buildKernelContext(ReachActive, ev, bySymbol)
	}

	// 3. Source-only demangled C++ fallback.
	noParams, base, isMangled := demangleParts(symbol)
	if isMangled {
		normNoParams := normalizeCUDASymbolSpaces(noParams)
		unqualNoParams := normalizeCUDASymbolSpaces(unqualifyCPP(noParams))
		unqualBase := unqualifyCPP(base)

		// 3a. Template-qualified match (e.g. foo<64, 64> or ns::foo<int>).
		var specMatches []indexedLaunch
		for _, il := range idx.launches {
			if sha != "" && il.modSHA != "" && il.modSHA != sha {
				continue
			}
			kn := normalizeCUDASymbolSpaces(il.site.KernelName)
			if kn != "" && (kn == normNoParams || kn == unqualNoParams) {
				specMatches = append(specMatches, il)
			}
		}
		if len(specMatches) > 0 {
			if idx.countSiblingsByNoParams(sha, unqualNoParams) > 1 {
				if idx.runtimeDisambiguatesBase(sha, unqualBase) {
					return KernelContext{Status: ReachLinkedOnly, Evidence: "unreached"}
				}
				return KernelContext{Status: ReachUnknown, Evidence: "source:demangled"}
			}
			ev := "source:demangled"
			if len(idx.entries) > 0 {
				ev = "callgraph:entry"
			}
			return buildKernelContext(ReachActive, ev, specMatches)
		}

		// 3b. Unspecialized base-name match (e.g. .cu or Go names "foo" without
		// template args, while cubin has mangled C++ symbol(s) for "foo").
		var baseMatches []indexedLaunch
		for _, il := range idx.launches {
			if sha != "" && il.modSHA != "" && il.modSHA != sha {
				continue
			}
			kn := strings.TrimSpace(il.site.KernelName)
			if kn == "" || strings.Contains(kn, "<") {
				continue
			}
			if unqualifyCPP(kn) == unqualBase {
				baseMatches = append(baseMatches, il)
			}
		}
		var reachedBase *indexedKernel
		for i := range idx.reachedKernels {
			rk := &idx.reachedKernels[i]
			if sha != "" && rk.modSHA != "" && rk.modSHA != sha {
				continue
			}
			if strings.Contains(rk.name, "<") {
				continue
			}
			if _, rkBase, ok := demangleParts(rk.name); ok {
				if unqualifyCPP(rkBase) == unqualBase {
					reachedBase = rk
					break
				}
			} else if unqualifyCPP(rk.name) == unqualBase {
				reachedBase = rk
				break
			}
		}
		if len(baseMatches) > 0 || reachedBase != nil {
			if idx.countSiblingsByBase(sha, unqualBase) > 1 {
				if idx.runtimeDisambiguatesBase(sha, unqualBase) {
					return KernelContext{Status: ReachLinkedOnly, Evidence: "unreached"}
				}
				return KernelContext{Status: ReachUnknown, Evidence: "source:demangled"}
			}
			ev := "source:demangled"
			if len(idx.entries) > 0 {
				ev = "callgraph:entry"
			}
			return buildKernelContext(ReachActive, ev, baseMatches)
		}
	}

	return KernelContext{Status: ReachLinkedOnly, Evidence: "unreached"}
}

func (idx *ReachIndex) symbolPool(sha string) map[string]bool {
	if sha != "" {
		if set := idx.moduleSymbols[sha]; len(set) > 0 {
			return set
		}
	}
	return idx.allSymbols
}

func (idx *ReachIndex) countSiblingsByNoParams(sha, wantUnqualNoParams string) int {
	n := 0
	for sym := range idx.symbolPool(sha) {
		noParams, _, ok := demangleParts(sym)
		if !ok {
			continue
		}
		if normalizeCUDASymbolSpaces(unqualifyCPP(noParams)) == wantUnqualNoParams {
			n++
		}
	}
	return n
}

func (idx *ReachIndex) countSiblingsByBase(sha, wantUnqualBase string) int {
	n := 0
	for sym := range idx.symbolPool(sha) {
		_, base, ok := demangleParts(sym)
		if ok {
			if unqualifyCPP(base) == wantUnqualBase {
				n++
			}
		} else if unqualifyCPP(sym) == wantUnqualBase {
			n++
		}
	}
	return n
}

func (idx *ReachIndex) runtimeDisambiguatesBase(sha, wantUnqualBase string) bool {
	if !idx.hasRuntimeProfile {
		return false
	}
	for _, il := range idx.launches {
		if !il.isRuntime {
			continue
		}
		if sha != "" && il.modSHA != "" && il.modSHA != sha {
			continue
		}
		if _, base, ok := demangleParts(il.site.KernelName); ok {
			if unqualifyCPP(base) == wantUnqualBase {
				return true
			}
		} else if unqualifyCPP(stripCUDATemplateAndScope(il.site.KernelName)) == wantUnqualBase {
			return true
		}
	}
	return false
}

func demangleParts(symbol string) (noParams, base string, ok bool) {
	np, err := demangle.ToString(symbol, demangle.NoParams)
	if err != nil || np == "" || np == symbol {
		return "", "", false
	}
	b, err := demangle.ToString(symbol, demangle.NoParams, demangle.NoTemplateParams)
	if err != nil || b == "" {
		b = stripCUDATemplateAndScope(np)
	}
	return np, b, true
}

func unqualifyCPP(name string) string {
	s := strings.TrimSpace(name)
	// Strip leading namespace qualifiers outside template parameter lists.
	depth := 0
	lastSep := -1
	for i := 0; i+1 < len(s); i++ {
		switch s[i] {
		case '<':
			depth++
		case '>':
			if depth > 0 {
				depth--
			}
		case ':':
			if depth == 0 && s[i+1] == ':' {
				lastSep = i
				i++
			}
		}
	}
	if lastSep >= 0 {
		return strings.TrimSpace(s[lastSep+2:])
	}
	return s
}

func hasRuntimeLaunch(launches []indexedLaunch) bool {
	for _, il := range launches {
		if il.isRuntime {
			return true
		}
	}
	return false
}

func hasHashedLaunch(launches []indexedLaunch) bool {
	for _, il := range launches {
		if il.modSHA != "" {
			return true
		}
	}
	return false
}

func buildKernelContext(status ReachStatus, evidence string, launches []indexedLaunch) KernelContext {
	kc := KernelContext{
		Status:      status,
		Evidence:    evidence,
		LaunchCount: len(launches),
	}
	if len(launches) == 0 {
		return kc
	}

	allBlockKnown := true
	var agreedBlock [3]int64
	haveFirstBlock := false

	allSmemKnown := true
	anySmemKnown := false
	var smemMin, smemMax int64

	for _, il := range launches {
		s := il.site
		bKnown := s.Block[0].Known && s.Block[1].Known && s.Block[2].Known &&
			s.Block[0].Value > 0 && s.Block[1].Value > 0 && s.Block[2].Value > 0
		for axis := range 3 {
			if s.Block[axis].Known && s.Block[axis].Value > 0 {
				if int(s.Block[axis].Value) > kc.BlockMax[axis] {
					kc.BlockMax[axis] = int(s.Block[axis].Value)
				}
			}
		}
		if !bKnown {
			allBlockKnown = false
		} else {
			cur := [3]int64{s.Block[0].Value, s.Block[1].Value, s.Block[2].Value}
			if !haveFirstBlock {
				agreedBlock = cur
				haveFirstBlock = true
			} else if agreedBlock != cur {
				allBlockKnown = false
			}
		}

		if !s.DynamicSmem.Known {
			allSmemKnown = false
		} else {
			v := s.DynamicSmem.Value
			if !anySmemKnown {
				smemMin, smemMax = v, v
				anySmemKnown = true
			} else {
				if v < smemMin {
					smemMin = v
				}
				if v > smemMax {
					smemMax = v
				}
			}
		}
	}

	if allBlockKnown && haveFirstBlock {
		kc.Block = [3]ConstInt{
			{Value: agreedBlock[0], Known: true},
			{Value: agreedBlock[1], Known: true},
			{Value: agreedBlock[2], Known: true},
		}
	}
	if allSmemKnown && anySmemKnown {
		kc.DynSmemMin = ConstInt{Value: smemMin, Known: true}
	}
	if anySmemKnown {
		kc.DynSmemMax = ConstInt{Value: smemMax, Known: true}
	}
	return kc
}
