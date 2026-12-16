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

type entryListFlag struct{ dst *[]string }

func (f entryListFlag) String() string {
	if f.dst == nil {
		return ""
	}
	return strings.Join(*f.dst, ",")
}

func (f entryListFlag) Set(s string) error {
	var added int
	for part := range strings.SplitSeq(s, ",") {
		if part = strings.TrimSpace(part); part != "" {
			*f.dst = append(*f.dst, part)
			added++
		}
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

func openChromeTrace(path string) (*Graph, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	return ReadChromeTrace(path, f)
}

func loadActiveSource(path string) (*Graph, error) {
	lower := strings.ToLower(path)
	if strings.HasSuffix(lower, ".trace.json") || strings.HasSuffix(lower, ".trace.json.gz") {
		return openChromeTrace(path)
	}
	return readProfilePath(path, true)
}

func loadCallgraphSource(path string) (*Graph, error) {
	lower := strings.ToLower(path)
	switch {
	case strings.HasSuffix(lower, ".trace.json") || strings.HasSuffix(lower, ".trace.json.gz"):
		return openChromeTrace(path)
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
		if sym != "" {
			set[sym] = true
			idx.allSymbols[sym] = true
		}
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
		if k != nil {
			kernelByID[k.ID] = k
			idx.ObserveModule(cubinSHAFromID(k.ID), []string{k.Name})
		}
	}

	adj := make(map[string][]string)
	for _, e := range g.Edges {
		if e.Kind == "launch" || e.Kind == "go-launch" || e.Kind == "device-call" {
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
		idx.launches = append(idx.launches, indexedLaunch{
			site:      l,
			modSHA:    launchCubinSHA(l, kernelByID),
			isRuntime: l.Language == "profile",
			fromEntry: fromEntry,
		})
		if l.ID != "" {
			enqueue(l.ID)
		} else {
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

	ev := "callgraph:device-call"
	if fromEntry {
		ev = "callgraph:entry"
	}
	for _, k := range g.Kernels {
		if k != nil && visited[k.ID] {
			idx.reachedKernels = append(idx.reachedKernels, indexedKernel{
				modSHA:    cubinSHAFromID(k.ID),
				name:      k.Name,
				fromEntry: fromEntry,
				evidence:  ev,
			})
		}
	}
}

func cubinSHAFromID(id string) string {
	if rest, ok := strings.CutPrefix(id, "cubin:"); ok {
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
	if k := kernelByID[l.KernelID]; k != nil {
		if sha := cubinSHAFromID(k.ID); sha != "" {
			return sha
		}
	}
	if sha := cubinSHAFromID(l.KernelID); sha != "" {
		return sha
	}
	if l.Compile != nil && l.Compile.OutputSHA256 != "" {
		return strings.ToLower(l.Compile.OutputSHA256)
	}
	return ""
}

func (idx *ReachIndex) launchMatchesEntries(l *LaunchSite) bool {
	for _, root := range idx.entries {
		if callerMatchesRoot(l.Caller, root) || slices.Contains(l.NVTX, root) {
			return true
		}
		for _, f := range l.HostFrames {
			if callerMatchesRoot(f.Name, root) || callerMatchesRoot(f.Symbol, root) {
				return true
			}
		}
		if len(l.NVTX) > 0 && (strings.Join(l.NVTX, " / ") == root || strings.Join(l.NVTX, "/") == root) {
			return true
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
	caller, root = strings.TrimSpace(caller), strings.TrimSpace(root)
	if caller == "" || root == "" {
		return false
	}
	if caller == root {
		return true
	}
	clean := caller
	if idx := strings.IndexByte(clean, '('); idx > 0 && !strings.HasPrefix(clean, "(") {
		clean = strings.TrimSpace(clean[:idx])
	}
	if strings.HasPrefix(clean, "(") {
		if end := strings.IndexByte(clean, ')'); end > 0 {
			clean = strings.TrimPrefix(clean[1:end], "*") + clean[end+1:]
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

func shaCompatible(wantSHA, haveSHA string) bool {
	return wantSHA == "" || haveSHA == "" || haveSHA == wantSHA
}

func (idx *ReachIndex) filterLaunches(sha string, exactSHA bool, match func(string) bool) []indexedLaunch {
	var out []indexedLaunch
	for _, il := range idx.launches {
		if exactSHA && il.modSHA != sha {
			continue
		}
		if !exactSHA && !shaCompatible(sha, il.modSHA) {
			continue
		}
		if match(il.site.KernelName) {
			out = append(out, il)
		}
	}
	return out
}

func (idx *ReachIndex) findReached(sha string, exactSHA bool, match func(string) bool) *indexedKernel {
	for i := range idx.reachedKernels {
		rk := &idx.reachedKernels[i]
		if exactSHA && rk.modSHA != sha {
			continue
		}
		if !exactSHA && !shaCompatible(sha, rk.modSHA) {
			continue
		}
		if match(rk.name) {
			return rk
		}
	}
	return nil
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
	eqSym := func(name string) bool { return name == symbol }

	// 1. Exact provenance join: (cubinSHA256, symbol).
	if sha != "" {
		exact := idx.filterLaunches(sha, true, eqSym)
		reached := idx.findReached(sha, true, eqSym)
		if len(exact) > 0 || reached != nil {
			ev := "callgraph:sha256"
			switch {
			case len(idx.entries) > 0:
				ev = "callgraph:entry"
			case hasLaunchProp(exact, func(il indexedLaunch) bool { return il.isRuntime }):
				ev = "pprof:sha256"
			case reached != nil && len(exact) == 0:
				ev = reached.evidence
			}
			return buildKernelContext(ReachActive, ev, exact)
		}
	}

	// 2. Exact symbol join when module SHA-256 is absent on either side.
	bySymbol := idx.filterLaunches(sha, false, eqSym)
	reachedSym := idx.findReached(sha, false, eqSym)
	if len(bySymbol) > 0 || reachedSym != nil {
		ev := "source:symbol"
		switch {
		case len(idx.entries) > 0:
			ev = "callgraph:entry"
		case hasLaunchProp(bySymbol, func(il indexedLaunch) bool { return il.isRuntime }):
			if sha == "" && hasLaunchProp(bySymbol, func(il indexedLaunch) bool { return il.modSHA != "" }) {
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
	if noParams, base, isMangled := demangleParts(symbol); isMangled {
		normNoParams := normalizeCUDASymbolSpaces(noParams)
		unqualNoParams := normalizeCUDASymbolSpaces(unqualifyCPP(noParams))
		unqualBase := unqualifyCPP(base)
		demangledEv := "source:demangled"
		if len(idx.entries) > 0 {
			demangledEv = "callgraph:entry"
		}

		// 3a. Template-qualified match.
		specMatches := idx.filterLaunches(sha, false, func(name string) bool {
			kn := normalizeCUDASymbolSpaces(name)
			return kn != "" && (kn == normNoParams || kn == unqualNoParams)
		})
		if len(specMatches) > 0 {
			return idx.resolveDemangled(sha, unqualBase, idx.countSiblings(sha, func(sym string) bool {
				np, _, ok := demangleParts(sym)
				return ok && normalizeCUDASymbolSpaces(unqualifyCPP(np)) == unqualNoParams
			}), demangledEv, specMatches)
		}

		// 3b. Unspecialized base-name match.
		baseMatches := idx.filterLaunches(sha, false, func(name string) bool {
			kn := strings.TrimSpace(name)
			return kn != "" && !strings.Contains(kn, "<") && unqualifyCPP(kn) == unqualBase
		})
		reachedBase := idx.findReached(sha, false, func(name string) bool {
			if strings.Contains(name, "<") {
				return false
			}
			if _, rkBase, ok := demangleParts(name); ok {
				return unqualifyCPP(rkBase) == unqualBase
			}
			return unqualifyCPP(name) == unqualBase
		})
		if len(baseMatches) > 0 || reachedBase != nil {
			return idx.resolveDemangled(sha, unqualBase, idx.countSiblings(sha, func(sym string) bool {
				if _, b, ok := demangleParts(sym); ok {
					return unqualifyCPP(b) == unqualBase
				}
				return unqualifyCPP(sym) == unqualBase
			}), demangledEv, baseMatches)
		}
	}

	return KernelContext{Status: ReachLinkedOnly, Evidence: "unreached"}
}

func (idx *ReachIndex) resolveDemangled(sha, unqualBase string, siblings int, ev string, matches []indexedLaunch) KernelContext {
	if siblings > 1 {
		if idx.runtimeDisambiguatesBase(sha, unqualBase) {
			return KernelContext{Status: ReachLinkedOnly, Evidence: "unreached"}
		}
		return KernelContext{Status: ReachUnknown, Evidence: "source:demangled"}
	}
	return buildKernelContext(ReachActive, ev, matches)
}

func (idx *ReachIndex) countSiblings(sha string, match func(string) bool) int {
	pool := idx.allSymbols
	if sha != "" && len(idx.moduleSymbols[sha]) > 0 {
		pool = idx.moduleSymbols[sha]
	}
	n := 0
	for sym := range pool {
		if match(sym) {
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
		if !il.isRuntime || !shaCompatible(sha, il.modSHA) {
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
	depth, lastSep := 0, -1
	for i := 0; i+1 < len(s); i++ {
		switch s[i] {
		case '<':
			depth++
		case '>':
			depth = max(depth-1, 0)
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

func hasLaunchProp(launches []indexedLaunch, pred func(indexedLaunch) bool) bool {
	return slices.ContainsFunc(launches, pred)
}

func buildKernelContext(status ReachStatus, evidence string, launches []indexedLaunch) KernelContext {
	kc := KernelContext{Status: status, Evidence: evidence, LaunchCount: len(launches)}
	if len(launches) == 0 {
		return kc
	}
	allBlockKnown, haveFirstBlock := true, false
	var agreedBlock [3]int64
	allSmemKnown, anySmemKnown := true, false
	var smemMin, smemMax int64

	for _, il := range launches {
		s := il.site
		bKnown := true
		for axis := range 3 {
			if s.Block[axis].Known && s.Block[axis].Value > 0 {
				kc.BlockMax[axis] = max(kc.BlockMax[axis], int(s.Block[axis].Value))
			} else {
				bKnown = false
			}
		}
		if !bKnown {
			allBlockKnown = false
		} else {
			cur := [3]int64{s.Block[0].Value, s.Block[1].Value, s.Block[2].Value}
			if !haveFirstBlock {
				agreedBlock, haveFirstBlock = cur, true
			} else if agreedBlock != cur {
				allBlockKnown = false
			}
		}
		if !s.DynamicSmem.Known {
			allSmemKnown = false
		} else {
			v := s.DynamicSmem.Value
			if !anySmemKnown {
				smemMin, smemMax, anySmemKnown = v, v, true
			} else {
				smemMin, smemMax = min(smemMin, v), max(smemMax, v)
			}
		}
	}
	if allBlockKnown && haveFirstBlock {
		kc.Block = [3]ConstInt{{agreedBlock[0], true}, {agreedBlock[1], true}, {agreedBlock[2], true}}
	}
	if allSmemKnown && anySmemKnown {
		kc.DynSmemMin = ConstInt{Value: smemMin, Known: true}
	}
	if anySmemKnown {
		kc.DynSmemMax = ConstInt{Value: smemMax, Known: true}
	}
	return kc
}
