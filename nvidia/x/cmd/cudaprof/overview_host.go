package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

const (
	hostMaxSites      = 256
	hostMaxSpans      = 2000
	hostSnippetRadius = 10
	hostMaxLineBytes  = 200
)

type hostGoBuild struct {
	GoVersion   string `json:"go_version,omitempty"`
	MainModule  string `json:"main_module,omitempty"`
	VCSRevision string `json:"vcs_revision,omitempty"`
	VCSModified string `json:"vcs_modified,omitempty"`
}

type hostSnippet struct {
	StartLine int      `json:"start_line"`
	FocusLine int      `json:"focus_line"`
	Lines     []string `json:"lines"`
}

type hostCodeSite struct {
	ID         string       `json:"id"`
	Kernel     string       `json:"kernel,omitempty"`
	Func       string       `json:"func"`
	File       string       `json:"file"`
	Line       int          `json:"line"`
	Stack      []string     `json:"stack,omitempty"`
	Provenance string       `json:"provenance"` // "dynamic_stack", "static_source", "static_source_ambiguous"
	Ambiguous  []string     `json:"ambiguous,omitempty"`
	Snippet    *hostSnippet `json:"snippet,omitempty"`
}

type hostTimelineSpan struct {
	Kind       string `json:"kind"` // "api_stall", "go_launch"
	Label      string `json:"label"`
	Start      int64  `json:"start_ns"`
	End        int64  `json:"end_ns"`
	Depth      int    `json:"depth"`
	SiteID     string `json:"site_id,omitempty"`
	Provenance string `json:"provenance,omitempty"`
	RefID      string `json:"ref_id,omitempty"`
}

type overviewHostData struct {
	GoBuild     *hostGoBuild
	HostLabel   string
	Sources     map[string]hostCodeSite // siteID -> site
	KernelSites map[string]string       // kernelName -> siteID
	ScopeSites  map[string]string       // scopeName -> siteID
	RawSpans    []hostTimelineSpan      // absolute timestamps before origin subtraction
}

func (h *overviewHostData) hasGoUI() bool {
	if h == nil {
		return false
	}
	return h.GoBuild != nil || len(h.Sources) > 0 || len(h.RawSpans) > 0
}

// resolveOverviewHost extracts Go build metadata, embedded dynamic host stacks
// (if retained), and optional static Go launch-site snippets from srcDir.
// When no Go metadata, stacks, or source matches exist, it returns nil so
// non-Go captures stay completely language-neutral.
func resolveOverviewHost(cap *cudaprof.Capture, records timeline.Records, srcDir string) *overviewHostData {
	out := &overviewHostData{
		Sources:     make(map[string]hostCodeSite),
		KernelSites: make(map[string]string),
		ScopeSites:  make(map[string]string),
	}

	if cap != nil {
		out.GoBuild = readGoBuildIdentity(cap)
	}

	// Collect observed kernel names (weighted by total duration) and NVTX scope names.
	kernelDur := make(map[string]int64)
	for _, a := range records.Activities {
		if a.Name != "" && a.End > a.Start {
			kernelDur[a.Name] += a.End - a.Start
		}
	}
	scopeNames := make(map[string]bool)
	for _, r := range records.Ranges {
		if r.Name != "" {
			scopeNames[r.Name] = true
		}
	}

	nextSiteID := 1
	allocSiteID := func() string {
		id := fmt.Sprintf("s%d", nextSiteID)
		nextSiteID++
		return id
	}

	// Tier 2: Dynamic host stacks from embedded stacks-*.jsonl or external-stacks-v1.json.
	if cap != nil {
		dynSites := readDynamicHostSites(cap, srcDir)
		for _, site := range dynSites {
			if len(out.Sources) >= hostMaxSites {
				break
			}
			site.ID = allocSiteID()
			out.Sources[site.ID] = site
			if site.Kernel != "" {
				if _, exists := out.KernelSites[site.Kernel]; !exists {
					out.KernelSites[site.Kernel] = site.ID
				}
			}
		}
	}

	// Tier 3: Static Go AST scan when -src is provided.
	if srcDir != "" && (len(kernelDur) > 0 || len(scopeNames) > 0) {
		targets := make(map[string]bool, len(kernelDur)+len(scopeNames))
		for k := range kernelDur {
			targets[k] = true
		}
		for s := range scopeNames {
			targets[s] = true
		}
		staticMatches := scanGoSourceSites(srcDir, targets)

		// Prioritize kernels by descending GPU duration, then scopes alphabetically.
		type rankedTarget struct {
			name    string
			isScope bool
			dur     int64
		}
		ranked := make([]rankedTarget, 0, len(staticMatches))
		for name := range staticMatches {
			if _, ok := out.KernelSites[name]; ok {
				continue // dynamic stack takes precedence
			}
			ranked = append(ranked, rankedTarget{
				name:    name,
				isScope: kernelDur[name] == 0 && scopeNames[name],
				dur:     kernelDur[name],
			})
		}
		sort.Slice(ranked, func(i, j int) bool {
			if ranked[i].isScope != ranked[j].isScope {
				return !ranked[i].isScope
			}
			if ranked[i].dur != ranked[j].dur {
				return ranked[i].dur > ranked[j].dur
			}
			return ranked[i].name < ranked[j].name
		})

		snippetCache := make(map[string][]string)
		for _, rt := range ranked {
			if len(out.Sources) >= hostMaxSites {
				break
			}
			cands := staticMatches[rt.name]
			if len(cands) == 0 {
				continue
			}
			primary := cands[0]
			prov := "static_source"
			var amb []string
			if len(cands) > 1 {
				prov = "static_source_ambiguous"
				limit := len(cands)
				if limit > 8 {
					limit = 8
				}
				for _, c := range cands[1:limit] {
					amb = append(amb, fmt.Sprintf("%s:%d", c.relFile, c.line))
				}
			}
			snip := loadSnippetCached(primary.absFile, primary.line, snippetCache)
			site := hostCodeSite{
				ID:         allocSiteID(),
				Kernel:     rt.name,
				Func:       primary.fn,
				File:       primary.relFile,
				Line:       primary.line,
				Provenance: prov,
				Ambiguous:  amb,
				Snippet:    snip,
			}
			out.Sources[site.ID] = site
			if rt.isScope {
				out.ScopeSites[rt.name] = site.ID
			} else {
				out.KernelSites[rt.name] = site.ID
			}
		}
	}

	if !out.hasGoUI() {
		return nil
	}

	out.HostLabel = "Host · Go"

	// Populate Host · Go track spans:
	// 1. Blocking host CUDA API calls >= 1 ms (e.g. cuStreamSynchronize, cuMemcpyDtoH, cuModuleLoadDataEx).
	for i, c := range records.Calls {
		if c.Start < 0 || c.End <= c.Start {
			continue
		}
		if c.End-c.Start < timelineSignificantGapNanos {
			continue
		}
		out.RawSpans = append(out.RawSpans, hostTimelineSpan{
			Kind:       "api_stall",
			Label:      c.Name(),
			Start:      c.Start,
			End:        c.End,
			Provenance: "host_api",
			RefID:      overviewRefID(cudaprof.Reference{Journal: c.Journal, Kind: "call", Index: i}),
		})
	}

	// 2. If we have matched Go launch sites for activities, also emit compact
	// coalesced Go caller spans on the Host · Go track so users can click
	// directly on the Host · Go lane to inspect the Go launch site.
	if len(out.KernelSites) > 0 {
		out.RawSpans = append(out.RawSpans, buildGoLaunchSpans(records.Activities, out.KernelSites, out.Sources)...)
	}

	return out
}

func readGoBuildIdentity(cap *cudaprof.Capture) *hostGoBuild {
	data, ok := cap.Files["capture-status.json"]
	if !ok {
		return nil
	}
	var env struct {
		Status struct {
			TargetEnvironment *struct {
				Executable *struct {
					Go *hostGoBuild `json:"go"`
				} `json:"executable"`
			} `json:"target_environment"`
		} `json:"status"`
	}
	if err := json.Unmarshal(data, &env); err != nil {
		return nil
	}
	if env.Status.TargetEnvironment == nil || env.Status.TargetEnvironment.Executable == nil || env.Status.TargetEnvironment.Executable.Go == nil {
		return nil
	}
	g := env.Status.TargetEnvironment.Executable.Go
	if g.GoVersion == "" && g.MainModule == "" {
		return nil
	}
	return g
}

func readDynamicHostSites(cap *cudaprof.Capture, srcDir string) []hostCodeSite {
	var names []string
	for name := range cap.Files {
		if strings.HasPrefix(name, "stacks-") && strings.HasSuffix(name, ".jsonl") && !strings.Contains(name, "python-wall-") {
			names = append(names, name)
		}
	}
	sort.Strings(names)
	if len(names) == 0 {
		return nil
	}
	seen := make(map[string]bool)
	snippetCache := make(map[string][]string)
	var out []hostCodeSite
	for _, name := range names {
		recs, err := cudaprof.ReadStackJournal(bytes.NewReader(cap.Files[name]), cudaprof.StackLimits{})
		if err != nil {
			continue
		}
		for _, rec := range recs {
			if len(rec.Frames) == 0 {
				continue
			}
			// Pick first user-facing frame (skip runtime/purego internals).
			chosen := rec.Frames[0]
			var stackLines []string
			for _, f := range rec.Frames {
				if len(stackLines) < 8 {
					stackLines = append(stackLines, fmt.Sprintf("%s (%s:%d)", f.Function, filepath.Base(f.File), f.Line))
				}
			}
			for _, f := range rec.Frames {
				if !isInternalGoFrame(f.Function) {
					chosen = f
					break
				}
			}
			key := fmt.Sprintf("%s:%d:%s", chosen.File, chosen.Line, chosen.Function)
			if seen[key] {
				continue
			}
			seen[key] = true
			snip := loadSnippetFromSources(cap, srcDir, chosen.File, int(chosen.Line), snippetCache)
			out = append(out, hostCodeSite{
				Func:       chosen.Function,
				File:       chosen.File,
				Line:       int(chosen.Line),
				Stack:      stackLines,
				Provenance: "dynamic_stack",
				Snippet:    snip,
			})
			if len(out) >= hostMaxSites {
				return out
			}
		}
	}
	return out
}

func isInternalGoFrame(fn string) bool {
	return strings.HasPrefix(fn, "runtime.") ||
		strings.HasPrefix(fn, "syscall.") ||
		strings.Contains(fn, "ebitengine/purego") ||
		strings.Contains(fn, "nvidia/internal/cudainject")
}

type staticCandidate struct {
	absFile string
	relFile string
	line    int
	fn      string
	inFunc  bool
}

func scanGoSourceSites(srcDir string, targets map[string]bool) map[string][]staticCandidate {
	absRoot, err := filepath.Abs(srcDir)
	if err != nil {
		return nil
	}
	info, err := os.Stat(absRoot)
	if err != nil || !info.IsDir() {
		return nil
	}

	var goFiles []string
	_ = filepath.WalkDir(absRoot, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		if d.IsDir() {
			base := d.Name()
			if base == ".git" || base == "vendor" || base == "testdata" || base == "node_modules" {
				return filepath.SkipDir
			}
			return nil
		}
		if strings.HasSuffix(d.Name(), ".go") && !strings.HasSuffix(d.Name(), "_test.go") {
			goFiles = append(goFiles, path)
		}
		return nil
	})
	sort.Strings(goFiles)

	results := make(map[string][]staticCandidate)
	seen := make(map[string]bool)
	fset := token.NewFileSet()

	for _, path := range goFiles {
		f, err := parser.ParseFile(fset, path, nil, 0)
		if err != nil {
			continue
		}
		rel, err := filepath.Rel(absRoot, path)
		if err != nil {
			rel = filepath.Base(path)
		}
		rel = filepath.ToSlash(rel)

		// Walk top-level declarations directly so enclosing func name is exact.
		for _, decl := range f.Decls {
			fnName := "(package)"
			inFunc := false
			if fd, ok := decl.(*ast.FuncDecl); ok {
				fnName = formatFuncDeclName(fd)
				inFunc = true
			}
			ast.Inspect(decl, func(n ast.Node) bool {
				lit, ok := n.(*ast.BasicLit)
				if !ok || lit.Kind != token.STRING {
					return true
				}
				val, err := strconv.Unquote(lit.Value)
				if err != nil || !targets[val] {
					return true
				}
				line := fset.Position(lit.Pos()).Line
				dedup := fmt.Sprintf("%s\x00%s\x00%d", val, rel, line)
				if seen[dedup] {
					return true
				}
				seen[dedup] = true
				results[val] = append(results[val], staticCandidate{
					absFile: path,
					relFile: rel,
					line:    line,
					fn:      fnName,
					inFunc:  inFunc,
				})
				return true
			})
		}
	}

	// Sort candidates deterministically: prefer in-function sites, then file/line.
	for k, cands := range results {
		sort.Slice(cands, func(i, j int) bool {
			if cands[i].inFunc != cands[j].inFunc {
				return cands[i].inFunc
			}
			if cands[i].relFile != cands[j].relFile {
				return cands[i].relFile < cands[j].relFile
			}
			return cands[i].line < cands[j].line
		})
		results[k] = cands
	}
	return results
}

func formatFuncDeclName(fd *ast.FuncDecl) string {
	if fd == nil || fd.Name == nil {
		return ""
	}
	if fd.Recv == nil || len(fd.Recv.List) == 0 {
		return fd.Name.Name
	}
	recv := formatExprType(fd.Recv.List[0].Type)
	if recv == "" {
		return fd.Name.Name
	}
	return fmt.Sprintf("(%s).%s", recv, fd.Name.Name)
}

func formatExprType(expr ast.Expr) string {
	switch t := expr.(type) {
	case *ast.StarExpr:
		return "*" + formatExprType(t.X)
	case *ast.Ident:
		return t.Name
	case *ast.IndexExpr:
		return formatExprType(t.X)
	default:
		return ""
	}
}

func loadSnippetFromSources(cap *cudaprof.Capture, srcDir, file string, line int, cache map[string][]string) *hostSnippet {
	if line <= 0 || file == "" {
		return nil
	}
	if cap != nil {
		if data, ok := cap.Files[file]; ok {
			return sliceSnippet(splitLines(data), line)
		}
	}
	if filepath.IsAbs(file) {
		if sn := loadSnippetCached(file, line, cache); sn != nil {
			return sn
		}
	}
	if srcDir != "" {
		if sn := loadSnippetCached(filepath.Join(srcDir, file), line, cache); sn != nil {
			return sn
		}
	}
	return nil
}

func loadSnippetCached(absPath string, line int, cache map[string][]string) *hostSnippet {
	if line <= 0 || absPath == "" {
		return nil
	}
	lines, ok := cache[absPath]
	if !ok {
		data, err := os.ReadFile(absPath)
		if err != nil {
			cache[absPath] = nil
			return nil
		}
		lines = splitLines(data)
		cache[absPath] = lines
	}
	if len(lines) == 0 {
		return nil
	}
	return sliceSnippet(lines, line)
}

func splitLines(data []byte) []string {
	var out []string
	sc := bufio.NewScanner(bytes.NewReader(data))
	sc.Buffer(make([]byte, 0, 16*1024), 1024*1024)
	for sc.Scan() {
		s := sc.Text()
		if len(s) > hostMaxLineBytes {
			s = s[:hostMaxLineBytes] + "…"
		}
		out = append(out, s)
	}
	return out
}

func sliceSnippet(lines []string, focusLine int) *hostSnippet {
	if len(lines) == 0 || focusLine < 1 || focusLine > len(lines) {
		return nil
	}
	start := focusLine - hostSnippetRadius
	if start < 1 {
		start = 1
	}
	end := focusLine + hostSnippetRadius
	if end > len(lines) {
		end = len(lines)
	}
	sub := make([]string, end-start+1)
	copy(sub, lines[start-1:end])
	return &hostSnippet{
		StartLine: start,
		FocusLine: focusLine,
		Lines:     sub,
	}
}

// buildGoLaunchSpans groups consecutive GPU activities sharing the same Go
// source site (separated by <1 ms) into compact Host · Go launch-site spans.
func buildGoLaunchSpans(activities []timeline.Activity, kernelSites map[string]string, sources map[string]hostCodeSite) []hostTimelineSpan {
	type matchedAct struct {
		start, end int64
		siteID     string
	}
	var matched []matchedAct
	for _, a := range activities {
		if a.Start < 0 || a.End <= a.Start {
			continue
		}
		sid := kernelSites[a.Name]
		if sid == "" {
			continue
		}
		matched = append(matched, matchedAct{start: a.Start, end: a.End, siteID: sid})
	}
	if len(matched) == 0 {
		return nil
	}
	sort.Slice(matched, func(i, j int) bool {
		if matched[i].start != matched[j].start {
			return matched[i].start < matched[j].start
		}
		return matched[i].end < matched[j].end
	})

	var spans []hostTimelineSpan
	for _, m := range matched {
		site := sources[m.siteID]
		lbl := site.Func
		if lbl == "" || lbl == "(package)" {
			lbl = fmt.Sprintf("%s:%d", filepath.Base(site.File), site.Line)
		}
		if len(spans) > 0 {
			last := &spans[len(spans)-1]
			if last.SiteID == m.siteID && m.start-last.End < timelineSignificantGapNanos {
				if m.end > last.End {
					last.End = m.end
				}
				continue
			}
		}
		spans = append(spans, hostTimelineSpan{
			Kind:       "go_launch",
			Label:      lbl,
			Start:      m.start,
			End:        m.end,
			SiteID:     m.siteID,
			Provenance: site.Provenance,
		})
	}
	return spans
}

// finalizeHostSpans converts raw host spans to relative timestamps, caps them
// at hostMaxSpans, and assigns stacked depth lanes.
func finalizeHostSpans(raw []hostTimelineSpan, origin int64) ([]hostTimelineSpan, int) {
	if len(raw) == 0 {
		return nil, 0
	}
	cp := make([]hostTimelineSpan, len(raw))
	copy(cp, raw)
	if len(cp) > hostMaxSpans {
		// Prioritize blocking API stalls, then longest spans.
		sort.Slice(cp, func(i, j int) bool {
			ai, aj := cp[i].Kind == "api_stall", cp[j].Kind == "api_stall"
			if ai != aj {
				return ai
			}
			di, dj := cp[i].End-cp[i].Start, cp[j].End-cp[j].Start
			if di != dj {
				return di > dj
			}
			return cp[i].Start < cp[j].Start
		})
		cp = cp[:hostMaxSpans]
	}
	sort.Slice(cp, func(i, j int) bool {
		if cp[i].Start != cp[j].Start {
			return cp[i].Start < cp[j].Start
		}
		if cp[i].End != cp[j].End {
			return cp[i].End > cp[j].End
		}
		return cp[i].Label < cp[j].Label
	})

	var laneEnds []int64
	maxDepth := 0
	for i := range cp {
		s := &cp[i]
		depth := -1
		for d, end := range laneEnds {
			if end <= s.Start {
				depth = d
				break
			}
		}
		if depth == -1 {
			if len(laneEnds) < 3 {
				depth = len(laneEnds)
				laneEnds = append(laneEnds, s.End)
			} else {
				// Clamp to 3 compact rows by choosing the lane ending earliest.
				depth = 0
				for d := 1; d < len(laneEnds); d++ {
					if laneEnds[d] < laneEnds[depth] {
						depth = d
					}
				}
				if s.End > laneEnds[depth] {
					laneEnds[depth] = s.End
				}
			}
		} else {
			laneEnds[depth] = s.End
		}
		s.Depth = depth
		s.Start -= origin
		s.End -= origin
		if s.Start < 0 {
			s.Start = 0
		}
		if depth+1 > maxDepth {
			maxDepth = depth + 1
		}
	}
	return cp, maxDepth
}
