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

	// pyWallMaxCoalesceGapNanos is the maximum gap between consecutive Python
	// wall-clock stack samples on the same thread to merge into one span.
	pyWallMaxCoalesceGapNanos = int64(25_000_000) // 25 ms
	pyWallDefaultSampleDurNs  = int64(1_000_000)  // 1 ms fallback width for isolated sample
)

type hostGoBuild struct {
	GoVersion   string `json:"go_version,omitempty"`
	MainModule  string `json:"main_module,omitempty"`
	VCSRevision string `json:"vcs_revision,omitempty"`
	VCSModified string `json:"vcs_modified,omitempty"`
}

type hostProcessInfo struct {
	PID       uint32  `json:"pid"`
	Name      string  `json:"name,omitempty"`
	Role      string  `json:"role"`
	Label     string  `json:"label"`
	TPRank    *int    `json:"tp_rank,omitempty"`
	LocalRank *int    `json:"local_rank,omitempty"`
	WorldSize int     `json:"world_size,omitempty"`
	DeviceID  *uint32 `json:"device_id,omitempty"`
	GPUUUID   string  `json:"gpu_uuid,omitempty"`
}

type hostSnippet struct {
	StartLine int      `json:"start_line"`
	FocusLine int      `json:"focus_line"`
	Lines     []string `json:"lines"`
}

type hostCodeSite struct {
	ID         string       `json:"id"`
	Lang       string       `json:"lang,omitempty"`
	Kernel     string       `json:"kernel,omitempty"`
	Func       string       `json:"func"`
	File       string       `json:"file"`
	Line       int          `json:"line"`
	Stack      []string     `json:"stack,omitempty"`
	Provenance string       `json:"provenance"` // "dynamic_stack", "wall_stack_snapshot", "static_source", "static_source_ambiguous"
	Category   string       `json:"category,omitempty"`
	Ambiguous  []string     `json:"ambiguous,omitempty"`
	Snippet    *hostSnippet `json:"snippet,omitempty"`
}

type hostTimelineSpan struct {
	Kind        string `json:"kind"` // "api_stall", "go_launch", "py_launch", "py_scheduler", "py_tokenizer", "py_zmq", "py_gil", "py_dispatch", "py_wall"
	Label       string `json:"label"`
	Category    string `json:"category,omitempty"`
	Start       int64  `json:"start_ns"`
	End         int64  `json:"end_ns"`
	Depth       int    `json:"depth"`
	Process     uint32 `json:"process,omitempty"`
	Thread      uint32 `json:"thread,omitempty"`
	ProcessRole string `json:"process_role,omitempty"`
	SiteID      string `json:"site_id,omitempty"`
	Provenance  string `json:"provenance,omitempty"`
	RefID       string `json:"ref_id,omitempty"`
}

type overviewHostData struct {
	GoBuild     *hostGoBuild
	HostLabel   string
	HostLang    string
	LaneLabels  []string
	Processes   []hostProcessInfo
	MultiRank   *multiRankInfo
	Sources     map[string]hostCodeSite // siteID -> site
	KernelSites map[string]string       // kernelName -> siteID
	ScopeSites  map[string]string       // scopeName -> siteID
	RawSpans    []hostTimelineSpan      // absolute timestamps before origin subtraction
}

func (h *overviewHostData) hasHostUI() bool {
	if h == nil {
		return false
	}
	return h.GoBuild != nil || len(h.Sources) > 0 || len(h.RawSpans) > 0
}

// resolveOverviewHost extracts Go/Python host metadata, embedded dynamic host
// stacks (stacks-*.jsonl and stacks-python-wall-*.jsonl), and optional -src
// source snippets. When no Go or Python metadata, stacks, or source matches
// exist, it returns nil so non-Go/non-Python captures stay language-neutral.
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
	siteByKey := make(map[string]string) // "lang|file|line|func" -> siteID
	snippetCache := make(map[string][]string)
	srcIndex := buildSourceFileIndex(srcDir)

	internSite := func(site hostCodeSite) string {
		key := fmt.Sprintf("%s\x00%s\x00%d\x00%s", site.Lang, site.File, site.Line, site.Func)
		if existing, ok := siteByKey[key]; ok {
			return existing
		}
		if len(out.Sources) >= hostMaxSites {
			return ""
		}
		site.ID = fmt.Sprintf("s%d", nextSiteID)
		nextSiteID++
		if site.Snippet == nil && site.File != "" && site.Line > 0 {
			site.Snippet = loadSnippetFromSourcesIndexed(cap, srcDir, srcIndex, site.File, site.Line, snippetCache)
		}
		out.Sources[site.ID] = site
		siteByKey[key] = site.ID
		return site.ID
	}

	hasGo := out.GoBuild != nil
	hasPython := false
	hasOther := false

	// Track per-PID hints (process name, observed frames, CUDA API calls) for SGLang multi-process grouping.
	pidSignals := collectProcessSignals(cap, records)

	// Tier 2A: Dynamic launch/scope stacks from stacks-*.jsonl (both Go and Python).
	var pyLaunchRecords []cudaprof.StackRecord
	if cap != nil {
		dynSites, pyRecs, dynGo, dynPy := readDynamicHostSites(cap, srcDir, srcIndex, snippetCache)
		if dynGo {
			hasGo = true
		}
		if dynPy {
			hasPython = true
		}
		pyLaunchRecords = pyRecs
		for _, site := range dynSites {
			if site.Lang != "go" && site.Lang != "python" {
				hasOther = true
			}
			sid := internSite(site)
			if sid == "" {
				break
			}
			if site.Kernel != "" {
				if _, exists := out.KernelSites[site.Kernel]; !exists {
					out.KernelSites[site.Kernel] = sid
				}
			}
		}
	}

	// Tier 2B: Python wall-clock stack samples from stacks-python-wall-*.jsonl.
	var pyWallSamples []cudaprof.StackSample
	if cap != nil {
		pyWallSamples = readPythonWallSamples(cap)
		if len(pyWallSamples) > 0 {
			hasPython = true
			for _, s := range pyWallSamples {
				pidSignals.addSample(s)
			}
		}
	}
	for _, r := range pyLaunchRecords {
		pidSignals.addStackRecord(r)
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

		for _, rt := range ranked {
			if len(out.Sources) >= hostMaxSites {
				break
			}
			cands := staticMatches[rt.name]
			if len(cands) == 0 {
				continue
			}
			hasGo = true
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
			sid := internSite(hostCodeSite{
				Lang:       "go",
				Kernel:     rt.name,
				Func:       primary.fn,
				File:       primary.relFile,
				Line:       primary.line,
				Provenance: prov,
				Ambiguous:  amb,
				Snippet:    snip,
			})
			if sid == "" {
				break
			}
			if rt.isScope {
				out.ScopeSites[rt.name] = sid
			} else {
				out.KernelSites[rt.name] = sid
			}
		}
	}

	if !hasGo && !hasPython && !hasOther {
		return nil
	}

	switch {
	case hasOther:
		out.HostLabel = "Host"
		out.HostLang = "host"
		if hasGo || hasPython {
			out.HostLang = "mixed"
		}
	case hasPython && hasGo:
		out.HostLabel = "Host · Go / Python"
		out.HostLang = "mixed"
	case hasPython:
		out.HostLabel = "Host · Python"
		out.HostLang = "python"
	default:
		out.HostLabel = "Host · Go"
		out.HostLang = "go"
	}

	procMap := pidSignals.resolve()
	out.MultiRank = resolveMultiRankFromRecords(cap, records, procMap)
	applyMultiRankToProcesses(procMap, out.MultiRank)
	if len(procMap) > 0 {
		out.Processes = sortedProcessInfos(procMap)
	}

	// Populate host track spans:
	// 1. Blocking host CUDA API calls >= 1 ms.
	for i, c := range records.Calls {
		if c.Start < 0 || c.End <= c.Start {
			continue
		}
		if c.End-c.Start < timelineSignificantGapNanos {
			continue
		}
		role := ""
		if p, ok := procMap[c.Process]; ok {
			role = p.Role
		}
		out.RawSpans = append(out.RawSpans, hostTimelineSpan{
			Kind:        "api_stall",
			Label:       c.Name(),
			Category:    "CUDA API",
			Start:       c.Start,
			End:         c.End,
			Process:     c.Process,
			Thread:      c.Thread,
			ProcessRole: role,
			Provenance:  "host_api",
			RefID:       overviewRefID(cudaprof.Reference{Journal: c.Journal, Kind: "call", Index: i}),
		})
	}

	// 2. Python wall-clock stack sample spans aligned above GPU idle canyons.
	if len(pyWallSamples) > 0 {
		wallSpans := buildPythonWallSpans(pyWallSamples, procMap, internSite)
		out.RawSpans = append(out.RawSpans, wallSpans...)
	}

	// 3. Matched Go/Python launch-site spans for activities.
	if len(out.KernelSites) > 0 {
		out.RawSpans = append(out.RawSpans, buildLaunchSpans(records.Activities, out.KernelSites, out.Sources)...)
	}

	if !out.hasHostUI() {
		return nil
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

func readDynamicHostSites(cap *cudaprof.Capture, srcDir string, srcIndex map[string][]string, snippetCache map[string][]string) (sites []hostCodeSite, pyRecs []cudaprof.StackRecord, hasGo, hasPy bool) {
	var names []string
	for name := range cap.Files {
		if name == cudaprof.StackJournalName || strings.HasPrefix(name, "stacks-") && strings.HasSuffix(name, ".jsonl") && !strings.Contains(name, "python-wall-") {
			names = append(names, name)
		}
	}
	sort.Strings(names)
	seen := make(map[string]bool)

	for _, name := range names {
		recs, err := cudaprof.ReadStackJournal(bytes.NewReader(cap.Files[name]), cudaprof.StackLimits{})
		if err != nil {
			continue
		}
		for _, rec := range recs {
			if rec.Type == "coverage" || len(rec.Frames) == 0 {
				continue
			}
			isPy := rec.Language == "python" || framesHavePython(rec.Frames)
			if isPy {
				hasPy = true
				pyRecs = append(pyRecs, rec)
			} else {
				hasGo = true
			}
			var chosen cudaprof.StackFrame
			if isPy {
				chosen = pickPythonFrame(rec.Frames)
			} else {
				chosen = pickGoFrame(rec.Frames)
			}
			stackLines := formatStackLines(rec.Frames, 8)
			lang := "go"
			cat := ""
			if isPy {
				lang = "python"
				_, cat, _ = classifyPythonWallSample(rec.Frames)
			}
			key := fmt.Sprintf("%s:%s:%d:%s", lang, chosen.File, chosen.Line, chosen.Function)
			if seen[key] {
				continue
			}
			seen[key] = true
			snip := loadSnippetFromSourcesIndexed(cap, srcDir, srcIndex, chosen.File, int(chosen.Line), snippetCache)
			sites = append(sites, hostCodeSite{
				Lang:       lang,
				Func:       chosen.Function,
				File:       chosen.File,
				Line:       int(chosen.Line),
				Stack:      stackLines,
				Provenance: "dynamic_stack",
				Category:   cat,
				Snippet:    snip,
			})
			if len(sites) >= hostMaxSites {
				return sites, pyRecs, hasGo, hasPy
			}
		}
	}

	// Also inspect external-stacks-v1.json for symbolized host frames.
	for _, extName := range []string{"external-stacks-v1.json", cudaprof.ExternalStacksName} {
		data, ok := cap.Files[extName]
		if !ok || len(data) == 0 {
			continue
		}
		var table cudaprof.ExternalStackTable
		if err := json.Unmarshal(data, &table); err != nil {
			continue
		}
		for _, row := range table.Stacks {
			if len(row.Frames) == 0 {
				continue
			}
			frames := parseExternalFramesToStackFrames(row.Frames)
			if len(frames) == 0 {
				continue
			}
			chosen := frames[0]
			lang := hostLanguage(chosen.File)
			cat := ""
			switch lang {
			case "python":
				hasPy = true
				chosen = pickPythonFrame(frames)
				_, cat, _ = classifyPythonWallSample(frames)
			case "go":
				hasGo = true
				chosen = pickGoFrame(frames)
			}
			key := fmt.Sprintf("%s:%s:%d:%s", lang, chosen.File, chosen.Line, chosen.Function)
			if seen[key] {
				continue
			}
			seen[key] = true
			snip := loadSnippetFromSourcesIndexed(cap, srcDir, srcIndex, chosen.File, int(chosen.Line), snippetCache)
			sites = append(sites, hostCodeSite{
				Lang:       lang,
				Func:       chosen.Function,
				File:       chosen.File,
				Line:       int(chosen.Line),
				Stack:      formatStackLines(frames, 8),
				Provenance: "dynamic_stack",
				Category:   cat,
				Snippet:    snip,
			})
			if len(sites) >= hostMaxSites {
				return sites, pyRecs, hasGo, hasPy
			}
		}
	}

	return sites, pyRecs, hasGo, hasPy
}

func readPythonWallSamples(cap *cudaprof.Capture) []cudaprof.StackSample {
	if cap == nil {
		return nil
	}
	var names []string
	for name := range cap.Files {
		if strings.HasPrefix(name, "stacks-python-wall-") && strings.HasSuffix(name, ".jsonl") {
			names = append(names, name)
		}
	}
	sort.Strings(names)
	var out []cudaprof.StackSample
	for _, name := range names {
		samples, err := cudaprof.ReadSamples(bytes.NewReader(cap.Files[name]), cudaprof.StackLimits{})
		if err != nil {
			continue
		}
		for _, s := range samples {
			if s.Type != "sample" || len(s.Frames) == 0 || s.Time == 0 {
				continue
			}
			out = append(out, s)
		}
	}
	return out
}

// An external stack has no language tag. An unknown file is not evidence of Go.
func hostLanguage(file string) string {
	if isPythonFile(file) {
		return "python"
	}
	switch filepath.Ext(file) {
	case ".go":
		return "go"
	case ".c":
		return "C"
	case ".C", ".cc", ".cpp", ".cxx", ".hpp", ".cu":
		return "C++"
	case ".rs":
		return "Rust"
	}
	return "host"
}

func framesHavePython(frames []cudaprof.StackFrame) bool {
	for _, f := range frames {
		if isPythonFile(f.File) {
			return true
		}
	}
	return false
}

func isPythonFile(file string) bool {
	low := strings.ToLower(file)
	return strings.HasSuffix(low, ".py") || strings.HasSuffix(low, ".pyx") || strings.HasSuffix(low, ".pyi")
}

func pickGoFrame(frames []cudaprof.StackFrame) cudaprof.StackFrame {
	for _, f := range frames {
		if !isInternalGoFrame(f.Function) {
			return f
		}
	}
	return frames[0]
}

func pickPythonFrame(frames []cudaprof.StackFrame) cudaprof.StackFrame {
	var firstPy *cudaprof.StackFrame
	for i := range frames {
		f := &frames[i]
		if isPythonFile(f.File) {
			if firstPy == nil {
				firstPy = f
			}
			if !isInternalPythonFrame(f.File, f.Function) {
				return *f
			}
		}
	}
	if firstPy != nil {
		return *firstPy
	}
	return frames[0]
}

func isInternalPythonFrame(file, fn string) bool {
	lowFile := strings.ToLower(file)
	lowFn := strings.ToLower(fn)
	return strings.HasPrefix(lowFile, "<frozen") ||
		strings.Contains(lowFile, "importlib") ||
		strings.HasSuffix(lowFile, "/runpy.py") ||
		strings.HasPrefix(lowFn, "_bootstrap") ||
		strings.Contains(lowFn, "threading._bootstrap")
}

func formatStackLines(frames []cudaprof.StackFrame, limit int) []string {
	var out []string
	for _, f := range frames {
		if len(out) >= limit {
			out = append(out, fmt.Sprintf("… %d more frames", len(frames)-limit))
			break
		}
		if f.File != "" && f.Line > 0 {
			out = append(out, fmt.Sprintf("%s (%s:%d)", f.Function, filepath.Base(f.File), f.Line))
		} else if f.File != "" {
			out = append(out, fmt.Sprintf("%s (%s)", f.Function, filepath.Base(f.File)))
		} else {
			out = append(out, f.Function)
		}
	}
	return out
}

func parseExternalFramesToStackFrames(raw []string) []cudaprof.StackFrame {
	out := make([]cudaprof.StackFrame, 0, len(raw))
	for _, entry := range raw {
		fn, fl := parseExternalFrameString(entry)
		if fn == "" {
			continue
		}
		file, line := splitFileLine(fl)
		out = append(out, cudaprof.StackFrame{
			Function: fn,
			File:     file,
			Line:     line,
		})
	}
	return out
}

// classifyPythonWallSample categorizes a Python stack snapshot into a clean
// SGLang / PyTorch host activity family for timeline coloring and rollups.
func classifyPythonWallSample(frames []cudaprof.StackFrame) (kind, category, shortLabel string) {
	var combined strings.Builder
	for _, f := range frames {
		combined.WriteString(strings.ToLower(f.Function))
		combined.WriteByte(' ')
		combined.WriteString(strings.ToLower(f.File))
		combined.WriteByte(' ')
	}
	all := combined.String()
	chosen := pickPythonFrame(frames)
	fnShort := chosen.Function
	if idx := strings.LastIndex(fnShort, "."); idx >= 0 && idx+1 < len(fnShort) {
		// Keep Class.method if present, otherwise leaf function name.
		prev := strings.LastIndex(fnShort[:idx], ".")
		if prev >= 0 {
			fnShort = fnShort[prev+1:]
		}
	}

	switch {
	case strings.Contains(all, "zmq") || strings.Contains(all, "pyzmq") ||
		strings.Contains(all, "recv_pyobj") || strings.Contains(all, "send_pyobj") ||
		strings.Contains(all, "ipc") || strings.Contains(all, "selectors") ||
		strings.Contains(all, "epoll") || strings.Contains(all, "socket.recv") ||
		strings.Contains(all, "multiprocessing"):
		return "py_zmq", "ZMQ/IPC", "ZMQ/IPC · " + fnShort
	case strings.Contains(all, "tokenizer") || strings.Contains(all, "detokenizer") ||
		strings.Contains(all, "sentencepiece") || strings.Contains(all, "tiktoken"):
		return "py_tokenizer", "Tokenizer", "Tokenizer · " + fnShort
	case strings.Contains(all, "scheduler") || strings.Contains(all, "radix_cache") ||
		strings.Contains(all, "schedule_batch") || strings.Contains(all, "get_next_batch"):
		return "py_scheduler", "Scheduler", "Scheduler · " + fnShort
	case strings.Contains(all, "gil") || strings.Contains(all, "acquire") ||
		strings.Contains(all, "futex") || strings.Contains(all, "threading.condition") ||
		strings.Contains(all, "time.sleep") || strings.Contains(all, "lock.acquire"):
		return "py_gil", "GIL/Wait", "GIL/Wait · " + fnShort
	case strings.Contains(all, "torch") || strings.Contains(all, "aten") ||
		strings.Contains(all, "flashinfer") || strings.Contains(all, "triton") ||
		strings.Contains(all, "model_runner") || strings.Contains(all, "tp_worker") ||
		strings.Contains(all, "forward"):
		return "py_dispatch", "PyTorch Dispatch", "PyTorch · " + fnShort
	default:
		return "py_wall", "Python", fnShort
	}
}

// buildPythonWallSpans coalesces periodic Python wall-clock stack snapshots
// per (PID, TID) into horizontal timeline spans aligned with GPU idle canyons.
func buildPythonWallSpans(samples []cudaprof.StackSample, procMap map[uint32]hostProcessInfo, internSite func(hostCodeSite) string) []hostTimelineSpan {
	type threadKey struct {
		pid uint32
		tid uint32
	}
	byThread := make(map[threadKey][]cudaprof.StackSample)
	for _, s := range samples {
		if s.PID <= 0 || s.Time == 0 || len(s.Frames) == 0 {
			continue
		}
		k := threadKey{pid: uint32(s.PID), tid: uint32(s.TID)}
		byThread[k] = append(byThread[k], s)
	}

	keys := make([]threadKey, 0, len(byThread))
	for k := range byThread {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool {
		if keys[i].pid != keys[j].pid {
			return keys[i].pid < keys[j].pid
		}
		return keys[i].tid < keys[j].tid
	})

	var out []hostTimelineSpan
	for _, k := range keys {
		list := byThread[k]
		sort.Slice(list, func(i, j int) bool { return list[i].Time < list[j].Time })

		// Estimate sampling period for this thread from median positive delta.
		sampleWidth := estimateWallSampleWidth(list)
		role := ""
		if p, ok := procMap[k.pid]; ok {
			role = p.Role
		}

		for idx, s := range list {
			start := int64(s.Time)
			end := start + sampleWidth
			if idx+1 < len(list) {
				nextStart := int64(list[idx+1].Time)
				if nextStart > start && nextStart < end {
					end = nextStart
				}
			}
			if end <= start {
				end = start + 1
			}
			kind, cat, label := classifyPythonWallSample(s.Frames)
			chosen := pickPythonFrame(s.Frames)
			sid := internSite(hostCodeSite{
				Lang:       "python",
				Func:       chosen.Function,
				File:       chosen.File,
				Line:       int(chosen.Line),
				Stack:      formatStackLines(s.Frames, 8),
				Provenance: "wall_stack_snapshot",
				Category:   cat,
			})

			if len(out) > 0 {
				last := &out[len(out)-1]
				if last.Process == k.pid && last.Thread == k.tid &&
					last.Kind == kind && last.SiteID == sid &&
					start-last.End <= pyWallMaxCoalesceGapNanos {
					if end > last.End {
						last.End = end
					}
					continue
				}
			}
			out = append(out, hostTimelineSpan{
				Kind:        kind,
				Label:       label,
				Category:    cat,
				Start:       start,
				End:         end,
				Process:     k.pid,
				Thread:      k.tid,
				ProcessRole: role,
				SiteID:      sid,
				Provenance:  "wall_stack_snapshot",
			})
		}
	}
	return out
}

func estimateWallSampleWidth(sorted []cudaprof.StackSample) int64 {
	if len(sorted) < 2 {
		return pyWallDefaultSampleDurNs
	}
	deltas := make([]int64, 0, len(sorted)-1)
	for i := 1; i < len(sorted); i++ {
		d := int64(sorted[i].Time) - int64(sorted[i-1].Time)
		if d > 0 && d <= pyWallMaxCoalesceGapNanos {
			deltas = append(deltas, d)
		}
	}
	if len(deltas) == 0 {
		return pyWallDefaultSampleDurNs
	}
	sort.Slice(deltas, func(i, j int) bool { return deltas[i] < deltas[j] })
	med := deltas[len(deltas)/2]
	if med < 100_000 { // 100 us floor
		med = 100_000
	}
	if med > 10_000_000 { // 10 ms ceiling
		med = 10_000_000
	}
	return med
}

// ---------------------------------------------------------------------------
// Multi-process SGLang PID role classification

type processSignal struct {
	pid         uint32
	name        string
	hasCUDA     bool
	hasPython   bool
	scheduler   int
	tokenizer   int
	detokenizer int
	worker      int
}

type processSignalSet struct {
	byPID map[uint32]*processSignal
}

func newProcessSignalSet() *processSignalSet {
	return &processSignalSet{byPID: make(map[uint32]*processSignal)}
}

func (ps *processSignalSet) get(pid uint32) *processSignal {
	if pid == 0 {
		return nil
	}
	s := ps.byPID[pid]
	if s == nil {
		s = &processSignal{pid: pid}
		ps.byPID[pid] = s
	}
	return s
}

func (ps *processSignalSet) addName(pid uint32, name string) {
	s := ps.get(pid)
	if s == nil || name == "" {
		return
	}
	if s.name == "" {
		s.name = name
	}
	low := strings.ToLower(name)
	switch {
	case strings.Contains(low, "detokeniz"):
		s.detokenizer += 10
	case strings.Contains(low, "tokeniz"):
		s.tokenizer += 10
	case strings.Contains(low, "sched"):
		s.scheduler += 10
	case strings.Contains(low, "worker") || strings.Contains(low, "tp_rank") || strings.Contains(low, "model_runner"):
		s.worker += 10
	}
}

func (ps *processSignalSet) addFrames(pid uint32, frames []cudaprof.StackFrame) {
	s := ps.get(pid)
	if s == nil {
		return
	}
	for _, f := range frames {
		if isPythonFile(f.File) {
			s.hasPython = true
		}
		low := strings.ToLower(f.File + " " + f.Function)
		switch {
		case strings.Contains(low, "detokenizer"):
			s.detokenizer += 2
		case strings.Contains(low, "tokenizer") || strings.Contains(low, "sentencepiece") || strings.Contains(low, "tiktoken"):
			s.tokenizer += 2
		case strings.Contains(low, "scheduler") || strings.Contains(low, "radix_cache") || strings.Contains(low, "schedule_batch"):
			s.scheduler += 2
		case strings.Contains(low, "tp_worker") || strings.Contains(low, "model_runner") || strings.Contains(low, "flashinfer") || strings.Contains(low, "forward_batch"):
			s.worker += 2
		}
	}
}

func (ps *processSignalSet) addSample(sample cudaprof.StackSample) {
	if sample.PID <= 0 {
		return
	}
	pid := uint32(sample.PID)
	s := ps.get(pid)
	if sample.Language == "python" {
		s.hasPython = true
	}
	ps.addName(pid, sample.Process)
	ps.addFrames(pid, sample.Frames)
}

func (ps *processSignalSet) addStackRecord(rec cudaprof.StackRecord) {
	if rec.PID <= 0 {
		return
	}
	pid := uint32(rec.PID)
	s := ps.get(pid)
	if rec.Language == "python" {
		s.hasPython = true
	}
	ps.addName(pid, rec.Process)
	ps.addFrames(pid, rec.Frames)
}

func (ps *processSignalSet) markCUDA(pid uint32) {
	if s := ps.get(pid); s != nil {
		s.hasCUDA = true
		s.worker++
	}
}

func (ps *processSignalSet) resolve() map[uint32]hostProcessInfo {
	if len(ps.byPID) == 0 {
		return nil
	}
	out := make(map[uint32]hostProcessInfo, len(ps.byPID))
	for pid, s := range ps.byPID {
		role := classifyProcessSignal(s)
		label := fmt.Sprintf("%s · PID %d", role, pid)
		out[pid] = hostProcessInfo{
			PID:   pid,
			Name:  s.name,
			Role:  role,
			Label: label,
		}
	}
	return out
}

func classifyProcessSignal(s *processSignal) string {
	switch {
	case s.detokenizer > 0 && s.detokenizer >= s.tokenizer && s.detokenizer >= s.scheduler && !s.hasCUDA:
		return "Detokenizer"
	case s.tokenizer > 0 && s.tokenizer >= s.scheduler && s.tokenizer >= s.worker && !s.hasCUDA:
		return "Tokenizer"
	case s.scheduler > 0 && s.scheduler >= s.worker && !s.hasCUDA:
		return "Scheduler"
	case s.hasCUDA || s.worker > 0:
		return "GPU Worker"
	case s.scheduler > 0:
		return "Scheduler"
	case s.tokenizer > 0:
		return "Tokenizer"
	case s.hasPython:
		return "Python Host"
	default:
		return "Host"
	}
}

func processRolePriority(role string) int {
	switch {
	case role == "Tokenizer":
		return 0
	case role == "Detokenizer":
		return 1
	case role == "Scheduler":
		return 2
	case strings.HasPrefix(role, "TP Rank"):
		return 3
	case role == "GPU Worker":
		return 4
	case role == "Python Host":
		return 5
	default:
		return 6
	}
}

func sortedProcessInfos(procMap map[uint32]hostProcessInfo) []hostProcessInfo {
	out := make([]hostProcessInfo, 0, len(procMap))
	for _, p := range procMap {
		out = append(out, p)
	}
	sort.Slice(out, func(i, j int) bool {
		pi, pj := processRolePriority(out[i].Role), processRolePriority(out[j].Role)
		if pi != pj {
			return pi < pj
		}
		if out[i].TPRank != nil && out[j].TPRank != nil && *out[i].TPRank != *out[j].TPRank {
			return *out[i].TPRank < *out[j].TPRank
		}
		return out[i].PID < out[j].PID
	})
	return out
}

func collectProcessSignals(cap *cudaprof.Capture, records timeline.Records) *processSignalSet {
	ps := newProcessSignalSet()
	for _, j := range records.Journals {
		if j.Process != 0 {
			ps.markCUDA(uint32(j.Process))
		}
	}
	for _, c := range records.Calls {
		ps.markCUDA(c.Process)
	}
	for _, r := range records.Ranges {
		if r.Process != 0 {
			s := ps.get(r.Process)
			low := strings.ToLower(r.Name)
			if strings.Contains(low, "tokenizer") {
				s.tokenizer++
			} else if strings.Contains(low, "scheduler") {
				s.scheduler++
			}
		}
	}
	procNames := captureProcessNames(cap)
	for pid := range ps.byPID {
		if cmd := procNames.command(uint64(pid), 0); cmd != "" {
			ps.addName(pid, cmd)
		}
	}
	return ps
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
			if base == ".git" || base == "vendor" || base == "testdata" || base == "node_modules" || base == "__pycache__" {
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

		for _, decl := range f.Decls {
			fnName := "(package)"
			inFunc := false
			if fd, ok := decl.(*ast.FuncDecl); ok {
				fnName = formatOverviewFuncDeclName(fd)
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

func formatOverviewFuncDeclName(fd *ast.FuncDecl) string {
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

// buildSourceFileIndex indexes basename -> absolute paths under srcDir (bounded)
// so recorded container/remote .py paths like /opt/sglang/srt/managers/scheduler.py
// can resolve cleanly against a local -src checkout.
func buildSourceFileIndex(srcDir string) map[string][]string {
	if srcDir == "" {
		return nil
	}
	absRoot, err := filepath.Abs(srcDir)
	if err != nil {
		return nil
	}
	info, err := os.Stat(absRoot)
	if err != nil || !info.IsDir() {
		return nil
	}
	idx := make(map[string][]string)
	count := 0
	const maxIndexedFiles = 4096
	_ = filepath.WalkDir(absRoot, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		if d.IsDir() {
			base := d.Name()
			if base == ".git" || base == "vendor" || base == "node_modules" || base == "__pycache__" || base == ".venv" {
				return filepath.SkipDir
			}
			return nil
		}
		name := d.Name()
		if hostLanguage(name) != "host" {
			idx[name] = append(idx[name], path)
			count++
			if count >= maxIndexedFiles {
				return fs.SkipAll
			}
		}
		return nil
	})
	for k := range idx {
		sort.Strings(idx[k])
	}
	return idx
}

func loadSnippetFromSourcesIndexed(cap *cudaprof.Capture, srcDir string, srcIndex map[string][]string, file string, line int, cache map[string][]string) *hostSnippet {
	if line <= 0 || file == "" {
		return nil
	}
	if cap != nil {
		if data, ok := cap.Files[file]; ok {
			return sliceSnippet(splitLines(data), line)
		}
	}
	if srcDir != "" {
		if sn := loadSnippetCached(filepath.Join(srcDir, file), line, cache); sn != nil {
			return sn
		}
		if cands := srcIndex[filepath.Base(file)]; len(cands) > 0 {
			best := matchBestSuffixPath(cands, file)
			if sn := loadSnippetCached(best, line, cache); sn != nil {
				return sn
			}
		}
	}
	if filepath.IsAbs(file) {
		if sn := loadSnippetCached(file, line, cache); sn != nil {
			return sn
		}
	}
	return nil
}

func matchBestSuffixPath(candidates []string, recorded string) string {
	recNorm := filepath.ToSlash(recorded)
	best := candidates[0]
	bestScore := -1
	for _, cand := range candidates {
		candNorm := filepath.ToSlash(cand)
		score := commonPathSuffixSegments(candNorm, recNorm)
		if score > bestScore {
			bestScore = score
			best = cand
		}
	}
	return best
}

func commonPathSuffixSegments(a, b string) int {
	as := strings.Split(a, "/")
	bs := strings.Split(b, "/")
	score := 0
	for i, j := len(as)-1, len(bs)-1; i >= 0 && j >= 0; i, j = i-1, j-1 {
		if as[i] != bs[j] {
			break
		}
		score++
	}
	return score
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

// buildLaunchSpans groups consecutive GPU activities sharing the same host
// source site (separated by <1 ms) into compact host launch-site spans.
func buildLaunchSpans(activities []timeline.Activity, kernelSites map[string]string, sources map[string]hostCodeSite) []hostTimelineSpan {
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
		kind := "host_launch"
		if site.Lang == "go" {
			kind = "go_launch"
		}
		if site.Lang == "python" {
			kind = "py_launch"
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
			Kind:       kind,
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
// at hostMaxSpans, and assigns stacked depth lanes. When multiple processes
// are present (e.g. SGLang Tokenizer, Scheduler, GPU Worker PIDs), each PID
// gets its own labeled row(s) in deterministic role order.
func finalizeHostSpans(raw []hostTimelineSpan, origin int64, processes []hostProcessInfo, defaultLabel string) ([]hostTimelineSpan, int, []string) {
	if len(raw) == 0 {
		return nil, 0, nil
	}
	cp := make([]hostTimelineSpan, len(raw))
	copy(cp, raw)
	if len(cp) > hostMaxSpans {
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

	// Detect whether spans span multiple distinct non-zero PIDs.
	pidSet := make(map[uint32]bool)
	for _, s := range cp {
		if s.Process != 0 {
			pidSet[s.Process] = true
		}
	}
	if len(pidSet) > 1 {
		return finalizeMultiProcessHostSpans(cp, origin, processes)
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
		if s.End < s.Start {
			s.End = s.Start + 1
		}
		if depth+1 > maxDepth {
			maxDepth = depth + 1
		}
	}

	laneLabels := make([]string, maxDepth)
	for d := 0; d < maxDepth; d++ {
		if d == 0 {
			laneLabels[d] = defaultLabel
		} else {
			laneLabels[d] = fmt.Sprintf("  lane %d", d)
		}
	}
	return cp, maxDepth, laneLabels
}

func finalizeMultiProcessHostSpans(cp []hostTimelineSpan, origin int64, processes []hostProcessInfo) ([]hostTimelineSpan, int, []string) {
	procOrder := make(map[uint32]int, len(processes))
	procLabel := make(map[uint32]string, len(processes))
	for i, p := range processes {
		procOrder[p.PID] = i
		procLabel[p.PID] = p.Label
	}

	// Group spans by PID in deterministic role order.
	byPID := make(map[uint32][]hostTimelineSpan)
	var pids []uint32
	for _, s := range cp {
		if _, exists := byPID[s.Process]; !exists {
			pids = append(pids, s.Process)
		}
		byPID[s.Process] = append(byPID[s.Process], s)
	}
	sort.Slice(pids, func(i, j int) bool {
		oi, oki := procOrder[pids[i]]
		oj, okj := procOrder[pids[j]]
		if oki != okj {
			return oki
		}
		if oki && oi != oj {
			return oi < oj
		}
		return pids[i] < pids[j]
	})

	var out []hostTimelineSpan
	var laneLabels []string
	nextRow := 0
	for _, pid := range pids {
		group := byPID[pid]
		sort.Slice(group, func(i, j int) bool {
			if group[i].Start != group[j].Start {
				return group[i].Start < group[j].Start
			}
			if group[i].End != group[j].End {
				return group[i].End > group[j].End
			}
			return group[i].Label < group[j].Label
		})
		var laneEnds []int64
		for i := range group {
			s := &group[i]
			depth := -1
			for d, end := range laneEnds {
				if end <= s.Start {
					depth = d
					break
				}
			}
			if depth == -1 {
				if len(laneEnds) < 2 {
					depth = len(laneEnds)
					laneEnds = append(laneEnds, s.End)
				} else {
					depth = 0
					if laneEnds[1] < laneEnds[0] {
						depth = 1
					}
					if s.End > laneEnds[depth] {
						laneEnds[depth] = s.End
					}
				}
			} else {
				laneEnds[depth] = s.End
			}
			s.Depth = nextRow + depth
			s.Start -= origin
			s.End -= origin
			if s.Start < 0 {
				s.Start = 0
			}
			if s.End < s.Start {
				s.End = s.Start + 1
			}
			out = append(out, *s)
		}
		lbl := procLabel[pid]
		if lbl == "" {
			if pid == 0 {
				lbl = "Host"
			} else {
				lbl = fmt.Sprintf("PID %d", pid)
			}
		}
		for d := 0; d < len(laneEnds); d++ {
			if d == 0 {
				laneLabels = append(laneLabels, lbl)
			} else {
				laneLabels = append(laneLabels, fmt.Sprintf("  %s #%d", lbl, d+1))
			}
		}
		nextRow += len(laneEnds)
	}
	return out, nextRow, laneLabels
}
