package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"maps"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime/debug"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/tmc/lib/nvidia/internal/cudahazard/ptxhazard"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

// Pair outcomes. A row fires on a side when the expected rule reports at
// a located site in an expected kernel of any file on that side.
const (
	firesQuiet  = "fires-on-bug-quiet-on-fix"
	firesBoth   = "fires-on-both"
	firesNoFix  = "fires-on-bug-only-no-fix"
	offSite     = "fires-off-site"
	silent      = "silent"
	unmeasured  = "unmeasured"
	noFixColumn = "-"
)

// A pairRow is one manifest row: a bug and its fix, compiled, and where
// the expected rule must report.
type pairRow struct {
	Row     string
	Rule    string // detector/rule, as in ptxhazard/index-overflow
	Kernel  string // regexp matching expected .entry names
	Site    string // locators of the bug site, joined by " || "
	FixSite string // locators that must match on the fix side, or "-"
	Bug     string // glob of bug-side PTX files, relative to the manifest
	Fix     string // glob of fix-side PTX files, or "-" when no fix exists
}

// A fileResult is the measurement of one PTX file for one row.
type fileResult struct {
	Path     string    `json:"path"`
	Group    string    `json:"group,omitempty"`
	Entries  int       `json:"entries"`           // expected kernels in the file
	Sites    []int     `json:"sites"`             // lines matching the site locator
	FixSites []int     `json:"fix_sites"`         // lines matching the fix-site locator
	Hits     []Finding `json:"hits"`              // rule findings on a site
	Off      int       `json:"off"`               // rule findings in scope, off the sites
	Sig      string    `json:"sig,omitempty"`     // parameter types of the expected kernels
	Err      string    `json:"err,omitempty"`     // timeout, crash or parse error
	Seconds  float64   `json:"seconds"`           // wall time of the measurement
	Located  bool      `json:"located_only"`      // detectors were not run
	Missing  bool      `json:"missing,omitempty"` // the side named a file that is absent
	Norm     string    `json:"norm,omitempty"`    // sha256 of the normalized text
	Commit   string    `json:"commit,omitempty"`  // tool vcs revision
}

// A side is the measured files of one side of a row.
type side struct {
	Files []*fileResult
	None  bool // the manifest says no file exists for this side
}

// fires reports whether any file on s has a hit.
func (s *side) fires() bool {
	for _, f := range s.Files {
		if len(f.Hits) > 0 {
			return true
		}
	}
	return false
}

// measured reports whether every file on s was measured without error.
// A side with no files is not measured.
func (s *side) measured() bool {
	if len(s.Files) == 0 {
		return false
	}
	for _, f := range s.Files {
		if f.Err != "" || f.Missing {
			return false
		}
	}
	return true
}

// count sums n over the files of s.
func (s *side) count(n func(*fileResult) int) int {
	t := 0
	for _, f := range s.Files {
		t += n(f)
	}
	return t
}

// outcome decides a row from its two sides.
//
// The bug side fires if any file fires; a timeout or crash elsewhere does
// not cancel a hit. Otherwise, with every bug file measured and the site
// locator matched at least once, the row fires off-site if the rule
// reports anywhere else in the expected kernels and is silent if not;
// anything else is unmeasured. A quiet fix needs every fix file measured, no hit, and the
// fix-site locator matched, so that a fix whose instruction changed
// shape is not counted quiet merely because the bug locator no longer
// matches. When the bug locator matches nothing on the fix, the rule must
// also report nothing anywhere in the fix's kernels: a finding there may be
// the same bug at an instruction of a new shape. A missing fix file is
// unmeasured, never quiet.
func outcome(bug, fix *side) (string, string) {
	if !bug.fires() {
		switch {
		case !bug.measured():
			return unmeasured, "bug side not fully measured"
		case bug.count(func(f *fileResult) int { return len(f.Sites) }) == 0:
			return unmeasured, "site locator matched 0 instructions on the bug side"
		case bug.count(func(f *fileResult) int { return f.Off }) > 0:
			return offSite, "the rule reports in the expected kernels, at no located site"
		}
		return silent, ""
	}
	if fix.None {
		return firesNoFix, ""
	}
	if fix.fires() {
		return firesBoth, ""
	}
	switch {
	case !fix.measured():
		return unmeasured, "fix side not fully measured"
	case fix.count(func(f *fileResult) int { return len(f.FixSites) }) == 0:
		return unmeasured, "fix-site locator matched 0 instructions on the fix side"
	case fix.count(func(f *fileResult) int { return len(f.Sites) }) == 0 && fix.count(func(f *fileResult) int { return f.Off }) > 0:
		return unmeasured, "site locator matched 0 instructions on the fix side and the rule reports elsewhere in its kernels"
	}
	return firesQuiet, ""
}

// A locator finds site instructions in a function.
//
//	re:T               the instruction's text matches T
//	use:T <- A <- B    the text matches T and distinct source operands are
//	                   defined by instructions matching A, B, ...
//	self:T             the text matches T and the destination register is
//	                   also a source, as in a loop counter increment
//
// Any locator may end with " @ F:A-B,...": the last .loc before the
// instruction must name a source file whose base name is F, at a line in
// one of the ranges. CuTe DSL and nvcc -lineinfo builds carry .loc
// directives; this ties a site to the source lines an issue names when
// several instructions share a shape.
//
// Several locators are joined with " || ".
type locator struct {
	Kind    string
	Target  *regexp.Regexp
	Anchors []*regexp.Regexp
	Src     []srcRange // empty: any source line
}

// A srcRange is a range of lines in one source file, named by base name.
type srcRange struct {
	File     string
	From, To int
}

// parseSrc parses "F:A-B,F:C,..." into ranges.
func parseSrc(s string) ([]srcRange, error) {
	var out []srcRange
	for _, part := range strings.Split(s, ",") {
		file, lines, ok := strings.Cut(strings.TrimSpace(part), ":")
		if !ok || file == "" {
			return nil, fmt.Errorf("bad source range %q", part)
		}
		a, b, ok := strings.Cut(lines, "-")
		if !ok {
			b = a
		}
		from, err1 := strconv.Atoi(a)
		to, err2 := strconv.Atoi(b)
		if err1 != nil || err2 != nil || from < 1 || to < from {
			return nil, fmt.Errorf("bad source range %q", part)
		}
		out = append(out, srcRange{file, from, to})
	}
	return out, nil
}

var (
	fileDirRE = regexp.MustCompile(`^\s*\.file\s+(\d+)\s+"([^"]*)"`)
	locDirRE  = regexp.MustCompile(`^\s*\.loc\s+(\d+)\s+(\d+)\b`)
)

// srcLines maps each line of text to the source file base name and line
// of the last .loc directive before it, or "" and 0 if there is none.
func srcLines(text []string) ([]string, []int) {
	files := make(map[string]string)
	for _, t := range text {
		if m := fileDirRE.FindStringSubmatch(t); m != nil {
			files[m[1]] = filepath.Base(m[2])
		}
	}
	file := make([]string, len(text))
	line := make([]int, len(text))
	var f string
	var l int
	for i, t := range text {
		if m := locDirRE.FindStringSubmatch(t); m != nil {
			f = files[m[1]]
			l, _ = strconv.Atoi(m[2])
		}
		file[i], line[i] = f, l
	}
	return file, line
}

func parseLocators(s string) ([]locator, error) {
	var out []locator
	for _, part := range strings.Split(s, " || ") {
		part, at, hasSrc := strings.Cut(part, " @ ")
		var src []srcRange
		if hasSrc {
			var err error
			if src, err = parseSrc(at); err != nil {
				return nil, err
			}
		}
		kind, arg, ok := strings.Cut(strings.TrimSpace(part), ":")
		if !ok {
			return nil, fmt.Errorf("bad locator %q", part)
		}
		var exprs []string
		switch kind {
		case "re", "self":
			exprs = []string{arg}
		case "use":
			exprs = strings.Split(arg, " <- ")
			if len(exprs) < 2 {
				return nil, fmt.Errorf("use locator %q has no anchor", part)
			}
		default:
			return nil, fmt.Errorf("bad locator kind %q", kind)
		}
		var res []*regexp.Regexp
		for _, e := range exprs {
			re, err := regexp.Compile(e)
			if err != nil {
				return nil, fmt.Errorf("locator %q: %w", part, err)
			}
			res = append(res, re)
		}
		out = append(out, locator{Kind: kind, Target: res[0], Anchors: res[1:], Src: src})
	}
	return out, nil
}

// locate returns the lines in the functions of sc that any of locs
// matches.
func locate(m *ptxast.Module, text []string, sc map[string]bool, locs []locator) []int {
	lines := make(map[int]bool)
	srcFile, srcLine := srcLines(text)
	inSrc := func(l locator, line int) bool {
		if len(l.Src) == 0 {
			return true
		}
		if line < 1 || line > len(text) {
			return false
		}
		for _, r := range l.Src {
			if srcFile[line-1] == r.File && r.From <= srcLine[line-1] && srcLine[line-1] <= r.To {
				return true
			}
		}
		return false
	}
	for _, f := range m.Funcs() {
		if !sc[f.Name] || f.Body == nil {
			continue
		}
		ins := ptxast.Instrs(f.Body)
		src := func(in *ptxast.Instr) string {
			if in.Line < 1 || in.Line > len(text) {
				return ""
			}
			return strings.TrimSpace(text[in.Line-1])
		}
		defs := make(map[string][]string) // register -> defining texts
		for _, in := range ins {
			if d := dest(in); d != "" {
				defs[d] = append(defs[d], src(in))
			}
		}
		for _, in := range ins {
			t := src(in)
			for _, l := range locs {
				if l.Target.MatchString(t) && inSrc(l, in.Line) && l.match(in, defs) {
					lines[in.Line] = true
				}
			}
		}
	}
	return slices.Sorted(maps.Keys(lines))
}

// match checks the operand conditions of l on in.
func (l locator) match(in *ptxast.Instr, defs map[string][]string) bool {
	switch l.Kind {
	case "re":
		return true
	case "self":
		d := dest(in)
		return d != "" && slices.Contains(sources(in), d)
	}
	ops := sources(in)
	// ok[i][j]: operand j is defined by an instruction matching anchor i.
	ok := make([][]bool, len(l.Anchors))
	for i, a := range l.Anchors {
		ok[i] = make([]bool, len(ops))
		for j, r := range ops {
			ok[i][j] = slices.ContainsFunc(defs[r], a.MatchString)
		}
	}
	used := make([]bool, len(ops))
	var assign func(i int) bool
	assign = func(i int) bool {
		if i == len(ok) {
			return true
		}
		for j := range ops {
			if ok[i][j] && !used[j] {
				used[j] = true
				if assign(i + 1) {
					return true
				}
				used[j] = false
			}
		}
		return false
	}
	return assign(0)
}

// sources returns the source registers of in, one per register operand.
func sources(in *ptxast.Instr) []string {
	args := in.Args
	if dest(in) != "" {
		args = args[1:]
	}
	var out []string
	for _, a := range args {
		ptxast.Regs(a, func(r *ptxast.Reg) { out = append(out, r.Name) })
	}
	return out
}

// measureFile measures one PTX file for row in this process. With
// locateOnly it locates sites without running any detector.
func measureFile(path string, row pairRow, locateOnly bool) (*fileResult, error) {
	res := &fileResult{Path: path, Located: locateOnly, Sites: []int{}, FixSites: []int{}, Hits: []Finding{}}
	src, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	res.Norm = fmt.Sprintf("%x", sha256.Sum256(normalizePTX(src)))
	kre, err := regexp.Compile(row.Kernel)
	if err != nil {
		return nil, fmt.Errorf("kernel: %w", err)
	}
	site, err := parseLocators(row.Site)
	if err != nil {
		return nil, err
	}
	m, err := ptxast.Parse(src)
	if err != nil {
		return nil, fmt.Errorf("parse: %w", err)
	}
	sc := make(map[string]bool)
	var sigs []string
	for _, f := range m.Funcs() {
		if !f.Entry || f.Body == nil || !kre.MatchString(f.Name) {
			continue
		}
		res.Entries++
		var types []string
		for _, p := range f.Params {
			types = append(types, p.Type)
		}
		sigs = append(sigs, strings.Join(types, ","))
		for name := range scope(m, f.Name) {
			sc[name] = true
		}
	}
	slices.Sort(sigs)
	res.Sig = strings.Join(slices.Compact(sigs), ";")
	text := strings.Split(string(src), "\n")
	res.Sites = locate(m, text, sc, site)
	if row.FixSite != "" && row.FixSite != noFixColumn {
		fs, err := parseLocators(row.FixSite)
		if err != nil {
			return nil, err
		}
		res.FixSites = locate(m, text, sc, fs)
	}
	if locateOnly || res.Entries == 0 {
		return res, nil
	}

	det, rule, _ := strings.Cut(row.Rule, "/")
	var all []Finding
	if det == "ptxhazard" {
		hz, err := ptxhazard.CheckPTX(src)
		if err != nil {
			return nil, fmt.Errorf("ptxhazard: %w", err)
		}
		for _, f := range hz {
			all = append(all, Finding{Detector: det, Rule: f.Rule, Line: f.Line, Function: f.Function, Message: f.Message})
		}
	} else {
		all, _, err = detect(src, nil)
		if err != nil {
			return nil, err
		}
	}
	for _, x := range all {
		if x.Detector != det || x.Rule != rule || !sc[x.Function] {
			continue
		}
		if slices.Contains(res.Sites, x.Line) {
			res.Hits = append(res.Hits, x)
		} else {
			res.Off++
		}
	}
	return res, nil
}

// A measurer measures one file for a row. The default runs a child
// process so that a timeout or crash cannot stop the run.
type measurer func(ctx context.Context, path string, row pairRow) *fileResult

// childMeasurer returns a measurer that runs exe pairs-file in a child
// process with the given timeout.
func childMeasurer(exe string, timeout time.Duration, locateOnly bool) measurer {
	return func(ctx context.Context, path string, row pairRow) *fileResult {
		ctx, cancel := context.WithTimeout(ctx, timeout)
		defer cancel()
		args := []string{"pairs-file", "-rule", row.Rule, "-kernel", row.Kernel, "-site", row.Site, "-fixsite", row.FixSite}
		if locateOnly {
			args = append(args, "-locate")
		}
		cmd := exec.CommandContext(ctx, exe, append(args, path)...)
		var stdout, stderr bytes.Buffer
		cmd.Stdout = &stdout
		cmd.Stderr = &stderr
		start := time.Now()
		err := cmd.Run()
		secs := time.Since(start).Seconds()
		fail := func(msg string) *fileResult {
			return &fileResult{Path: path, Err: msg, Seconds: secs}
		}
		if ctx.Err() == context.DeadlineExceeded {
			return fail(fmt.Sprintf("timeout after %v", timeout))
		}
		if err != nil {
			return fail(fmt.Sprintf("crash: %v: %s", err, tail(stderr.String(), 300)))
		}
		var res fileResult
		if err := json.Unmarshal(stdout.Bytes(), &res); err != nil {
			return fail(fmt.Sprintf("crash: bad child output: %v", err))
		}
		res.Seconds = secs
		return &res
	}
}

func tail(s string, n int) string {
	s = strings.TrimSpace(s)
	if len(s) > n {
		s = s[len(s)-n:]
	}
	return s
}

// expand returns the files a side names, and whether the side has none
// by design ("-"). measureRow records a glob that matches nothing as a
// missing file, so that the side cannot pass as measured.
func expand(dir, glob string) ([]string, bool, error) {
	if glob == "" || glob == noFixColumn {
		return nil, true, nil
	}
	p := glob
	if !filepath.IsAbs(p) {
		p = filepath.Join(dir, p)
	}
	files, err := filepath.Glob(p)
	if err != nil {
		return nil, false, fmt.Errorf("glob %q: %w", glob, err)
	}
	slices.Sort(files)
	return files, false, nil
}

// groupKey names the specialization of a compiled file: its base name,
// the inputs recorded in a Triton .json sidecar, and the parameter types
// of the expected kernels.
func groupKey(path, sig string) string {
	key := filepath.Base(path)
	data, err := os.ReadFile(strings.TrimSuffix(path, ".ptx") + ".json")
	if err == nil {
		var m map[string]any
		if json.Unmarshal(data, &m) == nil {
			for _, k := range []string{
				"hash", "extern_libs", "shared", "tmem_size",
				"global_scratch_size", "global_scratch_align",
				"profile_scratch_size", "profile_scratch_align", "tensordesc_meta",
			} {
				delete(m, k)
			}
			b, _ := json.Marshal(m) // map keys are sorted
			key += " " + string(b)
		}
	}
	return key + " (" + sig + ")"
}

// A rowResult is one row's outcome and evidence.
type rowResult struct {
	Row     pairRow
	Outcome string
	Reason  string
	Bug     side
	Fix     side
	Groups  [3]int // paired, bug-only, fix-only specializations
	Same    bool   // bug and fix files are identical after normalizePTX
}

// measureRow measures both sides of row with up to jobs files at once.
func measureRow(ctx context.Context, dir string, row pairRow, m measurer, jobs int) (*rowResult, error) {
	r := &rowResult{Row: row}
	for _, s := range []struct {
		glob string
		side *side
	}{{row.Bug, &r.Bug}, {row.Fix, &r.Fix}} {
		files, none, err := expand(dir, s.glob)
		if err != nil {
			return nil, err
		}
		if none {
			s.side.None = true
			continue
		}
		if len(files) == 0 {
			s.side.Files = []*fileResult{{Path: s.glob, Missing: true, Err: "no file matches"}}
			continue
		}
		s.side.Files = make([]*fileResult, len(files))
		sem := make(chan struct{}, max(jobs, 1))
		var wg sync.WaitGroup
		for i, f := range files {
			wg.Add(1)
			sem <- struct{}{}
			go func() {
				defer wg.Done()
				defer func() { <-sem }()
				res := m(ctx, f, row)
				res.Path = f
				res.Group = groupKey(f, res.Sig)
				s.side.Files[i] = res
			}()
		}
		wg.Wait()
	}
	r.Outcome, r.Reason = outcome(&r.Bug, &r.Fix)
	r.Same = samePTX(&r.Bug, &r.Fix)
	if r.Same && r.Reason == "" {
		r.Reason = "bug and fix PTX are identical after normalization"
	}
	bg, fg := groups(&r.Bug), groups(&r.Fix)
	for k := range bg {
		if fg[k] > 0 {
			r.Groups[0]++
		} else {
			r.Groups[1]++
		}
	}
	for k := range fg {
		if bg[k] == 0 {
			r.Groups[2]++
		}
	}
	return r, nil
}

// samePTX reports whether both sides have the same multiset of
// normalized files. A side with a missing or unread file is never same.
func samePTX(bug, fix *side) bool {
	norms := func(s *side) []string {
		var n []string
		for _, f := range s.Files {
			if f.Norm == "" {
				return nil
			}
			n = append(n, f.Norm)
		}
		slices.Sort(n)
		return n
	}
	b, f := norms(bug), norms(fix)
	return len(b) > 0 && slices.Equal(b, f)
}

// Symbol ids that nvcc derives from the translation unit's path and
// build, .file directives, which name the source tree, and .debug_*
// sections, which spell the same symbols as byte lists.
var (
	cuIDRE   = regexp.MustCompile(`_cu_[0-9a-f]{8}_[0-9]+`)
	tuHashRE = regexp.MustCompile(`(_INTERNAL_|_GLOBAL__N__)[0-9a-f]{8}_`)
	fileRE   = regexp.MustCompile(`(?m)^(\s*\.file\s+\d+\s+")[^"]*/([^"/]*")`)
	debugRE  = regexp.MustCompile(`(?ms)^\s*\.section\s+\.debug_\w+\s*\{.*?^\s*\}[ \t]*$`)
)

// normalizePTX rewrites the parts of a PTX file that differ between two
// builds of the same code: nvcc's per-build _cu_<hash>_<n> symbol ids,
// the translation-unit hashes in _INTERNAL_ and _GLOBAL__N__ names, the
// directories in .file directives, and .debug_* sections, which it
// drops.
func normalizePTX(src []byte) []byte {
	src = debugRE.ReplaceAll(src, nil)
	src = cuIDRE.ReplaceAll(src, []byte("_cu_ID"))
	src = tuHashRE.ReplaceAll(src, []byte("${1}TU_"))
	return fileRE.ReplaceAll(src, []byte("$1$2"))
}

func groups(s *side) map[string]int {
	g := make(map[string]int)
	for _, f := range s.Files {
		if !f.Missing {
			g[f.Group]++
		}
	}
	return g
}

// readManifest reads the pairs manifest: tab-separated rows
//
//	row rule kernel site fixsite bug fix
func readManifest(path string) ([]pairRow, error) {
	rows, err := readTSV(path, 7)
	if err != nil {
		return nil, err
	}
	var out []pairRow
	seen := make(map[string]bool)
	for _, r := range rows {
		p := pairRow{Row: r[0], Rule: r[1], Kernel: r[2], Site: r[3], FixSite: r[4], Bug: r[5], Fix: strings.TrimSpace(r[6])}
		if seen[p.Row] {
			return nil, fmt.Errorf("%s: row %s listed twice", path, p.Row)
		}
		seen[p.Row] = true
		if _, err := parseLocators(p.Site); err != nil {
			return nil, fmt.Errorf("%s: row %s: %w", path, p.Row, err)
		}
		if p.Fix != noFixColumn && p.FixSite == noFixColumn {
			return nil, fmt.Errorf("%s: row %s has a fix but no fix-site locator", path, p.Row)
		}
		out = append(out, p)
	}
	return out, nil
}

// writePairs writes the results as TSV. Comment lines carry the
// denominator and the tool revision; every other line is one row.
func writePairs(w io.Writer, rs []*rowResult, rev, detail string) error {
	counts := make(map[string]int)
	for _, r := range rs {
		counts[r.Outcome]++
	}
	fmt.Fprintf(w, "# ptxparity pairs: %d rows; denominator %d\n", len(rs), len(rs))
	for _, o := range []string{firesQuiet, firesBoth, firesNoFix, offSite, silent, unmeasured} {
		fmt.Fprintf(w, "# %s: %d/%d\n", o, counts[o], len(rs))
	}
	fmt.Fprintf(w, "# tool: %s\n", rev)
	fmt.Fprintln(w, "# row\toutcome\trule\tbug_files\tfix_files\tbug_sites\tfix_sites\tfix_fixsites\tbug_hits\tfix_hits\tbug_off\tfix_off\tbug_unmeasured\tfix_unmeasured\tgroups(paired/bug-only/fix-only)\tsame_ptx\treason\tevidence")
	for _, r := range rs {
		nf := func(s *side) string {
			if s.None {
				return noFixColumn
			}
			return fmt.Sprint(s.count(func(f *fileResult) int {
				if f.Missing {
					return 0
				}
				return 1
			}))
		}
		hits := func(s *side) int { return s.count(func(f *fileResult) int { return len(f.Hits) }) }
		off := func(s *side) int { return s.count(func(f *fileResult) int { return f.Off }) }
		bad := func(s *side) int {
			return s.count(func(f *fileResult) int {
				if f.Err != "" {
					return 1
				}
				return 0
			})
		}
		ev := noFixColumn
		if detail != "" {
			ev = filepath.Join(detail, "row"+r.Row.Row+".json")
		}
		reason := r.Reason
		if reason == "" {
			reason = noFixColumn
		}
		same := "no"
		switch {
		case r.Fix.None:
			same = noFixColumn
		case r.Same:
			same = "yes"
		}
		_, err := fmt.Fprintf(w, "%s\t%s\t%s\t%s\t%s\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d/%d/%d\t%s\t%s\t%s\n",
			r.Row.Row, r.Outcome, r.Row.Rule, nf(&r.Bug), nf(&r.Fix),
			r.Bug.count(func(f *fileResult) int { return len(f.Sites) }),
			r.Fix.count(func(f *fileResult) int { return len(f.Sites) }),
			r.Fix.count(func(f *fileResult) int { return len(f.FixSites) }),
			hits(&r.Bug), hits(&r.Fix), off(&r.Bug), off(&r.Fix), bad(&r.Bug), bad(&r.Fix),
			r.Groups[0], r.Groups[1], r.Groups[2], same, reason, ev)
		if err != nil {
			return err
		}
	}
	return nil
}

// revision returns the vcs revision the binary was built from.
func revision() string {
	bi, ok := debug.ReadBuildInfo()
	if !ok {
		return "unknown"
	}
	rev, dirty := "unknown", ""
	for _, s := range bi.Settings {
		switch {
		case s.Key == "vcs.revision":
			rev = s.Value
		case s.Key == "vcs.modified" && s.Value == "true":
			dirty = "+modified"
		}
	}
	return rev + dirty
}

// pairsMain runs the pairs subcommand.
func pairsMain(args []string) error {
	fs := flag.NewFlagSet("pairs", flag.ContinueOnError)
	manifest := fs.String("manifest", "", "pairs manifest `file` (TSV)")
	out := fs.String("o", "", "write the results TSV to `file` (default stdout)")
	detail := fs.String("detail", "", "write one JSON evidence file per row to `dir`")
	timeout := fs.Duration("timeout", 300*time.Second, "per-file time limit")
	jobs := fs.Int("j", 4, "files measured at once")
	locateOnly := fs.Bool("locate", false, "locate sites only; run no detector")
	root := fs.String("root", "", "resolve PTX globs against `dir` (default the manifest's directory)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *manifest == "" || fs.NArg() != 0 {
		return errors.New("usage: ptxparity pairs -manifest file [-root dir] [-o out.tsv] [-detail dir] [-timeout d] [-j n] [-locate]")
	}
	rows, err := readManifest(*manifest)
	if err != nil {
		return err
	}
	exe, err := os.Executable()
	if err != nil {
		return err
	}
	if *detail != "" {
		if err := os.MkdirAll(*detail, 0o777); err != nil {
			return err
		}
	}
	m := childMeasurer(exe, *timeout, *locateOnly)
	dir := *root
	if dir == "" {
		dir = filepath.Dir(*manifest)
	}
	rev := revision()
	var rs []*rowResult
	for _, row := range rows {
		r, err := measureRow(context.Background(), dir, row, m, *jobs)
		if err != nil {
			return fmt.Errorf("row %s: %w", row.Row, err)
		}
		for _, f := range append(slices.Clone(r.Bug.Files), r.Fix.Files...) {
			f.Commit = rev
		}
		if *locateOnly {
			r.Outcome, r.Reason = "located-only", "no detector run"
		}
		rs = append(rs, r)
		if *detail != "" {
			b, err := json.MarshalIndent(r, "", "\t")
			if err != nil {
				return err
			}
			if err := os.WriteFile(filepath.Join(*detail, "row"+row.Row+".json"), b, 0o666); err != nil {
				return err
			}
		}
		fmt.Fprintf(os.Stderr, "row %s: %s\n", row.Row, r.Outcome)
	}
	var w io.Writer = os.Stdout
	if *out != "" {
		f, err := os.Create(*out)
		if err != nil {
			return err
		}
		defer f.Close()
		w = f
	}
	return writePairs(w, rs, rev, *detail)
}

// pairsFileMain measures one file and writes its result as JSON. It is
// the child half of pairs.
func pairsFileMain(args []string, w io.Writer) error {
	fs := flag.NewFlagSet("pairs-file", flag.ContinueOnError)
	var row pairRow
	fs.StringVar(&row.Rule, "rule", "", "detector/rule")
	fs.StringVar(&row.Kernel, "kernel", "", "kernel regexp")
	fs.StringVar(&row.Site, "site", "", "site locators")
	fs.StringVar(&row.FixSite, "fixsite", "", "fix-site locators")
	locateOnly := fs.Bool("locate", false, "locate only")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 1 {
		return errors.New("usage: ptxparity pairs-file -rule r -kernel re -site loc [-fixsite loc] [-locate] file.ptx")
	}
	res, err := measureFile(fs.Arg(0), row, *locateOnly)
	if err != nil {
		return err
	}
	return json.NewEncoder(w).Encode(res)
}
