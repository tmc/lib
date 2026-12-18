package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"path/filepath"
	"regexp"
	"slices"
	"sort"
	"strconv"
	"strings"
	"text/tabwriter"

	"github.com/ianlancetaylor/demangle"
	"github.com/tmc/lib/nvidia/cupti"

	"github.com/tmc/lib/nvidia/x/isa/devicetable"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

// Compare answers "why is target slower than base" for two captures of one
// workload, typically from two implementations whose kernel names differ.
//
// Everything is exact integer nanoseconds over one window per capture, and
// every total is a partition: each instant of the window is idle, unresolved
// (graph replay no resolved record covers), or busy, and each busy instant is
// charged to exactly one record. Overlap is resolved by a fixed rule: the
// instant goes to the record of the highest class present -- kernel, then
// memcpy, then memset -- and among records of that class to the one that
// started first, ties broken by journal order. The per-op exclusive column is
// therefore additive, and
//
//	window = Σ op exclusive + memcpy + memset + idle + unresolved
//
// holds on each side and so for the deltas. The identity is checked before
// anything is printed; a comparison that fails it is an error, not a result.
// The summed column is the raw duration total, which counts overlapping
// launches more than once and does not add up to anything.
//
// Ops join by name, which misleads when the two implementations split the
// same work differently: one side's fused kernel and the other's several
// kernels are separate rows, and each reads as a gap. The -stages file names
// the work by position instead. Each line is a boundary, "regex stage", and
// the boundaries are matched in file order, cyclically: a kernel that matches
// the next expected boundary starts that boundary's stage, and every kernel
// until the one after is charged to it. A layer of a model is the usual cycle,
// with one boundary per stage of the layer, and a kernel both implementations
// launch once per stage makes a good anchor. A stage row counts how often the
// stage was entered; a count that differs between the captures says the
// boundaries did not align, and its rows then hold different work. Stages
// partition kernel exclusive time just as ops do.
//
// -stage-entries also reports each entry of a stage on its own row: entry 0
// is the first time the stage began, entry 1 the second, so with one cycle
// per layer, entry i is layer i. Kernels before the first boundary are one
// entry. Entries join by position, so a stage that began a different number
// of times on the two sides is refused rather than joined out of step. The
// entries of a stage sum to its row.
//
// With both -ops and -stages, the JSON output breaks each stage row, and
// each entry row with -stage-entries, down by op, so an op can be read per
// layer. The cells partition kernel exclusive time both ways: a row's cells
// sum to the row, and an op's cells over the rows sum to the op's row. Both
// sums are checked with the identity.
//
// Ops join by qualified name, and template arguments are not part of it: every
// instantiation of mul_mat_q<...> is one op, and every CUTLASS kernel is
// cutlass::Kernel2. -templates keeps the arguments, so each instantiation is
// its own op and an -ops or -stages pattern is tested against the name with
// its arguments, "mul_mat_q<(ggml_type)8, 128, false>". It is not the default
// because a pattern anchored at the end of a bare name stops matching.
//
// -warmup-until and -warmup-ms cut a prologue off the front of each window
// by the rule gaps uses for its steady state: the window then starts at the
// first kernel matching the pattern, or at the first device record more than
// N ms after the window's first. Weight loading and warmup launches then
// drop out of every op and stage total. A window in which the warmup never
// ends is refused, never compared whole.
//
// A delta says the time moved, not why. Three more sections separate
// different work from different conditions. Each op lists the set of launch
// configurations -- grid, block and dynamic shared memory, from the kernel
// records -- it ran with on each side, and an op whose sets differ is
// flagged CHANGED with both sets and their launch counts. A launch whose
// record carries no configuration makes its op UNREAD, never SAME. Ops whose
// launch counts differ by a ratio of 1.5 or more, or that ran on one side
// only, are listed as launch count changes. The p10, p50 and p90 of
// per-launch exclusive time are given for every op in JSON and for the ops
// of largest |Δ| in text. These are exclusive charges, not launch durations:
// changing overlap or launch order can move them without changing any launch's
// duration. The raw duration medians are reported separately in JSON. Neither
// distribution establishes an intrinsic kernel cost or a critical path.
// The header gives the SM and memory clocks, temperature and power NVML
// reported at each side's capture-range edges, or says they were not recorded.
// These samples describe conditions at the edges; they do not establish
// sustained clocks, latency scaling or a critical path.

const (
	classKernel = iota
	classMemcpy
	classMemset
)

const unmatchedOp = "(unmatched)"

// stageUnstarted is the stage of kernels that start before the first boundary.
const stageUnstarted = "(before first boundary)"

type compareOptions struct {
	summary string
	phase   int
	opsPath string
	// combines are the combine lines of the -ops file.
	combines []opCombine
	// autoOps aligns base and target kernels by module scope, graph ID, or
	// collective boundary and synthesizes fusion combine groups.
	autoOps bool
	// htmlPath, when non-empty, writes a self-contained dual-timeline HTML
	// comparison workbench to this path.
	htmlPath string
	// opsCheck reports how each line of the -ops file matched.
	opsCheck        bool
	stagesPath      string
	json            bool
	allowUnresolved bool
	// allowPartial reads a capture whose records are incomplete.
	allowPartial bool
	// includeSampled keeps what a capture's hardware counter sampling set
	// aside; see SetAside.
	includeSampled bool
	// stageEntries reports each entry of a stage on its own row.
	stageEntries bool
	// templates keeps template arguments in the name ops join by.
	templates bool
	// by groups kernels by the NVTX ranges open at their launch: "phase",
	// "range" or "module", or "" for no grouping.
	by string
	// maxRecords bounds the records decoded from each capture's journals,
	// and journalBytes each journal's decompressed size; zero means the
	// bound the capture records, or the default. See decodeLimits.
	maxRecords   int64
	journalBytes int64
	// limits bounds the artifacts read from each capture, as capture
	// --capture-file-bytes and --capture-total-bytes allowed it to write.
	limits cudaprof.Limits

	// warmup, when set, cuts the prologue off the front of each window the
	// way gaps cuts its steady state; its maxRecords and journalBytes are
	// unused.
	warmup *gapOptions

	// iterations, when set, narrows each window to whole iterations.
	iterations *iterationWindow

	// window, when set, selects each capture's window by name; see
	// windowRequest.
	window *windowRequest

	// arch names the device resident blocks are computed for when a
	// capture does not record it.
	arch string

	// perStep, when set, is the -per-step value each side's step count is
	// resolved from; see countSteps.
	perStep string

	// familyMapPath and familyMap hold optional user-supplied TSV kernel family
	// rules (-family-map or CUDAPROF_FAMILY_MAP).
	familyMapPath string
	familyMap     *advise.FamilyMap

	// rank selects a single process generation in kernels and in one side of
	// compare; baseRank and targetRank hold compare's per-side selectors.
	rank       rankSelector
	baseRank   rankSelector
	targetRank rankSelector
}

// runCompareCommand implements "cudaprof compare".
func runCompareCommand(args []string, stdout io.Writer) error {
	if compareWantsGEMMs(args) {
		return runCompareGEMMs(args, stdout)
	}
	opts, paths, err := parseCompareArgs(args, stdout)
	if err != nil || paths == nil {
		return err
	}
	if opts.summary != "" {
		return runComparisonSummary(opts, stdout)
	}
	rules, combines, err := readOpsFile(opts.opsPath)
	if err != nil {
		return fmt.Errorf("compare: %w", err)
	}
	opts.combines = combines
	stages, err := readStageBoundaries(opts.stagesPath)
	if err != nil {
		return fmt.Errorf("compare: %w", err)
	}
	opts.familyMap, err = advise.ReadFamilyMap(advise.ResolveFamilyMapPath(opts.familyMapPath))
	if err != nil {
		return fmt.Errorf("compare: %w", err)
	}
	var caps [2]*cudaprof.Capture
	for i, path := range paths {
		abs, err := filepath.Abs(path)
		if err != nil {
			return err
		}
		paths[i] = abs
		if i == 1 && paths[1] == paths[0] {
			caps[1] = caps[0]
			continue
		}
		caps[i], err = readCapturePathLimits(abs, opts.limits)
		if err != nil {
			return fmt.Errorf("compare: read capture %s: %w", path, err)
		}
	}
	c, err := compareCaptures(caps[0], caps[1], rules, stages, opts)
	if err != nil {
		return fmt.Errorf("compare: %w", err)
	}
	c.Base.Capture, c.Target.Capture = paths[0], paths[1]
	baseIsolation, targetIsolation := captureIsolation(caps[0]), captureIsolation(caps[1])
	c.Base.Isolation = &baseIsolation
	c.Target.Isolation = &targetIsolation
	c.Partial = len(c.Base.Partial) > 0 || len(c.Target.Partial) > 0
	if opts.htmlPath != "" && c.Partial {
		return errors.New("compare: -html is refused for a PARTIAL comparison: records are missing, and the HTML timeline would not show the same records; drop -html to read the text or JSON report")
	}
	if opts.htmlPath != "" {
		if err := writeCompareHTMLFile(opts.htmlPath, caps[0], caps[1], c, opts); err != nil {
			return fmt.Errorf("compare: write HTML: %w", err)
		}
	}
	if opts.json {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		err = enc.Encode(c)
	} else {
		err = c.write(stdout)
	}
	if err != nil {
		return err
	}
	if err := c.OpsCheck.err(); err != nil {
		if c.Partial {
			return fmt.Errorf("compare: -ops-check: %w (the comparison is also PARTIAL: missing records may skew its figures)", err)
		}
		return fmt.Errorf("compare: -ops-check: %w", err)
	}
	if c.Partial {
		return &exitCodeError{Code: exitPartialCompare, Err: errors.New("compare: PARTIAL: a capture's records are incomplete and its figures may be skewed")}
	}
	return nil
}

// exitPartialCompare is the exit status of a comparison -allow-partial made
// from a capture with incomplete records. It differs from success (0), any
// refusal (1), so a script cannot take a partial comparison for a whole one.
// An -ops-check failure takes precedence and exits 1, naming the partial
// comparison in its message.
const exitPartialCompare = 3

const compareUsage = "usage: cudaprof compare [-base-process PID | -base-rank NAME] [-target-process PID | -target-rank NAME] [-rank-pattern RE] [-phase i | -window NAME [-name-windows a,b]] [-warmup-until=RE | -warmup-ms=N | -iteration-marker=RE [-skip-iterations=N] [-iteration-count=N]] [-ops ops.txt [-ops-check]] [-family-map families.tsv] [-auto-ops] [-html out.html] [-stages stages.txt [-stage-entries]] [-by phase|range|module] [-per-step N|replays[:ID]|nvtx:NAME|kernel:RE] [-arch ARCH] [-templates] [-include-sampled] [-allow-unresolved] [-allow-partial] [-max-records=N] [-journal-bytes=N] [--capture-file-bytes=N] [--capture-total-bytes=N] [-json] base.pprof [target.pprof]" + "\n       cudaprof compare -summary manifest.json [-html report.html] [-json]"

// parseCompareArgs returns nil paths and a nil error when help was requested
// and printed.
func parseCompareArgs(rawArgs []string, stdout io.Writer) (compareOptions, []string, error) {
	var opts compareOptions
	args, limits, err := parseReadLimits(rawArgs)
	if err != nil {
		return opts, nil, fmt.Errorf("compare: %w", err)
	}
	opts.limits = limits
	fs := flag.NewFlagSet("compare", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	fs.StringVar(&opts.summary, "summary", "", "compare repeated captures from a JSON `manifest`")
	fs.IntVar(&opts.phase, "phase", -1, "index of the capture-range phase to compare, required when a capture has several")
	fs.StringVar(&opts.opsPath, "ops", "", "file of `regex op` lines mapping kernel names to ops, or \"default\" for the built-in groups")
	fs.StringVar(&opts.familyMapPath, "family-map", "", "optional TSV file (`pattern\\tfamily`) of extra kernel family rules (fallback: CUDAPROF_FAMILY_MAP)")
	fs.BoolVar(&opts.autoOps, "auto-ops", false, "automatically align kernels by capture-time module scope, graph ID, or collective boundaries and synthesize fusion combine groups")
	fs.StringVar(&opts.htmlPath, "html", "", "write a self-contained HTML comparison to `FILE`")
	fs.BoolVar(&opts.opsCheck, "ops-check", false, "report the kernels each -ops line won and matched, and fail when a line wins nothing")
	fs.StringVar(&opts.stagesPath, "stages", "", "file of `regex stage` lines naming the boundaries of a repeating sequence of stages")
	fs.BoolVar(&opts.stageEntries, "stage-entries", false, "also report each entry of each stage, in the order entered; refused when a stage's entry counts differ")
	fs.BoolVar(&opts.json, "json", false, "write the comparison as JSON")
	fs.BoolVar(&opts.templates, "templates", false, "keep template arguments in kernel names, so each instantiation is its own op")
	fs.StringVar(&opts.by, "by", "", "also group kernels by the NVTX ranges open at their launch: `phase` (forward, backward, optimizer) range (the innermost range) or module (the innermost range with layer indices folded to *)")
	fs.BoolVar(&opts.includeSampled, "include-sampled", false, "count the launches a capture sampled for hardware counters, the profiler's own kernels and the time around them as workload")
	fs.BoolVar(&opts.allowUnresolved, "allow-unresolved", false, "report window totals even when graph replay hides the per-op census")
	fs.BoolVar(&opts.allowPartial, "allow-partial", false, fmt.Sprintf("compare a capture whose records are incomplete (an unfinalized generation, dropped or lost records), label the comparison PARTIAL and exit %d", exitPartialCompare))
	fs.Int64Var(&opts.maxRecords, "max-records", 0, fmt.Sprintf("maximum journal records to decode per capture (default: the larger of %d and what the capture records)", controllerMaxJournalRecords))
	fs.Int64Var(&opts.journalBytes, "journal-bytes", 0, fmt.Sprintf("maximum decompressed bytes per journal (default: the larger of %d and what the capture records)", cudaprof.MaxCaptureInputBytes))
	var warmup gapOptions
	fs.Float64Var(&warmup.warmupMS, "warmup-ms", 0, "start each window `N` ms after its first device activity, as gaps does")
	fs.StringVar(&warmup.warmupUntil, "warmup-until", "", "start each window at its first kernel matching `RE`, as gaps does")
	var iters iterationFlags
	iters.register(fs)
	var wf windowFlags
	wf.register(fs)
	fs.StringVar(&opts.arch, "arch", "", "compute resident blocks per SM for `ARCH` (sm_121, gb10, ...) when a capture does not record its device")
	fs.StringVar(&opts.perStep, "per-step", "", "also divide each op by its capture's step count: `N`, replays, replays:ID (graph replays), nvtx:NAME (NVTX ranges) or kernel:RE (launches of a marker kernel)")
	opts.baseRank.registerSide(fs, "base")
	opts.targetRank.registerSide(fs, "target")
	var rankPattern string
	fs.StringVar(&rankPattern, "rank-pattern", "", "regexp to extract rank tokens from generation commands for -base-rank and -target-rank")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			fmt.Fprintln(stdout, compareUsage)
			fs.SetOutput(stdout)
			fs.PrintDefaults()
			return opts, nil, nil
		}
		return opts, nil, fmt.Errorf("compare: %w\n%s", err, compareUsage)
	}
	set := map[string]bool{}
	fs.Visit(func(f *flag.Flag) { set[f.Name] = true })
	opts.baseRank.noteSet(set, "base-")
	opts.targetRank.noteSet(set, "target-")
	if rankPattern != "" {
		if opts.baseRank.rank == "" && opts.targetRank.rank == "" {
			return opts, nil, errors.New("compare: -rank-pattern requires -base-rank or -target-rank")
		}
		if opts.baseRank.rank != "" {
			opts.baseRank.rankPattern = rankPattern
		}
		if opts.targetRank.rank != "" {
			opts.targetRank.rankPattern = rankPattern
		}
	}
	if err := opts.baseRank.validate("base-"); err != nil {
		return opts, nil, fmt.Errorf("compare: %w", err)
	}
	if err := opts.targetRank.validate("target-"); err != nil {
		return opts, nil, fmt.Errorf("compare: %w", err)
	}
	switch {
	case set["warmup-ms"] && set["warmup-until"]:
		return opts, nil, errors.New("compare: -warmup-ms and -warmup-until are exclusive")
	case set["warmup-ms"] && warmup.warmupMS < 0:
		return opts, nil, fmt.Errorf("compare: invalid -warmup-ms %g", warmup.warmupMS)
	case set["warmup-until"]:
		if warmup.warmupUntil == "" {
			return opts, nil, errors.New("compare: empty -warmup-until pattern")
		}
		if _, err := regexp.Compile(warmup.warmupUntil); err != nil {
			return opts, nil, fmt.Errorf("compare: -warmup-until: %w", err)
		}
	}
	if set["warmup-ms"] || set["warmup-until"] {
		opts.warmup = &warmup
	}
	if opts.iterations, err = iters.window(set); err != nil {
		return opts, nil, fmt.Errorf("compare: %w", err)
	}
	if wf.file != "" {
		return opts, nil, errors.New("compare: -window-file holds one capture's timestamps; name windows both captures have, from profiler or NVTX ranges")
	}
	if opts.window, err = wf.request(true); err != nil {
		return opts, nil, fmt.Errorf("compare: %w", err)
	}
	if set["max-records"] && opts.maxRecords <= 0 {
		return opts, nil, fmt.Errorf("compare: invalid -max-records %d", opts.maxRecords)
	}
	if set["journal-bytes"] && opts.journalBytes <= 0 {
		return opts, nil, fmt.Errorf("compare: invalid -journal-bytes %d", opts.journalBytes)
	}
	if set["summary"] {
		for _, name := range []string{"html", "json", "max-records", "journal-bytes"} {
			delete(set, name)
		}
		if opts.summary == "" || fs.NArg() != 0 || len(set) != 1 {
			return opts, nil, errors.New("compare: use -summary manifest.json [-html report.html] [-json] without a capture pair or window options")
		}
		return opts, []string{opts.summary}, nil
	}
	if opts.by != "" && opts.by != "phase" && opts.by != "range" && opts.by != "module" {
		return opts, nil, fmt.Errorf("compare: -by is phase, range or module, not %q", opts.by)
	}
	if opts.opsCheck && opts.opsPath == "" {
		return opts, nil, errors.New("compare: -ops-check needs -ops")
	}
	if opts.stageEntries && opts.stagesPath == "" {
		return opts, nil, errors.New("compare: -stage-entries needs -stages")
	}
	if fs.NArg() == 1 && opts.baseRank.active() && opts.targetRank.active() {
		return opts, []string{fs.Arg(0), fs.Arg(0)}, nil
	}
	if fs.NArg() != 2 {
		return opts, nil, errors.New(compareUsage)
	}
	return opts, fs.Args(), nil
}

// readOpRules reads a rules file, or returns nil rules for an empty path and
// the built-in rules for "default". Only compare takes combine lines.
func readOpRules(path string) (opRules, error) {
	rules, err := readUncombinedOpRules(path)
	if err != nil {
		return nil, err
	}
	if err := rules.requireNames(); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return rules, nil
}

// readUncombinedOpRules accepts launch-shape rules, but leaves combine
// expressions to the pairwise comparison that can attribute them.
func readUncombinedOpRules(path string) (opRules, error) {
	rules, combines, err := readOpsFile(path)
	if err != nil {
		return nil, err
	}
	if len(combines) > 0 {
		return nil, fmt.Errorf("%s: line %d: combine lines are read by compare only", path, combines[0].Line)
	}
	return rules, nil
}

// readStageBoundaries reads a -stages file, or returns nil boundaries for an
// empty path.
func readStageBoundaries(path string) (stageBoundaries, error) {
	rules, err := readOpRules(path)
	if err != nil {
		return nil, err
	}
	for _, r := range rules {
		if r.Op == stageUnstarted {
			return nil, fmt.Errorf("%s: line %d: stage name %s is reserved", path, r.Line, stageUnstarted)
		}
	}
	return stageBoundaries(rules), nil
}

// opRules maps kernel names to ops. The first rule whose pattern matches the
// kernel's demangled name and any required launch shape wins.
type opRules []opRule

type opRule struct {
	Line    int          `json:"line"`
	Pattern string       `json:"pattern"`
	Op      string       `json:"op"`
	Shape   *launchShape `json:"launch_shape,omitempty"`
	re      *regexp.Regexp
}

// parseOpRules reads lines of the form "regex op". A pattern ends at the
// first run of spaces or tabs, unless it is a Go quoted string ("..." or
// `...`), which may hold spaces. Blank lines and lines starting with # are
// ignored. See parseOpsFile for the combine lines compare also takes.
func parseOpRules(r io.Reader) (opRules, error) {
	rules, err := parseUncombinedOpRules(r)
	if err != nil {
		return nil, err
	}
	if err := rules.requireNames(); err != nil {
		return nil, err
	}
	return rules, nil
}

func parseUncombinedOpRules(r io.Reader) (opRules, error) {
	rules, combines, err := parseOpsFile(r)
	if err != nil {
		return nil, err
	}
	if len(combines) > 0 {
		return nil, fmt.Errorf("line %d: combine lines are read by compare only", combines[0].Line)
	}
	return rules, nil
}

// splitOpRule splits a trimmed rule line into its pattern and op.
func splitOpRule(line string) (pattern, op string, err error) {
	if line[0] == '"' || line[0] == '`' {
		q, err := strconv.QuotedPrefix(line)
		if err != nil {
			return "", "", fmt.Errorf("bad quoted pattern in %q", line)
		}
		pattern, _ = strconv.Unquote(q)
		op = strings.TrimSpace(line[len(q):])
		if op == "" || op == line[len(q):] {
			return "", "", fmt.Errorf("want \"regex op\", have %q", line)
		}
		return pattern, op, nil
	}
	i := strings.IndexAny(line, " \t")
	if i < 0 {
		return "", "", fmt.Errorf("want \"regex op\", have %q", line)
	}
	return line[:i], strings.TrimSpace(line[i:]), nil
}

// opKey is the name a kernel joins by: its qualified name, as
// [cudalowering.MatchKey] gives it, or with templates the qualified name
// with its template arguments.
func opKey(name string, templates bool) string {
	if !templates {
		return sass.MatchKey(name)
	}
	name = strings.TrimSpace(name)
	if key, err := demangle.ToString(name, demangle.NoParams); err == nil && key != "" && key != name {
		return key
	}
	if i := strings.IndexByte(name, '('); i >= 0 {
		name = name[:i]
	}
	return strings.TrimSpace(name)
}

// kernelOp returns the op of a kernel, given its opKey, and the index of the
// rule that named it, or -1. Without rules every kernel is its own op.
func (rules opRules) kernelOp(key string) (string, int) {
	return rules.kernelOpShape(key, launchShape{})
}

func (rules opRules) kernelOpShape(key string, shape launchShape) (string, int) {
	if key == "" {
		key = "(unnamed)"
	}
	if rules == nil {
		return key, -1
	}
	for i, r := range rules {
		if r.matches(key, shape) {
			return r.Op, i
		}
	}
	return unmatchedOp, -1
}

// stageBoundaries are the boundaries of a repeating sequence of stages, in
// the order they are expected. Each rule's Op is the stage it starts.
type stageBoundaries []opRule

// stageTotals is one stage on one side: one entry of it, or the sum of
// its entries.
type stageTotals struct {
	stage     string
	entries   int
	launches  int
	exclusive int64
	summed    int64
	ops       map[string]*opTotals
}

// add charges a kernel of op to t.
func (t *stageTotals) add(op string, exclusive, summed int64) {
	t.launches++
	t.exclusive += exclusive
	t.summed += summed
	if t.ops == nil {
		t.ops = make(map[string]*opTotals)
	}
	o := t.ops[op]
	if o == nil {
		o = &opTotals{}
		t.ops[op] = o
	}
	o.launches++
	o.exclusive += exclusive
	o.summed += summed
}

// assign charges each kernel of recs, which are sorted by start, to its stage
// and returns each entry of a stage in the order entered. Kernels before the
// first boundary are one entry of stageUnstarted. owned is the exclusive time
// of each record.
func (b stageBoundaries) assign(recs []compareRecord, owned []int64) []*stageTotals {
	var out []*stageTotals
	var cur *stageTotals
	next := 0
	for i, r := range recs {
		if r.class != classKernel {
			continue
		}
		if b[next].re.MatchString(r.key) {
			cur = &stageTotals{stage: b[next].Op, entries: 1}
			out = append(out, cur)
			next = (next + 1) % len(b)
		} else if cur == nil {
			cur = &stageTotals{stage: stageUnstarted, entries: 1}
			out = append(out, cur)
		}
		cur.add(r.op, owned[i], r.end-r.start)
	}
	return out
}

// byStage sums entries by stage name.
func byStage(entries []*stageTotals) map[string]*stageTotals {
	out := make(map[string]*stageTotals)
	for _, e := range entries {
		t := out[e.stage]
		if t == nil {
			t = &stageTotals{stage: e.stage}
			out[e.stage] = t
		}
		t.entries += e.entries
		t.launches += e.launches
		t.exclusive += e.exclusive
		t.summed += e.summed
		for op, o := range e.ops {
			if t.ops == nil {
				t.ops = make(map[string]*opTotals)
			}
			m := t.ops[op]
			if m == nil {
				m = &opTotals{}
				t.ops[op] = m
			}
			m.launches += o.launches
			m.exclusive += o.exclusive
			m.summed += o.summed
		}
	}
	return out
}

// order returns the stage names in the order a table lists them: kernels
// before the first boundary, then each stage as the file first names it.
func (b stageBoundaries) order() []string {
	names := []string{stageUnstarted}
	seen := map[string]bool{stageUnstarted: true}
	for _, r := range b {
		if !seen[r.Op] {
			seen[r.Op] = true
			names = append(names, r.Op)
		}
	}
	return names
}

// Comparison is the whole result of one compare run. Terms and Ops are in
// integer nanoseconds; a delta is target minus base.
type Comparison struct {
	// Partial reports that -allow-partial read a capture whose records
	// are incomplete. Missing records can skew the figures, and the command
	// exits with exitPartialCompare.
	Partial  bool          `json:"partial,omitempty"`
	Validity Validity      `json:"validity"`
	Base     *CompareSide  `json:"base"`
	Target   *CompareSide  `json:"target"`
	Terms    []GapIntDelta `json:"terms"`

	// OpStatus is UNREAD when graph replay hid device time from the census;
	// Ops is then empty rather than a floor that reads like a total.
	OpStatus string      `json:"op_status"`
	Ops      []CompareOp `json:"ops,omitempty"`

	// Stages is the kernel exclusive time by stage when -stages was given.
	// It is empty, like Ops, when graph replay hid device time.
	Stages []CompareStage `json:"stages,omitempty"`

	// StageEntries is each entry of each stage, in the order entered, when
	// -stage-entries was given.
	StageEntries []CompareStageEntry `json:"stage_entries,omitempty"`

	// UnmatchedShare is |Δ(unmatched)| over the sum of |Δ| of every term of
	// the identity: how much of the movement the ops file did not name.
	UnmatchedShare float64  `json:"unmatched_share"`
	Notes          []string `json:"notes,omitempty"`

	// UnmatchedKernelTime is exclusive kernel time left unmapped on each
	// side. It is present only with an ops file and a complete census.
	UnmatchedKernelTime *CompareUnmatchedKernelTime `json:"unmatched_kernel_time,omitempty"`

	// ClockRatios compares the SM clocks at each window edge both sides
	// read; the Notes flag the ones that differ. The ratios describe edge
	// samples, not sustained clocks or proportional changes in device time.
	ClockRatios []ClockRatio `json:"clock_ratios,omitempty"`

	// By is the -by grouping, and Groups its rows.
	By     string         `json:"by,omitempty"`
	Groups []CompareGroup `json:"groups,omitempty"`

	// Registers compares what the ops both captures ran occupy on an SM.
	Registers *RegisterComparison `json:"registers,omitempty"`

	// Replacements pairs kernels that ran on one side only; see
	// pairReplacements.
	Replacements []KernelReplacement `json:"replacements,omitempty"`

	// Combines are the rows of the ops file's combine lines.
	Combines []CompareCombine `json:"combines,omitempty"`

	// AutoFusions are the per-scope fusion summaries generated by -auto-ops.
	AutoFusions []AutoFusionScope `json:"auto_fusions,omitempty"`

	// OpsCheck reports how each line of the ops file matched, when
	// -ops-check was given.
	OpsCheck *OpsCheck `json:"ops_check,omitempty"`

	// FamilyCountDiff compares per-step launch counts (and collective bytes
	// when available) by semantic kernel family between base and target.
	FamilyCountDiff []FamilyCountDelta `json:"family_count_diff,omitempty"`

	// MissingWork holds any hard "missing-work" findings emitted when
	// collective or major compute launches drop between base and target.
	MissingWork []advise.Item `json:"missing_work,omitempty"`

	// Cudaprof is the build that computed the comparison.
	Cudaprof buildStamp `json:"cudaprof"`
}

// CompareSide is one capture measured over its window.
type CompareSide struct {
	Isolation  *cudaprof.Result `json:"gpu_isolation,omitempty"`
	Capture    string           `json:"capture"`
	Process    uint64           `json:"process,omitempty"`
	Rank       string           `json:"rank,omitempty"`
	Window     string           `json:"window"`
	WindowNote string           `json:"window_note,omitempty"`
	// TargetEnd says why the capture is whole although its target did not
	// exit 0: it died after every generation finalized, or it held none of
	// the capture. Empty for a target that exited 0.
	TargetEnd string `json:"target_end,omitempty"`
	// Partial says why the capture's records are incomplete, when
	// -allow-partial read it anyway; empty for a complete capture.
	Partial           []string `json:"partial,omitempty"`
	PhaseIndex        int      `json:"phase_index"`
	Device            string   `json:"device,omitempty"`
	ComputeCapability string   `json:"compute_capability,omitempty"`
	// GraphTraceMode is how the agent traced graph replays, or empty when
	// the capture predates the key and the mode is UNREAD.
	GraphTraceMode graphTraceMode `json:"graph_trace_mode,omitempty"`
	// CudaprofRevision is the revision of the cudaprof that made the
	// capture and AgentRevision that of its agent, as the capture's
	// capability record states them; empty when it does not.
	CudaprofRevision string `json:"capture_cudaprof_revision,omitempty"`
	AgentRevision    string `json:"agent_revision,omitempty"`

	// Memsets reports whether the agent collected memset activity, or is nil
	// when the capture does not say. Without it a memset counts as idle.
	Memsets *bool `json:"memsets,omitempty"`

	// Warmup describes what -warmup-ms or -warmup-until cut off the front of
	// the window, and WarmupNanos how long that was. StartTimestamp is the
	// start of what remains.
	Warmup      string `json:"warmup,omitempty"`
	WarmupNanos int64  `json:"warmup_ns,omitempty"`

	// Iterations is the number of whole iterations the window holds, when
	// -iteration-marker set it.
	Iterations int `json:"iterations,omitempty"`

	StartTimestamp  int64 `json:"start_timestamp"`
	StopTimestamp   int64 `json:"stop_timestamp"`
	WindowNanos     int64 `json:"window_ns"`
	LeadInNanos     int64 `json:"lead_in_ns"`
	TailNanos       int64 `json:"tail_ns"`
	BusyNanos       int64 `json:"busy_ns"`
	IdleNanos       int64 `json:"idle_ns"`
	UnresolvedNanos int64 `json:"unresolved_ns"`

	// Steps is the step count -per-step resolved for this capture, which
	// each op's per-step figures divide by.
	Steps *StepCount `json:"steps,omitempty"`

	// Selection is the named windows the side was measured over, when
	// -window chose them. The window is then their union, StartTimestamp
	// and StopTimestamp its bounds, and WindowNanos the time it covers.
	Selection *cudaprof.WindowSelection `json:"selection,omitempty"`

	// SetAside is what sampling for hardware counters took out of the
	// capture, or nil when it sampled nothing. WindowNanos leaves the
	// intervals set aside out.
	SetAside *SetAside `json:"set_aside,omitempty"`

	// Exclusive time by class; they partition BusyNanos.
	KernelNanos int64 `json:"kernel_exclusive_ns"`
	MemcpyNanos int64 `json:"memcpy_exclusive_ns"`
	MemsetNanos int64 `json:"memset_exclusive_ns"`

	KernelCount int            `json:"kernel_count"`
	MemcpyCount int            `json:"memcpy_count"`
	MemcpyBytes uint64         `json:"memcpy_bytes"`
	MemcpyKinds map[string]int `json:"memcpy_kinds,omitempty"`
	MemsetCount int            `json:"memset_count"`

	// EdgeStraddlers counts device records that cross a phase edge. They are
	// outside the window, by the same rule the phase receipt uses.
	EdgeStraddlers int `json:"edge_straddlers"`

	// UnusedRules are the ops rules that matched no kernel in this window.
	UnusedRules []opRule `json:"unused_rules,omitempty"`

	// UnrecordedConfigs counts the kernel launches in the window whose
	// record carries no launch configuration.
	UnrecordedConfigs int `json:"unrecorded_configs"`

	// Clocks is the GPU state read at the window's capture-range edges.
	Clocks *compareClocks `json:"clocks"`

	// Groups says how -by placed the kernels, when it was given.
	Groups *GroupAttribution `json:"group_attribution,omitempty"`

	ops      map[string]*opTotals
	launches map[string]*opLaunches
	// resources is what each op occupies, and arch the architecture its
	// resident blocks were computed for; see measureResources.
	resources       map[string]KernelResources
	arch, archBasis string
	kernels         map[string]map[string]*opTotals // op, then kernel match key
	stages          map[string]*stageTotals
	stageEntries    []*stageTotals
	groups          map[string]*stageTotals
	combines        []*combineTotals // by index of compareOptions.combines
	autoScopes      []autoScopeSide
	families        map[string]*familyTotals
	ruleLaunches    map[opLaunchKey]int
}

// compareClocks is the GPU state read at a window's capture-range edges.
// NotRecorded says why there is none; a sample's own Unavailable says why
// that one edge has none.
type compareClocks struct {
	Start       *gpuEdgeSample `json:"start,omitempty"`
	Stop        *gpuEdgeSample `json:"stop,omitempty"`
	NotRecorded string         `json:"not_recorded,omitempty"`
}

// rangeClocks returns the readings of the edges that bound [start, stop).
func rangeClocks(edges []capturePhaseEdge, start, stop uint64) *compareClocks {
	c := &compareClocks{}
	found := false
	for _, e := range edges {
		switch {
		case e.Edge == "start" && e.Timestamp == start:
			c.Start, found = e.GPU, true
		case e.Edge == "stop" && e.Timestamp == stop:
			c.Stop, found = e.GPU, true
		}
	}
	switch {
	case !found:
		c.NotRecorded = "the phase receipt holds no edges for the window"
	case c.Start == nil && c.Stop == nil:
		c.NotRecorded = "the capture predates GPU readings at range edges"
	}
	return c
}

// smClock returns the SM clock of the first device that reported one.
func (s *gpuEdgeSample) smClock() (uint32, bool) {
	if s == nil {
		return 0, false
	}
	for _, d := range s.Devices {
		if d.SMClockMHz != nil {
			return *d.SMClockMHz, true
		}
	}
	return 0, false
}

type opTotals struct {
	launches  int
	exclusive int64
	summed    int64
}

// opLaunches is what one op's launches were on one side, launch by launch.
type opLaunches struct {
	exclusive  []int64 // per launch
	durations  []int64 // per launch, end - start
	configs    map[LaunchConfig]opTotals
	unrecorded opTotals // launches whose record carries no configuration
}

// LaunchConfig is the configuration a kernel was launched with.
type LaunchConfig struct {
	Grid         [3]uint32 `json:"grid"`
	Block        [3]uint32 `json:"block"`
	SharedMemory uint32    `json:"dynamic_shared_memory"`
}

func (c LaunchConfig) String() string {
	return fmt.Sprintf("grid %dx%dx%d block %dx%dx%d smem %d",
		c.Grid[0], c.Grid[1], c.Grid[2], c.Block[0], c.Block[1], c.Block[2], c.SharedMemory)
}

// launchConfigOf returns a kernel record's launch configuration, or false
// when the record does not carry one. No launch has a zero dimension, so a
// zero is a record without the field.
func launchConfigOf(a timeline.Activity) (LaunchConfig, bool) {
	var c LaunchConfig
	if a.SharedMemory == nil {
		return c, false
	}
	for i := range 3 {
		if a.Grid[i] <= 0 || a.Block[i] <= 0 {
			return c, false
		}
		c.Grid[i], c.Block[i] = uint32(a.Grid[i]), uint32(a.Block[i])
	}
	c.SharedMemory = *a.SharedMemory
	return c, true
}

// LaunchConfigCount is one launch configuration and how often an op ran
// with it.
type LaunchConfigCount struct {
	LaunchConfig
	Launches int `json:"launches"`
}

// configCounts returns the configurations of l, most launched first.
func (l *opLaunches) configCounts() []LaunchConfigCount {
	out := make([]LaunchConfigCount, 0, len(l.configs))
	for c, totals := range l.configs {
		out = append(out, LaunchConfigCount{c, totals.launches})
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Launches != out[j].Launches {
			return out[i].Launches > out[j].Launches
		}
		return out[i].String() < out[j].String()
	})
	return out
}

// Launch configuration status of an op.
const (
	configSame     = "SAME"      // both sides ran the same set of configurations
	configChanged  = "CHANGED"   // the sets differ
	configUnread   = "UNREAD"    // some launch's record carries no configuration
	configOneSided = "ONE_SIDED" // the op ran on one side only
)

// configStatus compares the sets of configurations, not their counts: a
// count that moved is a launch count change.
func configStatus(b, t *opLaunches) string {
	switch {
	case len(b.exclusive) == 0 || len(t.exclusive) == 0:
		return configOneSided
	case b.unrecorded.launches > 0 || t.unrecorded.launches > 0:
		return configUnread
	case len(b.configs) != len(t.configs):
		return configChanged
	}
	for c := range b.configs {
		if _, ok := t.configs[c]; !ok {
			return configChanged
		}
	}
	return configSame
}

// Spread is the nearest-rank p10, p50 and p90 of one op's per-launch
// exclusive time.
type Spread struct {
	P10 int64 `json:"p10_ns"`
	P50 int64 `json:"p50_ns"`
	P90 int64 `json:"p90_ns"`
}

// spreadOf returns the spread of ns, or nil when it is empty. It sorts ns.
func spreadOf(ns []int64) *Spread {
	if len(ns) == 0 {
		return nil
	}
	slices.Sort(ns)
	return &Spread{cudaprof.NearestRank(ns, 10), cudaprof.NearestRank(ns, 50), cudaprof.NearestRank(ns, 90)}
}

// launchCountChanged reports whether an op's launch count moved by a ratio
// of at least 1.5, or whether the op ran on one side only.
func launchCountChanged(base, target int) bool {
	if base == 0 || target == 0 {
		return base != target
	}
	return 2*max(base, target) >= 3*min(base, target)
}

// CompareOp is one op in both captures.
type CompareOp struct {
	Op                   string `json:"op"`
	BaseLaunches         int    `json:"base_launches"`
	TargetLaunches       int    `json:"target_launches"`
	BaseExclusiveNanos   int64  `json:"base_exclusive_ns"`
	TargetExclusiveNanos int64  `json:"target_exclusive_ns"`
	DeltaExclusiveNanos  int64  `json:"delta_exclusive_ns"`
	BaseSummedNanos      int64  `json:"base_summed_ns"`
	TargetSummedNanos    int64  `json:"target_summed_ns"`
	DeltaSummedNanos     int64  `json:"delta_summed_ns"`
	BaseMeanNanos        int64  `json:"base_mean_ns"`
	TargetMeanNanos      int64  `json:"target_mean_ns"`
	DeltaMeanNanos       int64  `json:"delta_mean_ns"`

	// BaseMedianNanos and TargetMedianNanos are the nearest-rank median
	// launch duration, zero on a side with no launches.
	BaseMedianNanos   int64 `json:"base_median_ns"`
	TargetMedianNanos int64 `json:"target_median_ns"`
	DeltaMedianNanos  int64 `json:"delta_median_ns"`

	// DeltaFromCountNanos and DeltaFromPerLaunchNanos split
	// DeltaExclusiveNanos exactly: the first is what the launch count change
	// alone would have cost at the base's exclusive time per launch, the
	// second what the change in exclusive time per launch cost over the
	// target's launches. An op the base never ran is all count.
	DeltaFromCountNanos     int64 `json:"delta_from_count_ns"`
	DeltaFromPerLaunchNanos int64 `json:"delta_from_per_launch_ns"`

	// Presence is "both", or "base_only" or "target_only" for an op that
	// ran in one capture. A renamed kernel is two one-sided rows unless an
	// -ops rule maps both names to one op.
	Presence string `json:"presence"`
	// MeanRatio is the target's summed time per launch over the base's,
	// and MedianRatio the same of the median launch durations: below 1
	// the target is faster per launch. A launch count change moves
	// neither. Both are nil for a one-sided op and for a zero base.
	MeanRatio   *float64 `json:"mean_ratio,omitempty"`
	MedianRatio *float64 `json:"median_ratio,omitempty"`
	// BasePerStep and TargetPerStep divide each side's launches and
	// summed time by its capture's step count, under -per-step, and
	// PerStepRatio is the target's summed time per step over the base's.
	BasePerStep           *cudaprof.PerStep `json:"base_per_step,omitempty"`
	TargetPerStep         *cudaprof.PerStep `json:"target_per_step,omitempty"`
	PerStepRatio          *float64          `json:"per_step_ratio,omitempty"`
	PerAcceptedTokenRatio *float64          `json:"per_accepted_token_ratio,omitempty"`

	// LaunchCountChanged is set when the launch counts differ by a ratio
	// of at least 1.5, or one of them is zero.
	LaunchCountChanged bool `json:"launch_count_changed"`

	// ConfigStatus is SAME, CHANGED, UNREAD or ONE_SIDED; see configStatus.
	// The Unrecorded counts are launches whose record carries no
	// configuration.
	ConfigStatus            string              `json:"config_status,omitempty"`
	BaseConfigs             []LaunchConfigCount `json:"base_configs,omitempty"`
	TargetConfigs           []LaunchConfigCount `json:"target_configs,omitempty"`
	BaseUnrecordedConfigs   int                 `json:"base_unrecorded_configs,omitempty"`
	TargetUnrecordedConfigs int                 `json:"target_unrecorded_configs,omitempty"`

	// BaseSpread and TargetSpread are the spread of per-launch exclusive
	// time, absent on a side with no launches.
	BaseSpread   *Spread `json:"base_exclusive_spread,omitempty"`
	TargetSpread *Spread `json:"target_exclusive_spread,omitempty"`
}

// CompareStage is one stage in both captures. Entries counts how often the
// stage began; it differs between the captures when the boundaries did not
// align.
type CompareStage struct {
	Stage                string `json:"stage"`
	BaseEntries          int    `json:"base_entries"`
	TargetEntries        int    `json:"target_entries"`
	BaseLaunches         int    `json:"base_launches"`
	TargetLaunches       int    `json:"target_launches"`
	BaseExclusiveNanos   int64  `json:"base_exclusive_ns"`
	TargetExclusiveNanos int64  `json:"target_exclusive_ns"`
	DeltaExclusiveNanos  int64  `json:"delta_exclusive_ns"`
	BaseSummedNanos      int64  `json:"base_summed_ns"`
	TargetSummedNanos    int64  `json:"target_summed_ns"`

	// Ops is the stage's time by op, when -ops was given.
	Ops []CompareOp `json:"ops,omitempty"`
}

// CompareStageEntry is one entry of a stage in both captures: Entry i is the
// stage's (i+1)th beginning.
type CompareStageEntry struct {
	Stage                string `json:"stage"`
	Entry                int    `json:"entry"`
	BaseLaunches         int    `json:"base_launches"`
	TargetLaunches       int    `json:"target_launches"`
	BaseExclusiveNanos   int64  `json:"base_exclusive_ns"`
	TargetExclusiveNanos int64  `json:"target_exclusive_ns"`
	DeltaExclusiveNanos  int64  `json:"delta_exclusive_ns"`
	BaseSummedNanos      int64  `json:"base_summed_ns"`
	TargetSummedNanos    int64  `json:"target_summed_ns"`

	// Ops is the entry's time by op, when -ops was given.
	Ops []CompareOp `json:"ops,omitempty"`
}

// compareCaptures measures both captures and joins them by op.
func compareCaptures(base, target *cudaprof.Capture, rules opRules, stages stageBoundaries, opts compareOptions) (*Comparison, error) {
	baseOpts := opts
	baseOpts.rank = opts.baseRank
	b, err := measureCompareSide(base, rules, stages, baseOpts)
	if err != nil {
		return nil, fmt.Errorf("base: %w", err)
	}
	targetOpts := opts
	targetOpts.rank = opts.targetRank
	t, err := measureCompareSide(target, rules, stages, targetOpts)
	if err != nil {
		return nil, fmt.Errorf("target: %w", err)
	}
	c, err := compareSides(b, t, rules, stages, opts)
	if err == nil && opts.iterations != nil {
		err = c.checkIterations(opts.iterations.count > 0)
	}
	if err != nil {
		return nil, err
	}
	c.Validity = BuildValidity(base, target)
	return c, nil
}

// checkCompareDevices rejects conflicting identities. Some captures
// have only one of the two fields, or neither.
func checkCompareDevices(b, t *CompareSide) error {
	if b.Device != "" && t.Device != "" && b.Device != t.Device {
		return fmt.Errorf("captures ran on different devices: base %q, target %q", b.Device, t.Device)
	}
	if b.ComputeCapability != "" && t.ComputeCapability != "" && b.ComputeCapability != t.ComputeCapability {
		return fmt.Errorf("captures ran on different compute capabilities: base %s, target %s", b.ComputeCapability, t.ComputeCapability)
	}
	return nil
}

// compareSides joins two measured sides by op, by stage and by -by group.
// Of opts it uses only stageEntries and by.
func compareSides(b, t *CompareSide, rules opRules, stages stageBoundaries, opts compareOptions) (*Comparison, error) {
	if err := checkCompareDevices(b, t); err != nil {
		return nil, err
	}
	c := &Comparison{Validity: Validity{}.Normalized(), Base: b, Target: t, OpStatus: "MEASURED", Cudaprof: currentBuild()}
	c.Terms = []GapIntDelta{
		intDelta("window", b.WindowNanos, t.WindowNanos),
		intDelta("lead_in", b.LeadInNanos, t.LeadInNanos),
		intDelta("tail", b.TailNanos, t.TailNanos),
		intDelta("busy", b.BusyNanos, t.BusyNanos),
		intDelta("kernel", b.KernelNanos, t.KernelNanos),
		intDelta("memcpy", b.MemcpyNanos, t.MemcpyNanos),
		intDelta("memset", b.MemsetNanos, t.MemsetNanos),
		intDelta("idle", b.IdleNanos, t.IdleNanos),
		intDelta("unresolved", b.UnresolvedNanos, t.UnresolvedNanos),
	}
	c.Ops = joinOps(b.ops, t.ops, b.launches, t.launches)
	if err := perStepOps(c.Ops, b.Steps, t.Steps); err != nil {
		return nil, err
	}
	if b.Steps != nil && t.Steps != nil && b.Steps.Steps != t.Steps.Steps {
		c.Notes = append(c.Notes, fmt.Sprintf("base holds %d steps and target %d: the totals compare different amounts of work, the per-step figures do not", b.Steps.Steps, t.Steps.Steps))
	}
	baseSteps, targetSteps := compareSideSteps(b), compareSideSteps(t)
	c.FamilyCountDiff = computeFamilyCountDiff(b.families, t.families, baseSteps, targetSteps)
	c.MissingWork = detectMissingWork(c.FamilyCountDiff, b.families, t.families, baseSteps, targetSteps,
		b.WindowNanos/int64(baseSteps), t.WindowNanos/int64(targetSteps), false)
	c.Replacements = pairReplacements(b.kernels, t.kernels, rules != nil)
	c.Registers = joinRegisters(b, t)
	for _, s := range []struct {
		name        string
		side, other *CompareSide
	}{{"base", b, t}, {"target", t, b}} {
		for _, n := range s.side.SetAside.notes() {
			c.Notes = append(c.Notes, s.name+": "+n)
		}
		if s.side.SetAside != nil && !s.side.SetAside.Included && s.other.SetAside == nil {
			c.Notes = append(c.Notes, fmt.Sprintf("only %s sampled launches for hardware counters: the two captures were not taken the same way. What %s set aside is out of its figures; any cost of sampling outside those intervals is in them and is not measured here.", s.name, s.name))
		}
	}
	for _, s := range []struct {
		name string
		side *CompareSide
	}{{"base", b}, {"target", t}} {
		if m := s.side.Memsets; m != nil && !*m {
			c.Notes = append(c.Notes, fmt.Sprintf("%s: memsets not collected (capture with --memsets), so memset time is counted as idle", s.name))
		}
		switch n := s.side.UnrecordedConfigs; {
		case n == 0:
		case n == s.side.KernelCount:
			c.Notes = append(c.Notes, fmt.Sprintf("%s: launch configuration (grid, block, dynamic shared memory) not recorded, so no op's configuration is compared", s.name))
		default:
			c.Notes = append(c.Notes, fmt.Sprintf("%s: launch configuration not recorded for %d of %d kernel launches; their ops are UNREAD, not SAME", s.name, n, s.side.KernelCount))
		}
	}
	for _, e := range []struct {
		name         string
		base, target *gpuEdgeSample
	}{{"start", b.Clocks.Start, t.Clocks.Start}, {"stop", b.Clocks.Stop, t.Clocks.Stop}} {
		bc, bok := e.base.smClock()
		tc, tok := e.target.smClock()
		if bok && tok && bc > 0 {
			c.ClockRatios = append(c.ClockRatios, ClockRatio{Edge: e.name, BaseSMClockMHz: bc, TargetSMClockMHz: tc, Ratio: float64(tc) / float64(bc)})
		}
		if bok && tok && bc != tc {
			c.Notes = append(c.Notes, fmt.Sprintf("SM clock at the %s edge was %d MHz in base and %d MHz in target: sampled conditions only; edge readings do not establish sustained clocks, latency scaling or a critical path", e.name, bc, tc))
		}
	}
	if stages != nil {
		c.Stages = joinStages(stages.order(), b.stages, t.stages, rules != nil)
		for _, st := range c.Stages {
			if st.BaseEntries != st.TargetEntries {
				c.Notes = append(c.Notes, fmt.Sprintf("stage %s began %d times in base and %d in target: the boundaries did not align, so its rows hold different work", st.Stage, st.BaseEntries, st.TargetEntries))
			}
		}
		if opts.stageEntries {
			var err error
			c.StageEntries, err = joinStageEntries(c.Stages, b.stageEntries, t.stageEntries, rules != nil)
			if err != nil {
				return nil, err
			}
		}
	}
	if opts.by != "" {
		c.By = opts.by
		c.Groups = joinGroups(opts.by, b.groups, t.groups)
	}
	if len(opts.combines) > 0 {
		c.Combines = joinCombines(opts.combines, b.combines, t.combines)
	}
	if opts.autoOps {
		autoFusions, autoCombines := buildAutoFusions(b.autoScopes, t.autoScopes)
		c.AutoFusions = autoFusions
		c.Combines = append(c.Combines, autoCombines...)
	}
	if opts.opsCheck {
		c.OpsCheck = checkOps(rules, opts.combines, b, t)
	}
	if err := checkIdentity(c); err != nil {
		return nil, err
	}
	if err := checkGroups(c); err != nil {
		return nil, err
	}
	var gross, unmatched int64
	if rules != nil && len(b.Partial) == 0 && len(t.Partial) == 0 &&
		b.UnresolvedNanos == 0 && t.UnresolvedNanos == 0 {
		c.UnmatchedKernelTime = &CompareUnmatchedKernelTime{}
	}
	for _, o := range c.Ops {
		gross += abs64(o.DeltaExclusiveNanos)
		if o.Op == unmatchedOp {
			unmatched = abs64(o.DeltaExclusiveNanos)
			if coverage := c.UnmatchedKernelTime; coverage != nil {
				coverage.BaseNanos = o.BaseExclusiveNanos
				coverage.TargetNanos = o.TargetExclusiveNanos
			}
		}
	}
	for _, name := range []string{"memcpy", "memset", "idle", "unresolved"} {
		gross += abs64(c.term(name).Delta)
	}
	if gross > 0 {
		c.UnmatchedShare = float64(unmatched) / float64(gross)
	}
	if rules == nil {
		c.Notes = append(c.Notes, "no -ops file: every kernel is its own op, so kernels that differ in name between the captures do not join")
	}
	if b.Window != t.Window {
		c.Notes = append(c.Notes, fmt.Sprintf("base window is the %s and target window is the %s, so the windows need not hold the same work", b.Window, t.Window))
	}
	if b.UnresolvedNanos > 0 || t.UnresolvedNanos > 0 {
		c.OpStatus = "UNREAD"
		c.Ops = nil
		c.FamilyCountDiff = nil
		c.MissingWork = nil
		c.Registers = nil
		c.Replacements = nil
		c.Groups = nil
		c.Combines = nil
		c.AutoFusions = nil
		c.Stages = nil
		c.StageEntries = nil
		c.UnmatchedShare = 0
		c.Notes = append(c.Notes, "graph replay hides the kernel census and missing-work counts; capture with --graph-trace=node to compare kernel launches")
	}
	return c, nil
}

type CompareUnmatchedKernelTime struct {
	BaseNanos   int64 `json:"base_ns"`
	TargetNanos int64 `json:"target_ns"`
}

func (c *Comparison) term(name string) GapIntDelta {
	for _, t := range c.Terms {
		if t.Name == name {
			return t
		}
	}
	return GapIntDelta{Name: name}
}

// checkWindow checks the integer partition before computing any averages.
func (s *CompareSide) checkWindow() error {
	var ops int64
	for _, o := range s.ops {
		ops += o.exclusive
	}
	if ops != s.KernelNanos {
		return fmt.Errorf("ops exclusive %d ns != kernel exclusive %d ns", ops, s.KernelNanos)
	}
	sum := ops + s.MemcpyNanos + s.MemsetNanos + s.IdleNanos + s.UnresolvedNanos
	if sum != s.WindowNanos {
		return fmt.Errorf("window %d ns != ops %d + memcpy %d + memset %d + idle %d + unresolved %d = %d ns",
			s.WindowNanos, ops, s.MemcpyNanos, s.MemsetNanos, s.IdleNanos, s.UnresolvedNanos, sum)
	}
	return nil
}

// checkIdentity reports an error unless each window is exactly the sum of its
// parts, on each side and in the deltas. The ops rows are summed as joined, so
// a row lost or duplicated by the join fails here too.
func checkIdentity(c *Comparison) error {
	if err := c.Base.checkWindow(); err != nil {
		return fmt.Errorf("base: %w", err)
	}
	if err := c.Target.checkWindow(); err != nil {
		return fmt.Errorf("target: %w", err)
	}
	var sum int64
	for _, o := range c.Ops {
		sum += o.DeltaExclusiveNanos
	}
	for _, name := range []string{"memcpy", "memset", "idle", "unresolved"} {
		sum += c.term(name).Delta
	}
	if w := c.term("window").Delta; sum != w {
		return fmt.Errorf("Δwindow %d ns != Σ of its terms %d ns", w, sum)
	}
	if c.Stages == nil {
		return nil
	}
	var base, target int64
	for _, st := range c.Stages {
		base += st.BaseExclusiveNanos
		target += st.TargetExclusiveNanos
	}
	if base != c.Base.KernelNanos || target != c.Target.KernelNanos {
		return fmt.Errorf("stages exclusive %d, %d ns != kernel exclusive %d, %d ns", base, target, c.Base.KernelNanos, c.Target.KernelNanos)
	}
	if err := checkCells(c); err != nil {
		return err
	}
	if c.StageEntries == nil {
		return nil
	}
	base, target = 0, 0
	for _, e := range c.StageEntries {
		base += e.BaseExclusiveNanos
		target += e.TargetExclusiveNanos
	}
	if base != c.Base.KernelNanos || target != c.Target.KernelNanos {
		return fmt.Errorf("stage entries exclusive %d, %d ns != kernel exclusive %d, %d ns", base, target, c.Base.KernelNanos, c.Target.KernelNanos)
	}
	return nil
}

// checkCells reports an error unless the ops within each stage row sum to
// the row and, over the rows, to each op's row of c.Ops. It checks the
// per-entry rows too when there are any. Rows without ops pass only when no
// row has them.
func checkCells(c *Comparison) error {
	var stages, entries []cellRow
	for _, st := range c.Stages {
		stages = append(stages, cellRow{st.Stage, st.BaseExclusiveNanos, st.TargetExclusiveNanos, st.Ops})
	}
	for _, e := range c.StageEntries {
		entries = append(entries, cellRow{fmt.Sprintf("%s entry %d", e.Stage, e.Entry), e.BaseExclusiveNanos, e.TargetExclusiveNanos, e.Ops})
	}
	if err := checkCellRows(stages, c.Ops); err != nil {
		return err
	}
	return checkCellRows(entries, c.Ops)
}

// cellRow is a stage row, or a stage entry row, and its ops.
type cellRow struct {
	name         string
	base, target int64
	ops          []CompareOp
}

func checkCellRows(rows []cellRow, ops []CompareOp) error {
	if !slices.ContainsFunc(rows, func(r cellRow) bool { return r.ops != nil }) {
		return nil
	}
	byOp := make(map[string][2]int64)
	for _, r := range rows {
		var base, target int64
		for _, o := range r.ops {
			base += o.BaseExclusiveNanos
			target += o.TargetExclusiveNanos
			s := byOp[o.Op]
			byOp[o.Op] = [2]int64{s[0] + o.BaseExclusiveNanos, s[1] + o.TargetExclusiveNanos}
		}
		if base != r.base || target != r.target {
			return fmt.Errorf("stage %s: ops exclusive %d, %d ns != its exclusive %d, %d ns", r.name, base, target, r.base, r.target)
		}
	}
	for _, o := range ops {
		if s := byOp[o.Op]; s != [2]int64{o.BaseExclusiveNanos, o.TargetExclusiveNanos} {
			return fmt.Errorf("op %s: exclusive over stages %d, %d ns != its exclusive %d, %d ns", o.Op, s[0], s[1], o.BaseExclusiveNanos, o.TargetExclusiveNanos)
		}
		delete(byOp, o.Op)
	}
	for op := range byOp {
		return fmt.Errorf("op %s is charged within stages but has no row", op)
	}
	return nil
}

// joinStageEntries pairs the entries of each side by position. stages is
// the joined per-stage rows, whose entry counts must agree on both sides,
// except for kernels before the first boundary, which either side may lack.
// With cells, each row carries its ops.
func joinStageEntries(stages []CompareStage, base, target []*stageTotals, cells bool) ([]CompareStageEntry, error) {
	for _, st := range stages {
		if st.Stage != stageUnstarted && st.BaseEntries != st.TargetEntries {
			return nil, fmt.Errorf("stage %s began %d times in base and %d in target: -stage-entries cannot pair its entries", st.Stage, st.BaseEntries, st.TargetEntries)
		}
	}
	var rows []CompareStageEntry
	row := func(stage string, entry int, b, t *stageTotals) {
		var ops []CompareOp
		if cells {
			ops = joinOps(b.ops, t.ops, nil, nil)
		}
		rows = append(rows, CompareStageEntry{
			Stage:                stage,
			Entry:                entry,
			BaseLaunches:         b.launches,
			TargetLaunches:       t.launches,
			BaseExclusiveNanos:   b.exclusive,
			TargetExclusiveNanos: t.exclusive,
			DeltaExclusiveNanos:  t.exclusive - b.exclusive,
			BaseSummedNanos:      b.summed,
			TargetSummedNanos:    t.summed,
			Ops:                  ops,
		})
	}
	unstarted := func(es []*stageTotals) (*stageTotals, []*stageTotals) {
		if len(es) > 0 && es[0].stage == stageUnstarted {
			return es[0], es[1:]
		}
		return &stageTotals{}, es
	}
	bu, base := unstarted(base)
	tu, target := unstarted(target)
	if bu.entries+tu.entries > 0 {
		row(stageUnstarted, 0, bu, tu)
	}
	if len(base) != len(target) {
		return nil, fmt.Errorf("base entered %d stages and target %d", len(base), len(target))
	}
	seen := make(map[string]int)
	for i, b := range base {
		t := target[i]
		if b.stage != t.stage {
			return nil, fmt.Errorf("stage entry %d is %s in base and %s in target", i, b.stage, t.stage)
		}
		row(b.stage, seen[b.stage], b, t)
		seen[b.stage]++
	}
	return rows, nil
}

// joinStages lists every stage either side entered, in order. With cells,
// each row carries its ops.
func joinStages(order []string, base, target map[string]*stageTotals, cells bool) []CompareStage {
	var rows []CompareStage
	for _, n := range order {
		b, t := base[n], target[n]
		if b == nil && t == nil {
			continue
		}
		if b == nil {
			b = &stageTotals{}
		}
		if t == nil {
			t = &stageTotals{}
		}
		var ops []CompareOp
		if cells {
			ops = joinOps(b.ops, t.ops, nil, nil)
		}
		rows = append(rows, CompareStage{
			Stage:                n,
			BaseEntries:          b.entries,
			TargetEntries:        t.entries,
			BaseLaunches:         b.launches,
			TargetLaunches:       t.launches,
			BaseExclusiveNanos:   b.exclusive,
			TargetExclusiveNanos: t.exclusive,
			DeltaExclusiveNanos:  t.exclusive - b.exclusive,
			BaseSummedNanos:      b.summed,
			TargetSummedNanos:    t.summed,
			Ops:                  ops,
		})
	}
	return rows
}

// joinOps pairs the op totals of two sides. With launch maps, each row also
// carries its launch configurations and per-launch spread; stage cells pass
// nil, since configurations are compared once per op, not per cell.
func joinOps(base, target map[string]*opTotals, baseLaunches, targetLaunches map[string]*opLaunches) []CompareOp {
	names := make(map[string]bool)
	for n := range base {
		names[n] = true
	}
	for n := range target {
		names[n] = true
	}
	rows := make([]CompareOp, 0, len(names))
	for n := range names {
		b, t := base[n], target[n]
		if b == nil {
			b = &opTotals{}
		}
		if t == nil {
			t = &opTotals{}
		}
		row := CompareOp{
			Op:                   n,
			BaseLaunches:         b.launches,
			TargetLaunches:       t.launches,
			BaseExclusiveNanos:   b.exclusive,
			TargetExclusiveNanos: t.exclusive,
			DeltaExclusiveNanos:  t.exclusive - b.exclusive,
			BaseSummedNanos:      b.summed,
			TargetSummedNanos:    t.summed,
			DeltaSummedNanos:     t.summed - b.summed,
			BaseMeanNanos:        b.mean(),
			TargetMeanNanos:      t.mean(),
			DeltaMeanNanos:       t.mean() - b.mean(),
			LaunchCountChanged:   launchCountChanged(b.launches, t.launches),
			Presence:             presenceOf(b.launches, t.launches),
		}
		if b.launches > 0 && t.launches > 0 {
			// Cross-multiplied, so the ratio of two equal means is exactly 1.
			row.MeanRatio = ratioOf(float64(t.summed)*float64(b.launches), float64(b.summed)*float64(t.launches))
		}
		row.DeltaFromCountNanos = countDelta(b.launches, t.launches, b.exclusive, t.exclusive)
		row.DeltaFromPerLaunchNanos = row.DeltaExclusiveNanos - row.DeltaFromCountNanos
		if baseLaunches != nil {
			bl, tl := baseLaunches[n], targetLaunches[n]
			if bl == nil {
				bl = &opLaunches{}
			}
			if tl == nil {
				tl = &opLaunches{}
			}
			row.ConfigStatus = configStatus(bl, tl)
			row.BaseConfigs = bl.configCounts()
			row.TargetConfigs = tl.configCounts()
			row.BaseUnrecordedConfigs = bl.unrecorded.launches
			row.TargetUnrecordedConfigs = tl.unrecorded.launches
			row.BaseSpread = spreadOf(bl.exclusive)
			row.TargetSpread = spreadOf(tl.exclusive)
			row.BaseMedianNanos = medianNanos(bl.durations)
			row.TargetMedianNanos = medianNanos(tl.durations)
			row.DeltaMedianNanos = row.TargetMedianNanos - row.BaseMedianNanos
			if b.launches > 0 && t.launches > 0 {
				row.MedianRatio = ratioOf(float64(row.TargetMedianNanos), float64(row.BaseMedianNanos))
			}
		}
		rows = append(rows, row)
	}
	sort.Slice(rows, func(i, j int) bool {
		di, dj := abs64(rows[i].DeltaExclusiveNanos), abs64(rows[j].DeltaExclusiveNanos)
		if di != dj {
			return di > dj
		}
		return rows[i].Op < rows[j].Op
	})
	return rows
}

// presenceOf says which captures an op ran in.
func presenceOf(base, target int) string {
	switch {
	case base > 0 && target > 0:
		return "both"
	case base > 0:
		return "base_only"
	}
	return "target_only"
}

// ratioOf returns num/den, or nil when den is not positive.
func ratioOf(num, den float64) *float64 {
	if den <= 0 {
		return nil
	}
	r := num / den
	return &r
}

// perStepOps fills the per-step figures of ops from each side's step count.
// Both are nil without -per-step.
func perStepOps(ops []CompareOp, base, target *StepCount) error {
	if base == nil || target == nil {
		return nil
	}
	for i := range ops {
		o := &ops[i]
		b, err := cudaprof.Stat{Kernel: o.Op, Launches: o.BaseLaunches, SumNanos: o.BaseSummedNanos}.PerStep(base.Steps)
		if err != nil {
			return fmt.Errorf("base: %w", err)
		}
		if base.AcceptedTokens != nil && *base.AcceptedTokens > 0 {
			b = b.WithAcceptedTokens(o.BaseSummedNanos, *base.AcceptedTokens)
		}
		t, err := cudaprof.Stat{Kernel: o.Op, Launches: o.TargetLaunches, SumNanos: o.TargetSummedNanos}.PerStep(target.Steps)
		if err != nil {
			return fmt.Errorf("target: %w", err)
		}
		if target.AcceptedTokens != nil && *target.AcceptedTokens > 0 {
			t = t.WithAcceptedTokens(o.TargetSummedNanos, *target.AcceptedTokens)
		}
		o.BasePerStep, o.TargetPerStep = &b, &t
		if o.Presence == "both" {
			o.PerStepRatio = ratioOf(float64(o.TargetSummedNanos)*float64(base.Steps), float64(o.BaseSummedNanos)*float64(target.Steps))
			if b.NSPerAcceptedToken != nil && t.NSPerAcceptedToken != nil {
				o.PerAcceptedTokenRatio = ratioOf(*t.NSPerAcceptedToken, *b.NSPerAcceptedToken)
			}
		}
	}
	return nil
}

// countDelta returns the part of an op's exclusive delta its launch count
// change explains: the launches gained or lost, each at the base's exclusive
// time per launch, rounded to the nearest nanosecond. When the base never
// ran the op, the whole delta is count.
func countDelta(nb, nt int, xb, xt int64) int64 {
	if nb == 0 {
		return xt - xb
	}
	num, den := int64(nt-nb)*xb, int64(nb)
	if num < 0 {
		return -((-num + den/2) / den)
	}
	return (num + den/2) / den
}

// medianNanos returns the nearest-rank median of ns, or zero when it is empty.
// It sorts ns.
func medianNanos(ns []int64) int64 {
	if len(ns) == 0 {
		return 0
	}
	slices.Sort(ns)
	return cudaprof.NearestRank(ns, 50)
}

func (o *opTotals) mean() int64 {
	if o.launches == 0 {
		return 0
	}
	return o.summed / int64(o.launches)
}

// measureCompareSide refuses a capture whose records are incomplete, picks its
// window, and partitions the window.
func measureCompareSide(cap *cudaprof.Capture, rules opRules, stages stageBoundaries, opts compareOptions) (*CompareSide, error) {
	side, records, err := openCompareSide(cap, opts)
	if err != nil {
		return nil, err
	}
	if err := side.measure(records, rules, stages, opts); err != nil {
		return nil, err
	}
	sel := side.selection()
	inside, _, _, err := sel.Activities(records.Activities)
	if err != nil {
		return nil, err
	}
	if err := side.measureResources(cap, inside, rules, opts); err != nil {
		return nil, err
	}
	if opts.perStep != "" {
		if side.Steps, err = countSteps(opts.perStep, sel, inside, records); err != nil {
			return nil, err
		}
	}
	if side.UnresolvedNanos > 0 && !opts.allowUnresolved {
		return nil, fmt.Errorf("%d ns of graph replay in the window has no kernel-node records, so the per-op census is hidden (graph trace mode %s); capture with --graph-trace=node or graphs disabled, or pass -allow-unresolved for window totals only", side.UnresolvedNanos, side.graphTraceModeString())
	}
	return side, nil
}

// NVML enumerates visible GPUs in its own order. Use a sole device
// when provenance is missing. A module's build target alone does not
// identify the device that ran it.
func compareDevice(cap *cudaprof.Capture, telemetry *gpuTelemetrySummary) (string, string) {
	dev := captureDeviceOf(cap)
	if dev.Name == "" && telemetry != nil && len(telemetry.Devices) == 1 {
		dev.Name = strings.TrimSpace(telemetry.Devices[0].Name)
	}
	var prov deviceProvenance
	if json.Unmarshal(cap.Files["capture-provenance.json"], &prov) == nil && prov.ComputeCapability != "" {
		return dev.Name, prov.ComputeCapability
	}
	if dev.Arch == "" && dev.Name != "" {
		if p, err := devicetable.LookupDeviceName(dev.Name); err == nil {
			dev.Arch = p.Target
		}
	}
	sm := strings.TrimPrefix(devicetable.Normalize(dev.Arch), "sm_")
	if len(sm) < 2 || strings.Trim(sm, "0123456789") != "" {
		return dev.Name, ""
	}
	return dev.Name, sm[:len(sm)-1] + "." + sm[len(sm)-1:]
}

// openCompareSide decodes a capture's journals and selects its window.
func openCompareSide(cap *cudaprof.Capture, opts compareOptions) (*CompareSide, timeline.Records, error) {
	filtered, chosen, err := filterCaptureByRank(cap, opts.rank)
	if err != nil {
		return nil, timeline.Records{}, err
	}
	status, records, partial, err := decodeCaptureRecords(filtered, opts.maxRecords, opts.journalBytes, opts.allowPartial)
	if err != nil {
		return nil, timeline.Records{}, err
	}
	side := &CompareSide{PhaseIndex: -1, Process: chosen.Process, Rank: chosen.Label, TargetEnd: targetEndNote(status), Partial: partial}
	if records.Activities, side.SetAside, err = dropSetAside(status.Metrics, records.Activities, opts.includeSampled); err != nil {
		return nil, timeline.Records{}, err
	}
	side.Device, side.ComputeCapability = compareDevice(filtered, status.GPUTelemetry)
	side.GraphTraceMode, _ = captureGraphTraceMode(status.Capability)
	side.Memsets = captureMemsets(status.Capability)
	side.AgentRevision = agentRevision(status.Capability)
	var made struct {
		Producer producerIdentity `json:"producer"`
	}
	if len(status.Capability) > 0 && json.Unmarshal(status.Capability, &made) == nil {
		side.CudaprofRevision = made.Producer.Revision
	}
	if opts.window != nil {
		if opts.phase >= 0 || opts.warmup != nil || opts.iterations != nil {
			return nil, timeline.Records{}, errors.New("-window is exclusive with -phase, the warmup flags and the iteration flags")
		}
		if err := side.selectNamedWindow(status, records, *opts.window); err != nil {
			return nil, timeline.Records{}, err
		}
	} else if err := side.selectWindow(status.PhaseReceipt, opts.phase, records); err != nil {
		return nil, timeline.Records{}, err
	}
	if opts.warmup != nil {
		if err := side.cutWarmup(records, *opts.warmup); err != nil {
			return nil, timeline.Records{}, err
		}
	}
	if opts.iterations != nil {
		if err := side.cutIterations(records, *opts.iterations); err != nil {
			return nil, timeline.Records{}, err
		}
	}
	return side, records, nil
}

// selectWindow takes the window from the phase receipt, or from the device
// span of the whole capture when there is no qualified receipt.
func (s *CompareSide) selectWindow(r *capturePhaseReceipt, phase int, records timeline.Records) error {
	top := r
	switch {
	case r != nil && len(r.Phases) > 0:
		if phase < 0 {
			return fmt.Errorf("capture has %d phases; select one with -phase", len(r.Phases))
		}
		if phase >= len(r.Phases) {
			return fmt.Errorf("-phase %d out of range: capture has %d phases", phase, len(r.Phases))
		}
		r = &r.Phases[phase]
	case r != nil && r.Status == "MEASURED":
		if phase > 0 {
			return fmt.Errorf("-phase %d out of range: capture has 1 phase", phase)
		}
		phase = 0
	default:
		if phase >= 0 {
			return fmt.Errorf("-phase %d out of range: capture has no qualified phase (%s)", phase, r)
		}
		s.Window = "capture span"
		s.Clocks = &compareClocks{NotRecorded: "the window is not a capture range"}
		s.WindowNote = fmt.Sprintf("phase receipt %s; window is first to last device activity", r)
		first := true
		for _, a := range append(records.Activities, records.Graphs...) {
			if activityClass(a.Subtype) < 0 && a.Subtype != "graph_trace" {
				continue
			}
			if first || a.Start < s.StartTimestamp {
				s.StartTimestamp = a.Start
			}
			if first || a.End > s.StopTimestamp {
				s.StopTimestamp = a.End
			}
			first = false
		}
		if first {
			return errors.New("capture holds no device activity")
		}
		return nil
	}
	s.Window, s.PhaseIndex = "phase", phase
	s.StartTimestamp, s.StopTimestamp = int64(r.StartTimestamp), int64(r.StopTimestamp)
	s.Clocks = rangeClocks(top.Edges, r.StartTimestamp, r.StopTimestamp)
	return nil
}

// cutWarmup moves the window's start to the first activity of its steady
// state, chosen by steadyActivities from the device records inside the
// window. A record that began before the new start is then an edge
// straddler or outside the window, so the prologue drops out of every total.
func (s *CompareSide) cutWarmup(records timeline.Records, opts gapOptions) error {
	var until *regexp.Regexp
	if opts.warmupUntil != "" {
		re, err := regexp.Compile(opts.warmupUntil)
		if err != nil {
			return fmt.Errorf("warmup kernel pattern: %w", err)
		}
		until = re
	}
	var acts []timeline.Activity
	for _, a := range records.Activities {
		if activityClass(a.Subtype) < 0 || a.End < a.Start || a.Start < s.StartTimestamp || a.End > s.StopTimestamp {
			continue
		}
		acts = append(acts, a)
	}
	if len(acts) == 0 {
		return s.emptyTimingWindow()
	}
	sort.SliceStable(acts, func(i, j int) bool {
		if acts[i].Start != acts[j].Start {
			return acts[i].Start < acts[j].Start
		}
		return acts[i].End < acts[j].End
	})
	s.Warmup = describeWarmup(opts)
	steady := cudaprof.Steady(acts, int64(opts.warmupMS*1e6), until)
	if len(steady) == 0 {
		return fmt.Errorf("no steady state in the window [%d,%d): the warmup (%s) never ended", s.StartTimestamp, s.StopTimestamp, s.Warmup)
	}
	s.WarmupNanos = steady[0].Start - s.StartTimestamp
	s.StartTimestamp = steady[0].Start
	return nil
}

func (s *CompareSide) emptyTimingWindow() error {
	lo, hi := s.StartTimestamp, s.StopTimestamp
	if s.SetAside.removedIn(s.selection()) {
		return fmt.Errorf("no timing activity remains inside the window [%d,%d) after hardware-counter set-aside; recapture with --metrics=off for workload timing", lo, hi)
	}
	return fmt.Errorf("no kernel, memcpy or memset lies inside the window [%d,%d)", lo, hi)
}

func activityClass(subtype string) int {
	switch subtype {
	case "kernel":
		return classKernel
	case "memcpy":
		return classMemcpy
	case "memset":
		return classMemset
	}
	return -1
}

// compareRecord is one device record inside the window.
type compareRecord struct {
	start, end  int64
	class       int
	op          string
	key         string // the kernel's match key, which stage boundaries test
	corr        uint32 // correlation id of the launch's host API record
	runtimeCorr uint32
	journal     string
	graphID     uint32
	graphNodeID uint64
	combine     int    // index of the combine row that takes it, or -1
	member      string // what it counts as in that row

	config      LaunchConfig
	configKnown bool
}

// measure partitions the window. Device records count only when they fall
// entirely inside it and graph replay envelopes are clipped to it, the rule
// measurePhase applies to the phase receipt.
func (s *CompareSide) measure(records timeline.Records, rules opRules, stages stageBoundaries, opts compareOptions) error {
	lo, hi := s.StartTimestamp, s.StopTimestamp
	sel := s.selection()
	s.WindowNanos = sel.Nanos()
	aside := s.SetAside.within(sel)
	asideNanos := int64(timeline.Union(aside))
	if s.SetAside != nil {
		s.SetAside.WindowNanos = asideNanos
		s.WindowNanos -= asideNanos
	}
	s.ops = make(map[string]*opTotals)
	s.launches = make(map[string]*opLaunches)
	s.kernels = make(map[string]map[string]*opTotals)
	s.families = make(map[string]*familyTotals)
	used := make([]bool, len(rules))
	cs := &combineSet{combines: opts.combines, functors: make(map[string]string)}
	if len(opts.combines) > 0 {
		s.combines = make([]*combineTotals, len(opts.combines))
	}
	for i, c := range opts.combines {
		s.combines[i] = &combineTotals{members: make(map[combineMember]*opTotals), termHits: make([]int, len(c.Terms))}
	}
	var recs []compareRecord
	hasShapes := rules.hasShapes()
	for _, a := range records.Activities {
		class := activityClass(a.Subtype)
		if class < 0 || a.End < a.Start {
			continue
		}
		if p := sel.Place(a.Start, a.End); p != cudaprof.Inside {
			if p == cudaprof.Straddler {
				s.EdgeStraddlers++
			}
			continue
		}
		r := compareRecord{start: a.Start, end: a.End, class: class, combine: -1}
		addFamilyActivity(s.families, a, opts.familyMap)
		switch class {
		case classKernel:
			key := opKey(a.Name, opts.templates)
			var shape launchShape
			if hasShapes {
				shape = shapeOf(a)
			}
			op, rule := rules.kernelOpShape(key, shape)
			if opts.opsCheck {
				if s.ruleLaunches == nil {
					s.ruleLaunches = make(map[opLaunchKey]int)
				}
				s.ruleLaunches[opLaunchKey{key, shape}]++
			}
			if rule >= 0 {
				used[rule] = true
			}
			t := s.ops[op]
			if t == nil {
				t = &opTotals{}
				s.ops[op] = t
			}
			t.launches++
			t.summed += a.End - a.Start
			r.op, r.key, r.corr = op, key, a.Correlation
			r.runtimeCorr, r.journal, r.graphID, r.graphNodeID = a.RuntimeCorrelation, a.Journal, a.GraphID, a.GraphNodeID
			if len(cs.combines) > 0 {
				functor := cs.functor(a.Name)
				i, err := cs.claim(op, functor, key)
				if err != nil {
					return err
				}
				if i >= 0 {
					cs.combines[i].termHits(s.combines[i].termHits, op, functor, key)
					r.combine, r.member = i, key
					if functor != "" {
						r.member = functor
					}
				}
			}
			r.config, r.configKnown = launchConfigOf(a)
			s.KernelCount++
		case classMemcpy:
			s.MemcpyCount++
			s.MemcpyBytes += a.Bytes
			if s.MemcpyKinds == nil {
				s.MemcpyKinds = make(map[string]int)
			}
			s.MemcpyKinds[strings.TrimPrefix(cupti.ActivityMemcpyKind(a.CopyKind).String(), "ActivityMemcpyKind")]++
		case classMemset:
			s.MemsetCount++
		}
		recs = append(recs, r)
	}
	for i, r := range rules {
		if !used[i] {
			s.UnusedRules = append(s.UnusedRules, r)
		}
	}
	if len(recs) == 0 {
		return s.emptyTimingWindow()
	}
	sort.SliceStable(recs, func(i, j int) bool {
		if recs[i].start != recs[j].start {
			return recs[i].start < recs[j].start
		}
		return recs[i].end < recs[j].end
	})
	owned := partitionBusy(recs)
	if stages != nil {
		s.stageEntries = stages.assign(recs, owned)
		s.stages = byStage(s.stageEntries)
	}
	if opts.by != "" {
		s.groups = s.assignGroups(recs, owned, records, opts.by)
	}
	if opts.autoOps {
		s.autoScopes = extractAutoScopes(recs, owned, records)
	}
	busy := make([]timeline.Interval, len(recs))
	first, last := recs[0].start, recs[0].end
	for i, r := range recs {
		busy[i] = timeline.Interval{Start: uint64(r.start), End: uint64(r.end)}
		last = max(last, r.end)
		switch r.class {
		case classKernel:
			s.ops[r.op].exclusive += owned[i]
			s.KernelNanos += owned[i]
			l := s.launches[r.op]
			if l == nil {
				l = &opLaunches{configs: make(map[LaunchConfig]opTotals)}
				s.launches[r.op] = l
			}
			l.exclusive = append(l.exclusive, owned[i])
			l.durations = append(l.durations, r.end-r.start)
			byKey := s.kernels[r.op]
			if byKey == nil {
				byKey = make(map[string]*opTotals)
				s.kernels[r.op] = byKey
			}
			k := byKey[r.key]
			if k == nil {
				k = &opTotals{}
				byKey[r.key] = k
			}
			k.launches++
			k.exclusive += owned[i]
			k.summed += r.end - r.start
			if r.combine >= 0 {
				c := s.combines[r.combine]
				c.launches++
				c.exclusive += owned[i]
				c.summed += r.end - r.start
				m := combineMember{r.op, r.member}
				mt := c.members[m]
				if mt == nil {
					mt = &opTotals{}
					c.members[m] = mt
				}
				mt.launches++
				mt.exclusive += owned[i]
				mt.summed += r.end - r.start
			}
			if r.configKnown {
				c := l.configs[r.config]
				c.launches++
				c.summed += r.end - r.start
				c.exclusive += owned[i]
				l.configs[r.config] = c
			} else {
				l.unrecorded.launches++
				l.unrecorded.summed += r.end - r.start
				l.unrecorded.exclusive += owned[i]
				s.UnrecordedConfigs++
			}
		case classMemcpy:
			s.MemcpyNanos += owned[i]
		case classMemset:
			s.MemsetNanos += owned[i]
		}
	}
	s.BusyNanos = int64(timeline.Union(busy))
	if parts := s.KernelNanos + s.MemcpyNanos + s.MemsetNanos; parts != s.BusyNanos {
		return fmt.Errorf("partition charged %d ns, but the busy union is %d ns", parts, s.BusyNanos)
	}
	var replays []timeline.Interval
	for _, g := range records.Graphs {
		for _, p := range sel.Intersect(g.Start, g.End) {
			replays = append(replays, timeline.Interval{Start: uint64(p.Start), End: uint64(p.End)})
		}
	}
	// No record touches an interval set aside, so what the busy time and
	// the replays cover outside those intervals is the union of all three
	// less the intervals.
	covered := int64(timeline.Union(append(append(busy, replays...), aside...))) - asideNanos
	s.UnresolvedNanos = covered - s.BusyNanos
	s.IdleNanos = s.WindowNanos - covered
	s.LeadInNanos, s.TailNanos = first-lo, hi-last
	return nil
}

// partitionBusy returns the time each record owns. recs must be sorted by
// start. Every instant covered by at least one record is owned by exactly one:
// the one of lowest class, and among those the one with the lowest index, which
// is the earliest started. The result therefore sums to the union of recs.
func partitionBusy(recs []compareRecord) []int64 {
	bounds := make([]int64, 0, 2*len(recs))
	for _, r := range recs {
		bounds = append(bounds, r.start, r.end)
	}
	sort.Slice(bounds, func(i, j int) bool { return bounds[i] < bounds[j] })
	owned := make([]int64, len(recs))
	var active []int
	next := 0
	for i := 0; i+1 < len(bounds); i++ {
		t, u := bounds[i], bounds[i+1]
		if t == u {
			continue
		}
		kept := active[:0]
		for _, j := range active {
			if recs[j].end > t {
				kept = append(kept, j)
			}
		}
		active = kept
		for ; next < len(recs) && recs[next].start <= t; next++ {
			if recs[next].end > t {
				active = append(active, next)
			}
		}
		if len(active) == 0 {
			continue
		}
		owner := active[0]
		for _, j := range active[1:] {
			if recs[j].class < recs[owner].class || recs[j].class == recs[owner].class && j < owner {
				owner = j
			}
		}
		owned[owner] += u - t
	}
	return owned
}

func abs64(n int64) int64 {
	if n < 0 {
		return -n
	}
	return n
}

func (c *Comparison) write(w io.Writer) error {
	if err := c.writeBody(w); err != nil {
		return err
	}
	return c.writeOpsCheck(w)
}

func (c *Comparison) writeBody(w io.Writer) error {
	b, t := c.Base, c.Target
	if c.Partial {
		fmt.Fprintln(w, "PARTIAL COMPARISON: missing records can skew figures such as idle time and deltas")
		for _, r := range b.Partial {
			fmt.Fprintf(w, "  base: %s\n", r)
		}
		for _, r := range t.Partial {
			fmt.Fprintf(w, "  target: %s\n", r)
		}
	}
	if b.Isolation != nil && t.Isolation != nil {
		fmt.Fprintln(w, "base isolation:")
		printIsolation(w, *b.Isolation)
		fmt.Fprintln(w, "target isolation:")
		printIsolation(w, *t.Isolation)
	}
	fmt.Fprintf(w, "base    %s\n        %s\n", b.Capture, b.windowLine())
	fmt.Fprintf(w, "target  %s\n        %s\n", t.Capture, t.windowLine())
	if err := writeClocks(w, b.Clocks, t.Clocks); err != nil {
		return err
	}
	for _, n := range c.Notes {
		fmt.Fprintf(w, "note: %s\n", n)
	}
	fmt.Fprintf(w, "Validity:\n%s", c.Validity.FormatLines("  "))
	for _, mw := range c.MissingWork {
		fmt.Fprintf(w, "\nREAD FIRST [%s]: %s\n", mw.Rule, mw.Finding)
		if mw.ActionableRecommendation != "" {
			fmt.Fprintf(w, "  recommendation: %s\n", mw.ActionableRecommendation)
		}
	}
	fmt.Fprintln(w)

	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', tabwriter.AlignRight)
	fmt.Fprintln(tw, "ns\tbase\ttarget\tdelta\t")
	for _, d := range c.Terms {
		name := d.Name
		switch name {
		case "kernel", "memcpy", "memset":
			name = "  " + name + " (exclusive)"
		case "lead_in":
			name = "lead-in (to first activity)"
		case "tail":
			name = "tail (after last activity)"
		}
		fmt.Fprintf(tw, "%s\t%d\t%d\t%+d\t\n", name, d.Base, d.Target, d.Delta)
	}
	if err := tw.Flush(); err != nil {
		return err
	}
	fmt.Fprintln(w)
	fmt.Fprintf(w, "memcpy: count %d -> %d, bytes %d -> %d, kinds %s -> %s\n",
		b.MemcpyCount, t.MemcpyCount, b.MemcpyBytes, t.MemcpyBytes, formatKinds(b.MemcpyKinds), formatKinds(t.MemcpyKinds))
	fmt.Fprintln(w, "memcpy synchronous/pageable/legacy-stream: UNREAD (records carry copy kind and stream id only)")
	fmt.Fprintf(w, "memset: count %d -> %d\n", b.MemsetCount, t.MemsetCount)
	if b.EdgeStraddlers+t.EdgeStraddlers > 0 {
		fmt.Fprintf(w, "records crossing a phase edge, excluded: %d -> %d\n", b.EdgeStraddlers, t.EdgeStraddlers)
	}
	fmt.Fprintln(w)

	fmt.Fprint(w, c.identity())
	if c.OpStatus != "MEASURED" {
		fmt.Fprintln(w, "per-op: UNREAD (graph replay hides the per-op census)")
		return nil
	}
	if coverage := c.UnmatchedKernelTime; coverage != nil {
		fmt.Fprintf(w, "op mapping: unmatched exclusive kernel time, base %d of %d ns, target %d of %d ns\n",
			coverage.BaseNanos, b.KernelNanos, coverage.TargetNanos, t.KernelNanos)
		fmt.Fprintf(w, "unmatched delta: %.1f%% of Σ|Δ| over the identity's terms\n", 100*c.UnmatchedShare)
	}
	fmt.Fprintln(w)

	fmt.Fprintln(w, "per op, ns. exclusive: each busy instant charged once (kernel > memcpy > memset, then earliest start); it sums to busy.")
	fmt.Fprintln(w, "Δ split: Δ exclusive = count (launches gained or lost at the base's exclusive per launch) + per-launch (the rest).")
	fmt.Fprintln(w, "mean, median: raw launch duration; summed: raw durations added up, so overlapping launches count more than once.")
	fmt.Fprintln(w, "config: launch configuration (grid, block, dynamic shared memory) SAME, CHANGED, UNREAD (not recorded) or ONE_SIDED.")
	tw = tabwriter.NewWriter(w, 0, 0, 2, ' ', tabwriter.AlignRight)
	fmt.Fprintln(tw, "launches\t\texclusive\t\t\tΔ split\t\tmean\t\t\tmedian\t\tsummed\t\t")
	fmt.Fprintln(tw, "base\ttarget\tbase\ttarget\tΔ\tcount\tper-launch\tbase\ttarget\tΔ\tbase\ttarget\tΔ\tconfig\t  op")
	for _, o := range c.Ops {
		fmt.Fprintf(tw, "%d\t%d\t%d\t%d\t%+d\t%+d\t%+d\t%d\t%d\t%+d\t%d\t%d\t%+d\t%s\t  %s\n",
			o.BaseLaunches, o.TargetLaunches,
			o.BaseExclusiveNanos, o.TargetExclusiveNanos, o.DeltaExclusiveNanos,
			o.DeltaFromCountNanos, o.DeltaFromPerLaunchNanos,
			o.BaseMeanNanos, o.TargetMeanNanos, o.DeltaMeanNanos,
			o.BaseMedianNanos, o.TargetMedianNanos, o.DeltaSummedNanos,
			o.ConfigStatus, o.Op)
	}
	if err := tw.Flush(); err != nil {
		return err
	}
	if err := c.writeRatios(w); err != nil {
		return err
	}
	if err := c.writeLaunches(w); err != nil {
		return err
	}
	if err := writeFamilyCountDiff(w, c.FamilyCountDiff, compareSideSteps(b), compareSideSteps(t)); err != nil {
		return err
	}
	if err := c.Registers.write(w); err != nil {
		return err
	}
	if err := c.writeReplacements(w); err != nil {
		return err
	}
	if err := c.writeCombines(w); err != nil {
		return err
	}
	if err := c.writeAutoFusions(w); err != nil {
		return err
	}
	if err := c.writeGroups(w); err != nil {
		return err
	}
	if c.Stages == nil {
		return nil
	}
	fmt.Fprintln(w)
	fmt.Fprintln(w, "per stage, ns. exclusive as above; it sums to kernel exclusive. entries: how often the stage began.")
	tw = tabwriter.NewWriter(w, 0, 0, 2, ' ', tabwriter.AlignRight)
	fmt.Fprintln(tw, "entries\t\tlaunches\t\texclusive\t\t\tsummed\t\t")
	fmt.Fprintln(tw, "base\ttarget\tbase\ttarget\tbase\ttarget\tdelta\tbase\ttarget\t  stage")
	for _, st := range c.Stages {
		fmt.Fprintf(tw, "%d\t%d\t%d\t%d\t%d\t%d\t%+d\t%d\t%d\t  %s\n",
			st.BaseEntries, st.TargetEntries, st.BaseLaunches, st.TargetLaunches,
			st.BaseExclusiveNanos, st.TargetExclusiveNanos, st.DeltaExclusiveNanos,
			st.BaseSummedNanos, st.TargetSummedNanos, st.Stage)
	}
	if err := tw.Flush(); err != nil {
		return err
	}
	if c.StageEntries == nil {
		return nil
	}
	fmt.Fprintln(w)
	fmt.Fprintln(w, "per stage entry, ns. entry i is the stage's (i+1)th beginning; a stage's entries sum to its row above.")
	tw = tabwriter.NewWriter(w, 0, 0, 2, ' ', tabwriter.AlignRight)
	fmt.Fprintln(tw, "launches\t\texclusive\t\t\tsummed\t\t\t")
	fmt.Fprintln(tw, "base\ttarget\tbase\ttarget\tdelta\tbase\ttarget\tentry\t  stage")
	for _, e := range c.StageEntries {
		fmt.Fprintf(tw, "%d\t%d\t%d\t%d\t%+d\t%d\t%d\t%d\t  %s\n",
			e.BaseLaunches, e.TargetLaunches,
			e.BaseExclusiveNanos, e.TargetExclusiveNanos, e.DeltaExclusiveNanos,
			e.BaseSummedNanos, e.TargetSummedNanos, e.Entry, e.Stage)
	}
	return tw.Flush()
}

// writeRatios prints each op's time per launch, and per step under
// -per-step, as target over base, in the order of the per-op table.
func (c *Comparison) writeRatios(w io.Writer) error {
	steps := c.Base.Steps != nil && c.Target.Steps != nil
	fmt.Fprintln(w, "\ntime per launch, target over base. ratio: below 1 the target is faster per launch; launching more or fewer")
	fmt.Fprintln(w, "times does not move it, and is priced in its own table below. only: the op ran in that capture alone, so it has no ratio.")
	head1, head2 := "launches\t\tmean\t\t\tmedian\t\t\t", "base\ttarget\tbase\ttarget\tratio\tbase\ttarget\tratio\t"
	hasAccTok := steps && ((c.Base.Steps.AcceptedTokens != nil && *c.Base.Steps.AcceptedTokens > 0) ||
		(c.Target.Steps.AcceptedTokens != nil && *c.Target.Steps.AcceptedTokens > 0))
	if steps {
		fmt.Fprintf(w, "steps: base %d (%s), target %d (%s); /step divides summed ns by them, * marks a launch count that is not a multiple of the steps.\n",
			c.Base.Steps.Steps, c.Base.Steps.Source, c.Target.Steps.Steps, c.Target.Steps.Source)
		head1 += "launches/step\t\tns/step\t\t\t"
		head2 += "base\ttarget\tbase\ttarget\tratio\t"
		if hasAccTok {
			head1 += "ns/acc_tok\t\t\t"
			head2 += "base\ttarget\tratio\t"
		}
	}
	ratio := func(r *float64) string {
		if r == nil {
			return "-"
		}
		return strconv.FormatFloat(*r, 'f', 3, 64)
	}
	accTokCell := func(p *cudaprof.PerStep) string {
		if p == nil || p.NSPerAcceptedToken == nil {
			return "-"
		}
		return strconv.FormatFloat(*p.NSPerAcceptedToken, 'f', 1, 64)
	}
	perStep := func(p *cudaprof.PerStep) (launches, ns string) {
		launches = strconv.FormatFloat(p.Launches, 'g', 6, 64)
		if !p.Whole {
			launches += "*"
		}
		return launches, strconv.FormatFloat(p.SumNanos, 'f', 1, 64)
	}
	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', tabwriter.AlignRight)
	fmt.Fprintln(tw, head1+"\t")
	fmt.Fprintln(tw, head2+"only\t  op")
	for _, o := range c.Ops {
		fmt.Fprintf(tw, "%d\t%d\t%d\t%d\t%s\t%d\t%d\t%s\t", o.BaseLaunches, o.TargetLaunches,
			o.BaseMeanNanos, o.TargetMeanNanos, ratio(o.MeanRatio), o.BaseMedianNanos, o.TargetMedianNanos, ratio(o.MedianRatio))
		if steps {
			bl, bn := perStep(o.BasePerStep)
			tl, tn := perStep(o.TargetPerStep)
			fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%s\t", bl, tl, bn, tn, ratio(o.PerStepRatio))
			if hasAccTok {
				fmt.Fprintf(tw, "%s\t%s\t%s\t", accTokCell(o.BasePerStep), accTokCell(o.TargetPerStep), ratio(o.PerAcceptedTokenRatio))
			}
		}
		only := map[string]string{"both": "-", "base_only": "base", "target_only": "target"}[o.Presence]
		fmt.Fprintf(tw, "%s\t  %s\n", only, o.Op)
	}
	return tw.Flush()
}

// identity returns the two lines stating the identity and its deltas.
func (c *Comparison) identity() string {
	rest := fmt.Sprintf("%+d %+d %+d %+d", c.term("memcpy").Delta, c.term("memset").Delta, c.term("idle").Delta, c.term("unresolved").Delta)
	if c.OpStatus != "MEASURED" {
		return fmt.Sprintf("identity: Δwindow = Δkernel + Δmemcpy + Δmemset + Δidle + Δunresolved\n          %+d = %+d %s (exact)\n",
			c.term("window").Delta, c.term("kernel").Delta, rest)
	}
	var named, unmatched int64
	for _, o := range c.Ops {
		if o.Op == unmatchedOp {
			unmatched = o.DeltaExclusiveNanos
			continue
		}
		named += o.DeltaExclusiveNanos
	}
	return fmt.Sprintf("identity: Δwindow = ΣΔop + Δunmatched + Δmemcpy + Δmemset + Δidle + Δunresolved\n          %+d = %+d %+d %s (exact)\n",
		c.term("window").Delta, named, unmatched, rest)
}

func (s *CompareSide) windowLine() string {
	line := fmt.Sprintf("window: %s [%d,%d)", s.Window, s.StartTimestamp, s.StopTimestamp)
	if s.PhaseIndex >= 0 {
		line = fmt.Sprintf("window: phase %d [%d,%d)", s.PhaseIndex, s.StartTimestamp, s.StopTimestamp)
	}
	if s.Device != "" || s.ComputeCapability != "" {
		line += fmt.Sprintf("  device %q cc %s", s.Device, s.ComputeCapability)
	}
	line += "  graph trace " + s.graphTraceModeString()
	if s.Warmup != "" {
		line += fmt.Sprintf("\n        warmup: %d ns cut, %s", s.WarmupNanos, s.Warmup)
	}
	if s.WindowNote != "" {
		line += "\n        " + s.WindowNote
	}
	if s.Process != 0 || s.Rank != "" {
		line += fmt.Sprintf("\n        process: %s", formatSelectedRank(s.Process, s.Rank))
	}
	if s.TargetEnd != "" {
		line += "\n        " + s.TargetEnd
	}
	return line
}

func (s *CompareSide) graphTraceModeString() string {
	if s.GraphTraceMode == "" {
		return "UNREAD"
	}
	return string(s.GraphTraceMode)
}

func formatKinds(kinds map[string]int) string {
	if len(kinds) == 0 {
		return "none"
	}
	names := make([]string, 0, len(kinds))
	for k := range kinds {
		names = append(names, k)
	}
	sort.Strings(names)
	parts := make([]string, len(names))
	for i, k := range names {
		parts[i] = fmt.Sprintf("%s=%d", k, kinds[k])
	}
	return strings.Join(parts, ",")
}

// compareSpreadOps is how many ops, largest |Δ| first, the text spread table
// lists. JSON gives the spread of every op.
const compareSpreadOps = 10

// writeLaunches writes the launch configuration summary and changes, the
// launch count changes, and the spread of the ops of largest |Δ|.
func (c *Comparison) writeLaunches(w io.Writer) error {
	status := make(map[string]int)
	for _, o := range c.Ops {
		status[o.ConfigStatus]++
	}
	fmt.Fprintf(w, "\nlaunch configuration: %d ops SAME, %d CHANGED, %d UNREAD (not recorded), %d ONE_SIDED\n",
		status[configSame], status[configChanged], status[configUnread], status[configOneSided])
	for _, o := range c.Ops {
		if o.ConfigStatus != configChanged {
			continue
		}
		fmt.Fprintf(w, "CHANGED %s\n", o.Op)
		for _, cc := range o.BaseConfigs {
			fmt.Fprintf(w, "  base    %s  launches %d\n", cc.LaunchConfig, cc.Launches)
		}
		for _, cc := range o.TargetConfigs {
			fmt.Fprintf(w, "  target  %s  launches %d\n", cc.LaunchConfig, cc.Launches)
		}
	}

	var moved []CompareOp
	for _, o := range c.Ops {
		if o.BaseLaunches != o.TargetLaunches {
			moved = append(moved, o)
		}
	}
	if len(moved) > 0 {
		sort.SliceStable(moved, func(i, j int) bool {
			return abs64(moved[i].DeltaFromCountNanos) > abs64(moved[j].DeltaFromCountNanos)
		})
		fmt.Fprintln(w, "\nlaunch count changes, largest |Δ from count| first. * marks a ratio >= 1.5, or an op that ran on one side only.")
		fmt.Fprintln(w, "from count: Δ exclusive ns the count change alone explains; per-launch: the rest.")
		tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', tabwriter.AlignRight)
		fmt.Fprintln(tw, "base\ttarget\tΔ\tratio\tfrom count\tper-launch\t\t  op")
		for _, o := range moved {
			ratio := "-"
			if o.BaseLaunches > 0 && o.TargetLaunches > 0 {
				ratio = fmt.Sprintf("%.2fx", float64(o.TargetLaunches)/float64(o.BaseLaunches))
			}
			mark := ""
			if o.LaunchCountChanged {
				mark = "*"
			}
			fmt.Fprintf(tw, "%d\t%d\t%+d\t%s\t%+d\t%+d\t%s\t  %s\n", o.BaseLaunches, o.TargetLaunches,
				o.TargetLaunches-o.BaseLaunches, ratio, o.DeltaFromCountNanos, o.DeltaFromPerLaunchNanos, mark, o.Op)
		}
		if err := tw.Flush(); err != nil {
			return err
		}
	}

	n := min(len(c.Ops), compareSpreadOps)
	fmt.Fprintf(w, "\nper-launch exclusive ns, nearest rank, for the %d ops of largest |Δ exclusive|:\n", n)
	fmt.Fprintln(w, "Overlap and launch order affect exclusive charges; these are not launch durations or a critical path.")
	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', tabwriter.AlignRight)
	fmt.Fprintln(tw, "base\t\t\ttarget\t\t\t")
	fmt.Fprintln(tw, "p10\tp50\tp90\tp10\tp50\tp90\t  op")
	for _, o := range c.Ops[:n] {
		fmt.Fprintf(tw, "%s\t%s\t  %s\n", o.BaseSpread.cells(), o.TargetSpread.cells(), o.Op)
	}
	return tw.Flush()
}

// cells returns the spread as three tab-separated cells, "-" when absent.
func (s *Spread) cells() string {
	if s == nil {
		return "-\t-\t-"
	}
	return fmt.Sprintf("%d\t%d\t%d", s.P10, s.P50, s.P90)
}

// writeClocks writes each side's GPU readings at its range edges side by
// side, or why a side has none.
func writeClocks(w io.Writer, b, t *compareClocks) error {
	fmt.Fprintln(w, "gpu at range edges (NVML, read after each edge):")
	for _, s := range []struct {
		name   string
		clocks *compareClocks
	}{{"base", b}, {"target", t}} {
		if s.clocks.NotRecorded != "" {
			fmt.Fprintf(w, "        %s: not recorded: %s\n", s.name, s.clocks.NotRecorded)
		}
	}
	if b.NotRecorded != "" && t.NotRecorded != "" {
		return nil
	}
	samples := []*gpuEdgeSample{b.Start, b.Stop, t.Start, t.Stop}
	names := []string{"base start", "base stop", "target start", "target stop"}
	var devices []uint32
	seen := make(map[uint32]bool)
	for i, s := range samples {
		switch {
		case s == nil:
			samples[i] = &gpuEdgeSample{}
		case s.Unavailable != "":
			fmt.Fprintf(w, "        %s: not recorded: %s\n", names[i], s.Unavailable)
		}
		for _, d := range samples[i].Devices {
			if !seen[d.Index] {
				seen[d.Index] = true
				devices = append(devices, d.Index)
			}
		}
	}
	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', tabwriter.AlignRight)
	fmt.Fprintf(tw, "\t%s\t\n", strings.Join(names, "\t"))
	fields := []struct {
		name string
		get  func(gpuReading) *uint32
	}{
		{"sm clock MHz", func(r gpuReading) *uint32 { return r.SMClockMHz }},
		{"mem clock MHz", func(r gpuReading) *uint32 { return r.MemClockMHz }},
		{"temperature C", func(r gpuReading) *uint32 { return r.TemperatureC }},
		{"power mW", func(r gpuReading) *uint32 { return r.PowerMilliwatts }},
	}
	for _, dev := range devices {
		for _, f := range fields {
			label := f.name
			if len(devices) > 1 {
				label = fmt.Sprintf("gpu %d %s", dev, f.name)
			}
			cells := make([]string, len(samples))
			for i, s := range samples {
				cells[i] = "-"
				for _, d := range s.Devices {
					if v := f.get(d); d.Index == dev && v != nil {
						cells[i] = fmt.Sprint(*v)
					}
				}
			}
			fmt.Fprintf(tw, "        %s\t%s\t\n", label, strings.Join(cells, "\t"))
		}
	}
	cells := make([]string, len(samples))
	for i, s := range samples {
		cells[i] = "-"
		if len(s.Devices) > 0 {
			cells[i] = fmt.Sprint(s.LagNanos)
		}
	}
	fmt.Fprintf(tw, "        read lag ns\t%s\t\n", strings.Join(cells, "\t"))
	return tw.Flush()
}
