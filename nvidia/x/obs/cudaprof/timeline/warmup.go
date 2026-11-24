package timeline

import (
	"fmt"
	"sort"
	"strings"
)

const (
	defaultMinSteadyReplays = 3
	defaultMaxDurationRatio = 2.5
	defaultMaxPeriodRatio   = 2.5
)

// WarmupOptions configures [DetectWarmup]. Zero values select defaults.
type WarmupOptions struct {
	// MinSteadyReplays is the minimum number of steady-state replays required
	// to declare a steady phase. Default is 3.
	MinSteadyReplays int

	// MaxDurationRatio is the maximum ratio between a replay's duration and
	// the median steady duration (in either direction) for the replay to be
	// considered steady. Default is 2.5.
	MaxDurationRatio float64

	// MaxPeriodRatio is the maximum ratio between an inter-replay start
	// period and the median steady period (in either direction) for the
	// replay to be considered steady. Default is 2.5.
	MaxPeriodRatio float64
}

func (o WarmupOptions) withDefaults() WarmupOptions {
	if o.MinSteadyReplays <= 0 {
		o.MinSteadyReplays = defaultMinSteadyReplays
	}
	if o.MaxDurationRatio <= 1 {
		o.MaxDurationRatio = defaultMaxDurationRatio
	}
	if o.MaxPeriodRatio <= 1 {
		o.MaxPeriodRatio = defaultMaxPeriodRatio
	}
	return o
}

// WarmupEvidence records the observed signals that established or prevented a
// process's warm-up cut.
type WarmupEvidence struct {
	ModuleLoads          int    `json:"module_loads,omitempty"`
	GraphCaptures        int    `json:"graph_captures,omitempty"`
	GraphInstantiations  int    `json:"graph_instantiations,omitempty"`
	LastSetupEndNanos    int64  `json:"last_setup_end_nanos,omitempty"`
	TotalReplays         int    `json:"total_replays"`
	SkippedWarmupReplays int    `json:"skipped_warmup_replays,omitempty"`
	SteadyReplays        int    `json:"steady_replays"`
	MedianDurationNanos  int64  `json:"median_duration_nanos,omitempty"`
	MedianPeriodNanos    int64  `json:"median_period_nanos,omitempty"`
	ReplaySource         string `json:"replay_source,omitempty"`
}

// ProcessWarmup is the warm-up cut result for one process generation or rank.
type ProcessWarmup struct {
	Name        string         `json:"name"`
	Journal     string         `json:"journal,omitempty"`
	Process     uint64         `json:"process,omitempty"`
	Generation  uint64         `json:"generation,omitempty"`
	NoCUDA      bool           `json:"no_cuda,omitempty"`
	Detected    bool           `json:"detected"`
	SteadyStart int64          `json:"steady_start_nanos,omitempty"`
	Reason      string         `json:"reason"`
	Evidence    WarmupEvidence `json:"evidence"`
}

// WarmupCut is the per-process and unified cross-rank warm-up cut for a
// whole-run capture. Ready is true only when every CUDA-active process
// established a steady phase; UnifiedSteadyStart is then max(SteadyStart)
// across those processes.
type WarmupCut struct {
	Processes          []ProcessWarmup `json:"processes"`
	Ready              bool            `json:"ready"`
	UnifiedSteadyStart int64           `json:"unified_steady_start_nanos,omitempty"`
	LimitingProcess    string          `json:"limiting_process,omitempty"`
	Reason             string          `json:"reason"`
}

// DetectWarmup detects the end of startup and CUDA Graph capture for each
// process journal in records, and computes the unified cross-rank cut
// max(SteadyStart_r). If any active process fails to reach a steady phase,
// Ready is false and Reason names the process and why; it never guesses
// silently.
func DetectWarmup(records Records, opts WarmupOptions) WarmupCut {
	opts = opts.withDefaults()

	journalMeta := make(map[string]Journal, len(records.Journals))
	journalSet := make(map[string]bool, len(records.Journals))
	for _, j := range records.Journals {
		journalMeta[j.Name] = j
		journalSet[j.Name] = true
	}
	for _, a := range records.Activities {
		journalSet[a.Journal] = true
	}
	for _, g := range records.Graphs {
		journalSet[g.Journal] = true
	}
	for _, c := range records.Calls {
		journalSet[c.Journal] = true
	}
	for _, e := range records.GraphLifecycle {
		journalSet[e.Journal] = true
	}

	names := make([]string, 0, len(journalSet))
	for name := range journalSet {
		names = append(names, name)
	}
	sort.Strings(names)

	if len(names) == 0 {
		return WarmupCut{
			Ready:  false,
			Reason: "no process journals or records present",
		}
	}

	type bucket struct {
		activities []Activity
		graphs     []Activity
		calls      []Call
		lifecycle  []GraphEvent
	}
	buckets := make(map[string]*bucket, len(names))
	for _, name := range names {
		buckets[name] = &bucket{}
	}
	for _, a := range records.Activities {
		buckets[a.Journal].activities = append(buckets[a.Journal].activities, a)
	}
	for _, g := range records.Graphs {
		buckets[g.Journal].graphs = append(buckets[g.Journal].graphs, g)
	}
	for _, c := range records.Calls {
		buckets[c.Journal].calls = append(buckets[c.Journal].calls, c)
	}
	for _, e := range records.GraphLifecycle {
		buckets[e.Journal].lifecycle = append(buckets[e.Journal].lifecycle, e)
	}

	procs := make([]ProcessWarmup, 0, len(names))
	for _, name := range names {
		meta := journalMeta[name]
		label := name
		if label == "" {
			if meta.Process != 0 {
				label = fmt.Sprintf("pid-%d-gen-%d", meta.Process, meta.Generation)
			} else {
				label = "process-0"
			}
		}
		if meta.NoCUDA {
			procs = append(procs, ProcessWarmup{
				Name:       label,
				Journal:    name,
				Process:    meta.Process,
				Generation: meta.Generation,
				NoCUDA:     true,
				Detected:   false,
				Reason:     "process ran no CUDA and is excluded from the device warm-up cut",
			})
			continue
		}
		b := buckets[name]
		pw := detectProcessWarmup(label, name, meta.Process, meta.Generation, b.activities, b.graphs, b.calls, b.lifecycle, opts)
		procs = append(procs, pw)
	}

	return UnifyWarmup(procs)
}

// UnifyWarmup combines per-process warm-up results into a unified cross-rank
// cut max(SteadyStart_r). Processes marked NoCUDA are retained in the result
// for transparency and excluded from the maximum. If any CUDA-active process
// did not establish a steady phase, Ready is false and Reason reports which
// processes failed and why.
func UnifyWarmup(processes []ProcessWarmup) WarmupCut {
	out := WarmupCut{
		Processes: append([]ProcessWarmup(nil), processes...),
	}
	var active int
	var noCUDA int
	var missing []string
	var maxStart int64
	var limiting string

	for _, p := range out.Processes {
		if p.NoCUDA {
			noCUDA++
			continue
		}
		active++
		if !p.Detected {
			missing = append(missing, fmt.Sprintf("%s (%s)", p.Name, p.Reason))
			continue
		}
		if limiting == "" || p.SteadyStart > maxStart {
			maxStart = p.SteadyStart
			limiting = p.Name
		}
	}

	if active == 0 {
		out.Reason = "no CUDA-active processes present"
		return out
	}
	if len(missing) > 0 {
		out.Ready = false
		out.Reason = fmt.Sprintf("unified warm-up cut unavailable: %d of %d active process(es) did not establish a steady phase: %s",
			len(missing), active, strings.Join(missing, "; "))
		return out
	}

	out.Ready = true
	out.UnifiedSteadyStart = maxStart
	out.LimitingProcess = limiting
	out.Reason = fmt.Sprintf("unified steady start %d ns = max across %d active process(es), set by %s",
		maxStart, active, limiting)
	if noCUDA > 0 {
		out.Reason += fmt.Sprintf(" (%d no-CUDA process(es) excluded)", noCUDA)
	}
	return out
}

type warmupSpan struct {
	start, end int64
}

func detectProcessWarmup(
	name, journal string,
	process, generation uint64,
	activities, graphs []Activity,
	calls []Call,
	lifecycle []GraphEvent,
	opts WarmupOptions,
) ProcessWarmup {
	pw := ProcessWarmup{
		Name:       name,
		Journal:    journal,
		Process:    process,
		Generation: generation,
	}

	// 1. Collect startup and graph-capture setup events.
	var lastSetupEnd int64
	for _, c := range calls {
		if c.End < c.Start {
			continue
		}
		switch classifySetupCall(c.Name()) {
		case "module_load":
			pw.Evidence.ModuleLoads++
			lastSetupEnd = max(lastSetupEnd, c.End)
		case "graph_capture":
			pw.Evidence.GraphCaptures++
			lastSetupEnd = max(lastSetupEnd, c.End)
		case "graph_instantiate":
			pw.Evidence.GraphInstantiations++
			lastSetupEnd = max(lastSetupEnd, c.End)
		}
	}
	for _, e := range lifecycle {
		if e.End < e.Start || (e.Success != nil && !*e.Success) {
			continue
		}
		switch e.Kind {
		case "create", "clone", "child":
			pw.Evidence.GraphCaptures++
			lastSetupEnd = max(lastSetupEnd, e.End)
		case "instantiate":
			pw.Evidence.GraphInstantiations++
			lastSetupEnd = max(lastSetupEnd, e.End)
		}
	}
	pw.Evidence.LastSetupEndNanos = lastSetupEnd
	hasSetup := pw.Evidence.ModuleLoads > 0 || pw.Evidence.GraphCaptures > 0 || pw.Evidence.GraphInstantiations > 0

	// 2. Collect replay candidates in priority order.
	replays, source := extractReplaySpans(activities, graphs, calls, lifecycle, hasSetup)
	pw.Evidence.ReplaySource = source
	pw.Evidence.TotalReplays = len(replays)

	if len(replays) == 0 {
		if hasSetup {
			pw.Reason = fmt.Sprintf("setup ended at %d ns (%s), but no steady-state replays were recorded",
				lastSetupEnd, describeSetup(pw.Evidence))
		} else if len(activities) == 0 {
			pw.Reason = "no device activities or graph replays recorded"
		} else {
			pw.Reason = "no graph replays or startup setup boundaries recorded; cannot infer warm-up cut without steady-state signal"
		}
		return pw
	}

	// 3. Filter to replays starting at or after the last setup boundary.
	var postSetup []warmupSpan
	for _, r := range replays {
		if r.start >= lastSetupEnd {
			postSetup = append(postSetup, r)
		}
	}
	if len(postSetup) < opts.MinSteadyReplays {
		if hasSetup {
			pw.Reason = fmt.Sprintf("only %d %s replay(s) after setup ended at %d ns (%s); need at least %d to establish steady state",
				len(postSetup), source, lastSetupEnd, describeSetup(pw.Evidence), opts.MinSteadyReplays)
		} else {
			pw.Reason = fmt.Sprintf("only %d %s replay(s) recorded; need at least %d to establish steady state",
				len(postSetup), source, opts.MinSteadyReplays)
		}
		return pw
	}

	// 4. Find the earliest steady-state run in postSetup using robust tail medians.
	idx, medDur, medPeriod, ok := findSteadyReplayRun(postSetup, opts)
	pw.Evidence.MedianDurationNanos = medDur
	pw.Evidence.MedianPeriodNanos = medPeriod
	if !ok {
		pw.Reason = fmt.Sprintf("no steady %s cadence found among %d post-setup replay(s) (median duration %d ns, median period %d ns; need %d consecutive steady replays within %.1fx duration / %.1fx period)",
			source, len(postSetup), medDur, medPeriod, opts.MinSteadyReplays, opts.MaxDurationRatio, opts.MaxPeriodRatio)
		return pw
	}

	pw.Detected = true
	pw.SteadyStart = postSetup[idx].start
	pw.Evidence.SkippedWarmupReplays = idx
	pw.Evidence.SteadyReplays = len(postSetup) - idx

	var parts []string
	if hasSetup {
		parts = append(parts, fmt.Sprintf("past %s (last setup ended at %d ns)", describeSetup(pw.Evidence), lastSetupEnd))
	} else {
		parts = append(parts, "no startup/capture API events recorded")
	}
	if idx > 0 {
		parts = append(parts, fmt.Sprintf("skipped %d outlier warm-up replay(s)", idx))
	}
	parts = append(parts, fmt.Sprintf("steady cadence of %d %s replay(s) starting at %d ns (median duration %.3f ms, median period %.3f ms)",
		pw.Evidence.SteadyReplays, source, pw.SteadyStart, float64(medDur)/1e6, float64(medPeriod)/1e6))
	pw.Reason = strings.Join(parts, "; ")
	return pw
}

func classifySetupCall(name string) string {
	n := strings.ToLower(name)
	switch {
	case strings.HasPrefix(n, "cumoduleload"),
		strings.HasPrefix(n, "culibraryload"),
		strings.HasPrefix(n, "culinkcreate"),
		strings.HasPrefix(n, "culinkadd"),
		strings.HasPrefix(n, "culinkcomplete"):
		return "module_load"
	case strings.HasPrefix(n, "cugraphinstantiate"),
		strings.HasPrefix(n, "cudagraphinstantiate"),
		strings.HasPrefix(n, "cugraphupload"),
		strings.HasPrefix(n, "cudagraphupload"):
		return "graph_instantiate"
	case strings.HasPrefix(n, "custreambegincapture"),
		strings.HasPrefix(n, "cudastreambegincapture"),
		strings.HasPrefix(n, "custreamendcapture"),
		strings.HasPrefix(n, "cudastreamendcapture"),
		strings.HasPrefix(n, "cugraphcreate"),
		strings.HasPrefix(n, "cudagraphcreate"),
		strings.HasPrefix(n, "cugraphadd"),
		strings.HasPrefix(n, "cudagraphadd"),
		strings.HasPrefix(n, "cugraphclone"),
		strings.HasPrefix(n, "cudagraphclone"):
		return "graph_capture"
	default:
		return ""
	}
}

func isGraphLaunchCall(name string) bool {
	n := strings.ToLower(name)
	return strings.HasPrefix(n, "cugraphlaunch") || strings.HasPrefix(n, "cudagraphlaunch")
}

func extractReplaySpans(activities, graphs []Activity, calls []Call, lifecycle []GraphEvent, hasSetup bool) ([]warmupSpan, string) {
	// Priority 1: explicit graph_trace replay envelopes.
	if len(graphs) > 0 {
		spans := make([]warmupSpan, 0, len(graphs))
		for _, g := range graphs {
			if g.End > g.Start {
				spans = append(spans, warmupSpan{start: g.Start, end: g.End})
			}
		}
		if len(spans) > 0 {
			sortWarmupSpans(spans)
			return spans, "graph_trace"
		}
	}

	// Priority 2: explicit graph lifecycle replay events.
	var lifeSpans []warmupSpan
	for _, e := range lifecycle {
		if e.Kind == "replay" && e.End >= e.Start && (e.Success == nil || *e.Success) {
			lifeSpans = append(lifeSpans, warmupSpan{start: e.Start, end: e.End})
		}
	}
	if len(lifeSpans) > 0 {
		sortWarmupSpans(lifeSpans)
		return lifeSpans, "graph_lifecycle"
	}

	// Priority 3: host graph launch API calls.
	var launchSpans []warmupSpan
	for _, c := range calls {
		if c.End >= c.Start && isGraphLaunchCall(c.Name()) {
			launchSpans = append(launchSpans, warmupSpan{start: c.Start, end: c.End})
		}
	}
	if len(launchSpans) > 0 {
		sortWarmupSpans(launchSpans)
		return launchSpans, "graph_launch_api"
	}

	// Priority 4: device activities with GraphID != 0 grouped by (GraphID, Correlation).
	type corrKey struct {
		graphID     uint32
		correlation uint32
	}
	grouped := make(map[corrKey]warmupSpan)
	for _, a := range activities {
		if a.GraphID == 0 || a.End <= a.Start || a.Correlation == 0 {
			continue
		}
		k := corrKey{a.GraphID, a.Correlation}
		if cur, ok := grouped[k]; ok {
			cur.start = min(cur.start, a.Start)
			cur.end = max(cur.end, a.End)
			grouped[k] = cur
		} else {
			grouped[k] = warmupSpan{start: a.Start, end: a.End}
		}
	}
	if len(grouped) > 0 {
		spans := make([]warmupSpan, 0, len(grouped))
		for _, s := range grouped {
			spans = append(spans, s)
		}
		sortWarmupSpans(spans)
		return spans, "graph_nodes"
	}

	// Priority 5: eager-mode kernels when explicit startup setup events exist.
	if hasSetup {
		var kernelSpans []warmupSpan
		for _, a := range activities {
			if a.End > a.Start && (a.Subtype == "" || a.Subtype == "kernel") {
				kernelSpans = append(kernelSpans, warmupSpan{start: a.Start, end: a.End})
			}
		}
		if len(kernelSpans) > 0 {
			sortWarmupSpans(kernelSpans)
			return kernelSpans, "kernels"
		}
	}

	return nil, ""
}

func sortWarmupSpans(spans []warmupSpan) {
	sort.Slice(spans, func(i, j int) bool {
		if spans[i].start != spans[j].start {
			return spans[i].start < spans[j].start
		}
		return spans[i].end < spans[j].end
	})
}

func findSteadyReplayRun(replays []warmupSpan, opts WarmupOptions) (startIdx int, medDur, medPeriod int64, ok bool) {
	m := len(replays)
	if m < opts.MinSteadyReplays {
		return 0, 0, 0, false
	}

	// Compute reference medians from the second half of post-setup replays
	// (or all replays when m <= 4) so 1-2 slow warm-up replays do not skew them.
	tailStart := 0
	if m > 4 {
		tailStart = m / 2
	}
	var durs []int64
	for i := tailStart; i < m; i++ {
		if d := replays[i].end - replays[i].start; d > 0 {
			durs = append(durs, d)
		}
	}
	var periods []int64
	for i := tailStart; i < m-1; i++ {
		if p := replays[i+1].start - replays[i].start; p > 0 {
			periods = append(periods, p)
		}
	}
	medDur = medianInt64(durs)
	medPeriod = medianInt64(periods)

	steady := make([]bool, m)
	for i := 0; i < m; i++ {
		durOK := true
		if medDur > 0 {
			d := replays[i].end - replays[i].start
			durOK = withinRatio(d, medDur, opts.MaxDurationRatio)
		}
		periodOK := true
		if medPeriod > 0 {
			var p int64
			if i < m-1 {
				p = replays[i+1].start - replays[i].start
			} else {
				p = replays[i].start - replays[i-1].start
			}
			periodOK = withinRatio(p, medPeriod, opts.MaxPeriodRatio)
		}
		steady[i] = durOK && periodOK
	}

	for i := 0; i <= m-opts.MinSteadyReplays; i++ {
		runOK := true
		for j := 0; j < opts.MinSteadyReplays; j++ {
			if !steady[i+j] {
				runOK = false
				break
			}
		}
		if !runOK {
			continue
		}
		// Ensure the suffix from i onward is predominantly steady (>= 75%),
		// preventing a brief transient cluster from being mistaken for steady state.
		steadyCount := 0
		rem := m - i
		for j := i; j < m; j++ {
			if steady[j] {
				steadyCount++
			}
		}
		if steadyCount*4 >= rem*3 {
			return i, medDur, medPeriod, true
		}
	}
	return 0, medDur, medPeriod, false
}

func withinRatio(val, ref int64, maxRatio float64) bool {
	if val <= 0 || ref <= 0 {
		return false
	}
	hi := float64(val) / float64(ref)
	lo := float64(ref) / float64(val)
	return hi <= maxRatio && lo <= maxRatio
}

func medianInt64(vals []int64) int64 {
	if len(vals) == 0 {
		return 0
	}
	cp := append([]int64(nil), vals...)
	sort.Slice(cp, func(i, j int) bool { return cp[i] < cp[j] })
	return cp[len(cp)/2]
}

func describeSetup(ev WarmupEvidence) string {
	var parts []string
	if ev.ModuleLoads > 0 {
		parts = append(parts, fmt.Sprintf("%d module load(s)", ev.ModuleLoads))
	}
	if ev.GraphCaptures > 0 {
		parts = append(parts, fmt.Sprintf("%d graph capture event(s)", ev.GraphCaptures))
	}
	if ev.GraphInstantiations > 0 {
		parts = append(parts, fmt.Sprintf("%d graph instantiation(s)", ev.GraphInstantiations))
	}
	if len(parts) == 0 {
		return "no setup events"
	}
	return strings.Join(parts, ", ")
}
