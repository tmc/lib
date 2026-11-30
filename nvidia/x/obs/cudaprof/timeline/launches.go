package timeline

import (
	"cmp"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

// LaunchOptions controls [AnalyzeLaunches] and [AnalyzeCaptureLaunches].
type LaunchOptions struct {
	// Keep, when non-nil, selects the records whose [start, end] interval
	// falls inside the requested window.
	Keep func(start, end int64) bool

	// WindowNanos, when positive, is the duration of the selected window in
	// nanoseconds used to compute launch calls/sec. When zero, the observed
	// span of kept launch calls and device kernels is used.
	WindowNanos int64

	// Top caps the number of TopEagerKernels returned. Zero or negative
	// returns all eager kernels.
	Top int

	// MaxRecords and JournalBytes bound journal decoding in
	// [AnalyzeCaptureLaunches]. Zero uses the package defaults.
	MaxRecords   int64
	JournalBytes int64
}

// LaunchAPICount is the call count for one CUDA launch API name.
type LaunchAPICount struct {
	API   string `json:"api"`
	Count int    `json:"count"`
}

// KernelGroupSummary counts and sums GPU execution time for a group of
// kernels (graphed or eager).
type KernelGroupSummary struct {
	Count      int   `json:"count"`
	TotalNanos int64 `json:"total_nanos"`
}

// EagerKernelStat summarizes one non-graphed (eager) kernel.
type EagerKernelStat struct {
	Kernel         string  `json:"kernel"`
	Count          int     `json:"count"`
	TotalNanos     int64   `json:"total_nanos"`
	MeanNanos      int64   `json:"mean_nanos"`
	EagerLaunchPct float64 `json:"eager_launch_pct"`
}

// LaunchBreakdown summarizes host launch API calls and graphed vs eager GPU
// kernel execution for one rank (or capture) within a window.
type LaunchBreakdown struct {
	Rank                string             `json:"rank,omitempty"`
	Process             uint64             `json:"process,omitempty"`
	Generation          uint64             `json:"generation,omitempty"`
	Devices             []uint32           `json:"devices,omitempty"`
	Command             string             `json:"command,omitempty"`
	SpanNanos           int64              `json:"span_nanos"`
	TotalLaunchCalls    int                `json:"total_launch_calls"`
	LaunchCallsPerSec   float64            `json:"launch_calls_per_sec"`
	APICalls            []LaunchAPICount   `json:"api_calls"`
	GraphReplays        int                `json:"graph_replays"`
	GraphReplayFraction float64            `json:"graph_replay_fraction"`
	GraphKernels        KernelGroupSummary `json:"graph_kernels"`
	EagerKernels        KernelGroupSummary `json:"eager_kernels"`
	TopEagerKernels     []EagerKernelStat  `json:"top_eager_kernels"`
	Phases              []PhaseLaunchStats `json:"phases,omitempty"`

	GraphNodeSampling []GraphNodeSampling `json:"graph_node_sampling,omitempty"`
}

func isLaunchAPIName(name string) bool {
	if name == "" || strings.Contains(name, ":") {
		return false
	}
	return strings.Contains(name, "Launch")
}

func isGraphLaunchAPIName(name string) bool {
	return strings.HasPrefix(name, "cuGraphLaunch") || strings.HasPrefix(name, "cudaGraphLaunch")
}

// AnalyzeCaptureLaunches decodes cap's journals and computes its
// [LaunchBreakdown] under opts.
func AnalyzeCaptureLaunches(cap *obsprofcore.Capture, opts LaunchOptions) (LaunchBreakdown, error) {
	journals, err := Journals(cap)
	if err != nil {
		return LaunchBreakdown{}, err
	}
	maxRecords := opts.MaxRecords
	if maxRecords <= 0 {
		maxRecords = MaxRecords
	}
	journalBytes := opts.JournalBytes
	if journalBytes <= 0 {
		journalBytes = obsprofcore.MaxCaptureInputBytes
	}
	records, err := Decode(journals, maxRecords, journalBytes)
	if err != nil {
		return LaunchBreakdown{}, err
	}
	return AnalyzeLaunches(records, opts), nil
}

// AnalyzeLaunches breaks down host launch API calls and graphed vs eager GPU
// kernels in records, optionally restricted by opts.Keep.
func AnalyzeLaunches(records Records, opts LaunchOptions) LaunchBreakdown {
	type corrKey struct {
		journal string
		corr    uint32
	}

	graphLaunchCorrs := make(map[corrKey]bool)
	kernelOrGraphCorrs := make(map[corrKey]bool)

	var envelopesInWindow int
	for _, g := range records.Graphs {
		if g.Correlation != 0 {
			graphLaunchCorrs[corrKey{g.Journal, g.Correlation}] = true
			kernelOrGraphCorrs[corrKey{g.Journal, g.Correlation}] = true
		}
		if g.End <= g.Start {
			continue
		}
		if opts.Keep != nil && !opts.Keep(g.Start, g.End) {
			continue
		}
		envelopesInWindow++
	}

	for _, a := range records.Activities {
		if a.Correlation != 0 && (a.Subtype == "" || strings.EqualFold(a.Subtype, "kernel")) {
			kernelOrGraphCorrs[corrKey{a.Journal, a.Correlation}] = true
		}
	}

	apiCounts := make(map[string]int)
	var totalLaunchCalls int
	var graphLaunchCalls int
	var minStart, maxEnd int64
	updateSpan := func(start, end int64) {
		if start <= 0 || end < start {
			return
		}
		if minStart == 0 || start < minStart {
			minStart = start
		}
		if end > maxEnd {
			maxEnd = end
		}
	}

	for _, c := range records.Calls {
		if c.Start <= 0 || c.End < c.Start {
			continue
		}
		name := ""
		if c.CallbackID != 0 {
			name = c.Name()
			if !isLaunchAPIName(name) {
				continue
			}
			if isGraphLaunchAPIName(name) && c.Correlation != 0 {
				graphLaunchCorrs[corrKey{c.Journal, c.Correlation}] = true
			}
		} else {
			if c.Correlation == 0 || !kernelOrGraphCorrs[corrKey{c.Journal, c.Correlation}] {
				continue
			}
			name = c.Domain + ":unknown"
		}

		if opts.Keep != nil && !opts.Keep(c.Start, c.End) {
			continue
		}
		updateSpan(c.Start, c.End)
		apiCounts[name]++
		totalLaunchCalls++
		if isGraphLaunchAPIName(name) {
			graphLaunchCalls++
		}
	}

	type eagerAgg struct {
		count      int
		totalNanos int64
	}
	eagerByName := make(map[string]*eagerAgg)

	out := LaunchBreakdown{GraphNodeSampling: records.GraphNodeSamples()}
	for _, a := range records.Activities {
		if a.End <= a.Start {
			continue
		}
		if a.Subtype != "" && !strings.EqualFold(a.Subtype, "kernel") {
			continue
		}
		if opts.Keep != nil && !opts.Keep(a.Start, a.End) {
			continue
		}
		updateSpan(a.Start, a.End)
		dur := a.End - a.Start
		inGraph := a.GraphID != 0 || (a.Correlation != 0 && graphLaunchCorrs[corrKey{a.Journal, a.Correlation}])
		if inGraph {
			out.GraphKernels.Count++
			out.GraphKernels.TotalNanos += dur
			continue
		}
		out.EagerKernels.Count++
		out.EagerKernels.TotalNanos += dur
		name := a.Name
		if name == "" {
			name = "<unnamed>"
		}
		agg := eagerByName[name]
		if agg == nil {
			agg = &eagerAgg{}
			eagerByName[name] = agg
		}
		agg.count++
		agg.totalNanos += dur
	}

	out.TotalLaunchCalls = totalLaunchCalls
	if len(apiCounts) > 0 {
		out.APICalls = make([]LaunchAPICount, 0, len(apiCounts))
		for api, count := range apiCounts {
			out.APICalls = append(out.APICalls, LaunchAPICount{API: api, Count: count})
		}
		slices.SortFunc(out.APICalls, func(a, b LaunchAPICount) int {
			return cmp.Or(cmp.Compare(b.Count, a.Count), cmp.Compare(a.API, b.API))
		})
	} else {
		out.APICalls = []LaunchAPICount{}
	}

	if graphLaunchCalls > 0 {
		out.GraphReplays = graphLaunchCalls
	} else {
		out.GraphReplays = envelopesInWindow
	}
	if out.TotalLaunchCalls > 0 {
		out.GraphReplayFraction = float64(out.GraphReplays) / float64(out.TotalLaunchCalls)
	}

	if opts.WindowNanos > 0 {
		out.SpanNanos = opts.WindowNanos
	} else if maxEnd > minStart {
		out.SpanNanos = maxEnd - minStart
	}
	if out.SpanNanos > 0 && out.TotalLaunchCalls > 0 {
		out.LaunchCallsPerSec = float64(out.TotalLaunchCalls) * 1e9 / float64(out.SpanNanos)
	}

	if len(eagerByName) > 0 {
		out.TopEagerKernels = make([]EagerKernelStat, 0, len(eagerByName))
		for name, agg := range eagerByName {
			out.TopEagerKernels = append(out.TopEagerKernels, EagerKernelStat{
				Kernel:         name,
				Count:          agg.count,
				TotalNanos:     agg.totalNanos,
				MeanNanos:      agg.totalNanos / int64(agg.count),
				EagerLaunchPct: float64(agg.count) * 100 / float64(out.EagerKernels.Count),
			})
		}
		slices.SortFunc(out.TopEagerKernels, func(a, b EagerKernelStat) int {
			return cmp.Or(
				cmp.Compare(b.Count, a.Count),
				cmp.Compare(b.TotalNanos, a.TotalNanos),
				cmp.Compare(a.Kernel, b.Kernel),
			)
		})
		if opts.Top > 0 && len(out.TopEagerKernels) > opts.Top {
			out.TopEagerKernels = out.TopEagerKernels[:opts.Top]
		}
	} else {
		out.TopEagerKernels = []EagerKernelStat{}
	}

	phaseGraphCorrs := make(map[phaseCorrKey]bool, len(graphLaunchCorrs))
	for k := range graphLaunchCorrs {
		phaseGraphCorrs[phaseCorrKey{k.journal, k.corr}] = true
	}
	out.Phases = analyzeLaunchPhases(records, opts, phaseGraphCorrs, graphLaunchCalls)

	return out
}
