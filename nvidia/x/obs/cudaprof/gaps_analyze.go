package cudaprof

import (
	"fmt"
	"regexp"
	"slices"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

// Options control an analysis.
type GapOptions struct {
	// APIDomain selects driver or runtime calls for timing context. Empty means driver. Auto tries runtime only when fewer than 5%
	// of activities have unique driver timing context.
	APIDomain string

	// WarmupMS excludes from the steady state the activities starting within
	// this many milliseconds of the first.
	WarmupMS float64
	// WarmupUntil, when set, replaces WarmupMS: the steady state begins at
	// the first kernel whose name matches this regular expression.
	WarmupUntil string
	// MaxRecords bounds the records decoded from each journal, as in
	// [timeline.Decode].
	MaxRecords int64
	// JournalBytes bounds the decompressed bytes of each journal. Zero means
	// [cudacapture.MaxCaptureInputBytes].
	JournalBytes int64

	// SingleProcess rejects device work from multiple process generations
	// before applying the warm-up or set-aside filters.
	SingleProcess bool

	// SetAside is intervals of the timeline that are not the workload's,
	// such as those a capture spent sampling hardware counters: disjoint
	// and ordered by start. A record overlapping one is left out, and the
	// time of an interval is neither active nor idle. A Span's Device is
	// not consulted: an interval is set aside on every device.
	SetAside []timeline.Span

	// Partition, when set, splits each device's activity by this key and
	// reports each partition's busy, idle and overlapped time in
	// [Stats.Partitions]. See [PartitionKey] for what a key can identify.
	Partition PartitionKey
}

// Analyze reconstructs the device timeline of cap from its journals and
// reports recorded occupancy and gaps per device. Gaps have unknown causes;
// host timing and synchronization overlaps provide context only.
//
// A capture whose journals [timeline.Journals] refuses is refused with that
// error as is, so a caller can test it against [timeline.ErrJournalOmitted]
// and [timeline.ErrRecordsDropped].
func AnalyzeGaps(cap *obsprofcore.Capture, opts GapOptions) (*GapReport, error) {
	journals, err := timeline.Journals(cap)
	if err != nil {
		return nil, err
	}
	journalBytes := opts.JournalBytes
	if journalBytes == 0 {
		journalBytes = obsprofcore.MaxCaptureInputBytes
	}
	records, err := timeline.Decode(journals, opts.MaxRecords, journalBytes)
	if err != nil {
		return nil, err
	}
	if err := records.CheckTimed(); err != nil {
		return nil, err
	}
	if opts.SingleProcess {
		if err := timeline.CheckSingleProcess(records, "gaps"); err != nil {
			return nil, err
		}
	}
	// A graph replay envelope is excluded from the device timeline because it
	// spans the records of the nodes replayed inside it, and counting both
	// would charge that device time twice. When CUPTI emitted the envelopes
	// and no record inside them -- no device record names a graph id -- the
	// envelope spans nothing, so excluding it deletes the whole replay from
	// the timeline and reports its duration as device idle. On one capture
	// that read 14.54% duty cycle where the work was about 71%.
	//
	// The capture carries its own discriminator, so this is decided rather
	// than assumed. With no node records the envelope is the only evidence
	// the graph ran and is counted as the activity it is. What is then lost
	// is the idle BETWEEN nodes, which is counted as busy -- a bounded error
	// in the honest direction, unlike deleting the replay outright.
	//
	// The size of that error is measured, not argued. Two captures of one
	// workload from a single lock hold, one with CUDA graphs disabled so the
	// same work resolves into real kernel records and no promotion happens:
	//
	//	graphs on    duty 72.24%   active 3845.843 ms   169 envelopes
	//	graphs off   duty 70.83%   active 3738.689 ms     0 envelopes
	//
	// 1.4 points apart, the promoted arm high by 107 ms, which is the idle
	// between nodes that this counts as busy. The control needs a second arm
	// of the same workload and so is not reproducible from any one capture.
	graphsAreOpaque := len(records.Graphs) != 0 && records.GraphNodes == 0
	if graphsAreOpaque {
		records.Activities = append(records.Activities, records.Graphs...)
		records.Graphs = nil
	}
	var setAside int
	if len(opts.SetAside) > 0 {
		kept := records.Activities[:0:0]
		for _, a := range records.Activities {
			if overlapsAny(opts.SetAside, a.Start, a.End) {
				setAside++
				continue
			}
			kept = append(kept, a)
		}
		records.Activities = kept
	}
	sortActivities(records.Activities)
	if _, ok := partitionMeaning[opts.Partition]; opts.Partition != "" && !ok {
		return nil, fmt.Errorf("unknown partition key %q", opts.Partition)
	}
	domain, apis, coverage, err := selectGapAPIs(records, opts.APIDomain)
	if err != nil {
		return nil, err
	}
	matched := coverage.DriverMatched
	if domain == "runtime" {
		matched = coverage.RuntimeMatched
	}
	strict := 0
	for _, c := range timeline.Correlations(records, domain) {
		if c.APIStatus == "matched" {
			strict++
		}
	}
	report := &GapReport{
		Journals:            records.Journals,
		Activities:          len(records.Activities),
		APIRecords:          len(records.Calls),
		APIDomain:           domain,
		CorrelationMeaning:  "unique process-generation and API-domain identity; timing context only, not graph provenance",
		WarmupMS:            opts.WarmupMS,
		WarmupUntil:         opts.WarmupUntil,
		OpaqueGraphReplays:  graphsAreOpaque,
		UnresolvedSyncs:     records.UnresolvedSyncs,
		UnresolvedSyncNanos: records.UnresolvedNanos,
		SetAsideRecords:     setAside,
		SetAsideIntervals:   len(opts.SetAside),
	}
	if opts.APIDomain == "auto" {
		report.APISelection = &coverage
	}
	if len(records.Activities) != 0 {
		report.Correlated = float64(strict) / float64(len(records.Activities)) * 100
		report.TimingAssociated = float64(matched) / float64(len(records.Activities)) * 100
	}
	report.Kernels, report.UnnamedKernelRecords = kernelCensus(records.Activities)
	byDevice := make(map[uint32][]timeline.Activity)
	for _, a := range records.Activities {
		byDevice[a.Device] = append(byDevice[a.Device], a)
	}
	devices := make([]uint32, 0, len(byDevice))
	for d := range byDevice {
		devices = append(devices, d)
	}
	sort.Slice(devices, func(i, j int) bool { return devices[i] < devices[j] })
	warmupNanos := int64(opts.WarmupMS * 1e6)
	var warmupUntil *regexp.Regexp
	if opts.WarmupUntil != "" {
		re, err := regexp.Compile(opts.WarmupUntil)
		if err != nil {
			return nil, fmt.Errorf("warmup kernel pattern: %w", err)
		}
		warmupUntil = re
	}
	for _, d := range devices {
		acts := byDevice[d]
		// Overhead spans carry no device, so every device is offered all of
		// them; the sync and graph spans are filtered to this one.
		spans := gapSpans{
			overhead: records.Overheads,
			sync:     spansForDevice(records.Syncs, d),
			graph:    graphSpansForDevice(records.Graphs, d),
			aside:    opts.SetAside,
		}
		steady := Steady(acts, warmupNanos, warmupUntil)
		entry := Device{Device: d, Overall: computeStats(acts, apis, "overall", spans), SteadyActivities: len(steady)}
		if len(steady) != 0 && len(steady) != len(acts) {
			entry.SteadyState = computeStats(steady, apis, "steady-state", spans)
		}
		if opts.Partition != "" {
			entry.Overall.Partitions = partition(acts, opts.Partition, entry.Overall.SpanNanos)
			if entry.SteadyState != nil {
				entry.SteadyState.Partitions = partition(steady, opts.Partition, entry.SteadyState.SpanNanos)
			}
		}
		report.Devices = append(report.Devices, entry)
	}
	return report, nil
}

// Steady returns the activities past the warmup: those starting
// at or after the first kernel matching until, or, when until is nil, those
// starting more than warmupNanos after the first activity. acts is sorted by
// start.
func Steady(acts []timeline.Activity, warmupNanos int64, until *regexp.Regexp) []timeline.Activity {
	if len(acts) == 0 {
		return nil
	}
	if until != nil {
		for i, a := range acts {
			if strings.EqualFold(a.Subtype, "kernel") && until.MatchString(a.Name) {
				return acts[i:]
			}
		}
		return nil
	}
	t0 := acts[0].Start
	for i, a := range acts {
		if a.Start-t0 > warmupNanos {
			return acts[i:]
		}
	}
	return nil
}

// Warmup describes what the steady-state window excludes.
func (r *GapReport) Warmup() string {
	if r.WarmupUntil != "" {
		return fmt.Sprintf("activity before the first kernel matching %q", r.WarmupUntil)
	}
	return fmt.Sprintf("first %g ms", r.WarmupMS)
}

// kernelCensus counts launches and device time per kernel name.
//
// Both numbers come from the same records on purpose. A census that takes
// counts from one source and durations from another can report a kernel whose
// count held still while its time moved when what actually happened is that
// the two sources disagree about which records exist -- and that reading is
// the one a caller acts on, because a launch count that did not move says the
// kernel itself did not change.
func kernelCensus(acts []timeline.Activity) ([]GapKernel, int) {
	byName := make(map[string]*GapKernel)
	ranks := make(map[string][]int)
	unnamed := 0
	// acts arrives sorted by start, so the running count is the launch order.
	// Unnamed kernel records advance it too: they are launches, and leaving
	// them out would move every later kernel's rank by however many of them
	// the capture happened to carry.
	launches := 0
	for _, a := range acts {
		if !strings.EqualFold(a.Subtype, "kernel") {
			continue
		}
		rank := launches
		launches++
		if a.Name == "" {
			unnamed++
			continue
		}
		c := byName[a.Name]
		if c == nil {
			c = &GapKernel{Name: a.Name}
			byName[a.Name] = c
		}
		c.Launches++
		c.DeviceNanos += a.End - a.Start
		ranks[a.Name] = append(ranks[a.Name], rank)
	}
	out := make([]GapKernel, 0, len(byName))
	for _, c := range byName {
		// The median, not the mean: one launch at the far end of the run
		// moves a mean past the shift being measured and leaves the median
		// where the bulk of the launches actually are.
		if launches > 1 {
			r := ranks[c.Name]
			c.MedianOrderFrac = float64(r[len(r)/2]) / float64(launches-1)
		}
		out = append(out, *c)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].DeviceNanos != out[j].DeviceNanos {
			return out[i].DeviceNanos > out[j].DeviceNanos
		}
		return out[i].Name < out[j].Name
	})
	return out, unnamed
}

// mergedInterval is one span of contiguous device occupancy. first is the
// activity that opened the interval; its correlation is what the next gap is
// classified against.
type mergedInterval struct {
	start, end int64
	first      timeline.Activity
	// aside marks an interval set aside rather than one of occupancy. The
	// idle before it has no launch after it to be classified against.
	aside bool
}

// mergeIntervals collapses overlapping and touching activity intervals into
// the spans during which the device was busy. Activities must be sorted by
// start then end. A new activity that starts at or before the running end
// extends it; anything later opens a new interval.
func mergeIntervals(acts []timeline.Activity) []mergedInterval {
	var merged []mergedInterval
	for _, a := range acts {
		if len(merged) == 0 {
			merged = append(merged, mergedInterval{start: a.Start, end: a.End, first: a})
			continue
		}
		last := &merged[len(merged)-1]
		if a.Start <= last.end {
			if a.End > last.end {
				last.end = a.End
			}
			continue
		}
		merged = append(merged, mergedInterval{start: a.Start, end: a.End, first: a})
	}
	return merged
}

// gapSpans are the non-device spans offered to one device's timeline.
type gapSpans struct {
	overhead, sync, graph []timeline.Span
	// aside is the intervals set aside; see GapOptions.SetAside.
	aside []timeline.Span
}

// overlapsAny reports whether the record [start, end) overlaps one of
// spans, or, for a record of no duration, lies in one.
func overlapsAny(spans []timeline.Span, start, end int64) bool {
	for _, s := range spans {
		if start == end && s.Start <= start && start <= s.End || start < s.End && end > s.Start {
			return true
		}
	}
	return false
}

// withAside returns merged with the intervals set aside that lie between
// its first start and last end inserted in order, each marked aside. No
// activity overlaps an interval set aside, so the result is still disjoint.
func withAside(merged []mergedInterval, aside []timeline.Span) []mergedInterval {
	if len(aside) == 0 || len(merged) == 0 {
		return merged
	}
	lo, hi := merged[0].start, merged[len(merged)-1].end
	out := append([]mergedInterval(nil), merged...)
	for _, s := range aside {
		if s.Start >= lo && s.End <= hi && s.End > s.Start {
			out = append(out, mergedInterval{start: s.Start, end: s.End, aside: true})
		}
	}
	sort.SliceStable(out, func(i, j int) bool { return out[i].start < out[j].start })
	return out
}

// graphSpansForDevice is spansForDevice over the graph envelopes, which are
// kept as activities so they can be promoted onto the timeline whole.
func graphSpansForDevice(spans []timeline.Activity, device uint32) []timeline.Span {
	var out []timeline.Span
	for _, s := range spans {
		if s.Device == device {
			out = append(out, timeline.Span{Device: s.Device, Start: s.Start, End: s.End})
		}
	}
	return out
}

func spansForDevice(spans []timeline.Span, device uint32) []timeline.Span {
	var out []timeline.Span
	for _, s := range spans {
		if s.Device == device {
			out = append(out, s)
		}
	}
	return out
}

// overlayIdle reports how much of the idle in gaps is covered by spans, and
// how many gaps at least one span touched. Gaps are sorted and disjoint.
func overlayIdle(gaps, spans []timeline.Span) (int64, int) {
	if len(gaps) == 0 || len(spans) == 0 {
		return 0, 0
	}

	// Merge spans first so overlapping time is counted once, then walk the
	// union and the gaps in order. Keep the caller's spans unchanged.
	spans = slices.Clone(spans)
	sort.Slice(spans, func(i, j int) bool { return spans[i].Start < spans[j].Start })
	union := spans[:0]
	for _, span := range spans {
		if span.End <= span.Start {
			continue
		}
		if n := len(union); n > 0 && span.Start <= union[n-1].End {
			union[n-1].End = max64(union[n-1].End, span.End)
			continue
		}
		union = append(union, span)
	}

	var total int64
	var touched int
	for _, gap := range gaps {
		for len(union) > 0 && union[0].End <= gap.Start {
			union = union[1:]
		}
		if len(union) == 0 {
			break
		}
		if union[0].Start < gap.End {
			touched++
		}
		for len(union) > 0 && union[0].Start < gap.End {
			span := union[0]
			total += min64(gap.End, span.End) - max64(gap.Start, span.Start)
			if span.End > gap.End {
				break
			}
			union = union[1:]
		}
	}
	return total, touched
}

func computeStats(acts []timeline.Activity, apis func(timeline.Activity) (timeline.Span, bool), label string, spans gapSpans) *GapStats {
	if len(acts) == 0 {
		return nil
	}
	merged := mergeIntervals(acts)
	stats := &GapStats{Scope: "device-wide recorded activity", Window: "first activity start to last activity end", Label: label, Activities: len(acts), MergedIntervals: len(merged)}
	// The span runs to the greatest end, which is not the end of the last
	// activity by start order: acts is sorted by (start, end), so a long
	// activity containing a shorter one sorts first and its end is the larger.
	// Taking acts[len-1].end there reports a span shorter than the busy time
	// measured inside it, and "% of span" then exceeds 100. merged already
	// carries a running maximum, so its last end is the true one.
	stats.SpanNanos = merged[len(merged)-1].end - merged[0].start
	merged = withAside(merged, spans.aside)
	for _, m := range merged {
		if m.aside {
			// Time set aside is no part of the span the workload is
			// measured over: the span stays active plus idle.
			stats.SetAsideNanos += m.end - m.start
			stats.SpanNanos -= m.end - m.start
			continue
		}
		stats.ActiveNanos += m.end - m.start
	}
	classGaps := map[string][]int64{}
	var gaps []int64
	var idle []timeline.Span
	for i := 0; i+1 < len(merged); i++ {
		prevEnd, nextStart := merged[i].end, merged[i+1].start
		gap := nextStart - prevEnd
		if gap <= 0 {
			continue
		}
		gaps = append(gaps, gap)
		idle = append(idle, timeline.Span{Start: prevEnd, End: nextStart})
		api, ok := apis(merged[i+1].first)
		if merged[i+1].aside {
			ok = false
		}
		if !ok {
			classGaps[ClassUnmatched] = append(classGaps[ClassUnmatched], gap)
			stats.Attribution.UnattributedNanos += gap
			continue
		}
		switch {
		case api.End <= prevEnd:
			classGaps[ClassHostAhead] = append(classGaps[ClassHostAhead], gap)
			stats.Attribution.HardwareNanos += gap
		case api.Start <= prevEnd:
			classGaps[ClassHostDuring] = append(classGaps[ClassHostDuring], gap)
			stats.Attribution.DriverSubmitNanos += min64(api.End-prevEnd, gap)
			stats.Attribution.HardwareNanos += max64(0, nextStart-api.End)
		default:
			classGaps[ClassHostBehind] = append(classGaps[ClassHostBehind], gap)
			starved := min64(api.Start-prevEnd, gap)
			stats.Attribution.HostBehindNanos += starved
			stats.Attribution.DriverSubmitNanos += min64(api.End-api.Start, max64(0, gap-starved))
			stats.Attribution.HardwareNanos += max64(0, nextStart-api.End)
		}
	}
	for _, g := range gaps {
		stats.IdleNanos += g
	}
	stats.UnknownCauseNanos = stats.IdleNanos
	stats.GapCount = len(gaps)
	stats.Distribution = describeGaps(gaps)
	stats.Overlay.CuptiOverheadNanos, stats.Overlay.CuptiOverheadGaps = overlayIdle(idle, spans.overhead)
	stats.Overlay.SyncNanos, stats.Overlay.SyncGaps = overlayIdle(idle, spans.sync)
	stats.Overlay.GraphReplayNanos, stats.Overlay.GraphReplayGaps = overlayIdle(idle, spans.graph)
	if total := stats.ActiveNanos + stats.IdleNanos; total > 0 {
		stats.DutyCyclePct = float64(stats.ActiveNanos) / float64(total) * 100
	}
	for _, name := range []string{ClassHostAhead, ClassHostDuring, ClassHostBehind, ClassUnmatched} {
		g := classGaps[name]
		class := Class{Name: name, Meaning: classMeaning[name], Count: len(g)}
		for _, v := range g {
			class.IdleNanos += v
		}
		if len(g) != 0 {
			sorted := append([]int64(nil), g...)
			sort.Slice(sorted, func(i, j int) bool { return sorted[i] < sorted[j] })
			class.Median = NearestRank(sorted, 50)
			class.Mean = float64(class.IdleNanos) / float64(len(g))
		}
		stats.Concurrency = append(stats.Concurrency, class)
	}
	return stats
}

// describeGaps reports the gap distribution. The median is reported alongside
// the mean everywhere: on sub-millisecond work one scheduling hiccup moves the
// mean past the effect being measured and leaves the median where it was.
func describeGaps(gaps []int64) GapDistribution {
	if len(gaps) == 0 {
		return GapDistribution{}
	}
	sorted := append([]int64(nil), gaps...)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i] < sorted[j] })
	var sum int64
	for _, g := range sorted {
		sum += g
	}
	var secondMax int64
	if len(sorted) > 1 {
		secondMax = sorted[len(sorted)-2]
	}
	return GapDistribution{
		Min:    sorted[0],
		P25:    NearestRank(sorted, 25),
		Median: NearestRank(sorted, 50),
		P75:    NearestRank(sorted, 75),
		P90:    NearestRank(sorted, 90),
		P99:    NearestRank(sorted, 99),
		Max:    sorted[len(sorted)-1],
		Mean:   float64(sum) / float64(len(sorted)),

		SecondMax: secondMax,
	}
}

func min64(a, b int64) int64 {
	if a < b {
		return a
	}
	return b
}

func max64(a, b int64) int64 {
	if a > b {
		return a
	}
	return b
}

// timingAPIs retains only unique calls in one domain and process generation.
// Graph node correlation supplies timing context only: it cannot establish
// whether the call constructed or replayed the graph.
func timingAPIs(records timeline.Records, domain string) func(timeline.Activity) (timeline.Span, bool) {
	type key struct {
		journal     string
		correlation uint32
	}
	calls := make(map[key]timeline.Span)
	counts := make(map[key]int)
	for _, c := range records.Calls {
		if c.Domain != domain || c.Journal == "" || c.Correlation == 0 {
			continue
		}
		k := key{c.Journal, c.Correlation}
		counts[k]++
		calls[k] = timeline.Span{Start: c.Start, End: c.End}
	}
	return func(a timeline.Activity) (timeline.Span, bool) {
		if domain == "runtime" && (a.Subtype == "memcpy" || a.Subtype == "memset") {
			return timeline.Span{}, false
		}
		k := key{a.Journal, a.Correlation}
		c := calls[k]
		return c, counts[k] == 1 && c.End >= c.Start
	}
}

// minDriverTimingCoveragePct is a near-empty join threshold. Driver context
// stays preferred unless fewer than one in twenty activities associate.
const minDriverTimingCoveragePct = 5

func selectGapAPIs(records timeline.Records, requested string) (string, func(timeline.Activity) (timeline.Span, bool), GapAPISelection, error) {
	selection := GapAPISelection{Activities: len(records.Activities)}
	domain := requested
	if domain == "" || domain == "auto" {
		domain = "driver"
	}
	match := func(api func(timeline.Activity) (timeline.Span, bool)) int {
		n := 0
		for _, a := range records.Activities {
			if _, ok := api(a); ok {
				n++
			}
		}
		return n
	}
	switch domain {
	case "driver", "runtime":
	default:
		return "", nil, selection, fmt.Errorf("unknown API domain %q", requested)
	}
	apis := timingAPIs(records, domain)
	if domain == "runtime" {
		selection.RuntimeTried = true
		selection.RuntimeMatched = match(apis)
		return domain, apis, selection, nil
	}
	selection.DriverMatched = match(apis)
	if requested != "auto" || selection.Activities == 0 || float64(selection.DriverMatched)*100 >= minDriverTimingCoveragePct*float64(selection.Activities) {
		return domain, apis, selection, nil
	}
	rt := timingAPIs(records, "runtime")
	selection.RuntimeTried = true
	selection.RuntimeMatched = match(rt)
	if selection.RuntimeMatched > selection.DriverMatched {
		return "runtime", rt, selection, nil
	}
	return domain, apis, selection, nil
}
