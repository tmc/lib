package advise

import (
	"encoding/json"
	"fmt"
	"io"
	"math"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"text/tabwriter"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

// BatchMBucket records one distinct observed per-step token count (batch M).
type BatchMBucket struct {
	M        int     `json:"m"`
	Steps    int     `json:"steps"`
	SharePct float64 `json:"share_pct"`
}

// BatchMHistogram summarizes the distribution of per-step token counts (batch M)
// observed within a capture or window. Steps without NVTX token-count metadata
// are counted in UnknownSteps and are never inferred or fabricated from kernel
// launch geometry or MoE scalar arguments.
type BatchMHistogram struct {
	Window          string         `json:"window,omitempty"`
	Boundary        StepBoundary   `json:"boundary,omitempty"`
	TotalSteps      int            `json:"total_steps"`
	KnownSteps      int            `json:"known_steps"`
	UnknownSteps    int            `json:"unknown_steps"`
	UnknownSharePct float64        `json:"unknown_share_pct"`
	UniqueM         []int          `json:"unique_m"`
	P50M            int            `json:"p50_m,omitempty"`
	P95M            int            `json:"p95_m,omitempty"`
	MaxM            int            `json:"max_m,omitempty"`
	Buckets         []BatchMBucket `json:"buckets"`
}

// BatchMOptions configures [BuildBatchMHistogram] and [ExtractBatchMHistogram].
// Zero values select defaults.
type BatchMOptions struct {
	// Window is an optional display label recorded on the returned histogram.
	Window string

	// Keep, when non-nil, retains only steps whose [start, end] interval is
	// accepted by Keep.
	Keep func(start, end int64) bool

	// NVTXStepPattern matches NVTX range names used as step boundaries when
	// segmenting by NVTX. When nil, the default step pattern is used.
	NVTXStepPattern *regexp.Regexp

	// PreferNVTX segments steps from NVTX ranges even when CUDA Graph replay
	// envelopes are also present.
	PreferNVTX bool
}

var (
	kvTokenPattern = regexp.MustCompile(`(?i)(?:^|[\s,;:(\[{])(num_tokens|tokens|batch_size|batch|bs)\s*[:=]\s*(\d+)(?:\b|$)`)
	tokenKeyOrder  = []string{"num_tokens", "tokens", "batch_size", "batch", "bs"}
)

// ParseStepTokenCount extracts a positive per-step token count (batch M) from
// an NVTX range name. It recognizes structured "cudaprof:v1 {...}" JSON
// payloads and key=value markers (such as SGLang's "num_tokens=..." / "bs=..."
// or generic "tokens=..." / "batch=..."). Explicit token-count keys take
// precedence over batch-size keys. Zero or missing values return (0, false).
func ParseStepTokenCount(marker string) (int, bool) {
	s := strings.TrimSpace(marker)
	if s == "" {
		return 0, false
	}

	// 1. Structured "cudaprof:v1 {...}" JSON marker.
	if idx := strings.Index(s, "cudaprof:v1 "); idx >= 0 {
		payload := strings.TrimSpace(s[idx+len("cudaprof:v1 "):])
		if strings.HasPrefix(payload, "{") {
			var obj map[string]any
			if err := json.Unmarshal([]byte(payload), &obj); err == nil {
				for _, key := range tokenKeyOrder {
					if raw, ok := obj[key]; ok {
						if v, ok := positiveJSONInt(raw); ok {
							return v, true
						}
					}
				}
			}
		}
	}

	// 2. Key=value or key:value markers (e.g. SGLang or generic NVTX ranges).
	matches := kvTokenPattern.FindAllStringSubmatch(s, -1)
	if len(matches) == 0 {
		return 0, false
	}
	found := make(map[string]int, len(matches))
	for _, m := range matches {
		key := strings.ToLower(m[1])
		v, err := strconv.Atoi(m[2])
		if err != nil || v <= 0 {
			continue
		}
		if _, exists := found[key]; !exists {
			found[key] = v
		}
	}
	for _, key := range tokenKeyOrder {
		if v, ok := found[key]; ok && v > 0 {
			return v, true
		}
	}
	return 0, false
}

func positiveJSONInt(v any) (int, bool) {
	switch x := v.(type) {
	case float64:
		if x > 0 && x == math.Trunc(x) && x <= float64(math.MaxInt) {
			return int(x), true
		}
	case int:
		if x > 0 {
			return x, true
		}
	case int64:
		if x > 0 && x <= math.MaxInt {
			return int(x), true
		}
	case json.Number:
		if n, err := x.Int64(); err == nil && n > 0 && n <= math.MaxInt {
			return int(n), true
		}
	}
	return 0, false
}

// ExtractBatchMHistogram decodes journals from cap and builds its per-window
// batch-M histogram.
func ExtractBatchMHistogram(cap *obsprofcore.Capture, opts BatchMOptions) (*BatchMHistogram, error) {
	if cap == nil {
		return nil, fmt.Errorf("batch-m histogram: nil capture")
	}
	journals, err := timeline.Journals(cap)
	if err != nil {
		return nil, fmt.Errorf("batch-m histogram: %w", err)
	}
	recs, err := timeline.Decode(journals, timeline.MaxRecords, obsprofcore.MaxCaptureInputBytes)
	if err != nil {
		return nil, fmt.Errorf("batch-m histogram: %w", err)
	}
	return BuildBatchMHistogram(recs, opts), nil
}

type histStep struct {
	journal     string
	start       int64
	end         int64
	correlation uint32
	boundary    StepBoundary
	tokenM      int
	hasTokenM   bool
}

type parsedRange struct {
	r      timeline.Range
	tokenM int
	dur    int64
}

// BuildBatchMHistogram extracts per-step token counts (batch M) from decoded
// journal records and aggregates them into a deterministic histogram.
func BuildBatchMHistogram(records timeline.Records, opts BatchMOptions) *BatchMHistogram {
	pattern := opts.NVTXStepPattern
	if pattern == nil {
		pattern = defaultNVTXStepPattern
	}

	// Pre-parse NVTX ranges that carry a positive token count.
	tokenRanges := make([]parsedRange, 0)
	for _, r := range records.Ranges {
		if r.End < r.Start {
			continue
		}
		if m, ok := ParseStepTokenCount(r.Name); ok {
			tokenRanges = append(tokenRanges, parsedRange{
				r:      r,
				tokenM: m,
				dur:    r.End - r.Start,
			})
		}
	}

	steps := segmentHistSteps(records, tokenRanges, pattern, opts.PreferNVTX)

	hist := &BatchMHistogram{
		Window:  opts.Window,
		UniqueM: []int{},
		Buckets: []BatchMBucket{},
	}

	counts := make(map[int]int)
	var knownSamples []int64
	for _, st := range steps {
		if opts.Keep != nil && !opts.Keep(st.start, st.end) {
			continue
		}
		if hist.Boundary == "" {
			hist.Boundary = st.boundary
		}
		hist.TotalSteps++
		if st.hasTokenM && st.tokenM > 0 {
			hist.KnownSteps++
			counts[st.tokenM]++
			knownSamples = append(knownSamples, int64(st.tokenM))
		} else {
			hist.UnknownSteps++
		}
	}

	if hist.TotalSteps == 0 {
		return hist
	}

	if hist.UnknownSteps > 0 {
		hist.UnknownSharePct = roundPct(hist.UnknownSteps, hist.TotalSteps)
	}

	if len(counts) > 0 {
		hist.UniqueM = make([]int, 0, len(counts))
		for m := range counts {
			hist.UniqueM = append(hist.UniqueM, m)
		}
		sort.Ints(hist.UniqueM)

		hist.Buckets = make([]BatchMBucket, 0, len(hist.UniqueM))
		for _, m := range hist.UniqueM {
			c := counts[m]
			hist.Buckets = append(hist.Buckets, BatchMBucket{
				M:        m,
				Steps:    c,
				SharePct: roundPct(c, hist.TotalSteps),
			})
		}
		hist.P50M = int(percentileInt64(knownSamples, 0.50))
		hist.P95M = int(percentileInt64(knownSamples, 0.95))
		hist.MaxM = hist.UniqueM[len(hist.UniqueM)-1]
	}

	return hist
}

func roundPct(part, total int) float64 {
	if total <= 0 {
		return 0
	}
	return math.Round(float64(part)*10000.0/float64(total)) / 100.0
}

func segmentHistSteps(
	records timeline.Records,
	tokenRanges []parsedRange,
	pattern *regexp.Regexp,
	preferNVTX bool,
) []histStep {
	if preferNVTX {
		if steps := histStepsFromNVTX(records.Ranges, tokenRanges, pattern); len(steps) > 0 {
			return steps
		}
	}
	if len(records.Graphs) > 0 {
		return histStepsFromGraphs(records.Graphs, records.APIs, tokenRanges)
	}
	if steps := histStepsFromGraphNodes(records.Activities, records.APIs, tokenRanges); len(steps) > 0 {
		return steps
	}
	return histStepsFromNVTX(records.Ranges, tokenRanges, pattern)
}

func histStepsFromGraphs(
	graphs []timeline.Activity,
	apis map[uint32]timeline.Span,
	tokenRanges []parsedRange,
) []histStep {
	sorted := make([]timeline.Activity, 0, len(graphs))
	for _, g := range graphs {
		if g.End > g.Start {
			sorted = append(sorted, g)
		}
	}
	sort.Slice(sorted, func(i, j int) bool {
		if sorted[i].Start != sorted[j].Start {
			return sorted[i].Start < sorted[j].Start
		}
		return sorted[i].End < sorted[j].End
	})

	steps := make([]histStep, 0, len(sorted))
	for _, g := range sorted {
		m, ok := enclosingTokenCount(g.Journal, g.Start, g.End, g.Correlation, apis, tokenRanges)
		steps = append(steps, histStep{
			journal:     g.Journal,
			start:       g.Start,
			end:         g.End,
			correlation: g.Correlation,
			boundary:    StepBoundaryGraphReplay,
			tokenM:      m,
			hasTokenM:   ok,
		})
	}
	return steps
}

func histStepsFromGraphNodes(
	activities []timeline.Activity,
	apis map[uint32]timeline.Span,
	tokenRanges []parsedRange,
) []histStep {
	type key struct {
		journal     string
		graphID     uint32
		correlation uint32
	}
	type bounds struct {
		start, end int64
	}
	groups := make(map[key]bounds)
	for _, a := range activities {
		if a.GraphID == 0 || a.Correlation == 0 || a.End <= a.Start {
			continue
		}
		k := key{a.Journal, a.GraphID, a.Correlation}
		if b, exists := groups[k]; exists {
			groups[k] = bounds{start: min(b.start, a.Start), end: max(b.end, a.End)}
		} else {
			groups[k] = bounds{start: a.Start, end: a.End}
		}
	}
	if len(groups) == 0 {
		return nil
	}
	steps := make([]histStep, 0, len(groups))
	for k, b := range groups {
		m, ok := enclosingTokenCount(k.journal, b.start, b.end, k.correlation, apis, tokenRanges)
		steps = append(steps, histStep{
			journal:     k.journal,
			start:       b.start,
			end:         b.end,
			correlation: k.correlation,
			boundary:    StepBoundaryGraphReplay,
			tokenM:      m,
			hasTokenM:   ok,
		})
	}
	sort.Slice(steps, func(i, j int) bool {
		if steps[i].start != steps[j].start {
			return steps[i].start < steps[j].start
		}
		return steps[i].end < steps[j].end
	})
	return steps
}

func histStepsFromNVTX(
	ranges []timeline.Range,
	tokenRanges []parsedRange,
	pattern *regexp.Regexp,
) []histStep {
	// 1. Ranges matching NVTXStepPattern.
	var matched []timeline.Range
	for _, r := range ranges {
		if r.End > r.Start && pattern.MatchString(r.Name) {
			matched = append(matched, r)
		}
	}
	// 2. Fallback to SGLang worker forward_batch_generation ranges.
	if len(matched) == 0 {
		for _, r := range ranges {
			if r.End > r.Start && strings.HasPrefix(r.Name, "sglang:tp_worker.forward_batch_generation") {
				matched = append(matched, r)
			}
		}
	}
	// 3. Fallback to SGLang scheduler run_batch ranges.
	if len(matched) == 0 {
		for _, r := range ranges {
			if r.End > r.Start && strings.HasPrefix(r.Name, "sglang:scheduler.run_batch") {
				matched = append(matched, r)
			}
		}
	}
	// 4. Fallback to outermost non-nested ranges carrying a token-count marker.
	if len(matched) == 0 && len(tokenRanges) > 0 {
		candidates := make([]timeline.Range, 0, len(tokenRanges))
		for _, pr := range tokenRanges {
			if pr.r.End > pr.r.Start {
				candidates = append(candidates, pr.r)
			}
		}
		matched = outermostRanges(candidates)
	}
	if len(matched) == 0 {
		return nil
	}

	sort.Slice(matched, func(i, j int) bool {
		if matched[i].Start != matched[j].Start {
			return matched[i].Start < matched[j].Start
		}
		return matched[i].End < matched[j].End
	})

	steps := make([]histStep, 0, len(matched))
	for _, r := range matched {
		m, ok := ParseStepTokenCount(r.Name)
		if !ok {
			m, ok = enclosingRangeTokenCount(r, tokenRanges)
		}
		steps = append(steps, histStep{
			journal:   r.Journal,
			start:     r.Start,
			end:       r.End,
			boundary:  StepBoundaryNVTX,
			tokenM:    m,
			hasTokenM: ok,
		})
	}
	return steps
}

func outermostRanges(ranges []timeline.Range) []timeline.Range {
	if len(ranges) <= 1 {
		return ranges
	}
	sorted := append([]timeline.Range(nil), ranges...)
	sort.Slice(sorted, func(i, j int) bool {
		if sorted[i].Journal != sorted[j].Journal {
			return sorted[i].Journal < sorted[j].Journal
		}
		if sorted[i].Thread != sorted[j].Thread {
			return sorted[i].Thread < sorted[j].Thread
		}
		if sorted[i].Start != sorted[j].Start {
			return sorted[i].Start < sorted[j].Start
		}
		return sorted[i].End > sorted[j].End
	})
	var out []timeline.Range
	for _, r := range sorted {
		if len(out) > 0 {
			prev := out[len(out)-1]
			if prev.Journal == r.Journal && prev.Thread == r.Thread && r.Start >= prev.Start && r.End <= prev.End {
				continue
			}
		}
		out = append(out, r)
	}
	return out
}

func enclosingRangeTokenCount(target timeline.Range, tokenRanges []parsedRange) (int, bool) {
	bestIdx := -1
	for i, pr := range tokenRanges {
		if target.Journal != "" && pr.r.Journal != "" && pr.r.Journal != target.Journal {
			continue
		}
		if target.Thread != 0 && pr.r.Thread != 0 && pr.r.Thread != target.Thread {
			continue
		}
		if pr.r.Start <= target.Start && pr.r.End >= target.End {
			if bestIdx < 0 || pr.dur < tokenRanges[bestIdx].dur {
				bestIdx = i
			}
		}
	}
	if bestIdx >= 0 {
		return tokenRanges[bestIdx].tokenM, true
	}
	return 0, false
}

func enclosingTokenCount(
	journal string,
	start, end int64,
	correlation uint32,
	apis map[uint32]timeline.Span,
	tokenRanges []parsedRange,
) (int, bool) {
	if len(tokenRanges) == 0 {
		return 0, false
	}

	// 1. Prefer API host launch timestamp correlation.
	if correlation != 0 {
		if api, ok := apis[correlation]; ok {
			// First try matching host thread + journal.
			if m, found := pickNarrowestContaining(api.Start, journal, api.Thread, true, tokenRanges); found {
				return m, true
			}
			// Fallback: same journal, any thread.
			if m, found := pickNarrowestContaining(api.Start, journal, 0, false, tokenRanges); found {
				return m, true
			}
		}
	}

	// 2. Fallback when API correlation is absent: NVTX range overlapping [start, end].
	bestIdx := -1
	for i, pr := range tokenRanges {
		if journal != "" && pr.r.Journal != "" && pr.r.Journal != journal {
			continue
		}
		if pr.r.End >= start && pr.r.Start <= end {
			if bestIdx < 0 || pr.dur < tokenRanges[bestIdx].dur {
				bestIdx = i
			}
		}
	}
	if bestIdx >= 0 {
		return tokenRanges[bestIdx].tokenM, true
	}
	return 0, false
}

func pickNarrowestContaining(ts int64, journal string, thread uint32, matchThread bool, tokenRanges []parsedRange) (int, bool) {
	bestIdx := -1
	for i, pr := range tokenRanges {
		if journal != "" && pr.r.Journal != "" && pr.r.Journal != journal {
			continue
		}
		if matchThread && thread != 0 && pr.r.Thread != 0 && pr.r.Thread != thread {
			continue
		}
		if ts >= pr.r.Start && ts <= pr.r.End {
			if bestIdx < 0 || pr.dur < tokenRanges[bestIdx].dur {
				bestIdx = i
			}
		}
	}
	if bestIdx >= 0 {
		return tokenRanges[bestIdx].tokenM, true
	}
	return 0, false
}

// WriteTable renders the batch-M histogram as an aligned plain-text table.
func (h *BatchMHistogram) WriteTable(w io.Writer) error {
	if h == nil {
		return nil
	}
	header := "Batch-M (per-step token count) histogram"
	if h.Window != "" {
		header += fmt.Sprintf(" [window: %s]", h.Window)
	}
	fmt.Fprintf(w, "%s\n", header)
	if h.TotalSteps == 0 {
		fmt.Fprintln(w, "  (no decode steps detected)")
		return nil
	}
	uniqueStr := "[]"
	if len(h.UniqueM) > 0 {
		parts := make([]string, len(h.UniqueM))
		for i, m := range h.UniqueM {
			parts[i] = strconv.Itoa(m)
		}
		uniqueStr = "[" + strings.Join(parts, ", ") + "]"
	}
	fmt.Fprintf(w, "  steps: %d total (%d known, %d unknown / %.2f%%); unique_m: %s",
		h.TotalSteps, h.KnownSteps, h.UnknownSteps, h.UnknownSharePct, uniqueStr)
	if h.KnownSteps > 0 {
		fmt.Fprintf(w, "; p50=%d p95=%d max=%d", h.P50M, h.P95M, h.MaxM)
	}
	fmt.Fprintln(w)

	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "  BATCH_M\tSTEPS\tSHARE%")
	for _, b := range h.Buckets {
		fmt.Fprintf(tw, "  %d\t%d\t%.2f%%\n", b.M, b.Steps, b.SharePct)
	}
	if h.UnknownSteps > 0 {
		fmt.Fprintf(tw, "  unknown\t%d\t%.2f%%\n", h.UnknownSteps, h.UnknownSharePct)
	}
	return tw.Flush()
}

// Table returns the plain-text table rendering of h.
func (h *BatchMHistogram) Table() string {
	var sb strings.Builder
	_ = h.WriteTable(&sb)
	return sb.String()
}
