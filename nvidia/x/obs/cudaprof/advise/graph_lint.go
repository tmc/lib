package advise

import (
	"bytes"
	"cmp"
	"fmt"
	"io"
	"math"
	"regexp"
	"slices"
	"sort"
	"strconv"
	"strings"
	"text/tabwriter"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

// EagerBurstClass distinguishes intentional breakable-prefill attention splits
// from real CUDA Graph capture fallbacks.
type EagerBurstClass string

const (
	// EagerClassIntentionalAttentionSplit identifies eager attention kernels
	// (FlashAttention / FA4 / FlashInfer / FMHA) cleanly bracketed between
	// breakable prefill segment graph replays without a graph-breaking host API.
	EagerClassIntentionalAttentionSplit EagerBurstClass = "intentional_attention_split"

	// EagerClassRealFallback identifies an unexpected eager kernel burst that
	// broke or bypassed CUDA Graph execution.
	EagerClassRealFallback EagerBurstClass = "real_fallback"
)

// DefaultPrefillBuckets returns a fresh copy of the default 58-bucket
// breakable prefill token schedule (covering 1..32768 tokens).
func DefaultPrefillBuckets() []int {
	return []int{
		1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 160, 192, 224, 256,
		320, 384, 448, 512,
		640, 768, 896, 1024, 1152, 1280, 1408, 1536, 1664, 1792, 1920, 2048,
		2304, 2560, 2816, 3072, 3328, 3584, 3840, 4096,
		4608, 5120, 5632, 6144, 6656, 7168, 7680, 8192,
		9216, 10240, 11264, 12288, 13312, 14336, 15360, 16384,
		24576, 32768,
	}
}

// DefaultDecodeBuckets returns a fresh copy of the default 8-bucket decode
// token schedule (covering 1..128 tokens).
func DefaultDecodeBuckets() []int {
	return []int{1, 2, 4, 8, 16, 32, 64, 128}
}

// GraphLintOptions configures [LintGraphs] and [ExtractGraphLint]. Zero values
// select defaults.
type GraphLintOptions struct {
	// Window is an optional display label recorded on the returned report.
	Window string

	// Keep, when non-nil, retains only events whose [start, end] interval is
	// accepted by Keep.
	Keep func(start, end int64) bool

	// StackSamples supplies optional Python wall-stack samples for attributing
	// real eager fallbacks to Python file:line/function locations. When nil in
	// [ExtractGraphLint], retained stacks-python-wall-*.jsonl capture
	// attachments are decoded automatically.
	StackSamples []obsprofcore.StackSample

	// PrefillBuckets overrides [DefaultPrefillBuckets] (58 buckets).
	PrefillBuckets []int

	// DecodeBuckets overrides [DefaultDecodeBuckets] (8 buckets).
	DecodeBuckets []int

	// MaxBuckets caps the number of buckets in each recommended tighter bucket
	// schedule. When <= 0, the advisor selects the smallest bucket count that
	// reaches the pad-waste elbow.
	MaxBuckets int

	// NVTXStepPattern optionally overrides the NVTX step pattern used when
	// building per-step batch-M histograms.
	NVTXStepPattern *regexp.Regexp

	// MaxRecords and JournalBytes bound journal decoding in [ExtractGraphLint].
	// Zero values use timeline.MaxRecords and obsprofcore.MaxCaptureInputBytes.
	MaxRecords   int64
	JournalBytes int64
}

// GraphLintTrigger names the CUDA host API call (or synchronization/dependency
// event) that immediately preceded a real eager fallback.
type GraphLintTrigger struct {
	API                  string `json:"api"`
	Domain               string `json:"domain,omitempty"`
	Start                int64  `json:"start"`
	End                  int64  `json:"end"`
	Thread               uint32 `json:"thread,omitempty"`
	Correlation          uint32 `json:"correlation,omitempty"`
	DeltaToFallbackNanos int64  `json:"delta_to_fallback_nanos,omitempty"`
}

// GraphLintPythonCause identifies the Python call site overlapping a real
// eager fallback when wall-stack samples are retained.
type GraphLintPythonCause struct {
	File           string                   `json:"file,omitempty"`
	Line           uint32                   `json:"line,omitempty"`
	Function       string                   `json:"function"`
	Location       string                   `json:"location"`
	MatchedSamples int                      `json:"matched_samples"`
	Frames         []obsprofcore.StackFrame `json:"frames,omitempty"`
}

// GraphLintStreamPosition locates an eager burst on its CUDA stream relative
// to surrounding graph replays.
type GraphLintStreamPosition struct {
	Device                 uint32 `json:"device"`
	Stream                 uint32 `json:"stream"`
	StreamOrdinal          int    `json:"stream_ordinal"`
	AfterGraphID           uint32 `json:"after_graph_id,omitempty"`
	BeforeGraphID          uint32 `json:"before_graph_id,omitempty"`
	AfterReplayIndex       int    `json:"after_replay_index,omitempty"`
	GapFromPrevReplayNanos int64  `json:"gap_from_prev_replay_nanos,omitempty"`
	GapToNextReplayNanos   int64  `json:"gap_to_next_replay_nanos,omitempty"`
}

// EagerBurstFinding describes one contiguous eager kernel burst and whether it
// is an intentional breakable-prefill attention split or a real fallback.
type EagerBurstFinding struct {
	Class             EagerBurstClass         `json:"class"`
	Phase             timeline.Phase          `json:"phase"`
	Reason            string                  `json:"reason"`
	AttributionSource string                  `json:"attribution_source"`
	Journal           string                  `json:"journal,omitempty"`
	Start             int64                   `json:"start"`
	End               int64                   `json:"end"`
	DurationNanos     int64                   `json:"duration_nanos"`
	GPUNanos          int64                   `json:"gpu_nanos"`
	KernelCount       int                     `json:"kernel_count"`
	FirstKernel       string                  `json:"first_kernel"`
	Kernels           []string                `json:"kernels,omitempty"`
	StreamPosition    GraphLintStreamPosition `json:"stream_position"`
	Trigger           *GraphLintTrigger       `json:"trigger,omitempty"`
	PythonCause       *GraphLintPythonCause   `json:"python_cause,omitempty"`
}

// BucketPadEntry records pad-waste statistics for one distinct observed step
// token count M under a bucket schedule.
type BucketPadEntry struct {
	M                int     `json:"m"`
	Steps            int     `json:"steps"`
	AssignedBucket   int     `json:"assigned_bucket,omitempty"`
	PadTokensPerStep int     `json:"pad_tokens_per_step,omitempty"`
	TotalPadTokens   int64   `json:"total_pad_tokens,omitempty"`
	PadWastePct      float64 `json:"pad_waste_pct,omitempty"`
	Overflow         bool    `json:"overflow,omitempty"`
}

// BucketPadWasteReport summarizes bucket padding waste for an observed batch-M
// distribution and recommends a tighter DP-optimal bucket schedule.
type BucketPadWasteReport struct {
	Phase                     string           `json:"phase"`
	TotalSteps                int              `json:"total_steps"`
	CoveredSteps              int              `json:"covered_steps"`
	OverflowSteps             int              `json:"overflow_steps,omitempty"`
	UniqueM                   []int            `json:"unique_m"`
	CurrentBuckets            []int            `json:"current_buckets"`
	CurrentBucketCount        int              `json:"current_bucket_count"`
	UsedBucketCount           int              `json:"used_bucket_count"`
	RealTokens                int64            `json:"real_tokens"`
	PaddedTokens              int64            `json:"padded_tokens"`
	PadWasteTokens            int64            `json:"pad_waste_tokens"`
	PadWastePct               float64          `json:"pad_waste_pct"`
	Entries                   []BucketPadEntry `json:"entries"`
	RecommendedBuckets        []int            `json:"recommended_buckets,omitempty"`
	RecommendedBucketCount    int              `json:"recommended_bucket_count,omitempty"`
	RecommendedPadWasteTokens int64            `json:"recommended_pad_waste_tokens"`
	RecommendedPadWastePct    float64          `json:"recommended_pad_waste_pct"`
	PadWasteReductionPct      float64          `json:"pad_waste_reduction_pct"`
	SavedGraphs               int              `json:"saved_graphs"`
	RecommendationMethod      string           `json:"recommendation_method,omitempty"`
	Summary                   string           `json:"summary"`
}

// GraphLintReport combines eager-fallback cause attribution and bucket
// pad-waste recommendations for a capture or rank.
type GraphLintReport struct {
	Window                     string                `json:"window,omitempty"`
	Rank                       string                `json:"rank,omitempty"`
	Process                    uint64                `json:"process,omitempty"`
	Generation                 uint64                `json:"generation,omitempty"`
	Devices                    []uint32              `json:"devices,omitempty"`
	Command                    string                `json:"command,omitempty"`
	TotalReplays               int                   `json:"total_replays"`
	GraphedKernels             int                   `json:"graphed_kernels"`
	EagerKernels               int                   `json:"eager_kernels"`
	IntentionalAttentionSplits int                   `json:"intentional_attention_splits"`
	IntentionalSplitKernels    int                   `json:"intentional_split_kernels"`
	IntentionalSplitGPUNanos   int64                 `json:"intentional_split_gpu_nanos"`
	RealFallbacks              int                   `json:"real_fallbacks"`
	RealFallbackKernels        int                   `json:"real_fallback_kernels"`
	RealFallbackGPUNanos       int64                 `json:"real_fallback_gpu_nanos"`
	StackSamplesLoaded         int                   `json:"stack_samples_loaded,omitempty"`
	Bursts                     []EagerBurstFinding   `json:"bursts"`
	BatchM                     *BatchMHistogram      `json:"batch_m,omitempty"`
	PrefillPadWaste            *BucketPadWasteReport `json:"prefill_pad_waste,omitempty"`
	DecodePadWaste             *BucketPadWasteReport `json:"decode_pad_waste,omitempty"`
	OverallPadWaste            *BucketPadWasteReport `json:"overall_pad_waste,omitempty"`
}

const (
	graphLintBurstGapNanos          int64 = 2_000_000  // 2 ms
	graphLintPrefillBracketGapNanos int64 = 10_000_000 // 10 ms
	graphLintTriggerLookbackNanos   int64 = 5_000_000  // 5 ms
	graphLintStackMarginNanos       int64 = 2_000_000  // 2 ms
)

// ExtractGraphLint decodes journals (and any retained Python wall-stack
// samples) from cap and runs [LintGraphs].
func ExtractGraphLint(cap *obsprofcore.Capture, opts GraphLintOptions) (*GraphLintReport, error) {
	if cap == nil {
		return nil, fmt.Errorf("graph-lint: nil capture")
	}
	journals, err := timeline.Journals(cap)
	if err != nil {
		return nil, fmt.Errorf("graph-lint: %w", err)
	}
	maxRecs := opts.MaxRecords
	if maxRecs <= 0 {
		maxRecs = timeline.MaxRecords
	}
	maxBytes := opts.JournalBytes
	if maxBytes <= 0 {
		maxBytes = obsprofcore.MaxCaptureInputBytes
	}
	recs, err := timeline.Decode(journals, maxRecs, maxBytes)
	if err != nil {
		return nil, fmt.Errorf("graph-lint: %w", err)
	}
	if opts.StackSamples == nil {
		opts.StackSamples = extractPythonStackSamples(cap)
	}
	return LintGraphs(recs, opts), nil
}

func extractPythonStackSamples(cap *obsprofcore.Capture) []obsprofcore.StackSample {
	if cap == nil || len(cap.Files) == 0 {
		return nil
	}
	var names []string
	for name := range cap.Files {
		if strings.HasPrefix(name, "stacks-python-wall-") && strings.HasSuffix(name, ".jsonl") {
			names = append(names, name)
		}
	}
	sort.Strings(names)
	var out []obsprofcore.StackSample
	for _, name := range names {
		samples, err := obsprofcore.ReadSamples(bytes.NewReader(cap.Files[name]), obsprofcore.StackLimits{})
		if err != nil {
			continue
		}
		for _, s := range samples {
			if s.Type == "sample" && s.Language == "python" && len(s.Frames) > 0 {
				out = append(out, s)
			}
		}
	}
	return out
}

type lintCorrKey struct {
	journal string
	corr    uint32
}

type lintDeviceKey struct {
	journal string
	device  uint32
}

type lintStreamKey struct {
	journal string
	device  uint32
	stream  uint32
}

type lintIndexedActivity struct {
	idx int
	act timeline.Activity
}

type lintReplay struct {
	journal   string
	device    uint32
	stream    uint32
	graphID   uint32
	corr      uint32
	start     int64
	end       int64
	hostStart int64
	hostEnd   int64
	phase     timeline.Phase
	index     int // 1-based ordinal per device
}

// LintGraphs analyzes decoded timeline records for eager-fallback causes
// (distinguishing intentional breakable-prefill attention splits from real
// fallbacks) and CUDA graph bucket pad-waste.
func LintGraphs(records timeline.Records, opts GraphLintOptions) *GraphLintReport {
	prefillBuckets := sanitizeBuckets(opts.PrefillBuckets)
	if len(prefillBuckets) == 0 {
		prefillBuckets = DefaultPrefillBuckets()
	}
	decodeBuckets := sanitizeBuckets(opts.DecodeBuckets)
	if len(decodeBuckets) == 0 {
		decodeBuckets = DefaultDecodeBuckets()
	}

	report := &GraphLintReport{
		Window:             opts.Window,
		StackSamplesLoaded: len(opts.StackSamples),
		Bursts:             []EagerBurstFinding{},
	}

	// Map journal -> (Process, Generation) for matching Python stack samples.
	journalPID := make(map[string]uint64, len(records.Journals))
	journalGen := make(map[string]uint64, len(records.Journals))
	for _, j := range records.Journals {
		if j.Process != 0 {
			journalPID[j.Name] = j.Process
			journalGen[j.Name] = j.Generation
		}
	}

	// Index host API calls by (Journal, Correlation) and by Journal (sorted by Start).
	callByCorr := make(map[lintCorrKey]timeline.Call, len(records.Calls))
	callsByJournal := make(map[string][]timeline.Call)
	graphLaunchCorrs := make(map[lintCorrKey]bool)
	for _, c := range records.Calls {
		if c.Start <= 0 || c.End < c.Start {
			continue
		}
		callsByJournal[c.Journal] = append(callsByJournal[c.Journal], c)
		if c.Correlation != 0 {
			k := lintCorrKey{c.Journal, c.Correlation}
			if prev, ok := callByCorr[k]; !ok || (prev.Domain != "runtime" && c.Domain == "runtime") {
				callByCorr[k] = c
			}
		}
		if isLintGraphLaunchAPI(c.Name()) && c.Correlation != 0 {
			graphLaunchCorrs[lintCorrKey{c.Journal, c.Correlation}] = true
		}
	}
	for j := range callsByJournal {
		slices.SortFunc(callsByJournal[j], func(a, b timeline.Call) int {
			return cmp.Or(cmp.Compare(a.Start, b.Start), cmp.Compare(a.End, b.End))
		})
	}

	// Index kept kernel activities and compute stream ordinals (1-based per stream).
	var allKernels []lintIndexedActivity
	for i, a := range records.Activities {
		if a.End <= a.Start {
			continue
		}
		if a.Subtype != "" && !strings.EqualFold(a.Subtype, "kernel") {
			continue
		}
		if opts.Keep != nil && !opts.Keep(a.Start, a.End) {
			continue
		}
		allKernels = append(allKernels, lintIndexedActivity{idx: i, act: a})
	}
	slices.SortFunc(allKernels, func(a, b lintIndexedActivity) int {
		return cmp.Or(cmp.Compare(a.act.Start, b.act.Start), cmp.Compare(a.act.End, b.act.End), cmp.Compare(a.idx, b.idx))
	})
	streamOrdinal := make(map[int]int, len(allKernels))
	streamCounter := make(map[lintStreamKey]int)
	for _, ka := range allKernels {
		sk := lintStreamKey{ka.act.Journal, ka.act.Device, ka.act.Stream}
		streamCounter[sk]++
		streamOrdinal[ka.idx] = streamCounter[sk]
	}

	// Collect graph replays from records.Graphs and/or graphed kernel groups.
	type replayKey struct {
		journal string
		graphID uint32
		corr    uint32
	}
	replayMap := make(map[replayKey]*lintReplay)
	var replays []*lintReplay
	for _, g := range records.Graphs {
		if g.End <= g.Start {
			continue
		}
		if opts.Keep != nil && !opts.Keep(g.Start, g.End) {
			continue
		}
		rk := replayKey{g.Journal, g.GraphID, g.Correlation}
		rp := &lintReplay{
			journal: g.Journal,
			device:  g.Device,
			stream:  g.Stream,
			graphID: g.GraphID,
			corr:    g.Correlation,
			start:   g.Start,
			end:     g.End,
		}
		if c, ok := callByCorr[lintCorrKey{g.Journal, g.Correlation}]; ok {
			rp.hostStart = c.Start
			rp.hostEnd = c.End
		} else if api, ok := records.APIs[g.Correlation]; ok {
			rp.hostStart = api.Start
			rp.hostEnd = api.End
		}
		replayMap[rk] = rp
		replays = append(replays, rp)
	}

	// Partition kernels into graphed vs eager, and attach graphed kernels to replays.
	replayKernels := make(map[*lintReplay][]timeline.Activity)
	var eagerKernels []lintIndexedActivity
	for _, ka := range allKernels {
		a := ka.act
		inGraph := a.GraphID != 0 || (a.Correlation != 0 && graphLaunchCorrs[lintCorrKey{a.Journal, a.Correlation}])
		if !inGraph {
			eagerKernels = append(eagerKernels, ka)
			continue
		}
		report.GraphedKernels++
		rk := replayKey{a.Journal, a.GraphID, a.Correlation}
		rp := replayMap[rk]
		if rp == nil && a.Correlation != 0 {
			for _, cand := range replays {
				if cand.journal == a.Journal && cand.corr == a.Correlation {
					rp = cand
					break
				}
			}
		}
		if rp == nil {
			rp = &lintReplay{
				journal: a.Journal,
				device:  a.Device,
				stream:  a.Stream,
				graphID: a.GraphID,
				corr:    a.Correlation,
				start:   a.Start,
				end:     a.End,
			}
			if c, ok := callByCorr[lintCorrKey{a.Journal, a.Correlation}]; ok {
				rp.hostStart = c.Start
				rp.hostEnd = c.End
			} else if api, ok := records.APIs[a.Correlation]; ok {
				rp.hostStart = api.Start
				rp.hostEnd = api.End
			}
			replayMap[rk] = rp
			replays = append(replays, rp)
		}
		if a.Start < rp.start || rp.start == 0 {
			rp.start = a.Start
		}
		if a.End > rp.end {
			rp.end = a.End
		}
		if rp.stream == 0 && a.Stream != 0 {
			rp.stream = a.Stream
		}
		replayKernels[rp] = append(replayKernels[rp], a)
	}

	report.TotalReplays = len(replays)
	report.EagerKernels = len(eagerKernels)

	// Classify each replay's phase and index replays per (Journal, Device).
	replaysByDev := make(map[lintDeviceKey][]*lintReplay)
	for _, rp := range replays {
		rp.phase = classifyLintReplayPhase(rp, replayKernels[rp], records.Ranges, callByCorr)
		dk := lintDeviceKey{rp.journal, rp.device}
		replaysByDev[dk] = append(replaysByDev[dk], rp)
	}
	for dk := range replaysByDev {
		slices.SortFunc(replaysByDev[dk], func(a, b *lintReplay) int {
			return cmp.Or(cmp.Compare(a.start, b.start), cmp.Compare(a.end, b.end))
		})
		for i, rp := range replaysByDev[dk] {
			rp.index = i + 1
		}
	}

	// Group eager kernels into contiguous bursts per (Journal, Device, Stream).
	eagerByStream := make(map[lintStreamKey][]lintIndexedActivity)
	for _, ka := range eagerKernels {
		sk := lintStreamKey{ka.act.Journal, ka.act.Device, ka.act.Stream}
		eagerByStream[sk] = append(eagerByStream[sk], ka)
	}

	var streamKeys []lintStreamKey
	for sk := range eagerByStream {
		streamKeys = append(streamKeys, sk)
	}
	slices.SortFunc(streamKeys, func(a, b lintStreamKey) int {
		return cmp.Or(cmp.Compare(a.journal, b.journal), cmp.Compare(a.device, b.device), cmp.Compare(a.stream, b.stream))
	})

	for _, sk := range streamKeys {
		list := eagerByStream[sk]
		dk := lintDeviceKey{sk.journal, sk.device}
		devReplays := replaysByDev[dk]

		var bursts [][]lintIndexedActivity
		cur := []lintIndexedActivity{list[0]}
		for i := 1; i < len(list); i++ {
			prev := cur[len(cur)-1].act
			next := list[i].act
			if next.Start-prev.End > graphLintBurstGapNanos || hasReplayBetween(devReplays, prev.End, next.Start) {
				bursts = append(bursts, cur)
				cur = []lintIndexedActivity{list[i]}
			} else {
				cur = append(cur, list[i])
			}
		}
		bursts = append(bursts, cur)

		for _, b := range bursts {
			finding := analyzeEagerBurst(
				b,
				devReplays,
				streamOrdinal[b[0].idx],
				records,
				callByCorr,
				callsByJournal[sk.journal],
				opts.StackSamples,
				journalPID[sk.journal],
				journalGen[sk.journal],
			)
			report.Bursts = append(report.Bursts, finding)
			if finding.Class == EagerClassIntentionalAttentionSplit {
				report.IntentionalAttentionSplits++
				report.IntentionalSplitKernels += finding.KernelCount
				report.IntentionalSplitGPUNanos += finding.GPUNanos
			} else {
				report.RealFallbacks++
				report.RealFallbackKernels += finding.KernelCount
				report.RealFallbackGPUNanos += finding.GPUNanos
			}
		}
	}

	slices.SortFunc(report.Bursts, func(a, b EagerBurstFinding) int {
		return cmp.Or(cmp.Compare(a.Start, b.Start), cmp.Compare(a.End, b.End), cmp.Compare(a.Journal, b.Journal))
	})

	// Build BatchMHistogram and bucket pad-waste reports.
	histOpts := BatchMOptions{
		Window:          opts.Window,
		Keep:            opts.Keep,
		NVTXStepPattern: opts.NVTXStepPattern,
	}
	report.BatchM = BuildBatchMHistogram(records, histOpts)

	prefillHist, decodeHist := buildPhaseBatchMHistograms(records, histOpts)
	if prefillHist != nil && prefillHist.KnownSteps > 0 {
		report.PrefillPadWaste = AnalyzeBucketPadWaste(prefillHist, "prefill", prefillBuckets, opts.MaxBuckets)
	}
	if decodeHist != nil && decodeHist.KnownSteps > 0 {
		report.DecodePadWaste = AnalyzeBucketPadWaste(decodeHist, "decode", decodeBuckets, opts.MaxBuckets)
	}
	// If no phase-specific steps were tagged, analyze the overall histogram
	// against the most fitting schedule so callers still receive pad-waste advice.
	if report.PrefillPadWaste == nil && report.DecodePadWaste == nil && report.BatchM != nil && report.BatchM.KnownSteps > 0 {
		sched := decodeBuckets
		phase := "decode"
		if len(decodeBuckets) == 0 || report.BatchM.MaxM > decodeBuckets[len(decodeBuckets)-1] {
			sched = prefillBuckets
			phase = "prefill"
		}
		report.OverallPadWaste = AnalyzeBucketPadWaste(report.BatchM, phase, sched, opts.MaxBuckets)
	}

	return report
}

func hasReplayBetween(replays []*lintReplay, start, end int64) bool {
	if end <= start || len(replays) == 0 {
		return false
	}
	for _, rp := range replays {
		if rp.start >= start && rp.end <= end {
			return true
		}
		if rp.start > end {
			break
		}
	}
	return false
}

func analyzeEagerBurst(
	burst []lintIndexedActivity,
	devReplays []*lintReplay,
	firstStreamOrdinal int,
	records timeline.Records,
	callByCorr map[lintCorrKey]timeline.Call,
	journalCalls []timeline.Call,
	stackSamples []obsprofcore.StackSample,
	pid, gen uint64,
) EagerBurstFinding {
	first := burst[0].act
	last := burst[len(burst)-1].act
	var gpuNanos int64
	seenKernels := make(map[string]bool)
	var uniqKernels []string
	for _, ka := range burst {
		gpuNanos += ka.act.End - ka.act.Start
		if ka.act.Name != "" && !seenKernels[ka.act.Name] {
			seenKernels[ka.act.Name] = true
			if len(uniqKernels) < 10 {
				uniqKernels = append(uniqKernels, ka.act.Name)
			}
		}
	}

	// Find immediately preceding and following graph replays on this device.
	var prevRP, nextRP *lintReplay
	for _, rp := range devReplays {
		if rp.end <= first.Start {
			prevRP = rp
		}
		if rp.start >= last.End {
			nextRP = rp
			break
		}
	}

	pos := GraphLintStreamPosition{
		Device:        first.Device,
		Stream:        first.Stream,
		StreamOrdinal: firstStreamOrdinal,
	}
	if prevRP != nil {
		pos.AfterGraphID = prevRP.graphID
		pos.AfterReplayIndex = prevRP.index
		pos.GapFromPrevReplayNanos = first.Start - prevRP.end
	}
	if nextRP != nil {
		pos.BeforeGraphID = nextRP.graphID
		pos.GapToNextReplayNanos = nextRP.start - last.End
	}

	// Infer phase from NVTX ranges, kernel names, and surrounding replays.
	phase := classifyBurstPhase(burst, prevRP, nextRP, records.Ranges, callByCorr)

	// Locate host launch call for first eager kernel and any preceding
	// graph-breaking CUDA API call (sync, DtoH, stream-capture check, alloc).
	var launchCall *timeline.Call
	if first.Correlation != 0 {
		if c, ok := callByCorr[lintCorrKey{first.Journal, first.Correlation}]; ok {
			cc := c
			launchCall = &cc
		}
	}
	breakingTrigger := findBreakingAPITrigger(first, prevRP, launchCall, journalCalls, records.Dependencies, records.Syncs)

	// Decide: intentional breakable-prefill attention split vs real fallback.
	bracketed := prevRP != nil && nextRP != nil &&
		pos.GapFromPrevReplayNanos >= 0 && pos.GapFromPrevReplayNanos <= graphLintPrefillBracketGapNanos &&
		pos.GapToNextReplayNanos >= 0 && pos.GapToNextReplayNanos <= graphLintPrefillBracketGapNanos
	isIntentionalAttn := bracketed &&
		isIntentionalAttentionBurst(burst) &&
		breakingTrigger == nil &&
		phase != timeline.PhaseDecode &&
		prevRP.phase != timeline.PhaseDecode &&
		nextRP.phase != timeline.PhaseDecode

	finding := EagerBurstFinding{
		Phase:          phase,
		Journal:        first.Journal,
		Start:          first.Start,
		End:            last.End,
		DurationNanos:  last.End - first.Start,
		GPUNanos:       gpuNanos,
		KernelCount:    len(burst),
		FirstKernel:    first.Name,
		Kernels:        uniqKernels,
		StreamPosition: pos,
	}

	if isIntentionalAttn {
		finding.Class = EagerClassIntentionalAttentionSplit
		finding.Phase = timeline.PhasePrefill
		finding.AttributionSource = "bracketed_prefill_attention"
		finding.Reason = fmt.Sprintf(
			"intentional breakable-prefill attention split (%d kernel(s), %s) cleanly bracketed between graph %d and graph %d",
			len(burst), first.Name, prevRP.graphID, nextRP.graphID,
		)
		return finding
	}

	// Real fallback! Attach triggering CUDA API call and overlapping Python stack.
	finding.Class = EagerClassRealFallback
	trigger := breakingTrigger
	if trigger == nil && launchCall != nil {
		delta := first.Start - launchCall.End
		if delta < 0 {
			delta = 0
		}
		trigger = &GraphLintTrigger{
			API:                  launchCall.Name(),
			Domain:               launchCall.Domain,
			Start:                launchCall.Start,
			End:                  launchCall.End,
			Thread:               launchCall.Thread,
			Correlation:          launchCall.Correlation,
			DeltaToFallbackNanos: delta,
		}
	}
	finding.Trigger = trigger

	// Match overlapping Python stack samples if available.
	pyCause := matchPythonStackForFallback(first, last, trigger, launchCall, stackSamples, pid, gen)
	finding.PythonCause = pyCause

	switch {
	case pyCause != nil && trigger != nil:
		finding.AttributionSource = "python_stack+cuda_api"
	case pyCause != nil:
		finding.AttributionSource = "python_stack"
	case trigger != nil:
		finding.AttributionSource = "cuda_api"
	default:
		finding.AttributionSource = "kernel_only"
	}

	// Compose a concise, actionable reason string.
	var parts []string
	if phase != "" && phase != timeline.PhaseUnknown {
		parts = append(parts, fmt.Sprintf("%s graph fallback", phase))
	} else {
		parts = append(parts, "graph fallback")
	}
	if pyCause != nil {
		parts = append(parts, fmt.Sprintf("python %s", pyCause.Location))
	}
	if trigger != nil {
		parts = append(parts, fmt.Sprintf("api %s", trigger.API))
	}
	parts = append(parts, fmt.Sprintf("stream %d pos #%d", pos.Stream, pos.StreamOrdinal))
	if pos.AfterGraphID != 0 {
		parts = append(parts, fmt.Sprintf("after graph %d replay #%d", pos.AfterGraphID, pos.AfterReplayIndex))
	}
	finding.Reason = strings.Join(parts, "; ")
	return finding
}

func isIntentionalAttentionBurst(burst []lintIndexedActivity) bool {
	if len(burst) == 0 {
		return false
	}
	hasCoreAttn := false
	for _, ka := range burst {
		low := strings.ToLower(ka.act.Name)
		if isDecodeOnlyAttentionKernel(low) {
			return false
		}
		if isPrefillAttentionKernel(low) {
			hasCoreAttn = true
			continue
		}
		if isAttentionHelperKernel(low) {
			continue
		}
		// Any non-attention kernel (e.g., GEMM, layernorm, elementwise, allreduce)
		// means this burst is not a clean attention split.
		return false
	}
	return hasCoreAttn
}

func isDecodeOnlyAttentionKernel(low string) bool {
	return strings.Contains(low, "paged_attention") ||
		strings.Contains(low, "flash_fwd_splitkv") ||
		strings.Contains(low, "splitkv_decode") ||
		strings.Contains(low, "decode_attention") ||
		strings.Contains(low, "flash_attn_decode")
}

func isPrefillAttentionKernel(low string) bool {
	for _, pat := range []string{
		"flash_attn", "flash_fwd", "fmha", "fa4_", "fa4", "fa3_", "fa3",
		"flashinfer", "extend_attention", "prefill_attention", "context_attention",
		"sdpa", "mla_attn", "varlen_fwd", "ragged_prefill", "attention_fwd",
		"cute_flash", "hopper_flash", "blackwell_flash",
	} {
		if strings.Contains(low, pat) {
			return true
		}
	}
	return false
}

func isAttentionHelperKernel(low string) bool {
	for _, pat := range []string{
		"flash_attn_combine", "lse", "softmax", "kv_cache_update", "store_kv",
		"prepare_varlen", "metadata",
	} {
		if strings.Contains(low, pat) {
			return true
		}
	}
	return false
}

func isGraphBreakingAPIName(name string) bool {
	low := strings.ToLower(name)
	switch {
	case strings.Contains(low, "streamsynchronize"),
		strings.Contains(low, "ctxsynchronize"),
		strings.Contains(low, "devicesynchronize"),
		strings.Contains(low, "eventsynchronize"),
		strings.Contains(low, "memcpydtoh"),
		strings.Contains(low, "streamiscapturing"),
		strings.Contains(low, "streamgetcaptureinfo"),
		strings.Contains(low, "streamendcapture"),
		strings.Contains(low, "memalloc"),
		strings.Contains(low, "cudamalloc"),
		strings.Contains(low, "memfree"),
		strings.Contains(low, "cudafree"):
		return true
	case low == "cudamemcpy" || low == "cudamemcpyasync":
		return true
	}
	return false
}

func isLintGraphLaunchAPI(name string) bool {
	return strings.HasPrefix(name, "cuGraphLaunch") || strings.HasPrefix(name, "cudaGraphLaunch")
}

func findBreakingAPITrigger(
	first timeline.Activity,
	prevRP *lintReplay,
	launchCall *timeline.Call,
	journalCalls []timeline.Call,
	deps []timeline.DependencyEvent,
	syncs []timeline.Span,
) *GraphLintTrigger {
	refTime := first.Start
	var thread uint32
	if launchCall != nil {
		refTime = launchCall.Start
		thread = launchCall.Thread
	}
	minTime := refTime - graphLintTriggerLookbackNanos
	if prevRP != nil {
		prevBound := prevRP.end
		if prevRP.hostEnd > 0 && prevRP.hostEnd < refTime {
			prevBound = prevRP.hostEnd
		}
		if prevBound > minTime {
			minTime = prevBound
		}
	}

	// Scan journalCalls backwards for the closest preceding graph-breaking API call.
	var best *timeline.Call
	for i := len(journalCalls) - 1; i >= 0; i-- {
		c := journalCalls[i]
		if c.Start > refTime {
			continue
		}
		if c.End < minTime && c.Start < minTime {
			break
		}
		if thread != 0 && c.Thread != 0 && c.Thread != thread {
			continue
		}
		if launchCall != nil && c.Correlation != 0 && c.Correlation == launchCall.Correlation && c.Start == launchCall.Start {
			continue
		}
		if isGraphBreakingAPIName(c.Name()) {
			cc := c
			best = &cc
			break
		}
	}
	if best != nil {
		delta := refTime - best.End
		if delta < 0 {
			delta = 0
		}
		return &GraphLintTrigger{
			API:                  best.Name(),
			Domain:               best.Domain,
			Start:                best.Start,
			End:                  best.End,
			Thread:               best.Thread,
			Correlation:          best.Correlation,
			DeltaToFallbackNanos: delta,
		}
	}

	// Fallback: check explicit synchronization DependencyEvents.
	var bestDep *timeline.DependencyEvent
	for i := range deps {
		d := &deps[i]
		if d.Journal != first.Journal || d.Start > refTime || d.End < minTime {
			continue
		}
		switch d.Kind {
		case "stream_sync", "context_sync", "event_sync":
			if bestDep == nil || d.End > bestDep.End {
				bestDep = d
			}
		}
	}
	if bestDep != nil {
		apiName := timeline.CallName(bestDep.Domain, bestDep.CallbackID)
		if bestDep.CallbackID == 0 {
			apiName = bestDep.Kind
		}
		delta := refTime - bestDep.End
		if delta < 0 {
			delta = 0
		}
		return &GraphLintTrigger{
			API:                  apiName,
			Domain:               bestDep.Domain,
			Start:                bestDep.Start,
			End:                  bestDep.End,
			Correlation:          bestDep.Correlation,
			DeltaToFallbackNanos: delta,
		}
	}

	// Fallback: check raw Syncs spans on the same device.
	var bestSync *timeline.Span
	for i := range syncs {
		s := &syncs[i]
		if s.Device != 0 && first.Device != 0 && s.Device != first.Device {
			continue
		}
		if s.Start > refTime || s.End < minTime {
			continue
		}
		if bestSync == nil || s.End > bestSync.End {
			bestSync = s
		}
	}
	if bestSync != nil {
		delta := refTime - bestSync.End
		if delta < 0 {
			delta = 0
		}
		return &GraphLintTrigger{
			API:                  "cudaSynchronize",
			Domain:               "sync",
			Start:                bestSync.Start,
			End:                  bestSync.End,
			Thread:               bestSync.Thread,
			DeltaToFallbackNanos: delta,
		}
	}
	return nil
}

func matchPythonStackForFallback(
	first, last timeline.Activity,
	trigger *GraphLintTrigger,
	launchCall *timeline.Call,
	samples []obsprofcore.StackSample,
	pid, gen uint64,
) *GraphLintPythonCause {
	if len(samples) == 0 {
		return nil
	}
	winStart := first.Start
	winEnd := last.End
	if launchCall != nil {
		if launchCall.Start < winStart {
			winStart = launchCall.Start
		}
		if launchCall.End > winEnd {
			winEnd = launchCall.End
		}
	}
	if trigger != nil {
		if trigger.Start < winStart {
			winStart = trigger.Start
		}
		if trigger.End > winEnd {
			winEnd = trigger.End
		}
	}
	winStart -= graphLintStackMarginNanos
	winEnd += graphLintStackMarginNanos

	refTime := first.Start
	if trigger != nil {
		refTime = trigger.Start
	} else if launchCall != nil {
		refTime = launchCall.Start
	}

	var matched []obsprofcore.StackSample
	for _, s := range samples {
		if s.Type != "" && s.Type != "sample" {
			continue
		}
		if s.Language != "" && s.Language != "python" {
			continue
		}
		if len(s.Frames) == 0 {
			continue
		}
		if pid != 0 && s.PID > 0 && uint64(s.PID) != pid {
			continue
		}
		if gen != 0 && s.Generation != 0 && s.Generation != gen {
			continue
		}
		ts := int64(s.Time)
		if ts >= winStart && ts <= winEnd {
			matched = append(matched, s)
		}
	}
	if len(matched) == 0 {
		return nil
	}

	// Pick the sample closest in time to refTime.
	best := matched[0]
	bestDist := absInt64(int64(best.Time) - refTime)
	for _, s := range matched[1:] {
		d := absInt64(int64(s.Time) - refTime)
		if d < bestDist {
			best = s
			bestDist = d
		}
	}

	frame := selectTriggerPythonFrame(best.Frames)
	loc := formatPythonFrame(frame)
	frames := best.Frames
	if len(frames) > 8 {
		frames = frames[:8]
	}
	framesCopy := append([]obsprofcore.StackFrame(nil), frames...)
	return &GraphLintPythonCause{
		File:           frame.File,
		Line:           frame.Line,
		Function:       frame.Function,
		Location:       loc,
		MatchedSamples: len(matched),
		Frames:         framesCopy,
	}
}

func selectTriggerPythonFrame(frames []obsprofcore.StackFrame) obsprofcore.StackFrame {
	// Prefer the innermost non-profiler, non-frozen Python frame.
	for _, f := range frames {
		lowFile := strings.ToLower(f.File)
		if strings.Contains(lowFile, "cudaprofstacks") || strings.HasPrefix(lowFile, "<frozen") {
			continue
		}
		if f.File != "" && f.Function != "" {
			return f
		}
	}
	return frames[0]
}

func formatPythonFrame(f obsprofcore.StackFrame) string {
	switch {
	case f.File != "" && f.Line > 0:
		return fmt.Sprintf("%s:%d in %s", f.File, f.Line, f.Function)
	case f.File != "":
		return fmt.Sprintf("%s in %s", f.File, f.Function)
	default:
		return f.Function
	}
}

func absInt64(v int64) int64 {
	if v < 0 {
		return -v
	}
	return v
}

func classifyLintReplayPhase(
	rp *lintReplay,
	kernels []timeline.Activity,
	ranges []timeline.Range,
	callByCorr map[lintCorrKey]timeline.Call,
) timeline.Phase {
	var prefillScore, decodeScore int
	if rp.corr != 0 {
		if c, ok := callByCorr[lintCorrKey{rp.journal, rp.corr}]; ok {
			if p := lintNVTXPhase(c.Journal, c.Thread, c.Start, ranges); p == timeline.PhasePrefill {
				prefillScore += 10
			} else if p == timeline.PhaseDecode {
				decodeScore += 10
			}
		}
	}
	if prefillScore == 0 && decodeScore == 0 && rp.end > rp.start {
		if p := lintNVTXPhase(rp.journal, 0, rp.start, ranges); p == timeline.PhasePrefill {
			prefillScore += 6
		} else if p == timeline.PhaseDecode {
			decodeScore += 6
		}
	}
	for _, a := range kernels {
		p, w := lintKernelPhase(a)
		if p == timeline.PhasePrefill {
			prefillScore += w
		} else if p == timeline.PhaseDecode {
			decodeScore += w
		}
	}
	if prefillScore > decodeScore {
		return timeline.PhasePrefill
	}
	if decodeScore > prefillScore {
		return timeline.PhaseDecode
	}
	return timeline.PhaseUnknown
}

func classifyBurstPhase(
	burst []lintIndexedActivity,
	prevRP, nextRP *lintReplay,
	ranges []timeline.Range,
	callByCorr map[lintCorrKey]timeline.Call,
) timeline.Phase {
	var prefillScore, decodeScore int
	first := burst[0].act
	if first.Correlation != 0 {
		if c, ok := callByCorr[lintCorrKey{first.Journal, first.Correlation}]; ok {
			if p := lintNVTXPhase(c.Journal, c.Thread, c.Start, ranges); p == timeline.PhasePrefill {
				prefillScore += 10
			} else if p == timeline.PhaseDecode {
				decodeScore += 10
			}
		}
	}
	for _, ka := range burst {
		p, w := lintKernelPhase(ka.act)
		if p == timeline.PhasePrefill {
			prefillScore += w
		} else if p == timeline.PhaseDecode {
			decodeScore += w
		}
	}
	if prefillScore == 0 && decodeScore == 0 {
		if prevRP != nil && nextRP != nil && prevRP.phase == nextRP.phase && prevRP.phase != timeline.PhaseUnknown {
			return prevRP.phase
		}
		if prevRP != nil && prevRP.phase != timeline.PhaseUnknown {
			return prevRP.phase
		}
		if nextRP != nil && nextRP.phase != timeline.PhaseUnknown {
			return nextRP.phase
		}
		return timeline.PhaseUnknown
	}
	if prefillScore > decodeScore {
		return timeline.PhasePrefill
	}
	if decodeScore > prefillScore {
		return timeline.PhaseDecode
	}
	return timeline.PhaseUnknown
}

func lintNVTXPhase(journal string, thread uint32, ts int64, ranges []timeline.Range) timeline.Phase {
	var best timeline.Phase
	var bestWidth int64 = -1
	for _, r := range ranges {
		if r.End < r.Start {
			continue
		}
		if journal != "" && r.Journal != "" && r.Journal != journal {
			continue
		}
		if thread != 0 && r.Thread != 0 && r.Thread != thread {
			continue
		}
		if ts < r.Start || ts > r.End {
			continue
		}
		p := classifyRangePhase(r.Name)
		if p == "" {
			continue
		}
		w := r.End - r.Start
		if bestWidth < 0 || w < bestWidth {
			bestWidth = w
			best = p
		}
	}
	return best
}

func classifyRangePhase(name string) timeline.Phase {
	if meta, err := obsprofcore.ParseRange(name); err == nil && meta.Phase != "" {
		switch strings.ToLower(meta.Phase) {
		case "prefill", "extend", "prompt":
			return timeline.PhasePrefill
		case "decode", "generation":
			return timeline.PhaseDecode
		}
	}
	low := strings.ToLower(name)
	hasPrefill := strings.Contains(low, "prefill") ||
		strings.Contains(low, "mode=extend") ||
		strings.Contains(low, "forward_extend") ||
		strings.Contains(low, "context_phase") ||
		strings.Contains(low, "extend_step")
	hasDecode := strings.Contains(low, "decode") ||
		strings.Contains(low, "mode=decode") ||
		strings.Contains(low, "forward_decode") ||
		strings.Contains(low, "token_gen")
	if hasPrefill && !hasDecode {
		return timeline.PhasePrefill
	}
	if hasDecode && !hasPrefill {
		return timeline.PhaseDecode
	}
	return ""
}

func lintKernelPhase(a timeline.Activity) (timeline.Phase, int) {
	low := strings.ToLower(a.Name)
	if low == "" {
		return "", 0
	}
	isPrefill := strings.Contains(low, "prefill") ||
		strings.Contains(low, "extend_attention") ||
		strings.Contains(low, "extend_fwd") ||
		strings.Contains(low, "context_attention") ||
		strings.Contains(low, "flash_attn_varlen") ||
		strings.Contains(low, "fmha_prefill") ||
		strings.Contains(low, "fa4_prefill") ||
		strings.Contains(low, "fa3_prefill")
	isDecode := strings.Contains(low, "decode") ||
		strings.Contains(low, "paged_attention") ||
		strings.Contains(low, "flash_fwd_splitkv") ||
		strings.Contains(low, "splitkv_decode") ||
		strings.Contains(low, "gemv")
	if isPrefill && !isDecode {
		return timeline.PhasePrefill, 10
	}
	if isDecode && !isPrefill {
		return timeline.PhaseDecode, 10
	}
	if strings.Contains(low, "varlen") || strings.Contains(low, "ragged") {
		return timeline.PhasePrefill, 5
	}
	if strings.Contains(low, "splitkv") || strings.Contains(low, "kv_split") {
		return timeline.PhaseDecode, 5
	}
	return "", 0
}

// buildPhaseBatchMHistograms splits token-annotated NVTX steps into prefill
// and decode histograms so each phase is evaluated against its own bucket
// schedule.
func buildPhaseBatchMHistograms(records timeline.Records, opts BatchMOptions) (prefill, decode *BatchMHistogram) {
	var prefillRanges, decodeRanges []timeline.Range
	for _, r := range records.Ranges {
		if r.End < r.Start {
			continue
		}
		if _, ok := ParseStepTokenCount(r.Name); !ok {
			continue
		}
		switch classifyRangePhase(r.Name) {
		case timeline.PhasePrefill:
			prefillRanges = append(prefillRanges, r)
		case timeline.PhaseDecode:
			decodeRanges = append(decodeRanges, r)
		}
	}
	if len(prefillRanges) > 0 {
		sub := records
		sub.Ranges = prefillRanges
		subOpts := opts
		subOpts.PreferNVTX = true
		prefill = BuildBatchMHistogram(sub, subOpts)
	}
	if len(decodeRanges) > 0 {
		sub := records
		sub.Ranges = decodeRanges
		subOpts := opts
		subOpts.PreferNVTX = true
		decode = BuildBatchMHistogram(sub, subOpts)
	}
	return prefill, decode
}

func sanitizeBuckets(in []int) []int {
	if len(in) == 0 {
		return nil
	}
	seen := make(map[int]bool, len(in))
	out := make([]int, 0, len(in))
	for _, b := range in {
		if b > 0 && !seen[b] {
			seen[b] = true
			out = append(out, b)
		}
	}
	sort.Ints(out)
	return out
}

// AnalyzeBucketPadWaste evaluates a [BatchMHistogram] against currentBuckets
// and computes a DP-optimal tighter bucket schedule minimizing pad-waste tokens.
func AnalyzeBucketPadWaste(hist *BatchMHistogram, phase string, currentBuckets []int, maxBuckets int) *BucketPadWasteReport {
	if hist == nil || hist.KnownSteps == 0 || len(hist.Buckets) == 0 {
		return nil
	}
	sched := sanitizeBuckets(currentBuckets)
	rep := &BucketPadWasteReport{
		Phase:              phase,
		TotalSteps:         hist.KnownSteps,
		UniqueM:            append([]int(nil), hist.UniqueM...),
		CurrentBuckets:     sched,
		CurrentBucketCount: len(sched),
		Entries:            make([]BucketPadEntry, 0, len(hist.Buckets)),
	}

	used := make(map[int]bool)
	for _, b := range hist.Buckets {
		if b.M <= 0 || b.Steps <= 0 {
			continue
		}
		idx := sort.SearchInts(sched, b.M)
		if idx >= len(sched) {
			rep.OverflowSteps += b.Steps
			rep.Entries = append(rep.Entries, BucketPadEntry{
				M:        b.M,
				Steps:    b.Steps,
				Overflow: true,
			})
			continue
		}
		assigned := sched[idx]
		used[assigned] = true
		padPerStep := assigned - b.M
		totalPad := int64(padPerStep) * int64(b.Steps)
		realTok := int64(b.M) * int64(b.Steps)
		paddedTok := int64(assigned) * int64(b.Steps)

		rep.CoveredSteps += b.Steps
		rep.RealTokens += realTok
		rep.PaddedTokens += paddedTok
		rep.PadWasteTokens += totalPad

		rep.Entries = append(rep.Entries, BucketPadEntry{
			M:                b.M,
			Steps:            b.Steps,
			AssignedBucket:   assigned,
			PadTokensPerStep: padPerStep,
			TotalPadTokens:   totalPad,
			PadWastePct:      roundPctInt64(totalPad, paddedTok),
		})
	}
	rep.UsedBucketCount = len(used)
	rep.PadWastePct = roundPctInt64(rep.PadWasteTokens, rep.PaddedTokens)

	// Compute DP-optimal tighter bucket schedule covering all observed M values.
	recBuckets, recWasteTokens, recTotalPadded := recommendOptimalBuckets(hist.Buckets, len(sched), maxBuckets)
	rep.RecommendedBuckets = recBuckets
	rep.RecommendedBucketCount = len(recBuckets)
	rep.RecommendedPadWasteTokens = recWasteTokens
	rep.RecommendedPadWastePct = roundPctInt64(recWasteTokens, recTotalPadded)
	rep.PadWasteReductionPct = math.Round((rep.PadWastePct-rep.RecommendedPadWastePct)*100) / 100
	rep.SavedGraphs = rep.CurrentBucketCount - rep.RecommendedBucketCount
	rep.RecommendationMethod = "dp-optimal"

	rep.Summary = fmt.Sprintf(
		"%s: %d->%d buckets (saved %d graphs), pad waste %.2f%% -> %.2f%% (delta %+.2f%%)",
		phase,
		rep.CurrentBucketCount, rep.RecommendedBucketCount, rep.SavedGraphs,
		rep.PadWastePct, rep.RecommendedPadWastePct, -rep.PadWasteReductionPct,
	)
	if rep.OverflowSteps > 0 {
		rep.Summary += fmt.Sprintf("; %d step(s) overflowed max bucket %d", rep.OverflowSteps, maxIntSlice(sched))
	}
	return rep
}

func maxIntSlice(s []int) int {
	if len(s) == 0 {
		return 0
	}
	return s[len(s)-1]
}

func roundPctInt64(part, total int64) float64 {
	if total <= 0 || part <= 0 {
		return 0
	}
	return math.Round(float64(part)*10000.0/float64(total)) / 100.0
}

// recommendOptimalBuckets runs exact dynamic programming to find the optimal
// bucket schedule minimizing total pad-waste tokens over observed (M, Steps).
func recommendOptimalBuckets(observed []BatchMBucket, currentCount, maxBuckets int) (buckets []int, wasteTokens, paddedTokens int64) {
	// Filter and sort observed entries by M ascending.
	items := make([]BatchMBucket, 0, len(observed))
	for _, b := range observed {
		if b.M > 0 && b.Steps > 0 {
			items = append(items, b)
		}
	}
	if len(items) == 0 {
		return nil, 0, 0
	}
	slices.SortFunc(items, func(a, b BatchMBucket) int {
		return cmp.Compare(a.M, b.M)
	})

	n := len(items)
	prefixCount := make([]int64, n+1)
	prefixReal := make([]int64, n+1)
	for i, it := range items {
		prefixCount[i+1] = prefixCount[i] + int64(it.Steps)
		prefixReal[i+1] = prefixReal[i] + int64(it.M)*int64(it.Steps)
	}
	totalReal := prefixReal[n]

	// cost(l, r) = pad waste when items[l..r] are all padded to items[r].M.
	cost := func(l, r int) int64 {
		cnt := prefixCount[r+1] - prefixCount[l]
		real := prefixReal[r+1] - prefixReal[l]
		return int64(items[r].M)*cnt - real
	}

	limitK := n
	if maxBuckets > 0 && maxBuckets < limitK {
		limitK = maxBuckets
	} else if maxBuckets <= 0 {
		if currentCount > 0 && currentCount < limitK {
			limitK = currentCount
		}
		if limitK > 16 {
			limitK = 16
		}
	}
	if limitK < 1 {
		limitK = 1
	}

	const inf = int64(math.MaxInt64 / 4)
	dp := make([][]int64, limitK+1)
	parent := make([][]int, limitK+1)
	for k := 0; k <= limitK; k++ {
		dp[k] = make([]int64, n)
		parent[k] = make([]int, n)
		for r := 0; r < n; r++ {
			dp[k][r] = inf
			parent[k][r] = -1
		}
	}

	for r := 0; r < n; r++ {
		dp[1][r] = cost(0, r)
		parent[1][r] = -1
	}
	for k := 2; k <= limitK; k++ {
		for r := k - 1; r < n; r++ {
			best := inf
			bestJ := -1
			for j := k - 2; j < r; j++ {
				cand := dp[k-1][j] + cost(j+1, r)
				if cand < best {
					best = cand
					bestJ = j
				}
			}
			dp[k][r] = best
			parent[k][r] = bestJ
		}
	}

	chosenK := limitK
	if maxBuckets <= 0 {
		// Auto-select the smallest K that achieves <= 5% pad waste, or where
		// adding another bucket yields < 1% additional waste reduction and waste <= 10%.
		for k := 1; k <= limitK; k++ {
			w := dp[k][n-1]
			pct := roundPctInt64(w, totalReal+w)
			if pct <= 5.0 {
				chosenK = k
				break
			}
			if k < limitK && pct <= 10.0 {
				wNext := dp[k+1][n-1]
				pctNext := roundPctInt64(wNext, totalReal+wNext)
				if pct-pctNext < 1.0 {
					chosenK = k
					break
				}
			}
		}
	}

	// Reconstruct chosenK bucket values.
	rec := make([]int, chosenK)
	idx := n - 1
	for k := chosenK; k >= 1; k-- {
		rec[k-1] = items[idx].M
		idx = parent[k][idx]
	}
	bestWaste := dp[chosenK][n-1]
	return rec, bestWaste, totalReal + bestWaste
}

// WriteTable renders r as a concise plain-text report.
func (r *GraphLintReport) WriteTable(w io.Writer) error {
	if r == nil {
		return nil
	}
	header := "CUDA Graph Lint"
	if r.Rank != "" {
		header += fmt.Sprintf(" [rank: %s]", r.Rank)
	}
	if r.Window != "" {
		header += fmt.Sprintf(" [window: %s]", r.Window)
	}
	fmt.Fprintf(w, "%s\n", header)
	fmt.Fprintf(w, "  replays: %d, graphed kernels: %d, eager kernels: %d\n",
		r.TotalReplays, r.GraphedKernels, r.EagerKernels)
	fmt.Fprintf(w, "  intentional attention splits: %d (%d kernels, %.3f ms)\n",
		r.IntentionalAttentionSplits, r.IntentionalSplitKernels, float64(r.IntentionalSplitGPUNanos)/1e6)
	fmt.Fprintf(w, "  real graph fallbacks: %d (%d kernels, %.3f ms)",
		r.RealFallbacks, r.RealFallbackKernels, float64(r.RealFallbackGPUNanos)/1e6)
	if r.StackSamplesLoaded > 0 {
		fmt.Fprintf(w, " (python stack samples loaded: %d)", r.StackSamplesLoaded)
	}
	fmt.Fprintln(w)

	if len(r.Bursts) > 0 {
		fmt.Fprintln(w, "\n  Eager bursts:")
		tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', 0)
		fmt.Fprintln(tw, "    CLASS\tPHASE\tSTREAM\tPOS\tKERNELS\tGPU_MS\tCAUSE")
		for _, b := range r.Bursts {
			cause := b.Reason
			if b.Class == EagerClassRealFallback {
				switch {
				case b.PythonCause != nil && b.Trigger != nil:
					cause = fmt.Sprintf("py=%s api=%s", b.PythonCause.Location, b.Trigger.API)
				case b.PythonCause != nil:
					cause = fmt.Sprintf("py=%s", b.PythonCause.Location)
				case b.Trigger != nil:
					cause = fmt.Sprintf("api=%s", b.Trigger.API)
				default:
					cause = b.FirstKernel
				}
				if b.StreamPosition.AfterGraphID != 0 {
					cause += fmt.Sprintf(" (after graph %d #%d)", b.StreamPosition.AfterGraphID, b.StreamPosition.AfterReplayIndex)
				}
			}
			fmt.Fprintf(tw, "    %s\t%s\t%d\t#%d\t%d\t%.3f\t%s\n",
				b.Class, b.Phase, b.StreamPosition.Stream, b.StreamPosition.StreamOrdinal,
				b.KernelCount, float64(b.GPUNanos)/1e6, cause)
		}
		if err := tw.Flush(); err != nil {
			return err
		}
	}

	writePadSection := func(p *BucketPadWasteReport) error {
		if p == nil {
			return nil
		}
		fmt.Fprintf(w, "\n  Bucket pad-waste (%s):\n", p.Phase)
		fmt.Fprintf(w, "    %s\n", p.Summary)
		fmt.Fprintf(w, "    current schedule (%d buckets, %d hit): pad_waste=%d tokens (%.2f%%)\n",
			p.CurrentBucketCount, p.UsedBucketCount, p.PadWasteTokens, p.PadWastePct)
		fmt.Fprintf(w, "    recommended schedule (%d buckets, %s): [%s] -> pad_waste=%d tokens (%.2f%%, saved %d graphs)\n",
			p.RecommendedBucketCount, p.RecommendationMethod, formatIntCSV(p.RecommendedBuckets),
			p.RecommendedPadWasteTokens, p.RecommendedPadWastePct, p.SavedGraphs)
		tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', 0)
		fmt.Fprintln(tw, "    BATCH_M\tSTEPS\tBUCKET\tPAD/STEP\tTOTAL_PAD\tWASTE%")
		for _, e := range p.Entries {
			if e.Overflow {
				fmt.Fprintf(tw, "    %d\t%d\tOVERFLOW\t-\t-\t-\n", e.M, e.Steps)
				continue
			}
			fmt.Fprintf(tw, "    %d\t%d\t%d\t%d\t%d\t%.2f%%\n",
				e.M, e.Steps, e.AssignedBucket, e.PadTokensPerStep, e.TotalPadTokens, e.PadWastePct)
		}
		return tw.Flush()
	}

	if err := writePadSection(r.PrefillPadWaste); err != nil {
		return err
	}
	if err := writePadSection(r.DecodePadWaste); err != nil {
		return err
	}
	if err := writePadSection(r.OverallPadWaste); err != nil {
		return err
	}
	return nil
}

// Table returns the plain-text rendering of r.
func (r *GraphLintReport) Table() string {
	var sb strings.Builder
	_ = r.WriteTable(&sb)
	return sb.String()
}

func formatIntCSV(vals []int) string {
	if len(vals) == 0 {
		return ""
	}
	parts := make([]string, len(vals))
	for i, v := range vals {
		parts[i] = strconv.Itoa(v)
	}
	return strings.Join(parts, ",")
}
