package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"html/template"
	"io"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

const reportUsage = `usage: cudaprof report [-share] [-base BASE.pprof] [-family-map families.tsv] [-out FILE|-o FILE] [-align collective|clock] [-per-process [-rank-pattern RE]] [-perfetto URL_OR_PATH] SLICE...`

func runReportCommand(rawArgs []string, stdout, stderr io.Writer) error {
	args, limits, err := parseReadLimits(rawArgs)
	if err != nil {
		return err
	}
	fs := flag.NewFlagSet("report", flag.ContinueOnError)
	fs.SetOutput(stderr)
	fs.Usage = func() {
		fmt.Fprintln(fs.Output(), reportUsage)
		fs.PrintDefaults()
	}
	share := fs.Bool("share", false, "render a self-contained shareable HTML report")
	basePath := fs.String("base", "", "optional baseline slice (.pprof or capture dir) for delta comparison")
	familyMapPath := fs.String("family-map", "", "optional TSV file (`pattern\\tfamily`) of extra kernel family rules (fallback: CUDAPROF_FAMILY_MAP)")
	outPath := fs.String("out", "", "write report to FILE (default: stdout)")
	outShort := fs.String("o", "", "alias for -out")
	align := fs.String("align", "collective", "cross-rank alignment: collective or clock")
	perProcess := fs.Bool("per-process", false, "split a multi-process capture into per-process ranks")
	rankPattern := fs.String("rank-pattern", "", "regexp naming ranks from process command line under -per-process")
	perfettoURL := fs.String("perfetto", "", "optional Perfetto UI URL or trace path for the trace link")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if fs.NArg() == 0 {
		return fmt.Errorf("report: at least one slice is required\n%s", reportUsage)
	}
	if *align != "collective" && *align != "clock" {
		return fmt.Errorf("report: -align must be collective or clock, got %q", *align)
	}
	if *outPath != "" && *outShort != "" {
		return fmt.Errorf("report: specify only one of -out or -o")
	}
	targetOut := *outPath
	if targetOut == "" {
		targetOut = *outShort
	}

	familyMap, err := advise.ReadFamilyMap(advise.ResolveFamilyMapPath(*familyMapPath))
	if err != nil {
		return fmt.Errorf("report: %w", err)
	}

	var pattern *regexp.Regexp
	if *rankPattern != "" {
		pattern, err = regexp.Compile(*rankPattern)
		if err != nil {
			return fmt.Errorf("report: -rank-pattern: %w", err)
		}
	}

	slicePaths := fs.Args()
	var ranks []shareRankInput
	if *perProcess {
		if len(slicePaths) != 1 {
			return fmt.Errorf("report: -per-process takes a single capture path")
		}
		absPath, err := filepath.Abs(slicePaths[0])
		if err != nil {
			return err
		}
		cap, err := readCapturePathLimits(absPath, limits)
		if err != nil {
			return fmt.Errorf("report: read capture %s: %w", slicePaths[0], err)
		}
		sha := captureFileSHA256(absPath)
		advRanks, err := processRanks(cap, pattern, stderr)
		if err != nil {
			return fmt.Errorf("report: %w", err)
		}
		for _, ar := range advRanks {
			ranks = append(ranks, shareRankInput{
				Name:    ar.Name,
				Path:    slicePaths[0],
				SHA256:  sha,
				Capture: ar.Capture,
			})
		}
	} else {
		for _, p := range slicePaths {
			absPath, err := filepath.Abs(p)
			if err != nil {
				return err
			}
			cap, err := readCapturePathLimits(absPath, limits)
			if err != nil {
				return fmt.Errorf("report: read capture %s: %w", p, err)
			}
			ranks = append(ranks, shareRankInput{
				Name:    cleanSliceLabel(p),
				Path:    p,
				SHA256:  captureFileSHA256(absPath),
				Capture: cap,
			})
		}
	}

	var baseInput *shareRankInput
	var baseRanks []shareRankInput
	var baseLabel string
	if *basePath != "" {
		absBase, err := filepath.Abs(*basePath)
		if err != nil {
			return err
		}
		baseCap, err := readCapturePathLimits(absBase, limits)
		if err != nil {
			return fmt.Errorf("report: read baseline %s: %w", *basePath, err)
		}
		baseLabel = cleanSliceLabel(*basePath)
		baseSHA := captureFileSHA256(absBase)
		if *perProcess {
			if advBaseRanks, err := processRanks(baseCap, pattern, io.Discard); err == nil && len(advBaseRanks) >= 2 {
				for _, ar := range advBaseRanks {
					baseRanks = append(baseRanks, shareRankInput{
						Name:    ar.Name,
						Path:    *basePath,
						SHA256:  baseSHA,
						Capture: ar.Capture,
					})
				}
			}
		}
		if len(baseRanks) == 0 {
			baseInput = &shareRankInput{
				Name:    baseLabel,
				Path:    *basePath,
				SHA256:  baseSHA,
				Capture: baseCap,
			}
		}
	}

	rep, err := buildShareReport(shareReportInput{
		Ranks:       ranks,
		Base:        baseInput,
		BaseRanks:   baseRanks,
		BaseLabel:   baseLabel,
		Align:       *align,
		PerfettoURL: *perfettoURL,
		SourcePaths: slicePaths,
		FamilyMap:   familyMap,
	})
	if err != nil {
		return fmt.Errorf("report: %w", err)
	}

	writeReport := writeShareReportText
	if *share {
		writeReport = writeShareReportHTML
	}
	if targetOut != "" {
		f, err := os.Create(targetOut)
		if err != nil {
			return fmt.Errorf("report: create %s: %w", targetOut, err)
		}
		if err := errors.Join(writeReport(f, rep), f.Close()); err != nil {
			return fmt.Errorf("report: write %s: %w", targetOut, err)
		}
		return nil
	}
	return writeReport(stdout, rep)
}

func cleanSliceLabel(path string) string {
	base := filepath.Base(strings.TrimSpace(path))
	for _, ext := range []string{".pprof.gz", ".pprof", ".journal", ".pb.gz", ".pb"} {
		if strings.HasSuffix(strings.ToLower(base), ext) {
			base = base[:len(base)-len(ext)]
			break
		}
	}
	if base == "" || base == "." || base == "/" {
		return "slice"
	}
	return base
}

func captureFileSHA256(path string) string {
	data, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

func captureRunCompleteness(cap *cudaprof.Capture) string {
	if cap == nil {
		return "unknown"
	}
	data, ok := cap.Files["capture-status.json"]
	if !ok {
		return "unknown"
	}
	var envelope struct {
		Status captureResult `json:"status"`
	}
	if err := json.Unmarshal(data, &envelope); err != nil {
		return "unknown"
	}
	if envelope.Status.RunCompleteness != "" {
		return envelope.Status.RunCompleteness
	}
	s := envelope.Status
	return runCompletenessOf(s.TransportReady, s.CollectorFinalized, s.UnqualifiedGenerations, s.DroppedRecords, s.ActivityRecords)
}

type shareRankInput struct {
	Name    string
	Path    string
	SHA256  string
	Capture *cudaprof.Capture
}

type shareReportInput struct {
	Ranks       []shareRankInput
	Base        *shareRankInput
	BaseRanks   []shareRankInput
	BaseLabel   string
	Align       string
	PerfettoURL string
	SourcePaths []string
	FamilyMap   *advise.FamilyMap
}

type shareInGraphIdle struct {
	Rank       string
	Summary    timeline.InGraphIdleSummary
	MeanStepMS *float64
}

func (r shareInGraphIdle) Description() string {
	if r.Summary.Status != "measured" {
		return r.Summary.Reason
	}
	ms, unit := r.Summary.StepIdleMS, "replay"
	if r.MeanStepMS != nil {
		ms, unit = *r.MeanStepMS, "step"
	}
	return fmt.Sprintf("%.3f ms/%s (%.2f%% of replay span; PDL/fusion/megakernel ceiling)", ms, unit, r.Summary.StepIdlePct)
}

func graphIdleForRank(rank decodedRank) shareInGraphIdle {
	r := shareInGraphIdle{Rank: rank.input.Name, Summary: rank.records.InGraphIdle()}
	if r.Summary.Status != "measured" || !strings.HasPrefix(rank.stepNote, "NVTX token/step ranges") {
		return r
	}
	// Only divide by a step count when explicit, disjoint step ranges
	// contain every observed replay without splitting any replay.
	for i := 1; i < len(rank.steps); i++ {
		if rank.steps[i-1].end > rank.steps[i].start {
			return r
		}
	}
	type replay struct {
		journal                             string
		device, context, graph, correlation uint32
	}
	belong := make(map[replay]int)
	for _, a := range rank.records.Activities {
		if a.GraphID == 0 || a.Correlation == 0 || a.End <= a.Start ||
			(a.Subtype != "" && !strings.EqualFold(a.Subtype, "kernel")) {
			continue
		}
		i := sort.Search(len(rank.steps), func(i int) bool { return rank.steps[i].end >= a.End })
		if i == len(rank.steps) || rank.steps[i].start > a.Start {
			return r
		}
		k := replay{a.Journal, a.Device, a.Context, a.GraphID, a.Correlation}
		if old, ok := belong[k]; ok && old != i {
			return r
		}
		belong[k] = i
	}
	if len(belong) != 0 {
		ms := r.Summary.StepIdleMS * float64(len(belong)) / float64(len(rank.steps))
		r.MeanStepMS = &ms
	}
	return r
}

func writeShareReportText(w io.Writer, rep *shareReport) error {
	var b strings.Builder
	fmt.Fprintln(&b, rep.Title)
	fmt.Fprintln(&b, rep.Headline)
	for _, r := range rep.InGraphIdle {
		fmt.Fprintf(&b, "In-graph idle: %s [%s]\n", r.Description(), r.Rank)
		for _, row := range r.Summary.Buckets {
			fmt.Fprintf(&b, "  %s device %d %s graph %d: %.2f%%, %.3f ms/replay (%d replays)\n",
				row.Journal, row.Device, row.BatchBucket, row.GraphID, row.IdlePct, float64(row.IdleMeanNS)/1e6, row.Replays)
		}
	}
	_, err := io.WriteString(w, b.String())
	return err
}

type shareReport struct {
	InterGraphGap      *advise.InterGraphGapSummary
	MemoryTimeline     *advise.MemoryTimelineSummary
	Title              string
	Headline           string
	SliceLabels        []string
	BaseLabel          string
	HasBase            bool
	StepCount          int
	TokensPerStep      int
	LayerCount         int
	StepTimeNanos      int64
	StepTimeText       string
	StepTimeDeltaNanos int64
	StepTimeDeltaPct   float64
	StepTimeDeltaText  string
	BusyPct            float64
	BusyPctDelta       float64
	BusyPctDeltaText   string
	TopFamilies        []shareFamilyRow
	Families           []shareFamilyRow
	GraphLevelNote     string
	InGraphIdle        []shareInGraphIdle
	Timeline           shareStepTimeline
	MultiRank          *shareMultiRankSummary
	Findings           []shareAdviseFinding
	KernelFeatures     []kernelFeatureRow
	PerfettoHref       string
	PerfettoHint       string
	Evidence           shareEvidence
}

type shareFamilyRow struct {
	Family        string
	Color         string
	TimePerStepNs int64
	TimePerStep   string
	SharePct      float64
	Count         int
	HasDelta      bool
	DeltaNanos    int64
	DeltaPct      float64
	DeltaText     string
	DeltaClass    string
}

type shareStepTimeline struct {
	StepDurationNs int64
	StepDurText    string
	SVGWidth       int
	SVGHeight      int
	LabelWidth     int
	PlotWidth      int
	AxisY          int
	LayerBandY     int
	Ticks          []shareAxisTick
	Layers         []shareLayerBand
	Ranks          []shareRankLane
	Legend         []shareLegendItem
}

type shareAxisTick struct {
	X     float64
	Label string
}

type shareLayerBand struct {
	Index  int
	Label  string
	X      float64
	Width  float64
	Shaded bool
}

type shareRankLane struct {
	Name     string
	Y        int
	Height   int
	LabelY   int
	BusyPct  float64
	WaitText string
	Bars     []shareTimelineBar
	Waits    []shareTimelineWait
}

type shareTimelineBar struct {
	X      float64
	Y      int
	Width  float64
	Height int
	Color  string
	Family string
	Title  string
}

type shareTimelineWait struct {
	X      float64
	Y      int
	Width  float64
	Height int
	Title  string
}

type shareLegendItem struct {
	Family string
	Color  string
}

type shareMultiRankSummary struct {
	Alignment      string
	RankCount      int
	Collectives    int
	MeanSkewNanos  int64
	MeanSkewText   string
	MaxSkewNanos   int64
	MaxSkewText    string
	Straggler      string
	WaitCallouts   []string
	PerRankOffsets []string
}

type shareAdviseFinding struct {
	Severity      string
	SeverityClass string
	Rule          string
	Summary       string
}

type shareEvidence struct {
	Notes       []string
	Captures    []shareCaptureProvenance
	StepMethod  string
	LayerMethod string
	AlignMethod string
	CaveatCount int
}

type shareCaptureProvenance struct {
	Label        string
	SHA256       string
	Completeness string
	Isolation    string
	Journals     []string
}

type decodedRank struct {
	input              shareRankInput
	records            timeline.Records
	acts               []classifiedActivity
	steps              []decodeStepWindow
	stepNote           string
	busyNanos          int64
	spanNanos          int64
	busyPct            float64
	offsetNs           int64
	journals           []string
	usedGraphEnvelopes bool
	hasDecodeGraph     bool
}

type classifiedActivity struct {
	rawName string
	name    string
	family  string
	subtype string
	start   int64
	end     int64
	device  uint32
	stream  uint32
	graphID uint32
}

type decodeStepWindow struct {
	start  int64
	end    int64
	tokens int
	label  string
}

func buildShareReport(in shareReportInput) (*shareReport, error) {
	if len(in.Ranks) == 0 {
		return nil, errors.New("at least one rank slice is required")
	}
	alignMode := in.Align
	if alignMode == "" {
		alignMode = "collective"
	}

	decoded := make([]decodedRank, 0, len(in.Ranks))
	var caveats []string
	var provenance []shareCaptureProvenance

	for _, r := range in.Ranks {
		dr, prov, notes, err := decodeRankSlice(r, in.FamilyMap)
		if err != nil {
			return nil, fmt.Errorf("rank %s: %w", r.Name, err)
		}
		decoded = append(decoded, dr)
		provenance = append(provenance, prov)
		caveats = append(caveats, notes...)
	}

	// Run multi-rank analysis when >= 2 ranks exist.
	var multiRank *shareMultiRankSummary
	var rankAdvReport *advise.Report
	usedAlign := alignMode
	if len(decoded) >= 2 {
		advRanks := make([]advise.Rank, len(decoded))
		for i, dr := range decoded {
			advRanks[i] = advise.Rank{Name: dr.input.Name, Capture: dr.input.Capture}
		}
		al := advise.AlignCollective
		if alignMode == "clock" {
			al = advise.AlignClock
		}
		rr, err := advise.AnalyzeRanks(advRanks, al)
		if err != nil && al == advise.AlignCollective {
			caveats = append(caveats, fmt.Sprintf("collective alignment unavailable (%v); fell back to clock alignment", err))
			usedAlign = "clock"
			rr, err = advise.AnalyzeRanks(advRanks, advise.AlignClock)
		}
		if err != nil {
			caveats = append(caveats, fmt.Sprintf("multi-rank analysis unavailable: %v", err))
		} else if rr != nil {
			rankAdvReport = rr
			if rr.Ranks != nil {
				for i := range decoded {
					if i < len(rr.Ranks.Ranks) {
						decoded[i].offsetNs = rr.Ranks.Ranks[i].OffsetNanos
					}
				}
				multiRank = buildShareMultiRankSummary(rr.Ranks)
			}
		}
	}

	// Aggregate step time, busy %, and per-family time/step across ranks (average per rank).
	primary := decoded[0]
	targetSide := summarizeShareSide(decoded)
	stepCount := targetSide.stepCount
	stepTimeNs := targetSide.stepTimeNanos
	tokensPerStep := targetSide.tokensPerStep
	busyPct := targetSide.busyPct
	famTotals, famCounts := targetSide.famTotals, targetSide.famCounts

	// Optional baseline comparison using the same decode and envelope-aware
	// step-time aggregation as the target capture.
	var baseSide shareSideSummary
	hasBase := false
	baseLabel := in.BaseLabel
	baseInputs := in.BaseRanks
	if len(baseInputs) == 0 && in.Base != nil {
		baseInputs = []shareRankInput{*in.Base}
	}
	if len(baseInputs) > 0 {
		if baseLabel == "" {
			baseLabel = baseInputs[0].Name
		}
		baseDecoded := make([]decodedRank, 0, len(baseInputs))
		for _, br := range baseInputs {
			bdr, bprov, bnotes, err := decodeRankSlice(br, in.FamilyMap)
			if err != nil {
				return nil, fmt.Errorf("baseline %s: %w", br.Name, err)
			}
			baseDecoded = append(baseDecoded, bdr)
			bprov.Label = "baseline: " + bprov.Label
			provenance = append(provenance, bprov)
			caveats = append(caveats, bnotes...)
		}
		hasBase = true
		baseSide = summarizeShareSide(baseDecoded)
	}
	baseStepNs := baseSide.stepTimeNanos
	baseBusyPct := baseSide.busyPct
	baseFamTotals := baseSide.famTotals

	graphLabel := targetSide.graphLabel
	if !targetSide.usedGraphEnvelopes && hasBase && baseSide.usedGraphEnvelopes {
		graphLabel = baseSide.graphLabel
	}

	// Build per-family rows sorted by time/step descending.
	families := buildFamilyRows(famTotals, famCounts, baseFamTotals, hasBase, graphLabel)
	topN := min(3, len(families))
	topFamilies := append([]shareFamilyRow(nil), families[:topN]...)

	// Build representative one-decode-step to-scale SVG timeline (all ranks on one clock,
	// grouped by layer, comm colored apart, waits attributed).
	tl, layerMethod := buildShareStepTimeline(decoded, multiRank, graphLabel)

	// Gather advise findings (demangled, 1 line each).
	findings := collectShareFindings(decoded[0].input.Capture, rankAdvReport)

	// Deltas vs baseline. Guard against missing or near-zero (< 0.01 ms)
	// baseline step durations so division never produces absurd percentages.
	const minBaselineStepNanos = 10_000
	var stepDeltaNs int64
	var stepDeltaPct float64
	var stepDeltaText string
	var busyDelta float64
	var busyDeltaText string
	if hasBase {
		if baseStepNs >= minBaselineStepNanos {
			stepDeltaNs = stepTimeNs - baseStepNs
			stepDeltaPct = float64(stepDeltaNs) * 100.0 / float64(baseStepNs)
			stepDeltaText = formatSignedDelta(stepDeltaNs, stepDeltaPct)
		} else {
			stepDeltaText = "n/a"
		}
		if baseStepNs > 0 {
			busyDelta = busyPct - baseBusyPct
			busyDeltaText = fmt.Sprintf("%+.1f pp", busyDelta)
		} else {
			busyDeltaText = "n/a"
		}
	}

	sliceLabels := make([]string, len(decoded))
	for i, dr := range decoded {
		sliceLabels[i] = dr.input.Name
	}

	var graphLevelNote string
	switch {
	case targetSide.usedGraphEnvelopes:
		graphLevelNote = "Graph-level capture: per-kernel families need a node-level capture (--graph-trace=node)."
	case hasBase && baseSide.usedGraphEnvelopes:
		graphLevelNote = "Baseline is a graph-level capture: per-kernel family deltas need a node-level capture (--graph-trace=node)."
	}

	headline := buildHeadlineSentence(sliceLabels, stepTimeNs, busyPct, topFamilies, hasBase, baseLabel, stepDeltaText, multiRank, targetSide.usedGraphEnvelopes, hasBase && baseSide.usedGraphEnvelopes)

	perfettoHref := "https://ui.perfetto.dev"
	perfettoHint := "cudaprof export -open " + strings.Join(in.SourcePaths, " ")
	if len(in.SourcePaths) == 0 {
		perfettoHint = "cudaprof export -open <slice.pprof>"
	}
	if strings.TrimSpace(in.PerfettoURL) != "" {
		u := strings.TrimSpace(in.PerfettoURL)
		if strings.HasPrefix(u, "http://") || strings.HasPrefix(u, "https://") {
			perfettoHref = u
		} else {
			perfettoHint = "cudaprof perfetto " + u
		}
	}

	caveats = append(caveats,
		"Diagnostic share report: per-family times sum exclusive/device kernel durations per step; overlapping streams can make family sums exceed step wall time.",
		"Collector completeness, GPU isolation, and kernel correctness remain separate from timing.",
	)

	title := strings.Join(sliceLabels, " + ")
	if len(sliceLabels) > 3 {
		title = fmt.Sprintf("%s (+%d ranks)", sliceLabels[0], len(sliceLabels)-1)
	}

	inGraphIdle := make([]shareInGraphIdle, 0, len(decoded))
	for _, rank := range decoded {
		inGraphIdle = append(inGraphIdle, graphIdleForRank(rank))
	}

	return &shareReport{
		InterGraphGap:      advise.AnalyzeInterGraphGap(decoded[0].records.Graphs, decoded[0].records.Activities, decoded[0].records.HostSamples),
		MemoryTimeline:     advise.AnalyzeMemoryTimeline(decoded[0].records.MemoryTimeline, decoded[0].records.Ranges),
		Title:              title,
		Headline:           headline,
		SliceLabels:        sliceLabels,
		BaseLabel:          baseLabel,
		HasBase:            hasBase,
		StepCount:          stepCount,
		TokensPerStep:      tokensPerStep,
		LayerCount:         len(tl.Layers),
		StepTimeNanos:      stepTimeNs,
		StepTimeText:       formatDurationNanos(stepTimeNs),
		StepTimeDeltaNanos: stepDeltaNs,
		StepTimeDeltaPct:   stepDeltaPct,
		StepTimeDeltaText:  stepDeltaText,
		BusyPct:            busyPct,
		BusyPctDelta:       busyDelta,
		BusyPctDeltaText:   busyDeltaText,
		TopFamilies:        topFamilies,
		Families:           families,
		GraphLevelNote:     graphLevelNote,
		InGraphIdle:        inGraphIdle,
		Timeline:           tl,
		MultiRank:          multiRank,
		Findings:           findings,
		KernelFeatures:     buildKernelFeatureRows(decoded[0].input.Capture),
		PerfettoHref:       perfettoHref,
		PerfettoHint:       perfettoHint,
		Evidence: shareEvidence{
			Notes:       caveats,
			Captures:    provenance,
			StepMethod:  primary.stepNote,
			LayerMethod: layerMethod,
			AlignMethod: usedAlign,
			CaveatCount: len(caveats),
		},
	}, nil
}

func decodeRankSlice(in shareRankInput, fm *advise.FamilyMap) (decodedRank, shareCaptureProvenance, []string, error) {
	if in.Capture == nil {
		return decodedRank{}, shareCaptureProvenance{}, nil, errors.New("nil capture")
	}
	journals, err := timeline.Journals(in.Capture)
	if err != nil {
		return decodedRank{}, shareCaptureProvenance{}, nil, fmt.Errorf("read journals: %w", err)
	}
	maxRecs, maxBytes := decodeLimits(in.Capture, 0, 0)
	recs, err := timeline.Decode(journals, maxRecs, maxBytes)
	if err != nil {
		return decodedRank{}, shareCaptureProvenance{}, nil, fmt.Errorf("decode timeline: %w", err)
	}

	var notes []string
	var journalNames []string
	for _, j := range recs.Journals {
		if j.Name != "" {
			journalNames = append(journalNames, j.Name)
		}
	}
	sort.Strings(journalNames)

	rawActs := recs.Activities
	usedGraphEnvelopes := false
	if len(recs.Graphs) > 0 {
		if recs.GraphNodes == 0 {
			usedGraphEnvelopes = true
			rawActs = append(append([]timeline.Activity(nil), recs.Activities...), recs.Graphs...)
		} else {
			resolvedGraphs := make(map[uint32]bool)
			for _, a := range recs.Activities {
				if a.GraphID != 0 {
					resolvedGraphs[a.GraphID] = true
				}
			}
			for _, g := range recs.Graphs {
				if g.GraphID == 0 || !resolvedGraphs[g.GraphID] {
					if !usedGraphEnvelopes {
						rawActs = append([]timeline.Activity(nil), recs.Activities...)
						usedGraphEnvelopes = true
					}
					rawActs = append(rawActs, g)
				}
			}
		}
	}

	acts := make([]classifiedActivity, 0, len(rawActs))
	ivs := make([]rawInterval, 0, len(rawActs))
	var minStart, maxEnd int64
	hasTime := false
	hasDecodeGraph := false
	for _, a := range rawActs {
		if a.Start < 0 || a.End <= a.Start {
			continue
		}
		if a.Subtype != "kernel" && a.Subtype != "memcpy" && a.Subtype != "memset" && a.Subtype != "graph_trace" && a.Subtype != "" {
			continue
		}
		if !hasTime {
			minStart, maxEnd = a.Start, a.End
			hasTime = true
		} else {
			if a.Start < minStart {
				minStart = a.Start
			}
			if a.End > maxEnd {
				maxEnd = a.End
			}
		}
		rawName := a.Name
		if a.Subtype == "graph_trace" {
			if strings.Contains(strings.ToLower(a.Name), "decode") {
				hasDecodeGraph = true
			}
			if rawName == "" {
				if a.GraphID != 0 {
					rawName = fmt.Sprintf("cuda_graph_%d", a.GraphID)
				} else {
					rawName = "cuda_graph_replay"
				}
			}
		}
		dem := demangleKernelName(rawName)
		fam := classifyKernelFamilyWithMap(a.Subtype, dem, fm)
		acts = append(acts, classifiedActivity{
			rawName: rawName,
			name:    dem,
			family:  fam,
			subtype: a.Subtype,
			start:   a.Start,
			end:     a.End,
			device:  a.Device,
			stream:  a.Stream,
			graphID: a.GraphID,
		})
		ivs = append(ivs, rawInterval{start: a.Start, end: a.End})
	}
	sort.Slice(acts, func(i, j int) bool {
		if acts[i].start != acts[j].start {
			return acts[i].start < acts[j].start
		}
		return acts[i].end < acts[j].end
	})

	var spanNs, busyNs int64
	var busyPct float64
	if hasTime && maxEnd > minStart {
		spanNs = maxEnd - minStart
		merged := mergeRawIntervals(ivs)
		for _, iv := range merged {
			busyNs += iv.end - iv.start
		}
		busyPct = float64(busyNs) * 100.0 / float64(spanNs)
		if busyPct > 100 {
			busyPct = 100
		}
	}

	steps, stepNote := detectDecodeSteps(recs, acts, minStart, maxEnd)
	if usedGraphEnvelopes {
		notes = append(notes, fmt.Sprintf("%s: CUDA graph replays recorded as graph_trace envelopes (--graph-trace=graph); re-capture with --graph-trace=node for per-kernel breakdown", in.Name))
	}
	if len(acts) == 0 {
		notes = append(notes, fmt.Sprintf("%s: no device kernel/memory activities recorded", in.Name))
	}

	iso := captureIsolation(in.Capture)
	comp := captureRunCompleteness(in.Capture)
	prov := shareCaptureProvenance{
		Label:        in.Name,
		SHA256:       in.SHA256,
		Completeness: comp,
		Isolation:    string(iso.State),
		Journals:     journalNames,
	}

	return decodedRank{
		input:              in,
		records:            recs,
		acts:               acts,
		steps:              steps,
		stepNote:           stepNote,
		busyNanos:          busyNs,
		spanNanos:          spanNs,
		busyPct:            busyPct,
		journals:           journalNames,
		usedGraphEnvelopes: usedGraphEnvelopes,
		hasDecodeGraph:     hasDecodeGraph,
	}, prov, notes, nil
}

// detectDecodeSteps identifies decode step boundaries from NVTX token/step
// markers, CUDA Graph replays, or repeating kernel patterns, falling back to
// the full active span as a single step.
func detectDecodeSteps(recs timeline.Records, acts []classifiedActivity, minStart, maxEnd int64) ([]decodeStepWindow, string) {
	// 1. NVTX ranges marking decode steps or tokens.
	var nvtxSteps []decodeStepWindow
	for _, r := range recs.Ranges {
		if r.Start < 0 || r.End <= r.Start {
			continue
		}
		kind := classifyScopeKind(r.Name)
		low := strings.ToLower(r.Name)
		if kind == "token" || strings.Contains(low, "decode_step") || strings.Contains(low, "forward_decode") ||
			(strings.Contains(low, `"phase":"decode"`) && strings.Contains(low, `"token"`)) {
			nvtxSteps = append(nvtxSteps, decodeStepWindow{
				start:  r.Start,
				end:    r.End,
				tokens: 1,
				label:  formatScopeLabel(r.Name),
			})
		}
	}
	if len(nvtxSteps) > 0 {
		sort.Slice(nvtxSteps, func(i, j int) bool { return nvtxSteps[i].start < nvtxSteps[j].start })
		return nvtxSteps, fmt.Sprintf("NVTX token/step ranges (%d steps)", len(nvtxSteps))
	}

	// 2. CUDA graph replay envelopes in --graph-trace=graph mode (when per-node
	// graph kernel records are absent). Prefer explicit graph envelopes over
	// heuristic sampling-kernel spacing so stray eager kernels cannot collapse
	// step duration.
	if len(recs.Graphs) > 0 && recs.GraphNodes == 0 {
		if graphSteps := graphEnvelopeSteps(recs.Graphs); len(graphSteps) > 0 {
			return graphSteps, fmt.Sprintf("CUDA graph replay envelopes (%d steps)", len(graphSteps))
		}
	}

	// 3. Repeating token-boundary kernels (e.g. sampling / argmax / logit).
	var sampleStarts []int64
	for _, a := range acts {
		low := strings.ToLower(a.name)
		if a.family == "activation" && (strings.Contains(low, "sampl") || strings.Contains(low, "argmax") || strings.Contains(low, "top_k_top_p")) {
			sampleStarts = append(sampleStarts, a.start)
		}
	}
	if len(sampleStarts) >= 2 {
		var steps []decodeStepWindow
		prev := minStart
		for i, s := range sampleStarts {
			if s > prev {
				steps = append(steps, decodeStepWindow{
					start:  prev,
					end:    s,
					tokens: 1,
					label:  fmt.Sprintf("step %d", i),
				})
				prev = s
			}
		}
		if len(steps) > 0 {
			return steps, fmt.Sprintf("inferred from repeating sampling kernels (%d steps)", len(steps))
		}
	}

	// 4. CUDA graph replay envelopes (fallback when mixed with node records).
	if len(recs.Graphs) > 0 {
		if graphSteps := graphEnvelopeSteps(recs.Graphs); len(graphSteps) > 0 {
			return graphSteps, fmt.Sprintf("CUDA graph replay envelopes (%d steps)", len(graphSteps))
		}
	}

	// 5. Fallback: entire active span is 1 decode step.
	if maxEnd > minStart {
		return []decodeStepWindow{{
			start:  minStart,
			end:    maxEnd,
			tokens: 1,
			label:  "step 0",
		}}, "single captured window (1 step)"
	}
	return nil, "no timed device activity"
}

func graphEnvelopeSteps(graphs []timeline.Activity) []decodeStepWindow {
	var graphSteps []decodeStepWindow
	for i, g := range graphs {
		if g.Start < 0 || g.End <= g.Start {
			continue
		}
		graphSteps = append(graphSteps, decodeStepWindow{
			start:  g.Start,
			end:    g.End,
			tokens: 1,
			label:  fmt.Sprintf("graph step %d", i),
		})
	}
	if len(graphSteps) > 0 {
		sort.Slice(graphSteps, func(i, j int) bool { return graphSteps[i].start < graphSteps[j].start })
	}
	return graphSteps
}

type shareSideSummary struct {
	stepCount          int
	stepTimeNanos      int64
	tokensPerStep      int
	busyPct            float64
	famTotals          map[string]int64
	famCounts          map[string]int
	usedGraphEnvelopes bool
	graphLabel         string
}

func summarizeShareSide(decoded []decodedRank) shareSideSummary {
	primary := decoded[0]
	stepCount := len(primary.steps)
	if stepCount < 1 {
		stepCount = 1
	}
	stepTimeNs := medianStepDuration(primary.steps, primary.spanNanos)
	tokensPerStep := 1
	if len(primary.steps) > 0 && primary.steps[0].tokens > 0 {
		tokensPerStep = primary.steps[0].tokens
	}
	var busySum float64
	usedGraphEnvelopes := false
	hasDecodeGraph := false
	for _, dr := range decoded {
		busySum += dr.busyPct
		if dr.usedGraphEnvelopes {
			usedGraphEnvelopes = true
		}
		if dr.hasDecodeGraph {
			hasDecodeGraph = true
		}
	}
	busyPct := busySum / float64(len(decoded))
	graphLabel := "CUDA graph"
	if hasDecodeGraph {
		graphLabel = "decode graph"
	}
	famTotals, famCounts := aggregateFamilyStats(decoded, stepCount)
	return shareSideSummary{
		stepCount:          stepCount,
		stepTimeNanos:      stepTimeNs,
		tokensPerStep:      tokensPerStep,
		busyPct:            busyPct,
		famTotals:          famTotals,
		famCounts:          famCounts,
		usedGraphEnvelopes: usedGraphEnvelopes,
		graphLabel:         graphLabel,
	}
}

func shareFamilyDisplayName(family, graphLabel string) string {
	if family == "cuda_graph" {
		if graphLabel != "" {
			return graphLabel
		}
		return "CUDA graph"
	}
	return family
}

func medianStepDuration(steps []decodeStepWindow, fallbackSpan int64) int64 {
	if len(steps) == 0 {
		return fallbackSpan
	}
	durs := make([]int64, len(steps))
	for i, s := range steps {
		durs[i] = s.end - s.start
	}
	sort.Slice(durs, func(i, j int) bool { return durs[i] < durs[j] })
	return durs[len(durs)/2]
}

func aggregateFamilyStats(decoded []decodedRank, stepCount int) (map[string]int64, map[string]int) {
	totals := make(map[string]int64)
	counts := make(map[string]int)
	if stepCount < 1 {
		stepCount = 1
	}
	rankCount := int64(len(decoded))
	if rankCount < 1 {
		rankCount = 1
	}
	for _, dr := range decoded {
		for _, a := range dr.acts {
			totals[a.family] += a.end - a.start
			counts[a.family]++
		}
	}
	perStep := make(map[string]int64, len(totals))
	for fam, ns := range totals {
		perStep[fam] = ns / (rankCount * int64(stepCount))
	}
	return perStep, counts
}

func buildFamilyRows(perStep map[string]int64, counts map[string]int, basePerStep map[string]int64, hasBase bool, graphLabel string) []shareFamilyRow {
	var totalNs int64
	for _, ns := range perStep {
		totalNs += ns
	}
	seen := make(map[string]bool)
	for fam := range perStep {
		seen[fam] = true
	}
	if hasBase {
		for fam := range basePerStep {
			seen[fam] = true
		}
	}
	rows := make([]shareFamilyRow, 0, len(seen))
	for fam := range seen {
		ns := perStep[fam]
		pct := 0.0
		if totalNs > 0 {
			pct = float64(ns) * 100.0 / float64(totalNs)
		}
		row := shareFamilyRow{
			Family:        shareFamilyDisplayName(fam, graphLabel),
			Color:         kernelFamilyColor(fam),
			TimePerStepNs: ns,
			TimePerStep:   formatDurationNanos(ns),
			SharePct:      pct,
			Count:         counts[fam],
		}
		if hasBase {
			row.HasDelta = true
			bns := basePerStep[fam]
			row.DeltaNanos = ns - bns
			if bns > 0 {
				row.DeltaPct = float64(row.DeltaNanos) * 100.0 / float64(bns)
				row.DeltaText = formatSignedDelta(row.DeltaNanos, row.DeltaPct)
			} else if ns > 0 {
				row.DeltaText = "+" + formatDurationNanos(ns) + " (new)"
			} else {
				row.DeltaText = "0"
			}
			switch {
			case row.DeltaNanos < 0:
				row.DeltaClass = "delta-good"
			case row.DeltaNanos > 0:
				row.DeltaClass = "delta-bad"
			default:
				row.DeltaClass = "delta-flat"
			}
		} else {
			row.DeltaText = "—"
			row.DeltaClass = "delta-flat"
		}
		rows = append(rows, row)
	}
	sort.Slice(rows, func(i, j int) bool {
		if rows[i].TimePerStepNs != rows[j].TimePerStepNs {
			return rows[i].TimePerStepNs > rows[j].TimePerStepNs
		}
		return rows[i].Family < rows[j].Family
	})
	return rows
}

func formatSignedDelta(deltaNs int64, deltaPct float64) string {
	sign := "+"
	absNs := deltaNs
	if deltaNs < 0 {
		sign = "-"
		absNs = -deltaNs
	}
	return fmt.Sprintf("%s%s (%+.1f%%)", sign, formatDurationNanos(absNs), deltaPct)
}

func buildShareMultiRankSummary(rt *advise.RankTimeline) *shareMultiRankSummary {
	if rt == nil {
		return nil
	}
	s := &shareMultiRankSummary{
		Alignment:     string(rt.Alignment),
		RankCount:     len(rt.Ranks),
		Collectives:   rt.Collectives,
		MeanSkewNanos: rt.MeanSkewNanos,
		MeanSkewText:  formatDurationNanos(rt.MeanSkewNanos),
		MaxSkewNanos:  rt.MaxSkewNanos,
		MaxSkewText:   formatDurationNanos(rt.MaxSkewNanos),
		Straggler:     rt.Straggler,
	}
	for _, r := range rt.Ranks {
		s.PerRankOffsets = append(s.PerRankOffsets, fmt.Sprintf("%s: offset %+d ns, wait %s, late %d/%d",
			r.Name, r.OffsetNanos, formatDurationNanos(r.WaitNanos), r.Last, rt.Collectives))
		if r.WaitNanos > 0 {
			msg := fmt.Sprintf("%s waited %s inside collectives", r.Name, formatDurationNanos(r.WaitNanos))
			if rt.Straggler != "" && rt.Straggler != r.Name {
				msg += fmt.Sprintf(" (straggler: %s)", rt.Straggler)
			}
			s.WaitCallouts = append(s.WaitCallouts, msg)
		}
	}
	return s
}

var layerIndexRe = regexp.MustCompile(`(?i)(?:layer|layers|block|decoder_layer|blk)[_.\-:\s]*(\d+)`)

// buildShareStepTimeline builds the proportional SVG timeline for ONE
// representative decode step with all ranks on one aligned clock, grouped by
// layer, comm colored apart, and collective waits attributed.
func buildShareStepTimeline(decoded []decodedRank, mr *shareMultiRankSummary, graphLabel string) (shareStepTimeline, string) {
	const (
		svgW       = 1000
		labelW     = 112
		rightPad   = 18
		plotW      = svgW - labelW - rightPad
		axisY      = 24
		layerBandY = 34
		laneStartY = 62
		laneH      = 32
		laneGap    = 12
	)

	// Pick the representative decode step on rank 0 (prefer step 1 if >= 2 steps
	// to skip any cold start, else step 0).
	primary := decoded[0]
	var stepStart, stepEnd int64
	if len(primary.steps) >= 2 {
		stepStart = primary.steps[1].start + primary.offsetNs
		stepEnd = primary.steps[1].end + primary.offsetNs
	} else if len(primary.steps) == 1 {
		stepStart = primary.steps[0].start + primary.offsetNs
		stepEnd = primary.steps[0].end + primary.offsetNs
	}

	// Expand [stepStart, stepEnd] slightly if other ranks have aligned activities
	// overlapping this step window.
	if stepEnd <= stepStart {
		return shareStepTimeline{
			SVGWidth:  svgW,
			SVGHeight: 100,
		}, "empty step"
	}

	// Collect per-rank activities overlapping the representative step on the aligned clock.
	rankStepActs := make([][]classifiedActivity, len(decoded))
	alignedMin, alignedMax := stepStart, stepEnd
	for ri, dr := range decoded {
		for _, a := range dr.acts {
			as := a.start + dr.offsetNs
			ae := a.end + dr.offsetNs
			if ae <= stepStart || as >= stepEnd {
				continue
			}
			if as < alignedMin {
				alignedMin = as
			}
			if ae > alignedMax {
				alignedMax = ae
			}
			cp := a
			cp.start = as
			cp.end = ae
			rankStepActs[ri] = append(rankStepActs[ri], cp)
		}
	}
	stepDur := alignedMax - alignedMin
	if stepDur < 1 {
		stepDur = 1
	}

	toX := func(ts int64) float64 {
		frac := float64(ts-alignedMin) / float64(stepDur)
		if frac < 0 {
			frac = 0
		}
		if frac > 1 {
			frac = 1
		}
		return float64(labelW) + frac*float64(plotW)
	}

	// Axis ticks (5 evenly spaced human-readable ticks).
	ticks := make([]shareAxisTick, 0, 5)
	for i := 0; i <= 4; i++ {
		frac := float64(i) / 4.0
		ns := int64(math.Round(frac * float64(stepDur)))
		label := "0"
		if ns > 0 {
			label = "+" + formatDurationNanos(ns)
		}
		ticks = append(ticks, shareAxisTick{
			X:     float64(labelW) + frac*float64(plotW),
			Label: label,
		})
	}

	// Infer layer bands for the representative step.
	layers, layerMethod := inferDecodeLayers(primary.records, primary.offsetNs, rankStepActs[0], alignedMin, alignedMax, toX)

	// Attribute cross-rank collective waits inside this step.
	rankWaits := computeStepCollectiveWaits(decoded, rankStepActs)

	// Build per-rank SVG lanes.
	usedFamilies := make(map[string]bool)
	lanes := make([]shareRankLane, 0, len(decoded))
	for ri, dr := range decoded {
		y := laneStartY + ri*(laneH+laneGap)
		acts := rankStepActs[ri]

		// Coalesce if there are hundreds of tiny bars so the SVG stays crisp & small.
		bars := make([]shareTimelineBar, 0, len(acts))
		for _, a := range acts {
			usedFamilies[a.family] = true
			x0 := toX(a.start)
			x1 := toX(a.end)
			w := x1 - x0
			if w < 1.2 {
				w = 1.2
			}
			// Merge adjacent tiny bars of the SAME family that touch within 0.5px.
			if n := len(bars); n > 0 && bars[n-1].Family == a.family && x0-(bars[n-1].X+bars[n-1].Width) <= 0.6 && bars[n-1].Width < 6 && w < 6 {
				bars[n-1].Width = (x0 + w) - bars[n-1].X
				continue
			}
			bars = append(bars, shareTimelineBar{
				X:      x0,
				Y:      y + 4,
				Width:  w,
				Height: laneH - 8,
				Color:  kernelFamilyColor(a.family),
				Family: a.family,
				Title:  fmt.Sprintf("%s [%s] +%s (%s)", a.name, shareFamilyDisplayName(a.family, graphLabel), formatDurationNanos(a.start-alignedMin), formatDurationNanos(a.end-a.start)),
			})
		}

		var waits []shareTimelineWait
		var totalWaitNs int64
		for _, w := range rankWaits[ri] {
			x0 := toX(w.start)
			x1 := toX(w.end)
			bw := x1 - x0
			if bw < 2.0 {
				bw = 2.0
			}
			totalWaitNs += w.end - w.start
			waits = append(waits, shareTimelineWait{
				X:      x0,
				Y:      y + 4,
				Width:  bw,
				Height: laneH - 8,
				Title:  fmt.Sprintf("Wait %s for %s (%s)", formatDurationNanos(w.end-w.start), w.waitedOn, w.kernel),
			})
		}
		waitText := ""
		if totalWaitNs > 0 {
			waitText = "wait " + formatDurationNanos(totalWaitNs)
		}

		lanes = append(lanes, shareRankLane{
			Name:     dr.input.Name,
			Y:        y,
			Height:   laneH,
			LabelY:   y + laneH/2 + 4,
			BusyPct:  dr.busyPct,
			WaitText: waitText,
			Bars:     bars,
			Waits:    waits,
		})
	}

	legend := make([]shareLegendItem, 0, len(usedFamilies))
	for _, fam := range kernelFamilyOrder {
		if usedFamilies[fam] {
			legend = append(legend, shareLegendItem{
				Family: shareFamilyDisplayName(fam, graphLabel),
				Color:  kernelFamilyColor(fam),
			})
		}
	}

	svgH := laneStartY + len(lanes)*(laneH+laneGap) + 12
	if svgH < 120 {
		svgH = 120
	}
	return shareStepTimeline{
		StepDurationNs: stepDur,
		StepDurText:    formatDurationNanos(stepDur),
		SVGWidth:       svgW,
		SVGHeight:      svgH,
		LabelWidth:     labelW,
		PlotWidth:      plotW,
		AxisY:          axisY,
		LayerBandY:     layerBandY,
		Ticks:          ticks,
		Layers:         layers,
		Ranks:          lanes,
		Legend:         legend,
	}, layerMethod
}

type stepWaitSegment struct {
	start    int64
	end      int64
	waitedOn string
	kernel   string
}

func computeStepCollectiveWaits(decoded []decodedRank, rankStepActs [][]classifiedActivity) [][]stepWaitSegment {
	out := make([][]stepWaitSegment, len(decoded))
	if len(decoded) < 2 {
		return out
	}
	// Group comm kernels by demangled name in start order per rank.
	perRank := make([]map[string][]classifiedActivity, len(decoded))
	names := make(map[string]bool)
	for ri := range decoded {
		perRank[ri] = make(map[string][]classifiedActivity)
		for _, a := range rankStepActs[ri] {
			if a.family == "comm" {
				perRank[ri][a.name] = append(perRank[ri][a.name], a)
				names[a.name] = true
			}
		}
	}
	sortedNames := make([]string, 0, len(names))
	for n := range names {
		sortedNames = append(sortedNames, n)
	}
	sort.Strings(sortedNames)

	for _, name := range sortedNames {
		minCount := -1
		for ri := range decoded {
			c := len(perRank[ri][name])
			if minCount < 0 || c < minCount {
				minCount = c
			}
		}
		for k := 0; k < minCount; k++ {
			var maxStart int64
			lastRank := 0
			for ri := range decoded {
				st := perRank[ri][name][k].start
				if ri == 0 || st > maxStart {
					maxStart = st
					lastRank = ri
				}
			}
			for ri := range decoded {
				ev := perRank[ri][name][k]
				if maxStart > ev.start {
					waitEnd := min(maxStart, ev.end)
					if waitEnd > ev.start {
						out[ri] = append(out[ri], stepWaitSegment{
							start:    ev.start,
							end:      waitEnd,
							waitedOn: decoded[lastRank].input.Name,
							kernel:   name,
						})
					}
				}
			}
		}
	}
	return out
}

// inferDecodeLayers groups the representative decode step into layers using
// NVTX layer ranges first, or repeating norm/attention/comm kernel patterns
// when NVTX layer markers are absent.
func inferDecodeLayers(recs timeline.Records, offsetNs int64, stepActs []classifiedActivity, stepStart, stepEnd int64, toX func(int64) float64) ([]shareLayerBand, string) {
	type span struct {
		idx   int
		label string
		start int64
		end   int64
	}
	var nvtxLayers []span
	for _, r := range recs.Ranges {
		rs := r.Start + offsetNs
		re := r.End + offsetNs
		if re <= stepStart || rs >= stepEnd || re <= rs {
			continue
		}
		if m := layerIndexRe.FindStringSubmatch(r.Name); len(m) > 1 {
			idx, _ := strconv.Atoi(m[1])
			nvtxLayers = append(nvtxLayers, span{
				idx:   idx,
				label: fmt.Sprintf("L%d", idx),
				start: max(rs, stepStart),
				end:   min(re, stepEnd),
			})
			continue
		}
		if strings.Contains(r.Name, `"layer"`) {
			lbl := formatScopeLabel(r.Name)
			if idx := strings.Index(lbl, "L"); idx >= 0 {
				nvtxLayers = append(nvtxLayers, span{
					idx:   len(nvtxLayers),
					label: strings.Fields(lbl[idx:])[0],
					start: max(rs, stepStart),
					end:   min(re, stepEnd),
				})
			}
		}
	}
	if len(nvtxLayers) > 0 {
		sort.Slice(nvtxLayers, func(i, j int) bool { return nvtxLayers[i].start < nvtxLayers[j].start })
		bands := make([]shareLayerBand, 0, len(nvtxLayers))
		for i, sp := range nvtxLayers {
			x0 := toX(sp.start)
			x1 := toX(sp.end)
			bands = append(bands, shareLayerBand{
				Index:  sp.idx,
				Label:  sp.label,
				X:      x0,
				Width:  max(1.0, x1-x0),
				Shaded: i%2 == 1,
			})
		}
		return bands, fmt.Sprintf("NVTX layer ranges (%d layers)", len(bands))
	}

	// Infer layers from repeating anchor family (norm -> ... -> norm, or attention -> ... -> attention).
	for _, anchorFamily := range []string{"norm", "attention", "comm"} {
		var anchors []int64
		for _, a := range stepActs {
			if a.family == anchorFamily {
				// Avoid splitting inside a tight pair of norms belonging to one layer
				// unless there are multiple spaced occurrences.
				if len(anchors) == 0 || a.start-anchors[len(anchors)-1] >= (stepEnd-stepStart)/128 {
					anchors = append(anchors, a.start)
				}
			}
		}
		if len(anchors) >= 2 && len(anchors) <= 128 {
			bands := make([]shareLayerBand, 0, len(anchors))
			for i, st := range anchors {
				en := stepEnd
				if i+1 < len(anchors) {
					en = anchors[i+1]
				}
				x0 := toX(st)
				x1 := toX(en)
				bands = append(bands, shareLayerBand{
					Index:  i,
					Label:  fmt.Sprintf("L%d", i),
					X:      x0,
					Width:  max(1.0, x1-x0),
					Shaded: i%2 == 1,
				})
			}
			return bands, fmt.Sprintf("inferred from repeating %s kernels (%d layers)", anchorFamily, len(bands))
		}
	}

	// Fallback: single step band.
	x0 := toX(stepStart)
	x1 := toX(stepEnd)
	return []shareLayerBand{{
		Index:  0,
		Label:  "Step 0",
		X:      x0,
		Width:  max(1.0, x1-x0),
		Shaded: false,
	}}, "single step band"
}

func collectShareFindings(primaryCap *cudaprof.Capture, rankReport *advise.Report) []shareAdviseFinding {
	var items []advise.Item
	if rankReport != nil {
		items = append(items, rankReport.Items...)
	}
	if primaryCap != nil {
		if single, err := advise.Analyze(primaryCap); err == nil && single != nil {
			items = append(items, single.Items...)
		}
	}
	if len(items) == 0 {
		return nil
	}

	sevRank := func(s advise.Severity) int {
		switch s {
		case advise.SeverityReadFirst:
			return 0
		case advise.SeverityCost:
			return 1
		default:
			return 2
		}
	}
	sort.SliceStable(items, func(i, j int) bool {
		ri, rj := sevRank(items[i].Severity), sevRank(items[j].Severity)
		if ri != rj {
			return ri < rj
		}
		return items[i].DeviceTimeNanos > items[j].DeviceTimeNanos
	})

	seen := make(map[string]bool)
	out := make([]shareAdviseFinding, 0, min(len(items), 12))
	for _, it := range items {
		summary := oneLineFinding(demangleText(it.Finding))
		if summary == "" {
			continue
		}
		key := it.Rule + "|" + summary
		if seen[key] {
			continue
		}
		seen[key] = true
		cls := "sev-context"
		switch it.Severity {
		case advise.SeverityReadFirst:
			cls = "sev-readfirst"
		case advise.SeverityCost:
			cls = "sev-cost"
		}
		out = append(out, shareAdviseFinding{
			Severity:      string(it.Severity),
			SeverityClass: cls,
			Rule:          it.Rule,
			Summary:       summary,
		})
		if len(out) >= 12 {
			break
		}
	}
	return out
}

func oneLineFinding(s string) string {
	s = strings.TrimSpace(strings.ReplaceAll(s, "\n", " "))
	s = strings.Join(strings.Fields(s), " ")
	if idx := strings.Index(s, ". "); idx > 20 && idx < 180 {
		return s[:idx+1]
	}
	if len(s) > 180 {
		return s[:177] + "..."
	}
	return s
}

func buildHeadlineSentence(
	slices []string,
	stepTimeNs int64,
	busyPct float64,
	top []shareFamilyRow,
	hasBase bool,
	baseLabel string,
	stepDeltaText string,
	mr *shareMultiRankSummary,
	targetGraphLevel bool,
	baseGraphLevel bool,
) string {
	subject := strings.Join(slices, ", ")
	if len(slices) > 3 {
		subject = fmt.Sprintf("%d ranks (%s..%s)", len(slices), slices[0], slices[len(slices)-1])
	}
	var topParts []string
	for _, f := range top {
		topParts = append(topParts, fmt.Sprintf("%s (%.1f%%)", f.Family, f.SharePct))
	}
	topText := "no device work"
	if len(topParts) > 0 {
		topText = strings.Join(topParts, ", ")
	}
	sentence := fmt.Sprintf("%s runs %s/step at %.1f%% GPU busy, led by %s",
		subject, formatDurationNanos(stepTimeNs), busyPct, topText)
	if hasBase && baseLabel != "" && stepDeltaText != "" {
		sentence += fmt.Sprintf(" (%s vs %s)", stepDeltaText, baseLabel)
	}
	if mr != nil && mr.Straggler != "" && mr.MaxSkewNanos > 0 {
		sentence += fmt.Sprintf("; max cross-rank skew %s (straggler: %s)", mr.MaxSkewText, mr.Straggler)
	}
	sentence += "."
	if targetGraphLevel {
		sentence += " Per-kernel families need a node-level capture (--graph-trace=node)."
	} else if baseGraphLevel {
		sentence += " Baseline lacks node-level detail; per-kernel family deltas need a node-level capture (--graph-trace=node)."
	}
	return sentence
}

var shareReportHTML = template.Must(template.New("share_report").Funcs(template.FuncMap{
	"pct":  func(v float64) string { return fmt.Sprintf("%.1f%%", v) },
	"f1":   func(v float64) string { return fmt.Sprintf("%.1f", v) },
	"join": strings.Join,
}).Parse(`<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>cudaprof report — {{.Title}}</title>
<style>
:root{--bg:#ffffff;--fg:#0f172a;--muted:#475569;--card:#f8fafc;--border:#e2e8f0;--accent:#2563eb;--good:#15803d;--bad:#b91c1c;--warn-bg:#fff7ed;--warn-fg:#9a3412;--warn-bd:#fdba74}
@media (prefers-color-scheme:dark){:root{--bg:#0b1120;--fg:#f1f5f9;--muted:#94a3b8;--card:#111827;--border:#1e293b;--accent:#60a5fa;--good:#4ade80;--bad:#f87171;--warn-bg:#431407;--warn-fg:#fed7aa;--warn-bd:#c2410c}}
*{box-sizing:border-box}
body{margin:0;padding:1.75rem 1.25rem 3rem;background:var(--bg);color:var(--fg);font:15px/1.55 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
main{max-width:1120px;margin:0 auto}
header{margin-bottom:1.5rem}
h1{font-size:1.35rem;font-weight:700;margin:0 0 .45rem;letter-spacing:-.01em}
h2{font-size:1.05rem;font-weight:650;margin:1.75rem 0 .65rem;letter-spacing:-.01em}
.headline{font-size:1.05rem;color:var(--fg);margin:0 0 1rem}
.kpi-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:.75rem}
.kpi{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:.75rem .9rem}
.kpi-label{font-size:.75rem;text-transform:uppercase;letter-spacing:.04em;color:var(--muted);font-weight:600}
.kpi-val{font-size:1.35rem;font-weight:700;margin-top:.15rem;font-variant-numeric:tabular-nums}
.kpi-sub{font-size:.82rem;color:var(--muted);margin-top:.15rem}
.delta-good{color:var(--good);font-weight:600}
.delta-bad{color:var(--bad);font-weight:600}
.delta-flat{color:var(--muted)}
.card{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:1rem}
.svg-wrap{width:100%;overflow-x:auto}
svg.step-svg{display:block;width:100%;height:auto;font-family:system-ui,-apple-system,sans-serif}
.legend{display:flex;flex-wrap:wrap;gap:.75rem;margin-top:.65rem;font-size:.8rem;color:var(--muted)}
.leg-item{display:inline-flex;align-items:center;gap:.35rem}
.swatch{display:inline-block;width:11px;height:11px;border-radius:2px}
.swatch-wait{background:repeating-linear-gradient(-45deg,#f59e0b,#f59e0b 3px,#fef3c7 3px,#fef3c7 6px);border:1px solid #d97706}
.wait-strip{margin-top:.7rem;padding:.55rem .75rem;border-radius:8px;background:var(--warn-bg);color:var(--warn-fg);border:1px solid var(--warn-bd);font-size:.85rem}
table{width:100%;border-collapse:collapse;font-size:.88rem;background:var(--card);border:1px solid var(--border);border-radius:10px;overflow:hidden}
th,td{padding:.52rem .75rem;border-bottom:1px solid var(--border);text-align:left}
th{font-size:.76rem;text-transform:uppercase;letter-spacing:.04em;color:var(--muted);font-weight:650}
tr:last-child td{border-bottom:none}
.num{text-align:right;font-variant-numeric:tabular-nums}
.fam-dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:.45rem;vertical-align:middle}
.findings{list-style:none;margin:0;padding:0;display:flex;flex-direction:column;gap:.45rem}
.findings li{display:flex;align-items:baseline;gap:.55rem;padding:.5rem .75rem;background:var(--card);border:1px solid var(--border);border-radius:8px;font-size:.88rem}
.badge{display:inline-block;padding:.1rem .45rem;border-radius:999px;font-size:.72rem;font-weight:700;white-space:nowrap}
.sev-readfirst{background:#fee2e2;color:#991b1b}
.sev-cost{background:#fef3c7;color:#92400e}
.sev-context{background:#e0f2fe;color:#075985}
.feat-pills{display:flex;flex-wrap:wrap;gap:.3rem}
.feat-used{background:#dcfce7;color:#166534}
.feat-avail{background:#f1f5f9;color:#475569}
.feat-unused{background:#fef3c7;color:#92400e}
.perfetto-box{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:.75rem}
.perfetto-btn{display:inline-block;padding:.5rem 1rem;border-radius:8px;background:var(--accent);color:#fff;text-decoration:none;font-weight:650;font-size:.9rem}
.perfetto-btn:hover{opacity:.9}
.perfetto-hint{font:12.5px ui-monospace,SFMono-Regular,Menlo,monospace;color:var(--muted);background:var(--bg);border:1px solid var(--border);padding:.35rem .6rem;border-radius:6px;overflow-wrap:anywhere}
.evidence-details{margin-top:2rem;border:1px solid var(--border);border-radius:10px;padding:.65rem .9rem;background:var(--card);font-size:.84rem;color:var(--muted)}
.evidence-details summary{cursor:pointer;font-weight:600;color:var(--fg)}
.evidence-details ul{margin:.5rem 0 .25rem;padding-left:1.2rem}
.evidence-details code{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.8rem}
` + reportCSS + `</style>
</head>
<body>
<div class="report-head"><strong>cudaprof</strong><span>Report</span></div>
<main>
  <header id="section-headline">
    <h1>{{.Title}}</h1>
    <p class="headline">{{.Headline}}</p>
    <div class="kpi-grid">
      <div class="kpi">
        <div class="kpi-label">Step time</div>
        <div class="kpi-val">{{.StepTimeText}}</div>
        <div class="kpi-sub">{{if .HasBase}}<span class="{{if lt .StepTimeDeltaNanos 0}}delta-good{{else if gt .StepTimeDeltaNanos 0}}delta-bad{{else}}delta-flat{{end}}">{{.StepTimeDeltaText}}</span> vs {{.BaseLabel}}{{else}}{{.StepCount}} step(s) &middot; {{.TokensPerStep}} tok/step &middot; {{.LayerCount}} layer(s){{end}}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">GPU busy</div>
        <div class="kpi-val">{{pct .BusyPct}}</div>
        <div class="kpi-sub">{{if .HasBase}}{{.BusyPctDeltaText}} vs {{.BaseLabel}}{{else}}active device union{{end}}</div>
      </div>
      {{range .TopFamilies}}
      <div class="kpi">
        <div class="kpi-label">Top: {{.Family}}</div>
        <div class="kpi-val">{{.TimePerStep}}</div>
        <div class="kpi-sub">{{pct .SharePct}}{{if .HasDelta}} &middot; <span class="{{.DeltaClass}}">{{.DeltaText}}</span>{{end}}</div>
      </div>
      {{end}}
    </div>
  </header>

  {{if .InterGraphGap}}
  <section id="section-intergraph-gap">
    <h2>Inter-graph host gap breakdown</h2>
    <p>Measured inter-graph gap: <strong>{{printf "%.2f" .InterGraphGap.TotalGapMs}} ms</strong> across {{.InterGraphGap.GapCount}} gaps ({{.InterGraphGap.ReplayCount}} CUDA Graph replays, {{printf "%.1f" .InterGraphGap.GapSharePct}}% of span; mean {{printf "%.1f" .InterGraphGap.MeanGapUs}} µs, p50 {{printf "%.1f" .InterGraphGap.P50GapUs}} µs, p95 {{printf "%.1f" .InterGraphGap.P95GapUs}} µs, max {{printf "%.1f" .InterGraphGap.MaxGapUs}} µs).</p>
    {{if .InterGraphGap.MeasuredGapNegligible}}
    <p>Inter-graph gap is negligible; no host-gap breakdown required.</p>
    {{else if .InterGraphGap.Causes}}
    <table>
      <thead>
        <tr>
          <th>Cause</th>
          <th>Attributed (ms)</th>
          <th>Share</th>
          <th>Gaps</th>
          <th>Signal</th>
        </tr>
      </thead>
      <tbody>
        {{range .InterGraphGap.Causes}}
        <tr>
          <td><code>{{.Kind}}</code></td>
          <td>{{printf "%.2f" .AttributedMs}}</td>
          <td>{{printf "%.1f" .SharePct}}%</td>
          <td>{{.GapCount}}</td>
          <td>{{.Detail}}</td>
        </tr>
        {{end}}
      </tbody>
    </table>
    {{end}}
  </section>
  {{end}}
  {{if .MemoryTimeline}}
  <section id="section-memory-timeline">
    <h2>GPU memory timeline</h2>
    <p>Peak live allocated: <strong>{{printf "%.2f" .MemoryTimeline.PeakLiveGiB}} GiB</strong> (reserved: {{printf "%.2f" .MemoryTimeline.PeakReservedGiB}} GiB, peak fragmentation: {{printf "%.2f" .MemoryTimeline.PeakFragmentGiB}} GiB).</p>
    <table>
      <thead>
        <tr>
          <th>Category</th>
          <th>Peak (GiB)</th>
          <th>Final Live (GiB)</th>
          <th>Share of Peak</th>
          <th>Allocs</th>
          <th>Frees</th>
        </tr>
      </thead>
      <tbody>
        {{range .MemoryTimeline.Categories}}
        <tr>
          <td><code>{{.Category}}</code></td>
          <td>{{printf "%.2f" .PeakGiB}}</td>
          <td>{{printf "%.2f" .LiveGiB}}</td>
          <td>{{printf "%.1f" .ShareOfPeak}}%</td>
          <td>{{.AllocCount}}</td>
          <td>{{.FreeCount}}</td>
        </tr>
        {{end}}
      </tbody>
    </table>
    {{if .MemoryTimeline.DropPrefillBuckets}}
    <h3>GiB freed by dropping N prefill graph buckets</h3>
    <table>
      <thead>
        <tr>
          <th>Drop N</th>
          <th>GiB Freed</th>
          <th>Remaining Graph Pools (GiB)</th>
          <th>Dropped Buckets</th>
        </tr>
      </thead>
      <tbody>
        {{range .MemoryTimeline.DropPrefillBuckets}}
        <tr>
          <td>{{.DropCount}}</td>
          <td>{{printf "%.2f" .FreedGiB}}</td>
          <td>{{printf "%.2f" .RemainingGraphGiB}}</td>
          <td><code>{{join .DroppedBuckets ", "}}</code></td>
        </tr>
        {{end}}
      </tbody>
    </table>
    {{end}}
  </section>
  {{end}}
  <section id="section-step-timeline">
    <h2>One decode step to scale ({{.Timeline.StepDurText}}{{if gt (len .Timeline.Ranks) 1}} &middot; {{len .Timeline.Ranks}} ranks aligned{{end}})</h2>
    <div class="card">
      <div class="svg-wrap">
        <svg class="step-svg" viewBox="0 0 {{.Timeline.SVGWidth}} {{.Timeline.SVGHeight}}" role="img" aria-label="One decode step timeline to scale">
          <defs>
            <pattern id="wait-hatch" width="6" height="6" patternTransform="rotate(45 0 0)" patternUnits="userSpaceOnUse">
              <rect width="6" height="6" fill="#fef3c7"/>
              <line x1="0" y1="0" x2="0" y2="6" stroke="#d97706" stroke-width="2.5"/>
            </pattern>
          </defs>
          {{$svgH := .Timeline.SVGHeight}}
          {{$layerY := .Timeline.LayerBandY}}
          {{range .Timeline.Layers}}
          <rect x="{{f1 .X}}" y="{{$layerY}}" width="{{f1 .Width}}" height="{{$svgH}}" fill="{{if .Shaded}}rgba(148,163,184,0.10){{else}}transparent{{end}}"/>
          <line x1="{{f1 .X}}" y1="{{$layerY}}" x2="{{f1 .X}}" y2="{{$svgH}}" stroke="rgba(148,163,184,0.35)" stroke-dasharray="3,3" stroke-width="1"/>
          <text x="{{f1 .X}}" y="50" dx="4" font-size="11" font-weight="600" fill="currentColor" opacity="0.72">{{.Label}}</text>
          {{end}}
          {{range .Timeline.Ticks}}
          <line x1="{{f1 .X}}" y1="26" x2="{{f1 .X}}" y2="32" stroke="currentColor" opacity="0.35" stroke-width="1"/>
          <text x="{{f1 .X}}" y="18" text-anchor="middle" font-size="11" fill="currentColor" opacity="0.65">{{.Label}}</text>
          {{end}}
          <line x1="{{.Timeline.LabelWidth}}" y1="30" x2="982" y2="30" stroke="currentColor" opacity="0.25" stroke-width="1"/>
          {{range .Timeline.Ranks}}
          <text x="8" y="{{.LabelY}}" font-size="12" font-weight="600" fill="currentColor">{{.Name}}</text>
          <rect x="{{$.Timeline.LabelWidth}}" y="{{.Y}}" width="{{$.Timeline.PlotWidth}}" height="{{.Height}}" rx="4" fill="rgba(148,163,184,0.08)" stroke="rgba(148,163,184,0.22)" stroke-width="1"/>
          {{range .Bars}}
          <rect x="{{f1 .X}}" y="{{.Y}}" width="{{f1 .Width}}" height="{{.Height}}" rx="2" fill="{{.Color}}"><title>{{.Title}}</title></rect>
          {{end}}
          {{range .Waits}}
          <rect x="{{f1 .X}}" y="{{.Y}}" width="{{f1 .Width}}" height="{{.Height}}" rx="2" fill="url(#wait-hatch)" stroke="#b45309" stroke-width="1"><title>{{.Title}}</title></rect>
          {{end}}
          {{end}}
        </svg>
      </div>
      <div class="legend">
        {{range .Timeline.Legend}}<span class="leg-item"><i class="swatch" style="background:{{.Color}}"></i>{{.Family}}</span>{{end}}
        {{if .MultiRank}}<span class="leg-item"><i class="swatch swatch-wait"></i>Wait (collective arrival skew)</span>{{end}}
      </div>
      {{with .MultiRank}}
      <div class="wait-strip">
        <strong>Multi-rank alignment ({{.Alignment}}):</strong> {{.Collectives}} matched collective(s), mean skew {{.MeanSkewText}}, max skew {{.MaxSkewText}}{{if .Straggler}}, straggler <strong>{{.Straggler}}</strong>{{end}}.
        {{if .WaitCallouts}} {{join .WaitCallouts "; "}}.{{end}}
      </div>
      {{end}}
    </div>
  </section>

  <section id="section-families">
    <h2>Per-family breakdown</h2>
    {{range .InGraphIdle}}
    <div class="kpi-sub"><strong>In-graph idle · {{.Rank}}</strong> {{.Description}}</div>
    {{if .Summary.Buckets}}
    <table><thead><tr><th>Journal</th><th>Device</th><th>Batch</th><th>Graph</th><th>Replays</th><th>Idle ns/replay</th><th>Idle %</th></tr></thead>
    <tbody>{{range .Summary.Buckets}}<tr><td>{{.Journal}}</td><td>{{.Device}}</td><td>{{.BatchBucket}}</td><td>{{.GraphID}}</td><td>{{.Replays}}</td><td>{{.IdleMeanNS}}</td><td>{{printf "%.2f" .IdlePct}}</td></tr>{{end}}</tbody></table>
    {{end}}
    {{end}}
    {{if .GraphLevelNote}}<p class="kpi-sub" style="margin:0 0 .65rem">{{.GraphLevelNote}}</p>{{end}}
    <table>
      <thead>
        <tr>
          <th>Family</th>
          <th class="num">Time / step</th>
          <th class="num">%</th>
          <th class="num">Count</th>
          <th class="num">Delta{{if .HasBase}} (vs {{.BaseLabel}}){{end}}</th>
        </tr>
      </thead>
      <tbody>
        {{range .Families}}
        <tr>
          <td><span class="fam-dot" style="background:{{.Color}}"></span>{{.Family}}</td>
          <td class="num">{{.TimePerStep}}</td>
          <td class="num">{{pct .SharePct}}</td>
          <td class="num">{{.Count}}</td>
          <td class="num {{.DeltaClass}}">{{.DeltaText}}</td>
        </tr>
        {{end}}
      </tbody>
    </table>
  </section>

  <section id="section-advise">
    <h2>Advise findings</h2>
    {{if .Findings}}
    <ul class="findings">
      {{range .Findings}}
      <li><span class="badge {{.SeverityClass}}">{{.Severity}}</span><span>{{.Summary}}</span></li>
      {{end}}
    </ul>
    {{else}}
    <div class="card">No optimization findings flagged for this slice.</div>
    {{end}}
  </section>

  <section id="section-perfetto">
    <h2>Open in Perfetto</h2>
    <div class="card perfetto-box">
      <a class="perfetto-btn" href="{{.PerfettoHref}}" target="_blank" rel="noopener noreferrer">Open Perfetto UI</a>
      <span class="perfetto-hint">{{.PerfettoHint}}</span>
    </div>
  </section>

  <details class="evidence-details">
    <summary>Evidence &amp; caveats ({{.Evidence.CaveatCount}} notes)</summary>
    <ul>
      <li>Step segmentation: {{.Evidence.StepMethod}}</li>
      <li>Layer grouping: {{.Evidence.LayerMethod}}</li>
      <li>Clock alignment: {{.Evidence.AlignMethod}}</li>
      {{range .Evidence.Captures}}
      <li>Capture <strong>{{.Label}}</strong>: completeness={{.Completeness}}, isolation={{.Isolation}}{{if .SHA256}}, sha256=<code>{{.SHA256}}</code>{{end}}{{if .Journals}}, journals=<code>{{join .Journals ", "}}</code>{{end}}</li>
      {{end}}
      {{with .MultiRank}}{{range .PerRankOffsets}}<li>{{.}}</li>{{end}}{{end}}
      {{range .Evidence.Notes}}<li>{{.}}</li>{{end}}
    </ul>
  </details>
  {{if .KernelFeatures}}
  <section id="section-arch-features">
    <h2>Hardware feature audit</h2>
    <table>
      <thead>
        <tr>
          <th>Kernel</th>
          <th>SM</th>
          <th>Used</th>
          <th>Available</th>
          <th>Unused</th>
          <th>Evidence</th>
        </tr>
      </thead>
      <tbody>
        {{range .KernelFeatures}}
        <tr>
          <td><code>{{.Kernel}}</code></td>
          <td><code>{{.SM}}</code></td>
          <td><div class="feat-pills">{{range .Used}}<span class="badge feat-used">{{.}}</span>{{else}}&mdash;{{end}}</div></td>
          <td><div class="feat-pills">{{range .Available}}<span class="badge feat-avail">{{.}}</span>{{else}}&mdash;{{end}}</div></td>
          <td><div class="feat-pills">{{range .Unused}}<span class="badge feat-unused">{{.}}</span>{{else}}&mdash;{{end}}</div></td>
          <td>{{if .Evidence}}<code>{{.Evidence}}</code>{{else}}&mdash;{{end}}</td>
        </tr>
        {{end}}
      </tbody>
    </table>
  </section>
  {{end}}
</main>
</body>
</html>`))

func writeShareReportHTML(w io.Writer, rep *shareReport) error {
	if rep == nil {
		return errors.New("nil share report")
	}
	return shareReportHTML.Execute(w, rep)
}
