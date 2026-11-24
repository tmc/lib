package main

import (
	"errors"
	"fmt"
	"html/template"
	"io"
	"math"
	"os"
	"regexp"
	"sort"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
)

type fleetHTMLInput struct {
	Replica *advise.FleetReport
	Compare *advise.FleetCompareReport
	Options fleetOptions
}

type fleetHTMLData struct {
	Title               string
	IsAB                bool
	SingleProcess       bool
	ModeLabel           string
	TrayCountA          int
	TrayCountB          int
	Align               string
	WindowSpec          string
	RankPattern         string
	SignalRatio         float64
	SignalCount         int
	NoiseCount          int
	InsuffCount         int
	MeasuredCount       int
	Metrics             []fleetHTMLMetric
	Heatmap             fleetHTMLHeatmap
	Trays               []fleetHTMLTrayRow
	Incomparable        bool
	ComparabilityIssues []advise.ComparabilityIssue
	HWBaseline          *fleetHTMLHWBaseline
}

type fleetHTMLHWGPU struct {
	Device         string
	Model          string
	MatmulText     string
	CopyText       string
	StreamText     string
	PowerCapText   string
	Verdict        string
	VerdictCls     string
	FlagsText      string
}

type fleetHTMLHWBaseline struct {
	Verdict        string
	VerdictCls     string
	GPUCount       int
	SlowCount      int
	PowerCapCount  int
	UnsteadyCount  int
	CorrStatus     string
	CorrDetail     string
	CorrCls        string
	GPUs           []fleetHTMLHWGPU
}

type fleetHTMLDot struct {
	X       float64
	Y       float64
	Tray    string
	Arm     string
	ValText string
	Tip     string
}

type fleetHTMLBand struct {
	HasBand bool
	X       float64
	Width   float64
	MedianX float64
	MedText string
}

type fleetHTMLAxisTick struct {
	X     float64
	Label string
}

type fleetHTMLMetric struct {
	Key        string
	Label      string
	Unit       string
	IsAB       bool
	HasData    bool
	CountA     int
	CountB     int
	MedianA    string
	MedianB    string
	MeanA      string
	RangeA     string
	NoiseA     string
	CVA        string
	Delta      string
	DeltaPct   string
	Pooled     string
	EffectSNR  string
	Verdict    string
	VerdictCls string
	SVGHeight  int
	PlotLeft   float64
	PlotRight  float64
	LaneAY     float64
	LaneBY     float64
	Ticks      []fleetHTMLAxisTick
	BandA      fleetHTMLBand
	BandB      fleetHTMLBand
	DotsA      []fleetHTMLDot
	DotsB      []fleetHTMLDot
	HasDeltaLn bool
	DeltaX1    float64
	DeltaX2    float64
}

type fleetHTMLHeatmapCell struct {
	Rank   string
	Active bool
	Tip    string
}

type fleetHTMLHeatmapRow struct {
	Arm       string
	Tray      string
	Straggler string
	Cells     []fleetHTMLHeatmapCell
}

type fleetHTMLHeatmapCol struct {
	Rank    string
	CountA  int
	ShareA  string
	CountB  int
	ShareB  string
	Total   int
	IsTotal bool
}

type fleetHTMLHeatmap struct {
	HasRows   bool
	IsAB      bool
	Columns   []fleetHTMLHeatmapCol
	Rows      []fleetHTMLHeatmapRow
	Summary   string
	SummaryOK bool
}

type fleetHTMLTrayRow struct {
	Arm            string
	Name           string
	Ranks          int
	Collectives    int
	Steps          int
	WindowMS       float64
	WindowText     string
	MeanComputeMS  float64
	MeanCompText   string
	MaxComputeMS   float64
	MaxCompText    string
	MeanWaitMS     float64
	MeanWaitText   string
	MaxWaitMS      float64
	MaxWaitText    string
	ExposedCommPct float64
	ExposedText    string
	HasStepSkew    bool
	SkewP50US      float64
	SkewP50Text    string
	SkewP95US      float64
	SkewP95Text    string
	SkewP99US      float64
	SkewP99Text    string
	LaunchRate     float64
	LaunchText     string
	EagerRatio     float64
	EagerText      string
	HasGPUActive   bool
	GPUActivePct   float64
	GPUActiveText  string
	PhaseSplitText string
	BatchMText     string
	NVMLText       string
	Straggler      string
}

func writeFleetHTMLFile(path string, in fleetHTMLInput) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	return errors.Join(writeFleetHTML(f, in), f.Close())
}

func writeFleetHTML(w io.Writer, in fleetHTMLInput) error {
	if in.Replica == nil && in.Compare == nil {
		return errors.New("fleet html: missing report input")
	}
	data := buildFleetHTMLData(in)
	return fleetHTMLTemplate.Execute(w, data)
}

func buildFleetHTMLData(in fleetHTMLInput) fleetHTMLData {
	align := string(in.Options.align)
	if align == "" {
		align = string(advise.AlignClock)
	}
	rankPat := ""
	if in.Options.rankPattern != nil {
		rankPat = in.Options.rankPattern.String()
	}

	d := fleetHTMLData{
		Align:       align,
		WindowSpec:  in.Options.window.spec,
		RankPattern: rankPat,
	}

	if in.Compare != nil {
		cmp := in.Compare
		d.IsAB = true
		d.SingleProcess = allSingleProcess(cmp.A.Samples) && allSingleProcess(cmp.B.Samples)
		d.ModeLabel = "A/B Comparison"
		d.Title = fmt.Sprintf("Fleet A/B Dashboard (%d vs %d trays)", cmp.A.Replicas, cmp.B.Replicas)
		d.TrayCountA = cmp.A.Replicas
		d.TrayCountB = cmp.B.Replicas
		d.SignalRatio = cmp.SignalRatio
		if d.SignalRatio == 0 {
			d.SignalRatio = advise.DefaultFleetSignalRatio
		}

		for _, m := range cmp.Metrics {
			if d.SingleProcess && m.A.Count == 0 && m.B.Count == 0 && isFleetHTMLCrossRankMetric(m.Metric) {
				continue
			}
			switch m.Verdict {
			case advise.FleetVerdictSignal:
				d.SignalCount++
			case advise.FleetVerdictNoise:
				d.NoiseCount++
			case advise.FleetVerdictInsufficientReplicas:
				d.InsuffCount++
			}
			if m.A.Count > 0 || m.B.Count > 0 {
				d.MeasuredCount++
			}
			d.Metrics = append(d.Metrics, buildABMetricPlot(m, cmp.A.Samples, cmp.B.Samples))
		}
		if !d.SingleProcess {
			d.Heatmap = buildFleetHeatmap(cmp.A.Samples, cmp.B.Samples, true)
		}
		d.Trays = append(buildFleetTrayRows("A", cmp.A.Samples), buildFleetTrayRows("B", cmp.B.Samples)...)
		d.Incomparable = !cmp.Comparable
		d.ComparabilityIssues = cmp.ComparabilityIssues
		d.HWBaseline = buildFleetHTMLHWBaseline(cmp.HardwareBaseline)
		return d
	}

	rep := in.Replica
	d.SingleProcess = allSingleProcess(rep.Samples)
	d.ModeLabel = "Replica Noise Floor"
	d.Title = fmt.Sprintf("Fleet Replica Dashboard (%d trays)", rep.Replicas)
	d.TrayCountA = rep.Replicas
	for _, m := range rep.Metrics {
		if d.SingleProcess && m.Count == 0 && isFleetHTMLCrossRankMetric(m.Metric) {
			continue
		}
		if m.Count > 0 {
			d.MeasuredCount++
		}
		if m.Count < 2 {
			d.InsuffCount++
		}
		d.Metrics = append(d.Metrics, buildReplicaMetricPlot(m, rep.Samples))
	}
	if !d.SingleProcess {
		d.Heatmap = buildFleetHeatmap(rep.Samples, nil, false)
	}
	d.Trays = buildFleetTrayRows("", rep.Samples)
	d.Incomparable = !rep.Comparable
	d.ComparabilityIssues = rep.ComparabilityIssues
	d.HWBaseline = buildFleetHTMLHWBaseline(rep.HardwareBaseline)
	return d
}

func buildFleetHTMLHWBaseline(hw *advise.HWBaselineSummary) *fleetHTMLHWBaseline {
	if hw == nil {
		return nil
	}
	out := &fleetHTMLHWBaseline{
		Verdict:       hw.Verdict,
		VerdictCls:    hwVerdictClass(hw.HasHardwareStraggler(), hw.UnsteadyCount > 0),
		GPUCount:      hw.GPUCount,
		SlowCount:     hw.SlowCount,
		PowerCapCount: hw.PowerCappedCount,
		UnsteadyCount: hw.UnsteadyCount,
		GPUs:          make([]fleetHTMLHWGPU, 0, len(hw.GPUs)),
	}
	if hw.Correlation != nil {
		out.CorrStatus = hw.Correlation.Status
		out.CorrDetail = hw.Correlation.Detail
		switch hw.Correlation.Status {
		case "hardware-correlated", "hardware-degraded":
			out.CorrCls = "badge-hw-fail"
		case "software/host-straggler (hardware healthy)":
			out.CorrCls = "badge-insuff"
		default:
			out.CorrCls = "badge-signal"
		}
	}
	fmtRate := func(v float64) string {
		if v <= 0 {
			return "-"
		}
		return fmt.Sprintf("%.1f", v)
	}
	for _, g := range hw.GPUs {
		model := g.Name
		if model == "" {
			model = "-"
		}
		var flags []string
		for _, f := range g.Flags {
			if f.P90Pct > 0 {
				flags = append(flags, fmt.Sprintf("%s:%s(+%.1f%%)", f.Workload, f.Reason, f.P90Pct))
			} else {
				flags = append(flags, fmt.Sprintf("%s:%s", f.Workload, f.Reason))
			}
		}
		for _, lim := range g.OtherLimits {
			flags = append(flags, "limit:"+lim)
		}
		flagsText := "-"
		if len(flags) > 0 {
			flagsText = strings.Join(flags, ", ")
		}
		out.GPUs = append(out.GPUs, fleetHTMLHWGPU{
			Device:       g.Key(),
			Model:        model,
			MatmulText:   fmtRate(g.MatmulTFLOPS),
			CopyText:     fmtRate(g.CopyGBs),
			StreamText:   fmtRate(g.StreamGBs),
			PowerCapText: fmt.Sprintf("%.1f%%", g.PowerCappedPct),
			Verdict:      g.Verdict,
			VerdictCls:   hwVerdictClass(g.Slow || g.PowerCapped || g.Throttled, g.Unsteady),
			FlagsText:    flagsText,
		})
	}
	return out
}

func hwVerdictClass(bad, unsteady bool) string {
	if bad {
		return "badge-hw-fail"
	}
	if unsteady {
		return "badge-insuff"
	}
	return "badge-signal"
}

func allSingleProcess(samples []advise.FleetSample) bool {
	if len(samples) == 0 {
		return false
	}
	for _, s := range samples {
		if s.Ranks >= 2 {
			return false
		}
	}
	return true
}

func isFleetHTMLCrossRankMetric(key string) bool {
	switch key {
	case "mean_coll_wait_ms", "max_coll_wait_ms", "exposed_comm_pct",
		"skew_p50_us", "skew_p95_us", "skew_p99_us",
		"iket_spin_ms", "iket_transfer_ms", "iket_spin_pct":
		return true
	default:
		return false
	}
}

const (
	fleetSVGPlotLeft  = 44.0
	fleetSVGPlotRight = 612.0
)

func buildReplicaMetricPlot(m advise.FleetMetricStats, samples []advise.FleetSample) fleetHTMLMetric {
	out := fleetHTMLMetric{
		Key:       m.Metric,
		Label:     m.Label,
		Unit:      m.Unit,
		CountA:    m.Count,
		SVGHeight: 84,
		PlotLeft:  fleetSVGPlotLeft,
		PlotRight: fleetSVGPlotRight,
		LaneAY:    34,
	}
	if m.Count == 0 {
		out.MedianA = "-"
		out.MeanA = "-"
		out.RangeA = "-"
		out.NoiseA = "-"
		out.CVA = "-"
		return out
	}
	out.HasData = true
	out.MedianA = formatFleetHTMLVal(m.Unit, m.Median)
	out.MeanA = formatFleetHTMLVal(m.Unit, m.Mean)
	out.RangeA = fmt.Sprintf("%s – %s", formatFleetHTMLVal(m.Unit, m.Min), formatFleetHTMLVal(m.Unit, m.Max))
	out.NoiseA = formatFleetHTMLVal(m.Unit, m.NoiseFloor)
	out.CVA = fmt.Sprintf("%.1f%%", m.CVPct)

	var rawDots []rawStripDot
	lo, hi := m.Median-m.NoiseFloor, m.Median+m.NoiseFloor
	for _, s := range samples {
		if v, ok := fleetSampleMetricValue(s, m.Metric); ok {
			rawDots = append(rawDots, rawStripDot{name: s.Name, straggler: s.Straggler, val: v})
			lo = min(lo, v)
			hi = max(hi, v)
		}
	}
	lo, hi = padPlotRange(lo, hi, m.Unit)
	scale := func(v float64) float64 {
		return mapPlotX(v, lo, hi, fleetSVGPlotLeft, fleetSVGPlotRight)
	}
	out.Ticks = buildAxisTicks(lo, hi, m.Unit, fleetSVGPlotLeft, fleetSVGPlotRight)
	out.BandA = buildBand(m.Median, m.NoiseFloor, m.Unit, lo, hi, scale)
	out.DotsA = placeStripDots(rawDots, out.LaneAY, scale, m.Unit)
	return out
}

func buildABMetricPlot(m advise.FleetMetricComparison, samplesA, samplesB []advise.FleetSample) fleetHTMLMetric {
	out := fleetHTMLMetric{
		Key:        m.Metric,
		Label:      m.Label,
		Unit:       m.Unit,
		IsAB:       true,
		CountA:     m.A.Count,
		CountB:     m.B.Count,
		Verdict:    string(m.Verdict),
		VerdictCls: verdictClass(m.Verdict),
		SVGHeight:  124,
		PlotLeft:   fleetSVGPlotLeft,
		PlotRight:  fleetSVGPlotRight,
		LaneAY:     34,
		LaneBY:     74,
		MedianA:    "-",
		MedianB:    "-",
		Delta:      "-",
		DeltaPct:   "-",
		Pooled:     "-",
		EffectSNR:  "-",
	}
	if m.A.Count > 0 {
		out.MedianA = formatFleetHTMLVal(m.Unit, m.A.Median)
	}
	if m.B.Count > 0 {
		out.MedianB = formatFleetHTMLVal(m.Unit, m.B.Median)
	}
	if m.A.Count > 0 && m.B.Count > 0 {
		out.Delta = formatFleetHTMLDelta(m.Unit, m.Delta)
		if m.A.Median != 0 {
			out.DeltaPct = fmt.Sprintf("%+.1f%%", m.DeltaPct)
		}
	}
	if m.Verdict != advise.FleetVerdictInsufficientReplicas {
		out.Pooled = formatFleetHTMLVal(m.Unit, m.PooledNoiseFloor)
		if m.PooledNoiseFloor == 0 && m.Delta != 0 {
			out.EffectSNR = "inf"
		} else {
			out.EffectSNR = fmt.Sprintf("%.2fx", m.EffectNoiseRatio)
		}
	}
	if m.A.Count == 0 && m.B.Count == 0 {
		return out
	}
	out.HasData = true

	var rawA, rawB []rawStripDot
	hasBounds := false
	var lo, hi float64
	include := func(v float64) {
		if !hasBounds {
			lo, hi, hasBounds = v, v, true
			return
		}
		lo = min(lo, v)
		hi = max(hi, v)
	}
	if m.A.Count > 0 {
		include(m.A.Median - m.A.NoiseFloor)
		include(m.A.Median + m.A.NoiseFloor)
	}
	if m.B.Count > 0 {
		include(m.B.Median - m.B.NoiseFloor)
		include(m.B.Median + m.B.NoiseFloor)
	}
	for _, s := range samplesA {
		if v, ok := fleetSampleMetricValue(s, m.Metric); ok {
			rawA = append(rawA, rawStripDot{name: s.Name, arm: "A", straggler: s.Straggler, val: v})
			include(v)
		}
	}
	for _, s := range samplesB {
		if v, ok := fleetSampleMetricValue(s, m.Metric); ok {
			rawB = append(rawB, rawStripDot{name: s.Name, arm: "B", straggler: s.Straggler, val: v})
			include(v)
		}
	}
	lo, hi = padPlotRange(lo, hi, m.Unit)
	scale := func(v float64) float64 {
		return mapPlotX(v, lo, hi, fleetSVGPlotLeft, fleetSVGPlotRight)
	}
	out.Ticks = buildAxisTicks(lo, hi, m.Unit, fleetSVGPlotLeft, fleetSVGPlotRight)
	if m.A.Count > 0 {
		out.BandA = buildBand(m.A.Median, m.A.NoiseFloor, m.Unit, lo, hi, scale)
		out.DotsA = placeStripDots(rawA, out.LaneAY, scale, m.Unit)
	}
	if m.B.Count > 0 {
		out.BandB = buildBand(m.B.Median, m.B.NoiseFloor, m.Unit, lo, hi, scale)
		out.DotsB = placeStripDots(rawB, out.LaneBY, scale, m.Unit)
	}
	if m.A.Count > 0 && m.B.Count > 0 {
		out.HasDeltaLn = true
		out.DeltaX1 = out.BandA.MedianX
		out.DeltaX2 = out.BandB.MedianX
	}
	return out
}

type rawStripDot struct {
	name      string
	arm       string
	straggler string
	val       float64
}

func placeStripDots(pts []rawStripDot, laneY float64, scale func(float64) float64, unit string) []fleetHTMLDot {
	if len(pts) == 0 {
		return nil
	}
	type indexed struct {
		p rawStripDot
		x float64
	}
	items := make([]indexed, len(pts))
	for i, p := range pts {
		items[i] = indexed{p: p, x: scale(p.val)}
	}
	sort.SliceStable(items, func(i, j int) bool {
		return items[i].x < items[j].x
	})

	// Offset closely spaced dots vertically so overlapping trays remain visible.
	offsets := []float64{0, -7, 7, -13, 13}
	out := make([]fleetHTMLDot, 0, len(items))
	var placedX []float64
	for _, it := range items {
		cluster := 0
		for j := len(placedX) - 1; j >= 0; j-- {
			if math.Abs(it.x-placedX[j]) < 8.5 {
				cluster++
			} else {
				break
			}
		}
		dy := offsets[cluster%len(offsets)]
		placedX = append(placedX, it.x)
		valText := formatFleetHTMLVal(unit, it.p.val)
		tip := fmt.Sprintf("%s: %s %s", it.p.name, valText, unit)
		if it.p.arm != "" {
			tip = fmt.Sprintf("[%s] %s", it.p.arm, tip)
		}
		if it.p.straggler != "" {
			tip += fmt.Sprintf(" (straggler: %s)", it.p.straggler)
		}
		out = append(out, fleetHTMLDot{
			X:       round1(it.x),
			Y:       round1(laneY + dy),
			Tray:    it.p.name,
			Arm:     it.p.arm,
			ValText: valText,
			Tip:     tip,
		})
	}
	return out
}

func buildBand(median, noise float64, unit string, lo, hi float64, scale func(float64) float64) fleetHTMLBand {
	x1 := scale(max(lo, median-noise))
	x2 := scale(min(hi, median+noise))
	w := x2 - x1
	if w < 2 {
		w = 2
		x1 = scale(median) - 1
	}
	return fleetHTMLBand{
		HasBand: true,
		X:       round1(x1),
		Width:   round1(w),
		MedianX: round1(scale(median)),
		MedText: formatFleetHTMLVal(unit, median),
	}
}

func padPlotRange(lo, hi float64, unit string) (float64, float64) {
	span := hi - lo
	if span <= 0 {
		pad := math.Abs(lo) * 0.1
		if pad == 0 {
			pad = 1
		}
		lo -= pad
		hi += pad
	} else {
		pad := span * 0.08
		lo -= pad
		hi += pad
	}
	if unit != "" && lo < 0 && hi >= 0 {
		// Fleet metrics are non-negative quantities.
		if lo > -(hi-lo)*0.25 {
			lo = 0
		}
	}
	return lo, hi
}

func mapPlotX(v, lo, hi, left, right float64) float64 {
	if hi <= lo {
		return (left + right) / 2
	}
	t := (v - lo) / (hi - lo)
	t = max(0, min(1, t))
	return left + t*(right-left)
}

func buildAxisTicks(lo, hi float64, unit string, left, right float64) []fleetHTMLAxisTick {
	mid := (lo + hi) / 2
	return []fleetHTMLAxisTick{
		{X: round1(left), Label: formatFleetHTMLVal(unit, lo)},
		{X: round1((left + right) / 2), Label: formatFleetHTMLVal(unit, mid)},
		{X: round1(right), Label: formatFleetHTMLVal(unit, hi)},
	}
}

func round1(v float64) float64 {
	return math.Round(v*10) / 10
}

var indexedRankRE = regexp.MustCompile(`^(.*?)(\d+)$`)

func buildFleetHeatmap(samplesA, samplesB []advise.FleetSample, isAB bool) fleetHTMLHeatmap {
	all := make([]advise.FleetSample, 0, len(samplesA)+len(samplesB))
	all = append(all, samplesA...)
	all = append(all, samplesB...)
	if len(all) == 0 {
		return fleetHTMLHeatmap{}
	}

	rankSet := make(map[string]bool)
	hasNone := false
	maxRanks := 0
	for _, s := range all {
		if s.Ranks > maxRanks {
			maxRanks = s.Ranks
		}
		if s.Straggler == "" {
			hasNone = true
		} else {
			rankSet[s.Straggler] = true
		}
	}

	// If observed stragglers share a common indexed prefix (e.g., TP2 on 4-rank
	// trays), fill in the sibling ranks 0..maxRanks-1 so pinned vs distributed
	// straggler behavior is visually obvious.
	if maxRanks > 1 && maxRanks <= 64 && len(rankSet) > 0 {
		prefix := ""
		consistent := true
		for r := range rankSet {
			m := indexedRankRE.FindStringSubmatch(r)
			if m == nil {
				consistent = false
				break
			}
			idx, err := strconv.Atoi(m[2])
			if err != nil || idx < 0 || idx >= maxRanks {
				consistent = false
				break
			}
			if prefix == "" {
				prefix = m[1]
			} else if prefix != m[1] {
				consistent = false
				break
			}
		}
		if consistent {
			for i := 0; i < maxRanks; i++ {
				rankSet[fmt.Sprintf("%s%d", prefix, i)] = true
			}
		}
	}

	colNames := make([]string, 0, len(rankSet)+1)
	for r := range rankSet {
		colNames = append(colNames, r)
	}
	sort.Slice(colNames, func(i, j int) bool {
		return naturalRankLess(colNames[i], colNames[j])
	})
	if hasNone || len(colNames) == 0 {
		colNames = append(colNames, "(none)")
	}

	countA := make(map[string]int)
	countB := make(map[string]int)
	norm := func(s string) string {
		if s == "" {
			return "(none)"
		}
		return s
	}
	for _, s := range samplesA {
		countA[norm(s.Straggler)]++
	}
	for _, s := range samplesB {
		countB[norm(s.Straggler)]++
	}

	cols := make([]fleetHTMLHeatmapCol, 0, len(colNames))
	for _, c := range colNames {
		ca := countA[c]
		cb := countB[c]
		shareA := "0%"
		if len(samplesA) > 0 {
			shareA = fmt.Sprintf("%.0f%%", float64(ca)/float64(len(samplesA))*100)
		}
		shareB := "0%"
		if len(samplesB) > 0 {
			shareB = fmt.Sprintf("%.0f%%", float64(cb)/float64(len(samplesB))*100)
		}
		cols = append(cols, fleetHTMLHeatmapCol{
			Rank:   c,
			CountA: ca,
			ShareA: shareA,
			CountB: cb,
			ShareB: shareB,
			Total:  ca + cb,
		})
	}

	makeRows := func(arm string, samples []advise.FleetSample) []fleetHTMLHeatmapRow {
		rows := make([]fleetHTMLHeatmapRow, 0, len(samples))
		for _, s := range samples {
			st := norm(s.Straggler)
			cells := make([]fleetHTMLHeatmapCell, 0, len(colNames))
			for _, c := range colNames {
				active := st == c
				tip := fmt.Sprintf("%s · %s", s.Name, c)
				if active {
					tip += " (dominant straggler)"
				}
				cells = append(cells, fleetHTMLHeatmapCell{
					Rank:   c,
					Active: active,
					Tip:    tip,
				})
			}
			rows = append(rows, fleetHTMLHeatmapRow{
				Arm:       arm,
				Tray:      s.Name,
				Straggler: st,
				Cells:     cells,
			})
		}
		return rows
	}

	var rows []fleetHTMLHeatmapRow
	if isAB {
		rows = append(makeRows("A", samplesA), makeRows("B", samplesB)...)
	} else {
		rows = makeRows("", samplesA)
	}

	// Summarize pinned vs random straggler pattern across trays.
	topRank := ""
	topCount := 0
	for _, c := range cols {
		if c.Rank == "(none)" {
			continue
		}
		if c.Total > topCount {
			topCount = c.Total
			topRank = c.Rank
		}
	}
	summary := "No dominant straggler detected across trays."
	summaryOK := true
	if topCount > 0 {
		share := float64(topCount) / float64(len(all)) * 100
		if topCount*2 > len(all) && len(all) >= 2 {
			summary = fmt.Sprintf("Pinned straggler pattern: %s dominates %d/%d trays (%.0f%%).", topRank, topCount, len(all), share)
			summaryOK = false
		} else {
			summary = fmt.Sprintf("Distributed straggler pattern: top rank %s appears on %d/%d trays (%.0f%%).", topRank, topCount, len(all), share)
			summaryOK = true
		}
	}

	return fleetHTMLHeatmap{
		HasRows:   true,
		IsAB:      isAB,
		Columns:   cols,
		Rows:      rows,
		Summary:   summary,
		SummaryOK: summaryOK,
	}
}

func naturalRankLess(a, b string) bool {
	ma := indexedRankRE.FindStringSubmatch(a)
	mb := indexedRankRE.FindStringSubmatch(b)
	if ma != nil && mb != nil && ma[1] == mb[1] {
		ia, ea := strconv.Atoi(ma[2])
		ib, eb := strconv.Atoi(mb[2])
		if ea == nil && eb == nil && ia != ib {
			return ia < ib
		}
	}
	return a < b
}

func buildFleetTrayRows(arm string, samples []advise.FleetSample) []fleetHTMLTrayRow {
	rows := make([]fleetHTMLTrayRow, 0, len(samples))
	for _, s := range samples {
		winMS := float64(s.WindowNanos) / 1e6
		meanComp := float64(s.MeanRankComputeNanos) / 1e6
		maxComp := float64(s.MaxRankComputeNanos) / 1e6
		meanWait := float64(s.MeanCollectiveWaitNanos) / 1e6
		maxWait := float64(s.MaxCollectiveWaitNanos) / 1e6
		p50 := float64(s.SkewP50Nanos) / 1e3
		p95 := float64(s.SkewP95Nanos) / 1e3
		p99 := float64(s.SkewP99Nanos) / 1e3
		p50Text, p95Text, p99Text := "-", "-", "-"
		if s.HasStepSkew {
			p50Text = formatFleetHTMLVal("us", p50)
			p95Text = formatFleetHTMLVal("us", p95)
			p99Text = formatFleetHTMLVal("us", p99)
		}
		straggler := s.Straggler
		if straggler == "" {
			straggler = "(none)"
		}
		gpuActiveText := "-"
		if s.HasGPUActive {
			gpuActiveText = formatFleetHTMLVal("%", s.GPUActivePct)
		}
		phaseText := "-"
		if s.HasPhaseSplit {
			phaseText = fmt.Sprintf("%.0f%% / %.0f%%", s.PrefillPct, s.DecodePct)
		}
		batchMText := "-"
		if s.BatchM != nil && s.BatchM.KnownSteps > 0 {
			batchMText = fmt.Sprintf("p50=%d p95=%d max=%d", s.BatchM.P50M, s.BatchM.P95M, s.BatchM.MaxM)
		}
		nvmlText := "-"
		if s.GPUTelemetry != nil {
			status := "ok"
			if s.GPUTelemetry.Throttled {
				status = "THROTTLED"
				if len(s.GPUTelemetry.ThrottleReasons) > 0 {
					status += " (" + strings.Join(s.GPUTelemetry.ThrottleReasons, ",") + ")"
				}
			}
			if s.GPUTelemetry.SMClockMaxMHz > 0 {
				nvmlText = fmt.Sprintf("%.0f MHz · %s", s.GPUTelemetry.SMClockMaxMHz, status)
			} else {
				nvmlText = status
			}
		} else if s.SMClockMHz > 0 {
			nvmlText = fmt.Sprintf("%.0f MHz", s.SMClockMHz)
		}
		rows = append(rows, fleetHTMLTrayRow{
			Arm:            arm,
			Name:           s.Name,
			Ranks:          s.Ranks,
			Collectives:    s.Collectives,
			Steps:          s.Steps,
			WindowMS:       winMS,
			WindowText:     formatFleetHTMLVal("ms", winMS),
			MeanComputeMS:  meanComp,
			MeanCompText:   formatFleetHTMLVal("ms", meanComp),
			MaxComputeMS:   maxComp,
			MaxCompText:    formatFleetHTMLVal("ms", maxComp),
			MeanWaitMS:     meanWait,
			MeanWaitText:   formatFleetHTMLVal("ms", meanWait),
			MaxWaitMS:      maxWait,
			MaxWaitText:    formatFleetHTMLVal("ms", maxWait),
			ExposedCommPct: s.ExposedCommPct,
			ExposedText:    formatFleetHTMLVal("%", s.ExposedCommPct),
			HasStepSkew:    s.HasStepSkew,
			SkewP50US:      p50,
			SkewP50Text:    p50Text,
			SkewP95US:      p95,
			SkewP95Text:    p95Text,
			SkewP99US:      p99,
			SkewP99Text:    p99Text,
			LaunchRate:     s.TotalLaunchRatePerSec,
			LaunchText:     formatFleetHTMLVal("/s", s.TotalLaunchRatePerSec),
			EagerRatio:     s.EagerKernelRatio,
			EagerText:      formatFleetHTMLVal("ratio", s.EagerKernelRatio),
			HasGPUActive:   s.HasGPUActive,
			GPUActivePct:   s.GPUActivePct,
			GPUActiveText:  gpuActiveText,
			PhaseSplitText: phaseText,
			BatchMText:     batchMText,
			NVMLText:       nvmlText,
			Straggler:      straggler,
		})
	}
	return rows
}

func fleetSampleMetricValue(s advise.FleetSample, key string) (float64, bool) {
	switch key {
	case "window_ms":
		return float64(s.WindowNanos) / 1e6, true
	case "mean_rank_compute_ms":
		return float64(s.MeanRankComputeNanos) / 1e6, true
	case "max_rank_compute_ms":
		return float64(s.MaxRankComputeNanos) / 1e6, true
	case "mean_coll_wait_ms":
		return float64(s.MeanCollectiveWaitNanos) / 1e6, s.Ranks != 1
	case "max_coll_wait_ms":
		return float64(s.MaxCollectiveWaitNanos) / 1e6, s.Ranks != 1
	case "exposed_comm_pct":
		return s.ExposedCommPct, s.Ranks != 1
	case "gpu_active_pct":
		return s.GPUActivePct, s.HasGPUActive
	case "prefill_pct":
		return s.PrefillPct, s.HasPhaseSplit
	case "decode_pct":
		return s.DecodePct, s.HasPhaseSplit
	case "skew_p50_us":
		return float64(s.SkewP50Nanos) / 1e3, s.HasStepSkew
	case "skew_p95_us":
		return float64(s.SkewP95Nanos) / 1e3, s.HasStepSkew
	case "skew_p99_us":
		return float64(s.SkewP99Nanos) / 1e3, s.HasStepSkew
	case "launch_rate_per_s":
		return s.TotalLaunchRatePerSec, true
	case "eager_kernel_ratio":
		return s.EagerKernelRatio, true
	default:
		return 0, false
	}
}

func verdictClass(v advise.FleetVerdict) string {
	switch v {
	case advise.FleetVerdictSignal:
		return "badge-signal"
	case advise.FleetVerdictNoise:
		return "badge-noise"
	default:
		return "badge-insuff"
	}
}

func formatFleetHTMLVal(unit string, v float64) string {
	switch unit {
	case "ms", "ratio":
		return fmt.Sprintf("%.3f", v)
	case "us", "%", "/s":
		return fmt.Sprintf("%.1f", v)
	default:
		return fmt.Sprintf("%.3f", v)
	}
}

func formatFleetHTMLDelta(unit string, v float64) string {
	switch unit {
	case "ms", "ratio":
		return fmt.Sprintf("%+.3f", v)
	case "us", "%", "/s":
		return fmt.Sprintf("%+.1f", v)
	default:
		return fmt.Sprintf("%+.3f", v)
	}
}

func fleetHTMLSortKey(has bool, v float64) string {
	if !has {
		return ""
	}
	return fmt.Sprintf("%.6f", v)
}

var fleetHTMLTemplate = template.Must(template.New("fleet").Funcs(template.FuncMap{
	"sub":     func(a, b float64) float64 { return round1(a - b) },
	"add":     func(a, b float64) float64 { return round1(a + b) },
	"sortKey": fleetHTMLSortKey,
	"lower":   strings.ToLower,
}).Parse(`<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{{.Title}}</title>
<style>
:root{
  --bg:#ffffff;--surface:#f9fafb;--surface-2:#f1f5f9;--border:#d1d5db;--border-soft:#e5e7eb;
  --text:#111827;--muted:#4b5563;--subtle:#6b7280;
  --arm-a:#2563eb;--arm-a-band:rgba(37,99,235,.16);--arm-a-stroke:rgba(37,99,235,.45);
  --arm-b:#ea580c;--arm-b-band:rgba(234,88,12,.16);--arm-b-stroke:rgba(234,88,12,.45);
  --sig-bg:#dcfce7;--sig-bd:#86efac;--sig-fg:#166534;
  --noise-bg:#f3f4f6;--noise-bd:#d1d5db;--noise-fg:#374151;
  --insuff-bg:#fef3c7;--insuff-bd:#fcd34d;--insuff-fg:#92400e;
  --heat-on:#dc2626;--heat-on-fg:#ffffff;--heat-off:#f3f4f6;
  --hover:#f3f4f6;--tooltip-bg:#111827;--tooltip-fg:#f9fafb;
}
@media (prefers-color-scheme:dark){
  :root:not([data-theme="light"]){
    --bg:#0b1120;--surface:#111827;--surface-2:#1e293b;--border:#334155;--border-soft:#1f2937;
    --text:#f1f5f9;--muted:#cbd5e1;--subtle:#94a3b8;
    --arm-a:#60a5fa;--arm-a-band:rgba(96,165,250,.22);--arm-a-stroke:rgba(96,165,250,.55);
    --arm-b:#fb923c;--arm-b-band:rgba(251,146,60,.22);--arm-b-stroke:rgba(251,146,60,.55);
    --sig-bg:rgba(22,163,74,.22);--sig-bd:#22c55e;--sig-fg:#86efac;
    --noise-bg:#1e293b;--noise-bd:#475569;--noise-fg:#cbd5e1;
    --insuff-bg:rgba(217,119,6,.22);--insuff-bd:#f59e0b;--insuff-fg:#fde68a;
    --heat-on:#ef4444;--heat-on-fg:#ffffff;--heat-off:#1e293b;
    --hover:#1e293b;--tooltip-bg:#020617;--tooltip-fg:#f8fafc;
  }
}
:root[data-theme="dark"]{
  --bg:#0b1120;--surface:#111827;--surface-2:#1e293b;--border:#334155;--border-soft:#1f2937;
  --text:#f1f5f9;--muted:#cbd5e1;--subtle:#94a3b8;
  --arm-a:#60a5fa;--arm-a-band:rgba(96,165,250,.22);--arm-a-stroke:rgba(96,165,250,.55);
  --arm-b:#fb923c;--arm-b-band:rgba(251,146,60,.22);--arm-b-stroke:rgba(251,146,60,.55);
  --sig-bg:rgba(22,163,74,.22);--sig-bd:#22c55e;--sig-fg:#86efac;
  --noise-bg:#1e293b;--noise-bd:#475569;--noise-fg:#cbd5e1;
  --insuff-bg:rgba(217,119,6,.22);--insuff-bd:#f59e0b;--insuff-fg:#fde68a;
  --heat-on:#ef4444;--heat-on-fg:#ffffff;--heat-off:#1e293b;
  --hover:#1e293b;--tooltip-bg:#020617;--tooltip-fg:#f8fafc;
}
*{box-sizing:border-box}
body{font:14px/1.5 system-ui,-apple-system,sans-serif;margin:0 auto;max-width:1440px;padding:1.5rem 1.25rem 3rem;color:var(--text);background:var(--bg)}
h1{font-size:1.5rem;margin:0 0 .35rem}
h2{font-size:1.15rem;margin:0 0 .75rem}
code{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.9em}
.banner{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:1rem 1.25rem;margin-bottom:1.5rem}
.banner-top{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:.75rem;margin-bottom:.75rem}
.pills{display:flex;flex-wrap:wrap;gap:.45rem;align-items:center}
.pill{display:inline-flex;align-items:center;gap:.35rem;padding:.24rem .62rem;border-radius:999px;font-size:12px;background:var(--bg);border:1px solid var(--border);color:var(--text)}
.pill strong{font-weight:600}
.pill-mode{background:var(--surface-2);font-weight:600}
.badge{display:inline-flex;align-items:center;padding:.18rem .55rem;border-radius:999px;font-size:11px;font-weight:700;letter-spacing:.02em;border:1px solid transparent}
.badge-signal{background:var(--sig-bg);border-color:var(--sig-bd);color:var(--sig-fg)}
.badge-noise{background:var(--noise-bg);border-color:var(--noise-bd);color:var(--noise-fg)}
.badge-insuff{background:var(--insuff-bg);border-color:var(--insuff-bd);color:var(--insuff-fg)}
.badge-hw-fail{background:rgba(220,38,38,.16);border-color:var(--heat-on);color:var(--heat-on)}
.arm-tag{display:inline-block;padding:.05rem .42rem;border-radius:4px;font-size:11px;font-weight:700;color:#fff}
.arm-a{background:var(--arm-a)}
.arm-b{background:var(--arm-b)}
.btn{font:12px system-ui,sans-serif;padding:.32rem .65rem;border:1px solid var(--border);border-radius:6px;background:var(--bg);color:var(--text);cursor:pointer}
.btn:hover{background:var(--surface-2)}
.section{margin:1.5rem 0}
.legend{display:flex;flex-wrap:wrap;gap:1rem;font-size:12px;color:var(--muted);margin-bottom:.75rem}
.legend-item{display:inline-flex;align-items:center;gap:.35rem}
.swatch{display:inline-block;width:11px;height:11px;border-radius:50%}
.swatch-band{display:inline-block;width:16px;height:10px;border-radius:2px;border:1px dashed var(--arm-a-stroke);background:var(--arm-a-band)}
.metrics-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(520px,1fr));gap:.9rem}
@media (max-width:600px){.metrics-grid{grid-template-columns:1fr}}
.card{background:var(--surface);border:1px solid var(--border);border-radius:8px;padding:.85rem 1rem}
.card-head{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:.5rem;margin-bottom:.35rem}
.card-title{font-weight:600;font-size:14px}
.card-unit{color:var(--subtle);font-weight:400;margin-left:.25rem}
.card-stats{display:flex;flex-wrap:wrap;gap:.75rem;font-size:12px;color:var(--muted);margin-bottom:.4rem}
.card-stats strong{color:var(--text)}
.strip-svg{display:block;width:100%;height:auto;overflow:visible}
.axis-line{stroke:var(--border);stroke-width:1}
.axis-tick{fill:var(--subtle);font-size:10px;font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
.lane-label{fill:var(--muted);font-size:11px;font-weight:700}
.band-a{fill:var(--arm-a-band);stroke:var(--arm-a-stroke);stroke-width:1;stroke-dasharray:3 2}
.band-b{fill:var(--arm-b-band);stroke:var(--arm-b-stroke);stroke-width:1;stroke-dasharray:3 2}
.med-a{stroke:var(--arm-a);stroke-width:2.5}
.med-b{stroke:var(--arm-b);stroke-width:2.5}
.delta-line{stroke:var(--subtle);stroke-width:1.5;stroke-dasharray:2 2}
.dot-a{fill:var(--arm-a);stroke:var(--bg);stroke-width:1.5;cursor:pointer}
.dot-b{fill:var(--arm-b);stroke:var(--bg);stroke-width:1.5;cursor:pointer}
.dot-a:hover,.dot-b:hover{r:6.5}
.empty-note{font-size:12px;color:var(--subtle);padding:.5rem 0;margin:0}
.table-wrap{overflow-x:auto;border:1px solid var(--border);border-radius:8px;background:var(--surface)}
table{border-collapse:collapse;width:100%;font-size:12.5px}
th,td{padding:.45rem .6rem;border-bottom:1px solid var(--border-soft);text-align:left;white-space:nowrap}
th{background:var(--surface-2);font-weight:600;color:var(--text);position:sticky;top:0}
th.num,td.num{text-align:right;font-variant-numeric:tabular-nums}
tbody tr:hover{background:var(--hover)}
th[data-sortable]{cursor:pointer;user-select:none}
th[data-sortable]:hover{text-decoration:underline}
th[data-sort-dir="asc"]::after{content:" ▲";font-size:10px;color:var(--subtle)}
th[data-sort-dir="desc"]::after{content:" ▼";font-size:10px;color:var(--subtle)}
.heat-cell{text-align:center;min-width:56px;background:var(--heat-off);color:var(--subtle);border-left:1px solid var(--border-soft)}
.heat-cell-on{background:var(--heat-on);color:var(--heat-on-fg);font-weight:700}
.heat-foot td{background:var(--surface-2);font-weight:600;border-top:2px solid var(--border)}
.heat-summary{margin:0 0 .65rem;font-size:13px;color:var(--muted)}
.fleet-tip{position:fixed;z-index:1000;pointer-events:none;display:none;max-width:360px;padding:.45rem .65rem;border-radius:6px;background:var(--tooltip-bg);color:var(--tooltip-fg);font-size:12px;box-shadow:0 6px 18px rgba(0,0,0,.25)}
.incomp-banner{margin:0 0 1.25rem;padding:.85rem 1rem;border:2px solid var(--heat-on);border-radius:8px;background:var(--insuff-bg);color:var(--text)}
.incomp-banner h2{margin:0 0 .5rem;font-size:15px;color:var(--heat-on)}
</style>
</head>
<body>
<header class="banner">
  <div class="banner-top">
    <div>
      <h1>cudaprof fleet dashboard</h1>
      <div class="pills">
        <span class="pill pill-mode">{{.ModeLabel}}</span>
        {{if .IsAB}}
        <span class="pill"><span class="arm-tag arm-a">A</span> <strong>{{.TrayCountA}}</strong> tray(s) vs <span class="arm-tag arm-b">B</span> <strong>{{.TrayCountB}}</strong> tray(s)</span>
        <span class="pill">Signal threshold <strong>&ge; {{printf "%.1f" .SignalRatio}}x noise</strong></span>
        {{else}}
        <span class="pill">Replicas <strong>{{.TrayCountA}}</strong> tray(s)</span>
        {{end}}
        <span class="pill">Align <strong>{{.Align}}</strong></span>
        {{if .WindowSpec}}<span class="pill">Window <code>{{.WindowSpec}}</code></span>{{end}}
        {{if .RankPattern}}<span class="pill">Rank filter <code>{{.RankPattern}}</code></span>{{end}}
      </div>
    </div>
    <button type="button" class="btn" id="theme-toggle">Toggle theme</button>
  </div>
  <div class="pills">
    {{if .IsAB}}
    <span class="badge badge-signal">SIGNAL: {{.SignalCount}}</span>
    <span class="badge badge-noise">NOISE: {{.NoiseCount}}</span>
    <span class="badge badge-insuff">INSUFFICIENT_REPLICAS: {{.InsuffCount}}</span>
    {{else}}
    <span class="pill">Measured metrics <strong>{{.MeasuredCount}}</strong></span>
    {{if gt .InsuffCount 0}}<span class="badge badge-insuff">INSUFFICIENT_REPLICAS (&lt;2 trays): {{.InsuffCount}}</span>{{end}}
    {{end}}
    {{if .HWBaseline}}
    <span class="badge {{.HWBaseline.VerdictCls}}">HW Baseline: {{.HWBaseline.Verdict}} ({{.HWBaseline.GPUCount}} GPU)</span>
    {{if .HWBaseline.CorrStatus}}<span class="badge {{.HWBaseline.CorrCls}}">{{.HWBaseline.CorrStatus}}</span>{{end}}
    {{end}}
  </div>
</header>
{{if .HWBaseline}}
<section class="section" id="hw-baseline">
  <h2>Hardware Baseline (<code>gpustraggler</code>)</h2>
  {{if .HWBaseline.CorrStatus}}
  <p class="heat-summary"><span class="badge {{.HWBaseline.CorrCls}}">{{.HWBaseline.CorrStatus}}</span> {{.HWBaseline.CorrDetail}}</p>
  {{end}}
  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>Device</th>
          <th>Model</th>
          <th class="num">Matmul (TFLOPS)</th>
          <th class="num">Copy (GB/s)</th>
          <th class="num">Stream (GB/s)</th>
          <th class="num">Power-Cap %</th>
          <th>Verdict</th>
          <th>Flags</th>
        </tr>
      </thead>
      <tbody>
        {{range .HWBaseline.GPUs}}
        <tr>
          <td><code>{{.Device}}</code></td>
          <td>{{.Model}}</td>
          <td class="num">{{.MatmulText}}</td>
          <td class="num">{{.CopyText}}</td>
          <td class="num">{{.StreamText}}</td>
          <td class="num">{{.PowerCapText}}</td>
          <td><span class="badge {{.VerdictCls}}">{{.Verdict}}</span></td>
          <td><code>{{.FlagsText}}</code></td>
        </tr>
        {{end}}
      </tbody>
    </table>
  </div>
</section>
{{end}}
{{if .Incomparable}}
<section class="incomp-banner" id="comparability-warning">
  <h2>INCOMPARABLE CAPTURES ({{len .ComparabilityIssues}} issue(s))</h2>
  <div class="table-wrap">
    <table>
      <thead><tr><th>Scope</th><th>Kind</th><th>Kernel</th><th>Expected</th><th>Observed</th><th>Detail</th></tr></thead>
      <tbody>
      {{range .ComparabilityIssues}}
        <tr><td>{{.Scope}}</td><td><code>{{.Kind}}</code></td><td><code>{{if .Kernel}}{{.Kernel}}{{else}}-{{end}}</code></td><td>{{.Expected}}</td><td>{{.Observed}}</td><td>{{.Detail}}</td></tr>
      {{end}}
      </tbody>
    </table>
  </div>
</section>
{{end}}

<section class="section" id="metric-strips">
  <h2>Per-Metric Strip Plots &amp; Noise-Floor Bands</h2>
  <div class="legend">
    {{if .IsAB}}
    <span class="legend-item"><i class="swatch" style="background:var(--arm-a)"></i>Config A trays &amp; median</span>
    <span class="legend-item"><i class="swatch" style="background:var(--arm-b)"></i>Config B trays &amp; median</span>
    <span class="legend-item"><i class="swatch-band"></i>Shaded noise-floor band (median &plusmn; noise floor)</span>
    {{else}}
    <span class="legend-item"><i class="swatch" style="background:var(--arm-a)"></i>Tray sample &amp; median tick</span>
    <span class="legend-item"><i class="swatch-band"></i>Shaded noise-floor band (median &plusmn; noise floor)</span>
    {{end}}
  </div>
  <div class="metrics-grid">
  {{range .Metrics}}
    <article class="card" data-metric="{{.Key}}">
      <div class="card-head">
        <div class="card-title">{{.Label}}<span class="card-unit">({{.Unit}})</span></div>
        {{if .IsAB}}
        <span class="badge {{.VerdictCls}}">{{.Verdict}}</span>
        {{end}}
      </div>
      {{if .IsAB}}
      <div class="card-stats">
        <span>A: <strong>{{.MedianA}}</strong> (n={{.CountA}})</span>
        <span>B: <strong>{{.MedianB}}</strong> (n={{.CountB}})</span>
        <span>&Delta;: <strong>{{.Delta}}</strong> ({{.DeltaPct}})</span>
        <span>Noise: <strong>{{.Pooled}}</strong></span>
        <span>Effect/Noise: <strong>{{.EffectSNR}}</strong></span>
      </div>
      {{else}}
      <div class="card-stats">
        <span>N: <strong>{{.CountA}}</strong></span>
        <span>Median: <strong>{{.MedianA}}</strong></span>
        <span>Mean: <strong>{{.MeanA}}</strong></span>
        <span>Range: <strong>{{.RangeA}}</strong></span>
        <span>Noise: <strong>{{.NoiseA}}</strong></span>
        <span>CV: <strong>{{.CVA}}</strong></span>
      </div>
      {{end}}
      {{if .HasData}}
      <svg class="strip-svg" viewBox="0 0 640 {{.SVGHeight}}" role="img" aria-label="{{.Label}} strip plot">
        {{if .IsAB}}
        <text class="lane-label" x="8" y="{{add .LaneAY 4}}">A</text>
        <text class="lane-label" x="8" y="{{add .LaneBY 4}}">B</text>
        <line class="axis-line" x1="{{.PlotLeft}}" y1="{{.LaneAY}}" x2="{{.PlotRight}}" y2="{{.LaneAY}}"/>
        <line class="axis-line" x1="{{.PlotLeft}}" y1="{{.LaneBY}}" x2="{{.PlotRight}}" y2="{{.LaneBY}}"/>
        {{if .BandA.HasBand}}
        <rect class="band-a" x="{{.BandA.X}}" y="{{sub .LaneAY 14}}" width="{{.BandA.Width}}" height="28" rx="3"><title>A noise band (median {{.BandA.MedText}} {{.Unit}})</title></rect>
        <line class="med-a" x1="{{.BandA.MedianX}}" y1="{{sub .LaneAY 17}}" x2="{{.BandA.MedianX}}" y2="{{add .LaneAY 17}}"><title>A median: {{.BandA.MedText}} {{.Unit}}</title></line>
        {{end}}
        {{if .BandB.HasBand}}
        <rect class="band-b" x="{{.BandB.X}}" y="{{sub .LaneBY 14}}" width="{{.BandB.Width}}" height="28" rx="3"><title>B noise band (median {{.BandB.MedText}} {{.Unit}})</title></rect>
        <line class="med-b" x1="{{.BandB.MedianX}}" y1="{{sub .LaneBY 17}}" x2="{{.BandB.MedianX}}" y2="{{add .LaneBY 17}}"><title>B median: {{.BandB.MedText}} {{.Unit}}</title></line>
        {{end}}
        {{if .HasDeltaLn}}
        <line class="delta-line" x1="{{.DeltaX1}}" y1="{{add .LaneAY 17}}" x2="{{.DeltaX2}}" y2="{{sub .LaneBY 17}}"/>
        {{end}}
        {{range .DotsA}}<circle class="dot-a" cx="{{.X}}" cy="{{.Y}}" r="4.8" data-tip="{{.Tip}}"><title>{{.Tip}}</title></circle>{{end}}
        {{range .DotsB}}<circle class="dot-b" cx="{{.X}}" cy="{{.Y}}" r="4.8" data-tip="{{.Tip}}"><title>{{.Tip}}</title></circle>{{end}}
        <line class="axis-line" x1="{{.PlotLeft}}" y1="102" x2="{{.PlotRight}}" y2="102"/>
        {{range $i, $t := .Ticks}}
        <text class="axis-tick" x="{{$t.X}}" y="116" text-anchor="{{if eq $i 0}}start{{else if eq $i 2}}end{{else}}middle{{end}}">{{$t.Label}}</text>
        {{end}}
        {{else}}
        <line class="axis-line" x1="{{.PlotLeft}}" y1="{{.LaneAY}}" x2="{{.PlotRight}}" y2="{{.LaneAY}}"/>
        {{if .BandA.HasBand}}
        <rect class="band-a" x="{{.BandA.X}}" y="{{sub .LaneAY 15}}" width="{{.BandA.Width}}" height="30" rx="3"><title>Noise band (median {{.BandA.MedText}} {{.Unit}})</title></rect>
        <line class="med-a" x1="{{.BandA.MedianX}}" y1="{{sub .LaneAY 18}}" x2="{{.BandA.MedianX}}" y2="{{add .LaneAY 18}}"><title>Median: {{.BandA.MedText}} {{.Unit}}</title></line>
        {{end}}
        {{range .DotsA}}<circle class="dot-a" cx="{{.X}}" cy="{{.Y}}" r="5" data-tip="{{.Tip}}"><title>{{.Tip}}</title></circle>{{end}}
        <line class="axis-line" x1="{{.PlotLeft}}" y1="62" x2="{{.PlotRight}}" y2="62"/>
        {{range $i, $t := .Ticks}}
        <text class="axis-tick" x="{{$t.X}}" y="76" text-anchor="{{if eq $i 0}}start{{else if eq $i 2}}end{{else}}middle{{end}}">{{$t.Label}}</text>
        {{end}}
        {{end}}
      </svg>
      {{else}}
      <p class="empty-note">No measured samples for this metric.</p>
      {{end}}
    </article>
  {{end}}
  </div>
</section>

{{if not .SingleProcess}}
<section class="section" id="straggler-heatmap">
  <h2>Straggler-Rank Heatmap</h2>
  {{if .Heatmap.HasRows}}
  <p class="heat-summary">{{.Heatmap.Summary}}</p>
  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          {{if .Heatmap.IsAB}}<th>Arm</th>{{end}}
          <th>Tray</th>
          {{range .Heatmap.Columns}}<th style="text-align:center">{{.Rank}}</th>{{end}}
        </tr>
      </thead>
      <tbody>
        {{range .Heatmap.Rows}}
        <tr>
          {{if $.Heatmap.IsAB}}<td><span class="arm-tag arm-{{lower .Arm}}">{{.Arm}}</span></td>{{end}}
          <td><code>{{.Tray}}</code></td>
          {{range .Cells}}
          <td class="heat-cell{{if .Active}} heat-cell-on{{end}}" title="{{.Tip}}">{{if .Active}}●{{else}}·{{end}}</td>
          {{end}}
        </tr>
        {{end}}
      </tbody>
      <tfoot>
        <tr class="heat-foot">
          {{if .Heatmap.IsAB}}<td></td>{{end}}
          <td>Share</td>
          {{range .Heatmap.Columns}}
          <td style="text-align:center">{{if $.Heatmap.IsAB}}A:{{.CountA}} ({{.ShareA}}) / B:{{.CountB}} ({{.ShareB}}){{else}}{{.CountA}} ({{.ShareA}}){{end}}</td>
          {{end}}
        </tr>
      </tfoot>
    </table>
  </div>
  {{else}}
  <p class="empty-note">No tray samples available.</p>
  {{end}}
</section>
{{end}}

<section class="section" id="tray-table">
  <h2>Per-Tray Summary</h2>
  <div class="table-wrap">
    <table id="fleet-trays-table">
      <thead>
        <tr>
          {{if .IsAB}}<th data-sortable data-type="str">Arm</th>{{end}}
          <th data-sortable data-type="str">Tray</th>
          <th class="num" data-sortable data-type="num">Ranks</th>
          {{if not .SingleProcess}}<th class="num" data-sortable data-type="num">Collectives</th>{{end}}
          <th class="num" data-sortable data-type="num">Steps</th>
          <th class="num" data-sortable data-type="num">Window (ms)</th>
          <th class="num" data-sortable data-type="num">{{if .SingleProcess}}Compute (ms){{else}}Mean Comp (ms){{end}}</th>
          {{if not .SingleProcess}}<th class="num" data-sortable data-type="num">Max Comp (ms)</th>
          <th class="num" data-sortable data-type="num">Mean Wait (ms)</th>
          <th class="num" data-sortable data-type="num">Max Wait (ms)</th>
          <th class="num" data-sortable data-type="num">Exposed Comm (%)</th>
          <th class="num" data-sortable data-type="num">Skew p50 (us)</th>
          <th class="num" data-sortable data-type="num">Skew p95 (us)</th>
          <th class="num" data-sortable data-type="num">Skew p99 (us)</th>{{else}}<th class="num" data-sortable data-type="num">GPU Active (%)</th>
          <th data-sortable data-type="str">Prefill / Decode</th>
          <th data-sortable data-type="str">Batch-M</th>
          <th data-sortable data-type="str">NVML</th>{{end}}
          <th class="num" data-sortable data-type="num">Launch (/s)</th>
          <th class="num" data-sortable data-type="num">Eager Ratio</th>
          {{if not .SingleProcess}}<th data-sortable data-type="str">Straggler</th>{{end}}
        </tr>
      </thead>
      <tbody>
        {{range .Trays}}
        <tr>
          {{if $.IsAB}}<td data-sort="{{.Arm}}"><span class="arm-tag arm-{{lower .Arm}}">{{.Arm}}</span></td>{{end}}
          <td data-sort="{{.Name}}"><code>{{.Name}}</code></td>
          <td class="num" data-sort="{{.Ranks}}">{{.Ranks}}</td>
          {{if not $.SingleProcess}}<td class="num" data-sort="{{.Collectives}}">{{.Collectives}}</td>{{end}}
          <td class="num" data-sort="{{.Steps}}">{{.Steps}}</td>
          <td class="num" data-sort="{{printf "%.6f" .WindowMS}}">{{.WindowText}}</td>
          <td class="num" data-sort="{{printf "%.6f" .MeanComputeMS}}">{{.MeanCompText}}</td>
          {{if not $.SingleProcess}}<td class="num" data-sort="{{printf "%.6f" .MaxComputeMS}}">{{.MaxCompText}}</td>
          <td class="num" data-sort="{{printf "%.6f" .MeanWaitMS}}">{{.MeanWaitText}}</td>
          <td class="num" data-sort="{{printf "%.6f" .MaxWaitMS}}">{{.MaxWaitText}}</td>
          <td class="num" data-sort="{{printf "%.6f" .ExposedCommPct}}">{{.ExposedText}}</td>
          <td class="num" data-sort="{{sortKey .HasStepSkew .SkewP50US}}">{{.SkewP50Text}}</td>
          <td class="num" data-sort="{{sortKey .HasStepSkew .SkewP95US}}">{{.SkewP95Text}}</td>
          <td class="num" data-sort="{{sortKey .HasStepSkew .SkewP99US}}">{{.SkewP99Text}}</td>{{else}}<td class="num" data-sort="{{sortKey .HasGPUActive .GPUActivePct}}">{{.GPUActiveText}}</td>
          <td data-sort="{{.PhaseSplitText}}">{{.PhaseSplitText}}</td>
          <td data-sort="{{.BatchMText}}"><code>{{.BatchMText}}</code></td>
          <td data-sort="{{.NVMLText}}">{{.NVMLText}}</td>{{end}}
          <td class="num" data-sort="{{printf "%.6f" .LaunchRate}}">{{.LaunchText}}</td>
          <td class="num" data-sort="{{printf "%.6f" .EagerRatio}}">{{.EagerText}}</td>
          {{if not $.SingleProcess}}<td data-sort="{{.Straggler}}"><code>{{.Straggler}}</code></td>{{end}}
        </tr>
        {{end}}
      </tbody>
    </table>
  </div>
</section>

<div class="fleet-tip" id="fleet-tip" role="tooltip"></div>
<script>
(function(){
  var root = document.documentElement;
  var btn = document.getElementById("theme-toggle");
  if (btn) {
    btn.addEventListener("click", function(){
      var cur = root.getAttribute("data-theme");
      if (!cur) {
        cur = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
      }
      root.setAttribute("data-theme", cur === "dark" ? "light" : "dark");
    });
  }

  var tip = document.getElementById("fleet-tip");
  if (tip) {
    document.addEventListener("mouseover", function(e){
      var t = e.target && e.target.getAttribute ? e.target.getAttribute("data-tip") : null;
      if (!t) return;
      tip.textContent = t;
      tip.style.display = "block";
    });
    document.addEventListener("mousemove", function(e){
      if (tip.style.display !== "block") return;
      tip.style.left = Math.min(window.innerWidth - 380, e.clientX + 12) + "px";
      tip.style.top = (e.clientY + 12) + "px";
    });
    document.addEventListener("mouseout", function(e){
      if (e.target && e.target.getAttribute && e.target.getAttribute("data-tip")) {
        tip.style.display = "none";
      }
    });
  }

  var tbl = document.getElementById("fleet-trays-table");
  if (tbl && tbl.tHead && tbl.tBodies.length) {
    var headers = tbl.tHead.rows[0].cells;
    for (var i = 0; i < headers.length; i++) {
      (function(idx, th){
        if (!th.hasAttribute("data-sortable")) return;
        th.addEventListener("click", function(){
          var dir = th.getAttribute("data-sort-dir") === "asc" ? "desc" : "asc";
          for (var j = 0; j < headers.length; j++) headers[j].removeAttribute("data-sort-dir");
          th.setAttribute("data-sort-dir", dir);
          var isNum = th.getAttribute("data-type") === "num";
          var tbody = tbl.tBodies[0];
          var rows = Array.prototype.slice.call(tbody.rows);
          rows.sort(function(a, b){
            var av = a.cells[idx].getAttribute("data-sort") || "";
            var bv = b.cells[idx].getAttribute("data-sort") || "";
            if (isNum) {
              var an = av === "" ? -Infinity : parseFloat(av);
              var bn = bv === "" ? -Infinity : parseFloat(bv);
              if (an !== bn) return dir === "asc" ? an - bn : bn - an;
              return 0;
            }
            return dir === "asc" ? av.localeCompare(bv) : bv.localeCompare(av);
          });
          for (var k = 0; k < rows.length; k++) tbody.appendChild(rows[k]);
        });
      })(i, headers[i]);
    }
  }
})();
</script>
</body>
</html>
`))
