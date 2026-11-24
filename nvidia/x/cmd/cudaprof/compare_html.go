package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"html/template"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

const (
	compareHTMLMaxKernelsPerSide = 6000
	compareHTMLMaxBarrierArcs    = 200
)

type compareHTMLPayload struct {
	SharedSpanNs int64                  `json:"shared_span_ns"`
	Base         compareHTMLTimeline    `json:"base"`
	Target       compareHTMLTimeline    `json:"target"`
	BarrierArcs  []compareHTMLBarrierArc `json:"barrier_arcs"`
}

type compareHTMLTimeline struct {
	Label       string                 `json:"label"`
	OriginNs    int64                  `json:"origin_ns"`
	SpanNs      int64                  `json:"span_ns"`
	KernelCount int                    `json:"kernel_count"`
	Downsampled bool                   `json:"downsampled,omitempty"`
	Lanes       []compareHTMLLane      `json:"lanes"`
	Barriers    []compareHTMLBarrier   `json:"barriers"`
}

type compareHTMLLane struct {
	Label  string               `json:"label"`
	Device uint32               `json:"device"`
	Stream uint32               `json:"stream"`
	Rank   string               `json:"rank,omitempty"`
	Events []compareHTMLEvent   `json:"events"`
}

type compareHTMLEvent struct {
	Name   string `json:"name"`
	Family string `json:"family"`
	Start  int64  `json:"start_ns"`
	End    int64  `json:"end_ns"`
	Scope  string `json:"scope,omitempty"`
}

type compareHTMLBarrier struct {
	Index      int    `json:"index"`
	Op         string `json:"op"`
	Kernel     string `json:"kernel"`
	StartNs    int64  `json:"start_ns"`
	MaxStartNs int64  `json:"max_start_ns"`
	EndNs      int64  `json:"end_ns"`
	SkewNs     int64  `json:"skew_ns"`
	Ranks      int    `json:"ranks"`
}

type compareHTMLBarrierArc struct {
	Index         int    `json:"index"`
	Op            string `json:"op"`
	BaseStartNs   int64  `json:"base_start_ns"`
	BaseEndNs     int64  `json:"base_end_ns"`
	BaseSkewNs    int64  `json:"base_skew_ns"`
	BaseRanks     int    `json:"base_ranks"`
	TargetStartNs int64  `json:"target_start_ns"`
	TargetEndNs   int64  `json:"target_end_ns"`
	TargetSkewNs  int64  `json:"target_skew_ns"`
	TargetRanks   int    `json:"target_ranks"`
	ShiftNs       int64  `json:"shift_ns"`
	SkewDeltaNs   int64  `json:"skew_delta_ns"`
	ShiftText     string `json:"shift_text"`
	SkewDeltaText string `json:"skew_delta_text"`
}

type compareHTMLOpRow struct {
	Op              string
	Presence        string
	BaseLaunches    int
	TargetLaunches  int
	DeltaLaunches   int
	BaseExclMS      float64
	TargetExclMS    float64
	DeltaExclMS     float64
	DeltaPctText    string
	BaseP50US       string
	TargetP50US     string
	DeltaClass      string
}

type compareHTMLFusionRow struct {
	Scope          string
	Anchor         string
	Status         string
	StatusClass    string
	Summary        string
	BaseLaunches   int
	TargetLaunches int
	DeltaLaunches  int
	BaseExclMS     float64
	TargetExclMS   float64
	DeltaExclMS    float64
	DeltaPctText   string
	DeltaClass     string
}

type compareHTMLData struct {
	Title                string
	BaseName             string
	TargetName           string
	BaseWindowText       string
	TargetWindowText     string
	ValidityText         string
	BaseBusyText         string
	TargetBusyText       string
	DeltaBusyText        string
	DeltaBusyPctText     string
	DeltaBusyClass       string
	BaseKernelText       string
	TargetKernelText     string
	DeltaKernelText      string
	DeltaKernelPctText   string
	DeltaKernelClass     string
	BaseLaunches         int
	TargetLaunches       int
	DeltaLaunches        int
	DeltaLaunchesText    string
	DeltaLaunchesPctText string
	DeltaLaunchesClass   string
	BarrierArcCount      int
	FusedCount           int
	SplitCount           int
	Fusions              []compareHTMLFusionRow
	BannerFusions        []compareHTMLFusionRow
	Ops                  []compareHTMLOpRow
	PayloadJSON          template.JS
}

func writeCompareHTMLFile(path string, baseCap, targetCap *cudaprof.Capture, c *Comparison, opts compareOptions) error {
	var buf bytes.Buffer
	if err := writeCompareHTML(&buf, baseCap, targetCap, c, opts); err != nil {
		return err
	}
	return os.WriteFile(path, buf.Bytes(), 0o666)
}

func writeCompareHTML(w io.Writer, baseCap, targetCap *cudaprof.Capture, c *Comparison, opts compareOptions) error {
	if c == nil || c.Base == nil || c.Target == nil {
		return errors.New("compare html: missing comparison data")
	}
	data, err := buildCompareHTMLData(baseCap, targetCap, c, opts)
	if err != nil {
		return err
	}
	return compareHTMLTemplate.Execute(w, data)
}

func buildCompareHTMLData(baseCap, targetCap *cudaprof.Capture, c *Comparison, opts compareOptions) (compareHTMLData, error) {
	baseLabel := filepath.Base(c.Base.Capture)
	if baseLabel == "" || baseLabel == "." {
		baseLabel = "base"
	}
	targetLabel := filepath.Base(c.Target.Capture)
	if targetLabel == "" || targetLabel == "." {
		targetLabel = "target"
	}

	// Ensure auto-ops fusion summaries are always available in the HTML workbench.
	autoFusions := c.AutoFusions
	if len(autoFusions) == 0 && baseCap != nil && targetCap != nil {
		autoOpts := opts
		autoOpts.autoOps = true
		autoOpts.htmlPath = ""
		if ac, err := compareCaptures(baseCap, targetCap, nil, nil, autoOpts); err == nil && ac != nil {
			autoFusions = ac.AutoFusions
		}
	}

	baseTL, err := buildCompareSideTimeline(baseCap, c.Base, baseLabel, opts)
	if err != nil {
		return compareHTMLData{}, fmt.Errorf("base timeline: %w", err)
	}
	targetTL, err := buildCompareSideTimeline(targetCap, c.Target, targetLabel, opts)
	if err != nil {
		return compareHTMLData{}, fmt.Errorf("target timeline: %w", err)
	}
	sharedSpan := max(baseTL.SpanNs, targetTL.SpanNs)
	if sharedSpan <= 0 {
		sharedSpan = 1
	}
	arcs := pairCompareBarrierArcs(baseTL.Barriers, targetTL.Barriers)

	payload := compareHTMLPayload{
		SharedSpanNs: sharedSpan,
		Base:         baseTL,
		Target:       targetTL,
		BarrierArcs:  arcs,
	}
	rawJSON, err := json.Marshal(payload)
	if err != nil {
		return compareHTMLData{}, fmt.Errorf("marshal compare timeline: %w", err)
	}

	deltaBusy := c.Target.BusyNanos - c.Base.BusyNanos
	deltaKernel := c.Target.KernelNanos - c.Base.KernelNanos
	deltaLaunches := c.Target.KernelCount - c.Base.KernelCount

	fusions := make([]compareHTMLFusionRow, 0, len(autoFusions))
	var bannerFusions []compareHTMLFusionRow
	fusedCount, splitCount := 0, 0
	for _, f := range autoFusions {
		row := compareHTMLFusionRow{
			Scope:          f.Scope,
			Anchor:         f.Anchor,
			Status:         f.Status,
			StatusClass:    fusionStatusClass(f.Status),
			Summary:        f.Summary,
			BaseLaunches:   f.BaseLaunches,
			TargetLaunches: f.TargetLaunches,
			DeltaLaunches:  f.DeltaLaunches,
			BaseExclMS:     float64(f.BaseExclusiveNanos) / 1e6,
			TargetExclMS:   float64(f.TargetExclusiveNanos) / 1e6,
			DeltaExclMS:    float64(f.DeltaExclusiveNanos) / 1e6,
			DeltaPctText:   formatSignedPct(f.DeltaExclusiveNanos, f.BaseExclusiveNanos),
			DeltaClass:     compareDeltaClass(f.DeltaExclusiveNanos),
		}
		fusions = append(fusions, row)
		switch f.Status {
		case autoStatusFused:
			fusedCount++
		case autoStatusSplit:
			splitCount++
		}
		if (f.Status == autoStatusFused || f.Status == autoStatusSplit || f.Status == autoStatusReplaced) && len(bannerFusions) < 6 {
			bannerFusions = append(bannerFusions, row)
		}
	}

	ops := make([]compareHTMLOpRow, 0, len(c.Ops))
	for _, op := range c.Ops {
		baseP50 := "-"
		if op.BaseMedianNanos > 0 {
			baseP50 = fmt.Sprintf("%.1f", float64(op.BaseMedianNanos)/1e3)
		}
		targetP50 := "-"
		if op.TargetMedianNanos > 0 {
			targetP50 = fmt.Sprintf("%.1f", float64(op.TargetMedianNanos)/1e3)
		}
		ops = append(ops, compareHTMLOpRow{
			Op:             op.Op,
			Presence:       op.Presence,
			BaseLaunches:   op.BaseLaunches,
			TargetLaunches: op.TargetLaunches,
			DeltaLaunches:  op.TargetLaunches - op.BaseLaunches,
			BaseExclMS:     float64(op.BaseExclusiveNanos) / 1e6,
			TargetExclMS:   float64(op.TargetExclusiveNanos) / 1e6,
			DeltaExclMS:    float64(op.DeltaExclusiveNanos) / 1e6,
			DeltaPctText:   formatSignedPct(op.DeltaExclusiveNanos, op.BaseExclusiveNanos),
			BaseP50US:      baseP50,
			TargetP50US:    targetP50,
			DeltaClass:     compareDeltaClass(op.DeltaExclusiveNanos),
		})
	}

	validityText := c.Validity.LivenessControls.Status
	if validityText == "" {
		validityText = "ok"
	}
	if c.Validity.Contention.Status != "" {
		validityText += " · " + c.Validity.Contention.Status
	}

	return compareHTMLData{
		Title:                fmt.Sprintf("cudaprof compare: %s vs %s", baseLabel, targetLabel),
		BaseName:             baseLabel,
		TargetName:           targetLabel,
		BaseWindowText:       formatCompareHTMLMS(c.Base.WindowNanos),
		TargetWindowText:     formatCompareHTMLMS(c.Target.WindowNanos),
		ValidityText:         validityText,
		BaseBusyText:         formatCompareHTMLMS(c.Base.BusyNanos),
		TargetBusyText:       formatCompareHTMLMS(c.Target.BusyNanos),
		DeltaBusyText:        formatCompareHTMLDeltaMS(deltaBusy),
		DeltaBusyPctText:     formatSignedPct(deltaBusy, c.Base.BusyNanos),
		DeltaBusyClass:       compareDeltaClass(deltaBusy),
		BaseKernelText:       formatCompareHTMLMS(c.Base.KernelNanos),
		TargetKernelText:     formatCompareHTMLMS(c.Target.KernelNanos),
		DeltaKernelText:      formatCompareHTMLDeltaMS(deltaKernel),
		DeltaKernelPctText:   formatSignedPct(deltaKernel, c.Base.KernelNanos),
		DeltaKernelClass:     compareDeltaClass(deltaKernel),
		BaseLaunches:         c.Base.KernelCount,
		TargetLaunches:       c.Target.KernelCount,
		DeltaLaunches:        deltaLaunches,
		DeltaLaunchesText:    fmt.Sprintf("%+d", deltaLaunches),
		DeltaLaunchesPctText: formatSignedPct(int64(deltaLaunches), int64(c.Base.KernelCount)),
		DeltaLaunchesClass:   compareDeltaClass(int64(deltaLaunches)),
		BarrierArcCount:      len(arcs),
		FusedCount:           fusedCount,
		SplitCount:           splitCount,
		Fusions:              fusions,
		BannerFusions:        bannerFusions,
		Ops:                  ops,
		// json.Marshal escapes <, >, &, U+2028, and U+2029, so embedding as
		// template.JS inside <script type="application/json"> emits valid raw
		// JSON without double-quoting and cannot break out of the script tag.
		PayloadJSON: template.JS(rawJSON),
	}, nil
}

func buildCompareSideTimeline(cap *cudaprof.Capture, side *CompareSide, label string, opts compareOptions) (compareHTMLTimeline, error) {
	out := compareHTMLTimeline{
		Label:    label,
		Lanes:    []compareHTMLLane{},
		Barriers: []compareHTMLBarrier{},
	}
	if cap == nil || side == nil {
		return out, nil
	}
	journals, err := timeline.Journals(cap)
	if err != nil {
		return out, fmt.Errorf("read journals: %w", err)
	}
	if len(journals) == 0 {
		return out, nil
	}
	maxRecs, maxBytes := decodeLimits(cap, opts.maxRecords, opts.journalBytes)
	records, err := timeline.Decode(journals, maxRecs, maxBytes)
	if err != nil {
		return out, fmt.Errorf("decode journals: %w", err)
	}

	winStart := side.StartTimestamp
	winStop := side.StopTimestamp

	var originMap *timeline.GraphOriginMap
	for _, a := range records.Activities {
		if a.GraphID != 0 {
			originMap = timeline.BuildGraphOriginMapFromRecords(records)
			break
		}
	}

	type laneKey struct {
		journal string
		device  uint32
		stream  uint32
	}
	laneMap := make(map[laneKey][]compareHTMLEvent)
	type collObs struct {
		op     string
		kernel string
		start  int64
		end    int64
		rankID string
	}
	var colls []collObs

	type replayKey struct {
		journal string
		graphID uint32
		corr    uint32
	}
	replayIndex := make(map[replayKey]int)

	var minStart, maxEnd int64
	hasBounds := false
	totalKernels := 0

	for _, a := range records.Activities {
		if a.End <= a.Start {
			continue
		}
		if winStop > winStart && (a.End <= winStart || a.Start >= winStop) {
			continue
		}
		sub := strings.ToLower(a.Subtype)
		if sub != "" && sub != "kernel" && sub != "memcpy" && sub != "memset" {
			continue
		}
		if !hasBounds {
			minStart, maxEnd, hasBounds = a.Start, a.End, true
		} else {
			if a.Start < minStart {
				minStart = a.Start
			}
			if a.End > maxEnd {
				maxEnd = a.End
			}
		}
		scope := ""
		if a.GraphID != 0 && originMap != nil && (sub == "" || sub == "kernel") {
			rk := replayKey{journal: a.Journal, graphID: a.GraphID, corr: a.Correlation}
			nidx := replayIndex[rk]
			replayIndex[rk] = nidx + 1
			if stack, _, src := originMap.AttributeActivity(a, nidx); len(stack) > 0 && src != timeline.KernelAttributionUnattributed {
				scope = stack[len(stack)-1]
			}
		}

		fam := classifyOverviewKernelFamily(a.Subtype, a.Name)
		lk := laneKey{journal: a.Journal, device: a.Device, stream: a.Stream}
		laneMap[lk] = append(laneMap[lk], compareHTMLEvent{
			Name:   a.Name,
			Family: fam,
			Start:  a.Start,
			End:    a.End,
			Scope:  scope,
		})
		totalKernels++

		if (sub == "" || sub == "kernel") && isCollectiveKernelName(strings.ToLower(a.Name)) {
			rankID := fmt.Sprintf("%s:dev%d", a.Journal, a.Device)
			colls = append(colls, collObs{
				op:     collectiveOpShortName(a.Name),
				kernel: a.Name,
				start:  a.Start,
				end:    a.End,
				rankID: rankID,
			})
		}
	}

	if !hasBounds {
		return out, nil
	}
	origin := winStart
	if origin <= 0 || origin > minStart {
		origin = minStart
	}
	span := maxEnd - origin
	if winStop > origin && winStop-origin > span {
		span = winStop - origin
	}
	if span <= 0 {
		span = 1
	}
	out.OriginNs = origin
	out.SpanNs = span
	out.KernelCount = totalKernels

	keys := make([]laneKey, 0, len(laneMap))
	for k := range laneMap {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool {
		if keys[i].device != keys[j].device {
			return keys[i].device < keys[j].device
		}
		if keys[i].journal != keys[j].journal {
			return keys[i].journal < keys[j].journal
		}
		return keys[i].stream < keys[j].stream
	})

	multiJournal := false
	seenJ := make(map[string]bool)
	for _, k := range keys {
		seenJ[k.journal] = true
	}
	if len(seenJ) > 1 {
		multiJournal = true
	}

	perLaneCap := compareHTMLMaxKernelsPerSide
	if len(keys) > 0 {
		perLaneCap = max(1, compareHTMLMaxKernelsPerSide/len(keys))
	}

	for _, k := range keys {
		evs := laneMap[k]
		sort.Slice(evs, func(i, j int) bool {
			if evs[i].Start != evs[j].Start {
				return evs[i].Start < evs[j].Start
			}
			return evs[i].End < evs[j].End
		})
		for i := range evs {
			evs[i].Start = max(0, evs[i].Start-origin)
			evs[i].End = max(evs[i].Start+1, evs[i].End-origin)
		}
		if len(evs) > perLaneCap {
			out.Downsampled = true
			evs = evs[:perLaneCap]
		}
		laneLabel := fmt.Sprintf("GPU %d · s%d", k.device, k.stream)
		if multiJournal && k.journal != "" {
			laneLabel = fmt.Sprintf("%s · GPU %d · s%d", k.journal, k.device, k.stream)
		}
		out.Lanes = append(out.Lanes, compareHTMLLane{
			Label:  laneLabel,
			Device: k.device,
			Stream: k.stream,
			Rank:   k.journal,
			Events: evs,
		})
	}

	// Group collective launches into cross-rank barriers (or single-rank barriers).
	sort.Slice(colls, func(i, j int) bool {
		if colls[i].start != colls[j].start {
			return colls[i].start < colls[j].start
		}
		return colls[i].end < colls[j].end
	})
	for _, c := range colls {
		relStart := max(0, c.start-origin)
		relEnd := max(relStart+1, c.end-origin)
		merged := false
		if n := len(out.Barriers); n > 0 {
			last := &out.Barriers[n-1]
			if last.Op == c.op && (relStart <= last.EndNs || relStart-last.StartNs <= skewBarrierWindowNanos) {
				if relStart > last.MaxStartNs {
					last.MaxStartNs = relStart
				}
				if relEnd > last.EndNs {
					last.EndNs = relEnd
				}
				last.SkewNs = last.MaxStartNs - last.StartNs
				last.Ranks++
				merged = true
			}
		}
		if !merged {
			out.Barriers = append(out.Barriers, compareHTMLBarrier{
				Index:      len(out.Barriers),
				Op:         c.op,
				Kernel:     c.kernel,
				StartNs:    relStart,
				MaxStartNs: relStart,
				EndNs:      relEnd,
				SkewNs:     0,
				Ranks:      1,
			})
		}
	}
	if len(out.Barriers) > compareHTMLMaxBarrierArcs {
		out.Barriers = out.Barriers[:compareHTMLMaxBarrierArcs]
	}
	return out, nil
}

func pairCompareBarrierArcs(baseBarriers, targetBarriers []compareHTMLBarrier) []compareHTMLBarrierArc {
	n := min(len(baseBarriers), len(targetBarriers))
	if n == 0 {
		return []compareHTMLBarrierArc{}
	}
	if n > compareHTMLMaxBarrierArcs {
		n = compareHTMLMaxBarrierArcs
	}
	arcs := make([]compareHTMLBarrierArc, 0, n)
	for i := 0; i < n; i++ {
		b := baseBarriers[i]
		t := targetBarriers[i]
		shift := t.StartNs - b.StartNs
		skewDelta := t.SkewNs - b.SkewNs
		op := b.Op
		if op == "" {
			op = t.Op
		}
		arcs = append(arcs, compareHTMLBarrierArc{
			Index:         i,
			Op:            op,
			BaseStartNs:   b.StartNs,
			BaseEndNs:     b.EndNs,
			BaseSkewNs:    b.SkewNs,
			BaseRanks:     b.Ranks,
			TargetStartNs: t.StartNs,
			TargetEndNs:   t.EndNs,
			TargetSkewNs:  t.SkewNs,
			TargetRanks:   t.Ranks,
			ShiftNs:       shift,
			SkewDeltaNs:   skewDelta,
			ShiftText:     formatSignedDurationNs(shift),
			SkewDeltaText: formatSignedDurationNs(skewDelta),
		})
	}
	return arcs
}

func formatCompareHTMLMS(ns int64) string {
	return fmt.Sprintf("%.3f ms", float64(ns)/1e6)
}

func formatCompareHTMLDeltaMS(ns int64) string {
	return fmt.Sprintf("%+.3f ms", float64(ns)/1e6)
}

func formatSignedDurationNs(ns int64) string {
	sign := "+"
	abs := ns
	if ns < 0 {
		sign = "-"
		abs = -ns
	}
	if abs < 1_000 {
		return fmt.Sprintf("%s%d ns", sign, abs)
	}
	if abs < 1_000_000 {
		return fmt.Sprintf("%s%.1f us", sign, float64(abs)/1e3)
	}
	return fmt.Sprintf("%s%.3f ms", sign, float64(abs)/1e6)
}

func formatSignedPct(delta, base int64) string {
	if base == 0 {
		return "-"
	}
	pct := 100.0 * float64(delta) / float64(base)
	if math.IsNaN(pct) || math.IsInf(pct, 0) {
		return "-"
	}
	return fmt.Sprintf("%+.1f%%", pct)
}

func compareDeltaClass(delta int64) string {
	switch {
	case delta < 0:
		return "delta-good"
	case delta > 0:
		return "delta-bad"
	default:
		return "delta-flat"
	}
}

func fusionStatusClass(status string) string {
	switch status {
	case autoStatusFused:
		return "badge-fused"
	case autoStatusSplit:
		return "badge-split"
	case autoStatusReplaced:
		return "badge-replaced"
	default:
		return "badge-flat"
	}
}

var compareHTMLTemplate = template.Must(template.New("compare").Parse(`<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{{.Title}}</title>
<style>
:root{
  --bg:#ffffff;--surface:#f9fafb;--surface-2:#f1f5f9;--border:#d1d5db;--border-soft:#e5e7eb;
  --text:#111827;--muted:#4b5563;--subtle:#6b7280;
  --good-bg:#dcfce7;--good-bd:#86efac;--good-fg:#166534;
  --bad-bg:#fee2e2;--bad-bd:#fca5a5;--bad-fg:#991b1b;
  --flat-bg:#f3f4f6;--flat-bd:#d1d5db;--flat-fg:#374151;
  --warn-bg:#fef3c7;--warn-bd:#fcd34d;--warn-fg:#92400e;
  --accent:#2563eb;--cursor:#ef4444;
  --arc-good:#16a34a;--arc-bad:#ea580c;--arc-flat:#64748b;
  --canvas-bg:#ffffff;--lane-alt:#f8fafc;--hover:#f3f4f6;
}
@media (prefers-color-scheme:dark){
  :root:not([data-theme="light"]){
    --bg:#0b1120;--surface:#111827;--surface-2:#1e293b;--border:#334155;--border-soft:#1f2937;
    --text:#f1f5f9;--muted:#cbd5e1;--subtle:#94a3b8;
    --good-bg:rgba(22,163,74,.22);--good-bd:#22c55e;--good-fg:#86efac;
    --bad-bg:rgba(220,38,38,.22);--bad-bd:#ef4444;--bad-fg:#fca5a5;
    --flat-bg:#1e293b;--flat-bd:#475569;--flat-fg:#cbd5e1;
    --warn-bg:rgba(217,119,6,.22);--warn-bd:#f59e0b;--warn-fg:#fde68a;
    --accent:#60a5fa;--cursor:#f87171;
    --arc-good:#4ade80;--arc-bad:#fb923c;--arc-flat:#94a3b8;
    --canvas-bg:#0f172a;--lane-alt:#111c33;--hover:#1e293b;
  }
}
:root[data-theme="dark"]{
  --bg:#0b1120;--surface:#111827;--surface-2:#1e293b;--border:#334155;--border-soft:#1f2937;
  --text:#f1f5f9;--muted:#cbd5e1;--subtle:#94a3b8;
  --good-bg:rgba(22,163,74,.22);--good-bd:#22c55e;--good-fg:#86efac;
  --bad-bg:rgba(220,38,38,.22);--bad-bd:#ef4444;--bad-fg:#fca5a5;
  --flat-bg:#1e293b;--flat-bd:#475569;--flat-fg:#cbd5e1;
  --warn-bg:rgba(217,119,6,.22);--warn-bd:#f59e0b;--warn-fg:#fde68a;
  --accent:#60a5fa;--cursor:#f87171;
  --arc-good:#4ade80;--arc-bad:#fb923c;--arc-flat:#94a3b8;
  --canvas-bg:#0f172a;--lane-alt:#111c33;--hover:#1e293b;
}
*{box-sizing:border-box}
body{font:14px/1.5 system-ui,-apple-system,sans-serif;margin:0 auto;max-width:1480px;padding:1.25rem 1.25rem 3rem;color:var(--text);background:var(--bg)}
h1{font-size:1.4rem;margin:0}
h2{font-size:1.1rem;margin:0 0 .65rem}
code{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.88em}
.banner{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:1rem 1.2rem;margin-bottom:1.25rem}
.banner-top{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:.75rem;margin-bottom:.8rem}
.kpi-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:.75rem;margin-bottom:.85rem}
.kpi{background:var(--bg);border:1px solid var(--border);border-radius:8px;padding:.7rem .85rem}
.kpi-label{font-size:11px;text-transform:uppercase;letter-spacing:.04em;color:var(--subtle);margin-bottom:.2rem}
.kpi-val{font-size:1.15rem;font-weight:700}
.kpi-sub{font-size:12px;color:var(--muted)}
.delta-good{color:var(--good-fg)}
.delta-bad{color:var(--bad-fg)}
.delta-flat{color:var(--muted)}
.fusion-strip{display:flex;flex-wrap:wrap;gap:.5rem;margin-top:.5rem}
.fusion-chip{display:inline-flex;align-items:center;gap:.4rem;padding:.3rem .6rem;border-radius:8px;font-size:12px;background:var(--bg);border:1px solid var(--border)}
.badge{display:inline-flex;align-items:center;padding:.12rem .48rem;border-radius:999px;font-size:11px;font-weight:700;border:1px solid transparent}
.badge-fused{background:var(--good-bg);border-color:var(--good-bd);color:var(--good-fg)}
.badge-split{background:var(--bad-bg);border-color:var(--bad-bd);color:var(--bad-fg)}
.badge-replaced{background:var(--warn-bg);border-color:var(--warn-bd);color:var(--warn-fg)}
.badge-flat{background:var(--flat-bg);border-color:var(--flat-bd);color:var(--flat-fg)}
.btn{font:12px system-ui,sans-serif;padding:.3rem .62rem;border:1px solid var(--border);border-radius:6px;background:var(--bg);color:var(--text);cursor:pointer}
.btn:hover{background:var(--surface-2)}
.btn.active{border-color:var(--accent);color:var(--accent)}
.section{margin:1.35rem 0}
.tl-controls{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:.6rem;margin-bottom:.5rem}
.tl-btns{display:flex;flex-wrap:wrap;gap:.4rem;align-items:center}
.cursor-readout{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px;color:var(--muted)}
.dual-wrap{position:relative;background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:.65rem;overflow:hidden}
.pane-hdr{display:flex;justify-content:space-between;align-items:center;font-size:12px;font-weight:600;color:var(--muted);padding:.15rem .25rem .3rem}
.tl-canvas{display:block;width:100%;background:var(--canvas-bg);border:1px solid var(--border-soft);border-radius:6px;cursor:grab}
.tl-canvas:active{cursor:grabbing}
.arc-band{display:block;width:100%;height:56px;overflow:visible}
.legend{display:flex;flex-wrap:wrap;gap:.8rem;font-size:12px;color:var(--muted);margin-top:.55rem}
.legend-item{display:inline-flex;align-items:center;gap:.32rem}
.swatch{display:inline-block;width:10px;height:10px;border-radius:2px}
.table-wrap{overflow-x:auto;border:1px solid var(--border);border-radius:8px;background:var(--surface)}
table{width:100%;border-collapse:collapse;font-size:13px}
th,td{padding:.48rem .65rem;border-bottom:1px solid var(--border-soft);text-align:left;white-space:nowrap}
th{background:var(--surface-2);font-weight:600;color:var(--muted);user-select:none}
th[data-sortable]{cursor:pointer}
th[data-sortable]:hover{color:var(--text)}
tr:hover td{background:var(--hover)}
.num{text-align:right;font-variant-numeric:tabular-nums}
.filter-row{display:flex;align-items:center;gap:.5rem;margin-bottom:.5rem}
.filter-input{font:13px system-ui,sans-serif;padding:.32rem .6rem;border:1px solid var(--border);border-radius:6px;background:var(--bg);color:var(--text);min-width:260px}
</style>
</head>
<body>
<header class="banner" id="exec-banner">
  <div class="banner-top">
    <div>
      <h1>A vs B Comparison Workbench</h1>
      <div class="kpi-sub">Base: <code>{{.BaseName}}</code> ({{.BaseWindowText}}) &nbsp;vs&nbsp; Target: <code>{{.TargetName}}</code> ({{.TargetWindowText}}) &nbsp;·&nbsp; Validity: <strong>{{.ValidityText}}</strong></div>
    </div>
    <button type="button" class="btn" id="theme-toggle">Toggle Dark / Light</button>
  </div>
  <div class="kpi-grid">
    <div class="kpi">
      <div class="kpi-label">Total GPU Busy Time Delta</div>
      <div class="kpi-val {{.DeltaBusyClass}}">{{.DeltaBusyText}} ({{.DeltaBusyPctText}})</div>
      <div class="kpi-sub">{{.BaseBusyText}} &rarr; {{.TargetBusyText}}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Kernel Exclusive Time Delta</div>
      <div class="kpi-val {{.DeltaKernelClass}}">{{.DeltaKernelText}} ({{.DeltaKernelPctText}})</div>
      <div class="kpi-sub">{{.BaseKernelText}} &rarr; {{.TargetKernelText}}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Kernel Launch Count Delta</div>
      <div class="kpi-val {{.DeltaLaunchesClass}}">{{.DeltaLaunchesText}} ({{.DeltaLaunchesPctText}})</div>
      <div class="kpi-sub">{{.BaseLaunches}} &rarr; {{.TargetLaunches}} launches</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Auto-Ops &amp; Barrier Alignment</div>
      <div class="kpi-val">{{.FusedCount}} fused · {{.SplitCount}} split</div>
      <div class="kpi-sub">{{.BarrierArcCount}} collective barrier arcs paired</div>
    </div>
  </div>
  {{if .BannerFusions}}
  <div class="fusion-strip" id="auto-fusion-summary">
    {{range .BannerFusions}}
    <span class="fusion-chip">
      <span class="badge {{.StatusClass}}">{{.Status}}</span>
      <code>{{.Scope}}</code>: <code>{{.Summary}}</code>
      <strong class="{{.DeltaClass}}">{{printf "%+.3f ms" .DeltaExclMS}}</strong>
    </span>
    {{end}}
  </div>
  {{end}}
</header>

<section class="section" id="dual-timeline-section">
  <div class="tl-controls">
    <h2>Synchronized Dual-Timeline Workbench</h2>
    <div class="tl-btns">
      <button type="button" class="btn" id="btn-zoom-in">Zoom +</button>
      <button type="button" class="btn" id="btn-zoom-out">Zoom -</button>
      <button type="button" class="btn" id="btn-zoom-reset">Reset View</button>
      <button type="button" class="btn active" id="btn-toggle-arcs">Barrier Arcs ({{.BarrierArcCount}})</button>
      <span class="cursor-readout" id="cursor-readout">Hover or drag to pan · scroll to zoom</span>
    </div>
  </div>
  <div class="dual-wrap" id="dual-wrap">
    <div class="pane-hdr"><span>BASE (Top): <code>{{.BaseName}}</code></span><span id="base-hover"></span></div>
    <canvas class="tl-canvas" id="canvas-base" height="140"></canvas>
    <svg class="arc-band" id="barrier-arcs-svg" role="img" aria-label="Cross-rank collective barrier alignment arcs"></svg>
    <div class="pane-hdr"><span>TARGET (Bottom): <code>{{.TargetName}}</code></span><span id="target-hover"></span></div>
    <canvas class="tl-canvas" id="canvas-target" height="140"></canvas>
    <div class="legend">
      <span class="legend-item"><span class="swatch" style="background:#3b82f6"></span>GEMM</span>
      <span class="legend-item"><span class="swatch" style="background:#8b5cf6"></span>Attention</span>
      <span class="legend-item"><span class="swatch" style="background:#10b981"></span>Norm</span>
      <span class="legend-item"><span class="swatch" style="background:#f59e0b"></span>Elementwise</span>
      <span class="legend-item"><span class="swatch" style="background:#ef4444"></span>Collective / Comm</span>
      <span class="legend-item"><span class="swatch" style="background:#06b6d4"></span>Memory</span>
      <span class="legend-item"><span class="swatch" style="background:#64748b"></span>Other</span>
    </div>
  </div>
</section>

{{if .Fusions}}
<section class="section" id="scope-fusions-section">
  <h2>Per-Scope Fusion Delta Table</h2>
  <div class="table-wrap">
    <table id="fusion-table">
      <thead>
        <tr>
          <th data-sortable data-type="str">Scope</th>
          <th data-sortable data-type="str">Anchor</th>
          <th data-sortable data-type="str">Status</th>
          <th data-sortable data-type="str">Composition</th>
          <th class="num" data-sortable data-type="num">Base Launches</th>
          <th class="num" data-sortable data-type="num">Target Launches</th>
          <th class="num" data-sortable data-type="num">&Delta; Launches</th>
          <th class="num" data-sortable data-type="num">Base (ms)</th>
          <th class="num" data-sortable data-type="num">Target (ms)</th>
          <th class="num" data-sortable data-type="num">&Delta; (ms)</th>
          <th class="num" data-sortable data-type="num">&Delta; %</th>
        </tr>
      </thead>
      <tbody>
        {{range .Fusions}}
        <tr>
          <td data-sort="{{.Scope}}"><code>{{.Scope}}</code></td>
          <td data-sort="{{.Anchor}}">{{.Anchor}}</td>
          <td data-sort="{{.Status}}"><span class="badge {{.StatusClass}}">{{.Status}}</span></td>
          <td data-sort="{{.Summary}}"><code>{{.Summary}}</code></td>
          <td class="num" data-sort="{{.BaseLaunches}}">{{.BaseLaunches}}</td>
          <td class="num" data-sort="{{.TargetLaunches}}">{{.TargetLaunches}}</td>
          <td class="num" data-sort="{{.DeltaLaunches}}">{{printf "%+d" .DeltaLaunches}}</td>
          <td class="num" data-sort="{{printf "%.6f" .BaseExclMS}}">{{printf "%.3f" .BaseExclMS}}</td>
          <td class="num" data-sort="{{printf "%.6f" .TargetExclMS}}">{{printf "%.3f" .TargetExclMS}}</td>
          <td class="num {{.DeltaClass}}" data-sort="{{printf "%.6f" .DeltaExclMS}}">{{printf "%+.3f" .DeltaExclMS}}</td>
          <td class="num {{.DeltaClass}}" data-sort="{{printf "%.6f" .DeltaExclMS}}">{{.DeltaPctText}}</td>
        </tr>
        {{end}}
      </tbody>
    </table>
  </div>
</section>
{{end}}

<section class="section" id="kernel-deltas-section">
  <h2>Per-Kernel / Op Delta Table</h2>
  <div class="filter-row">
    <input type="search" id="op-filter" class="filter-input" placeholder="Filter kernels / ops...">
  </div>
  <div class="table-wrap">
    <table id="ops-table">
      <thead>
        <tr>
          <th data-sortable data-type="str">Op / Kernel</th>
          <th data-sortable data-type="str">Presence</th>
          <th class="num" data-sortable data-type="num">Base Launches</th>
          <th class="num" data-sortable data-type="num">Target Launches</th>
          <th class="num" data-sortable data-type="num">&Delta; Launches</th>
          <th class="num" data-sortable data-type="num">Base Excl (ms)</th>
          <th class="num" data-sortable data-type="num">Target Excl (ms)</th>
          <th class="num" data-sortable data-type="num">&Delta; Excl (ms)</th>
          <th class="num" data-sortable data-type="num">&Delta; %</th>
          <th class="num" data-sortable data-type="num">Base p50 (us)</th>
          <th class="num" data-sortable data-type="num">Target p50 (us)</th>
        </tr>
      </thead>
      <tbody>
        {{range .Ops}}
        <tr>
          <td data-sort="{{.Op}}"><code>{{.Op}}</code></td>
          <td data-sort="{{.Presence}}">{{.Presence}}</td>
          <td class="num" data-sort="{{.BaseLaunches}}">{{.BaseLaunches}}</td>
          <td class="num" data-sort="{{.TargetLaunches}}">{{.TargetLaunches}}</td>
          <td class="num" data-sort="{{.DeltaLaunches}}">{{printf "%+d" .DeltaLaunches}}</td>
          <td class="num" data-sort="{{printf "%.6f" .BaseExclMS}}">{{printf "%.3f" .BaseExclMS}}</td>
          <td class="num" data-sort="{{printf "%.6f" .TargetExclMS}}">{{printf "%.3f" .TargetExclMS}}</td>
          <td class="num {{.DeltaClass}}" data-sort="{{printf "%.6f" .DeltaExclMS}}">{{printf "%+.3f" .DeltaExclMS}}</td>
          <td class="num {{.DeltaClass}}" data-sort="{{printf "%.6f" .DeltaExclMS}}">{{.DeltaPctText}}</td>
          <td class="num" data-sort="{{.BaseP50US}}">{{.BaseP50US}}</td>
          <td class="num" data-sort="{{.TargetP50US}}">{{.TargetP50US}}</td>
        </tr>
        {{end}}
      </tbody>
    </table>
  </div>
</section>

<script id="compare-timeline-data" type="application/json">{{.PayloadJSON}}</script>
<script>
(function(){
  var root = document.documentElement;
  var themeBtn = document.getElementById("theme-toggle");
  if (themeBtn) {
    themeBtn.addEventListener("click", function(){
      var cur = root.getAttribute("data-theme");
      if (!cur) {
        cur = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
      }
      root.setAttribute("data-theme", cur === "dark" ? "light" : "dark");
      drawAll();
    });
  }

  var dataEl = document.getElementById("compare-timeline-data");
  var data = dataEl ? JSON.parse(dataEl.textContent) : null;
  var baseCanvas = document.getElementById("canvas-base");
  var targetCanvas = document.getElementById("canvas-target");
  var arcSVG = document.getElementById("barrier-arcs-svg");
  var readout = document.getElementById("cursor-readout");
  var baseHover = document.getElementById("base-hover");
  var targetHover = document.getElementById("target-hover");

  var LABEL_W = 140;
  var LANE_H = 26;
  var AXIS_H = 22;
  var viewStart = 0;
  var viewEnd = data ? Math.max(1, data.shared_span_ns) : 1;
  var cursorNs = null;
  var showArcs = true;
  var dragging = false;
  var dragStartX = 0;
  var dragViewStart = 0;
  var dragViewEnd = 1;

  var COLORS = {
    gemm: "#3b82f6",
    attn: "#8b5cf6",
    norm: "#10b981",
    elem: "#f59e0b",
    comm: "#ef4444",
    mem: "#06b6d4",
    other: "#64748b"
  };

  function fmtTime(ns) {
    if (ns >= 1e9) return (ns / 1e9).toFixed(3) + " s";
    if (ns >= 1e6) return (ns / 1e6).toFixed(3) + " ms";
    if (ns >= 1e3) return (ns / 1e3).toFixed(1) + " us";
    return Math.round(ns) + " ns";
  }

  function resizeCanvas(canvas, laneCount) {
    var dpr = window.devicePixelRatio || 1;
    var w = Math.max(320, canvas.clientWidth || 900);
    var h = Math.max(84, AXIS_H + Math.max(1, laneCount) * LANE_H + 8);
    canvas.style.height = h + "px";
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    var ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx: ctx, w: w, h: h };
  }

  function nsToX(ns, w) {
    var plotW = Math.max(1, w - LABEL_W - 12);
    return LABEL_W + ((ns - viewStart) / Math.max(1, viewEnd - viewStart)) * plotW;
  }

  function xToNs(x, w) {
    var plotW = Math.max(1, w - LABEL_W - 12);
    return viewStart + ((x - LABEL_W) / plotW) * (viewEnd - viewStart);
  }

  function drawPane(canvas, tl) {
    var lanes = (tl && tl.lanes) ? tl.lanes : [];
    var r = resizeCanvas(canvas, lanes.length);
    var ctx = r.ctx, w = r.w, h = r.h;
    var cs = getComputedStyle(document.documentElement);
    var bg = cs.getPropertyValue("--canvas-bg").trim() || "#ffffff";
    var alt = cs.getPropertyValue("--lane-alt").trim() || "#f8fafc";
    var fg = cs.getPropertyValue("--text").trim() || "#111827";
    var muted = cs.getPropertyValue("--subtle").trim() || "#6b7280";
    var border = cs.getPropertyValue("--border-soft").trim() || "#e5e7eb";
    var cursorCol = cs.getPropertyValue("--cursor").trim() || "#ef4444";

    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    // Axis ticks.
    ctx.strokeStyle = border;
    ctx.fillStyle = muted;
    ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
    var ticks = 6;
    for (var t = 0; t <= ticks; t++) {
      var ns = viewStart + (t / ticks) * (viewEnd - viewStart);
      var tx = nsToX(ns, w);
      ctx.beginPath();
      ctx.moveTo(tx, AXIS_H);
      ctx.lineTo(tx, h);
      ctx.stroke();
      ctx.fillText(fmtTime(ns), Math.min(w - 60, Math.max(LABEL_W, tx + 3)), 14);
    }

    for (var i = 0; i < lanes.length; i++) {
      var y = AXIS_H + i * LANE_H;
      if (i % 2 === 1) {
        ctx.fillStyle = alt;
        ctx.fillRect(0, y, w, LANE_H);
      }
      ctx.fillStyle = fg;
      ctx.font = "11px system-ui, sans-serif";
      ctx.fillText(lanes[i].label.slice(0, 20), 6, y + 17);

      var evs = lanes[i].events || [];
      for (var j = 0; j < evs.length; j++) {
        var ev = evs[j];
        if (ev.end_ns < viewStart || ev.start_ns > viewEnd) continue;
        var x1 = Math.max(LABEL_W, nsToX(ev.start_ns, w));
        var x2 = Math.min(w - 8, nsToX(ev.end_ns, w));
        var bw = Math.max(1.5, x2 - x1);
        ctx.fillStyle = COLORS[ev.family] || COLORS.other;
        ctx.fillRect(x1, y + 4, bw, LANE_H - 8);
        if (bw > 44) {
          ctx.fillStyle = "#ffffff";
          ctx.font = "10px ui-monospace, Menlo, monospace";
          var maxCh = Math.floor((bw - 6) / 6);
          ctx.fillText(ev.name.slice(0, maxCh), x1 + 3, y + 16);
        }
      }
    }

    // Barrier vertical markers.
    var barriers = (tl && tl.barriers) ? tl.barriers : [];
    ctx.save();
    ctx.strokeStyle = "rgba(239,68,68,0.55)";
    ctx.setLineDash([3, 3]);
    for (var b = 0; b < barriers.length; b++) {
      var bx = nsToX(barriers[b].start_ns, w);
      if (bx < LABEL_W || bx > w - 8) continue;
      ctx.beginPath();
      ctx.moveTo(bx, AXIS_H);
      ctx.lineTo(bx, h);
      ctx.stroke();
    }
    ctx.restore();

    // Shared cursor line.
    if (cursorNs !== null && cursorNs >= viewStart && cursorNs <= viewEnd) {
      var cx = nsToX(cursorNs, w);
      ctx.strokeStyle = cursorCol;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(cx, 0);
      ctx.lineTo(cx, h);
      ctx.stroke();
    }
  }

  function drawArcs() {
    if (!arcSVG || !data) return;
    while (arcSVG.firstChild) arcSVG.removeChild(arcSVG.firstChild);
    if (!showArcs) {
      arcSVG.style.display = "none";
      return;
    }
    arcSVG.style.display = "block";
    var w = Math.max(320, baseCanvas.clientWidth || 900);
    var h = 56;
    arcSVG.setAttribute("viewBox", "0 0 " + w + " " + h);
    var ns = "http://www.w3.org/2000/svg";
    var cs = getComputedStyle(document.documentElement);
    var colGood = cs.getPropertyValue("--arc-good").trim() || "#16a34a";
    var colBad = cs.getPropertyValue("--arc-bad").trim() || "#ea580c";
    var colFlat = cs.getPropertyValue("--arc-flat").trim() || "#64748b";

    var arcs = data.barrier_arcs || [];
    for (var i = 0; i < arcs.length; i++) {
      var a = arcs[i];
      var x1 = nsToX(a.base_start_ns, w);
      var x2 = nsToX(a.target_start_ns, w);
      if ((x1 < LABEL_W && x2 < LABEL_W) || (x1 > w && x2 > w)) continue;
      var path = document.createElementNS(ns, "path");
      var d = "M " + x1.toFixed(1) + " 2 C " + x1.toFixed(1) + " 28, " + x2.toFixed(1) + " 28, " + x2.toFixed(1) + " " + (h - 2);
      path.setAttribute("d", d);
      path.setAttribute("fill", "none");
      path.setAttribute("stroke", a.shift_ns < 0 ? colGood : (a.shift_ns > 0 ? colBad : colFlat));
      path.setAttribute("stroke-width", "2");
      path.setAttribute("opacity", "0.82");
      var title = document.createElementNS(ns, "title");
      title.textContent = a.op + " #" + (a.index + 1) + ": shift " + a.shift_text + " (skew " + a.skew_delta_text + ")";
      path.appendChild(title);
      arcSVG.appendChild(path);
    }
  }

  function findEventAt(tl, ns) {
    if (!tl || !tl.lanes) return "";
    for (var i = 0; i < tl.lanes.length; i++) {
      var evs = tl.lanes[i].events || [];
      for (var j = 0; j < evs.length; j++) {
        if (ns >= evs[j].start_ns && ns <= evs[j].end_ns) {
          var s = evs[j].name + " (" + fmtTime(evs[j].end_ns - evs[j].start_ns) + ")";
          if (evs[j].scope) s = "[" + evs[j].scope + "] " + s;
          return s;
        }
      }
    }
    return "";
  }

  function drawAll() {
    if (!data) return;
    drawPane(baseCanvas, data.base);
    drawPane(targetCanvas, data.target);
    drawArcs();
  }

  function zoomAround(factor, centerRatio) {
    var span = viewEnd - viewStart;
    var maxSpan = Math.max(1, data ? data.shared_span_ns : 1);
    var newSpan = Math.min(maxSpan, Math.max(100, span * factor));
    var center = viewStart + span * centerRatio;
    viewStart = Math.max(0, center - newSpan * centerRatio);
    viewEnd = Math.min(maxSpan, viewStart + newSpan);
    if (viewEnd - viewStart < newSpan) {
      viewStart = Math.max(0, viewEnd - newSpan);
    }
    drawAll();
  }

  function attachPaneEvents(canvas) {
    if (!canvas) return;
    canvas.addEventListener("mousemove", function(e){
      var rect = canvas.getBoundingClientRect();
      var x = e.clientX - rect.left;
      if (dragging) {
        var dx = x - dragStartX;
        var plotW = Math.max(1, rect.width - LABEL_W - 12);
        var dNs = -(dx / plotW) * (dragViewEnd - dragViewStart);
        var maxSpan = Math.max(1, data.shared_span_ns);
        var span = dragViewEnd - dragViewStart;
        viewStart = Math.min(Math.max(0, dragViewStart + dNs), Math.max(0, maxSpan - span));
        viewEnd = viewStart + span;
      }
      cursorNs = xToNs(x, rect.width);
      if (readout) readout.textContent = "t = " + fmtTime(Math.max(0, cursorNs));
      if (baseHover && data) baseHover.textContent = findEventAt(data.base, cursorNs);
      if (targetHover && data) targetHover.textContent = findEventAt(data.target, cursorNs);
      drawAll();
    });
    canvas.addEventListener("mousedown", function(e){
      var rect = canvas.getBoundingClientRect();
      dragging = true;
      dragStartX = e.clientX - rect.left;
      dragViewStart = viewStart;
      dragViewEnd = viewEnd;
    });
    canvas.addEventListener("wheel", function(e){
      e.preventDefault();
      var rect = canvas.getBoundingClientRect();
      var ratio = Math.min(1, Math.max(0, (e.clientX - rect.left - LABEL_W) / Math.max(1, rect.width - LABEL_W - 12)));
      zoomAround(e.deltaY > 0 ? 1.25 : 0.8, ratio);
    }, { passive: false });
  }

  window.addEventListener("mouseup", function(){ dragging = false; });
  attachPaneEvents(baseCanvas);
  attachPaneEvents(targetCanvas);

  var zIn = document.getElementById("btn-zoom-in");
  var zOut = document.getElementById("btn-zoom-out");
  var zReset = document.getElementById("btn-zoom-reset");
  var arcBtn = document.getElementById("btn-toggle-arcs");
  if (zIn) zIn.addEventListener("click", function(){ zoomAround(0.65, 0.5); });
  if (zOut) zOut.addEventListener("click", function(){ zoomAround(1.5, 0.5); });
  if (zReset) zReset.addEventListener("click", function(){ viewStart = 0; viewEnd = data ? Math.max(1, data.shared_span_ns) : 1; drawAll(); });
  if (arcBtn) arcBtn.addEventListener("click", function(){ showArcs = !showArcs; arcBtn.classList.toggle("active", showArcs); drawArcs(); });

  function makeSortable(tableId) {
    var tbl = document.getElementById(tableId);
    if (!tbl || !tbl.tHead || !tbl.tBodies.length) return;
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
              var an = parseFloat(av); if (isNaN(an)) an = -Infinity;
              var bn = parseFloat(bv); if (isNaN(bn)) bn = -Infinity;
              return dir === "asc" ? an - bn : bn - an;
            }
            return dir === "asc" ? av.localeCompare(bv) : bv.localeCompare(av);
          });
          for (var k = 0; k < rows.length; k++) tbody.appendChild(rows[k]);
        });
      })(i, headers[i]);
    }
  }
  makeSortable("fusion-table");
  makeSortable("ops-table");

  var opFilter = document.getElementById("op-filter");
  if (opFilter) {
    opFilter.addEventListener("input", function(){
      var q = opFilter.value.toLowerCase();
      var tbl = document.getElementById("ops-table");
      if (!tbl || !tbl.tBodies.length) return;
      var rows = tbl.tBodies[0].rows;
      for (var i = 0; i < rows.length; i++) {
        var txt = rows[i].textContent.toLowerCase();
        rows[i].style.display = txt.indexOf(q) >= 0 ? "" : "none";
      }
    });
  }

  window.addEventListener("resize", drawAll);
  drawAll();
})();
</script>
</body>
</html>
`))
