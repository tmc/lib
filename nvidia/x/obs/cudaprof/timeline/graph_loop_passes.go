package timeline

import (
	"cmp"
	"fmt"
	"math"
	"regexp"
	"slices"
	"strconv"
	"strings"
)

// LoopRange specifies a contiguous half-open range of model layers [Start, End)
// executed Passes times inside a looped CUDA graph.
//
// For example, "5:15:3" represents layers 5..14 (10 layers) repeated 3 times
// (30 visits inside the loop), preceded by prefix layers 0..4 and followed by
// suffix layers 15..
type LoopRange struct {
	Start  int `json:"start"`
	End    int `json:"end"`
	Passes int `json:"passes"`
}

// ParseLoopRange parses a loop range specification of the form
// START:END:PASSES (for example, "5:15:3").
func ParseLoopRange(spec string) (LoopRange, error) {
	s := strings.TrimSpace(spec)
	parts := strings.Split(s, ":")
	if len(parts) != 3 {
		return LoopRange{}, fmt.Errorf("invalid loop range %q: want START:END:PASSES (e.g. 5:15:3)", spec)
	}
	start, err := strconv.Atoi(strings.TrimSpace(parts[0]))
	if err != nil {
		return LoopRange{}, fmt.Errorf("invalid loop range %q: start: %w", spec, err)
	}
	end, err := strconv.Atoi(strings.TrimSpace(parts[1]))
	if err != nil {
		return LoopRange{}, fmt.Errorf("invalid loop range %q: end: %w", spec, err)
	}
	passes, err := strconv.Atoi(strings.TrimSpace(parts[2]))
	if err != nil {
		return LoopRange{}, fmt.Errorf("invalid loop range %q: passes: %w", spec, err)
	}
	r := LoopRange{Start: start, End: end, Passes: passes}
	if !r.Valid() {
		return LoopRange{}, fmt.Errorf("invalid loop range %q: require 0 <= start < end and passes >= 1", spec)
	}
	return r, nil
}

// Valid reports whether r describes a non-empty layer range with at least one pass.
func (r LoopRange) Valid() bool {
	return r.Start >= 0 && r.End > r.Start && r.Passes >= 1
}

// String formats r as START:END:PASSES, or "" if invalid.
func (r LoopRange) String() string {
	if !r.Valid() {
		return ""
	}
	return fmt.Sprintf("%d:%d:%d", r.Start, r.End, r.Passes)
}

// LayerCount returns the number of unique layers in one pass of the loop.
func (r LoopRange) LayerCount() int {
	if !r.Valid() {
		return 0
	}
	return r.End - r.Start
}

// LoopVisits returns the total number of layer visits across all passes of the loop.
func (r LoopRange) LoopVisits() int {
	return r.LayerCount() * r.Passes
}

// MinVisits returns the minimum number of visits in a replay that covers the
// prefix and all passes of the loop (before any suffix visits).
func (r LoopRange) MinVisits() int {
	if !r.Valid() {
		return 0
	}
	return r.Start + r.LoopVisits()
}

// GraphLayerVisitStat summarizes GPU time and kernel launches for one model
// layer visit within a section (Prefix, Pass 1..N, Suffix, or Visits).
type GraphLayerVisitStat struct {
	Layer           int     `json:"layer"`
	VisitIndex      int     `json:"visit_index"`
	ReplayCount     int     `json:"replay_count"`
	TotalNanos      int64   `json:"total_nanos"`
	MeanReplayNanos int64   `json:"mean_replay_nanos"`
	Launches        int     `json:"launches"`
	SectionPct      float64 `json:"section_pct"`
}

// GraphLoopSectionStat summarizes one structural segment of an anchor-sliced
// CUDA graph: "Prefix", "Pass 1", "Pass 2", ..., "Pass N", "Suffix", or
// "Visits" (when no LoopRange is specified).
type GraphLoopSectionStat struct {
	Name               string                `json:"name"`
	Kind               string                `json:"kind"`
	Pass               int                   `json:"pass,omitempty"`
	LayerStart         int                   `json:"layer_start"`
	LayerEnd           int                   `json:"layer_end"`
	VisitCount         int                   `json:"visit_count"`
	ReplayCount        int                   `json:"replay_count"`
	TotalNanos         int64                 `json:"total_nanos"`
	MeanReplayNanos    int64                 `json:"mean_replay_nanos"`
	Launches           int                   `json:"launches"`
	MeanReplayLaunches float64               `json:"mean_replay_launches"`
	GraphPct           float64               `json:"graph_pct"`
	SpeedupVsPass1     float64               `json:"speedup_vs_pass1,omitempty"`
	DeltaPctVsPass1    float64               `json:"delta_pct_vs_pass1,omitempty"`
	Layers             []GraphLayerVisitStat `json:"layers,omitempty"`
}

// GraphLoopPassComparison quantifies pass-over-pass speedup relative to Pass 1
// (e.g. "Pass 2 vs Pass 1", "Pass 3 vs Pass 1") to measure L2 residency gains.
type GraphLoopPassComparison struct {
	Label         string  `json:"label"`
	Pass          int     `json:"pass"`
	BaselinePass  int     `json:"baseline_pass"`
	PassMeanNanos int64   `json:"pass_mean_nanos"`
	BaseMeanNanos int64   `json:"base_mean_nanos"`
	SavedNanos    int64   `json:"saved_nanos"`
	Speedup       float64 `json:"speedup"`
	DeltaPct      float64 `json:"delta_pct"`
	LaunchDelta   int     `json:"launch_delta"`
}

// GraphLoopPassBreakdown summarizes anchor-sliced layer visits and looped-pass
// timing for one CUDA graph.
type GraphLoopPassBreakdown struct {
	VisitAnchor       string                    `json:"visit_anchor"`
	LoopRange         *LoopRange                `json:"loop_range,omitempty"`
	MatchedReplays    int                       `json:"matched_replays"`
	CompleteReplays   int                       `json:"complete_replays"`
	MinVisits         int                       `json:"min_visits"`
	MaxVisits         int                       `json:"max_visits"`
	TotalVisits       int                       `json:"total_visits"`
	PreAnchorNanos    int64                     `json:"pre_anchor_nanos,omitempty"`
	PreAnchorLaunches int                       `json:"pre_anchor_launches,omitempty"`
	Sections          []GraphLoopSectionStat    `json:"sections"`
	PassComparisons   []GraphLoopPassComparison `json:"pass_comparisons,omitempty"`
}

type loopSectionKey struct {
	kind string // "prefix", "pass", "suffix", "visits"
	pass int
}

type loopLayerKey struct {
	sec        loopSectionKey
	visitIndex int
	layer      int
}

type loopSectionAgg struct {
	replayCount int
	totalNanos  int64
	launches    int
	minLayer    int
	maxLayer    int
	hasLayer    bool
}

type loopLayerAgg struct {
	replayCount int
	totalNanos  int64
	launches    int
}

type loopPassAccumulator struct {
	anchor    *regexp.Regexp
	loopRange *LoopRange

	matchedReplays    int
	completeReplays   int
	minVisits         int
	maxVisits         int
	totalVisits       int
	preAnchorNanos    int64
	preAnchorLaunches int

	sections map[loopSectionKey]*loopSectionAgg
	layers   map[loopLayerKey]*loopLayerAgg
}

func newLoopPassAccumulator(anchor *regexp.Regexp, loopRange *LoopRange) *loopPassAccumulator {
	var lr *LoopRange
	if loopRange != nil && loopRange.Valid() {
		cp := *loopRange
		lr = &cp
	}
	return &loopPassAccumulator{
		anchor:    anchor,
		loopRange: lr,
		sections:  make(map[loopSectionKey]*loopSectionAgg),
		layers:    make(map[loopLayerKey]*loopLayerAgg),
	}
}

func (acc *loopPassAccumulator) addReplay(orderedActs []Activity) {
	if acc == nil || acc.anchor == nil || len(orderedActs) == 0 {
		return
	}

	type visitAgg struct {
		nanos    int64
		launches int
	}
	var visits []visitAgg
	var preNanos int64
	var preLaunches int

	for _, a := range orderedActs {
		if a.End <= a.Start {
			continue
		}
		dur := a.End - a.Start
		if acc.anchor.MatchString(a.Name) {
			visits = append(visits, visitAgg{})
		}
		if len(visits) == 0 {
			preNanos += dur
			preLaunches++
			continue
		}
		cur := &visits[len(visits)-1]
		cur.nanos += dur
		cur.launches++
	}

	if len(visits) == 0 {
		return
	}

	acc.matchedReplays++
	acc.totalVisits += len(visits)
	acc.preAnchorNanos += preNanos
	acc.preAnchorLaunches += preLaunches
	if acc.matchedReplays == 1 || len(visits) < acc.minVisits {
		acc.minVisits = len(visits)
	}
	if len(visits) > acc.maxVisits {
		acc.maxVisits = len(visits)
	}

	if acc.loopRange == nil {
		acc.completeReplays++
	} else if len(visits) >= acc.loopRange.MinVisits() {
		acc.completeReplays++
	}

	seenSec := make(map[loopSectionKey]bool)
	for vIdx, va := range visits {
		sk, layer := acc.classifyVisit(vIdx)
		sa := acc.sections[sk]
		if sa == nil {
			sa = &loopSectionAgg{}
			acc.sections[sk] = sa
		}
		if !seenSec[sk] {
			seenSec[sk] = true
			sa.replayCount++
		}
		sa.totalNanos += va.nanos
		sa.launches += va.launches
		if !sa.hasLayer || layer < sa.minLayer {
			sa.minLayer = layer
		}
		if !sa.hasLayer || layer > sa.maxLayer {
			sa.maxLayer = layer
		}
		sa.hasLayer = true

		lk := loopLayerKey{sec: sk, visitIndex: vIdx, layer: layer}
		la := acc.layers[lk]
		if la == nil {
			la = &loopLayerAgg{}
			acc.layers[lk] = la
		}
		la.replayCount++
		la.totalNanos += va.nanos
		la.launches += va.launches
	}
}

func (acc *loopPassAccumulator) classifyVisit(vIdx int) (loopSectionKey, int) {
	lr := acc.loopRange
	if lr == nil {
		return loopSectionKey{kind: "visits"}, vIdx
	}
	if vIdx < lr.Start {
		return loopSectionKey{kind: "prefix"}, vIdx
	}
	minLoopEnd := lr.MinVisits()
	if vIdx < minLoopEnd {
		off := vIdx - lr.Start
		loopLen := lr.LayerCount()
		pass := off/loopLen + 1
		layer := lr.Start + (off % loopLen)
		return loopSectionKey{kind: "pass", pass: pass}, layer
	}
	layer := lr.End + (vIdx - minLoopEnd)
	return loopSectionKey{kind: "suffix"}, layer
}

func (acc *loopPassAccumulator) finalize(totalGraphGPUNanos int64) *GraphLoopPassBreakdown {
	if acc == nil || acc.matchedReplays == 0 {
		return nil
	}

	// Build ordered section keys: Prefix, Pass 1..N, Suffix (or Visits).
	var keys []loopSectionKey
	if acc.loopRange == nil {
		if _, ok := acc.sections[loopSectionKey{kind: "visits"}]; ok {
			keys = append(keys, loopSectionKey{kind: "visits"})
		}
	} else {
		if _, ok := acc.sections[loopSectionKey{kind: "prefix"}]; ok {
			keys = append(keys, loopSectionKey{kind: "prefix"})
		}
		for p := 1; p <= acc.loopRange.Passes; p++ {
			k := loopSectionKey{kind: "pass", pass: p}
			if _, ok := acc.sections[k]; ok {
				keys = append(keys, k)
			}
		}
		if _, ok := acc.sections[loopSectionKey{kind: "suffix"}]; ok {
			keys = append(keys, loopSectionKey{kind: "suffix"})
		}
	}

	// Group per-layer stats by section key.
	layersBySec := make(map[loopSectionKey][]GraphLayerVisitStat, len(keys))
	for lk, la := range acc.layers {
		sa := acc.sections[lk.sec]
		var pct float64
		if sa != nil && sa.totalNanos > 0 {
			pct = float64(la.totalNanos) * 100 / float64(sa.totalNanos)
		}
		var mean int64
		if la.replayCount > 0 {
			mean = la.totalNanos / int64(la.replayCount)
		}
		layersBySec[lk.sec] = append(layersBySec[lk.sec], GraphLayerVisitStat{
			Layer:           lk.layer,
			VisitIndex:      lk.visitIndex,
			ReplayCount:     la.replayCount,
			TotalNanos:      la.totalNanos,
			MeanReplayNanos: mean,
			Launches:        la.launches,
			SectionPct:      pct,
		})
	}
	for k := range layersBySec {
		slices.SortFunc(layersBySec[k], func(a, b GraphLayerVisitStat) int {
			return cmp.Or(
				cmp.Compare(a.VisitIndex, b.VisitIndex),
				cmp.Compare(a.Layer, b.Layer),
			)
		})
	}

	sections := make([]GraphLoopSectionStat, 0, len(keys))
	for _, k := range keys {
		sa := acc.sections[k]
		var name string
		switch k.kind {
		case "prefix":
			name = "Prefix"
		case "pass":
			name = fmt.Sprintf("Pass %d", k.pass)
		case "suffix":
			name = "Suffix"
		default:
			name = "Visits"
		}
		var meanNanos int64
		var meanLaunches float64
		if sa.replayCount > 0 {
			meanNanos = sa.totalNanos / int64(sa.replayCount)
			meanLaunches = float64(sa.launches) / float64(sa.replayCount)
		}
		var graphPct float64
		if totalGraphGPUNanos > 0 {
			graphPct = float64(sa.totalNanos) * 100 / float64(totalGraphGPUNanos)
		}
		layerStart, layerEnd := 0, 0
		if sa.hasLayer {
			layerStart = sa.minLayer
			layerEnd = sa.maxLayer + 1
		}
		secLayers := layersBySec[k]
		sections = append(sections, GraphLoopSectionStat{
			Name:               name,
			Kind:               k.kind,
			Pass:               k.pass,
			LayerStart:         layerStart,
			LayerEnd:           layerEnd,
			VisitCount:         len(secLayers),
			ReplayCount:        sa.replayCount,
			TotalNanos:         sa.totalNanos,
			MeanReplayNanos:    meanNanos,
			Launches:           sa.launches,
			MeanReplayLaunches: meanLaunches,
			GraphPct:           graphPct,
			Layers:             secLayers,
		})
	}

	// Compute pass-over-pass speedups relative to Pass 1.
	var comparisons []GraphLoopPassComparison
	pass1Idx := -1
	for i := range sections {
		if sections[i].Kind == "pass" && sections[i].Pass == 1 {
			pass1Idx = i
			break
		}
	}
	if pass1Idx >= 0 && sections[pass1Idx].MeanReplayNanos > 0 {
		base := &sections[pass1Idx]
		base.SpeedupVsPass1 = 1.0
		base.DeltaPctVsPass1 = 0
		baseMeanLaunches := int(math.Round(base.MeanReplayLaunches))

		for i := range sections {
			if sections[i].Kind != "pass" || sections[i].Pass <= 1 {
				continue
			}
			sec := &sections[i]
			if sec.MeanReplayNanos <= 0 {
				continue
			}
			speedup := float64(base.MeanReplayNanos) / float64(sec.MeanReplayNanos)
			deltaPct := float64(sec.MeanReplayNanos-base.MeanReplayNanos) * 100 / float64(base.MeanReplayNanos)
			sec.SpeedupVsPass1 = speedup
			sec.DeltaPctVsPass1 = deltaPct

			comparisons = append(comparisons, GraphLoopPassComparison{
				Label:         fmt.Sprintf("Pass %d vs Pass 1", sec.Pass),
				Pass:          sec.Pass,
				BaselinePass:  1,
				PassMeanNanos: sec.MeanReplayNanos,
				BaseMeanNanos: base.MeanReplayNanos,
				SavedNanos:    base.MeanReplayNanos - sec.MeanReplayNanos,
				Speedup:       speedup,
				DeltaPct:      deltaPct,
				LaunchDelta:   int(math.Round(sec.MeanReplayLaunches)) - baseMeanLaunches,
			})
		}
	}

	var lrCopy *LoopRange
	if acc.loopRange != nil {
		cp := *acc.loopRange
		lrCopy = &cp
	}
	return &GraphLoopPassBreakdown{
		VisitAnchor:       acc.anchor.String(),
		LoopRange:         lrCopy,
		MatchedReplays:    acc.matchedReplays,
		CompleteReplays:   acc.completeReplays,
		MinVisits:         acc.minVisits,
		MaxVisits:         acc.maxVisits,
		TotalVisits:       acc.totalVisits,
		PreAnchorNanos:    acc.preAnchorNanos,
		PreAnchorLaunches: acc.preAnchorLaunches,
		Sections:          sections,
		PassComparisons:   comparisons,
	}
}

// AnalyzeGraphLoopPasses slices one or more replays of ordered graph-node
// kernel activities into layer visits using anchor, groups visits into
// Prefix / Pass 1..N / Suffix when loopRange is non-nil and valid, and
// computes per-pass metrics and pass-over-pass speedups.
//
// Each element of replays is sorted by (Start, Sequence) if not already ordered.
// Returns nil when anchor is nil or no replay matches anchor.
func AnalyzeGraphLoopPasses(replays [][]Activity, anchor *regexp.Regexp, loopRange *LoopRange) *GraphLoopPassBreakdown {
	if anchor == nil || len(replays) == 0 {
		return nil
	}
	acc := newLoopPassAccumulator(anchor, loopRange)
	var totalGPU int64
	for _, replay := range replays {
		if len(replay) == 0 {
			continue
		}
		acts := slices.Clone(replay)
		slices.SortFunc(acts, func(a, b Activity) int {
			return cmp.Or(
				cmp.Compare(a.Start, b.Start),
				cmp.Compare(a.Sequence, b.Sequence),
			)
		})
		for _, a := range acts {
			if a.End > a.Start {
				totalGPU += a.End - a.Start
			}
		}
		acc.addReplay(acts)
	}
	return acc.finalize(totalGPU)
}
