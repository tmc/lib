package main

import (
	"fmt"
	"io"
	"math"
	"slices"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

// Auto-ops attribution anchors.
const (
	autoAnchorModule     = "module"
	autoAnchorGraph      = "graph"
	autoAnchorCollective = "collective"
)

// Auto-ops scope fusion statuses.
const (
	autoStatusFused      = "fused"
	autoStatusSplit      = "split"
	autoStatusReplaced   = "replaced"
	autoStatusUnchanged  = "unchanged"
	autoStatusBaseOnly   = "base_only"
	autoStatusTargetOnly = "target_only"
)

// AutoFusionScope summarizes one logical scope aligned between base and target
// captures under cudaprof compare -auto-ops.
type AutoFusionScope struct {
	Scope                string   `json:"scope"`
	Anchor               string   `json:"anchor"`
	Status               string   `json:"status"`
	BaseKernels          []string `json:"base_kernels,omitempty"`
	TargetKernels        []string `json:"target_kernels,omitempty"`
	Summary              string   `json:"summary"`
	BaseLaunches         int      `json:"base_launches"`
	TargetLaunches       int      `json:"target_launches"`
	DeltaLaunches        int      `json:"delta_launches"`
	BaseExclusiveNanos   int64    `json:"base_exclusive_ns"`
	TargetExclusiveNanos int64    `json:"target_exclusive_ns"`
	DeltaExclusiveNanos  int64    `json:"delta_exclusive_ns"`
	DeltaExclusiveMS     float64  `json:"delta_exclusive_ms"`
	DeltaPct             float64  `json:"delta_pct"`
	BaseSummedNanos      int64    `json:"base_summed_ns"`
	TargetSummedNanos    int64    `json:"target_summed_ns"`
}

// autoScopeSide aggregates kernel launches belonging to one logical scope on
// one side of a comparison.
type autoScopeSide struct {
	scope     string
	anchor    string
	graphID   uint32
	order     int
	launches  int
	exclusive int64
	summed    int64
	kernels   []string
	byKernel  map[string]*autoKernelTotals
}

type autoKernelTotals struct {
	op        string
	launches  int
	exclusive int64
	summed    int64
}

func (s *autoScopeSide) add(op, key string, exclusive, summed int64) {
	s.launches++
	s.exclusive += exclusive
	s.summed += summed
	if s.byKernel == nil {
		s.byKernel = make(map[string]*autoKernelTotals)
	}
	kt := s.byKernel[key]
	if kt == nil {
		kt = &autoKernelTotals{op: op}
		s.byKernel[key] = kt
		s.kernels = append(s.kernels, key)
	}
	kt.launches++
	kt.exclusive += exclusive
	kt.summed += summed
}

// isCollectiveKernel reports whether a kernel match key names a collective
// communication boundary (all_reduce, nccl, all_gather, reduce_scatter).
func isCollectiveKernel(key string) bool {
	lower := strings.ToLower(key)
	return strings.Contains(lower, "all_reduce") ||
		strings.Contains(lower, "allreduce") ||
		strings.Contains(lower, "nccl") ||
		strings.Contains(lower, "all_gather") ||
		strings.Contains(lower, "allgather") ||
		strings.Contains(lower, "reduce_scatter") ||
		strings.Contains(lower, "reducescatter")
}

// extractAutoScopes assigns every kernel in recs to a logical scope using a
// three-tier attribution fallback:
//  1. Capture-time module scopes from CUDA graph NVTX attribution
//     (BuildGraphOriginMapFromRecords) or launch-time NVTX ranges.
//  2. Graph boundaries (GraphID) when module scopes are absent.
//  3. Collective boundaries (all_reduce* / nccl*) when both module scopes and
//     graph boundaries are absent.
func extractAutoScopes(recs []compareRecord, owned []int64, records timeline.Records) []autoScopeSide {
	var originMap *timeline.GraphOriginMap
	hasGraphs := false
	hasCollectives := false
	for _, r := range recs {
		if r.class != classKernel {
			continue
		}
		if r.graphID != 0 {
			hasGraphs = true
		}
		if isCollectiveKernel(r.key) {
			hasCollectives = true
		}
	}
	if hasGraphs {
		originMap = timeline.BuildGraphOriginMapFromRecords(records)
	}

	var labelers map[uint32]*rangeLabeler
	var allRanges *rangeLabeler
	if len(records.Ranges) > 0 {
		byThread := make(map[uint32][]timeline.Range)
		for _, rng := range records.Ranges {
			byThread[rng.Thread] = append(byThread[rng.Thread], rng)
		}
		labelers = make(map[uint32]*rangeLabeler, len(byThread))
		for tid, rs := range byThread {
			labelers[tid] = newRangeLabeler(rs, "range")
		}
		allRanges = newRangeLabeler(records.Ranges, "range")
	}

	scopes := make(map[string]*autoScopeSide)
	var ordered []*autoScopeSide
	getScope := func(name, anchor string, graphID uint32) *autoScopeSide {
		sc := scopes[name]
		if sc == nil {
			sc = &autoScopeSide{
				scope:   name,
				anchor:  anchor,
				graphID: graphID,
				order:   len(ordered),
			}
			scopes[name] = sc
			ordered = append(ordered, sc)
		}
		return sc
	}

	// Track per-replay node index for graph activities whose GraphNodeID is 0.
	type replayKey struct {
		journal string
		graphID uint32
		corr    uint32
	}
	replayIndex := make(map[replayKey]int)
	collectiveSeg := 0

	for i, r := range recs {
		if r.class != classKernel {
			continue
		}
		var scopeName, anchor string
		var graphID uint32

		// Tier 1a: Capture-time module scope via BuildGraphOriginMapFromRecords.
		if r.graphID != 0 && originMap != nil {
			rk := replayKey{journal: r.journal, graphID: r.graphID, corr: r.corr}
			nidx := replayIndex[rk]
			replayIndex[rk] = nidx + 1
			act := timeline.Activity{
				Journal:            r.journal,
				GraphID:            r.graphID,
				GraphNodeID:        r.graphNodeID,
				Correlation:        r.corr,
				RuntimeCorrelation: r.runtimeCorr,
				Name:               r.key,
			}
			if stack, _, source := originMap.AttributeActivity(act, nidx); len(stack) > 0 && source != timeline.KernelAttributionUnattributed {
				scopeName = stack[len(stack)-1]
				anchor = autoAnchorModule
			}
		}

		// Tier 1b: Eager launch-time NVTX module/range scope.
		if scopeName == "" && allRanges != nil && r.corr != 0 {
			if api, ok := records.APIs[r.corr]; ok {
				var label string
				if l := labelers[api.Thread]; l != nil {
					label = l.at(api.Start)
				} else {
					label = allRanges.at(api.Start)
				}
				if label != "" && label != groupNoRange && label != groupNoLaunch {
					scopeName = label
					anchor = autoAnchorModule
				}
			}
		}

		// Tier 2: Graph boundary fallback.
		if scopeName == "" && r.graphID != 0 {
			scopeName = fmt.Sprintf("graph:%d", r.graphID)
			anchor = autoAnchorGraph
			graphID = r.graphID
		}

		// Tier 3: Collective boundary fallback.
		if scopeName == "" && hasCollectives {
			if isCollectiveKernel(r.key) {
				scopeName = fmt.Sprintf("collective-boundary#%d", collectiveSeg)
				anchor = autoAnchorCollective
				collectiveSeg++
			} else {
				scopeName = fmt.Sprintf("collective#%d", collectiveSeg)
				anchor = autoAnchorCollective
			}
		}

		if scopeName == "" {
			continue
		}
		sc := getScope(scopeName, anchor, graphID)
		sc.add(r.op, r.key, owned[i], r.end-r.start)
	}

	out := make([]autoScopeSide, len(ordered))
	for i, sc := range ordered {
		out[i] = *sc
	}
	return out
}

// alignGraphScopes normalizes graph-anchored scope names to ordinal labels
// ("graph#1", "graph#2", ...) when base and target have graph-anchored scopes
// whose raw GraphIDs do not overlap.
func alignGraphScopes(base, target []autoScopeSide) ([]autoScopeSide, []autoScopeSide) {
	baseGraphIDs := make(map[uint32]bool)
	hasBaseGraph, hasTargetGraph, overlap := false, false, false
	for _, s := range base {
		if s.anchor == autoAnchorGraph {
			hasBaseGraph = true
			baseGraphIDs[s.graphID] = true
		}
	}
	for _, s := range target {
		if s.anchor == autoAnchorGraph {
			hasTargetGraph = true
			if baseGraphIDs[s.graphID] {
				overlap = true
			}
		}
	}
	if !hasBaseGraph || !hasTargetGraph || overlap {
		return base, target
	}
	relabel := func(in []autoScopeSide) []autoScopeSide {
		out := slices.Clone(in)
		idx := 0
		for i := range out {
			if out[i].anchor == autoAnchorGraph {
				idx++
				out[i].scope = fmt.Sprintf("graph#%d", idx)
			}
		}
		return out
	}
	return relabel(base), relabel(target)
}

// buildAutoFusions aligns base and target scopes, classifies each scope as
// fused, split, replaced, unchanged, or one-sided, and synthesizes
// CompareCombine rows for scopes whose kernel composition changed.
func buildAutoFusions(baseScopes, targetScopes []autoScopeSide) ([]AutoFusionScope, []CompareCombine) {
	if len(baseScopes) == 0 && len(targetScopes) == 0 {
		return nil, nil
	}
	baseScopes, targetScopes = alignGraphScopes(baseScopes, targetScopes)

	baseByName := make(map[string]autoScopeSide, len(baseScopes))
	for _, s := range baseScopes {
		baseByName[s.scope] = s
	}
	targetByName := make(map[string]autoScopeSide, len(targetScopes))
	for _, s := range targetScopes {
		targetByName[s.scope] = s
	}

	seen := make(map[string]bool, len(baseScopes)+len(targetScopes))
	var names []string
	for _, s := range baseScopes {
		if !seen[s.scope] {
			seen[s.scope] = true
			names = append(names, s.scope)
		}
	}
	for _, s := range targetScopes {
		if !seen[s.scope] {
			seen[s.scope] = true
			names = append(names, s.scope)
		}
	}

	var fusions []AutoFusionScope
	var combines []CompareCombine

	for _, name := range names {
		b, bok := baseByName[name]
		t, tok := targetByName[name]
		anchor := b.anchor
		if anchor == "" {
			anchor = t.anchor
		}

		status := classifyAutoScope(b, bok, t, tok)
		deltaExclusive := t.exclusive - b.exclusive
		var deltaPct float64
		if b.exclusive > 0 {
			deltaPct = 100.0 * float64(deltaExclusive) / float64(b.exclusive)
		}
		summary := formatFusionSummary(b.kernels, t.kernels)

		fusions = append(fusions, AutoFusionScope{
			Scope:                name,
			Anchor:               anchor,
			Status:               status,
			BaseKernels:          slices.Clone(b.kernels),
			TargetKernels:        slices.Clone(t.kernels),
			Summary:              summary,
			BaseLaunches:         b.launches,
			TargetLaunches:       t.launches,
			DeltaLaunches:        t.launches - b.launches,
			BaseExclusiveNanos:   b.exclusive,
			TargetExclusiveNanos: t.exclusive,
			DeltaExclusiveNanos:  deltaExclusive,
			DeltaExclusiveMS:     roundAutoMS(deltaExclusive),
			DeltaPct:             roundAutoPct(deltaPct),
			BaseSummedNanos:      b.summed,
			TargetSummedNanos:    t.summed,
		})

		if status == autoStatusFused || status == autoStatusSplit || status == autoStatusReplaced {
			combines = append(combines, synthesizeAutoCombine(name, b, t))
		}
	}

	sort.SliceStable(fusions, func(i, j int) bool {
		ri, rj := autoStatusRank(fusions[i].Status), autoStatusRank(fusions[j].Status)
		if ri != rj {
			return ri < rj
		}
		di, dj := abs64(fusions[i].DeltaExclusiveNanos), abs64(fusions[j].DeltaExclusiveNanos)
		if di != dj {
			return di > dj
		}
		return fusions[i].Scope < fusions[j].Scope
	})
	sort.SliceStable(combines, func(i, j int) bool {
		di, dj := abs64(combines[i].DeltaExclusiveNanos), abs64(combines[j].DeltaExclusiveNanos)
		if di != dj {
			return di > dj
		}
		return combines[i].Name < combines[j].Name
	})

	return fusions, combines
}

func classifyAutoScope(b autoScopeSide, bok bool, t autoScopeSide, tok bool) string {
	switch {
	case bok && !tok:
		return autoStatusBaseOnly
	case !bok && tok:
		return autoStatusTargetOnly
	case slices.Equal(b.kernels, t.kernels) && b.launches == t.launches:
		return autoStatusUnchanged
	case t.launches < b.launches || (len(t.kernels) < len(b.kernels) && !slices.Equal(b.kernels, t.kernels)):
		return autoStatusFused
	case t.launches > b.launches || (len(t.kernels) > len(b.kernels) && !slices.Equal(b.kernels, t.kernels)):
		return autoStatusSplit
	default:
		return autoStatusReplaced
	}
}

func autoStatusRank(status string) int {
	switch status {
	case autoStatusFused, autoStatusSplit:
		return 0
	case autoStatusReplaced:
		return 1
	case autoStatusBaseOnly, autoStatusTargetOnly:
		return 2
	default:
		return 3
	}
}

func formatFusionSummary(baseKernels, targetKernels []string) string {
	join := func(ks []string) string {
		if len(ks) == 0 {
			return "(none)"
		}
		return strings.Join(ks, " + ")
	}
	return fmt.Sprintf("[%s] -> [%s]", join(baseKernels), join(targetKernels))
}

func synthesizeAutoCombine(scope string, b, t autoScopeSide) CompareCombine {
	row := CompareCombine{
		Name:                 "auto:" + scope,
		BaseLaunches:         b.launches,
		TargetLaunches:       t.launches,
		BaseExclusiveNanos:   b.exclusive,
		TargetExclusiveNanos: t.exclusive,
		DeltaExclusiveNanos:  t.exclusive - b.exclusive,
		BaseSummedNanos:      b.summed,
		TargetSummedNanos:    t.summed,
		Members:              []CombineMember{},
	}

	termSeen := make(map[string]bool)
	addTerm := func(k string) {
		if !termSeen[k] {
			termSeen[k] = true
			row.Terms = append(row.Terms, k)
		}
	}
	for _, k := range b.kernels {
		addTerm(k)
	}
	for _, k := range t.kernels {
		addTerm(k)
	}

	keys := make(map[string]bool)
	for k := range b.byKernel {
		keys[k] = true
	}
	for k := range t.byKernel {
		keys[k] = true
	}
	for k := range keys {
		bk, tk := b.byKernel[k], t.byKernel[k]
		op := ""
		if bk != nil {
			op = bk.op
		}
		if op == "" && tk != nil {
			op = tk.op
		}
		if bk == nil {
			bk = &autoKernelTotals{}
		}
		if tk == nil {
			tk = &autoKernelTotals{}
		}
		row.Members = append(row.Members, CombineMember{
			Op:                   op,
			Kernel:               k,
			BaseLaunches:         bk.launches,
			TargetLaunches:       tk.launches,
			BaseExclusiveNanos:   bk.exclusive,
			TargetExclusiveNanos: tk.exclusive,
			DeltaExclusiveNanos:  tk.exclusive - bk.exclusive,
		})
	}
	sort.Slice(row.Members, func(i, j int) bool {
		a, b := row.Members[i], row.Members[j]
		if x, y := max(a.BaseExclusiveNanos, a.TargetExclusiveNanos), max(b.BaseExclusiveNanos, b.TargetExclusiveNanos); x != y {
			return x > y
		}
		return a.Kernel < b.Kernel
	})
	return row
}

func roundAutoMS(ns int64) float64 {
	return math.Round(float64(ns)/1e4) / 100
}

func roundAutoPct(pct float64) float64 {
	return math.Round(pct*10) / 10
}

func (c *Comparison) writeAutoFusions(w io.Writer) error {
	if len(c.AutoFusions) == 0 {
		return nil
	}
	var changed, unchanged []AutoFusionScope
	for _, f := range c.AutoFusions {
		if f.Status == autoStatusUnchanged {
			unchanged = append(unchanged, f)
		} else {
			changed = append(changed, f)
		}
	}
	fmt.Fprintf(w, "\nauto-ops fusion summary (%d changed, %d unchanged):\n", len(changed), len(unchanged))
	writeRow := func(prefix string, f AutoFusionScope) {
		launchLabel := "launches"
		if f.DeltaLaunches == 1 || f.DeltaLaunches == -1 {
			launchLabel = "launch"
		}
		fmt.Fprintf(w, "%s[%s] %s (%s): %s  (%+d %s, %+.2f ms / %+.1f%%)\n",
			prefix, f.Anchor, f.Scope, f.Status, f.Summary,
			f.DeltaLaunches, launchLabel, float64(f.DeltaExclusiveNanos)/1e6, f.DeltaPct)
	}
	for _, f := range changed {
		writeRow("  ", f)
	}
	if len(unchanged) > 0 {
		fmt.Fprintf(w, "  unchanged scopes (%d):\n", len(unchanged))
		for _, f := range unchanged {
			writeRow("    ", f)
		}
	}
	return nil
}
