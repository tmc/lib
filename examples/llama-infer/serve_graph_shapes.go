//go:build !tpu

package main

import (
	"sort"

	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/x/nn/kv"
	"github.com/tmc/lib/nvidia/x/tile/mega"
)

// A serveWeightFormat is the format of the projection weights a step's
// kernels read.
type serveWeightFormat uint8

const (
	serveWeightsBF16 serveWeightFormat = iota
	serveWeightsFP8                    // E4M3 codes with per-row scales
)

// A serveLayout is the storage a captured graph addresses: the layout of
// the KV cache and the format of the weights. A graph bakes in the kernels
// and extents of one layout, so graphs form one set per layout, and within
// a set one graph per shape.
type serveLayout struct {
	kv      kv.Layout
	weights serveWeightFormat
	// logprobs is whether the sampler writes its support stats
	// (-serve-logprobs), an argument captured into the graph. It is false,
	// and the key unchanged, when logprobs are off.
	logprobs bool
}

// A serveCaptureKey names one captured graph: its layout's set and its
// shape within the set.
type serveCaptureKey struct {
	layout serveLayout
	shape  serveShape
}

// captureKey returns the key of sh's graph in l's set. Steps whose rows
// pad to the same widths share a graph; see [serveShape.graphKey].
func (l serveLayout) captureKey(sh serveShape) serveCaptureKey {
	return serveCaptureKey{layout: l, shape: sh.graphKey()}
}

// graphLayout returns the layout the step's graphs address now.
func (s *serveStep) graphLayout() serveLayout {
	l := serveLayout{kv: s.kvLayout, weights: serveWeightsBF16}
	if s.fp8 {
		l.weights = serveWeightsFP8
	}
	l.logprobs = s.logprobsOn()
	return l
}

// captureKey returns the key of sh's graph in the set of the step's
// current layout.
func (s *serveStep) captureKey(sh serveShape) serveCaptureKey {
	return s.graphLayout().captureKey(sh)
}

// A serveShape names the padded matrix and attention grids of one step.
// A zero output or singleton count omits that grid. A sampled step runs
// SampleRows after the argmax; a greedy step's graph is unchanged by it.
type serveShape struct {
	rows, outputs, singles int
	tiles, sampled         bool
	sequenceTokens         uint64
}

// graphKey returns the key of sh's captured graph in serveStep.graphs.
// Sequence lengths change trace cost, not the captured launch geometry,
// so steps that differ only in sequenceTokens share a graph.
func (sh serveShape) graphKey() serveShape {
	sh.sequenceTokens = 0
	return sh
}

// serveShapeOfGeometry returns the shape of a step laid out as g. A
// geometry carries no sampling and no sequence lengths.
func serveShapeOfGeometry(g mega.Geometry) serveShape {
	return serveShape{rows: g.Rows, outputs: g.Outputs, singles: g.Singles, tiles: g.Tiles}
}

// serveShapeForCounts returns the shape of a step with the given unpadded
// counts, padded as stepdesc.Pad pads them.
func serveShapeForCounts(rows, outputs, singles int, tiles bool) serveShape {
	return serveShapeOfGeometry(mega.Pad(rows, outputs, singles, tiles))
}

// specVerifyShapes is the small startup graph set needed by n-gram
// verification, independent of the optional mixed-prefill graph frontier.
func specVerifyShapes(k int) []serveShape {
	if k <= 0 {
		return nil
	}
	var shapes []serveShape
	for _, rows := range mega.PadWidths(k + 1) {
		shapes = append(shapes, serveShape{rows: rows, outputs: rows, singles: rows})
	}
	return shapes
}

// specBatchVerifyShapes returns the CUDA graph shapes needed to verify up to
// slots concurrent speculative sequences with k drafts per sequence.
func specBatchVerifyShapes(k, slots int) []serveShape {
	if k <= 0 {
		return nil
	}
	if slots < 1 {
		slots = 1
	}
	maxRows := min(slots*(k+1), serveBatchVerifyRows)
	var shapes []serveShape
	for _, rows := range mega.PadWidths(maxRows) {
		shapes = append(shapes, serveShape{rows: rows, outputs: rows, singles: rows})
	}
	return shapes
}

// fp8DecodeWarmShapes returns the power-of-two decode graph shapes captured
// for FP8 serving steps when eager mode is disabled.
func fp8DecodeWarmShapes() []serveShape {
	widths := mega.PadWidths(serveDecodeRows)
	shapes := make([]serveShape, len(widths))
	for i, m := range widths {
		shapes[i] = serveShape{rows: m, outputs: m, singles: m}
	}
	return shapes
}

// shouldPreCaptureGraphs reports whether warmSettings should pre-capture the
// full warm shape set before activating next.
func shouldPreCaptureGraphs(next *servesettings.Snapshot) bool {
	return next != nil && next.Prefill.PreCaptureGraphs && !next.Prefill.Eager
}

// plannedWarmShapes returns the CUDA graph shapes that warmSettings should
// capture when transitioning to next. When initialAttach is true and
// pre-capture is disabled, newServeStepWithSettings has already captured any
// startup FP8 decode graphs, so warmSettings preserves existing graphs and
// captures nothing new.
func plannedWarmShapes(next *servesettings.Snapshot, fp8, tiled bool, slots int, initialAttach bool) (shapes []serveShape, preserveExisting bool) {
	if next == nil || next.Prefill.Eager {
		return nil, false
	}
	if shouldPreCaptureGraphs(next) {
		return settingsWarmShapes(next, tiled, slots), false
	}
	if initialAttach {
		return nil, true
	}
	if fp8 {
		return fp8DecodeWarmShapes(), false
	}
	return specVerifyShapes(next.Model.SpecNgram), false
}

// settingsWarmShapes covers every mixed-step shape within the configured
// prompt and cost budgets, plus opening prefill shapes across stepdesc.PadWidths.
// The actual row layout still decides which of these shapes it uses.
func settingsWarmShapes(next *servesettings.Snapshot, tiled bool, slots int) []serveShape {
	slots = min(serveDecodeRows, max(1, slots))
	seen := make(map[serveShape]bool)
	add := func(rows, outputs, singles int, tiles bool) {
		seen[serveShapeForCounts(rows, outputs, singles, tiles)] = true
	}
	for _, sh := range specVerifyShapes(next.Model.SpecNgram) {
		seen[sh] = true
	}
	policy := admissionPolicyFromSnapshot(next)
	for decode := 1; decode <= slots; decode++ {
		add(decode, decode, decode, false)
		available := min(next.Prefill.PromptRowsPerStep, serveMixedRows-decode)
		limit, _ := policy.promptRows(decode, available)
		for prompt := 1; prompt <= limit; prompt++ {
			rows := decode + prompt
			maxOutputs := decode + min(slots-decode, prompt)
			if !tiled {
				for _, outputs := range shapeWidths(decode, maxOutputs) {
					add(rows, outputs, rows, false)
				}
				continue
			}
			// A step without tiles has at most one prompt row per slot.
			if prompt <= slots-decode {
				for _, outputs := range shapeWidths(decode, maxOutputs) {
					add(rows, outputs, rows, false)
				}
			}
			if prompt < 2 {
				continue
			}
			// At least two prompt rows belong to a tile. Remaining rows may
			// be singleton tails; their exact count is bounded by slot count.
			maxSingles := decode + min(slots-decode, prompt-2)
			for _, outputs := range shapeWidths(decode, maxOutputs) {
				for _, singles := range shapeWidths(decode, maxSingles) {
					add(rows, outputs, singles, true)
				}
			}
		}
	}
	// Opening prefills with no leftover singleton tail (singles == 0 when
	// tiled) across all padded widths up to the chunk/burst frontier.
	for _, rows := range mega.PadWidths(max(next.Prefill.ChunkRows, next.Prefill.BurstPrefillTokens)) {
		for _, outputs := range shapeWidths(0, min(slots, rows)) {
			if !tiled {
				add(rows, outputs, rows, false)
				continue
			}
			if rows >= 2 {
				add(rows, outputs, 0, true)
			}
		}
	}
	// Prepare the full chunk/burst widths with every padded output count and
	// singleton-tail count; these are the wide burst frontier shapes.
	for _, rows := range []int{next.Prefill.ChunkRows, next.Prefill.BurstPrefillTokens} {
		for _, outputs := range shapeWidths(0, min(slots, rows)) {
			if !tiled {
				add(rows, outputs, rows, false)
				continue
			}
			for _, singles := range shapeWidths(0, min(slots, rows-2)) {
				add(rows, outputs, singles, true)
			}
		}
	}
	shapes := make([]serveShape, 0, len(seen))
	for sh := range seen {
		shapes = append(shapes, sh)
	}
	sort.Slice(shapes, func(i, j int) bool {
		a, b := shapes[i], shapes[j]
		if a.rows != b.rows {
			return a.rows < b.rows
		}
		if a.outputs != b.outputs {
			return a.outputs < b.outputs
		}
		if a.singles != b.singles {
			return a.singles < b.singles
		}
		return !a.tiles && b.tiles
	})
	return shapes
}

// shapeWidths returns distinct padded widths represented by [lo, hi].
func shapeWidths(lo, hi int) []int {
	var widths []int
	for n := lo; n <= hi; n++ {
		w := 0
		if n > 0 {
			w = mega.PadRows(n)
		}
		if len(widths) == 0 || widths[len(widths)-1] != w {
			widths = append(widths, w)
		}
	}
	return widths
}

// serveGraphSettingsChanged reports every setting that changes the warmed
// shape set or a captured kernel topology. Cost-model changes matter even
// when the absolute budget is unchanged, and disabling a budget widens it.
func serveGraphSettingsChanged(prev, next *servesettings.Snapshot) bool {
	if prev == nil {
		return true
	}
	p, q := prev.Prefill, next.Prefill
	if p.ChunkRows != q.ChunkRows || p.BurstPrefillTokens != q.BurstPrefillTokens || p.PromptRowsPerStep != q.PromptRowsPerStep || p.UntiledAttention != q.UntiledAttention || p.Eager != q.Eager || p.PreCaptureGraphs != q.PreCaptureGraphs {
		return true
	}
	a, b := prev.Scheduler, next.Scheduler
	if a.StepBudgetMS != b.StepBudgetMS || a.StepBudgetMult != b.StepBudgetMult || a.DecodeBaseMS != b.DecodeBaseMS || a.DecodeRowMS != b.DecodeRowMS || a.PromptRowMS != b.PromptRowMS {
		return true
	}
	return prev.Tracing.IKETEnabled != next.Tracing.IKETEnabled || prev.Tracing.IKETSubStages != next.Tracing.IKETSubStages || prev.Tracing.IKETGEMMTimestamps != next.Tracing.IKETGEMMTimestamps
}
