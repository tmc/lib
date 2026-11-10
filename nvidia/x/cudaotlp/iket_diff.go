package cudaotlp

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"sort"
	"strconv"

	"github.com/tmc/lib/nvidia/x/spanschema"
)

// IKETDiffSummary describes a differential trace built by [DiffIKETSpans].
type IKETDiffSummary struct {
	ArmA    string `json:"arm_a"`
	ArmB    string `json:"arm_b"`
	TraceID string `json:"trace_id"`

	// Matched, AOnly and BOnly count the nodes found in both arms, only in
	// arm A, and only in arm B. The root is not counted.
	Matched int `json:"matched"`
	AOnly   int `json:"a_only"`
	BOnly   int `json:"b_only"`

	// Nodes lists one entry per emitted span in emission (pre-) order,
	// the root first.
	Nodes []IKETDiffNode `json:"nodes"`
}

// IKETDiffNode compares one structural node of two IKET traces.
type IKETDiffNode struct {
	// Path names the node by its ancestors' alignment keys, joined by "/":
	// session, step, layer, kernel (its kernel.op when set), stage and
	// sub-stage. A key repeated among siblings gets a "#N" suffix from its
	// second occurrence on.
	Path string `json:"path"`

	// Level is root, session, step, layer, kernel, stage, sub_stage, or the
	// source span_kind for other spans.
	Level string `json:"level"`

	// Status is "both", "a_only" or "b_only".
	Status string `json:"status"`

	// ADurNs and BDurNs are the node's duration in each arm, zero when the
	// arm lacks the node. A stage or sub-stage duration is the p50 over the
	// warps that recorded it. DeltaNs is BDurNs - ADurNs.
	ADurNs  int64 `json:"a_dur_ns"`
	BDurNs  int64 `json:"b_dur_ns"`
	DeltaNs int64 `json:"delta_ns"`

	// SpeedupX is ADurNs / BDurNs, or zero unless both are positive.
	SpeedupX float64 `json:"speedup_x,omitempty"`

	// AGapNs and BGapNs are the inter-step time each arm excludes from a
	// session's duration: its span length minus the sum of its steps,
	// clamped at zero. The root's is the sum over its sessions. They are
	// zero for nodes without step children.
	AGapNs int64 `json:"a_gap_ns,omitempty"`
	BGapNs int64 `json:"b_gap_ns,omitempty"`
}

// DiffIKETSpans aligns two 6-level IKET span trees (session, step, layer,
// kernel, iket_depth=0 stage, iket_depth=1 sub-stage), such as the JSONL
// written by llama-infer's IKET export, and returns one differential trace
// named "llama_infer.diff.<armAName>_vs_<armBName>".
//
// Nodes align by structural path. A kernel span's alignment key is its
// kernel.op attribute when set, so ServeRMSNorm in one arm and ServeRMSNormFP8
// in the other both align as input_norm; other spans align by name. The
// per-warp iket_stage spans with one name under one parent merge into a
// single node whose duration is their p50, with p99, max, warp count, warp
// skew (max - min) and straggler warp recorded per arm.
//
// A node with step children (span_kind step or prefill), such as the
// capture session, is measured as the sum of its steps' durations, not its
// span length: a session runs from prefill start to the last decode end, so
// its span also holds the host time between steps (trace drain, export,
// first-run graph capture). The span length minus the step sum, clamped at
// zero, is reported as diff.a_gap_ns and diff.b_gap_ns. The synthetic root
// measures its extent with each session's span length replaced by its step
// sum, and its gap fields are the sum of its sessions'.
//
// Every emitted span carries diff.* attributes comparing the arms. Its
// length is arm B's span length, or arm A's for a node arm B lacks. Spans keep arm
// B's timeline; a node only arm A has is placed at its offset within its
// parent in arm A. The trace and span IDs are derived from the inputs, so
// the same inputs give the same output; the trace ID also hashes
// the core vocabulary version, [spanschema.Version], and the comparison
// method, so a trace built under another vocabulary or method gets a new ID.
func DiffIKETSpans(armAName string, spansA []Span, armBName string, spansB []Span) ([]Span, *IKETDiffSummary, error) {
	if armAName == "" || armBName == "" {
		return nil, nil, errors.New("cudaotlp: iket diff: empty arm name")
	}
	if armAName == armBName {
		return nil, nil, fmt.Errorf("cudaotlp: iket diff: both arms named %q", armAName)
	}
	treeA, err := buildIKETDiffTree(spansA)
	if err != nil {
		return nil, nil, fmt.Errorf("cudaotlp: iket diff: arm %s: %w", armAName, err)
	}
	treeB, err := buildIKETDiffTree(spansB)
	if err != nil {
		return nil, nil, fmt.Errorf("cudaotlp: iket diff: arm %s: %w", armBName, err)
	}

	o := defaultIKETDiffOptions
	d := &iketDiffer{
		armA:    armAName,
		armB:    armBName,
		opts:    o,
		traceID: iketDiffTraceID(spanschema.Version, o, armAName, spansA, armBName, spansB),
	}
	d.summary = &IKETDiffSummary{ArmA: armAName, ArmB: armBName, TraceID: d.traceID}

	rootA, rootB := iketDiffRoot(treeA, o), iketDiffRoot(treeB, o)
	rootName := "llama_infer.diff." + armAName + "_vs_" + armBName
	rootA.name, rootB.name = rootName, rootName
	d.emit(rootA, rootB, "", "", rootB.start, 0, 0, true)
	return d.spans, d.summary, nil
}

// An iketDiffNode is one structural node of an arm's span tree.
type iketDiffNode struct {
	kind  string
	level string
	key   string // alignment key among siblings, with any #N suffix
	name  string
	spans []*Span // the merged per-warp spans of a stage; else one span
	start uint64
	end   uint64 // set for the synthetic root only

	// children sorted by start time.
	children []*iketDiffNode
}

func buildIKETDiffTree(spans []Span) ([]*iketDiffNode, error) {
	if len(spans) == 0 {
		return nil, ErrEmptyOTLPBatch
	}
	byID := make(map[string]*Span, len(spans))
	for i := range spans {
		s := &spans[i]
		if s.SpanID == "" {
			return nil, fmt.Errorf("span %q has no span_id", s.Name)
		}
		if byID[s.SpanID] != nil {
			return nil, fmt.Errorf("duplicate span_id %s", s.SpanID)
		}
		if s.End < s.Start {
			return nil, fmt.Errorf("%w: span %q end %d < start %d", ErrInvertedStageSpan, s.Name, s.End, s.Start)
		}
		byID[s.SpanID] = s
	}
	children := make(map[string][]*Span)
	var roots []*Span
	for i := range spans {
		s := &spans[i]
		if s.ParentID == "" || byID[s.ParentID] == nil {
			roots = append(roots, s)
			continue
		}
		children[s.ParentID] = append(children[s.ParentID], s)
	}
	visited := 0
	var group func(members []*Span) []*iketDiffNode
	group = func(members []*Span) []*iketDiffNode {
		var kids []*Span
		for _, m := range members {
			kids = append(kids, children[m.SpanID]...)
		}
		sort.SliceStable(kids, func(i, j int) bool { return kids[i].Start < kids[j].Start })
		var nodes []*iketDiffNode
		stages := make(map[string]*iketDiffNode)
		seen := make(map[string]int)
		for _, s := range kids {
			visited++
			kind := attrString(s.Attrs, "span_kind")
			if kind == SpanKindIKETStage {
				if n := stages[s.Name]; n != nil {
					n.spans = append(n.spans, s)
					continue
				}
			}
			label := s.Name
			if op := attrString(s.Attrs, "kernel.op"); kind == SpanKindKernel && op != "" {
				label = op
			}
			key := label
			if n := seen[kind+"\x00"+label]; n > 0 {
				key += "#" + strconv.Itoa(n)
			}
			seen[kind+"\x00"+label]++
			n := &iketDiffNode{kind: kind, level: iketDiffLevel(s), key: key, name: s.Name, spans: []*Span{s}, start: s.Start}
			if kind == SpanKindIKETStage {
				stages[s.Name] = n
			}
			nodes = append(nodes, n)
		}
		for _, n := range nodes {
			n.children = group(n.spans)
		}
		return nodes
	}
	sort.SliceStable(roots, func(i, j int) bool { return roots[i].Start < roots[j].Start })
	// Roots group as the children of a parent whose span ID no span uses.
	const rootID = "\x00root"
	children[rootID] = roots
	nodes := group([]*Span{{SpanID: rootID}})
	if visited != len(spans) {
		return nil, fmt.Errorf("%d of %d spans unreachable from a root (parent_id cycle)", len(spans)-visited, len(spans))
	}
	return nodes, nil
}

// iketDiffOptions is the comparison method of DiffIKETSpans. The trace ID
// hashes it, so a change of method gives a new trace rather than one that
// merges with the old in a trace store.
type iketDiffOptions struct {
	stagePercentile int  // a merged stage's duration: this percentile over its warps
	stepSum         bool // measure a node with step children as its step sum
}

var defaultIKETDiffOptions = iketDiffOptions{stagePercentile: 50, stepSum: true}

// iketDiffRoot returns a synthetic node spanning an arm's root nodes.
func iketDiffRoot(roots []*iketDiffNode, o iketDiffOptions) *iketDiffNode {
	r := &iketDiffNode{kind: SpanKindIKETDiff, level: "root", children: roots, start: math.MaxUint64}
	for _, n := range roots {
		st := n.stats(o)
		r.start = min(r.start, n.start)
		r.end = max(r.end, n.start+uint64(st.wall))
	}
	return r
}

func iketDiffLevel(s *Span) string {
	switch kind := attrString(s.Attrs, "span_kind"); kind {
	case SpanKindCapture:
		return "session"
	case SpanKindStep, SpanKindPrefill:
		return "step"
	case SpanKindLayer:
		return "layer"
	case SpanKindKernel:
		return "kernel"
	case SpanKindIKETStage:
		if d, ok := attrFloat(s.Attrs, "iket_depth"); ok && d > 0 {
			return "sub_stage"
		}
		return "stage"
	case "":
		return "span"
	default:
		return kind
	}
}

// iketDiffStats is one arm's measurement of a node.
type iketDiffStats struct {
	dur       int64 // compared duration: p50 for a stage, step sum for a session
	wall      int64 // emitted span length
	gap       int64 // wall - step sum, clamped at zero; set when hasGap
	hasGap    bool
	p99, max  int64 // stages only
	warps     int   // stages only
	skew      int64
	hasSkew   bool
	tflops    float64
	straggler *Span // stages only: the warp with the longest duration
}

func (n *iketDiffNode) isStage() bool { return n.kind == SpanKindIKETStage }

func (n *iketDiffNode) stats(o iketDiffOptions) iketDiffStats {
	if n.kind == SpanKindIKETDiff {
		// Each session counts its step sum in place of its span length.
		st := iketDiffStats{wall: int64(n.end - n.start)}
		st.dur = st.wall
		for _, c := range n.children {
			if cs := c.stats(o); cs.hasGap {
				st.dur += cs.dur - cs.wall
				st.gap += cs.gap
				st.hasGap = true
			}
		}
		return st
	}
	if !n.isStage() {
		s := n.spans[0]
		st := iketDiffStats{dur: int64(s.End - s.Start)}
		st.wall = st.dur
		var steps int64
		for _, c := range n.children {
			if o.stepSum && c.level == "step" {
				steps += c.stats(o).wall
				st.hasGap = true
			}
		}
		if st.hasGap {
			st.dur = steps
			st.gap = max(st.wall-steps, 0)
		}
		for _, k := range []string{"iket.max_warp_skew_ns", "layer.max_warp_skew_ns", "step.max_warp_skew_ns"} {
			if v, ok := attrFloat(s.Attrs, k); ok {
				st.skew, st.hasSkew = int64(v), true
				break
			}
		}
		for _, k := range []string{"gemm.achieved_tflops", "layer.achieved_tflops", "step.achieved_tflops"} {
			if v, ok := attrFloat(s.Attrs, k); ok && v > 0 {
				st.tflops = v
				break
			}
		}
		return st
	}
	durs := make([]int64, len(n.spans))
	st := iketDiffStats{warps: len(n.spans), hasSkew: true}
	for i, s := range n.spans {
		durs[i] = int64(s.End - s.Start)
		if st.straggler == nil || durs[i] > int64(st.straggler.End-st.straggler.Start) {
			st.straggler = s
		}
	}
	sort.Slice(durs, func(i, j int) bool { return durs[i] < durs[j] })
	last := len(durs) - 1
	st.dur = durs[last*o.stagePercentile/100]
	st.wall = st.dur
	st.p99 = durs[last*99/100]
	st.max = durs[last]
	st.skew = durs[last] - durs[0]
	return st
}

type iketDiffer struct {
	armA, armB string
	opts       iketDiffOptions
	traceID    string
	spans      []Span
	summary    *IKETDiffSummary
}

// emit appends the span comparing a and b (either may be nil) and then its
// children. parentStart is the emitted parent's start; parentA and parentB
// are the start times of the parent node in each arm.
func (d *iketDiffer) emit(a, b *iketDiffNode, parentID, parentPath string, parentStart, parentA, parentB uint64, root bool) {
	def, status := b, "both"
	switch {
	case a == nil:
		status = "b_only"
		d.summary.BOnly++
	case b == nil:
		def, status = a, "a_only"
		d.summary.AOnly++
	case !root:
		d.summary.Matched++
	}
	start := parentStart
	if !root {
		off := int64(def.start) - int64(parentB)
		if def == a {
			off = int64(a.start) - int64(parentA)
		}
		if off > 0 {
			start += uint64(off)
		}
	}
	path := def.key
	if root {
		path = def.name
	} else if parentPath != "" {
		path = parentPath + "/" + def.key
	}
	spanID := DeterministicSpanID(d.traceID, "iket_diff", path)

	var sa, sb iketDiffStats
	if a != nil {
		sa = a.stats(d.opts)
	}
	if b != nil {
		sb = b.stats(d.opts)
	}
	attrs := map[string]any{
		"span_kind":            def.kind,
		"cuda.hierarchy_level": def.level,
		"diff.arm_a":           d.armA,
		"diff.arm_b":           d.armB,
		"diff.path":            path,
		"diff.status":          status,
		"diff.a_dur_ns":        sa.dur,
		"diff.b_dur_ns":        sb.dur,
		"diff.delta_ns":        sb.dur - sa.dur,
		"diff.regression":      sb.dur > sa.dur,
	}
	if root {
		attrs["synthetic_timeline"] = true
	}
	if !root {
		for _, k := range []string{"phase", "layer.index", "layer.section", "kernel.op", "kernel.role", "kernel.category", "stage_name", "iket_depth", "parent_stage"} {
			if v, ok := def.spans[0].Attrs[k]; ok {
				attrs[k] = v
			}
		}
		if a != nil {
			attrs["diff.a_span_name"] = a.name
		}
		if b != nil {
			attrs["diff.b_span_name"] = b.name
		}
	}
	if sa.dur > 0 {
		attrs["diff.delta_pct"] = float64(sb.dur-sa.dur) / float64(sa.dur) * 100
	}
	var speedup float64
	if sa.dur > 0 && sb.dur > 0 {
		speedup = float64(sa.dur) / float64(sb.dur)
		attrs["diff.speedup_x"] = speedup
	}
	if sa.hasGap {
		attrs["diff.a_gap_ns"] = sa.gap
	}
	if sb.hasGap {
		attrs["diff.b_gap_ns"] = sb.gap
	}
	if sa.hasSkew {
		attrs["diff.a_warp_skew_ns"] = sa.skew
	}
	if sb.hasSkew {
		attrs["diff.b_warp_skew_ns"] = sb.skew
	}
	if sa.hasSkew && sb.hasSkew {
		attrs["diff.skew_delta_ns"] = sb.skew - sa.skew
	}
	if sa.tflops > 0 {
		attrs["diff.a_tflops"] = sa.tflops
	}
	if sb.tflops > 0 {
		attrs["diff.b_tflops"] = sb.tflops
	}
	if sa.tflops > 0 && sb.tflops > 0 {
		attrs["diff.tflops_ratio"] = sb.tflops / sa.tflops
	}
	if def.isStage() {
		if a != nil {
			attrs["diff.a_p99_ns"] = sa.p99
			attrs["diff.a_max_ns"] = sa.max
			attrs["diff.a_warps"] = sa.warps
			if v, ok := attrFloat(sa.straggler.Attrs, "warp_id"); ok {
				attrs["diff.a_straggler_warp_id"] = int64(v)
			}
			if v, ok := attrFloat(sa.straggler.Attrs, "sm_id"); ok {
				attrs["diff.a_straggler_sm_id"] = int64(v)
			}
		}
		if b != nil {
			attrs["diff.b_p99_ns"] = sb.p99
			attrs["diff.b_max_ns"] = sb.max
			attrs["diff.b_warps"] = sb.warps
			if v, ok := attrFloat(sb.straggler.Attrs, "warp_id"); ok {
				attrs["diff.b_straggler_warp_id"] = int64(v)
			}
			if v, ok := attrFloat(sb.straggler.Attrs, "sm_id"); ok {
				attrs["diff.b_straggler_sm_id"] = int64(v)
			}
		}
		if a != nil && b != nil {
			attrs["diff.max_delta_ns"] = sb.max - sa.max
		}
	}

	dur := sb.wall
	if b == nil {
		dur = sa.wall
	}
	d.spans = append(d.spans, Span{
		TraceID:  d.traceID,
		SpanID:   spanID,
		ParentID: parentID,
		Name:     def.name,
		Start:    start,
		End:      start + uint64(max(dur, 0)),
		Attrs:    attrs,
	})
	d.summary.Nodes = append(d.summary.Nodes, IKETDiffNode{
		Path:     path,
		Level:    def.level,
		Status:   status,
		ADurNs:   sa.dur,
		BDurNs:   sb.dur,
		DeltaNs:  sb.dur - sa.dur,
		SpeedupX: speedup,
		AGapNs:   sa.gap,
		BGapNs:   sb.gap,
	})

	var aStart, bStart uint64
	var aKids, bKids []*iketDiffNode
	if a != nil {
		aStart, aKids = a.start, a.children
	}
	if b != nil {
		bStart, bKids = b.start, b.children
	}
	type pair struct {
		a, b  *iketDiffNode
		start uint64
	}
	var pairs []pair
	index := make(map[string]int)
	for _, n := range bKids {
		index[n.kind+"\x00"+n.key] = len(pairs)
		pairs = append(pairs, pair{b: n, start: start + iketDiffOffset(n.start, bStart)})
	}
	for _, n := range aKids {
		if i, ok := index[n.kind+"\x00"+n.key]; ok {
			pairs[i].a = n
			continue
		}
		pairs = append(pairs, pair{a: n, start: start + iketDiffOffset(n.start, aStart)})
	}
	sort.SliceStable(pairs, func(i, j int) bool { return pairs[i].start < pairs[j].start })
	childPath := path
	if root {
		childPath = ""
	}
	for _, p := range pairs {
		d.emit(p.a, p.b, spanID, childPath, start, aStart, bStart, false)
	}
}

func iketDiffOffset(t, base uint64) uint64 {
	if t < base {
		return 0
	}
	return t - base
}

// iketDiffTraceID derives a trace ID from the schema version, the
// comparison options, the arm names, and the trace IDs, span IDs and times
// of the input spans.
func iketDiffTraceID(version string, o iketDiffOptions, armA string, spansA []Span, armB string, spansB []Span) string {
	h := sha256.New()
	fmt.Fprintf(h, "%s\x00%+v\x00", version, o)
	for _, arm := range []struct {
		name  string
		spans []Span
	}{{armA, spansA}, {armB, spansB}} {
		fmt.Fprintf(h, "%s\x00%d\x00", arm.name, len(arm.spans))
		for _, s := range arm.spans {
			fmt.Fprintf(h, "%s/%s/%d/%d\x00", s.TraceID, s.SpanID, s.Start, s.End)
		}
	}
	sum := h.Sum(nil)
	return hex.EncodeToString(sum[:16])
}

// attrFloat returns a numeric attribute, whether it was decoded from JSON
// (json.Number or float64) or set by Go code.
func attrFloat(attrs map[string]any, key string) (float64, bool) {
	switch v := attrs[key].(type) {
	case json.Number:
		f, err := v.Float64()
		return f, err == nil
	case float64:
		return v, true
	case float32:
		return float64(v), true
	case int:
		return float64(v), true
	case int64:
		return float64(v), true
	case int32:
		return float64(v), true
	case uint64:
		return float64(v), true
	case uint32:
		return float64(v), true
	case uint:
		return float64(v), true
	}
	return 0, false
}
