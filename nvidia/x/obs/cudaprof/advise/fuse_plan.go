package advise

import (
	"fmt"
	"io"
	"slices"
	"sort"
	"strings"
	"text/tabwriter"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

const (
	// DataflowAdjacentUnverified marks a fusion candidate discovered solely from
	// stream/graph kernel adjacency. CUPTI kernel activity records carry no
	// buffer pointers, so adjacency does not prove producer-consumer dataflow.
	DataflowAdjacentUnverified = "adjacent, dataflow unverified"

	// DataflowPointerVerified marks a fusion candidate where every adjacent pair
	// in the chain carries matching buffer pointer evidence.
	DataflowPointerVerified = "pointer-overlap verified"

	// FusePlanCaveat documents the CUPTI dataflow limitation on every report.
	FusePlanCaveat = "CUPTI kernel records carry no buffer pointers; adjacency does not prove producer-consumer dataflow. Verify tensor dependencies and measure A/B wall-clock time before fusing."

	// defaultLaunchOverheadNs is the fallback per-launch overhead estimate (2 us)
	// used when inter-kernel gaps are zero or timestamps are absent.
	defaultLaunchOverheadNs = int64(2_000)

	// memoryRoundTripSavingsFraction is a conservative modeled fraction of kernel
	// runtime attributable to eliminated intermediate DRAM traffic in memory-bound
	// fusible chains when hardware byte counters are absent.
	memoryRoundTripSavingsFraction = 0.25
)

// FusePlanOptions configures AnalyzeFusePlan and AnalyzeFusePlanRecords.
type FusePlanOptions struct {
	// Keep, when non-nil, filters activities to those whose [start, end]
	// interval falls inside the selected window.
	Keep func(start, end int64) bool

	// Top caps the number of ranked candidates returned. Zero or negative returns
	// all discovered candidates.
	Top int

	// MaxRecords and JournalBytes bound journal decoding in AnalyzeFusePlan.
	// Zero uses the timeline package defaults.
	MaxRecords   int64
	JournalBytes int64
}

// FuseCandidate is one ranked adjacent fusible kernel chain discovered on a
// stream or inside a CUDA graph replay.
type FuseCandidate struct {
	Rank                        int      `json:"rank"`
	Scope                       string   `json:"scope,omitempty"`
	ScopeSource                 string   `json:"scope_source,omitempty"`
	Kernels                     []string `json:"kernels"`
	Categories                  []string `json:"categories"`
	Pattern                     string   `json:"pattern"`
	ChainLen                    int      `json:"chain_len"`
	Occurrences                 int      `json:"occurrences"`
	LaunchReduction             int      `json:"launch_reduction"`
	TotalKernelNanos            int64    `json:"total_kernel_ns"`
	GapEliminationNanos         int64    `json:"gap_elimination_ns"`
	EstimatedLaunchSavingsNanos int64    `json:"estimated_launch_savings_ns"`
	EstimatedMemorySavingsNanos int64    `json:"estimated_memory_savings_ns"`
	EstimatedTotalSavingsNanos  int64    `json:"estimated_total_savings_ns"`
	DataflowStatus              string   `json:"dataflow_status"`
	Streams                     []uint32 `json:"streams,omitempty"`
	GraphIDs                    []uint32 `json:"graph_ids,omitempty"`
}

// FusePlanReport is the output of AnalyzeFusePlan and AnalyzeFusePlanRecords.
type FusePlanReport struct {
	Caveat                     string          `json:"caveat"`
	TotalKernels               int             `json:"total_kernels"`
	CandidateCount             int             `json:"candidate_count"`
	TotalLaunchReduction       int             `json:"total_launch_reduction"`
	TotalGapEliminationNanos   int64           `json:"total_gap_elimination_ns"`
	TotalEstimatedSavingsNanos int64           `json:"total_estimated_savings_ns"`
	Candidates                 []FuseCandidate `json:"candidates"`
}

// fuseEvent is a normalized timeline activity prepared for chain scanning.
type fuseEvent struct {
	streamKey   timeline.StreamKey
	name        string
	subtype     string
	start       int64
	end         int64
	durationNs  int64
	correlation uint32
	graphID     uint32
	buffer      string
	scope       string
	scopeSource string
	order       int
}

// AnalyzeFusePlan scans a capture's ordered stream and CUDA graph kernel
// sequences for adjacent fusible chains.
func AnalyzeFusePlan(cap *obsprofcore.Capture, opts FusePlanOptions) (*FusePlanReport, error) {
	if cap == nil {
		return &FusePlanReport{
			Caveat:     FusePlanCaveat,
			Candidates: []FuseCandidate{},
		}, nil
	}
	journals, err := timeline.Journals(cap)
	if err == nil && len(journals) > 0 {
		maxRecs := opts.MaxRecords
		if maxRecs <= 0 {
			maxRecs = timeline.MaxRecords
		}
		maxBytes := opts.JournalBytes
		if maxBytes <= 0 {
			maxBytes = obsprofcore.MaxCaptureInputBytes
		}
		records, err := timeline.Decode(journals, maxRecs, maxBytes)
		if err != nil {
			return nil, fmt.Errorf("fuse-plan: decode journals: %w", err)
		}
		return AnalyzeFusePlanRecords(records, opts), nil
	}

	// Fallback for pprof-only or JSON-activity captures without journals.
	byStream, _ := timeline.EventsByStream(cap)
	var events []fuseEvent
	order := 0
	for sk, list := range byStream {
		for _, ev := range list {
			start := int64(ev.Start)
			end := int64(ev.End)
			if opts.Keep != nil && !opts.Keep(start, end) {
				continue
			}
			dur := int64(ev.DurationNs)
			if dur == 0 && end > start {
				dur = end - start
			}
			events = append(events, fuseEvent{
				streamKey:   sk,
				name:        ev.Name,
				subtype:     ev.Subtype,
				start:       start,
				end:         end,
				durationNs:  dur,
				correlation: ev.Correlation,
				graphID:     ev.GraphID,
				buffer:      ev.Buffer,
				order:       order,
			})
			order++
		}
	}
	return analyzeFuseEvents(events, opts.Top), nil
}

// AnalyzeFusePlanRecords scans decoded journal records for adjacent fusible
// kernel chains, preserving capture-time module scopes (such as
// model.layers.N#k) when available.
func AnalyzeFusePlanRecords(records timeline.Records, opts FusePlanOptions) *FusePlanReport {
	var originMap *timeline.GraphOriginMap
	hasGraphs := false
	for _, a := range records.Activities {
		if a.GraphID != 0 {
			hasGraphs = true
			break
		}
	}
	if hasGraphs {
		originMap = timeline.BuildGraphOriginMapFromRecords(records)
	}

	rangesByThread := make(map[uint32][]timeline.Range)
	for _, r := range records.Ranges {
		if r.End > r.Start {
			rangesByThread[r.Thread] = append(rangesByThread[r.Thread], r)
		}
	}
	for tid := range rangesByThread {
		sort.Slice(rangesByThread[tid], func(i, j int) bool {
			if rangesByThread[tid][i].Start != rangesByThread[tid][j].Start {
				return rangesByThread[tid][i].Start < rangesByThread[tid][j].Start
			}
			return rangesByThread[tid][i].End > rangesByThread[tid][j].End
		})
	}
	allRanges := slices.Clone(records.Ranges)
	sort.Slice(allRanges, func(i, j int) bool {
		if allRanges[i].Start != allRanges[j].Start {
			return allRanges[i].Start < allRanges[j].Start
		}
		return allRanges[i].End > allRanges[j].End
	})

	type replayKey struct {
		journal string
		graphID uint32
		corr    uint32
	}
	replayIndex := make(map[replayKey]int)

	events := make([]fuseEvent, 0, len(records.Activities))
	for i, a := range records.Activities {
		if opts.Keep != nil && !opts.Keep(a.Start, a.End) {
			continue
		}
		sub := strings.ToLower(a.Subtype)
		if sub == "" {
			sub = "kernel"
		}
		var scope, scopeSource string
		if sub == "kernel" {
			if a.GraphID != 0 && originMap != nil {
				rk := replayKey{journal: a.Journal, graphID: a.GraphID, corr: a.Correlation}
				nidx := replayIndex[rk]
				replayIndex[rk] = nidx + 1
				if stack, _, src := originMap.AttributeActivity(a, nidx); len(stack) > 0 && src != timeline.KernelAttributionUnattributed {
					scope = stack[len(stack)-1]
					scopeSource = src
				}
			}
			if scope == "" && a.Correlation != 0 && len(allRanges) > 0 {
				if api, ok := records.APIs[a.Correlation]; ok {
					if name := innermostRangeAt(rangesByThread[api.Thread], api.Start); name != "" {
						scope = name
						scopeSource = "nvtx"
					} else if name := innermostRangeAt(allRanges, api.Start); name != "" {
						scope = name
						scopeSource = "nvtx"
					}
				}
			}
			if scope == "" && a.GraphID != 0 {
				scope = fmt.Sprintf("graph:%d", a.GraphID)
				scopeSource = "graph"
			}
		}

		dur := int64(0)
		if a.End > a.Start {
			dur = a.End - a.Start
		}
		events = append(events, fuseEvent{
			streamKey: timeline.StreamKey{
				Journal: a.Journal,
				Device:  a.Device,
				Stream:  a.Stream,
			},
			name:        a.Name,
			subtype:     sub,
			start:       a.Start,
			end:         a.End,
			durationNs:  dur,
			correlation: a.Correlation,
			graphID:     a.GraphID,
			scope:       scope,
			scopeSource: scopeSource,
			order:       i,
		})
	}
	return analyzeFuseEvents(events, opts.Top)
}

func innermostRangeAt(ranges []timeline.Range, ts int64) string {
	var best string
	var bestSpan int64 = -1
	for _, r := range ranges {
		if r.Start > ts {
			break
		}
		if r.End <= ts {
			continue
		}
		span := r.End - r.Start
		if bestSpan < 0 || span <= bestSpan {
			bestSpan = span
			best = r.Name
		}
	}
	return best
}

func analyzeFuseEvents(events []fuseEvent, top int) *FusePlanReport {
	report := &FusePlanReport{
		Caveat:     FusePlanCaveat,
		Candidates: []FuseCandidate{},
	}
	if len(events) == 0 {
		return report
	}

	byStream := make(map[timeline.StreamKey][]fuseEvent)
	for _, ev := range events {
		sub := strings.ToLower(ev.subtype)
		if sub == "" || sub == "kernel" {
			report.TotalKernels++
		}
		byStream[ev.streamKey] = append(byStream[ev.streamKey], ev)
	}

	keys := make([]timeline.StreamKey, 0, len(byStream))
	for k := range byStream {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool {
		return timeline.CompareStreamKey(keys[i], keys[j]) < 0
	})

	type chainAgg struct {
		scope          string
		scopeSource    string
		kernels        []string
		categories     []string
		occurrences    int
		totalKernelNs  int64
		totalGapNs     int64
		pointerAll     bool
		streams        map[uint32]bool
		graphIDs       map[uint32]bool
	}
	aggs := make(map[string]*chainAgg)

	flushChain := func(chain []fuseEvent, cats []string) {
		if len(chain) < 2 {
			return
		}
		scope := chain[0].scope
		scopeSource := chain[0].scopeSource
		names := make([]string, len(chain))
		var durSum, gapSum int64
		pointerVerified := true
		for i, ev := range chain {
			names[i] = ev.name
			durSum += ev.durationNs
			if i > 0 {
				if ev.start > chain[i-1].end && chain[i-1].end > 0 {
					gapSum += ev.start - chain[i-1].end
				}
				if ev.buffer == "" || chain[i-1].buffer == "" || ev.buffer != chain[i-1].buffer {
					pointerVerified = false
				}
			}
		}

		aggKey := scope + "\x00" + strings.Join(names, "\x00")
		agg := aggs[aggKey]
		if agg == nil {
			agg = &chainAgg{
				scope:       scope,
				scopeSource: scopeSource,
				kernels:     names,
				categories:  slices.Clone(cats),
				pointerAll:  pointerVerified,
				streams:     make(map[uint32]bool),
				graphIDs:    make(map[uint32]bool),
			}
			aggs[aggKey] = agg
		}
		agg.occurrences++
		agg.totalKernelNs += durSum
		agg.totalGapNs += gapSum
		if !pointerVerified {
			agg.pointerAll = false
		}
		agg.streams[chain[0].streamKey.Stream] = true
		if chain[0].graphID != 0 {
			agg.graphIDs[chain[0].graphID] = true
		}
	}

	for _, sk := range keys {
		list := byStream[sk]
		sort.SliceStable(list, func(i, j int) bool {
			if list[i].start != list[j].start {
				return list[i].start < list[j].start
			}
			if list[i].end != list[j].end {
				return list[i].end < list[j].end
			}
			return list[i].order < list[j].order
		})

		var chain []fuseEvent
		var cats []string
		for _, ev := range list {
			if isFuseBarrier(ev) {
				flushChain(chain, cats)
				chain = chain[:0]
				cats = cats[:0]
				continue
			}
			cat, ok := classifyFusibleKernel(ev.name)
			if !ok {
				flushChain(chain, cats)
				chain = chain[:0]
				cats = cats[:0]
				continue
			}
			if len(chain) > 0 {
				prev := chain[len(chain)-1]
				// Never bridge across graph boundaries, separate graph replays,
				// or distinct attributed scopes.
				if ev.graphID != prev.graphID ||
					(ev.graphID != 0 && ev.correlation != prev.correlation) ||
					(ev.scope != "" && prev.scope != "" && ev.scope != prev.scope) {
					flushChain(chain, cats)
					chain = chain[:0]
					cats = cats[:0]
				}
			}
			chain = append(chain, ev)
			cats = append(cats, cat)
		}
		flushChain(chain, cats)
	}

	candidates := make([]FuseCandidate, 0, len(aggs))
	for _, agg := range aggs {
		chainLen := len(agg.kernels)
		launchRed := (chainLen - 1) * agg.occurrences
		estLaunch := agg.totalGapNs
		if estLaunch == 0 {
			estLaunch = int64(launchRed) * defaultLaunchOverheadNs
		}
		estMem := int64(float64(agg.totalKernelNs) * memoryRoundTripSavingsFraction * float64(chainLen-1) / float64(chainLen))
		estTotal := estLaunch + estMem

		status := DataflowAdjacentUnverified
		if agg.pointerAll {
			status = DataflowPointerVerified
		}

		streams := make([]uint32, 0, len(agg.streams))
		for s := range agg.streams {
			streams = append(streams, s)
		}
		sort.Slice(streams, func(i, j int) bool { return streams[i] < streams[j] })

		graphIDs := make([]uint32, 0, len(agg.graphIDs))
		for g := range agg.graphIDs {
			graphIDs = append(graphIDs, g)
		}
		sort.Slice(graphIDs, func(i, j int) bool { return graphIDs[i] < graphIDs[j] })

		c := FuseCandidate{
			Scope:                       agg.scope,
			ScopeSource:                 agg.scopeSource,
			Kernels:                     agg.kernels,
			Categories:                  agg.categories,
			Pattern:                     "[" + strings.Join(agg.kernels, " -> ") + "]",
			ChainLen:                    chainLen,
			Occurrences:                 agg.occurrences,
			LaunchReduction:             launchRed,
			TotalKernelNanos:            agg.totalKernelNs,
			GapEliminationNanos:         agg.totalGapNs,
			EstimatedLaunchSavingsNanos: estLaunch,
			EstimatedMemorySavingsNanos: estMem,
			EstimatedTotalSavingsNanos:  estTotal,
			DataflowStatus:              status,
			Streams:                     streams,
			GraphIDs:                    graphIDs,
		}
		candidates = append(candidates, c)
		report.TotalLaunchReduction += launchRed
		report.TotalGapEliminationNanos += agg.totalGapNs
		report.TotalEstimatedSavingsNanos += estTotal
	}

	sort.Slice(candidates, func(i, j int) bool {
		a, b := candidates[i], candidates[j]
		if a.EstimatedTotalSavingsNanos != b.EstimatedTotalSavingsNanos {
			return a.EstimatedTotalSavingsNanos > b.EstimatedTotalSavingsNanos
		}
		if a.LaunchReduction != b.LaunchReduction {
			return a.LaunchReduction > b.LaunchReduction
		}
		if a.GapEliminationNanos != b.GapEliminationNanos {
			return a.GapEliminationNanos > b.GapEliminationNanos
		}
		if a.TotalKernelNanos != b.TotalKernelNanos {
			return a.TotalKernelNanos > b.TotalKernelNanos
		}
		if a.Scope != b.Scope {
			return a.Scope < b.Scope
		}
		return a.Pattern < b.Pattern
	})

	report.CandidateCount = len(candidates)
	if top > 0 && len(candidates) > top {
		candidates = candidates[:top]
	}
	for i := range candidates {
		candidates[i].Rank = i + 1
	}
	report.Candidates = candidates
	return report
}

// isFuseBarrier reports whether ev is a collective, synchronization, memory
// transfer, or non-kernel activity that a fusion chain must never cross.
func isFuseBarrier(ev fuseEvent) bool {
	sub := strings.ToLower(ev.subtype)
	if sub != "" && sub != "kernel" {
		return true
	}
	low := strings.ToLower(ev.name)
	if isFuseCollectiveName(low) {
		return true
	}
	return strings.Contains(low, "synchroniz") ||
		strings.Contains(low, "barrier") ||
		strings.Contains(low, "memcpy") ||
		strings.Contains(low, "memset")
}

func isFuseCollectiveName(low string) bool {
	if commKindName(low) != "" {
		return true
	}
	return strings.Contains(low, "nccl") ||
		strings.Contains(low, "allreduce") ||
		strings.Contains(low, "all_reduce") ||
		strings.Contains(low, "allgather") ||
		strings.Contains(low, "all_gather") ||
		strings.Contains(low, "reducescatter") ||
		strings.Contains(low, "reduce_scatter") ||
		strings.Contains(low, "alltoall") ||
		strings.Contains(low, "all_to_all") ||
		strings.Contains(low, "custom_all_reduce") ||
		strings.Contains(low, "cross_device_reduce") ||
		strings.Contains(low, "multimem") ||
		strings.Contains(low, "nvls") ||
		strings.Contains(low, "symm_mem") ||
		strings.Contains(low, "mscclpp") ||
		strings.Contains(low, "broadcast")
}

// classifyFusibleKernel classifies a CUDA kernel name into a fusible operator
// category, or returns ("", false) for heavy compute kernels (GEMM, attention,
// conv) and unrecognized kernels that should break a fusion chain.
func classifyFusibleKernel(name string) (string, bool) {
	low := strings.ToLower(name)
	if low == "" || isFuseCollectiveName(low) {
		return "", false
	}
	// Heavy compute primitives are never merged into lightweight fusible chains.
	for _, heavy := range []string{
		"gemm", "gemv", "matmul", "matvec", "cublas", "cutlass",
		"flash_attn", "flashattn", "flashinfer", "attention", "sdpa", "fmha",
		"conv", "cudnn", "wmma",
	} {
		if strings.Contains(low, heavy) {
			return "", false
		}
	}

	// MoE dispatch / scatter / permute / routing kernels.
	for _, kw := range []string{
		"moe_dispatch", "moe_scatter", "moe_align", "moe_permute", "moe_unpermute",
		"moe_topk", "topk_softmax", "moe_sum", "moe_router", "router_topk",
		"scatter_add", "dispatch_tokens", "unpermute", "permute_tokens",
	} {
		if strings.Contains(low, kw) {
			return "moe", true
		}
	}
	if strings.Contains(low, "moe") && (strings.Contains(low, "dispatch") || strings.Contains(low, "scatter") || strings.Contains(low, "gather")) {
		return "moe", true
	}

	// Residual add kernels.
	for _, kw := range []string{"residual", "add_residual", "fused_add"} {
		if strings.Contains(low, kw) {
			return "residual", true
		}
	}

	// Normalization kernels (RMSNorm, LayerNorm, GroupNorm).
	for _, kw := range []string{"rmsnorm", "rms_norm", "layernorm", "layer_norm", "group_norm", "groupnorm", "norm"} {
		if strings.Contains(low, kw) {
			return "norm", true
		}
	}

	// Quantization / dequantization kernels.
	lowBase := stripTemplateArgs(low)
	for _, kw := range []string{"dequant", "quantize", "quant", "fp8_scaled", "nvfp4", "block_scale"} {
		if strings.Contains(lowBase, kw) {
			return "quant", true
		}
	}

	// Activation kernels.
	for _, kw := range []string{"swiglu", "geglu", "silu", "gelu", "relu", "sigmoid", "tanh", "act_and_mul", "activation"} {
		if strings.Contains(low, kw) {
			return "activation", true
		}
	}

	// Cast / dtype conversion kernels.
	for _, kw := range []string{"cast", "convert", "to_bf16", "to_fp16", "to_fp8", "to_fp32"} {
		if strings.Contains(low, kw) {
			return "cast", true
		}
	}

	// General pointwise / elementwise kernels (including rotary / RoPE).
	for _, kw := range []string{
		"elementwise", "pointwise", "vectorized_elementwise",
		"rotary", "rope", "bias", "scale", "dropout", "clamp", "add", "mul",
	} {
		if strings.Contains(low, kw) {
			return "elementwise", true
		}
	}
	return "", false
}

// WriteTable formats r as a human-readable table to w.
func (r *FusePlanReport) WriteTable(w io.Writer) error {
	if r == nil {
		return nil
	}
	fmt.Fprintf(w, "Fuse Plan (%d kernels scanned, %d candidate chains, %d launch reductions, est. savings %.3f ms)\n",
		r.TotalKernels, r.CandidateCount, r.TotalLaunchReduction, float64(r.TotalEstimatedSavingsNanos)/1e6)
	fmt.Fprintf(w, "Note: %s\n", r.Caveat)
	if len(r.Candidates) == 0 {
		fmt.Fprintln(w, "No adjacent fusible kernel chains found.")
		return nil
	}
	tw := tabwriter.NewWriter(w, 0, 2, 2, ' ', 0)
	fmt.Fprintln(tw, "\nRANK\tSCOPE\tCHAIN\tOCC\tLAUNCH_RED\tGAP_US\tEST_SAVE_US\tDATAFLOW")
	for _, c := range r.Candidates {
		scope := c.Scope
		if scope == "" {
			scope = "-"
		}
		fmt.Fprintf(tw, "%d\t%s\t%s\t%d\t-%d\t%.1f\t%.1f\t%s\n",
			c.Rank,
			scope,
			c.Pattern,
			c.Occurrences,
			c.LaunchReduction,
			float64(c.GapEliminationNanos)/1e3,
			float64(c.EstimatedTotalSavingsNanos)/1e3,
			c.DataflowStatus,
		)
	}
	return tw.Flush()
}
