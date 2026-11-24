package timeline

import (
	"cmp"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

// Phase identifies the serving phase inferred for a graph replay or eager
// kernel burst.
type Phase string

const (
	PhasePrefill  Phase = "prefill"
	PhaseDecode   Phase = "decode"
	PhaseDraft    Phase = "draft"
	PhaseVerify   Phase = "verify"
	PhaseRollback Phase = "rollback"
	PhaseMixed    Phase = "mixed"
	PhaseUnknown  Phase = "unknown"
)

// PhaseLaunchStats summarizes graphed vs eager kernel execution, graph
// replays, and 2-shot all-reduce staging memcpys for one serving phase.
type PhaseLaunchStats struct {
	Phase             Phase   `json:"phase"`
	GraphedKernels    int     `json:"graphed_kernels"`
	EagerKernels      int     `json:"eager_kernels"`
	GraphReplays      int     `json:"graph_replays"`
	MemcpyAround2Shot int     `json:"memcpy_around_2shot"`
	GPUNanos          int64   `json:"gpu_nanos"`
	GPUMS             float64 `json:"gpu_ms"`
}

// PhaseStats returns the phase summary for p, or a zero-valued
// [PhaseLaunchStats] with Phase set to p when absent.
func (b LaunchBreakdown) PhaseStats(p Phase) PhaseLaunchStats {
	for _, s := range b.Phases {
		if s.Phase == p {
			return s
		}
	}
	return PhaseLaunchStats{Phase: p}
}

const (
	// eagerBurstGapNanos splits consecutive eager kernels on the same device
	// into separate bursts when separated by more than 2 ms.
	eagerBurstGapNanos int64 = 2_000_000

	// prefillBracketGapNanos is the maximum gap (10 ms) on each side of an
	// unclassified eager burst bracketed between two prefill graph replays
	// (such as eager attention between breakable prefill segment replays).
	prefillBracketGapNanos int64 = 10_000_000

	// stagingMemcpyWindowNanos is the maximum gap (500 us) between a memcpy
	// and a 2-shot / custom all-reduce collective for the memcpy to count as
	// staging around the collective.
	stagingMemcpyWindowNanos int64 = 500_000
)

type phaseCorrKey struct {
	journal string
	corr    uint32
}

type phaseDeviceKey struct {
	journal string
	device  uint32
}

type phaseReplay struct {
	journal        string
	device         uint32
	graphID        uint32
	corr           uint32
	name           string
	start, end     int64
	call           *Call
	countsAsReplay bool
	kernels        []int // indices into records.Activities
}

type timeInterval struct {
	start, end int64
	phase      Phase
}

func isMemcpyAPIName(name string) bool {
	return strings.HasPrefix(name, "cuMemcpy") || strings.HasPrefix(name, "cudaMemcpy")
}

func isMemcpyActivity(a Activity) bool {
	if strings.EqualFold(a.Subtype, "memcpy") {
		return true
	}
	return a.Subtype != "" && strings.Contains(strings.ToLower(a.Subtype), "memcpy")
}

func isAllReduceCollective(name string) bool {
	low := strings.ToLower(name)
	return strings.Contains(low, "custom_all_reduce") ||
		strings.Contains(low, "custom_allreduce") ||
		strings.Contains(low, "custom_ar_") ||
		strings.Contains(low, "2shot") ||
		strings.Contains(low, "two_shot") ||
		strings.Contains(low, "all_reduce") ||
		strings.Contains(low, "allreduce") ||
		strings.Contains(low, "cross_device_reduce")
}

// IsSpecTpSyncKernel reports whether name identifies a speculative-decoding
// tensor-parallel synchronization / broadcast kernel (such as SpecTpSync).
func IsSpecTpSyncKernel(name string) bool {
	low := strings.ToLower(name)
	if low == "" {
		return false
	}
	return strings.Contains(low, "spectpsync") ||
		strings.Contains(low, "spec_tp_sync") ||
		strings.Contains(low, "spec_broadcast") ||
		strings.Contains(low, "broadcast_spec") ||
		strings.Contains(low, "spec_sync_tokens")
}

// ClassifySpecKernel classifies a kernel name into one of the speculative
// decoding phases ([PhaseDraft], [PhaseVerify], [PhaseRollback]), or returns
// "" if name does not carry a speculative-decoding signal.
func ClassifySpecKernel(name string) Phase {
	low := strings.ToLower(name)
	if low == "" {
		return ""
	}
	// Rollback kernels (check before generic draft/verify).
	if strings.Contains(low, "rollback") ||
		strings.Contains(low, "rewind_kv") ||
		strings.Contains(low, "revert_kv") ||
		strings.Contains(low, "free_spec_slots") ||
		strings.Contains(low, "reject_tokens") ||
		strings.Contains(low, "spec_reject") {
		return PhaseRollback
	}
	// Verify kernels (tree verification, speculative sampling, SpecTpSync).
	if strings.Contains(low, "verify_tree_greedy") ||
		strings.Contains(low, "tree_speculative_sampling") ||
		strings.Contains(low, "speculative_sampling") ||
		strings.Contains(low, "verify_speculative") ||
		strings.Contains(low, "target_verify") ||
		strings.Contains(low, "eagle_verify") ||
		strings.Contains(low, "spec_verify") ||
		strings.Contains(low, "verify_tree") ||
		IsSpecTpSyncKernel(low) {
		return PhaseVerify
	}
	// Draft-model kernels.
	if strings.Contains(low, "draft_model") ||
		strings.Contains(low, "eagle_draft") ||
		strings.Contains(low, "spec_draft") ||
		strings.Contains(low, "draft_forward") ||
		strings.Contains(low, "draft_decode") ||
		strings.Contains(low, "draft_extend") ||
		strings.Contains(low, "draft_head") ||
		strings.Contains(low, "draft_lm_head") ||
		strings.Contains(low, "mtp_draft") ||
		strings.Contains(low, "medusa_head") ||
		strings.Contains(low, "draft_tree") ||
		strings.Contains(low, "build_tree_kernel") {
		return PhaseDraft
	}
	return ""
}

// classifyNVTXRange extracts a phase hint from an NVTX range name, preferring
// structured cudaprof:v1/v2 metadata when present.
func classifyNVTXRange(name string) Phase {
	if meta, err := obsprofcore.ParseRange(name); err == nil {
		if meta.SpecStage != "" {
			switch strings.ToLower(meta.SpecStage) {
			case "draft":
				return PhaseDraft
			case "verify":
				return PhaseVerify
			case "rollback":
				return PhaseRollback
			}
		}
		if meta.Phase != "" {
			switch strings.ToLower(meta.Phase) {
			case "prefill", "extend", "prompt":
				return PhasePrefill
			case "decode", "generation":
				return PhaseDecode
			case "draft":
				return PhaseDraft
			case "verify":
				return PhaseVerify
			case "rollback":
				return PhaseRollback
			}
		}
	}
	low := strings.ToLower(name)
	// Check explicit speculative decoding NVTX markers (including SGLang
	// markers such as sglang/draft_decode or sglang/target_verify) before
	// generic prefill/decode markers so they are not swallowed as decode.
	hasRollback := strings.Contains(low, "rollback") ||
		strings.Contains(low, "rewind_kv") ||
		strings.Contains(low, "revert_kv")
	hasVerify := strings.Contains(low, "spec_verify") ||
		strings.Contains(low, "eagle_verify") ||
		strings.Contains(low, "target_verify") ||
		strings.Contains(low, "verify_tree") ||
		strings.Contains(low, "verify_step") ||
		strings.Contains(low, "forward_verify") ||
		strings.Contains(low, "speculative_verify")
	hasDraft := strings.Contains(low, "spec_draft") ||
		strings.Contains(low, "eagle_draft") ||
		strings.Contains(low, "draft_model") ||
		strings.Contains(low, "draft_extend") ||
		strings.Contains(low, "draft_decode") ||
		strings.Contains(low, "draft_step") ||
		strings.Contains(low, "forward_draft")
	specCount := 0
	if hasRollback {
		specCount++
	}
	if hasVerify {
		specCount++
	}
	if hasDraft {
		specCount++
	}
	if specCount == 1 {
		switch {
		case hasRollback:
			return PhaseRollback
		case hasVerify:
			return PhaseVerify
		case hasDraft:
			return PhaseDraft
		}
	}

	hasPrefill := strings.Contains(low, "prefill") ||
		strings.Contains(low, "forward_extend") ||
		strings.Contains(low, "context_phase") ||
		strings.Contains(low, "extend_step")
	hasDecode := strings.Contains(low, "decode") ||
		strings.Contains(low, "forward_decode") ||
		strings.Contains(low, "token_gen")
	if hasPrefill && !hasDecode {
		return PhasePrefill
	}
	if hasDecode && !hasPrefill {
		return PhaseDecode
	}
	return ""
}

// kernelPhaseSignal returns the phase signal and weight for one kernel activity.
// Strong explicit signals return weight 10; moderate architectural signals
// (large-M vs small-M GEMM, varlen vs splitkv attention) return weight 2-5.
func kernelPhaseSignal(a Activity) (Phase, int) {
	low := strings.ToLower(a.Name)
	if low == "" {
		return "", 0
	}

	// Tier 0: explicit speculative decoding kernels (draft, verify, rollback).
	if sp := ClassifySpecKernel(low); sp != "" {
		return sp, 10
	}

	// Tier 1: explicit prefill / decode markers.
	isExplicitPrefill := strings.Contains(low, "prefill") ||
		strings.Contains(low, "extend_attention") ||
		strings.Contains(low, "extend_fwd") ||
		strings.Contains(low, "context_attention") ||
		strings.Contains(low, "flash_attn_varlen") ||
		strings.Contains(low, "fmha_prefill") ||
		strings.Contains(low, "fa4_prefill") ||
		strings.Contains(low, "fa3_prefill")
	isExplicitDecode := strings.Contains(low, "decode") ||
		strings.Contains(low, "paged_attention") ||
		strings.Contains(low, "flash_fwd_splitkv") ||
		strings.Contains(low, "splitkv_decode") ||
		strings.Contains(low, "gemv")

	if isExplicitPrefill && !isExplicitDecode {
		return PhasePrefill, 10
	}
	if isExplicitDecode && !isExplicitPrefill {
		return PhaseDecode, 10
	}

	// Tier 2a: FlashAttention / FlashInfer / FA4 kernels without explicit tag.
	isAttn := strings.Contains(low, "flash_fwd") ||
		strings.Contains(low, "fmha_fwd") ||
		strings.Contains(low, "fa4_") ||
		strings.Contains(low, "fa3_") ||
		strings.Contains(low, "flashinfer")
	if isAttn {
		if strings.Contains(low, "splitkv") || strings.Contains(low, "kv_split") {
			return PhaseDecode, 5
		}
		if strings.Contains(low, "varlen") || strings.Contains(low, "ragged") {
			return PhasePrefill, 5
		}
	}

	// Tier 2b: GEMM tile / grid shape heuristics.
	isGEMM := strings.Contains(low, "gemm") ||
		strings.Contains(low, "nvjet") ||
		strings.Contains(low, "cutlass") ||
		strings.Contains(low, "cublas") ||
		strings.Contains(low, "matmul")
	if isGEMM {
		if hasLargeMTile(low) || gridBlocks(a.Grid) >= 256 {
			return PhasePrefill, 2
		}
		if hasSmallMTile(low) {
			return PhaseDecode, 2
		}
	}

	return "", 0
}

func hasLargeMTile(low string) bool {
	for _, tok := range []string{"128x128", "128x256", "256x128", "256x256", "_m128", "_m256", "m128_", "m256_"} {
		if strings.Contains(low, tok) {
			return true
		}
	}
	return false
}

func hasSmallMTile(low string) bool {
	for _, tok := range []string{"16x64", "16x128", "16x256", "_16x", "_8x", "_m8_", "_m16_", "small_m"} {
		if strings.Contains(low, tok) {
			return true
		}
	}
	return false
}

func gridBlocks(g [3]int) int {
	if g[0] <= 0 {
		return 0
	}
	y := max(g[1], 1)
	z := max(g[2], 1)
	return g[0] * y * z
}

func intervalGap(aStart, aEnd, bStart, bEnd int64) int64 {
	if aEnd < bStart {
		return bStart - aEnd
	}
	if bEnd < aStart {
		return aStart - bEnd
	}
	return 0
}

// nvtxPhaseForCall returns the innermost enclosing NVTX phase hint for c, if any.
func nvtxPhaseForCall(c Call, ranges []Range) Phase {
	if len(ranges) == 0 || c.Start <= 0 {
		return ""
	}
	var bestPhase Phase
	var bestWidth int64 = -1
	for _, r := range ranges {
		if r.End < r.Start {
			continue
		}
		if r.Journal != "" && c.Journal != "" && r.Journal != c.Journal {
			continue
		}
		if r.Process != 0 && c.Process != 0 && r.Process != c.Process {
			continue
		}
		if r.Thread != 0 && c.Thread != 0 && r.Thread != c.Thread {
			continue
		}
		if c.Start < r.Start || c.Start > r.End {
			continue
		}
		p := classifyNVTXRange(r.Name)
		if p == "" {
			continue
		}
		w := r.End - r.Start
		if bestWidth < 0 || w < bestWidth {
			bestWidth = w
			bestPhase = p
		}
	}
	return bestPhase
}

type phaseScores struct {
	prefill  int
	decode   int
	draft    int
	verify   int
	rollback int
}

func (s *phaseScores) add(p Phase, w int) {
	if w <= 0 {
		return
	}
	switch p {
	case PhasePrefill:
		s.prefill += w
	case PhaseDecode:
		s.decode += w
	case PhaseDraft:
		s.draft += w
	case PhaseVerify:
		s.verify += w
	case PhaseRollback:
		s.rollback += w
	}
}

func (s phaseScores) hasSpec() bool {
	return s.draft > 0 || s.verify > 0 || s.rollback > 0
}

func (s phaseScores) phase() Phase {
	if s.hasSpec() {
		bestPhase := PhaseUnknown
		bestScore := 0
		if s.draft > bestScore {
			bestScore = s.draft
			bestPhase = PhaseDraft
		}
		if s.verify > bestScore {
			bestScore = s.verify
			bestPhase = PhaseVerify
		}
		if s.rollback > bestScore {
			bestScore = s.rollback
			bestPhase = PhaseRollback
		}
		return bestPhase
	}
	return scoreToPhase(s.prefill, s.decode)
}

func scoreToPhase(prefillScore, decodeScore int) Phase {
	switch {
	case prefillScore > decodeScore:
		return PhasePrefill
	case decodeScore > prefillScore:
		return PhaseDecode
	default:
		return PhaseUnknown
	}
}

func analyzeLaunchPhases(
	records Records,
	opts LaunchOptions,
	graphLaunchCorrs map[phaseCorrKey]bool,
	graphLaunchCalls int,
) []PhaseLaunchStats {
	// Index host calls by (Journal, Correlation) for NVTX and memcpy adjacency.
	callByCorr := make(map[phaseCorrKey]Call, len(records.Calls))
	for _, c := range records.Calls {
		if c.Correlation == 0 || c.Start <= 0 || c.End < c.Start {
			continue
		}
		k := phaseCorrKey{c.Journal, c.Correlation}
		if prev, ok := callByCorr[k]; !ok || (prev.Process == 0 && c.Process != 0) || (prev.Domain != "runtime" && c.Domain == "runtime") {
			callByCorr[k] = c
		}
	}

	// Precompute NVTX phase hints per (Journal, Correlation).
	nvtxByCorr := make(map[phaseCorrKey]Phase)
	if len(records.Ranges) > 0 {
		for k, c := range callByCorr {
			if p := nvtxPhaseForCall(c, records.Ranges); p != "" {
				nvtxByCorr[k] = p
			}
		}
	}

	// Build graph replays matching AnalyzeLaunches' GraphReplays accounting.
	var replays []*phaseReplay
	replayByCorr := make(map[phaseCorrKey]*phaseReplay)
	if graphLaunchCalls > 0 {
		for i := range records.Calls {
			c := &records.Calls[i]
			if c.Start <= 0 || c.End < c.Start || c.CallbackID == 0 {
				continue
			}
			if !isGraphLaunchAPIName(c.Name()) {
				continue
			}
			if opts.Keep != nil && !opts.Keep(c.Start, c.End) {
				continue
			}
			rp := &phaseReplay{
				journal:        c.Journal,
				corr:           c.Correlation,
				call:           c,
				countsAsReplay: true,
			}
			replays = append(replays, rp)
			if c.Correlation != 0 {
				k := phaseCorrKey{c.Journal, c.Correlation}
				if _, exists := replayByCorr[k]; !exists {
					replayByCorr[k] = rp
				}
			}
		}
	} else {
		for _, g := range records.Graphs {
			if g.End <= g.Start {
				continue
			}
			if opts.Keep != nil && !opts.Keep(g.Start, g.End) {
				continue
			}
			rp := &phaseReplay{
				journal:        g.Journal,
				device:         g.Device,
				graphID:        g.GraphID,
				corr:           g.Correlation,
				name:           g.Name,
				start:          g.Start,
				end:            g.End,
				countsAsReplay: true,
			}
			if g.Correlation != 0 {
				if c, ok := callByCorr[phaseCorrKey{g.Journal, g.Correlation}]; ok {
					cc := c
					rp.call = &cc
				}
				replayByCorr[phaseCorrKey{g.Journal, g.Correlation}] = rp
			}
			replays = append(replays, rp)
		}
	}

	// Enrich launch-call replays with matching graph envelope bounds/names.
	for _, g := range records.Graphs {
		if g.End <= g.Start || g.Correlation == 0 {
			continue
		}
		if rp, ok := replayByCorr[phaseCorrKey{g.Journal, g.Correlation}]; ok {
			if rp.start == 0 || g.Start < rp.start {
				rp.start = g.Start
			}
			if g.End > rp.end {
				rp.end = g.End
			}
			if rp.graphID == 0 {
				rp.graphID = g.GraphID
			}
			if rp.name == "" {
				rp.name = g.Name
			}
			if rp.device == 0 {
				rp.device = g.Device
			}
		}
	}

	// Partition kept kernel activities into graphed vs eager.
	type nodeGroupKey struct {
		journal string
		graphID uint32
		corr    uint32
	}
	fallbackReplays := make(map[nodeGroupKey]*phaseReplay)
	var eagerIndices []int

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
		inGraph := a.GraphID != 0 || (a.Correlation != 0 && graphLaunchCorrs[phaseCorrKey{a.Journal, a.Correlation}])
		if !inGraph {
			eagerIndices = append(eagerIndices, i)
			continue
		}

		// Attach to an existing replay by correlation first.
		var rp *phaseReplay
		if a.Correlation != 0 {
			rp = replayByCorr[phaseCorrKey{a.Journal, a.Correlation}]
		}
		// Fallback: attach to an envelope replay overlapping in time.
		if rp == nil {
			for _, cand := range replays {
				if cand.journal != a.Journal || cand.end <= cand.start {
					continue
				}
				if a.End <= cand.start || a.Start >= cand.end {
					continue
				}
				if cand.graphID != 0 && a.GraphID != 0 && cand.graphID != a.GraphID {
					continue
				}
				rp = cand
				break
			}
		}
		// Fallback: node-only group without a launch call or envelope.
		if rp == nil {
			nk := nodeGroupKey{a.Journal, a.GraphID, a.Correlation}
			rp = fallbackReplays[nk]
			if rp == nil {
				rp = &phaseReplay{
					journal: a.Journal,
					device:  a.Device,
					graphID: a.GraphID,
					corr:    a.Correlation,
				}
				fallbackReplays[nk] = rp
				replays = append(replays, rp)
			}
		}
		rp.kernels = append(rp.kernels, i)
		if rp.start == 0 || a.Start < rp.start {
			rp.start = a.Start
		}
		if a.End > rp.end {
			rp.end = a.End
		}
		if rp.device == 0 {
			rp.device = a.Device
		}
	}

	stats := map[Phase]*PhaseLaunchStats{
		PhasePrefill:  {Phase: PhasePrefill},
		PhaseDecode:   {Phase: PhaseDecode},
		PhaseDraft:    {Phase: PhaseDraft},
		PhaseVerify:   {Phase: PhaseVerify},
		PhaseRollback: {Phase: PhaseRollback},
		PhaseUnknown:  {Phase: PhaseUnknown},
	}

	activityPhase := make(map[int]Phase, len(records.Activities))
	replayIntervals := make(map[phaseDeviceKey][]timeInterval)

	// Classify each graph replay.
	for _, rp := range replays {
		var scores phaseScores
		if rp.call != nil {
			if p := nvtxPhaseForCall(*rp.call, records.Ranges); p != "" {
				scores.add(p, 10)
			}
		} else if rp.corr != 0 {
			if p := nvtxByCorr[phaseCorrKey{rp.journal, rp.corr}]; p != "" {
				scores.add(p, 10)
			}
		}
		if rp.name != "" {
			if p := classifyNVTXRange(rp.name); p != "" {
				scores.add(p, 10)
			}
		}
		for _, idx := range rp.kernels {
			a := records.Activities[idx]
			if p, w := kernelPhaseSignal(a); w > 0 {
				scores.add(p, w)
			}
		}
		phase := scores.phase()
		st := stats[phase]
		if rp.countsAsReplay {
			st.GraphReplays++
		}
		for _, idx := range rp.kernels {
			a := records.Activities[idx]
			st.GraphedKernels++
			st.GPUNanos += a.End - a.Start
			activityPhase[idx] = phase
		}
		if rp.end > rp.start {
			dk := phaseDeviceKey{rp.journal, rp.device}
			replayIntervals[dk] = append(replayIntervals[dk], timeInterval{start: rp.start, end: rp.end, phase: phase})
		}
	}
	for dk := range replayIntervals {
		slices.SortFunc(replayIntervals[dk], func(a, b timeInterval) int {
			return cmp.Or(cmp.Compare(a.start, b.start), cmp.Compare(a.end, b.end))
		})
	}

	// Group eager kernels per (Journal, Device) into bursts and classify each burst.
	eagerByDev := make(map[phaseDeviceKey][]int)
	for _, idx := range eagerIndices {
		a := records.Activities[idx]
		dk := phaseDeviceKey{a.Journal, a.Device}
		eagerByDev[dk] = append(eagerByDev[dk], idx)
	}

	hasReplayBetween := func(dk phaseDeviceKey, start, end int64) bool {
		if end <= start {
			return false
		}
		for _, iv := range replayIntervals[dk] {
			if iv.start >= start && iv.end <= end {
				return true
			}
			if iv.start > end {
				break
			}
		}
		return false
	}

	for dk, idxs := range eagerByDev {
		slices.SortFunc(idxs, func(i, j int) int {
			ai, aj := records.Activities[i], records.Activities[j]
			return cmp.Or(cmp.Compare(ai.Start, aj.Start), cmp.Compare(ai.End, aj.End), cmp.Compare(i, j))
		})

		type burst struct {
			indices      []int
			start, end   int64
			nvtxPhase    Phase
			strongKernel Phase
			scores       phaseScores
			phase        Phase
		}
		var bursts []burst
		var cur *burst

		for _, idx := range idxs {
			a := records.Activities[idx]
			nvtxP := Phase("")
			if a.Correlation != 0 {
				nvtxP = nvtxByCorr[phaseCorrKey{a.Journal, a.Correlation}]
			}
			kPhase, kWeight := kernelPhaseSignal(a)
			strongK := Phase("")
			if kWeight >= 10 {
				strongK = kPhase
			}

			split := cur == nil
			if cur != nil {
				prev := records.Activities[cur.indices[len(cur.indices)-1]]
				switch {
				case a.Start-prev.End > eagerBurstGapNanos:
					split = true
				case hasReplayBetween(dk, prev.End, a.Start):
					split = true
				case nvtxP != "" && cur.nvtxPhase != "" && nvtxP != cur.nvtxPhase:
					split = true
				case strongK != "" && cur.strongKernel != "" && strongK != cur.strongKernel:
					split = true
				}
			}
			if split {
				bursts = append(bursts, burst{start: a.Start, end: a.End})
				cur = &bursts[len(bursts)-1]
			}
			cur.indices = append(cur.indices, idx)
			if a.Start < cur.start {
				cur.start = a.Start
			}
			if a.End > cur.end {
				cur.end = a.End
			}
			if nvtxP != "" {
				cur.nvtxPhase = nvtxP
				cur.scores.add(nvtxP, 10)
			}
			if strongK != "" {
				cur.strongKernel = strongK
			}
			if kWeight > 0 {
				cur.scores.add(kPhase, kWeight)
			}
		}

		for i := range bursts {
			bursts[i].phase = bursts[i].scores.phase()
		}

		// Attribute unclassified eager bursts bracketed between prefill
		// segment replays (such as eager attention in breakable prefill graphs)
		// or immediately adjacent to prefill replays/bursts within the same
		// step to prefill instead of unknown.
		replaysOnDev := replayIntervals[dk]
		for i := range bursts {
			if bursts[i].phase != PhaseUnknown {
				continue
			}
			b := &bursts[i]
			var prevReplay, nextReplay *timeInterval
			for j := range replaysOnDev {
				iv := &replaysOnDev[j]
				if iv.phase != PhasePrefill && iv.phase != PhaseDecode {
					continue
				}
				if iv.end <= b.start {
					prevReplay = iv
				} else if iv.start >= b.end {
					nextReplay = iv
					break
				}
			}
			if prevReplay != nil && nextReplay != nil &&
				prevReplay.phase == PhasePrefill && nextReplay.phase == PhasePrefill &&
				b.start-prevReplay.end <= prefillBracketGapNanos &&
				nextReplay.start-b.end <= prefillBracketGapNanos {
				b.phase = PhasePrefill
				continue
			}
			nearPrefill := false
			nearDecode := false
			if prevReplay != nil && b.start-prevReplay.end <= eagerBurstGapNanos {
				if prevReplay.phase == PhasePrefill {
					nearPrefill = true
				} else if prevReplay.phase == PhaseDecode {
					nearDecode = true
				}
			}
			if nextReplay != nil && nextReplay.start-b.end <= eagerBurstGapNanos {
				if nextReplay.phase == PhasePrefill {
					nearPrefill = true
				} else if nextReplay.phase == PhaseDecode {
					nearDecode = true
				}
			}
			if i > 0 && b.start-bursts[i-1].end <= eagerBurstGapNanos {
				if bursts[i-1].phase == PhasePrefill {
					nearPrefill = true
				} else if bursts[i-1].phase == PhaseDecode {
					nearDecode = true
				}
			}
			if i+1 < len(bursts) && bursts[i+1].start-b.end <= eagerBurstGapNanos {
				if bursts[i+1].phase == PhasePrefill {
					nearPrefill = true
				} else if bursts[i+1].phase == PhaseDecode {
					nearDecode = true
				}
			}
			if nearPrefill && !nearDecode {
				b.phase = PhasePrefill
			}
		}

		for _, b := range bursts {
			phase := b.phase
			st := stats[phase]
			for _, idx := range b.indices {
				a := records.Activities[idx]
				st.EagerKernels++
				st.GPUNanos += a.End - a.Start
				activityPhase[idx] = phase
			}
		}
	}

	// Detect staging memcpys immediately around 2-shot / custom all-reduce collectives.
	type collectiveSpan struct {
		journal     string
		device      uint32
		start, end  int64
		hasCall     bool
		callStart   int64
		callEnd     int64
		phase       Phase
	}
	var collectives []collectiveSpan
	for idx, phase := range activityPhase {
		a := records.Activities[idx]
		if !isAllReduceCollective(a.Name) {
			continue
		}
		cs := collectiveSpan{
			journal: a.Journal,
			device:  a.Device,
			start:   a.Start,
			end:     a.End,
			phase:   phase,
		}
		if a.Correlation != 0 {
			if c, ok := callByCorr[phaseCorrKey{a.Journal, a.Correlation}]; ok {
				cs.hasCall = true
				cs.callStart = c.Start
				cs.callEnd = c.End
			}
		}
		collectives = append(collectives, cs)
	}

	if len(collectives) > 0 {
		type memcpyCandidate struct {
			journal    string
			device     uint32
			start, end int64
			isHostCall bool
		}
		var memcpys []memcpyCandidate
		seenMemcpyCorr := make(map[phaseCorrKey]bool)

		for _, a := range records.Activities {
			if a.End <= a.Start || !isMemcpyActivity(a) {
				continue
			}
			if opts.Keep != nil && !opts.Keep(a.Start, a.End) {
				continue
			}
			if a.Correlation != 0 {
				seenMemcpyCorr[phaseCorrKey{a.Journal, a.Correlation}] = true
			}
			memcpys = append(memcpys, memcpyCandidate{
				journal: a.Journal,
				device:  a.Device,
				start:   a.Start,
				end:     a.End,
			})
		}

		for _, c := range records.Calls {
			if c.Start <= 0 || c.End < c.Start || c.CallbackID == 0 {
				continue
			}
			if !isMemcpyAPIName(c.Name()) {
				continue
			}
			if opts.Keep != nil && !opts.Keep(c.Start, c.End) {
				continue
			}
			if c.Correlation != 0 && seenMemcpyCorr[phaseCorrKey{c.Journal, c.Correlation}] {
				continue
			}
			memcpys = append(memcpys, memcpyCandidate{
				journal:    c.Journal,
				start:      c.Start,
				end:        c.End,
				isHostCall: true,
			})
		}

		for _, mc := range memcpys {
			bestGap := stagingMemcpyWindowNanos + 1
			var bestPhase Phase
			for _, cs := range collectives {
				if cs.journal != mc.journal {
					continue
				}
				if !mc.isHostCall && cs.device != mc.device {
					continue
				}
				var gap int64
				if mc.isHostCall && cs.hasCall {
					gap = intervalGap(mc.start, mc.end, cs.callStart, cs.callEnd)
				} else {
					gap = intervalGap(mc.start, mc.end, cs.start, cs.end)
				}
				if gap < bestGap {
					bestGap = gap
					bestPhase = cs.phase
				}
			}
			if bestGap <= stagingMemcpyWindowNanos && bestPhase != "" {
				stats[bestPhase].MemcpyAround2Shot++
			}
		}
	}

	anyActivity := false
	for _, st := range stats {
		st.GPUMS = float64(st.GPUNanos) / 1e6
		if st.GraphedKernels > 0 || st.EagerKernels > 0 || st.GraphReplays > 0 || st.MemcpyAround2Shot > 0 {
			anyActivity = true
		}
	}
	if !anyActivity {
		return nil
	}

	out := []PhaseLaunchStats{
		*stats[PhasePrefill],
		*stats[PhaseDecode],
	}
	for _, p := range []Phase{PhaseDraft, PhaseVerify, PhaseRollback, PhaseUnknown} {
		st := stats[p]
		if st.GraphedKernels > 0 || st.EagerKernels > 0 || st.GraphReplays > 0 || st.MemcpyAround2Shot > 0 {
			out = append(out, *st)
		}
	}
	return out
}
