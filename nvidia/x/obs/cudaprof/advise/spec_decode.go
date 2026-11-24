package advise

import (
	"cmp"
	"math"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

// SpecStepMetadata holds optional per-step speculative decoding metadata
// (draft length K, accepted tokens a, algorithm name, and stage).
// All fields use omitempty so records without speculative metadata serialize
// byte-identically to non-speculative records.
type SpecStepMetadata struct {
	DraftTokens    *int   `json:"draft_tokens,omitempty"`
	AcceptedTokens *int   `json:"accepted_tokens,omitempty"`
	SpecAlgo       string `json:"spec_algo,omitempty"`
	SpecStage      string `json:"spec_stage,omitempty"`
}

// SGLangMetrics holds per-window Prometheus /metrics deltas scraped from an
// SGLang server (speculative acceptance length, cached tokens, and prompt/seq
// tokens). Nil pointer fields were not observed in the scrape.
type SGLangMetrics struct {
	SpecAcceptLength  *float64 `json:"spec_accept_length,omitempty"`
	SpecAcceptRate    *float64 `json:"spec_accept_rate,omitempty"`
	CachedTokensDelta *float64 `json:"cached_tokens_delta,omitempty"`
	PromptTokensDelta *float64 `json:"prompt_tokens_delta,omitempty"`
	SeqTokensDelta    *float64 `json:"seq_tokens_delta,omitempty"`
	GenTokensDelta    *float64 `json:"generation_tokens_delta,omitempty"`
}

// Empty reports whether m has no populated metrics.
func (m *SGLangMetrics) Empty() bool {
	if m == nil {
		return true
	}
	return m.SpecAcceptLength == nil &&
		m.SpecAcceptRate == nil &&
		m.CachedTokensDelta == nil &&
		m.PromptTokensDelta == nil &&
		m.SeqTokensDelta == nil &&
		m.GenTokensDelta == nil
}

// SpecStepCost breaks down one speculative decoding step's GPU cost into
// draft, verify, rollback, and SpecTpSync broadcast components.
type SpecStepCost struct {
	StepIndex          int      `json:"step_index"`
	StartNanos         int64    `json:"start_nanos"`
	EndNanos           int64    `json:"end_nanos"`
	TotalNanos         int64    `json:"total_nanos"`
	DraftNanos         int64    `json:"draft_nanos"`
	VerifyNanos        int64    `json:"verify_nanos"`
	RollbackNanos      int64    `json:"rollback_nanos"`
	SpecTpSyncNanos    int64    `json:"spec_tp_sync_nanos"`
	OtherNanos         int64    `json:"other_nanos,omitempty"`
	DraftTokens        *int     `json:"draft_tokens,omitempty"`
	AcceptedTokens     *int     `json:"accepted_tokens,omitempty"`
	SpecAlgo           string   `json:"spec_algo,omitempty"`
	SpecStage          string   `json:"spec_stage,omitempty"`
	NSPerAcceptedToken *float64 `json:"ns_per_accepted_token,omitempty"`
}

// SpecDecodeOptions configures [AnalyzeSpecDecode].
type SpecDecodeOptions struct {
	// Keep, when non-nil, filters activities and ranges to the selected window.
	Keep func(start, end int64) bool

	// BaselineTokenNanos (T_1tok), when > 0, is the single-token non-speculative
	// decode latency in nanoseconds used to compute break-even:
	//   alpha_min = (T_draft + T_verify_overhead + T_rollback) / T_1tok
	BaselineTokenNanos float64

	// VerifyOverheadNanos, when > 0, overrides the per-step T_verify_overhead
	// term in alpha_min. When zero and BaselineTokenNanos > 0, T_verify_overhead
	// is computed as max(0, MeanVerifyNanos - BaselineTokenNanos) + MeanSpecTpSyncNanos.
	VerifyOverheadNanos float64

	// StepMetadata optionally supplies per-step K/a/algo/stage when not carried
	// in NVTX markers.
	StepMetadata []SpecStepMetadata
}

// SpecDecodeReport summarizes per-step speculative decoding costs, mean
// acceptance alpha, and break-even alpha_min. It reports measured numbers only
// without pass/fail thresholds.
type SpecDecodeReport struct {
	Steps                   int            `json:"steps"`
	SpecAlgo                string         `json:"spec_algo,omitempty"`
	TotalNanos              int64          `json:"total_nanos"`
	MeanStepNanos           float64        `json:"ns_per_step"`
	MeanDraftNanos          float64        `json:"mean_draft_ns"`
	MeanVerifyNanos         float64        `json:"mean_verify_ns"`
	MeanRollbackNanos       float64        `json:"mean_rollback_ns"`
	MeanSpecTpSyncNanos     float64        `json:"mean_spec_tp_sync_ns"`
	MeanVerifyOverheadNanos *float64       `json:"mean_verify_overhead_ns,omitempty"`
	BaselineTokenNanos      *float64       `json:"baseline_token_ns,omitempty"`
	TotalDraftTokens        *int           `json:"total_draft_tokens,omitempty"`
	TotalAcceptedTokens     *int           `json:"total_accepted_tokens,omitempty"`
	MeanDraftTokens         *float64       `json:"mean_draft_tokens,omitempty"`
	Alpha                   *float64       `json:"alpha,omitempty"`
	AcceptanceRate          *float64       `json:"acceptance_rate,omitempty"`
	AlphaMin                *float64       `json:"alpha_min,omitempty"`
	NSPerAcceptedToken      *float64       `json:"ns_per_accepted_token,omitempty"`
	StepCosts               []SpecStepCost `json:"step_costs,omitempty"`
}

// ExtractSpecMetadataFromRanges aggregates optional speculative step metadata
// from cudaprof NVTX markers inside records.Ranges (filtered by keep when non-nil).
// When no marker carries speculative fields, all returned pointers are nil and
// strings are empty.
func ExtractSpecMetadataFromRanges(ranges []timeline.Range, keep func(start, end int64) bool) (meta SpecStepMetadata, stepCount int) {
	var (
		hasDraft    bool
		hasAccepted bool
		draftSum    int
		acceptedSum int
	)
	for _, r := range ranges {
		if r.End <= r.Start {
			continue
		}
		if keep != nil && !keep(r.Start, r.End) {
			continue
		}
		m, err := obsprofcore.ParseRange(r.Name)
		if err != nil {
			continue
		}
		anySpec := false
		if m.DraftTokens != nil {
			hasDraft = true
			draftSum += *m.DraftTokens
			anySpec = true
		}
		if m.AcceptedTokens != nil {
			hasAccepted = true
			acceptedSum += *m.AcceptedTokens
			anySpec = true
		}
		if m.SpecAlgo != "" && meta.SpecAlgo == "" {
			meta.SpecAlgo = m.SpecAlgo
			anySpec = true
		}
		if m.SpecStage != "" && meta.SpecStage == "" {
			meta.SpecStage = m.SpecStage
			anySpec = true
		}
		if anySpec {
			stepCount++
		}
	}
	if hasDraft {
		meta.DraftTokens = &draftSum
	}
	if hasAccepted {
		meta.AcceptedTokens = &acceptedSum
	}
	return meta, stepCount
}

type specCostBucket int

const (
	specBucketOther specCostBucket = iota
	specBucketDraft
	specBucketVerify
	specBucketRollback
	specBucketTpSync
)

type specWindow struct {
	start, end int64
	meta       SpecStepMetadata
}

// AnalyzeSpecDecode computes the per-step speculative decoding cost split
// (draft, verify, rollback, SpecTpSync broadcast), mean acceptance alpha, and
// break-even alpha_min from decoded timeline records.
func AnalyzeSpecDecode(records timeline.Records, opts SpecDecodeOptions) SpecDecodeReport {
	var acts []timeline.Activity
	for _, a := range records.Activities {
		if a.End <= a.Start {
			continue
		}
		if a.Subtype != "" && !strings.EqualFold(a.Subtype, "kernel") {
			continue
		}
		if opts.Keep != nil && !opts.Keep(a.Start, a.End) {
			continue
		}
		acts = append(acts, a)
	}
	slices.SortFunc(acts, func(a, b timeline.Activity) int {
		return cmp.Or(cmp.Compare(a.Start, b.Start), cmp.Compare(a.End, b.End), cmp.Compare(a.Sequence, b.Sequence))
	})

	// Index host calls by (Journal, Correlation) for NVTX attribution.
	type corrKey struct {
		journal string
		corr    uint32
	}
	callByCorr := make(map[corrKey]timeline.Call, len(records.Calls))
	for _, c := range records.Calls {
		if c.Correlation == 0 || c.Start <= 0 || c.End < c.Start {
			continue
		}
		k := corrKey{c.Journal, c.Correlation}
		if _, ok := callByCorr[k]; !ok {
			callByCorr[k] = c
		}
	}

	// Collect kept NVTX ranges and detect explicit step windows vs stage ranges.
	var (
		stepWindows []specWindow
		stageRanges []struct {
			r     timeline.Range
			stage timeline.Phase
		}
	)
	for _, r := range records.Ranges {
		if r.End <= r.Start {
			continue
		}
		if opts.Keep != nil && !opts.Keep(r.Start, r.End) {
			continue
		}
		if m, err := obsprofcore.ParseRange(r.Name); err == nil {
			stage := specStageFromMetadata(m)
			if m.DraftTokens != nil || m.AcceptedTokens != nil {
				stepWindows = append(stepWindows, specWindow{
					start: r.Start,
					end:   r.End,
					meta: SpecStepMetadata{
						DraftTokens:    m.DraftTokens,
						AcceptedTokens: m.AcceptedTokens,
						SpecAlgo:       m.SpecAlgo,
						SpecStage:      m.SpecStage,
					},
				})
			} else if stage != "" {
				stageRanges = append(stageRanges, struct {
					r     timeline.Range
					stage timeline.Phase
				}{r: r, stage: stage})
			}
			continue
		}
		low := strings.ToLower(r.Name)
		if strings.Contains(low, "spec_step") || strings.Contains(low, "speculative_step") {
			stepWindows = append(stepWindows, specWindow{start: r.Start, end: r.End})
			continue
		}
		if p := specStageFromName(low); p != "" {
			stageRanges = append(stageRanges, struct {
				r     timeline.Range
				stage timeline.Phase
			}{r: r, stage: p})
		}
	}
	slices.SortFunc(stepWindows, func(a, b specWindow) int {
		return cmp.Or(cmp.Compare(a.start, b.start), cmp.Compare(a.end, b.end))
	})

	// Build a graph-ID -> speculative phase map from constituent kernels so
	// neutral kernels (e.g. rmsnorm, gemm) inside a draft or verify graph
	// inherit that graph's speculative phase.
	graphPhase := make(map[uint32]timeline.Phase)
	for _, a := range acts {
		if a.GraphID == 0 {
			continue
		}
		if p := timeline.ClassifySpecKernel(a.Name); p != "" {
			// Rollback > Verify > Draft if multiple signals appear in one graph.
			prev := graphPhase[a.GraphID]
			if prev == "" || p == timeline.PhaseRollback || (p == timeline.PhaseVerify && prev == timeline.PhaseDraft) {
				graphPhase[a.GraphID] = p
			}
		}
	}

	classifyAct := func(a timeline.Activity) specCostBucket {
		if timeline.IsSpecTpSyncKernel(a.Name) {
			return specBucketTpSync
		}
		if p := timeline.ClassifySpecKernel(a.Name); p != "" {
			return phaseToBucket(p)
		}
		// Check enclosing stage NVTX range via host call or device timestamp.
		if a.Correlation != 0 {
			if c, ok := callByCorr[corrKey{a.Journal, a.Correlation}]; ok {
				if p := enclosingStage(c.Start, c.Journal, stageRanges); p != "" {
					return phaseToBucket(p)
				}
			}
		}
		if p := enclosingStage(a.Start, a.Journal, stageRanges); p != "" {
			return phaseToBucket(p)
		}
		if a.GraphID != 0 {
			if p := graphPhase[a.GraphID]; p != "" {
				return phaseToBucket(p)
			}
		}
		return specBucketOther
	}

	// Assign activities to steps.
	var stepActs [][]timeline.Activity
	var stepMetas []SpecStepMetadata
	if len(stepWindows) > 0 {
		stepActs = make([][]timeline.Activity, len(stepWindows))
		stepMetas = make([]SpecStepMetadata, len(stepWindows))
		for i, w := range stepWindows {
			stepMetas[i] = w.meta
		}
		for _, a := range acts {
			for i, w := range stepWindows {
				if a.Start >= w.start && a.End <= w.end {
					stepActs[i] = append(stepActs[i], a)
					break
				}
			}
		}
	} else if len(acts) > 0 {
		// Segment repeating draft -> verify (-> rollback) cycles automatically.
		var cur []timeline.Activity
		seenPostDraft := false
		for _, a := range acts {
			b := classifyAct(a)
			if b == specBucketDraft && seenPostDraft && len(cur) > 0 {
				stepActs = append(stepActs, cur)
				cur = nil
				seenPostDraft = false
			}
			cur = append(cur, a)
			if b == specBucketVerify || b == specBucketRollback || b == specBucketTpSync {
				seenPostDraft = true
			}
		}
		if len(cur) > 0 {
			stepActs = append(stepActs, cur)
		}
		stepMetas = make([]SpecStepMetadata, len(stepActs))
	}

	// Overlay caller-supplied StepMetadata when provided.
	for i := range stepMetas {
		if i < len(opts.StepMetadata) {
			ov := opts.StepMetadata[i]
			if stepMetas[i].DraftTokens == nil && ov.DraftTokens != nil {
				v := *ov.DraftTokens
				stepMetas[i].DraftTokens = &v
			}
			if stepMetas[i].AcceptedTokens == nil && ov.AcceptedTokens != nil {
				v := *ov.AcceptedTokens
				stepMetas[i].AcceptedTokens = &v
			}
			if stepMetas[i].SpecAlgo == "" && ov.SpecAlgo != "" {
				stepMetas[i].SpecAlgo = ov.SpecAlgo
			}
			if stepMetas[i].SpecStage == "" && ov.SpecStage != "" {
				stepMetas[i].SpecStage = ov.SpecStage
			}
		}
	}

	var rep SpecDecodeReport
	var (
		totalDraftNs      int64
		totalVerifyNs     int64
		totalRollbackNs   int64
		totalTpSyncNs     int64
		draftTokSum       int
		draftTokSteps     int
		acceptedTokSum    int
		acceptedTokSteps  int
	)

	for i, sa := range stepActs {
		var sc SpecStepCost
		sc.StepIndex = i
		meta := stepMetas[i]
		sc.DraftTokens = meta.DraftTokens
		sc.AcceptedTokens = meta.AcceptedTokens
		sc.SpecAlgo = meta.SpecAlgo
		sc.SpecStage = meta.SpecStage
		if rep.SpecAlgo == "" && meta.SpecAlgo != "" {
			rep.SpecAlgo = meta.SpecAlgo
		}

		for j, a := range sa {
			dur := a.End - a.Start
			if j == 0 || a.Start < sc.StartNanos {
				sc.StartNanos = a.Start
			}
			if a.End > sc.EndNanos {
				sc.EndNanos = a.End
			}
			sc.TotalNanos += dur
			switch classifyAct(a) {
			case specBucketDraft:
				sc.DraftNanos += dur
			case specBucketVerify:
				sc.VerifyNanos += dur
			case specBucketRollback:
				sc.RollbackNanos += dur
			case specBucketTpSync:
				sc.SpecTpSyncNanos += dur
			default:
				sc.OtherNanos += dur
			}
		}
		if sc.AcceptedTokens != nil && *sc.AcceptedTokens > 0 && sc.TotalNanos > 0 {
			v := float64(sc.TotalNanos) / float64(*sc.AcceptedTokens)
			sc.NSPerAcceptedToken = &v
		}
		if sc.DraftTokens != nil {
			draftTokSum += *sc.DraftTokens
			draftTokSteps++
		}
		if sc.AcceptedTokens != nil {
			acceptedTokSum += *sc.AcceptedTokens
			acceptedTokSteps++
		}

		rep.TotalNanos += sc.TotalNanos
		totalDraftNs += sc.DraftNanos
		totalVerifyNs += sc.VerifyNanos
		totalRollbackNs += sc.RollbackNanos
		totalTpSyncNs += sc.SpecTpSyncNanos
		rep.StepCosts = append(rep.StepCosts, sc)
	}

	rep.Steps = len(rep.StepCosts)
	if rep.Steps == 0 {
		return rep
	}

	n := float64(rep.Steps)
	rep.MeanStepNanos = float64(rep.TotalNanos) / n
	rep.MeanDraftNanos = float64(totalDraftNs) / n
	rep.MeanVerifyNanos = float64(totalVerifyNs) / n
	rep.MeanRollbackNanos = float64(totalRollbackNs) / n
	rep.MeanSpecTpSyncNanos = float64(totalTpSyncNs) / n

	if draftTokSteps > 0 {
		tot := draftTokSum
		meanK := float64(draftTokSum) / float64(draftTokSteps)
		rep.TotalDraftTokens = &tot
		rep.MeanDraftTokens = &meanK
	}
	if acceptedTokSteps > 0 {
		tot := acceptedTokSum
		alpha := float64(acceptedTokSum) / float64(acceptedTokSteps)
		rep.TotalAcceptedTokens = &tot
		rep.Alpha = &alpha
		if draftTokSum > 0 {
			rate := float64(acceptedTokSum) / float64(draftTokSum)
			rep.AcceptanceRate = &rate
		}
		if acceptedTokSum > 0 && rep.TotalNanos > 0 {
			nsPerAcc := float64(rep.TotalNanos) / float64(acceptedTokSum)
			rep.NSPerAcceptedToken = &nsPerAcc
		}
	}

	if opts.BaselineTokenNanos > 0 && !math.IsNaN(opts.BaselineTokenNanos) && !math.IsInf(opts.BaselineTokenNanos, 0) {
		t1 := opts.BaselineTokenNanos
		rep.BaselineTokenNanos = &t1
		var verifyOverhead float64
		if opts.VerifyOverheadNanos > 0 {
			verifyOverhead = opts.VerifyOverheadNanos
		} else {
			verifyOverhead = max(0.0, rep.MeanVerifyNanos-t1) + rep.MeanSpecTpSyncNanos
		}
		rep.MeanVerifyOverheadNanos = &verifyOverhead
		alphaMin := (rep.MeanDraftNanos + verifyOverhead + rep.MeanRollbackNanos) / t1
		rep.AlphaMin = &alphaMin
	}

	return rep
}

func phaseToBucket(p timeline.Phase) specCostBucket {
	switch p {
	case timeline.PhaseDraft:
		return specBucketDraft
	case timeline.PhaseVerify:
		return specBucketVerify
	case timeline.PhaseRollback:
		return specBucketRollback
	default:
		return specBucketOther
	}
}

func specStageFromMetadata(m obsprofcore.Metadata) timeline.Phase {
	for _, s := range []string{m.SpecStage, m.Phase} {
		switch strings.ToLower(s) {
		case "draft":
			return timeline.PhaseDraft
		case "verify":
			return timeline.PhaseVerify
		case "rollback":
			return timeline.PhaseRollback
		}
	}
	return ""
}

func specStageFromName(low string) timeline.Phase {
	switch {
	case strings.Contains(low, "rollback") || strings.Contains(low, "rewind_kv") || strings.Contains(low, "revert_kv"):
		return timeline.PhaseRollback
	case strings.Contains(low, "spec_verify") || strings.Contains(low, "eagle_verify") || strings.Contains(low, "target_verify") || strings.Contains(low, "verify_tree") || strings.Contains(low, "forward_verify"):
		return timeline.PhaseVerify
	case strings.Contains(low, "spec_draft") || strings.Contains(low, "eagle_draft") || strings.Contains(low, "draft_model") || strings.Contains(low, "draft_decode") || strings.Contains(low, "draft_extend") || strings.Contains(low, "forward_draft"):
		return timeline.PhaseDraft
	default:
		return ""
	}
}

func enclosingStage(ts int64, journal string, ranges []struct {
	r     timeline.Range
	stage timeline.Phase
}) timeline.Phase {
	var best timeline.Phase
	var bestWidth int64 = -1
	for _, sr := range ranges {
		if sr.r.Journal != "" && journal != "" && sr.r.Journal != journal {
			continue
		}
		if ts < sr.r.Start || ts > sr.r.End {
			continue
		}
		w := sr.r.End - sr.r.Start
		if bestWidth < 0 || w < bestWidth {
			bestWidth = w
			best = sr.stage
		}
	}
	return best
}
