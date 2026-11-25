package advise

import (
	"bufio"
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

// EPDistribution holds per-step tokens-per-expert counts exported from an
// expert-parallel runtime such as SGLang's ExpertDistributionRecorder.
type EPDistribution struct {
	// NumRanks is the expert-parallel group size (EP size). When zero, it is
	// inferred from the analyzed ranks.
	NumRanks int `json:"num_ranks,omitempty"`

	// ExpertsPerRank is the number of local experts hosted on each EP rank.
	// When zero, it is inferred from len(TokensPerExpert) / NumRanks.
	ExpertsPerRank int `json:"experts_per_rank,omitempty"`

	// HiddenBytesPerToken is the payload size in bytes moved per routed token
	// (for example hidden_dim * sizeof(dtype), such as 7168 * 2 = 14336 for
	// BF16). When > 0 and CUPTI per-peer byte records are absent, it enables
	// estimated bytes-per-dispatch reporting.
	HiddenBytesPerToken int64 `json:"hidden_bytes_per_token,omitempty"`

	// Steps are the per-step (or per-layer) routed token counts in execution
	// order.
	Steps []EPStepDistribution `json:"steps"`
}

// EPStepDistribution records routed token counts for one decode/prefill step
// or MoE layer invocation.
type EPStepDistribution struct {
	Step            int     `json:"step,omitempty"`
	Layer           int     `json:"layer,omitempty"`
	TokensPerExpert []int64 `json:"tokens_per_expert"`

	// RankMap, when non-empty, maps expert index e to its owning EP rank.
	// When empty, experts are mapped contiguously: rank = e / ExpertsPerRank.
	RankMap []int `json:"rank_map,omitempty"`
}

// EPBytesProvenance reports how EP transfer byte volumes were obtained.
type EPBytesProvenance string

const (
	// EPBytesMeasured means bytes came from CUPTI P2P memcpy activity records
	// (CUPTI_ACTIVITY_KIND_MEMCPY2 / ActivityMemcpyPtoP4 with peer device IDs).
	EPBytesMeasured EPBytesProvenance = "measured"

	// EPBytesEstimated means CUPTI emitted no per-peer byte records (normal for
	// kernel-initiated DeepEP/NVSHMEM transfers), so bytes were estimated from
	// joined tokens-per-expert * hidden_bytes_per_token.
	EPBytesEstimated EPBytesProvenance = "estimated"

	// EPBytesUnavailable means neither CUPTI P2P memcpy peer records nor
	// hidden_bytes_per_token were available.
	EPBytesUnavailable EPBytesProvenance = "unavailable"
)

// EPPeerBytes aggregates CUPTI-measured P2P memcpy bytes between a source and
// destination CUDA device.
type EPPeerBytes struct {
	SrcDevice  uint32 `json:"src_device"`
	DstDevice  uint32 `json:"dst_device"`
	Copies     int    `json:"copies"`
	TotalBytes uint64 `json:"total_bytes"`
	BytesPerOp uint64 `json:"bytes_per_op"`
}

// EPRankSummary summarizes EP dispatch/combine timing, routed token load, and
// byte volume for one rank.
type EPRankSummary struct {
	Rank                  string  `json:"rank"`
	DispatchCount         int     `json:"dispatch_count"`
	CombineCount          int     `json:"combine_count"`
	DispatchNanos         int64   `json:"dispatch_nanos"`
	CombineNanos          int64   `json:"combine_nanos"`
	TotalEPNanos          int64   `json:"total_ep_nanos"`
	TotalTokens           int64   `json:"total_tokens,omitempty"`
	MeanTokensPerStep     float64 `json:"mean_tokens_per_step,omitempty"`
	TokenLoadRatio        float64 `json:"token_load_ratio,omitempty"`
	HottestExpertID       int     `json:"hottest_expert_id"`
	HottestExpertTokens   int64   `json:"hottest_expert_tokens,omitempty"`
	EstimatedBytesTotal   uint64  `json:"estimated_bytes_total,omitempty"`
	EstimatedBytesPerStep uint64  `json:"estimated_bytes_per_step,omitempty"`
	MeasuredP2PBytesTotal uint64  `json:"measured_p2p_bytes_total,omitempty"`
	MeasuredP2PCopies     int     `json:"measured_p2p_copies,omitempty"`
}

// EPSummary summarizes expert-parallel dispatch/combine communication,
// cross-rank token skew vs transfer/network spread, and byte provenance.
type EPSummary struct {
	DispatchCollectives   int               `json:"dispatch_collectives"`
	CombineCollectives    int               `json:"combine_collectives"`
	JoinedSteps           int               `json:"joined_steps"`
	TotalSpreadNanos      int64             `json:"total_spread_nanos"`
	BaselineTransferNanos int64             `json:"baseline_transfer_nanos"`
	TokenSkewNanos        int64             `json:"token_skew_nanos"`
	TransferResidualNanos int64             `json:"transfer_residual_nanos"`
	TokenSkewSharePct     float64           `json:"token_skew_share_pct"`
	TokenLoadCorrelation  float64           `json:"token_load_correlation,omitempty"`
	TokenImbalanceRatio   float64           `json:"token_imbalance_ratio,omitempty"`
	BusiestRank           string            `json:"busiest_rank,omitempty"`
	HottestExpertID       int               `json:"hottest_expert_id"`
	HottestExpertTokens   int64             `json:"hottest_expert_tokens,omitempty"`
	BytesProvenance       EPBytesProvenance `json:"bytes_provenance"`
	BytesProvenanceNote   string            `json:"bytes_provenance_note"`
	HiddenBytesPerToken   int64             `json:"hidden_bytes_per_token,omitempty"`
	EstimatedBytesPerStep uint64            `json:"estimated_bytes_per_step,omitempty"`
	PeerBytes             []EPPeerBytes     `json:"peer_bytes,omitempty"`
	Ranks                 []EPRankSummary   `json:"ranks"`
}

const ptExportHint = `PyTorch .pt/.pth archives are not parsed directly; export SGLang's ExpertDistributionRecorder output to JSON first, e.g.: python3 -c "import json, torch; d = torch.load('dist.pt', map_location='cpu'); json.dump({'steps': [{'tokens_per_expert': t.tolist()} for t in (d if isinstance(d, list) else [d])]}, open('dist.json', 'w'))"`

// ReadEPDistribution reads an SGLang ExpertDistributionRecorder JSON or JSONL
// file from disk.
func ReadEPDistribution(path string) (*EPDistribution, error) {
	ext := strings.ToLower(filepath.Ext(path))
	if ext == ".pt" || ext == ".pth" {
		return nil, fmt.Errorf("read ep distribution %s: %s", path, ptExportHint)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read ep distribution %s: %w", path, err)
	}
	dist, err := ParseEPDistribution(data)
	if err != nil {
		return nil, fmt.Errorf("read ep distribution %s: %w", path, err)
	}
	return dist, nil
}

// ParseEPDistribution parses SGLang ExpertDistributionRecorder JSON or JSONL
// output into per-step tokens-per-expert counts.
func ParseEPDistribution(data []byte) (*EPDistribution, error) {
	if bytes.HasPrefix(data, []byte("PK\x03\x04")) || (len(data) > 0 && data[0] == 0x80) {
		return nil, errors.New(ptExportHint)
	}
	trimmed := bytes.TrimSpace(data)
	if len(trimmed) == 0 {
		return nil, errors.New("ep distribution: empty input")
	}

	var top any
	if err := json.Unmarshal(trimmed, &top); err == nil {
		return parseEPValue(top)
	}

	// Fall back to JSONL (one JSON object or array per non-empty line).
	dist := &EPDistribution{}
	scanner := bufio.NewScanner(bytes.NewReader(trimmed))
	scanner.Buffer(make([]byte, 64*1024), 16*1024*1024)
	lineNo := 0
	for scanner.Scan() {
		lineNo++
		line := bytes.TrimSpace(scanner.Bytes())
		if len(line) == 0 {
			continue
		}
		var v any
		if err := json.Unmarshal(line, &v); err != nil {
			return nil, fmt.Errorf("ep distribution line %d: %w", lineNo, err)
		}
		sub, err := parseEPValue(v)
		if err != nil {
			return nil, fmt.Errorf("ep distribution line %d: %w", lineNo, err)
		}
		mergeEPMeta(dist, sub)
		dist.Steps = append(dist.Steps, sub.Steps...)
	}
	if err := scanner.Err(); err != nil {
		return nil, fmt.Errorf("ep distribution: %w", err)
	}
	if len(dist.Steps) == 0 {
		return nil, errors.New("ep distribution: no steps found")
	}
	return dist, nil
}

func mergeEPMeta(dst, src *EPDistribution) {
	if dst.NumRanks == 0 && src.NumRanks > 0 {
		dst.NumRanks = src.NumRanks
	}
	if dst.ExpertsPerRank == 0 && src.ExpertsPerRank > 0 {
		dst.ExpertsPerRank = src.ExpertsPerRank
	}
	if dst.HiddenBytesPerToken == 0 && src.HiddenBytesPerToken > 0 {
		dst.HiddenBytesPerToken = src.HiddenBytesPerToken
	}
}

func parseEPValue(v any) (*EPDistribution, error) {
	dist := &EPDistribution{}
	switch x := v.(type) {
	case map[string]any:
		extractEPMeta(x, dist)
		if stepsRaw, ok := x["steps"].([]any); ok {
			if err := appendEPSteps(dist, stepsRaw); err != nil {
				return nil, err
			}
		} else if recsRaw, ok := x["records"].([]any); ok {
			if err := appendEPSteps(dist, recsRaw); err != nil {
				return nil, err
			}
		} else {
			steps, err := parseEPStepObject(x, 0)
			if err != nil {
				return nil, err
			}
			dist.Steps = append(dist.Steps, steps...)
		}
	case []any:
		if err := appendEPSteps(dist, x); err != nil {
			return nil, err
		}
	default:
		return nil, errors.New("ep distribution: expected JSON object or array")
	}
	if len(dist.Steps) == 0 {
		return nil, errors.New("ep distribution: no steps found")
	}
	return dist, nil
}

func extractEPMeta(m map[string]any, dist *EPDistribution) {
	if n := jsonInt(m, "num_ranks", "ep_size", "world_size"); n > 0 {
		dist.NumRanks = n
	}
	if n := jsonInt(m, "experts_per_rank", "num_local_experts"); n > 0 {
		dist.ExpertsPerRank = n
	}
	if b := jsonInt64(m, "hidden_bytes_per_token", "bytes_per_token"); b > 0 {
		dist.HiddenBytesPerToken = b
	} else {
		hs := jsonInt64(m, "hidden_size", "hidden_dim")
		db := jsonInt64(m, "dtype_bytes", "element_bytes")
		if hs > 0 && db > 0 {
			dist.HiddenBytesPerToken = hs * db
		}
	}
}

func appendEPSteps(dist *EPDistribution, items []any) error {
	for idx, raw := range items {
		switch item := raw.(type) {
		case map[string]any:
			sub := &EPDistribution{}
			extractEPMeta(item, sub)
			mergeEPMeta(dist, sub)
			steps, err := parseEPStepObject(item, idx)
			if err != nil {
				return err
			}
			dist.Steps = append(dist.Steps, steps...)
		case []any:
			counts, ok := parseInt64Slice(item)
			if !ok || len(counts) == 0 {
				return fmt.Errorf("ep distribution step %d: expected integer token counts", idx)
			}
			dist.Steps = append(dist.Steps, EPStepDistribution{
				Step:            idx,
				TokensPerExpert: counts,
			})
		default:
			return fmt.Errorf("ep distribution step %d: expected object or array", idx)
		}
	}
	return nil
}

func parseEPStepObject(m map[string]any, defaultStep int) ([]EPStepDistribution, error) {
	step := defaultStep
	if s, ok := jsonIntOK(m, "step", "step_idx", "iter", "iteration"); ok {
		step = s
	}
	layer := jsonInt(m, "layer", "layer_id", "layer_idx")
	rankMap := parseIntSlice(m["rank_map"])
	if len(rankMap) == 0 {
		rankMap = parseIntSlice(m["expert_to_rank"])
	}
	if len(rankMap) == 0 {
		rankMap = parseIntSlice(m["physical_to_rank"])
	}

	// Prefer physical_count over logical_count when both are present because
	// physical counts reflect actual per-GPU expert load after EPLB.
	var rawCounts any
	for _, key := range []string{"physical_count", "tokens_per_expert", "logical_count", "expert_counts", "token_counts", "counts"} {
		if v, ok := m[key]; ok && v != nil {
			rawCounts = v
			break
		}
	}
	if rawCounts == nil {
		return nil, fmt.Errorf("ep distribution step %d: missing tokens_per_expert, physical_count, or logical_count", step)
	}
	arr, ok := rawCounts.([]any)
	if !ok || len(arr) == 0 {
		return nil, fmt.Errorf("ep distribution step %d: empty token counts", step)
	}
	if counts, ok := parseInt64Slice(arr); ok {
		return []EPStepDistribution{{
			Step:            step,
			Layer:           layer,
			TokensPerExpert: counts,
			RankMap:         rankMap,
		}}, nil
	}
	// Handle 2D [num_layers][num_experts] matrices emitted by SGLang.
	var out []EPStepDistribution
	for l, rowRaw := range arr {
		rowArr, ok := rowRaw.([]any)
		if !ok {
			return nil, fmt.Errorf("ep distribution step %d layer %d: expected array of counts", step, l)
		}
		counts, ok := parseInt64Slice(rowArr)
		if !ok || len(counts) == 0 {
			return nil, fmt.Errorf("ep distribution step %d layer %d: invalid token counts", step, l)
		}
		out = append(out, EPStepDistribution{
			Step:            step,
			Layer:           l,
			TokensPerExpert: counts,
			RankMap:         rankMap,
		})
	}
	return out, nil
}

func jsonInt(m map[string]any, keys ...string) int {
	n, _ := jsonIntOK(m, keys...)
	return n
}

func jsonIntOK(m map[string]any, keys ...string) (int, bool) {
	for _, k := range keys {
		if f, ok := m[k].(float64); ok {
			return int(f), true
		}
	}
	return 0, false
}

func jsonInt64(m map[string]any, keys ...string) int64 {
	for _, k := range keys {
		if f, ok := m[k].(float64); ok {
			return int64(f)
		}
	}
	return 0
}

func parseInt64Slice(arr []any) ([]int64, bool) {
	out := make([]int64, 0, len(arr))
	for _, elem := range arr {
		f, ok := elem.(float64)
		if !ok {
			return nil, false
		}
		out = append(out, int64(f))
	}
	return out, true
}

func parseIntSlice(v any) []int {
	arr, ok := v.([]any)
	if !ok {
		return nil
	}
	out := make([]int, 0, len(arr))
	for _, elem := range arr {
		f, ok := elem.(float64)
		if !ok {
			return nil
		}
		out = append(out, int(f))
	}
	return out
}

// analyzeEP joins matched EP dispatch/combine collectives with optional
// per-step tokens-per-expert counts and CUPTI P2P memcpy peer byte records.
func analyzeEP(ranks []Rank, allStreams []map[uint32][]timeline.Event, matches []matchedCollective, dist *EPDistribution) (*EPSummary, *Item) {
	nRanks := len(ranks)
	if nRanks < 2 {
		return nil, nil
	}

	type epMatch struct {
		kind  string
		start uint64
		durs  []int64
	}
	var epMatches []epMatch
	for _, m := range matches {
		if len(m.evs) != nRanks {
			continue
		}
		kind := commKind(m.evs[0])
		if !isEPCommKind(kind) {
			continue
		}
		durs := make([]int64, nRanks)
		for i, ev := range m.evs {
			if ev.End > ev.Start {
				durs[i] = int64(ev.End - ev.Start)
			}
		}
		epMatches = append(epMatches, epMatch{kind: kind, start: m.evs[0].Start, durs: durs})
	}

	// Collect CUPTI P2P memcpy bytes (CUPTI_ACTIVITY_KIND_MEMCPY2 / ActivityMemcpyPtoP4).
	type peerKey struct{ src, dst uint32 }
	type peerAgg struct {
		copies int
		bytes  uint64
	}
	peers := make(map[peerKey]*peerAgg)
	rankP2PBytes := make([]uint64, nRanks)
	rankP2PCopies := make([]int, nRanks)
	for i, streams := range allStreams {
		for _, evs := range streams {
			for _, ev := range evs {
				if !strings.EqualFold(ev.Subtype, "memcpy") || cupti.ActivityMemcpyKind(ev.CopyKind) != cupti.ActivityMemcpyKindPtop {
					continue
				}
				if ev.Bytes == 0 {
					continue
				}
				rankP2PBytes[i] += ev.Bytes
				rankP2PCopies[i]++
				if ev.HasPeerDevices {
					k := peerKey{src: ev.SrcDevice, dst: ev.DstDevice}
					pa := peers[k]
					if pa == nil {
						pa = &peerAgg{}
						peers[k] = pa
					}
					pa.copies++
					pa.bytes += ev.Bytes
				}
			}
		}
	}

	if len(epMatches) == 0 && len(peers) == 0 && dist == nil {
		return nil, nil
	}

	sort.Slice(epMatches, func(i, j int) bool { return epMatches[i].start < epMatches[j].start })

	rankRows := make([]EPRankSummary, nRanks)
	for i, r := range ranks {
		rankRows[i] = EPRankSummary{
			Rank:                  r.Name,
			HottestExpertID:       -1,
			MeasuredP2PBytesTotal: rankP2PBytes[i],
			MeasuredP2PCopies:     rankP2PCopies[i],
		}
	}

	// Group EP collectives into steps: each dispatch starts a step and a
	// following combine belongs to that same step. If only combines exist,
	// each combine is its own step.
	type epStep struct {
		durs   []int64
		spread int64
		base   int64
	}
	var epSteps []epStep
	var dispatchCount, combineCount int
	var totalSpread, baselineTransfer int64
	hasDispatch := false
	for _, em := range epMatches {
		if em.kind == commKindEPDispatch {
			hasDispatch = true
			break
		}
	}

	for _, em := range epMatches {
		minDur, maxDur := em.durs[0], em.durs[0]
		for i, d := range em.durs {
			if d < minDur {
				minDur = d
			}
			if d > maxDur {
				maxDur = d
			}
			if em.kind == commKindEPDispatch {
				rankRows[i].DispatchCount++
				rankRows[i].DispatchNanos += d
			} else {
				rankRows[i].CombineCount++
				rankRows[i].CombineNanos += d
			}
			rankRows[i].TotalEPNanos += d
		}
		if em.kind == commKindEPDispatch {
			dispatchCount++
		} else {
			combineCount++
		}
		spread := maxDur - minDur
		totalSpread += spread
		baselineTransfer += minDur

		startNewStep := len(epSteps) == 0 ||
			(hasDispatch && em.kind == commKindEPDispatch) ||
			(!hasDispatch && em.kind == commKindEPCombine)
		if startNewStep {
			dursCopy := append([]int64(nil), em.durs...)
			epSteps = append(epSteps, epStep{durs: dursCopy, spread: spread, base: minDur})
		} else {
			cur := &epSteps[len(epSteps)-1]
			for i, d := range em.durs {
				cur.durs[i] += d
			}
			cur.spread += spread
			cur.base += minDur
		}
	}

	summary := &EPSummary{
		DispatchCollectives:   dispatchCount,
		CombineCollectives:    combineCount,
		TotalSpreadNanos:      totalSpread,
		BaselineTransferNanos: baselineTransfer,
		TransferResidualNanos: totalSpread,
		HottestExpertID:       -1,
		Ranks:                 rankRows,
	}

	// Populate CUPTI P2P peer bytes sorted deterministically.
	if len(peers) > 0 {
		peerList := make([]EPPeerBytes, 0, len(peers))
		for k, pa := range peers {
			var perOp uint64
			if pa.copies > 0 {
				perOp = pa.bytes / uint64(pa.copies)
			}
			peerList = append(peerList, EPPeerBytes{
				SrcDevice:  k.src,
				DstDevice:  k.dst,
				Copies:     pa.copies,
				TotalBytes: pa.bytes,
				BytesPerOp: perOp,
			})
		}
		sort.Slice(peerList, func(i, j int) bool {
			if peerList[i].SrcDevice != peerList[j].SrcDevice {
				return peerList[i].SrcDevice < peerList[j].SrcDevice
			}
			return peerList[i].DstDevice < peerList[j].DstDevice
		})
		summary.PeerBytes = peerList
	}

	// Join per-step tokens-per-expert distribution when supplied.
	if dist != nil && len(dist.Steps) > 0 {
		summary.HiddenBytesPerToken = dist.HiddenBytesPerToken
		joinedSteps := len(dist.Steps)
		if len(epSteps) > 0 && len(epSteps) < joinedSteps {
			joinedSteps = len(epSteps)
		}
		summary.JoinedSteps = joinedSteps

		expertTotals := make(map[int]int64)
		expertRank := make(map[int]int)
		var tokenSkewTotal int64

		for s := 0; s < joinedSteps; s++ {
			step := dist.Steps[s]
			rankTokens := make([]int64, nRanks)
			expertsPerRank := dist.ExpertsPerRank
			if expertsPerRank <= 0 && len(step.TokensPerExpert) > 0 {
				expertsPerRank = (len(step.TokensPerExpert) + nRanks - 1) / nRanks
			}
			for e, tok := range step.TokensPerExpert {
				rIdx := 0
				if len(step.RankMap) == len(step.TokensPerExpert) {
					rIdx = step.RankMap[e]
				} else if expertsPerRank > 0 {
					rIdx = e / expertsPerRank
				}
				if rIdx < 0 || rIdx >= nRanks {
					continue
				}
				rankTokens[rIdx] += tok
				expertTotals[e] += tok
				expertRank[e] = rIdx
			}
			for i := 0; i < nRanks; i++ {
				summary.Ranks[i].TotalTokens += rankTokens[i]
			}
			if s < len(epSteps) {
				tokenSkewTotal += estimateStepTokenSkew(epSteps[s].durs, rankTokens, epSteps[s].spread)
			}
		}

		if tokenSkewTotal > totalSpread {
			tokenSkewTotal = totalSpread
		}
		summary.TokenSkewNanos = tokenSkewTotal
		summary.TransferResidualNanos = totalSpread - tokenSkewTotal
		if totalSpread > 0 {
			summary.TokenSkewSharePct = float64(tokenSkewTotal) / float64(totalSpread) * 100
		}

		// Compute per-rank token load ratios, hottest experts, and correlation.
		var totalTokensAll int64
		for i := range summary.Ranks {
			totalTokensAll += summary.Ranks[i].TotalTokens
			if joinedSteps > 0 {
				summary.Ranks[i].MeanTokensPerStep = float64(summary.Ranks[i].TotalTokens) / float64(joinedSteps)
			}
		}
		meanRankTokens := float64(totalTokensAll) / float64(nRanks)
		busiestIdx := -1
		for i := range summary.Ranks {
			if meanRankTokens > 0 {
				summary.Ranks[i].TokenLoadRatio = float64(summary.Ranks[i].TotalTokens) / meanRankTokens
			}
			if busiestIdx < 0 || summary.Ranks[i].TotalTokens > summary.Ranks[busiestIdx].TotalTokens {
				busiestIdx = i
			}
		}
		if busiestIdx >= 0 && summary.Ranks[busiestIdx].TotalTokens > 0 {
			summary.BusiestRank = summary.Ranks[busiestIdx].Rank
			summary.TokenImbalanceRatio = summary.Ranks[busiestIdx].TokenLoadRatio
		}

		// Hottest expert per rank and overall (for the busiest rank).
		for e, tok := range expertTotals {
			rIdx, ok := expertRank[e]
			if !ok || rIdx < 0 || rIdx >= nRanks {
				continue
			}
			if summary.Ranks[rIdx].HottestExpertID < 0 || tok > summary.Ranks[rIdx].HottestExpertTokens ||
				(tok == summary.Ranks[rIdx].HottestExpertTokens && e < summary.Ranks[rIdx].HottestExpertID) {
				summary.Ranks[rIdx].HottestExpertID = e
				summary.Ranks[rIdx].HottestExpertTokens = tok
			}
		}
		if busiestIdx >= 0 && summary.Ranks[busiestIdx].HottestExpertID >= 0 {
			summary.HottestExpertID = summary.Ranks[busiestIdx].HottestExpertID
			summary.HottestExpertTokens = summary.Ranks[busiestIdx].HottestExpertTokens
		}

		// Pearson correlation between per-rank tokens and per-rank EP duration.
		if len(epMatches) > 0 {
			xs := make([]float64, nRanks)
			ys := make([]float64, nRanks)
			for i := range summary.Ranks {
				xs[i] = float64(summary.Ranks[i].TotalTokens)
				ys[i] = float64(summary.Ranks[i].TotalEPNanos)
			}
			summary.TokenLoadCorrelation = pearsonCorrelation(xs, ys)
		}

		if dist.HiddenBytesPerToken > 0 && joinedSteps > 0 {
			for i := range summary.Ranks {
				est := uint64(summary.Ranks[i].TotalTokens) * uint64(dist.HiddenBytesPerToken)
				summary.Ranks[i].EstimatedBytesTotal = est
				summary.Ranks[i].EstimatedBytesPerStep = est / uint64(joinedSteps)
			}
			summary.EstimatedBytesPerStep = (uint64(totalTokensAll) * uint64(dist.HiddenBytesPerToken)) / uint64(joinedSteps)
		}
	} else if len(epMatches) > 0 {
		// Without distribution, name the slowest EP rank as busiest.
		slowest := 0
		for i := 1; i < nRanks; i++ {
			if summary.Ranks[i].TotalEPNanos > summary.Ranks[slowest].TotalEPNanos {
				slowest = i
			}
		}
		if summary.Ranks[slowest].TotalEPNanos > 0 {
			summary.BusiestRank = summary.Ranks[slowest].Rank
		}
	}

	// Bytes provenance (CUPTI MEMCPY2 measured vs estimated vs unavailable).
	switch {
	case len(summary.PeerBytes) > 0:
		summary.BytesProvenance = EPBytesMeasured
		summary.BytesProvenanceNote = "Measured from CUPTI P2P memcpy activity records (CUPTI_ACTIVITY_KIND_MEMCPY2 / ActivityMemcpyPtoP4)."
	case summary.HiddenBytesPerToken > 0 && summary.JoinedSteps > 0:
		summary.BytesProvenance = EPBytesEstimated
		summary.BytesProvenanceNote = "Estimated from joined tokens-per-expert * hidden_bytes_per_token; FlashInfer/TRT-LLM/DeepEP kernels perform kernel-initiated NVLink P2P loads/stores which CUPTI MEMCPY2 does not observe (CUPTI_ACTIVITY_KIND_MEMCPY2 only covers explicit P2P memcpys), so bytes per peer are estimated from token counts rather than measured by MEMCPY2."
	default:
		summary.BytesProvenance = EPBytesUnavailable
		summary.BytesProvenanceNote = "Unavailable: FlashInfer/TRT-LLM/DeepEP kernels perform kernel-initiated NVLink P2P loads/stores which CUPTI MEMCPY2 does not observe (CUPTI_ACTIVITY_KIND_MEMCPY2 only covers explicit P2P memcpys), and hidden_bytes_per_token was not provided to estimate bytes per peer from token counts."
	}

	item := buildEPSkewItem(summary)
	return summary, item
}

// estimateStepTokenSkew estimates how much of one step's cross-rank EP
// duration spread is attributable to uneven routed token counts across ranks.
func estimateStepTokenSkew(durs, tokens []int64, spread int64) int64 {
	if spread <= 0 || len(durs) != len(tokens) || len(durs) < 2 {
		return 0
	}
	n := float64(len(durs))
	var sumT, sumD float64
	minT, maxT := tokens[0], tokens[0]
	for i := range durs {
		t := float64(tokens[i])
		d := float64(durs[i])
		sumT += t
		sumD += d
		if tokens[i] < minT {
			minT = tokens[i]
		}
		if tokens[i] > maxT {
			maxT = tokens[i]
		}
	}
	if maxT <= minT || sumT <= 0 {
		return 0
	}
	meanT := sumT / n
	meanD := sumD / n
	var cov, varT float64
	for i := range durs {
		dt := float64(tokens[i]) - meanT
		dd := float64(durs[i]) - meanD
		cov += dt * dd
		varT += dt * dt
	}
	if varT <= 0 || cov <= 0 {
		return 0
	}
	slope := cov / varT
	// Cap slope at mean duration per token so a fixed network stall on one
	// rank is not attributed beyond linear token scaling.
	maxSlope := meanD / meanT
	if slope > maxSlope {
		slope = maxSlope
	}
	explained := int64(math.Round(slope * float64(maxT-minT)))
	if explained < 0 {
		return 0
	}
	if explained > spread {
		return spread
	}
	return explained
}

func pearsonCorrelation(xs, ys []float64) float64 {
	if len(xs) != len(ys) || len(xs) < 2 {
		return 0
	}
	n := float64(len(xs))
	var mx, my float64
	for i := range xs {
		mx += xs[i]
		my += ys[i]
	}
	mx /= n
	my /= n
	var num, dx2, dy2 float64
	for i := range xs {
		dx := xs[i] - mx
		dy := ys[i] - my
		num += dx * dy
		dx2 += dx * dx
		dy2 += dy * dy
	}
	if dx2 <= 0 || dy2 <= 0 {
		return 0
	}
	return num / math.Sqrt(dx2*dy2)
}

func buildEPSkewItem(s *EPSummary) *Item {
	if s == nil {
		return nil
	}
	if s.JoinedSteps == 0 && s.TotalSpreadNanos == 0 {
		return nil
	}
	if s.JoinedSteps == 0 {
		return &Item{
			Rule:                     "ep-skew",
			Severity:                 SeverityCost,
			Category:                 CategoryCommunication,
			EvidenceLevel:            EvidenceSuspected,
			DeviceTimeNanos:          s.TotalSpreadNanos,
			magnitude:                fmt.Sprintf("%.3f ms EP spread across ranks", float64(s.TotalSpreadNanos)/1e6),
			Finding:                  fmt.Sprintf("Expert-parallel dispatch/combine spread: across %d dispatch and %d combine collectives, cross-rank duration spread totaled %.3f ms (baseline transfer %.3f ms); slowest rank %s. Per-step tokens-per-expert counts were not supplied, so token skew cannot be separated from network/transfer delay. Bytes provenance: %s (%s)", s.DispatchCollectives, s.CombineCollectives, float64(s.TotalSpreadNanos)/1e6, float64(s.BaselineTransferNanos)/1e6, s.BusiestRank, s.BytesProvenance, s.BytesProvenanceNote),
			ActionableRecommendation: "Pass -ep-distribution FILE (SGLang ExpertDistributionRecorder JSON/JSONL) to cudaprof advise to separate MoE token routing skew from transfer/network latency.",
			NextMeasurement:          "re-run cudaprof advise with -ep-distribution <recorder.json> on the same multi-rank capture",
		}
	}

	transferTotalNanos := s.BaselineTransferNanos + s.TransferResidualNanos
	finding := fmt.Sprintf(
		"Expert-parallel dispatch/combine skew across %d joined step(s) (%d dispatch, %d combine): cross-rank duration spread totaled %.3f ms, split into %.3f ms token skew (%.1f%% of spread) vs %.3f ms transfer/network residual (plus %.3f ms baseline transfer; %.3f ms total transfer/network). Busiest rank: %s (token imbalance %.2fx max/mean",
		s.JoinedSteps, s.DispatchCollectives, s.CombineCollectives,
		float64(s.TotalSpreadNanos)/1e6,
		float64(s.TokenSkewNanos)/1e6, s.TokenSkewSharePct,
		float64(s.TransferResidualNanos)/1e6,
		float64(s.BaselineTransferNanos)/1e6,
		float64(transferTotalNanos)/1e6,
		s.BusiestRank, s.TokenImbalanceRatio,
	)
	if s.HottestExpertID >= 0 {
		finding += fmt.Sprintf(", hottest expert %d with %d tokens", s.HottestExpertID, s.HottestExpertTokens)
	}
	finding += ")."
	switch s.BytesProvenance {
	case EPBytesMeasured:
		finding += fmt.Sprintf(" Bytes per peer: measured from CUPTI P2P memcpy2 across %d peer pair(s).", len(s.PeerBytes))
	case EPBytesEstimated:
		finding += fmt.Sprintf(" Estimated volume: %.2f MiB/step across ranks (%d B/token; %s).", float64(s.EstimatedBytesPerStep)/(1024*1024), s.HiddenBytesPerToken, s.BytesProvenanceNote)
	default:
		finding += fmt.Sprintf(" Bytes per dispatch: %s (%s)", s.BytesProvenance, s.BytesProvenanceNote)
	}

	severity := SeverityCost
	var rec string
	if s.TokenSkewNanos > 0 && (s.TokenSkewSharePct >= 40 || s.TokenImbalanceRatio >= 1.25) {
		rec = fmt.Sprintf("Enable or retune EPLB (Expert Parallelism Load Balancer) and replicate hot expert %d off rank %s (%.2fx max/mean token load) to cut the %.3f ms token-skew component; then overlap remaining transfer with shared-expert or attention compute.",
			s.HottestExpertID, s.BusiestRank, s.TokenImbalanceRatio, float64(s.TokenSkewNanos)/1e6)
	} else {
		if s.TotalSpreadNanos == 0 {
			severity = SeverityContext
		}
		rec = fmt.Sprintf("Token routing is balanced (%.2fx max/mean), so the %.3f ms EP spread is dominated by transfer/network latency or host arrival jitter rather than expert skew. Inspect NVLink/RDMA fabric congestion, NIC placement, and pre-dispatch host launch cadence instead of expert replication.",
			s.TokenImbalanceRatio, float64(s.TransferResidualNanos)/1e6)
	}

	return &Item{
		Rule:                     "ep-skew",
		Severity:                 severity,
		Category:                 CategoryCommunication,
		EvidenceLevel:            EvidenceObserved,
		DeviceTimeNanos:          s.TotalSpreadNanos,
		magnitude:                fmt.Sprintf("%.3f ms token skew vs %.3f ms transfer residual (%.2fx token imbalance)", float64(s.TokenSkewNanos)/1e6, float64(s.TransferResidualNanos)/1e6, s.TokenImbalanceRatio),
		Finding:                  finding,
		ActionableRecommendation: rec,
		NextMeasurement:          "re-capture multi-rank EP dispatch/combine with SGLang ExpertDistributionRecorder after EPLB rebalancing or fabric tuning",
	}
}

func (s *EPSummary) writeMarkdown(sb *strings.Builder) {
	if s == nil {
		return
	}
	fmt.Fprintf(sb, "### Expert-parallel dispatch/combine\n\n%d dispatch, %d combine matched collectives",
		s.DispatchCollectives, s.CombineCollectives)
	if s.JoinedSteps > 0 {
		fmt.Fprintf(sb, " (%d joined step(s)); cross-rank spread %.3f ms = %.3f ms token skew (%.1f%%) + %.3f ms transfer residual (baseline transfer %.3f ms); busiest rank %s (%.2fx max/mean",
			s.JoinedSteps, float64(s.TotalSpreadNanos)/1e6, float64(s.TokenSkewNanos)/1e6, s.TokenSkewSharePct,
			float64(s.TransferResidualNanos)/1e6, float64(s.BaselineTransferNanos)/1e6, s.BusiestRank, s.TokenImbalanceRatio)
		if s.HottestExpertID >= 0 {
			fmt.Fprintf(sb, ", hottest expert %d", s.HottestExpertID)
		}
		sb.WriteString(")")
	} else {
		fmt.Fprintf(sb, "; cross-rank spread %.3f ms (baseline transfer %.3f ms)",
			float64(s.TotalSpreadNanos)/1e6, float64(s.BaselineTransferNanos)/1e6)
	}
	if s.BytesProvenance != EPBytesMeasured && s.BytesProvenanceNote != "" {
		fmt.Fprintf(sb, ". Bytes provenance: %s (%s)\n\n", s.BytesProvenance, s.BytesProvenanceNote)
	} else {
		fmt.Fprintf(sb, ". Bytes provenance: %s.\n\n", s.BytesProvenance)
	}

	sb.WriteString("| rank | dispatch ms | combine ms | total EP ms | tokens | load ratio | hottest expert | bytes/step |\n|---|---:|---:|---:|---:|---:|---:|---:|\n")
	for _, r := range s.Ranks {
		tokStr, ratioStr, hotStr, bytesStr := "-", "-", "-", "-"
		if s.JoinedSteps > 0 {
			tokStr = fmt.Sprintf("%d", r.TotalTokens)
			ratioStr = fmt.Sprintf("%.2fx", r.TokenLoadRatio)
			if r.HottestExpertID >= 0 {
				hotStr = fmt.Sprintf("e%d (%d)", r.HottestExpertID, r.HottestExpertTokens)
			}
		}
		if r.MeasuredP2PBytesTotal > 0 {
			bytesStr = fmt.Sprintf("%.2f MiB (P2P)", float64(r.MeasuredP2PBytesTotal)/(1024*1024))
		} else if r.EstimatedBytesPerStep > 0 {
			bytesStr = fmt.Sprintf("%.2f MiB (est)", float64(r.EstimatedBytesPerStep)/(1024*1024))
		}
		fmt.Fprintf(sb, "| %s | %.3f | %.3f | %.3f | %s | %s | %s | %s |\n",
			r.Rank, float64(r.DispatchNanos)/1e6, float64(r.CombineNanos)/1e6, float64(r.TotalEPNanos)/1e6,
			tokStr, ratioStr, hotStr, bytesStr)
	}
	sb.WriteString("\n")
	if len(s.PeerBytes) > 0 {
		sb.WriteString("| src device | dst device | P2P copies | total MiB | KiB/copy |\n|---:|---:|---:|---:|---:|\n")
		for _, p := range s.PeerBytes {
			fmt.Fprintf(sb, "| %d | %d | %d | %.2f | %.1f |\n",
				p.SrcDevice, p.DstDevice, p.Copies, float64(p.TotalBytes)/(1024*1024), float64(p.BytesPerOp)/1024)
		}
		sb.WriteString("\n")
	}
}
