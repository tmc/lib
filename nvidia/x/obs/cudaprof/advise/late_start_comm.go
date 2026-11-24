package advise

import (
	"fmt"
	"sort"
	"strings"
)

const (
	// lateStartCommMinCollectives is the minimum number of significant-skew
	// matched collectives (and late starts by one rank) required to emit a
	// late-start-comm-kernel finding.
	lateStartCommMinCollectives = 2

	// lateStartCommMinDelayNanos is the minimum start-timestamp spread between
	// the earliest and latest rank in a matched collective to treat it as a
	// meaningful late-start signal rather than sub-10us launch jitter.
	lateStartCommMinDelayNanos = 10_000

	// lateStartCommMinLastShare is the minimum fraction of significant-skew
	// matched collectives in which one rank must start last to be flagged by
	// the late-start-comm-kernel rule.
	lateStartCommMinLastShare = 0.50
)

// LateStartCommRank summarizes one rank's collective kernel start-timestamp
// delays relative to the earliest peer in each matched collective group.
type LateStartCommRank struct {
	Name                 string  `json:"name"`
	LateStartCount       int     `json:"late_start_count"`
	TotalLastCount       int     `json:"total_last_count"`
	MeanStartDelayNanos  int64   `json:"mean_start_delay_nanos"`
	TotalStartDelayNanos int64   `json:"total_start_delay_nanos,omitempty"`
	DelaySharePct        float64 `json:"delay_share_pct,omitempty"`
	P95StartDelayNanos   int64   `json:"p95_start_delay_nanos"`
	MaxStartDelayNanos   int64   `json:"max_start_delay_nanos"`
	LastSharePct         float64 `json:"last_share_pct"`
}

// LateStartCommSummary is the HTA-style second straggler signal based on
// collective kernel start timestamps across matched collective groups.
type LateStartCommSummary struct {
	MatchedCollectives        int                 `json:"matched_collectives"`
	SignificantCollectives    int                 `json:"significant_collectives"`
	MinDelayNanos             int64               `json:"min_delay_nanos"`
	Straggler                 string              `json:"straggler,omitempty"`
	LatenessStraggler         string              `json:"lateness_straggler,omitempty"`
	LatenessStragglerSharePct float64             `json:"lateness_straggler_share_pct,omitempty"`
	RankSkewStraggler         string              `json:"rank_skew_straggler,omitempty"`
	Agreement                 string              `json:"agreement"`
	Ranks                     []LateStartCommRank `json:"ranks"`
}

// analyzeLateStartComm evaluates the HTA late-start-comm-kernel straggler
// signal: for each matched collective group across ranks, it compares each
// rank's kernel start timestamp against the earliest peer's start timestamp,
// computes per-rank late-start counts and mean/p95 start delays, and reports
// agreement or divergence with the rank-skew straggler.
func analyzeLateStartComm(
	ranks []Rank,
	matches []matchedCollective,
	offsets []int64,
	rankSkewStraggler string,
	align Alignment,
	cu *ClockUncertaintySummary,
) (*LateStartCommSummary, *Item) {
	if len(ranks) < 2 || len(matches) == 0 {
		return nil, nil
	}

	delays := make([][]int64, len(ranks))
	delaySum := make([]int64, len(ranks))
	delayMax := make([]int64, len(ranks))
	totalLast := make([]int, len(ranks))
	lateStartCount := make([]int, len(ranks))
	lateStartDelaySum := make([]int64, len(ranks))
	significant := 0

	for _, m := range matches {
		earliest, latest, lastRank := int64(0), int64(0), 0
		for i, ev := range m.evs {
			st := int64(ev.Start) + offsets[i]
			if i == 0 || st < earliest {
				earliest = st
			}
			if i == 0 || st > latest {
				latest, lastRank = st, i
			}
		}
		totalLast[lastRank]++
		spread := latest - earliest
		if spread >= lateStartCommMinDelayNanos {
			significant++
			lateStartCount[lastRank]++
			lateStartDelaySum[lastRank] += spread
		}
		for i, ev := range m.evs {
			d := (int64(ev.Start) + offsets[i]) - earliest
			delays[i] = append(delays[i], d)
			delaySum[i] += d
			if d > delayMax[i] {
				delayMax[i] = d
			}
		}
	}

	var totalDelaySum int64
	for i := range delaySum {
		totalDelaySum += delaySum[i]
	}

	rankStats := make([]LateStartCommRank, len(ranks))
	n := int64(len(matches))
	for i, r := range ranks {
		var sharePct float64
		if significant > 0 {
			sharePct = float64(lateStartCount[i]) * 100.0 / float64(significant)
		}
		var delaySharePct float64
		if totalDelaySum > 0 {
			delaySharePct = float64(delaySum[i]) * 100.0 / float64(totalDelaySum)
		}
		rankStats[i] = LateStartCommRank{
			Name:                 r.Name,
			LateStartCount:       lateStartCount[i],
			TotalLastCount:       totalLast[i],
			MeanStartDelayNanos:  delaySum[i] / n,
			TotalStartDelayNanos: delaySum[i],
			DelaySharePct:        delaySharePct,
			P95StartDelayNanos:   p95Int64(delays[i]),
			MaxStartDelayNanos:   delayMax[i],
			LastSharePct:         sharePct,
		}
	}

	// Pick the rank with the highest LateStartCount (tie-broken by mean delay).
	order := make([]int, len(ranks))
	for i := range order {
		order[i] = i
	}
	sort.Slice(order, func(a, b int) bool {
		ia, ib := order[a], order[b]
		if rankStats[ia].LateStartCount != rankStats[ib].LateStartCount {
			return rankStats[ia].LateStartCount > rankStats[ib].LateStartCount
		}
		if rankStats[ia].MeanStartDelayNanos != rankStats[ib].MeanStartDelayNanos {
			return rankStats[ia].MeanStartDelayNanos > rankStats[ib].MeanStartDelayNanos
		}
		return rankStats[ia].Name < rankStats[ib].Name
	})

	// Pick the rank with the highest cumulative start delay (lateness-weighted).
	delayOrder := make([]int, len(ranks))
	for i := range delayOrder {
		delayOrder[i] = i
	}
	sort.Slice(delayOrder, func(a, b int) bool {
		ia, ib := delayOrder[a], delayOrder[b]
		if rankStats[ia].TotalStartDelayNanos != rankStats[ib].TotalStartDelayNanos {
			return rankStats[ia].TotalStartDelayNanos > rankStats[ib].TotalStartDelayNanos
		}
		if rankStats[ia].LateStartCount != rankStats[ib].LateStartCount {
			return rankStats[ia].LateStartCount > rankStats[ib].LateStartCount
		}
		return rankStats[ia].Name < rankStats[ib].Name
	})
	bestDelayIdx := delayOrder[0]
	var secondDelay int64
	if len(delayOrder) > 1 {
		secondDelay = rankStats[delayOrder[1]].TotalStartDelayNanos
	}
	latenessStraggler := ""
	var latenessStragglerSharePct float64
	if totalDelaySum > 0 && rankStats[bestDelayIdx].TotalStartDelayNanos > secondDelay {
		latenessStraggler = rankStats[bestDelayIdx].Name
		latenessStragglerSharePct = rankStats[bestDelayIdx].DelaySharePct
	}

	bestIdx := order[0]
	secondCount := 0
	if len(order) > 1 {
		secondCount = rankStats[order[1]].LateStartCount
	}

	straggler := ""
	if significant >= lateStartCommMinCollectives &&
		rankStats[bestIdx].LateStartCount >= lateStartCommMinCollectives &&
		rankStats[bestIdx].LateStartCount > secondCount &&
		float64(rankStats[bestIdx].LateStartCount)/float64(significant) >= lateStartCommMinLastShare {
		straggler = rankStats[bestIdx].Name
	}

	agreement := "none"
	if straggler != "" {
		switch {
		case rankSkewStraggler == "":
			agreement = "rank-skew-no-majority"
		case straggler == rankSkewStraggler:
			agreement = "agrees"
		default:
			agreement = "diverges"
		}
	}

	summary := &LateStartCommSummary{
		MatchedCollectives:        len(matches),
		SignificantCollectives:    significant,
		MinDelayNanos:             lateStartCommMinDelayNanos,
		Straggler:                 straggler,
		LatenessStraggler:         latenessStraggler,
		LatenessStragglerSharePct: latenessStragglerSharePct,
		RankSkewStraggler:         rankSkewStraggler,
		Agreement:                 agreement,
		Ranks:                     rankStats,
	}

	if straggler == "" {
		return summary, nil
	}

	best := rankStats[bestIdx]
	evidence := EvidenceObserved
	if align == AlignCollective {
		evidence = EvidenceSuspected
	}

	var agreeNote string
	switch agreement {
	case "agrees":
		agreeNote = fmt.Sprintf("Agrees with rank-skew (both identify %s).", straggler)
	case "diverges":
		agreeNote = fmt.Sprintf("Diverges from rank-skew (rank-skew identified %s across all %d collectives, while %s owns %d/%d collectives with >=%.0f us start delay).",
			rankSkewStraggler, len(matches), straggler, best.LateStartCount, significant, float64(lateStartCommMinDelayNanos)/1e3)
	case "rank-skew-no-majority":
		agreeNote = fmt.Sprintf("Sharpens rank-skew (rank-skew had no majority across all %d collectives, while %s consistently starts last in %d/%d collectives with >=%.0f us start delay).",
			len(matches), straggler, best.LateStartCount, significant, float64(lateStartCommMinDelayNanos)/1e3)
	}

	finding := fmt.Sprintf("Rank %s consistently started its collective kernel last in %d of %d matched collectives with >=%.0f us start spread (%d total matched; mean start delay %.1f us, p95 %.1f us). %s",
		best.Name, best.LateStartCount, significant, float64(lateStartCommMinDelayNanos)/1e3, len(matches),
		float64(best.MeanStartDelayNanos)/1e3, float64(best.P95StartDelayNanos)/1e3, agreeNote)
	if latenessStraggler != "" && latenessStraggler != straggler {
		topLate := rankStats[bestDelayIdx]
		finding += fmt.Sprintf(" Note: arrival-count ranking diverges from lateness-cost ranking -- rank %s accounts for %.3f ms total start delay (%.1f%% of all start delay, max %.1f us) vs %s's %.3f ms (%.1f%%).",
			topLate.Name, float64(topLate.TotalStartDelayNanos)/1e6, topLate.DelaySharePct, float64(topLate.MaxStartDelayNanos)/1e3,
			best.Name, float64(best.TotalStartDelayNanos)/1e6, best.DelaySharePct)
	} else if latenessStraggler == straggler {
		finding += fmt.Sprintf(" Total start delay: %.3f ms (%.1f%% of all start delay).",
			float64(best.TotalStartDelayNanos)/1e6, best.DelaySharePct)
	}
	finding += formatClockUncertaintySentence(cu, "p95 start delay", float64(best.P95StartDelayNanos)/1e3)

	item := Item{
		Rule:                     "late-start-comm-kernel",
		Severity:                 SeverityCost,
		Category:                 CategoryCommunication,
		EvidenceLevel:            evidence,
		DeviceTimeNanos:          lateStartDelaySum[bestIdx],
		magnitude:                fmt.Sprintf("rank %s late-start %d/%d collectives, p95 %.1f us", best.Name, best.LateStartCount, significant, float64(best.P95StartDelayNanos)/1e3),
		Finding:                  finding,
		ActionableRecommendation: fmt.Sprintf("Inspect compute kernels and host launch latency immediately preceding collective kernels on rank %s; starting the communication kernel last stalls all peer ranks waiting inside the collective.", best.Name),
		NextMeasurement:          "per-rank NVTX ranges and host launch timestamps preceding collective kernels on the late-start rank",
	}
	return summary, &item
}

func (ls *LateStartCommSummary) writeMarkdown(sb *strings.Builder) {
	if ls == nil || len(ls.Ranks) == 0 {
		return
	}
	fmt.Fprintf(sb, "### Late-start comm kernel\n\n%d/%d matched collectives had >=%.0f us start spread",
		ls.SignificantCollectives, ls.MatchedCollectives, float64(ls.MinDelayNanos)/1e3)
	if ls.Straggler != "" {
		fmt.Fprintf(sb, "; late-start straggler %s (%s with rank-skew)", ls.Straggler, ls.Agreement)
	}
	if ls.LatenessStraggler != "" && ls.LatenessStraggler != ls.Straggler {
		fmt.Fprintf(sb, "; top lateness-cost rank %s (%.1f%% of start delay)", ls.LatenessStraggler, ls.LatenessStragglerSharePct)
	}
	sb.WriteString(".\n\n| rank | late-start count | share % | mean start delay us | total delay ms | delay share % | p95 start delay us | max start delay us |\n|---|---:|---:|---:|---:|---:|---:|---:|\n")
	for _, r := range ls.Ranks {
		fmt.Fprintf(sb, "| %s | %d | %.1f%% | %.1f | %.3f | %.1f%% | %.1f | %.1f |\n",
			r.Name, r.LateStartCount, r.LastSharePct,
			float64(r.MeanStartDelayNanos)/1e3, float64(r.TotalStartDelayNanos)/1e6, r.DelaySharePct,
			float64(r.P95StartDelayNanos)/1e3, float64(r.MaxStartDelayNanos)/1e3)
	}
	sb.WriteString("\n")
}
