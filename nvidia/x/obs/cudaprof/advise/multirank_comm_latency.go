package advise

import (
	"fmt"
	"sort"
	"strings"
)

// CommLatencyRank summarizes estimated collective transfer vs wait time for one
// rank using the TraceLens minimum-duration across ranks heuristic (no IKET
// instrumentation required).
type CommLatencyRank struct {
	Rank                string   `json:"rank"`
	Collectives         int      `json:"collectives"`
	TotalNanos          int64    `json:"total_nanos"`
	EstimatedTransferNs int64    `json:"estimated_transfer_nanos"`
	EstimatedWaitNs     int64    `json:"estimated_wait_nanos"`
	EstimatedTransferMS float64  `json:"estimated_transfer_ms"`
	EstimatedWaitMS     float64  `json:"estimated_wait_ms"`
	WaitPct             float64  `json:"wait_pct"`
	IKETTransferMS      *float64 `json:"iket_transfer_ms,omitempty"`
	IKETSpinMS          *float64 `json:"iket_spin_ms,omitempty"`
}

// CommLatencyKernel aggregates estimated collective transfer vs wait time for
// one matched collective kernel across all ranks.
type CommLatencyKernel struct {
	Kernel              string  `json:"kernel"`
	Collectives         int     `json:"collectives"`
	TotalNanos          int64   `json:"total_nanos"`
	EstimatedTransferNs int64   `json:"estimated_transfer_nanos"`
	EstimatedWaitNs     int64   `json:"estimated_wait_nanos"`
	MeanTransferNanos   int64   `json:"mean_transfer_nanos"`
	MeanWaitNanos       int64   `json:"mean_wait_nanos"`
	WaitPct             float64 `json:"wait_pct"`
}

// CommLatencyIKETCrossCheck compares the duration-based TraceLens estimate
// against measured in-kernel IKET transfer and spin durations when both are
// available.
type CommLatencyIKETCrossCheck struct {
	EstimatedTransferMS float64 `json:"estimated_transfer_ms"`
	IKETTransferMS      float64 `json:"iket_transfer_ms"`
	EstimatedWaitMS     float64 `json:"estimated_wait_ms"`
	IKETSpinMS          float64 `json:"iket_spin_ms"`
	TransferDeltaMS     float64 `json:"transfer_delta_ms"`
	WaitDeltaMS         float64 `json:"wait_delta_ms"`
}

// CommLatencySummary estimates collective transfer time vs peer-arrival wait
// time across matched collectives without requiring IKET instrumentation: for
// every matched collective, the minimum kernel duration across ranks is treated
// as estimated transfer time and each rank's excess (rank_dur - min_dur) as
// estimated wait time.
type CommLatencySummary struct {
	MatchedCollectives  int                        `json:"matched_collectives"`
	TotalNanos          int64                      `json:"total_nanos"`
	EstimatedTransferNs int64                      `json:"estimated_transfer_nanos"`
	EstimatedWaitNs     int64                      `json:"estimated_wait_nanos"`
	EstimatedTransferMS float64                    `json:"estimated_transfer_ms"`
	EstimatedWaitMS     float64                    `json:"estimated_wait_ms"`
	WaitPct             float64                    `json:"wait_pct"`
	Ranks               []CommLatencyRank          `json:"ranks"`
	Kernels             []CommLatencyKernel        `json:"kernels"`
	IKETCrossCheck      *CommLatencyIKETCrossCheck `json:"iket_cross_check,omitempty"`
}

func commWaitPct(waitNanos, totalNanos int64) float64 {
	if totalNanos <= 0 {
		return 0
	}
	return float64(waitNanos) / float64(totalNanos) * 100
}

// analyzeCommLatency decomposes matched collective durations into estimated
// transfer time (minimum duration across ranks) and per-rank wait time
// (rank_dur - min_dur), aggregated per rank and per collective kernel. When
// iketSummary is non-nil with joined launches, it also populates an IKET
// cross-check comparison.
func analyzeCommLatency(ranks []Rank, matches []matchedCollective, iketSummary *IKETCollectiveSummary) *CommLatencySummary {
	if len(ranks) < 2 || len(matches) == 0 {
		return nil
	}

	nRanks := len(ranks)
	rankTotal := make([]int64, nRanks)
	rankTransfer := make([]int64, nRanks)
	rankWait := make([]int64, nRanks)
	rankCount := make([]int, nRanks)

	type kernelAgg struct {
		collectives int
		totalNs     int64
		transferNs  int64
		waitNs      int64
	}
	byKernel := make(map[string]*kernelAgg)

	var sumTotal, sumTransfer, sumWait int64
	for _, m := range matches {
		if len(m.evs) != nRanks {
			continue
		}
		var minDur int64
		durs := make([]int64, nRanks)
		for i, ev := range m.evs {
			var d int64
			if ev.End > ev.Start {
				d = int64(ev.End - ev.Start)
			}
			durs[i] = d
			if i == 0 || d < minDur {
				minDur = d
			}
		}

		kName := cleanKernelName(m.evs[0].Name)
		if kName == "" {
			kName = m.evs[0].Name
		}
		ka := byKernel[kName]
		if ka == nil {
			ka = &kernelAgg{}
			byKernel[kName] = ka
		}
		ka.collectives++

		for i, d := range durs {
			xfer := minDur
			wait := d - minDur
			rankCount[i]++
			rankTotal[i] += d
			rankTransfer[i] += xfer
			rankWait[i] += wait

			ka.totalNs += d
			ka.transferNs += xfer
			ka.waitNs += wait

			sumTotal += d
			sumTransfer += xfer
			sumWait += wait
		}
	}

	if sumTotal == 0 {
		return nil
	}

	iketByRank := make(map[string]IKETRankCollective)
	if iketSummary != nil && iketSummary.JoinedLaunches > 0 {
		for _, ir := range iketSummary.Ranks {
			if ir.JoinedLaunches > 0 {
				iketByRank[ir.Rank] = ir
			}
		}
	}

	rankRows := make([]CommLatencyRank, nRanks)
	for i, r := range ranks {
		row := CommLatencyRank{
			Rank:                r.Name,
			Collectives:         rankCount[i],
			TotalNanos:          rankTotal[i],
			EstimatedTransferNs: rankTransfer[i],
			EstimatedWaitNs:     rankWait[i],
			EstimatedTransferMS: float64(rankTransfer[i]) / 1e6,
			EstimatedWaitMS:     float64(rankWait[i]) / 1e6,
			WaitPct:             commWaitPct(rankWait[i], rankTotal[i]),
		}
		if ir, ok := iketByRank[r.Name]; ok {
			xferMS := float64(ir.TransferNanos) / 1e6
			spinMS := float64(ir.SpinNanos) / 1e6
			row.IKETTransferMS = &xferMS
			row.IKETSpinMS = &spinMS
		}
		rankRows[i] = row
	}

	kernelRows := make([]CommLatencyKernel, 0, len(byKernel))
	for kName, ka := range byKernel {
		denom := int64(ka.collectives * nRanks)
		var meanXfer, meanWait int64
		if denom > 0 {
			meanXfer = ka.transferNs / denom
			meanWait = ka.waitNs / denom
		}
		kernelRows = append(kernelRows, CommLatencyKernel{
			Kernel:              kName,
			Collectives:         ka.collectives,
			TotalNanos:          ka.totalNs,
			EstimatedTransferNs: ka.transferNs,
			EstimatedWaitNs:     ka.waitNs,
			MeanTransferNanos:   meanXfer,
			MeanWaitNanos:       meanWait,
			WaitPct:             commWaitPct(ka.waitNs, ka.totalNs),
		})
	}
	sort.Slice(kernelRows, func(i, j int) bool {
		if kernelRows[i].TotalNanos != kernelRows[j].TotalNanos {
			return kernelRows[i].TotalNanos > kernelRows[j].TotalNanos
		}
		return kernelRows[i].Kernel < kernelRows[j].Kernel
	})

	summary := &CommLatencySummary{
		MatchedCollectives:  len(matches),
		TotalNanos:          sumTotal,
		EstimatedTransferNs: sumTransfer,
		EstimatedWaitNs:     sumWait,
		EstimatedTransferMS: float64(sumTransfer) / 1e6,
		EstimatedWaitMS:     float64(sumWait) / 1e6,
		WaitPct:             commWaitPct(sumWait, sumTotal),
		Ranks:               rankRows,
		Kernels:             kernelRows,
	}

	if iketSummary != nil && iketSummary.JoinedLaunches > 0 {
		iketXferMS := float64(iketSummary.TotalTransferNanos) / 1e6
		iketSpinMS := float64(iketSummary.TotalSpinNanos) / 1e6
		summary.IKETCrossCheck = &CommLatencyIKETCrossCheck{
			EstimatedTransferMS: summary.EstimatedTransferMS,
			IKETTransferMS:      iketXferMS,
			EstimatedWaitMS:     summary.EstimatedWaitMS,
			IKETSpinMS:          iketSpinMS,
			TransferDeltaMS:     summary.EstimatedTransferMS - iketXferMS,
			WaitDeltaMS:         summary.EstimatedWaitMS - iketSpinMS,
		}
	}

	return summary
}

func (s *CommLatencySummary) writeMarkdown(sb *strings.Builder) {
	if s == nil || s.MatchedCollectives == 0 {
		return
	}
	fmt.Fprintf(sb, "### Collective latency transfer vs wait (min-duration estimate)\n\nAcross %d matched collective(s) (summed across %d rank(s)): %.3f ms estimated transfer vs %.3f ms estimated wait (%.1f%% wait).\n\n",
		s.MatchedCollectives, len(s.Ranks), s.EstimatedTransferMS, s.EstimatedWaitMS, s.WaitPct)

	if s.IKETCrossCheck != nil {
		xc := s.IKETCrossCheck
		fmt.Fprintf(sb, "IKET cross-check: estimated_transfer_ms=%.3f vs iket_transfer_ms=%.3f (delta %+.3f ms); estimated_wait_ms=%.3f vs iket_spin_ms=%.3f (delta %+.3f ms).\n\n",
			xc.EstimatedTransferMS, xc.IKETTransferMS, xc.TransferDeltaMS,
			xc.EstimatedWaitMS, xc.IKETSpinMS, xc.WaitDeltaMS)
		sb.WriteString("| rank | collectives | total ms | estimated_transfer_ms | iket_transfer_ms | estimated_wait_ms | iket_spin_ms | wait % |\n|---|---:|---:|---:|---:|---:|---:|---:|\n")
		for _, r := range s.Ranks {
			iketXfer := "-"
			iketSpin := "-"
			if r.IKETTransferMS != nil {
				iketXfer = fmt.Sprintf("%.3f", *r.IKETTransferMS)
			}
			if r.IKETSpinMS != nil {
				iketSpin = fmt.Sprintf("%.3f", *r.IKETSpinMS)
			}
			fmt.Fprintf(sb, "| %s | %d | %.3f | %.3f | %s | %.3f | %s | %.1f%% |\n",
				r.Rank, r.Collectives, float64(r.TotalNanos)/1e6,
				r.EstimatedTransferMS, iketXfer, r.EstimatedWaitMS, iketSpin, r.WaitPct)
		}
	} else {
		sb.WriteString("| rank | collectives | total ms | estimated_transfer_ms | estimated_wait_ms | wait % |\n|---|---:|---:|---:|---:|---:|\n")
		for _, r := range s.Ranks {
			fmt.Fprintf(sb, "| %s | %d | %.3f | %.3f | %.3f | %.1f%% |\n",
				r.Rank, r.Collectives, float64(r.TotalNanos)/1e6,
				r.EstimatedTransferMS, r.EstimatedWaitMS, r.WaitPct)
		}
	}
	sb.WriteString("\n")

	if len(s.Kernels) > 0 {
		sb.WriteString("| kernel | collectives | total ms | estimated_transfer_ms | estimated_wait_ms | wait % |\n|---|---:|---:|---:|---:|---:|\n")
		for _, k := range s.Kernels {
			fmt.Fprintf(sb, "| %s | %d | %.3f | %.3f | %.3f | %.1f%% |\n",
				k.Kernel, k.Collectives, float64(k.TotalNanos)/1e6,
				float64(k.EstimatedTransferNs)/1e6, float64(k.EstimatedWaitNs)/1e6, k.WaitPct)
		}
		sb.WriteString("\n")
	}
}
