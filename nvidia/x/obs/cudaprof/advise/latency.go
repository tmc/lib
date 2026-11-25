package advise

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
	"sort"
	"strings"
	// latencyBoundSharePct is the share of kernel time a kernel must hold before
	// its launch geometry is reported as what bounds it. Below it the collapsed
	// grid-starvation context line is enough.
)

const (
	// latencyBoundSharePct is the share of kernel time a kernel must hold before
	// its launch geometry is reported as what bounds it. Below it the collapsed
	// grid-starvation context line is enough.
	latencyBoundSharePct = 5.0

	// maxQuantWaves is the maximum number of waves where tail-wave quantization
	// still causes a material fraction of SM idle time.
	maxQuantWaves = 4

	// waveTailMinEff is the minimum wave-fill efficiency (ctas / (waves * waveCap))
	// below which multi-wave tail quantization is reported.
	waveTailMinEff = 0.75
)

// kernelGeometry accumulates one kernel's launches.
type kernelGeometry struct {
	name     string
	launches int
	totalNs  uint64
	// ctaNs is the device time spent at each CTA count; the kernel is
	// described by the count that holds most of it.
	ctaNs map[int]uint64
}

func (g *kernelGeometry) dominantCTAs() int {
	best, bestNs := 0, uint64(0)
	for ctas, ns := range g.ctaNs {
		if ns > bestNs || (ns == bestNs && ctas < best) {
			best, bestNs = ctas, ns
		}
	}
	return best
}

// auditLatencyBoundKernels reports kernels that hold a material share of
// kernel time and launch too few CTAs to fill the device: no more CTAs than
// SMs, or fewer than two waves of one CTA per SM whose last wave leaves at
// least half the SMs idle, a quarter of the two waves' SM time. A last wave
// that nearly fills the device wastes too little to name.
//
// The grid-starvation audit names such kernels in one context line, with no
// time and no rank, because a small grid is a fact about the launch and not
// a defect. A small grid on a kernel that holds a fifth of the step is
// different: its time is the latency of a few CTAs, and splitting the work
// across more of them is the lever. Upstream ds4's one-CTA top-k sort and its
// 64-CTA indexed attention on 48 SMs were both fixed that way.
func auditLatencyBoundKernels(cap *obsprofcore.Capture, report *Report) {
	auditLatencyBoundKernelsWithPTX(cap, report, readPTX(cap))
}

func auditLatencyBoundKernelsWithPTX(cap *obsprofcore.Capture, report *Report, ptx parsedPTX) {
	auditLatencyBoundKernelsWithOccupancy(cap, report, ptx, nil)
}

func auditLatencyBoundKernelsWithOccupancy(cap *obsprofcore.Capture, report *Report, ptx parsedPTX, activeBlocksByKernel map[string]int) {
	sms, ok := captureSMCountWithPTX(cap, ptx)
	if !ok || sms.n <= 0 {
		return
	}
	streamEvents, _ := timeline.Events(cap)
	byName := make(map[string]*kernelGeometry)
	var total uint64
	for _, events := range streamEvents {
		for _, ev := range events {
			sub := strings.ToLower(ev.Subtype)
			if (sub != "kernel" && sub != "") || ev.Name == "" {
				continue
			}
			d := ev.DurationNs
			if d == 0 && ev.End > ev.Start {
				d = ev.End - ev.Start
			}
			total += d
			g := byName[ev.Name]
			if g == nil {
				g = &kernelGeometry{name: ev.Name, ctaNs: make(map[int]uint64)}
				byName[ev.Name] = g
			}
			g.launches++
			g.totalNs += d
			if ctas := dim3Threads(ev.Grid); ctas > 0 {
				g.ctaNs[ctas] += d
			}
		}
	}
	if total == 0 {
		return
	}
	ranked := make([]*kernelGeometry, 0, len(byName))
	for _, g := range byName {
		ranked = append(ranked, g)
	}
	sort.Slice(ranked, func(i, j int) bool {
		if ranked[i].totalNs != ranked[j].totalNs {
			return ranked[i].totalNs > ranked[j].totalNs
		}
		return ranked[i].name < ranked[j].name
	})
	for rank, g := range ranked {
		share := float64(g.totalNs) * 100 / float64(total)
		if share < latencyBoundSharePct {
			break
		}
		ctas := g.dominantCTAs()
		if ctas == 0 {
			continue
		}
		activeBlocks := activeBlocksByKernel[g.name]
		if activeBlocks <= 0 {
			activeBlocks = 1
		}
		waveCap := sms.n * activeBlocks
		if ctas > waveCap {
			waves := (ctas + waveCap - 1) / waveCap
			tailEff := float64(ctas) / float64(waves*waveCap)
			if waves <= maxQuantWaves && tailEff < waveTailMinEff {
				tailCTAs := ctas % waveCap
				if tailCTAs == 0 {
					tailCTAs = waveCap
				}
				report.Items = append(report.Items, Item{
					Rule:            "wave-quantization",
					Severity:        SeverityCost,
					Category:        CategoryArchitectureCompute,
					EvidenceLevel:   EvidenceSuspected,
					DeviceTimeNanos: int64(g.totalNs),
					Location:        Location{Kernel: g.name},
					Finding: fmt.Sprintf("Wave quantization tail inefficiency: kernel %q holds %.1f%% of kernel time (%.3f ms over %d launches) and launches %d CTAs across %d waves on %s (%d CTA/SM, wave capacity %d CTAs, tail wave %d/%d CTAs, %.1f%% wave efficiency)",
						g.name, share, float64(g.totalNs)/1e6, g.launches, ctas, waves, sms.describe(), activeBlocks, waveCap, tailCTAs, waveCap, tailEff*100),
					ActionableRecommendation: "Adjust tile M/N sizes or use split-K / persistent CTA scheduling so total CTAs fill complete waves across all SMs (for example multiples of 152 CTAs on GB300) instead of stranding SMs during a sparse tail wave.",
					NextMeasurement:          "compare device time with split-K or adjusted tile geometry that raises wave efficiency above 75% and verify sm__cycles_active.avg",
				})
			}
		}
		var why string
		switch {
		case ctas <= sms.n:
			why = fmt.Sprintf("launches %d CTA(s) on %s, so at most %d SMs work and %d stay idle: the kernel's time is the latency of one CTA's work, not the device's throughput",
				ctas, sms.describe(), ctas, sms.n-ctas)
		case ctas < 2*sms.n && ctas%sms.n != 0 && ctas%sms.n <= sms.n/2:
			tail := ctas % sms.n
			why = fmt.Sprintf("launches %d CTAs on %s, %.2f waves at one CTA per SM: the last wave runs %d CTAs while %d SMs wait, and if two CTAs fit per SM the grid occupies %d SMs and leaves %d idle",
				ctas, sms.describe(), float64(ctas)/float64(sms.n), tail, sms.n-tail, (ctas+1)/2, max(0, sms.n-(ctas+1)/2))
		default:
			continue
		}
		report.Items = append(report.Items, Item{
			Rule:            "latency-bound",
			Severity:        SeverityCost,
			Category:        CategoryArchitectureCompute,
			EvidenceLevel:   EvidenceSuspected,
			DeviceTimeNanos: int64(g.totalNs),
			Location:        Location{Kernel: g.name},
			Finding: fmt.Sprintf("Latency-bound launch geometry: kernel %q holds %.1f%% of kernel time (%.3f ms over %d launches, rank %d of %d kernels by device time) and %s",
				g.name, share, float64(g.totalNs)/1e6, g.launches, rank+1, len(ranked), why),
			ActionableRecommendation: "Split each launch's work across more CTAs -- a split-K or split-key pass with a small combine, or several rows or heads per CTA arranged so the grid covers every SM -- and compare its device time. The grid is a fact about the launch: confirm with achieved occupancy that the SMs this grid leaves idle are the cost before restructuring.",
			NextMeasurement:          "sm__warps_active.avg.pct_of_peak_sustained_active and sm__cycles_active.avg for this kernel from the range profiler (this analysis reads no PM counters), then A/B device time with a wider grid",
		})
	}
}
