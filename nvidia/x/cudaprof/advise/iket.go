package advise

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudacapture"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
	"github.com/tmc/lib/nvidia/x/internal/capturefiles"
)

func analyzeIKET(cap *cudacapture.Capture, rep *Report) error {
	if cap == nil || rep == nil {
		return nil
	}
	trace, traceFile, err := capturefiles.IKET(cap)
	if err != nil {
		return err
	}
	if trace == nil {
		return nil
	}
	dag, _, err := capturefiles.IKETDAG(cap)
	if err != nil {
		return err
	}
	if dag == nil {
		return nil
	}

	var kernelName string
	if len(trace.Launches) > 0 {
		kernelName = trace.Launches[0].KernelName
	} else {
		for _, gls := range trace.GraphLaunches {
			if len(gls) > 0 {
				kernelName = gls[0].KernelName
				break
			}
		}
	}
	loc := Location{
		Kernel: kernelName,
		File:   traceFile,
	}

	_, violations, err := dag.CheckTraceWithDefaultTolerance(trace)
	if err != nil {
		return err
	}

	type violationKey struct {
		source string
		target string
		kind   iket.DAGViolationKind
	}
	type violationGroup struct {
		key              violationKey
		count            int
		worstInversionNs uint64
		firstSrcCount    int
		firstDstCount    int
	}
	var order []violationKey
	groups := make(map[violationKey]*violationGroup)
	for _, v := range violations {
		k := violationKey{source: v.Source, target: v.Target, kind: v.Kind}
		g, ok := groups[k]
		if !ok {
			g = &violationGroup{
				key:           k,
				firstSrcCount: v.SourceCount,
				firstDstCount: v.TargetCount,
			}
			groups[k] = g
			order = append(order, k)
		}
		g.count++
		if v.Kind == iket.ViolationOrdering && v.SourceEnd > v.TargetStart {
			if inv := v.SourceEnd - v.TargetStart; inv > g.worstInversionNs {
				g.worstInversionNs = inv
			}
		}
	}

	for _, k := range order {
		g := groups[k]
		edge := fmt.Sprintf("%s -> %s", k.source, k.target)
		var finding, rec, next string
		switch k.kind {
		case iket.ViolationOrdering:
			finding = fmt.Sprintf("iket-dag-violation: DAG %q edge %s (%s): %d violation(s), worst inversion %d ns",
				dag.Name, edge, k.kind, g.count, g.worstInversionNs)
			rec = fmt.Sprintf("Synchronize producer region %q before consumer region %q begins (for example via mbarrier or bar.sync), or verify that the DAG edge matches the kernel's pipeline stage pairing.", k.source, k.target)
			next = "re-collect IKET trace and verify zero ordering violations with cudaprof iket -dag"
		case iket.ViolationUnpairedEdge:
			finding = fmt.Sprintf("iket-dag-violation: DAG %q edge %s (%s): 0 matched region pairs in trace",
				dag.Name, edge, k.kind)
			rec = fmt.Sprintf("Ensure both endpoint regions %q and %q are instrumented and emitted on matching scope locations, or remove the unused edge from the DAG.", k.source, k.target)
			next = "re-collect IKET trace and verify non-zero pair counts on every DAG edge"
		case iket.ViolationCountMismatch:
			finding = fmt.Sprintf("iket-dag-violation: DAG %q edge %s (%s): %d scope group(s) with unequal source/target counts (first %d vs %d)",
				dag.Name, edge, k.kind, g.count, g.firstSrcCount, g.firstDstCount)
			rec = fmt.Sprintf("Ensure producer region %q and consumer region %q execute an equal number of times per warp/CTA, or pair cross-warp producer/consumer iterations by payload.", k.source, k.target)
			next = "re-collect IKET trace and verify matching source/target counts across warps"
		default:
			finding = fmt.Sprintf("iket-dag-violation: DAG %q edge %s (%s): %d violation(s)",
				dag.Name, edge, k.kind, g.count)
			rec = fmt.Sprintf("Inspect IKET trace events along edge %s.", edge)
			next = "re-collect IKET trace and re-run cudaprof iket -dag"
		}

		rep.Items = append(rep.Items, Item{
			rule:                     "iket-dag-violation",
			Severity:                 SeverityReadFirst,
			severityByKind:           true,
			Category:                 CategoryArchitecture,
			EvidenceLevel:            EvidenceObserved,
			Location:                 loc,
			Finding:                  finding,
			ActionableRecommendation: rec,
			NextMeasurement:          next,
		})
	}

	if cp, err := dag.CriticalPath(trace); err == nil && cp != nil && cp.MakespanNs > 0 && cp.BottleneckRegion != "" {
		var bottleneckDurNs uint64
		for _, nd := range cp.Nodes {
			if nd.Region == cp.BottleneckRegion {
				bottleneckDurNs = nd.TotalDurNs
				break
			}
		}
		sharePct := float64(bottleneckDurNs) / float64(cp.MakespanNs) * 100.0
		rep.Items = append(rep.Items, Item{
			rule:            "iket-critical-path",
			Severity:        SeverityCost,
			severityByKind:  true,
			Category:        CategoryCompute,
			EvidenceLevel:   EvidenceObserved,
			Location:        loc,
			DeviceTimeNanos: int64(bottleneckDurNs),
			ShareOfProfile:  sharePct,
			magnitude:       fmt.Sprintf("%.1f%% of %d ns critical-path makespan", sharePct, cp.MakespanNs),
			Finding: fmt.Sprintf("iket-critical-path: DAG %q bottleneck region %q accounts for %.1f%% (%d ns) of %d ns critical-path makespan (chain: %s)",
				cp.DAGName, cp.BottleneckRegion, sharePct, bottleneckDurNs, cp.MakespanNs, strings.Join(cp.CriticalChain, " -> ")),
			ActionableRecommendation: fmt.Sprintf("Prioritize optimizing or overlapping critical-path bottleneck region %q (%d ns of %d ns makespan); regions with positive slack off the critical chain will not shorten end-to-end kernel makespan.",
				cp.BottleneckRegion, bottleneckDurNs, cp.MakespanNs),
			NextMeasurement: "re-collect IKET trace after optimizing the bottleneck region and compare DAG critical-path makespan",
		})
	}

	return nil
}
