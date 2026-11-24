package straggler

import (
	"errors"
	"fmt"
	"math"
	"sort"
)

const (
	// madScale is the standard consistency constant (Phi^-1(0.75)) used in
	// Iglewicz & Hoaglin's modified z-score: 0.6745 * (x - median) / MAD.
	madScale = 0.6745
	// meanADScale is the normal-distribution consistency factor sqrt(pi/2)
	// used as a fallback when MAD == 0 but the sample has non-zero spread.
	meanADScale = 1.253314
)

// ModifiedZScore returns the modified z-score 0.6745 * (x - median) / mad.
// When mad is zero, negative, or non-finite, it returns 0 rather than NaN or Inf.
func ModifiedZScore(x, median, mad float64) float64 {
	if mad <= 0 || math.IsNaN(mad) || math.IsInf(mad, 0) || math.IsNaN(x) || math.IsNaN(median) {
		return 0
	}
	z := madScale * (x - median) / mad
	if math.IsNaN(z) || math.IsInf(z, 0) {
		return 0
	}
	return z
}

// Median returns the median of xs without modifying the input slice.
// It returns 0 for an empty slice.
func Median(xs []float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	cp := append([]float64(nil), xs...)
	sort.Float64s(cp)
	n := len(cp)
	if n%2 == 1 {
		return cp[n/2]
	}
	return 0.5 * (cp[n/2-1] + cp[n/2])
}

// MAD returns the median absolute deviation from the median of xs.
// It returns 0 for an empty slice.
func MAD(xs []float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	med := Median(xs)
	devs := make([]float64, len(xs))
	for i, x := range xs {
		devs[i] = math.Abs(x - med)
	}
	return Median(devs)
}

// Percentile returns the linear-interpolated p-th percentile (0 <= p <= 100)
// of xs without modifying the input slice. It returns 0 for an empty slice.
func Percentile(xs []float64, p float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	if p <= 0 {
		p = 0
	}
	if p >= 100 {
		p = 100
	}
	cp := append([]float64(nil), xs...)
	sort.Float64s(cp)
	if len(cp) == 1 {
		return cp[0]
	}
	rank := (p / 100.0) * float64(len(cp)-1)
	lo := int(math.Floor(rank))
	hi := int(math.Ceil(rank))
	if lo == hi {
		return cp[lo]
	}
	frac := rank - float64(lo)
	return cp[lo]*(1-frac) + cp[hi]*frac
}

// modifiedZScores computes the modified z-score of each element in xs relative
// to ref (which may be xs itself). When MAD(ref) == 0, it falls back to mean
// absolute deviation; when all reference values are identical it returns 0.
// Every returned value is finite.
func modifiedZScores(xs, ref []float64) []float64 {
	out := make([]float64, len(xs))
	if len(xs) == 0 || len(ref) == 0 {
		return out
	}
	med := Median(ref)
	mad := MAD(ref)
	if mad > 0 {
		for i, x := range xs {
			out[i] = ModifiedZScore(x, med, mad)
		}
		return out
	}
	var sumDev float64
	for _, r := range ref {
		sumDev += math.Abs(r - med)
	}
	meanAD := sumDev / float64(len(ref))
	if meanAD <= 0 || math.IsNaN(meanAD) || math.IsInf(meanAD, 0) {
		return out
	}
	denom := meanADScale * meanAD
	for i, x := range xs {
		z := (x - med) / denom
		if !math.IsNaN(z) && !math.IsInf(z, 0) {
			out[i] = z
		}
	}
	return out
}

// Analyze evaluates runs against thresholds thr, optionally incorporating
// baseline runs from known-healthy nodes (useful for 1–2 node clusters).
func Analyze(runs []GPURun, baselines []GPURun, thr Thresholds) (*Report, error) {
	if len(runs) == 0 {
		return nil, errors.New("straggler: no GPU runs to analyze")
	}
	if thr.OutlierZ <= 0 && thr.SlowPct <= 0 && thr.UnsteadyPct <= 0 && thr.SlowNodePct <= 0 {
		thr = DefaultThresholds()
	}

	// Validate inputs and build device/node registries.
	gpuIndex := make(map[string]*GPUSummary)
	var gpuOrder []string
	nodeGPUs := make(map[string]map[int]struct{})
	nodeOrderSet := make(map[string]struct{})
	var nodeOrder []string

	// Index runs by (workload, node, gpu).
	type runKey struct {
		w    Workload
		node string
		gpu  int
	}
	runMap := make(map[runKey]GPURun)
	workloadsPresent := make(map[Workload]bool)

	for _, r := range runs {
		if !r.Workload.Valid() {
			return nil, fmt.Errorf("straggler: invalid workload %q", r.Workload)
		}
		if len(r.Windows) == 0 {
			continue
		}
		workloadsPresent[r.Workload] = true
		dev := r.Device
		if dev.Node == "" {
			dev.Node = "local"
		}
		r.Device = dev
		key := dev.Key()
		if _, ok := gpuIndex[key]; !ok {
			gpuIndex[key] = &GPUSummary{
				Device:    dev,
				Workloads: make(map[Workload]WorkloadStats),
			}
			gpuOrder = append(gpuOrder, key)
		} else {
			mergeIdentity(&gpuIndex[key].Device, dev)
		}
		if _, ok := nodeOrderSet[dev.Node]; !ok {
			nodeOrderSet[dev.Node] = struct{}{}
			nodeOrder = append(nodeOrder, dev.Node)
		}
		if nodeGPUs[dev.Node] == nil {
			nodeGPUs[dev.Node] = make(map[int]struct{})
		}
		nodeGPUs[dev.Node][dev.GPU] = struct{}{}
		runMap[runKey{w: r.Workload, node: dev.Node, gpu: dev.GPU}] = r
	}
	if len(gpuOrder) == 0 {
		return nil, errors.New("straggler: all GPU runs have zero windows")
	}

	// Deterministic ordering: nodes alphabetically, GPUs by (node, gpu index).
	sort.Strings(nodeOrder)
	sort.Slice(gpuOrder, func(i, j int) bool {
		a, b := gpuIndex[gpuOrder[i]].Device, gpuIndex[gpuOrder[j]].Device
		if a.Node != b.Node {
			return a.Node < b.Node
		}
		return a.GPU < b.GPU
	})

	// Organize baseline runs by (workload, node).
	baseNodesSet := make(map[string]struct{})
	baseByWorkloadNode := make(map[Workload]map[string][]GPURun)
	for _, b := range baselines {
		if !b.Workload.Valid() || len(b.Windows) == 0 {
			continue
		}
		node := b.Device.Node
		if node == "" {
			node = "baseline"
		}
		b.Device.Node = node
		baseNodesSet[node] = struct{}{}
		if baseByWorkloadNode[b.Workload] == nil {
			baseByWorkloadNode[b.Workload] = make(map[string][]GPURun)
		}
		baseByWorkloadNode[b.Workload][node] = append(baseByWorkloadNode[b.Workload][node], b)
	}

	nodeSummaries := make(map[string]*NodeSummary, len(nodeOrder))
	for _, n := range nodeOrder {
		nodeSummaries[n] = &NodeSummary{
			Node:      n,
			GPUCount:  len(nodeGPUs[n]),
			Workloads: make(map[Workload]NodeWorkloadStats),
		}
	}

	var flaggedGPUs []FlaggedGPU
	var flaggedNodes []FlaggedNode

	for _, w := range AllWorkloads() {
		if !workloadsPresent[w] {
			continue
		}

		// Step 1: For each node, compute per-window median duration across GPUs on that node,
		// then compute each GPU's SlowPct, UnsteadyPct, and summary telemetry.
		type gpuWorkEntry struct {
			key   string
			stats WorkloadStats
			run   GPURun
		}
		var entries []gpuWorkEntry
		nodeP90ByNode := make(map[string]float64)
		nodeMedByNode := make(map[string]float64)

		for _, node := range nodeOrder {
			// Gather all runs on this node for workload w.
			var nodeRuns []GPURun
			for _, gk := range gpuOrder {
				g := gpuIndex[gk]
				if g.Device.Node != node {
					continue
				}
				if r, ok := runMap[runKey{w: w, node: node, gpu: g.Device.GPU}]; ok {
					nodeRuns = append(nodeRuns, r)
				}
			}
			if len(nodeRuns) == 0 {
				continue
			}

			// Build per-window median duration across GPUs on this node.
			winDurs := make(map[int][]float64)
			for _, r := range nodeRuns {
				for _, s := range r.Windows {
					if s.DurationMS > 0 {
						winDurs[s.WindowIndex] = append(winDurs[s.WindowIndex], s.DurationMS)
					}
				}
			}
			nodeWinMed := make(map[int]float64, len(winDurs))
			for idx, ds := range winDurs {
				nodeWinMed[idx] = Median(ds)
			}

			var gpuP90s []float64
			var gpuMeds []float64

			for _, r := range nodeRuns {
				st := computeGPUWorkloadStats(r, nodeWinMed)
				gpuP90s = append(gpuP90s, st.P90DurationMS)
				gpuMeds = append(gpuMeds, st.MedianDurationMS)
				entries = append(entries, gpuWorkEntry{
					key:   r.Device.Key(),
					stats: st,
					run:   r,
				})
			}

			nodeP90ByNode[node] = Median(gpuP90s)
			nodeMedByNode[node] = Median(gpuMeds)
		}

		// Compute baseline stats for reference populations (slow/unsteady and node p90).
		var baseSlowPcts []float64
		var baseUnsteadyPcts []float64
		var baseNodeP90s []float64
		if bnMap := baseByWorkloadNode[w]; len(bnMap) > 0 {
			for _, bRuns := range bnMap {
				winDurs := make(map[int][]float64)
				for _, r := range bRuns {
					for _, s := range r.Windows {
						if s.DurationMS > 0 {
							winDurs[s.WindowIndex] = append(winDurs[s.WindowIndex], s.DurationMS)
						}
					}
				}
				bWinMed := make(map[int]float64, len(winDurs))
				for idx, ds := range winDurs {
					bWinMed[idx] = Median(ds)
				}
				var bGPUP90s []float64
				for _, r := range bRuns {
					st := computeGPUWorkloadStats(r, bWinMed)
					baseSlowPcts = append(baseSlowPcts, st.SlowPct)
					baseUnsteadyPcts = append(baseUnsteadyPcts, st.UnsteadyPct)
					bGPUP90s = append(bGPUP90s, st.P90DurationMS)
				}
				if len(bGPUP90s) > 0 {
					baseNodeP90s = append(baseNodeP90s, Median(bGPUP90s))
				}
			}
		}

		// Step 2: Compute modified z-scores across GPUs for SlowPct and UnsteadyPct.
		slowVals := make([]float64, len(entries))
		unsteadyVals := make([]float64, len(entries))
		for i, e := range entries {
			slowVals[i] = e.stats.SlowPct
			unsteadyVals[i] = e.stats.UnsteadyPct
		}
		slowRef := append(append([]float64(nil), slowVals...), baseSlowPcts...)
		unsteadyRef := append(append([]float64(nil), unsteadyVals...), baseUnsteadyPcts...)

		slowZs := modifiedZScores(slowVals, slowRef)
		unsteadyZs := modifiedZScores(unsteadyVals, unsteadyRef)

		// Single-GPU fallback for unsteady z-score: compare p90 duration against
		// the GPU's own window distribution when there are fewer than 3 GPUs total.
		if len(unsteadyRef) < 3 {
			for i, e := range entries {
				durs := windowDurations(e.run.Windows)
				if len(durs) >= 3 {
					zs := modifiedZScores([]float64{e.stats.P90DurationMS}, durs)
					unsteadyZs[i] = zs[0]
				}
			}
		}

		for i := range entries {
			e := &entries[i]
			e.stats.SlowZ = slowZs[i]
			e.stats.UnsteadyZ = unsteadyZs[i]
			g := gpuIndex[e.key]
			g.Workloads[w] = e.stats

			if e.stats.SlowPct > thr.SlowPct && e.stats.SlowZ > thr.OutlierZ {
				fg := FlaggedGPU{
					Device:    g.Device,
					Workload:  w,
					Reason:    ReasonSlow,
					P90Pct:    e.stats.SlowPct,
					ModifiedZ: e.stats.SlowZ,
					Detail:    fmt.Sprintf("p90 +%.2f%% vs node median (z=%.2f)", e.stats.SlowPct, e.stats.SlowZ),
				}
				g.Flags = append(g.Flags, fg)
				flaggedGPUs = append(flaggedGPUs, fg)
			}
			if e.stats.UnsteadyPct > thr.UnsteadyPct && e.stats.UnsteadyZ > thr.OutlierZ {
				fg := FlaggedGPU{
					Device:    g.Device,
					Workload:  w,
					Reason:    ReasonUnsteady,
					P90Pct:    e.stats.UnsteadyPct,
					ModifiedZ: e.stats.UnsteadyZ,
					Detail:    fmt.Sprintf("p90 +%.2f%% vs own median (z=%.2f)", e.stats.UnsteadyPct, e.stats.UnsteadyZ),
				}
				g.Flags = append(g.Flags, fg)
				flaggedGPUs = append(flaggedGPUs, fg)
			}
		}

		// Step 3: Node-vs-median-node comparison (incorporating baselines when present).
		var runNodeNames []string
		var runNodeP90s []float64
		for _, node := range nodeOrder {
			if p90, ok := nodeP90ByNode[node]; ok && p90 > 0 {
				runNodeNames = append(runNodeNames, node)
				runNodeP90s = append(runNodeP90s, p90)
			}
		}
		if len(runNodeP90s) == 0 {
			continue
		}
		refNodeP90s := runNodeP90s
		if len(baseNodeP90s) > 0 {
			refNodeP90s = baseNodeP90s
		}
		medianNodeP90 := Median(refNodeP90s)
		nodeZs := modifiedZScores(runNodeP90s, refNodeP90s)

		for i, node := range runNodeNames {
			p90 := runNodeP90s[i]
			var deltaPct float64
			if medianNodeP90 > 0 {
				deltaPct = 100.0 * (p90 - medianNodeP90) / medianNodeP90
			}
			ns := nodeSummaries[node]
			ns.Workloads[w] = NodeWorkloadStats{
				Workload:             w,
				MedianDurationMS:     nodeMedByNode[node],
				P90DurationMS:        p90,
				DeltaVsMedianNodePct: deltaPct,
				ModifiedZ:            nodeZs[i],
			}
			if (len(runNodeNames) > 1 || len(baseNodeP90s) > 0) && deltaPct > thr.SlowNodePct {
				fn := FlaggedNode{
					Node:      node,
					Workload:  w,
					P90Pct:    deltaPct,
					ModifiedZ: nodeZs[i],
					Detail:    fmt.Sprintf("node median GPU p90 +%.2f%% vs median node", deltaPct),
				}
				ns.Flags = append(ns.Flags, fn)
				flaggedNodes = append(flaggedNodes, fn)
			}
		}
	}

	rep := &Report{
		Thresholds:        thr,
		NodeCount:         len(nodeOrder),
		BaselineNodeCount: len(baseNodesSet),
		Nodes:             make([]NodeSummary, 0, len(nodeOrder)),
		GPUs:              make([]GPUSummary, 0, len(gpuOrder)),
		FlaggedGPUs:       flaggedGPUs,
		FlaggedNodes:      flaggedNodes,
	}
	for _, n := range nodeOrder {
		rep.Nodes = append(rep.Nodes, *nodeSummaries[n])
	}
	for _, gk := range gpuOrder {
		rep.GPUs = append(rep.GPUs, *gpuIndex[gk])
	}
	return rep, nil
}

func computeGPUWorkloadStats(r GPURun, nodeWinMed map[int]float64) WorkloadStats {
	durs := make([]float64, 0, len(r.Windows))
	rates := make([]float64, 0, len(r.Windows))
	clocks := make([]float64, 0, len(r.Windows))
	var sumPower float64
	var powerCount int
	var maxTemp uint32
	var powerCappedCount int
	var unionThrottle uint64

	for _, s := range r.Windows {
		if s.DurationMS > 0 {
			durs = append(durs, s.DurationMS)
		}
		if s.Rate > 0 {
			rates = append(rates, s.Rate)
		}
		if s.ClockMHz > 0 {
			clocks = append(clocks, float64(s.ClockMHz))
		}
		if s.PowerW > 0 {
			sumPower += s.PowerW
			powerCount++
		}
		if s.TempC > maxTemp {
			maxTemp = s.TempC
		}
		if s.PowerCapped || (s.ThrottleMask&ThrottleSwPowerCap != 0) {
			powerCappedCount++
		}
		unionThrottle |= s.ThrottleMask
	}

	ownMed := Median(durs)
	p90Dur := Percentile(durs, 90)

	var relSlows []float64
	var selfDeltas []float64
	for _, s := range r.Windows {
		if s.DurationMS <= 0 {
			continue
		}
		if nm := nodeWinMed[s.WindowIndex]; nm > 0 {
			relSlows = append(relSlows, 100.0*(s.DurationMS-nm)/nm)
		}
		if ownMed > 0 {
			selfDeltas = append(selfDeltas, 100.0*(s.DurationMS-ownMed)/ownMed)
		}
	}

	var meanPower float64
	if powerCount > 0 {
		meanPower = sumPower / float64(powerCount)
	}
	var powerCappedPct float64
	if len(r.Windows) > 0 {
		powerCappedPct = 100.0 * float64(powerCappedCount) / float64(len(r.Windows))
	}

	return WorkloadStats{
		Workload:         r.Workload,
		WindowCount:      len(r.Windows),
		MedianDurationMS: ownMed,
		P90DurationMS:    p90Dur,
		MedianRate:       Median(rates),
		P90Rate:          Percentile(rates, 90),
		SlowPct:          Percentile(relSlows, 90),
		UnsteadyPct:      Percentile(selfDeltas, 90),
		MedianClockMHz:   uint32(math.Round(Median(clocks))),
		MeanPowerW:       meanPower,
		MaxTempC:         maxTemp,
		PowerCappedPct:   powerCappedPct,
		ThrottleMask:     unionThrottle,
		OtherLimits:      DecodeOtherLimits(unionThrottle),
	}
}

func windowDurations(ws []WindowSample) []float64 {
	out := make([]float64, 0, len(ws))
	for _, s := range ws {
		if s.DurationMS > 0 {
			out = append(out, s.DurationMS)
		}
	}
	return out
}

func mergeIdentity(dst *DeviceIdentity, src DeviceIdentity) {
	if dst.Name == "" {
		dst.Name = src.Name
	}
	if dst.UUID == "" {
		dst.UUID = src.UUID
	}
	if dst.Serial == "" {
		dst.Serial = src.Serial
	}
	if dst.PCIBusID == "" {
		dst.PCIBusID = src.PCIBusID
	}
}

// Consensus aggregates repeated [Analyze] reports (e.g. from --repeat N) and
// separates GPUs and nodes flagged in every repeat from transient one-off spikes.
func Consensus(reports []*Report) *ConsensusReport {
	out := &ConsensusReport{Repeats: len(reports)}
	if len(reports) == 0 {
		return out
	}

	type gpuFlagKey struct {
		devKey   string
		workload Workload
		reason   Reason
	}
	type gpuAcc struct {
		dev    DeviceIdentity
		w      Workload
		reason Reason
		count  int
		sumPct float64
		sumZ   float64
	}
	gpuMap := make(map[gpuFlagKey]*gpuAcc)

	type nodeFlagKey struct {
		node     string
		workload Workload
	}
	type nodeAcc struct {
		node   string
		w      Workload
		count  int
		sumPct float64
	}
	nodeMap := make(map[nodeFlagKey]*nodeAcc)

	for _, rep := range reports {
		if rep == nil {
			continue
		}
		seenGPU := make(map[gpuFlagKey]bool)
		for _, fg := range rep.FlaggedGPUs {
			k := gpuFlagKey{devKey: fg.Device.Key(), workload: fg.Workload, reason: fg.Reason}
			if seenGPU[k] {
				continue
			}
			seenGPU[k] = true
			acc, ok := gpuMap[k]
			if !ok {
				acc = &gpuAcc{dev: fg.Device, w: fg.Workload, reason: fg.Reason}
				gpuMap[k] = acc
			} else {
				mergeIdentity(&acc.dev, fg.Device)
			}
			acc.count++
			acc.sumPct += fg.P90Pct
			acc.sumZ += fg.ModifiedZ
		}
		seenNode := make(map[nodeFlagKey]bool)
		for _, fn := range rep.FlaggedNodes {
			k := nodeFlagKey{node: fn.Node, workload: fn.Workload}
			if seenNode[k] {
				continue
			}
			seenNode[k] = true
			acc, ok := nodeMap[k]
			if !ok {
				acc = &nodeAcc{node: fn.Node, w: fn.Workload}
				nodeMap[k] = acc
			}
			acc.count++
			acc.sumPct += fn.P90Pct
		}
	}

	for _, acc := range gpuMap {
		item := ConfirmedGPU{
			Device:     acc.dev,
			Workload:   acc.w,
			Reason:     acc.reason,
			FlagCount:  acc.count,
			Repeats:    len(reports),
			MeanP90Pct: acc.sumPct / float64(acc.count),
			MeanZ:      acc.sumZ / float64(acc.count),
		}
		if acc.count == len(reports) {
			out.ConfirmedGPUs = append(out.ConfirmedGPUs, item)
		} else {
			out.TransientGPUs = append(out.TransientGPUs, item)
		}
	}
	for _, acc := range nodeMap {
		item := ConfirmedNode{
			Node:       acc.node,
			Workload:   acc.w,
			FlagCount:  acc.count,
			Repeats:    len(reports),
			MeanP90Pct: acc.sumPct / float64(acc.count),
		}
		if acc.count == len(reports) {
			out.ConfirmedNodes = append(out.ConfirmedNodes, item)
		} else {
			out.TransientNodes = append(out.TransientNodes, item)
		}
	}

	sortConfirmedGPUs := func(xs []ConfirmedGPU) {
		sort.Slice(xs, func(i, j int) bool {
			if xs[i].Device.Node != xs[j].Device.Node {
				return xs[i].Device.Node < xs[j].Device.Node
			}
			if xs[i].Device.GPU != xs[j].Device.GPU {
				return xs[i].Device.GPU < xs[j].Device.GPU
			}
			if xs[i].Workload != xs[j].Workload {
				return xs[i].Workload < xs[j].Workload
			}
			return xs[i].Reason < xs[j].Reason
		})
	}
	sortConfirmedNodes := func(xs []ConfirmedNode) {
		sort.Slice(xs, func(i, j int) bool {
			if xs[i].Node != xs[j].Node {
				return xs[i].Node < xs[j].Node
			}
			return xs[i].Workload < xs[j].Workload
		})
	}
	sortConfirmedGPUs(out.ConfirmedGPUs)
	sortConfirmedGPUs(out.TransientGPUs)
	sortConfirmedNodes(out.ConfirmedNodes)
	sortConfirmedNodes(out.TransientNodes)
	return out
}
