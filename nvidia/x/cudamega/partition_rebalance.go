package cudamega

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudaprofile"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
)

// RoleSplitTarget specifies SLA latency ceilings and minimum SM floors for
// closed-loop IKET role-split rebalancing.
type RoleSplitTarget struct {
	TotalSMs      uint32
	MaxServeP99Ns uint64
	MaxSimP99Ns   uint64
	MinTrainSMs   uint32
	MinServeSMs   uint32
	MinSimSMs     uint32
}

func (t RoleSplitTarget) normalized() RoleSplitTarget {
	out := t
	if out.MinTrainSMs == 0 {
		out.MinTrainSMs = 1
	}
	if out.MinServeSMs == 0 {
		out.MinServeSMs = 1
	}
	if out.MinSimSMs == 0 {
		out.MinSimSMs = 1
	}
	return out
}

// Validate checks that TotalSMs can accommodate all three roles and that the
// minimum SM floors (defaulting to 1 when 0) do not exceed TotalSMs.
func (t RoleSplitTarget) Validate() error {
	if t.TotalSMs < 3 {
		return fmt.Errorf("cudamega: RoleSplitTarget TotalSMs %d must be >= 3", t.TotalSMs)
	}
	n := t.normalized()
	minSum := uint64(n.MinTrainSMs) + uint64(n.MinServeSMs) + uint64(n.MinSimSMs)
	if minSum > uint64(n.TotalSMs) {
		return fmt.Errorf("cudamega: RoleSplitTarget minimum SM sum (%d+%d+%d=%d) exceeds TotalSMs %d",
			n.MinTrainSMs, n.MinServeSMs, n.MinSimSMs, minSum, n.TotalSMs)
	}
	return nil
}

// RoleRebalanceReceipt records the measured per-role latency metrics from an
// [iket.Trace] and the recommended [RoleSplit].
type RoleRebalanceReceipt struct {
	Original       RoleSplit
	Recommended    RoleSplit
	TrainTotalNs   uint64
	ServeTotalNs   uint64
	SimTotalNs     uint64
	ServeP99Ns     uint64
	SimP99Ns       uint64
	BottleneckRole Role
	Reason         string
	Changed        bool
}

// RecommendRoleSplitIKET analyzes the per-role timing regions in trace against
// target and returns a [RoleRebalanceReceipt] with the recommended [RoleSplit].
func RecommendRoleSplitIKET(
	current RoleSplit,
	trace *iket.Trace,
	target RoleSplitTarget,
) (*RoleRebalanceReceipt, error) {
	if err := current.Validate(); err != nil {
		return nil, err
	}
	if trace == nil {
		return nil, errors.New("cudamega: nil IKET trace")
	}
	if target.TotalSMs == 0 {
		target.TotalSMs = current.TotalSMs()
	}
	if target.TotalSMs != current.TotalSMs() {
		return nil, fmt.Errorf("cudamega: target TotalSMs %d does not match current RoleSplit TotalSMs %d",
			target.TotalSMs, current.TotalSMs())
	}
	if err := target.Validate(); err != nil {
		return nil, err
	}
	normTarget := target.normalized()

	summaries, err := trace.SummarizeRegions()
	if err != nil {
		return nil, fmt.Errorf("cudamega: summarize IKET regions: %w", err)
	}
	regionP99 := computeRegionP99ByName(trace)

	var trainTotalNs, serveTotalNs, simTotalNs uint64
	var serveP99Ns, simP99Ns uint64
	for _, s := range summaries {
		p99 := regionP99[s.Name]
		if s.MaxDurNs > p99 && p99 == 0 {
			p99 = s.MaxDurNs
		}
		switch {
		case strings.HasPrefix(s.Name, "train_"):
			trainTotalNs += s.TotalDurNs
		case strings.HasPrefix(s.Name, "serve_"):
			serveTotalNs += s.TotalDurNs
			if p99 > serveP99Ns {
				serveP99Ns = p99
			}
		case strings.HasPrefix(s.Name, "sim_"):
			simTotalNs += s.TotalDurNs
			if p99 > simP99Ns {
				simP99Ns = p99
			}
		}
	}

	bottleneck := RoleTrain
	switch {
	case normTarget.MaxServeP99Ns > 0 && serveP99Ns > normTarget.MaxServeP99Ns:
		bottleneck = RoleServe
	case normTarget.MaxSimP99Ns > 0 && simP99Ns > normTarget.MaxSimP99Ns:
		bottleneck = RoleSim
	case serveTotalNs > trainTotalNs && serveTotalNs >= simTotalNs:
		bottleneck = RoleServe
	case simTotalNs > trainTotalNs && simTotalNs > serveTotalNs:
		bottleneck = RoleSim
	default:
		bottleneck = RoleTrain
	}

	rec := clampRoleSplitToFloors(current, normTarget.MinTrainSMs, normTarget.MinServeSMs, normTarget.MinSimSMs)
	reason := "balanced"

	switch {
	case normTarget.MaxServeP99Ns > 0 && serveP99Ns > normTarget.MaxServeP99Ns:
		want := max(uint32(1), rec.ServeSMs/2)
		shifted := shiftSMs(&rec.TrainSMs, &rec.SimSMs, &rec.ServeSMs, normTarget.MinTrainSMs, normTarget.MinSimSMs, want)
		if shifted > 0 {
			reason = "serve_p99_exceeded"
		} else {
			reason = "serve_p99_exceeded_at_floor"
		}

	case normTarget.MaxSimP99Ns > 0 && simP99Ns > normTarget.MaxSimP99Ns:
		want := max(uint32(1), rec.SimSMs/2)
		shifted := shiftSMs(&rec.TrainSMs, &rec.ServeSMs, &rec.SimSMs, normTarget.MinTrainSMs, normTarget.MinServeSMs, want)
		if shifted > 0 {
			reason = "sim_p99_exceeded"
		} else {
			reason = "sim_p99_exceeded_at_floor"
		}

	case normTarget.MaxServeP99Ns > 0 && serveP99Ns*2 < normTarget.MaxServeP99Ns && rec.ServeSMs > normTarget.MinServeSMs:
		surplus := rec.ServeSMs - normTarget.MinServeSMs
		reclaim := max(uint32(1), surplus/2)
		if reclaim > surplus {
			reclaim = surplus
		}
		rec.ServeSMs -= reclaim
		rec.TrainSMs += reclaim
		reason = "reclaim_serve_headroom_to_train"

	case trainTotalNs > serveTotalNs+simTotalNs && rec.ServeSMs > normTarget.MinServeSMs:
		rec.ServeSMs--
		rec.TrainSMs++
		reason = "train_dominant"
	}

	if err := rec.Validate(); err != nil {
		return nil, err
	}
	if rec.TotalSMs() != current.TotalSMs() {
		return nil, fmt.Errorf("cudamega: rebalanced RoleSplit TotalSMs %d != %d", rec.TotalSMs(), current.TotalSMs())
	}

	return &RoleRebalanceReceipt{
		Original:       current,
		Recommended:    rec,
		TrainTotalNs:   trainTotalNs,
		ServeTotalNs:   serveTotalNs,
		SimTotalNs:     simTotalNs,
		ServeP99Ns:     serveP99Ns,
		SimP99Ns:       simP99Ns,
		BottleneckRole: bottleneck,
		Reason:         reason,
		Changed:        rec != current,
	}, nil
}

func computeRegionP99ByName(trace *iket.Trace) map[string]uint64 {
	byName := make(map[string][]uint64)
	collect := func(l iket.Launch) {
		for _, r := range l.Ranges {
			if r.RangeNameIdx >= 0 && r.RangeNameIdx < len(trace.StringTable) && r.EndTs >= r.StartTs {
				name := trace.StringTable[r.RangeNameIdx]
				byName[name] = append(byName[name], r.EndTs-r.StartTs)
			}
		}
	}
	for _, l := range trace.Launches {
		collect(l)
	}
	for _, gls := range trace.GraphLaunches {
		for _, l := range gls {
			collect(l)
		}
	}
	out := make(map[string]uint64, len(byName))
	for name, durs := range byName {
		if len(durs) == 0 {
			continue
		}
		slices.Sort(durs)
		idx := (len(durs) * 99) / 100
		if idx >= len(durs) {
			idx = len(durs) - 1
		}
		out[name] = durs[idx]
	}
	return out
}

func clampRoleSplitToFloors(s RoleSplit, minTrain, minServe, minSim uint32) RoleSplit {
	rec := s
	if rec.ServeSMs < minServe {
		need := minServe - rec.ServeSMs
		_ = shiftSMs(&rec.TrainSMs, &rec.SimSMs, &rec.ServeSMs, minTrain, minSim, need)
	}
	if rec.SimSMs < minSim {
		need := minSim - rec.SimSMs
		_ = shiftSMs(&rec.TrainSMs, &rec.ServeSMs, &rec.SimSMs, minTrain, minServe, need)
	}
	if rec.TrainSMs < minTrain {
		need := minTrain - rec.TrainSMs
		_ = shiftSMs(&rec.ServeSMs, &rec.SimSMs, &rec.TrainSMs, minServe, minSim, need)
	}
	return rec
}

func shiftSMs(donorA, donorB, dst *uint32, minA, minB, want uint32) uint32 {
	var moved uint32
	if *donorA > minA {
		avail := *donorA - minA
		take := min(want, avail)
		*donorA -= take
		*dst += take
		moved += take
		want -= take
	}
	if want > 0 && *donorB > minB {
		avail := *donorB - minB
		take := min(want, avail)
		*donorB -= take
		*dst += take
		moved += take
	}
	return moved
}

// AutotunePartitionedRoleSplitIKET runs up to rounds iterations of
// [LaunchPartitionedProgramIKET] and [RecommendRoleSplitIKET] on dev,
// updating the program's [RoleSplit] each round until it converges or reaches
// rounds.
func AutotunePartitionedRoleSplitIKET(
	ctx context.Context,
	dev *cuda.Device,
	stream *cuda.Stream,
	target string,
	prog *PartitionedProgram,
	splitTarget RoleSplitTarget,
	rounds int,
	profCfg cudaprofile.Config,
	initWeights []float32,
	dataTokens []int32,
	promptTokens []int32,
) (*PartitionedIKETReceipt, []*RoleRebalanceReceipt, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}
	if err := prog.validate(); err != nil {
		return nil, nil, err
	}
	if rounds < 1 || rounds > 16 {
		return nil, nil, fmt.Errorf("cudamega: autotune rounds %d outside 1..16", rounds)
	}
	if splitTarget.TotalSMs == 0 {
		splitTarget.TotalSMs = prog.Split.TotalSMs()
	}
	if splitTarget.TotalSMs != prog.Split.TotalSMs() {
		return nil, nil, fmt.Errorf("cudamega: splitTarget TotalSMs %d does not match program TotalSMs %d",
			splitTarget.TotalSMs, prog.Split.TotalSMs())
	}
	if err := splitTarget.Validate(); err != nil {
		return nil, nil, err
	}

	curSplit := prog.Split
	var lastReceipt *PartitionedIKETReceipt
	history := make([]*RoleRebalanceReceipt, 0, rounds)

	for r := 0; r < rounds; r++ {
		roundProg, err := NewPartitionedProgram(
			curSplit,
			prog.TrainPhases,
			prog.ServePhases,
			prog.SimPhases,
			prog.TrainSteps,
			prog.ServeTokens,
			prog.SimFrames,
		)
		if err != nil {
			return nil, history, err
		}
		receipt, err := LaunchPartitionedProgramIKET(
			ctx,
			dev,
			stream,
			target,
			roundProg,
			profCfg,
			initWeights,
			dataTokens,
			promptTokens,
		)
		if err != nil {
			return nil, history, err
		}
		lastReceipt = receipt

		reb, err := RecommendRoleSplitIKET(curSplit, receipt.IKET, splitTarget)
		if err != nil {
			return lastReceipt, history, err
		}
		history = append(history, reb)
		curSplit = reb.Recommended
		if !reb.Changed {
			break
		}
	}

	return lastReceipt, history, nil
}
