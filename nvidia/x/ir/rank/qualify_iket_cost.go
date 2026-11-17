package rank

import (
	"errors"
	"fmt"
	mega "github.com/tmc/lib/nvidia/x/tile/mega"
	"math"
	"slices"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/ir/egraph"
	cudalower "github.com/tmc/lib/nvidia/x/ir/lower"
	"github.com/tmc/lib/nvidia/x/obs/iket"
)

// IKETStageRegionName returns the canonical <= 32-byte IKET region name for
// stage stageIdx of a megakernel.
func IKETStageRegionName(stageIdx int, stageName string) string {
	name := strings.TrimSpace(stageName)
	if len(name) <= iket.MaxEventNameLen && name != "" {
		return name
	}
	if name == "" {
		name = fmt.Sprintf("s%d", stageIdx)
	}
	if len(name) > iket.MaxEventNameLen {
		return name[:15] + "_" + name[len(name)-16:]
	}
	return name
}

// InstrumentMegakernelWithIKET instruments a persistent [cudalower.Megakernel]
// using [cudalower.Megakernel.TracedCUDA], [cudalower.Megakernel.IKETNames], and
// [cudalower.Megakernel.IKETDAG] so each stage device function is wrapped in
// [iket.Header] probes (iket_warp_begin, iket_range_push/pop, iket_warp_end)
// and compiles out cleanly under -DCUDAPROFILE_DISABLE.
//
// When plantedSlowStage >= 0 and plantedDelayNs > 0, stage plantedSlowStage
// includes a deterministic timer spin of plantedDelayNs nanoseconds inside its
// traced stage function before iket_range_pop.
func InstrumentMegakernelWithIKET(m cudalower.Megakernel, plantedSlowStage int, plantedDelayNs uint64) (src string, reg *iket.Names, dag *iket.DAG, err error) {
	if len(m.Stages) == 0 {
		return "", nil, nil, errors.New("qualify: megakernel has no stages")
	}
	reg, err = m.IKETNames()
	if err != nil {
		return "", nil, nil, fmt.Errorf("qualify: megakernel IKETNames: %w", err)
	}
	dag, err = m.IKETDAG()
	if err != nil {
		return "", nil, nil, fmt.Errorf("qualify: megakernel IKETDAG: %w", err)
	}
	cudaSrc, err := m.TracedCUDA()
	if err != nil {
		return "", nil, nil, fmt.Errorf("qualify: megakernel TracedCUDA: %w", err)
	}

	slowName := ""
	if plantedSlowStage >= 0 && plantedSlowStage < len(m.Stages) {
		slowName = m.Stages[plantedSlowStage].Name
	}
	fullSrc, err := mega.WrapMegakernelWithIKETSpanTimer(cudalower.Prelude, cudaSrc, m.Name, len(m.Stages), plantedSlowStage, slowName, plantedDelayNs)
	if err != nil {
		return "", nil, nil, err
	}
	return fullSrc, reg, dag, nil
}

// ErrIKETDAGViolation is returned when an [iket.Trace] violates one
// or more producer-consumer edges in an [iket.DAG].
var ErrIKETDAGViolation = errors.New("qualify: IKET trace violates DAG order")

// IKETCandidateTrace pairs a [StructuralBeamCandidate] with its captured
// in-kernel [iket.Trace].
type IKETCandidateTrace struct {
	Candidate StructuralBeamCandidate
	Trace     *iket.Trace
}

// QualifyCandidateIKETTrace verifies that trace is valid and has zero
// producer-consumer ordering violations against dag under [iket.DAG.CheckTraceWithOptions].
func QualifyCandidateIKETTrace(trace *iket.Trace, dag *iket.DAG) error {
	if trace == nil {
		return errors.New("qualify: nil IKET trace")
	}
	if err := trace.Validate(); err != nil {
		return fmt.Errorf("qualify: validate IKET trace: %w", err)
	}
	if dag == nil {
		return errors.New("qualify: nil IKET DAG")
	}
	_, violations, err := dag.CheckTraceWithOptions(trace, iket.DAGCheckOptions{
		Scope:         iket.ScopeBlock,
		ToleranceNs:   dag.ToleranceNs,
		PairByPayload: true,
	})
	if err != nil {
		return fmt.Errorf("qualify: check IKET DAG: %w", err)
	}
	if len(violations) > 0 {
		return fmt.Errorf("%w: %d violations (first: %+v)", ErrIKETDAGViolation, len(violations), violations[0])
	}
	return nil
}

// FilterCandidatesByIKETDAG returns only those candidates whose [iket.Trace]
// passes [QualifyCandidateIKETTrace] with zero DAG violations.
func FilterCandidatesByIKETDAG(candidates []IKETCandidateTrace, dag *iket.DAG) ([]StructuralBeamCandidate, error) {
	if dag == nil {
		return nil, errors.New("qualify: nil IKET DAG")
	}
	var out []StructuralBeamCandidate
	for _, ct := range candidates {
		if err := QualifyCandidateIKETTrace(ct.Trace, dag); err != nil {
			if errors.Is(err, ErrIKETDAGViolation) {
				continue
			}
			return nil, err
		}
		out = append(out, ct.Candidate)
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("%w: all %d candidates rejected", ErrIKETDAGViolation, len(candidates))
	}
	return out, nil
}

// IKETRegionBinding binds an in-kernel [iket.Trace] region name (and optional
// [cudalower.StageRegionEntry] provenance from [cudalower.Megakernel.RegionTable]) to
// its lowered e-graph [egraph.ENode], operator, schedule key, absorbed fused
// members, tensor shape, megakernel stage, and analytical baseline latency in
// nanoseconds.
type IKETRegionBinding struct {
	Region             string       `json:"region"`
	EventID            uint16       `json:"event_id,omitempty"`
	StageIndex         int          `json:"stage_index,omitempty"`
	StageName          string       `json:"stage_name,omitempty"`
	EClass             egraph.Id    `json:"eclass,omitempty"`
	ChosenENode        string       `json:"chosen_enode,omitempty"`
	FusedMembers       []string     `json:"fused_members,omitempty"`
	MemberClasses      []egraph.Id  `json:"member_classes,omitempty"`
	LoopCarried        bool         `json:"loop_carried,omitempty"`
	Node               egraph.ENode `json:"-"`
	Op                 string       `json:"op,omitempty"`
	ScheduleKey        string       `json:"schedule_key,omitempty"`
	Shape              []int        `json:"shape,omitempty"`
	Stage              string       `json:"stage,omitempty"`
	AnalyticalCost     float64      `json:"analytical_cost"`
	RegistersPerThread int          `json:"registers_per_thread,omitempty"`
	TotalSpillBytes    int          `json:"total_spill_bytes,omitempty"`
}

// BuildMegakernelRegionBindings converts [cudalower.StageRegionEntry] records
// from [cudalower.Megakernel.RegionTable] into [IKETRegionBinding] entries for
// [CalibratedCostModel.ObserveIKETTrace]. When regions is empty,
// mega.RegionTable() is queried directly.
func BuildMegakernelRegionBindings(cand StructuralBeamCandidate, mega cudalower.Megakernel, regions []cudalower.StageRegionEntry) ([]IKETRegionBinding, error) {
	if len(regions) == 0 {
		var err error
		regions, err = mega.RegionTable()
		if err != nil {
			return nil, fmt.Errorf("qualify: megakernel RegionTable: %w", err)
		}
	}
	nStages := len(mega.Stages)
	fallbackAnalytical := cand.EstimatedNs / float64(max(nStages, 1))
	if fallbackAnalytical <= 0 {
		fallbackAnalytical = 1000.0
	}
	bindings := make([]IKETRegionBinding, 0, len(regions))
	for _, entry := range regions {
		op := entry.ChosenENode
		if op == "" {
			op = "row_kernel"
		}
		sched := ""
		node := egraph.ENode{Op: op}
		stageAnalytical := fallbackAnalytical
		if entry.StageIndex >= 0 && entry.StageIndex < len(mega.Stages) {
			st := mega.Stages[entry.StageIndex]
			if cand.Plan != nil {
				single := &cudalower.Plan{
					Name:    cand.Plan.Name,
					Inputs:  cand.Plan.Inputs,
					Temps:   cand.Plan.Temps,
					Output:  cand.Plan.Output,
					Kernels: []cudalower.PlanKernel{st.Kernel},
				}
				if est, err := single.EstimateNs(cand.CostConfig); err == nil && est > 0 {
					stageAnalytical = est
				}
			}
			switch {
			case st.Kernel.GEMM != nil:
				op = "skinny_gemm"
				if st.Kernel.GEMM.Prefetch > 0 {
					sched = "prefetch=true"
				} else {
					sched = "prefetch=false"
				}
				node = egraph.ENode{Op: cudalower.OpGEMM, Data: sched, Children: slices.Clone(entry.MemberClasses)}
			case st.Kernel.Tile != nil:
				op = "tile_gemm"
				if st.Kernel.Tile.WGMMA {
					sched = "wgmma=true"
				} else {
					sched = "wgmma=false"
				}
				node = egraph.ENode{Op: cudalower.OpGEMM, Data: sched, Children: slices.Clone(entry.MemberClasses)}
			case st.Kernel.Row != nil:
				op = "row_kernel"
				node = egraph.ENode{Op: entry.ChosenENode, Children: slices.Clone(entry.MemberClasses)}
			}
		}
		bindings = append(bindings, IKETRegionBinding{
			Region:         entry.Region,
			EventID:        entry.EventID,
			StageIndex:     entry.StageIndex,
			StageName:      entry.StageName,
			EClass:         entry.EClass,
			ChosenENode:    entry.ChosenENode,
			FusedMembers:   slices.Clone(entry.FusedMembers),
			MemberClasses:  slices.Clone(entry.MemberClasses),
			LoopCarried:    entry.LoopCarried,
			Node:           node,
			Op:             op,
			ScheduleKey:    sched,
			Shape:          slices.Clone(entry.Shape),
			Stage:          cand.PlanSignature,
			AnalyticalCost: stageAnalytical,
		})
	}
	return bindings, nil
}

// ObserveIKETTrace calibrates c from sub-kernel [iket.Trace] region durations
// and optional [iket.DAG] barrier wait gaps.
//
// Each region in regions that appears with one or more recorded ranges in trace
// is converted into a [CostObservation] with
//
//	MeasuredHoldoutRatio = AnalyticalCost / (MeanRegionDurationNs + IncomingBarrierWaitNs)
//
// keyed by its lowered [egraph.ENode], operator, schedule key, absorbed
// [IKETRegionBinding.FusedMembers], shape, and stage and fed into
// [CalibratedCostModel.Observe]. Regions in regions with zero recorded ranges
// in trace are left unobserved so unmeasured alternatives retain their
// analytical cost (Multiplier == 1.0).
func (c *CalibratedCostModel) ObserveIKETTrace(trace *iket.Trace, dag *iket.DAG, regions []IKETRegionBinding) error {
	if c == nil {
		return errors.New("qualify: nil CalibratedCostModel")
	}
	if trace == nil {
		return errors.New("qualify: nil IKET trace")
	}
	if err := trace.Validate(); err != nil {
		return fmt.Errorf("qualify: validate IKET trace: %w", err)
	}
	if len(regions) == 0 {
		return errors.New("qualify: empty IKET region bindings")
	}

	summaries, err := trace.SummarizeRegions()
	if err != nil {
		return fmt.Errorf("qualify: summarize IKET regions: %w", err)
	}
	meanByRegion := make(map[string]float64, len(summaries))
	hasRegion := make(map[string]bool, len(summaries))
	for _, s := range summaries {
		if s.Ranges > 0 {
			meanByRegion[s.Name] = float64(s.TotalDurNs) / float64(s.Ranges)
			hasRegion[s.Name] = true
		}
	}

	waitByTarget := make(map[string]float64)
	if dag != nil {
		edgeSums, violations, err := dag.CheckTraceWithOptions(trace, iket.DAGCheckOptions{
			Scope:         iket.ScopeBlock,
			ToleranceNs:   dag.ToleranceNs,
			PairByPayload: true,
		})
		if err != nil {
			return fmt.Errorf("qualify: check IKET DAG: %w", err)
		}
		if len(violations) > 0 {
			return fmt.Errorf("%w: %d violations (first: %+v)", ErrIKETDAGViolation, len(violations), violations[0])
		}
		for _, es := range edgeSums {
			if es.Count > 0 {
				avgGap := float64(es.TotalGapNs) / float64(es.Count)
				if avgGap > 0 {
					waitByTarget[es.Target] += avgGap
				}
			}
		}
	}

	var pending []CostObservation
	for i, b := range regions {
		region := strings.TrimSpace(b.Region)
		if region == "" {
			return fmt.Errorf("qualify: region binding %d has empty Region", i)
		}
		if b.AnalyticalCost <= 0 || math.IsNaN(b.AnalyticalCost) || math.IsInf(b.AnalyticalCost, 0) {
			return fmt.Errorf("qualify: region %q has invalid AnalyticalCost %v", region, b.AnalyticalCost)
		}
		op := strings.TrimSpace(b.Op)
		if op == "" {
			op = strings.TrimSpace(b.Node.Op)
		}
		if op == "" {
			op = strings.TrimSpace(b.ChosenENode)
		}
		schedKeys := resolveIKETBindingScheduleKeys(b)
		if op == "" && len(schedKeys) == 0 {
			return fmt.Errorf("qualify: region %q lacks lowered ENode/Op and ScheduleKey", region)
		}

		meanDur, ok := meanByRegion[region]
		if !ok || !hasRegion[region] {
			continue
		}
		measuredNs := meanDur + waitByTarget[region]
		if measuredNs <= 0 {
			measuredNs = 1.0
		}
		ratio := b.AnalyticalCost / measuredNs

		if len(schedKeys) == 0 {
			pending = append(pending, CostObservation{
				Op:                   op,
				AnalyticalCost:       b.AnalyticalCost,
				MeasuredHoldoutRatio: ratio,
				RegistersPerThread:   b.RegistersPerThread,
				TotalSpillBytes:      b.TotalSpillBytes,
			})
			continue
		}
		for _, sk := range schedKeys {
			pending = append(pending, CostObservation{
				Op:                   op,
				ScheduleKey:          sk,
				AnalyticalCost:       b.AnalyticalCost,
				MeasuredHoldoutRatio: ratio,
				RegistersPerThread:   b.RegistersPerThread,
				TotalSpillBytes:      b.TotalSpillBytes,
			})
		}
	}
	for _, obs := range pending {
		c.Observe(obs)
	}
	return nil
}

func resolveIKETBindingScheduleKeys(b IKETRegionBinding) []string {
	var keys []string
	add := func(s string) {
		s = strings.TrimSpace(s)
		if s != "" && !slices.Contains(keys, s) {
			keys = append(keys, s)
		}
	}
	add(b.ScheduleKey)
	if b.Node.Op != "" {
		add(nodeScheduleKey(b.Node))
	}
	add(b.Stage)
	if len(b.Shape) > 0 {
		shapeStr := formatIKETShapeKey(b.Shape)
		base := strings.TrimSpace(b.ScheduleKey)
		if base == "" && b.Node.Op != "" {
			base = nodeScheduleKey(b.Node)
		}
		if base == "" && b.ChosenENode != "" {
			base = strings.TrimSpace(b.ChosenENode)
		}
		if base != "" {
			add(base + "@" + shapeStr)
		} else {
			add("shape=" + shapeStr)
		}
		for _, member := range b.FusedMembers {
			m := strings.TrimSpace(member)
			if m != "" {
				add(m + "@" + shapeStr)
			}
		}
	}
	for _, member := range b.FusedMembers {
		m := strings.TrimSpace(member)
		if m != "" && m != b.Op && m != b.Node.Op && m != cudalower.OpGEMM && m != cudalower.OpMap {
			add("fused_member:" + m)
		}
	}
	return keys
}

func formatIKETShapeKey(shape []int) string {
	var sb strings.Builder
	for i, d := range shape {
		if i > 0 {
			sb.WriteByte('x')
		}
		sb.WriteString(strconv.Itoa(d))
	}
	return sb.String()
}
