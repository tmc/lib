package nvl72

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cudacollective"
	"github.com/tmc/lib/nvidia/x/cudair"
)

// AdaptiveGINScaleOutPlan augments a multi-rack [GINScaleOutPlan] with
// congestion-aware rail routing and fallback selection across scale-out NICs
// (compiled/linked; loopback-emulated; never executed over a network).
type AdaptiveGINScaleOutPlan struct {
	ScaleOut             *GINScaleOutPlan
	AdaptiveCollective   *cudacollective.AdaptiveGINPlan
	HealthyRailCount     int
	DegradedRailCount    int
	StalledRailCount     int
	EffectiveScaleOutGBs float64
	EstimatedScaleOutNs  uint64
}

// PlanAdaptiveGINMultiRackEP plans a multi-rack Wide-EP scale-out schedule for
// gen across numRacks racks and binds inter-rack GIN RMA steps to healthy
// scale-out rails, resolving a fallback transport when all rails are stalled.
func PlanAdaptiveGINMultiRackEP(
	gen RackGeneration,
	numRacks, tokensPerGPU, hiddenDim, topK, numExperts int,
	rails []cudacollective.GINRailHealth,
) (*AdaptiveGINScaleOutPlan, error) {
	basePlan, err := PlanGINMultiRackEP(gen, numRacks, tokensPerGPU, hiddenDim, topK, numExperts)
	if err != nil {
		return nil, err
	}

	ranks := make([]cudacollective.Rank, numRacks)
	for r := range numRacks {
		ranks[r] = cudacollective.Rank{
			ID:       r,
			HostID:   fmt.Sprintf("rack-%d", r),
			DeviceID: 0,
		}
	}
	m, err := cudacollective.NewMembership(ranks)
	if err != nil {
		return nil, fmt.Errorf("nvl72: build rail membership: %w", err)
	}

	op := cudacollective.OperationDescriptor{
		Kind:     cudacollective.KindAllGather,
		DataType: cudair.Float16,
		Count:    tokensPerGPU * topK * hiddenDim,
		Topology: cudacollective.TopologyRDMA,
	}
	adaptive, err := cudacollective.PlanAdaptiveGINCollective(
		m,
		op,
		basePlan.GinContexts,
		rails,
		cudacollective.TransportTypeMoonEP,
	)
	if err != nil {
		return nil, fmt.Errorf("nvl72: adaptive gin collective: %w", err)
	}

	var healthy, degraded, stalled int
	for _, r := range rails {
		switch {
		case r.Stalled:
			stalled++
		case r.Degraded:
			degraded++
		default:
			healthy++
		}
	}

	effectiveGBs := adaptive.EffectiveBwGBps
	interRackBytes := basePlan.Pod.HierarchicalInterRackDispatchBytes + basePlan.Pod.HierarchicalInterRackCombineBytes
	if interRackBytes == 0 {
		interRackBytes = uint64(basePlan.DispatchWinBytes)
	}
	var estNs uint64
	if effectiveGBs > 0 {
		estNs = uint64(float64(interRackBytes) / effectiveGBs)
	}

	return &AdaptiveGINScaleOutPlan{
		ScaleOut:             basePlan,
		AdaptiveCollective:   adaptive,
		HealthyRailCount:     healthy,
		DegradedRailCount:    degraded,
		StalledRailCount:     stalled,
		EffectiveScaleOutGBs: effectiveGBs,
		EstimatedScaleOutNs:  estNs,
	}, nil
}
