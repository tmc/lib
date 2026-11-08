package cudacollective

import (
	"errors"
	"fmt"
	"math"
)

const (
	defaultHealthyGINRailBwGBps  = 50.0
	defaultDegradedGINRailBwGBps = 12.5
)

// GINRailHealth reports the link health and observed throughput of one
// network rail (such as a ConnectX-7/ConnectX-8 NIC port or RoCE/IB plane).
type GINRailHealth struct {
	RailIndex      int
	Degraded       bool
	Stalled        bool
	ObservedBwGBps float64
	ErrorCount     uint64
}

// AdaptiveGINPlan binds a [GINPlan] to healthy network rails or resolves a
// fallback [TransportType] when all GIN rails are stalled.
type AdaptiveGINPlan struct {
	SelectedTransport TransportType
	Plan              *GINPlan
	StepRails         []int
	ActiveRails       []int
	DegradedRails     []int
	EffectiveBwGBps   float64
	FallbackReason    string
}

// PlanAdaptiveGINCollective plans a one-sided GIN collective across m and
// assigns each step round-robin across healthy network rails, degrading to
// non-stalled degraded rails or resolving fallback when all GIN rails are
// stalled (compiled/linked; loopback-emulated; never executed over a network).
func PlanAdaptiveGINCollective(
	m Membership,
	op OperationDescriptor,
	contexts int,
	rails []GINRailHealth,
	fallback TransportType,
) (*AdaptiveGINPlan, error) {
	if len(rails) == 0 {
		return nil, errors.New("cudacollective: gin rails must not be empty")
	}
	seen := make(map[int]bool, len(rails))
	for _, r := range rails {
		if r.RailIndex < 0 {
			return nil, fmt.Errorf("cudacollective: negative gin rail index %d", r.RailIndex)
		}
		if math.IsNaN(r.ObservedBwGBps) || math.IsInf(r.ObservedBwGBps, 0) || r.ObservedBwGBps < 0 {
			return nil, fmt.Errorf("cudacollective: invalid gin rail %d bandwidth %v", r.RailIndex, r.ObservedBwGBps)
		}
		if seen[r.RailIndex] {
			return nil, fmt.Errorf("cudacollective: duplicate gin rail index %d", r.RailIndex)
		}
		seen[r.RailIndex] = true
	}

	plan, err := PlanGINCollective(m, op, contexts)
	if err != nil {
		return nil, err
	}

	var (
		healthy     []GINRailHealth
		degraded    []GINRailHealth
		degradedIDs []int
	)
	for _, r := range rails {
		switch {
		case r.Stalled:
		case r.Degraded:
			degraded = append(degraded, r)
			degradedIDs = append(degradedIDs, r.RailIndex)
		default:
			healthy = append(healthy, r)
		}
	}

	numSteps := 0
	if len(plan.StepsByRank) > 0 {
		numSteps = len(plan.StepsByRank[0])
	}

	// Case A: At least one healthy rail exists.
	if len(healthy) > 0 {
		activeIDs := make([]int, len(healthy))
		var effBw float64
		for i, r := range healthy {
			activeIDs[i] = r.RailIndex
			bw := r.ObservedBwGBps
			if bw == 0 {
				bw = defaultHealthyGINRailBwGBps
			}
			effBw += bw
		}
		stepRails := make([]int, numSteps)
		for i := range numSteps {
			stepRails[i] = activeIDs[i%len(activeIDs)]
		}
		return &AdaptiveGINPlan{
			SelectedTransport: TransportTypeGIN,
			Plan:              plan,
			StepRails:         stepRails,
			ActiveRails:       activeIDs,
			DegradedRails:     degradedIDs,
			EffectiveBwGBps:   effBw,
		}, nil
	}

	// Case B: Zero healthy rails, but at least one degraded (!Stalled) rail exists.
	if len(degraded) > 0 {
		activeIDs := make([]int, len(degraded))
		var effBw float64
		for i, r := range degraded {
			activeIDs[i] = r.RailIndex
			bw := r.ObservedBwGBps
			if bw == 0 {
				bw = defaultDegradedGINRailBwGBps
			}
			effBw += bw
		}
		stepRails := make([]int, numSteps)
		for i := range numSteps {
			stepRails[i] = activeIDs[i%len(activeIDs)]
		}
		degradedCopy := make([]int, len(activeIDs))
		copy(degradedCopy, activeIDs)
		return &AdaptiveGINPlan{
			SelectedTransport: TransportTypeGIN,
			Plan:              plan,
			StepRails:         stepRails,
			ActiveRails:       activeIDs,
			DegradedRails:     degradedCopy,
			EffectiveBwGBps:   effBw,
			FallbackReason:    "gin_degraded_rails_only",
		}, nil
	}

	// Case C: All rails have Stalled == true.
	if fallback == 0 || fallback == TransportTypeGIN {
		fallback = TransportTypeNCCLTest
	}
	if !validNonGINFallbackTransport(fallback) {
		return nil, fmt.Errorf("cudacollective: invalid fallback transport %v", fallback)
	}
	return &AdaptiveGINPlan{
		SelectedTransport: fallback,
		Plan:              nil,
		FallbackReason:    "all_gin_rails_stalled",
	}, nil
}

func validNonGINFallbackTransport(t TransportType) bool {
	switch t {
	case TransportTypeNVLSHM,
		TransportTypeMoonEP,
		TransportTypeNCCLTest,
		TransportTypeTCPSocket,
		TransportTypeControlPlaneTest:
		return true
	default:
		return false
	}
}
