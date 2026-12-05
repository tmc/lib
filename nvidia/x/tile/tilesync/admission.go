package tilesync

import (
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda/graph"
)

const (
	// DefaultGB10SMs is the physical SM count of NVIDIA GB10 (sm_121a).
	DefaultGB10SMs = 48

	// DefaultSpinLimit is the default per-CTA device spin iteration bound
	// matching package mega's bounded-wait contract.
	DefaultSpinLimit uint64 = 1 << 24
)

// ErrAdmissionDenied reports that a tile-semaphore launch configuration
// violates the forward-progress or bounded-spin admission rules.
var ErrAdmissionDenied = errors.New("tilesync: admission denied")

// ProgressMode declares how forward progress is guaranteed for CTAs spinning
// on tile semaphores.
type ProgressMode uint8

const (
	// ProgressSharedContext runs producer and consumer kernels on separate
	// streams in a shared CUDA context with no co-residency guarantee.
	// CheckAdmission always rejects this mode because consumer CTAs can
	// occupy all SMs and starve producers.
	ProgressSharedContext ProgressMode = iota

	// ProgressCoResidentGrid runs producer and consumer work in one
	// co-resident cooperative grid where all CTAs are simultaneously resident.
	ProgressCoResidentGrid

	// ProgressDisjointGreenSMs runs producer and consumer streams on disjoint
	// physical SM partitions from a [graph.Plan].
	ProgressDisjointGreenSMs
)

func (m ProgressMode) String() string {
	switch m {
	case ProgressSharedContext:
		return "ProgressSharedContext"
	case ProgressCoResidentGrid:
		return "ProgressCoResidentGrid"
	case ProgressDisjointGreenSMs:
		return "ProgressDisjointGreenSMs"
	default:
		return fmt.Sprintf("ProgressMode(%d)", m)
	}
}

// Admission describes the forward-progress isolation and spin-bound parameters
// for a producer/consumer tile-semaphore handoff.
type Admission struct {
	// Mode declares how forward progress is guaranteed for spinning waiters.
	Mode ProgressMode

	// TotalSMs is the device SM count (e.g. DefaultGB10SMs = 48).
	// For ProgressDisjointGreenSMs, zero inherits GreenPlan.TotalSMs.
	TotalSMs int

	// MaxActiveCTAsPerSM is the occupancy bound used by ProgressCoResidentGrid
	// to verify that all producer and consumer CTAs fit simultaneously on
	// TotalSMs. Zero defaults to 1 CTA per SM.
	MaxActiveCTAsPerSM int

	// GreenPlan is the disjoint SM partition plan required when
	// Mode == ProgressDisjointGreenSMs.
	GreenPlan *graph.Plan

	// ProducerRole and ConsumerRole identify the distinct producer and
	// consumer partitions in GreenPlan when Mode == ProgressDisjointGreenSMs.
	ProducerRole graph.Role
	ConsumerRole graph.Role

	// SpinLimit bounds the maximum spin iterations a waiting CTA may execute
	// before aborting with [ErrSpinExhausted]. Must be positive.
	SpinLimit uint64
}

// CheckAdmission validates m and verifies that a guarantees forward progress
// for spinning waiters with a bounded spin limit.
//
// Cross-stream spin-waiting on a shared context ([ProgressSharedContext]) is
// always rejected. [ProgressCoResidentGrid] requires that all producer and
// consumer CTAs fit simultaneously within TotalSMs * MaxActiveCTAsPerSM.
// [ProgressDisjointGreenSMs] requires a verified [graph.Plan] containing two
// distinct, non-overlapping partitions for ProducerRole and ConsumerRole.
func CheckAdmission(a Admission, m TileMap) error {
	if err := m.Validate(); err != nil {
		return fmt.Errorf("check admission: %w", err)
	}
	if a.SpinLimit == 0 {
		return fmt.Errorf("%w: spin limit must be positive", ErrAdmissionDenied)
	}

	switch a.Mode {
	case ProgressSharedContext:
		return fmt.Errorf("%w: %s cannot guarantee forward progress; use %s or %s",
			ErrAdmissionDenied, ProgressSharedContext, ProgressCoResidentGrid, ProgressDisjointGreenSMs)

	case ProgressCoResidentGrid:
		if a.TotalSMs <= 0 {
			return fmt.Errorf("%w: co-resident grid requires positive TotalSMs, got %d", ErrAdmissionDenied, a.TotalSMs)
		}
		ctasPerSM := a.MaxActiveCTAsPerSM
		if ctasPerSM == 0 {
			ctasPerSM = 1
		}
		if ctasPerSM < 0 {
			return fmt.Errorf("%w: MaxActiveCTAsPerSM %d must be positive", ErrAdmissionDenied, ctasPerSM)
		}
		capacity := a.TotalSMs * ctasPerSM
		totalCTAs := len(m.ProducerWrites) + len(m.ConsumerReads)
		if totalCTAs > capacity {
			return fmt.Errorf("%w: co-resident grid needs %d CTAs (%d producers + %d consumers), device holds %d (%d SMs * %d CTAs/SM)",
				ErrAdmissionDenied, totalCTAs, len(m.ProducerWrites), len(m.ConsumerReads), capacity, a.TotalSMs, ctasPerSM)
		}
		return nil

	case ProgressDisjointGreenSMs:
		if a.GreenPlan == nil {
			return fmt.Errorf("%w: %s requires a non-nil GreenPlan", ErrAdmissionDenied, ProgressDisjointGreenSMs)
		}
		if err := graph.VerifyPlan(*a.GreenPlan); err != nil {
			return fmt.Errorf("%w: invalid green plan: %w", ErrAdmissionDenied, err)
		}
		if a.TotalSMs < 0 {
			return fmt.Errorf("%w: TotalSMs %d must be non-negative", ErrAdmissionDenied, a.TotalSMs)
		}
		if a.TotalSMs > 0 && a.TotalSMs != a.GreenPlan.TotalSMs {
			return fmt.Errorf("%w: TotalSMs %d does not match GreenPlan.TotalSMs %d", ErrAdmissionDenied, a.TotalSMs, a.GreenPlan.TotalSMs)
		}
		if a.ProducerRole == a.ConsumerRole {
			return fmt.Errorf("%w: producer and consumer share role %v", ErrAdmissionDenied, a.ProducerRole)
		}
		prod, ok := a.GreenPlan.Partition(a.ProducerRole)
		if !ok {
			return fmt.Errorf("%w: green plan missing producer role %v", ErrAdmissionDenied, a.ProducerRole)
		}
		cons, ok := a.GreenPlan.Partition(a.ConsumerRole)
		if !ok {
			return fmt.Errorf("%w: green plan missing consumer role %v", ErrAdmissionDenied, a.ConsumerRole)
		}
		if prod.SMs <= 0 || cons.SMs <= 0 {
			return fmt.Errorf("%w: green partitions must have positive SMs (producer=%d, consumer=%d)", ErrAdmissionDenied, prod.SMs, cons.SMs)
		}
		if prod.Mask.Overlaps(cons.Mask) {
			return fmt.Errorf("%w: producer role %v and consumer role %v share SMs", ErrAdmissionDenied, a.ProducerRole, a.ConsumerRole)
		}
		return nil

	default:
		return fmt.Errorf("%w: unknown progress mode %v", ErrAdmissionDenied, a.Mode)
	}
}
