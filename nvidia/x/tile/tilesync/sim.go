package tilesync

import (
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda/graph"
)

// DefaultSimSpinLimit is the default tick bound used by [Simulate] when
// [SimConfig.SpinLimit] is zero.
const DefaultSimSpinLimit uint64 = 1024

// ErrSpinExhausted reports that a resident consumer CTA reached its spin bound
// without observing all required producer semaphore arrivals.
var ErrSpinExhausted = errors.New("tilesync: spin limit exhausted")

// ScheduleOrder controls how [Simulate] admits pending producer and consumer
// CTAs into a shared pool of SM slots.
type ScheduleOrder uint8

const (
	// ScheduleConsumerFirst admits pending consumer CTAs before producer CTAs.
	// This adversarial order exposes shared-context starvation.
	ScheduleConsumerFirst ScheduleOrder = iota

	// ScheduleProducerFirst admits pending producer CTAs before consumer CTAs.
	ScheduleProducerFirst

	// ScheduleInterleaved alternates admitting one consumer CTA and one
	// producer CTA into free shared slots.
	ScheduleInterleaved
)

// SimConfig parameterizes a deterministic host-only SM-slot simulation.
type SimConfig struct {
	// Mode selects the isolation model to simulate. Unlike CheckAdmission,
	// Simulate accepts ProgressSharedContext so starvation can be reproduced.
	Mode ProgressMode

	// TotalSMs is the device SM count. Zero defaults to DefaultGB10SMs (48).
	TotalSMs int

	// MaxActiveCTAsPerSM is the number of concurrent CTA slots per SM.
	// Zero defaults to 1.
	MaxActiveCTAsPerSM int

	// ProducerSMs and ConsumerSMs specify the disjoint SM partition sizes
	// when Mode == ProgressDisjointGreenSMs and GreenPlan is nil.
	ProducerSMs int
	ConsumerSMs int

	// GreenPlan, ProducerRole, and ConsumerRole optionally provide the
	// disjoint SM partition sizes for ProgressDisjointGreenSMs.
	GreenPlan    *graph.Plan
	ProducerRole graph.Role
	ConsumerRole graph.Role

	// Order controls CTA admission order into shared SM slots.
	Order ScheduleOrder

	// SpinLimit bounds the number of ticks a resident consumer CTA may spin
	// waiting on tile semaphores before aborting with ErrSpinExhausted.
	// Zero defaults to DefaultSimSpinLimit.
	SpinLimit uint64

	// ProducerTicks is the number of ticks each producer CTA executes before
	// signaling its tiles and vacating its SM slot. Zero defaults to 1.
	ProducerTicks uint64

	// ConsumerTicks is the number of ticks each consumer CTA executes after
	// all its waited tiles reach their target counts. Zero defaults to 1.
	ConsumerTicks uint64
}

// SimResult reports the outcome of a deterministic SM-slot simulation.
type SimResult struct {
	Ticks              uint64
	ProducersCompleted int
	ConsumersCompleted int
	TilesSignaled      uint64
	TileCounts         []uint32
	MaxSpinObserved    uint64
	AbortedConsumer    int // consumer CTA index that hit SpinLimit, or -1
}

type activeCTA struct {
	id        int
	remaining uint64
	spins     uint64
}

// Simulate runs a deterministic tick-based SM-slot forward-progress simulation
// of m under cfg.
//
// Resident CTAs occupy their SM slot non-preemptively until they complete or a
// waiting consumer hits cfg.SpinLimit. On a shared context with
// [ScheduleConsumerFirst], consumer CTAs that fill all SM slots starve queued
// producers and deterministically return an error wrapping [ErrSpinExhausted].
// Disjoint green-context partitions ([ProgressDisjointGreenSMs]) and fitted
// co-resident grids ([ProgressCoResidentGrid]) complete every tile handoff.
func Simulate(cfg SimConfig, m TileMap) (SimResult, error) {
	targets, err := m.TargetCounts()
	if err != nil {
		return SimResult{}, fmt.Errorf("simulate: %w", err)
	}

	totalSMs := cfg.TotalSMs
	if totalSMs == 0 {
		if cfg.GreenPlan != nil {
			totalSMs = cfg.GreenPlan.TotalSMs
		} else {
			totalSMs = DefaultGB10SMs
		}
	}
	if totalSMs < 0 {
		return SimResult{}, fmt.Errorf("simulate: TotalSMs %d must be positive", totalSMs)
	}

	ctasPerSM := cfg.MaxActiveCTAsPerSM
	if ctasPerSM == 0 {
		ctasPerSM = 1
	}
	if ctasPerSM < 0 {
		return SimResult{}, fmt.Errorf("simulate: MaxActiveCTAsPerSM %d must be positive", ctasPerSM)
	}

	spinLimit := cfg.SpinLimit
	if spinLimit == 0 {
		spinLimit = DefaultSimSpinLimit
	}
	prodTicks := cfg.ProducerTicks
	if prodTicks == 0 {
		prodTicks = 1
	}
	consTicks := cfg.ConsumerTicks
	if consTicks == 0 {
		consTicks = 1
	}

	var (
		sharedCap int
		prodCap   int
		consCap   int
		disjoint  bool
	)

	switch cfg.Mode {
	case ProgressSharedContext:
		sharedCap = totalSMs * ctasPerSM

	case ProgressCoResidentGrid:
		sharedCap = totalSMs * ctasPerSM
		totalCTAs := len(m.ProducerWrites) + len(m.ConsumerReads)
		if totalCTAs > sharedCap {
			return SimResult{}, fmt.Errorf("simulate: %w: co-resident grid needs %d CTAs, device holds %d",
				ErrAdmissionDenied, totalCTAs, sharedCap)
		}

	case ProgressDisjointGreenSMs:
		disjoint = true
		pSMs, cSMs, err := resolveDisjointSMs(cfg, totalSMs)
		if err != nil {
			return SimResult{}, fmt.Errorf("simulate: %w", err)
		}
		prodCap = pSMs * ctasPerSM
		consCap = cSMs * ctasPerSM

	default:
		return SimResult{}, fmt.Errorf("simulate: unknown progress mode %v", cfg.Mode)
	}

	sem := make([]uint32, m.NumTiles)
	res := SimResult{
		TileCounts:      sem,
		AbortedConsumer: -1,
	}

	nextProd := 0
	nextCons := 0
	totalProd := len(m.ProducerWrites)
	totalCons := len(m.ConsumerReads)
	interleaveConsumer := true

	var activeProds []activeCTA
	var activeCons []activeCTA

	for res.ProducersCompleted < totalProd || res.ConsumersCompleted < totalCons {
		// Step 1: admit pending CTAs into free SM slots.
		if disjoint {
			for nextProd < totalProd && len(activeProds) < prodCap {
				activeProds = append(activeProds, activeCTA{id: nextProd, remaining: prodTicks})
				nextProd++
			}
			for nextCons < totalCons && len(activeCons) < consCap {
				activeCons = append(activeCons, activeCTA{id: nextCons, remaining: consTicks})
				nextCons++
			}
		} else {
			for len(activeProds)+len(activeCons) < sharedCap && (nextProd < totalProd || nextCons < totalCons) {
				switch cfg.Order {
				case ScheduleConsumerFirst:
					if nextCons < totalCons {
						activeCons = append(activeCons, activeCTA{id: nextCons, remaining: consTicks})
						nextCons++
					} else {
						activeProds = append(activeProds, activeCTA{id: nextProd, remaining: prodTicks})
						nextProd++
					}
				case ScheduleProducerFirst:
					if nextProd < totalProd {
						activeProds = append(activeProds, activeCTA{id: nextProd, remaining: prodTicks})
						nextProd++
					} else {
						activeCons = append(activeCons, activeCTA{id: nextCons, remaining: consTicks})
						nextCons++
					}
				case ScheduleInterleaved:
					if interleaveConsumer && nextCons < totalCons || nextProd >= totalProd {
						activeCons = append(activeCons, activeCTA{id: nextCons, remaining: consTicks})
						nextCons++
						interleaveConsumer = false
					} else {
						activeProds = append(activeProds, activeCTA{id: nextProd, remaining: prodTicks})
						nextProd++
						interleaveConsumer = true
					}
				default:
					return SimResult{}, fmt.Errorf("simulate: unknown schedule order %d", cfg.Order)
				}
			}
		}

		res.Ticks++

		// Step 2: evaluate resident consumers against semaphore state visible at
		// the start of this tick.
		nextActiveCons := activeCons[:0]
		for _, c := range activeCons {
			r := m.ConsumerReads[c.id]
			if tilesReady(sem, targets, r) {
				c.remaining--
				if c.remaining == 0 {
					res.ConsumersCompleted++
					continue
				}
			} else {
				c.spins++
				if c.spins > res.MaxSpinObserved {
					res.MaxSpinObserved = c.spins
				}
				if c.spins >= spinLimit {
					res.AbortedConsumer = c.id
					return res, fmt.Errorf("%w: consumer CTA %d waited %d ticks for tiles [%d, %d)",
						ErrSpinExhausted, c.id, c.spins, r.First, r.First+r.Count)
				}
			}
			nextActiveCons = append(nextActiveCons, c)
		}
		activeCons = nextActiveCons

		// Step 3: advance resident producers and publish signals on completion.
		nextActiveProds := activeProds[:0]
		for _, p := range activeProds {
			p.remaining--
			if p.remaining == 0 {
				r := m.ProducerWrites[p.id]
				for t := r.First; t < r.First+r.Count; t++ {
					sem[t]++
					res.TilesSignaled++
				}
				res.ProducersCompleted++
				continue
			}
			nextActiveProds = append(nextActiveProds, p)
		}
		activeProds = nextActiveProds
	}

	return res, nil
}

func resolveDisjointSMs(cfg SimConfig, totalSMs int) (int, int, error) {
	if cfg.GreenPlan != nil {
		if err := graph.VerifyPlan(*cfg.GreenPlan); err != nil {
			return 0, 0, fmt.Errorf("%w: invalid green plan: %w", ErrAdmissionDenied, err)
		}
		if cfg.TotalSMs > 0 && cfg.TotalSMs != cfg.GreenPlan.TotalSMs {
			return 0, 0, fmt.Errorf("%w: TotalSMs %d does not match GreenPlan.TotalSMs %d", ErrAdmissionDenied, cfg.TotalSMs, cfg.GreenPlan.TotalSMs)
		}
		if cfg.ProducerRole == cfg.ConsumerRole {
			return 0, 0, fmt.Errorf("%w: producer and consumer share role %v", ErrAdmissionDenied, cfg.ProducerRole)
		}
		prod, ok := cfg.GreenPlan.Partition(cfg.ProducerRole)
		if !ok {
			return 0, 0, fmt.Errorf("%w: green plan missing producer role %v", ErrAdmissionDenied, cfg.ProducerRole)
		}
		cons, ok := cfg.GreenPlan.Partition(cfg.ConsumerRole)
		if !ok {
			return 0, 0, fmt.Errorf("%w: green plan missing consumer role %v", ErrAdmissionDenied, cfg.ConsumerRole)
		}
		if prod.Mask.Overlaps(cons.Mask) {
			return 0, 0, fmt.Errorf("%w: producer and consumer partitions overlap", ErrAdmissionDenied)
		}
		return prod.SMs, cons.SMs, nil
	}

	if cfg.ProducerSMs <= 0 || cfg.ConsumerSMs <= 0 {
		return 0, 0, fmt.Errorf("%w: disjoint mode requires positive ProducerSMs (%d) and ConsumerSMs (%d)",
			ErrAdmissionDenied, cfg.ProducerSMs, cfg.ConsumerSMs)
	}
	if cfg.ProducerSMs+cfg.ConsumerSMs > totalSMs {
		return 0, 0, fmt.Errorf("%w: ProducerSMs (%d) + ConsumerSMs (%d) exceeds TotalSMs (%d)",
			ErrAdmissionDenied, cfg.ProducerSMs, cfg.ConsumerSMs, totalSMs)
	}
	return cfg.ProducerSMs, cfg.ConsumerSMs, nil
}

func tilesReady(sem, targets []uint32, r TileRange) bool {
	for t := r.First; t < r.First+r.Count; t++ {
		if sem[t] < targets[t] {
			return false
		}
	}
	return true
}
