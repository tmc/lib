// SPDX-License-Identifier: Apache-2.0

package ep

import (
	"errors"
	"fmt"
	"math"
	"sort"

	"github.com/tmc/lib/nvidia/x/nn/moe"
)

// ErrCapacityExceeded reports that one or more routed tokens exceeded the
// per-slot capacity bound configured by [Config.CapacityFactor] under
// [OverflowError].
var ErrCapacityExceeded = errors.New("ep: expert capacity exceeded")

// OverflowPolicy selects how [RankWorker.ForwardStep] handles routes that
// exceed a physical slot's capacity when [Config.CapacityFactor] > 0.
type OverflowPolicy int

const (
	// OverflowError rejects the step with [ErrCapacityExceeded].
	OverflowError OverflowPolicy = iota
	// OverflowDrop drops excess routes and counts them in [StepStats.DroppedRoutes].
	OverflowDrop
	// OverflowReroute substitutes the highest-scoring non-full logical expert
	// not already chosen by the token, renormalizes the token's gate weights,
	// and counts substitutions in [StepStats.ReroutedRoutes].
	OverflowReroute
)

// String returns the human-readable policy name.
func (p OverflowPolicy) String() string {
	switch p {
	case OverflowError:
		return "error"
	case OverflowDrop:
		return "drop"
	case OverflowReroute:
		return "reroute"
	default:
		return fmt.Sprintf("OverflowPolicy(%d)", int(p))
	}
}

// Config configures a sharded [RankWorker].
type Config struct {
	WorldSize         int
	NumLogicalExperts int
	TopK              int
	HiddenDim         int

	// CapacityFactor bounds routes dispatched per physical slot to
	// ceil(CapacityFactor * localBatch * TopK / numPhysicalSlots). Zero means
	// unlimited capacity.
	CapacityFactor float64

	// Overflow selects the policy when CapacityFactor > 0 and a slot is full.
	Overflow OverflowPolicy

	// DedupByRank deduplicates token hidden vectors sent to a remote rank when
	// a token selects two or more experts residing on that rank, and sums
	// weighted expert outputs on the remote rank before combine. [DefaultConfig]
	// sets DedupByRank to true.
	DedupByRank bool
}

// DefaultConfig returns a valid [Config] with DedupByRank enabled and
// [OverflowError] selected.
func DefaultConfig(worldSize, numLogicalExperts, topK, hiddenDim int) Config {
	return Config{
		WorldSize:         worldSize,
		NumLogicalExperts: numLogicalExperts,
		TopK:              topK,
		HiddenDim:         hiddenDim,
		Overflow:          OverflowError,
		DedupByRank:       true,
	}
}

// Validate checks that c defines a valid expert-parallel configuration.
func (c Config) Validate() error {
	if c.WorldSize < 1 {
		return fmt.Errorf("ep: WorldSize %d must be >= 1", c.WorldSize)
	}
	if c.NumLogicalExperts < 1 {
		return fmt.Errorf("ep: NumLogicalExperts %d must be >= 1", c.NumLogicalExperts)
	}
	if c.TopK < 1 || c.TopK > c.NumLogicalExperts {
		return fmt.Errorf("ep: TopK %d outside [1, %d]", c.TopK, c.NumLogicalExperts)
	}
	if c.HiddenDim < 1 {
		return fmt.Errorf("ep: HiddenDim %d must be >= 1", c.HiddenDim)
	}
	if math.IsNaN(c.CapacityFactor) || math.IsInf(c.CapacityFactor, 0) || c.CapacityFactor < 0 {
		return fmt.Errorf("ep: CapacityFactor %v must be finite and >= 0", c.CapacityFactor)
	}
	if c.Overflow < OverflowError || c.Overflow > OverflowReroute {
		return fmt.Errorf("ep: unknown OverflowPolicy %d", c.Overflow)
	}
	return nil
}

// StepStats summarizes communication volume, load balance, and overflow
// behavior for one [RankWorker.ForwardStep].
type StepStats struct {
	WireBytesSent     int
	NaiveWireBytes    int
	DedupSavingsRatio float64
	PerRankTokens     []int
	MaxLoadSkew       float64
	DroppedRoutes     int
	ReroutedRoutes    int
}

// InitialPlacement constructs a valid initial PhysicalToLogical table of length
// numPhysicalExperts covering all logical experts [0, numLogicalExperts).
// Redundant slots beyond numLogicalExperts are assigned to the last logical
// expert so hot-expert replication must be earned by [Rebalance].
func InitialPlacement(numLogicalExperts, numPhysicalExperts int) ([]int32, error) {
	if numLogicalExperts < 1 {
		return nil, fmt.Errorf("ep: numLogicalExperts %d must be >= 1", numLogicalExperts)
	}
	if numPhysicalExperts < numLogicalExperts {
		return nil, fmt.Errorf("ep: numPhysicalExperts %d < numLogicalExperts %d", numPhysicalExperts, numLogicalExperts)
	}
	placement := make([]int32, numPhysicalExperts)
	for i := 0; i < numLogicalExperts; i++ {
		placement[i] = int32(i)
	}
	for i := numLogicalExperts; i < numPhysicalExperts; i++ {
		placement[i] = int32(numLogicalExperts - 1)
	}
	return placement, nil
}

type routedChoice struct {
	tokenIdx     int
	logicalID    int
	physicalSlot int
	weight       float32
}

type rankedCandidate struct {
	logicalID int
	score     float32
	logit     float32
}

func rankAllCandidates(logits, biases []float32) []rankedCandidate {
	n := len(logits)
	cands := make([]rankedCandidate, n)
	for i := 0; i < n; i++ {
		var b float32
		if i < len(biases) {
			b = biases[i]
		}
		cands[i] = rankedCandidate{
			logicalID: i,
			score:     logits[i] + b,
			logit:     logits[i],
		}
	}
	sort.Slice(cands, func(i, j int) bool {
		if cands[i].score != cands[j].score {
			return cands[i].score > cands[j].score
		}
		return cands[i].logicalID < cands[j].logicalID
	})
	return cands
}

// selectReplica picks the least-loaded physical slot of a logical expert that
// has remaining capacity (if slotCap > 0), breaking ties in round-robin order
// starting at startCursor so replicas split traffic evenly across ranks.
func selectReplica(replicas []int32, slotLoad []int, slotCap, startCursor int) (slot int, ok bool) {
	n := len(replicas)
	if n == 0 {
		return -1, false
	}
	bestSlot := -1
	bestLoad := math.MaxInt
	start := startCursor % n
	for off := 0; off < n; off++ {
		s := int(replicas[(start+off)%n])
		ld := slotLoad[s]
		if slotCap > 0 && ld >= slotCap {
			continue
		}
		if ld < bestLoad {
			bestLoad = ld
			bestSlot = s
		}
	}
	return bestSlot, bestSlot >= 0
}

func softmaxSelectedLogits(logits []float32, chosen []routedChoice) {
	if len(chosen) == 0 {
		return
	}
	maxLogit := logits[chosen[0].logicalID]
	for i := 1; i < len(chosen); i++ {
		if l := logits[chosen[i].logicalID]; l > maxLogit {
			maxLogit = l
		}
	}
	var sumExp float32
	for i := range chosen {
		e := float32(math.Exp(float64(logits[chosen[i].logicalID] - maxLogit)))
		chosen[i].weight = e
		sumExp += e
	}
	for i := range chosen {
		chosen[i].weight /= sumExp
	}
}

func routeLocalBatch(
	cfg Config,
	rank int,
	router *moe.GroupedTopKRouter,
	logicalToPhysical [][]int32,
	numPhysical int,
	logits [][]float32,
) (routes []routedChoice, dropped, rerouted int, overflowed bool, err error) {
	if len(logits) == 0 {
		return nil, 0, 0, false, nil
	}

	var slotCap int
	if cfg.CapacityFactor > 0 {
		slotCap = max(1, int(math.Ceil(cfg.CapacityFactor*float64(len(logits)*cfg.TopK)/float64(numPhysical))))
	}
	slotLoad := make([]int, numPhysical)
	rrCursor := make([]int, cfg.NumLogicalExperts)
	for e := range rrCursor {
		rrCursor[e] = rank
	}
	biases := router.Biases()

	routes = make([]routedChoice, 0, len(logits)*cfg.TopK)
	for t := range logits {
		dec, err := router.Route(logits[t])
		if err != nil {
			return nil, 0, 0, false, fmt.Errorf("ep: rank %d token %d: %w", rank, t, err)
		}

		tokenChoices := make([]routedChoice, 0, len(dec.SelectedExperts))
		usedLogical := make(map[int]bool, len(dec.SelectedExperts))
		for _, e := range dec.SelectedExperts {
			usedLogical[e] = true
		}

		var cands []rankedCandidate
		needRenorm := false

		for k, logicalE := range dec.SelectedExperts {
			w := dec.Weights[k]
			slot, ok := selectReplica(logicalToPhysical[logicalE], slotLoad, slotCap, rrCursor[logicalE])
			rrCursor[logicalE]++
			if ok {
				slotLoad[slot]++
				tokenChoices = append(tokenChoices, routedChoice{
					tokenIdx:     t,
					logicalID:    logicalE,
					physicalSlot: slot,
					weight:       w,
				})
				continue
			}

			switch cfg.Overflow {
			case OverflowError:
				return nil, 0, 0, true, nil
			case OverflowDrop:
				dropped++
			case OverflowReroute:
				if cands == nil {
					cands = rankAllCandidates(logits[t], biases)
				}
				found := false
				for _, cand := range cands {
					if usedLogical[cand.logicalID] {
						continue
					}
					altSlot, altOK := selectReplica(logicalToPhysical[cand.logicalID], slotLoad, slotCap, rrCursor[cand.logicalID])
					if !altOK {
						continue
					}
					rrCursor[cand.logicalID]++
					slotLoad[altSlot]++
					usedLogical[cand.logicalID] = true
					tokenChoices = append(tokenChoices, routedChoice{
						tokenIdx:     t,
						logicalID:    cand.logicalID,
						physicalSlot: altSlot,
					})
					rerouted++
					needRenorm = true
					found = true
					break
				}
				if !found {
					dropped++
				}
			}
		}
		if needRenorm && len(tokenChoices) > 0 {
			softmaxSelectedLogits(logits[t], tokenChoices)
		}
		routes = append(routes, tokenChoices...)
	}
	return routes, dropped, rerouted, false, nil
}

func computeMaxLoadSkew(perRank []int) float64 {
	if len(perRank) == 0 {
		return 1.0
	}
	total, top := 0, 0
	for _, n := range perRank {
		total += n
		if n > top {
			top = n
		}
	}
	if total == 0 {
		return 1.0
	}
	return float64(top) * float64(len(perRank)) / float64(total)
}

func buildLogicalToPhysical(placement []int32, numLogical int) ([][]int32, error) {
	l2p := make([][]int32, numLogical)
	for slot, logical := range placement {
		if logical < 0 || int(logical) >= numLogical {
			return nil, fmt.Errorf("ep: placement slot %d has invalid logical expert %d", slot, logical)
		}
		l2p[logical] = append(l2p[logical], int32(slot))
	}
	for e := 0; e < numLogical; e++ {
		if len(l2p[e]) == 0 {
			return nil, fmt.Errorf("ep: logical expert %d has no physical slot in placement", e)
		}
	}
	return l2p, nil
}
