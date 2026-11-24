package weightdist

import (
	"fmt"
	"math"
	"math/rand"
	"sort"
	"sync"
)

// UnknownLoadPrior is the neutral load score assumed for candidates whose
// SourceLoad is nil, matching ModelExpress's source_selection.py.
const UnknownLoadPrior = 0.5

// TargetContext identifies the pulling worker for stateless source selection.
type TargetContext struct {
	ModelName  string
	WorkerID   string
	WorkerRank uint32
}

// Selector orders compatible source candidates into a per-target preference list.
// Implementations must not mutate the input slice.
type Selector interface {
	Name() string
	Order(candidates []SourceInstanceRef, target TargetContext) []SourceInstanceRef
}

func identityDigest(candidate SourceInstanceRef, target TargetContext) uint64 {
	key := fmt.Sprintf("%s|%s|%d|%s|%s|%d",
		target.ModelName,
		target.WorkerID,
		target.WorkerRank,
		candidate.SourceID,
		candidate.WorkerID,
		candidate.WorkerRank,
	)
	return blake2b64BigEndian([]byte(key))
}

func unitHash(candidate SourceInstanceRef, target TargetContext) float64 {
	return float64(identityDigest(candidate, target)) / math.Exp2(64)
}

func clampUnit(v float64) float64 {
	if v < 0 {
		return 0
	}
	if v > 1 {
		return 1
	}
	return v
}

type randomSelector struct {
	mu  sync.Mutex
	rng *rand.Rand
}

// NewRandomSelector returns a [Selector] that shuffles candidates using a local
// PRNG seeded with seed.
func NewRandomSelector(seed int64) Selector {
	return &randomSelector{rng: rand.New(rand.NewSource(seed))}
}

func (s *randomSelector) Name() string { return "random" }

func (s *randomSelector) Order(candidates []SourceInstanceRef, _ TargetContext) []SourceInstanceRef {
	out := make([]SourceInstanceRef, len(candidates))
	copy(out, candidates)
	s.mu.Lock()
	s.rng.Shuffle(len(out), func(i, j int) { out[i], out[j] = out[j], out[i] })
	s.mu.Unlock()
	return out
}

type rendezvousSelector struct{}

// NewRendezvousSelector returns a stateless HRW [Selector] using RFC 7693
// BLAKE2b-64, bit-identical to ModelExpress Python's RendezvousHashSelector.
func NewRendezvousSelector() Selector { return rendezvousSelector{} }

func (rendezvousSelector) Name() string { return "rendezvous_hash" }

func (rendezvousSelector) Order(candidates []SourceInstanceRef, target TargetContext) []SourceInstanceRef {
	type scored struct {
		c     SourceInstanceRef
		score uint64
	}
	items := make([]scored, len(candidates))
	for i, c := range candidates {
		items[i] = scored{c: c, score: identityDigest(c, target)}
	}
	sort.SliceStable(items, func(i, j int) bool {
		return items[i].score > items[j].score
	})
	out := make([]SourceInstanceRef, len(items))
	for i, it := range items {
		out[i] = it.c
	}
	return out
}

type loadAwareSelector struct {
	loadWeight float64
}

// NewLoadAwareSelector returns a [Selector] scoring candidates by
// unitHash(target, candidate) - loadWeight*load. Candidates with nil
// SourceLoad use [UnknownLoadPrior] (0.5); measured 0.0 receives no penalty.
// Negative or non-finite loadWeight values are clamped to 0.
func NewLoadAwareSelector(loadWeight float64) Selector {
	if math.IsNaN(loadWeight) || math.IsInf(loadWeight, 0) || loadWeight < 0 {
		loadWeight = 0
	}
	return loadAwareSelector{loadWeight: loadWeight}
}

func (loadAwareSelector) Name() string { return "load_aware" }

func (s loadAwareSelector) Order(candidates []SourceInstanceRef, target TargetContext) []SourceInstanceRef {
	type scored struct {
		c     SourceInstanceRef
		score float64
	}
	items := make([]scored, len(candidates))
	for i, c := range candidates {
		load := UnknownLoadPrior
		if c.SourceLoad != nil && !math.IsNaN(*c.SourceLoad) && !math.IsInf(*c.SourceLoad, 0) {
			load = clampUnit(*c.SourceLoad)
		}
		items[i] = scored{
			c:     c,
			score: unitHash(c, target) - s.loadWeight*load,
		}
	}
	sort.SliceStable(items, func(i, j int) bool {
		return items[i].score > items[j].score
	})
	out := make([]SourceInstanceRef, len(items))
	for i, it := range items {
		out[i] = it.c
	}
	return out
}

type topologyAwareSelector struct {
	levels     []string
	local      map[string]string
	loadWeight float64
}

// NewTopologyAwareSelector returns a locality-first [Selector] scoring
// candidates by (sharedDepth, tiebreak). sharedDepth is the deepest matching
// hierarchical prefix index across levels (broad to narrow), stopping at the
// first mismatch and skipping levels absent on both sides (-1 if none match).
// Within a locality tier, tiebreak is the rendezvous unit hash, optionally
// biased by -loadWeight*source_load when loadWeight > 0.
func NewTopologyAwareSelector(levels []string, local map[string]string, loadWeight float64) Selector {
	lvls := make([]string, len(levels))
	copy(lvls, levels)
	if len(lvls) == 0 {
		lvls = ResolveLevels("")
	}
	loc := make(map[string]string, len(local))
	for k, v := range local {
		loc[k] = v
	}
	if math.IsNaN(loadWeight) || math.IsInf(loadWeight, 0) || loadWeight < 0 {
		loadWeight = 0
	}
	return topologyAwareSelector{
		levels:     lvls,
		local:      loc,
		loadWeight: loadWeight,
	}
}

func (topologyAwareSelector) Name() string { return "topology_aware" }

func (s topologyAwareSelector) sharedDepth(sourceTopology map[string]string) int {
	depth := -1
	for i, level := range s.levels {
		localVal, hasLocal := s.local[level]
		srcVal, hasSrc := sourceTopology[level]
		if !hasLocal && !hasSrc {
			continue
		}
		if !hasLocal || !hasSrc || localVal != srcVal {
			break
		}
		depth = i
	}
	return depth
}

func (s topologyAwareSelector) Order(candidates []SourceInstanceRef, target TargetContext) []SourceInstanceRef {
	type scored struct {
		c        SourceInstanceRef
		depth    int
		tiebreak float64
	}
	items := make([]scored, len(candidates))
	for i, c := range candidates {
		tb := unitHash(c, target)
		if s.loadWeight > 0 {
			load := 0.0
			if c.SourceLoad != nil && !math.IsNaN(*c.SourceLoad) && !math.IsInf(*c.SourceLoad, 0) {
				load = clampUnit(*c.SourceLoad)
			}
			tb -= s.loadWeight * load
		}
		items[i] = scored{
			c:        c,
			depth:    s.sharedDepth(c.Topology),
			tiebreak: tb,
		}
	}
	sort.SliceStable(items, func(i, j int) bool {
		if items[i].depth != items[j].depth {
			return items[i].depth > items[j].depth
		}
		return items[i].tiebreak > items[j].tiebreak
	})
	out := make([]SourceInstanceRef, len(items))
	for i, it := range items {
		out[i] = it.c
	}
	return out
}
