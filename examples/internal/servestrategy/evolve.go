package servestrategy

import (
	"context"
	"fmt"
	"math/rand"
	"slices"

	"github.com/tmc/lib/egraphcore"
)

// EvolveConfig bounds a multi-generation measured strategy search.
// Budget must be positive. Zero KeepBest, GenerationSize, and
// RestartStagnation default to 3, 4, and 2 respectively.
type EvolveConfig struct {
	Budget            int
	KeepBest          int
	GenerationSize    int
	RestartStagnation int
	Seed              uint64
}

// Evolve searches legal, executable, lossless dense-bf16 strategies
// across generations using egraphcore.MeasuredSearch. It evaluates
// eligible choices from seedPool first, then proposes legal mutations
// of measured parents (or fresh random samples when no parent exists or
// search stagnates) up to cfg.Budget distinct search trials. Only the
// best passing strategy is evaluated on confirmation. Confirmation
// validates the winner against baseline only, not pairwise superiority
// over runner-up ties. Evolve returns nil when no candidate passes both
// search and confirmation.
func Evolve(ctx context.Context, baseline Strategy, seedPool []Choice, hw Hardware, cfg EvolveConfig, search, confirmation Trial, eval Evaluator) (*Confirmed, error) {
	if !hw.Strict || baseline.Precision != "bf16" || baseline.WeightDType != "bf16" || baseline.KV != "dense" || len(Check(baseline, hw)) != 0 {
		return nil, fmt.Errorf("servestrategy: evolution requires a legal dense bf16 baseline on strict hardware")
	}
	if cfg.Budget < 1 || eval == nil {
		return nil, fmt.Errorf("servestrategy: need a positive evaluation budget and an evaluator")
	}
	if cfg.KeepBest < 0 || cfg.GenerationSize < 0 || cfg.RestartStagnation < 0 {
		return nil, fmt.Errorf("servestrategy: negative evolution population bound")
	}
	if search.Trace == "" || confirmation.Trace == "" || search.Trace == confirmation.Trace || search.Seed == confirmation.Seed {
		return nil, fmt.Errorf("servestrategy: confirmation needs a distinct prompt set and seed")
	}
	if cfg.KeepBest == 0 {
		cfg.KeepBest = 3
	}
	if cfg.GenerationSize == 0 {
		cfg.GenerationSize = 4
	}
	if cfg.RestartStagnation == 0 {
		cfg.RestartStagnation = 2
	}

	pop, err := egraphcore.NewMeasuredSearch[Choice](egraphcore.MeasuredSearchConfig{
		KeepBest:          cfg.KeepBest,
		GenerationSize:    cfg.GenerationSize,
		RestartStagnation: cfg.RestartStagnation,
		Descending:        true,
	})
	if err != nil {
		return nil, err
	}

	rng := rand.New(rand.NewSource(int64(cfg.Seed)))
	seen := make(map[string]bool)
	evaluated, genPos := 0, 0
	seedIdx := 0

	evaluateOne := func(c Choice, key string) error {
		seen[key] = true
		got, err := measureTrial(ctx, eval, c, search)
		if err != nil {
			return fmt.Errorf("search trial for %s: %w", key, err)
		}
		evaluated++
		genPos++
		if got.Passed {
			if _, err := pop.Record(egraphcore.MeasuredCandidate[Choice]{ID: key, Score: got.Score, Value: c}); err != nil {
				return err
			}
		}
		if genPos >= cfg.GenerationSize {
			pop.CloseGeneration(cfg.Budget - evaluated)
			genPos = 0
		}
		return nil
	}

	const maxProposalAttempts = 128
	for evaluated < cfg.Budget {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if seedIdx < len(seedPool) {
			c := seedPool[seedIdx]
			seedIdx++
			prep, key, ok, err := prepareEvolveChoice(baseline, c, hw, seen)
			if err != nil {
				return nil, err
			}
			if !ok {
				continue
			}
			if err := evaluateOne(prep, key); err != nil {
				return nil, err
			}
			continue
		}

		var (
			proposed Choice
			propKey  string
			found    bool
		)
		for attempt := 0; attempt < maxProposalAttempts; attempt++ {
			var cand Strategy
			// Force full-space resampling after repeated parent-neighborhood collisions
			// so a saturated local neighborhood does not terminate search early.
			if !pop.Parents() || pop.Resample() || attempt >= maxProposalAttempts/2 {
				cand = randomEvolveStrategy(baseline, rng)
			} else {
				parent, ok := pop.ParentFor(genPos)
				if !ok {
					cand = randomEvolveStrategy(baseline, rng)
				} else {
					limit := pop.MutationLimit(1)
					if limit > len(evolveGeneAlleles) {
						limit = len(evolveGeneAlleles)
					}
					count := limit
					if count > 1 {
						count = rng.Intn(count) + 1
					}
					var mutErr error
					cand, mutErr = mutateEvolveStrategy(parent.Value.Strategy, count, rng)
					if mutErr != nil {
						return nil, mutErr
					}
				}
			}
			c := Choice{Strategy: cand, Term: termForStrategy(cand)}
			prep, key, ok, err := prepareEvolveChoice(baseline, c, hw, seen)
			if err != nil {
				return nil, err
			}
			if ok {
				proposed, propKey, found = prep, key, true
				break
			}
		}
		if !found {
			break
		}
		if err := evaluateOne(proposed, propKey); err != nil {
			return nil, err
		}
	}
	if genPos > 0 {
		pop.CloseGeneration(0)
	}

	best, ok := pop.Best()
	if !ok {
		return nil, nil
	}
	got, err := measureTrial(ctx, eval, best.Value, confirmation)
	if err != nil {
		return nil, fmt.Errorf("confirmation trial for %s: %w", best.ID, err)
	}
	if !got.Passed {
		return nil, nil
	}
	return &Confirmed{
		Choice:       best.Value,
		Search:       Evaluation{Passed: true, Score: best.Score},
		Confirmation: got,
	}, nil
}

// prepareEvolveChoice enforces the same legality, lossless dense-bf16,
// Term consistency, and canonical metadata invariants as Measure.
func prepareEvolveChoice(baseline Strategy, c Choice, hw Hardware, seen map[string]bool) (Choice, string, bool, error) {
	key := c.Strategy.Key()
	c.Tol = c.Tol.Join(Required(baseline, c.Strategy)).Resolve(baseline.BatchInvariant && c.Strategy.BatchInvariant)
	if seen[key] || c.Strategy.Precision != "bf16" || c.Tol.Approx() != 0 || len(Check(c.Strategy, hw)) != 0 {
		return Choice{}, "", false, nil
	}
	if c.Term != nil {
		s, err := Flatten(c.Term)
		if err != nil {
			return Choice{}, "", false, fmt.Errorf("servestrategy: choice %s term disagrees with strategy: %w", key, err)
		}
		if s.Key() != key {
			return Choice{}, "", false, fmt.Errorf("servestrategy: choice %s term disagrees with strategy: term flattens to %s", key, s.Key())
		}
	}
	c.Gates = c.Tol.Gates()
	var err error
	c.Flags, err = c.Strategy.Flags()
	if err != nil {
		return Choice{}, "", false, err
	}
	c.diff = Diff(baseline, c.Strategy)
	return c, key, true, nil
}

// prefixGreenAllele pairs mutually exclusive prefix-cache and green-split
// settings so a single mutation can switch cleanly between modes without
// violating servesettings's prefix_cache + green_decode_sms refusal.
type prefixGreenAllele struct {
	prefix   string
	eviction string
	green    string
}

var (
	evolveSlots       = []int{1, 2, 4, 8, 12, 16, 24, 32}
	evolveBatchWait   = []float64{0, 1, 2, 5, 10, 20}
	evolveCoalesce    = []float64{0, 0.5, 1, 2, 5}
	evolveChunkRows   = []int{128, 256, 512, 1024, 2048}
	evolvePromptRows  = []int{64, 128, 256, 512}
	evolvePrefixGreen = []prefixGreenAllele{
		{prefix: "none", eviction: "lru", green: ""},
		{prefix: "block", eviction: "lru", green: ""},
		{prefix: "block", eviction: "branch-lru", green: ""},
		{prefix: "block", eviction: "predicted-return", green: ""},
		{prefix: "none", eviction: "lru", green: "8"},
		{prefix: "none", eviction: "lru", green: "16"},
		{prefix: "none", eviction: "lru", green: "24"},
		{prefix: "none", eviction: "lru", green: "32"},
	}

	// evolveGeneAlleles holds the allele counts for each lossless dense-bf16 gene.
	evolveGeneAlleles = []int{
		len(evolveSlots),
		len(evolveBatchWait),
		len(evolveCoalesce),
		len(evolveChunkRows),
		len(evolvePromptRows),
		len(evolvePrefixGreen),
	}
)

func encodeEvolveGenome(s Strategy) []int {
	g := []int{
		slices.Index(evolveSlots, s.Slots),
		slices.Index(evolveBatchWait, s.BatchWaitMS),
		slices.Index(evolveCoalesce, s.BurstCoalesceMS),
		slices.Index(evolveChunkRows, s.ChunkRows),
		slices.Index(evolvePromptRows, s.PromptRowsPerStep),
		slices.Index(evolvePrefixGreen, prefixGreenAllele{prefix: s.Prefix, eviction: s.Eviction, green: s.GreenDecodeSMs}),
	}
	return g
}

func decodeEvolveGenome(base Strategy, genome []int) Strategy {
	s := base
	if idx := genome[0]; idx >= 0 && idx < len(evolveSlots) {
		s.Slots = evolveSlots[idx]
	}
	if idx := genome[1]; idx >= 0 && idx < len(evolveBatchWait) {
		s.BatchWaitMS = evolveBatchWait[idx]
	}
	if idx := genome[2]; idx >= 0 && idx < len(evolveCoalesce) {
		s.BurstCoalesceMS = evolveCoalesce[idx]
	}
	if idx := genome[3]; idx >= 0 && idx < len(evolveChunkRows) {
		rows := evolveChunkRows[idx]
		s.ChunkRows = rows
		s.BurstPrefillTokens = max(512, rows)
		s.MaxAllocRows = max(512, (rows+31)/32*32)
	}
	if idx := genome[4]; idx >= 0 && idx < len(evolvePromptRows) {
		s.PromptRowsPerStep = evolvePromptRows[idx]
	}
	if idx := genome[5]; idx >= 0 && idx < len(evolvePrefixGreen) {
		pg := evolvePrefixGreen[idx]
		s.Prefix = pg.prefix
		s.Eviction = pg.eviction
		s.GreenDecodeSMs = pg.green
	}
	return s
}

func randomEvolveStrategy(baseline Strategy, rng *rand.Rand) Strategy {
	genome := make([]int, len(evolveGeneAlleles))
	for i, n := range evolveGeneAlleles {
		genome[i] = rng.Intn(n)
	}
	return decodeEvolveGenome(baseline, genome)
}

func mutateEvolveStrategy(parent Strategy, mutationCount int, rng *rand.Rand) (Strategy, error) {
	genome := encodeEvolveGenome(parent)
	genes := make([]egraphcore.DiscreteChoiceGene, 0, len(evolveGeneAlleles))
	for i, n := range evolveGeneAlleles {
		alleles := make([]int, 0, n)
		for a := 0; a < n; a++ {
			if a != genome[i] {
				alleles = append(alleles, a)
			}
		}
		if len(alleles) > 0 {
			genes = append(genes, egraphcore.DiscreteChoiceGene{Index: i, Alleles: alleles})
		}
	}
	mutated, err := egraphcore.MutateDiscreteChoice(genome, genes, mutationCount, rng)
	if err != nil {
		return Strategy{}, err
	}
	return decodeEvolveGenome(parent, mutated), nil
}

// termForStrategy builds a canonical Term for s if s is expressible
// over BaselineTerm's lossless dense-bf16 operators, or returns nil.
func termForStrategy(s Strategy) *Term {
	prefixArg := "none"
	if s.Prefix == "block" || s.Prefix == "paged" {
		prefixArg = s.Prefix + "/" + s.Eviction
	}
	greenArg := "off"
	if s.GreenDecodeSMs != "" {
		greenArg = s.GreenDecodeSMs
	}
	t := &Term{Op: "serve", Arg: "baseline"}
	for _, w := range [][2]string{
		{"batch", batchArg(s.Slots, s.BatchWaitMS, s.BurstCoalesceMS)},
		{"chunk", chunkArg(s.ChunkRows, s.PromptRowsPerStep)},
		{"prefix", prefixArg},
		{"green", greenArg},
	} {
		t = &Term{Op: w[0], Arg: w[1], Kid: t}
	}
	if flat, err := Flatten(t); err == nil && flat.Key() == s.Key() {
		return t
	}
	return nil
}
