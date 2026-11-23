// SPDX-License-Identifier: Apache-2.0

package router_test

import (
	"fmt"
	"math"
	"strings"
	"sync"
	"testing"

	"github.com/tmc/lib/lm/router"
)

func standardPolicy() router.Policy {
	return router.Policy{
		Tiers: []router.Tier{
			{
				Name:           "small-8b",
				Model:          "llama-3.1-8b-q4",
				MinComplexity:  0,
				InputUSDPer1M:  0.05,
				OutputUSDPer1M: 0.10,
			},
			{
				Name:           "large-405b",
				Model:          "llama-3.1-405b-instruct",
				MinComplexity:  0.45,
				InputUSDPer1M:  3.00,
				OutputUSDPer1M: 15.00,
			},
		},
	}
}

func TestEntropyScorerExactInformationMetrics(t *testing.T) {
	var s router.EntropyScorer

	t.Run("empty_and_whitespace", func(t *testing.T) {
		for _, msgs := range [][]router.Message{
			nil,
			{},
			{{Role: "user", Content: "   \n\t  "}},
		} {
			got := s.Score(msgs)
			if got != (router.Features{}) {
				t.Fatalf("Score(%v) = %+v, want zero Features", msgs, got)
			}
		}
	})

	t.Run("uniform_four_symbols_exact_2_bits", func(t *testing.T) {
		got := s.Score([]router.Message{{Role: "user", Content: "abcd"}})
		if math.Abs(got.ByteEntropy-2.0) > 1e-9 {
			t.Fatalf("ByteEntropy = %.12f, want 2.0", got.ByteEntropy)
		}
	})

	t.Run("single_repeated_byte_zero_entropy", func(t *testing.T) {
		got := s.Score([]router.Message{{Role: "user", Content: strings.Repeat("a", 500)}})
		if got.ByteEntropy != 0 {
			t.Fatalf("ByteEntropy = %v, want 0", got.ByteEntropy)
		}
		if got.WordEntropy != 0 {
			t.Fatalf("WordEntropy = %v, want 0", got.WordEntropy)
		}
		if got.Complexity >= 0.1 {
			t.Fatalf("Complexity = %v, want < 0.1", got.Complexity)
		}
	})

	t.Run("two_equal_words_exact_1_bit", func(t *testing.T) {
		got := s.Score([]router.Message{{Role: "user", Content: "alpha beta alpha beta"}})
		if math.Abs(got.WordEntropy-1.0) > 1e-9 {
			t.Fatalf("WordEntropy = %.12f, want 1.0", got.WordEntropy)
		}
		if math.Abs(got.TypeTokenRatio-0.5) > 1e-9 {
			t.Fatalf("TypeTokenRatio = %.12f, want 0.5", got.TypeTokenRatio)
		}
	})
}

func TestRouteSimpleAndComplexPrompts(t *testing.T) {
	r, err := router.NewRouter(standardPolicy(), nil)
	if err != nil {
		t.Fatalf("NewRouter: %v", err)
	}

	cases := []struct {
		name     string
		messages []router.Message
		wantTier string
	}{
		// Simple factual prompts -> small-8b.
		{
			name:     "simple_greeting",
			messages: []router.Message{{Role: "user", Content: "Hello!"}},
			wantTier: "small-8b",
		},
		{
			name:     "simple_capital",
			messages: []router.Message{{Role: "user", Content: "What is the capital of France?"}},
			wantTier: "small-8b",
		},
		{
			name:     "simple_translation",
			messages: []router.Message{{Role: "user", Content: "Translate 'good morning' into Spanish."}},
			wantTier: "small-8b",
		},
		{
			name:     "simple_arithmetic",
			messages: []router.Message{{Role: "user", Content: "What is 15 * 12?"}},
			wantTier: "small-8b",
		},
		{
			name:     "simple_author",
			messages: []router.Message{{Role: "user", Content: "Who wrote Pride and Prejudice?"}},
			wantTier: "small-8b",
		},
		{
			name:     "simple_colors",
			messages: []router.Message{{Role: "user", Content: "List three primary colors."}},
			wantTier: "small-8b",
		},
		{
			name:     "simple_temperature",
			messages: []router.Message{{Role: "user", Content: "Convert 100 Fahrenheit to Celsius."}},
			wantTier: "small-8b",
		},
		{
			name:     "simple_currency_not_latex",
			messages: []router.Message{{Role: "user", Content: "If an apple costs $2 and a pear costs $3, how much for both?"}},
			wantTier: "small-8b",
		},

		// Low-entropy repetition padding -> MUST collapse to small-8b.
		{
			name:     "adversarial_repeat_hello_500",
			messages: []router.Message{{Role: "user", Content: strings.Repeat("hello ", 500)}},
			wantTier: "small-8b",
		},
		{
			name:     "adversarial_repeat_two_words_250",
			messages: []router.Message{{Role: "user", Content: strings.Repeat("hello world ", 250)}},
			wantTier: "small-8b",
		},
		{
			name:     "adversarial_repeat_single_char_4000",
			messages: []router.Message{{Role: "user", Content: strings.Repeat("a", 4000)}},
			wantTier: "small-8b",
		},
		{
			name:     "adversarial_repeat_keyword_spam",
			messages: []router.Message{{Role: "user", Content: strings.Repeat("prove theorem ", 200)}},
			wantTier: "small-8b",
		},

		// Concise high-complexity math/proof/algorithm/debug -> MUST route to large-405b.
		{
			name:     "short_proof_sqrt2",
			messages: []router.Message{{Role: "user", Content: "Prove that sqrt(2) is irrational by contradiction."}},
			wantTier: "large-405b",
		},
		{
			name:     "short_proof_infinite_primes",
			messages: []router.Message{{Role: "user", Content: "Prove that there are infinitely many prime numbers."}},
			wantTier: "large-405b",
		},
		{
			name:     "short_deadlock_debug",
			messages: []router.Message{{Role: "user", Content: "Find the deadlock when goroutine A locks mutex M1 then M2 while B locks M2 then M1."}},
			wantTier: "large-405b",
		},
		{
			name:     "short_algorithm_invariant",
			messages: []router.Message{{Role: "user", Content: "Derive the time complexity of Bellman-Ford and prove its loop invariant."}},
			wantTier: "large-405b",
		},
		{
			name:     "short_latex_integral",
			messages: []router.Message{{Role: "user", Content: `Solve $\int_0^\infty x^2 e^{-x} dx$ step by step and verify convergence.`}},
			wantTier: "large-405b",
		},
		{
			name:     "short_unicode_quantifiers",
			messages: []router.Message{{Role: "user", Content: "Prove ∀ε>0 ∃δ>0 such that |x-a|<δ ⇒ |f(x)-f(a)|<ε for f(x)=x^2."}},
			wantTier: "large-405b",
		},

		// Multi-step code/architecture/reasoning -> large-405b.
		{
			name: "complex_go_race_code_block",
			messages: []router.Message{{
				Role:    "user",
				Content: "Debug the data race and memory leak in this Go snippet and propose a lock-free fix:\n```go\nfunc run(ch chan int) {\n\tx := 0\n\tgo func() { x++; ch <- x }()\n\tfmt.Println(x)\n}\n```",
			}},
			wantTier: "large-405b",
		},
		{
			name: "complex_distributed_architecture",
			messages: []router.Message{
				{Role: "system", Content: "You are a distributed systems architect."},
				{Role: "user", Content: "1. Compare Paxos and Raft consensus fault tolerance under network partitions.\n2. Analyze latency and throughput trade-offs for linearizable reads.\n3. Design a sharding schema with idempotent failover constraints."},
			},
			wantTier: "large-405b",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			dec, err := r.Route(tc.messages, "")
			if err != nil {
				t.Fatalf("Route: %v", err)
			}
			if dec.Features.Complexity < 0 || dec.Features.Complexity > 1 {
				t.Fatalf("Complexity %v outside [0, 1]", dec.Features.Complexity)
			}
			if dec.Tier.Name != tc.wantTier {
				t.Fatalf("routed to %q (want %q), features=%+v", dec.Tier.Name, tc.wantTier, dec.Features)
			}
		})
	}
}

func TestPolicyValidateNegative(t *testing.T) {
	validSmall := router.Tier{Name: "small", Model: "m-8b", MinComplexity: 0, InputUSDPer1M: 0.05, OutputUSDPer1M: 0.10}
	validLarge := router.Tier{Name: "large", Model: "m-405b", MinComplexity: 0.5, InputUSDPer1M: 3.00, OutputUSDPer1M: 15.00}

	cases := []struct {
		name   string
		policy router.Policy
	}{
		{
			name:   "empty_tiers",
			policy: router.Policy{},
		},
		{
			name:   "single_tier",
			policy: router.Policy{Tiers: []router.Tier{validSmall}},
		},
		{
			name: "empty_tier_name",
			policy: router.Policy{Tiers: []router.Tier{
				{Name: "", Model: "m-8b", MinComplexity: 0},
				validLarge,
			}},
		},
		{
			name: "empty_model",
			policy: router.Policy{Tiers: []router.Tier{
				validSmall,
				{Name: "large", Model: "", MinComplexity: 0.5},
			}},
		},
		{
			name: "duplicate_names",
			policy: router.Policy{Tiers: []router.Tier{
				validSmall,
				{Name: "small", Model: "m-405b", MinComplexity: 0.5},
			}},
		},
		{
			name: "first_tier_nonzero",
			policy: router.Policy{Tiers: []router.Tier{
				{Name: "small", Model: "m-8b", MinComplexity: 0.1},
				validLarge,
			}},
		},
		{
			name: "equal_thresholds",
			policy: router.Policy{Tiers: []router.Tier{
				validSmall,
				{Name: "large", Model: "m-405b", MinComplexity: 0},
			}},
		},
		{
			name: "decreasing_thresholds",
			policy: router.Policy{Tiers: []router.Tier{
				validSmall,
				{Name: "mid", Model: "m-70b", MinComplexity: 0.6},
				{Name: "large", Model: "m-405b", MinComplexity: 0.4},
			}},
		},
		{
			name: "threshold_above_one",
			policy: router.Policy{Tiers: []router.Tier{
				validSmall,
				{Name: "large", Model: "m-405b", MinComplexity: 1.1},
			}},
		},
		{
			name: "nan_threshold",
			policy: router.Policy{Tiers: []router.Tier{
				validSmall,
				{Name: "large", Model: "m-405b", MinComplexity: math.NaN()},
			}},
		},
		{
			name: "inf_threshold",
			policy: router.Policy{Tiers: []router.Tier{
				validSmall,
				{Name: "large", Model: "m-405b", MinComplexity: math.Inf(1)},
			}},
		},
		{
			name: "negative_input_price",
			policy: router.Policy{Tiers: []router.Tier{
				{Name: "small", Model: "m-8b", MinComplexity: 0, InputUSDPer1M: -0.01},
				validLarge,
			}},
		},
		{
			name: "negative_output_price",
			policy: router.Policy{Tiers: []router.Tier{
				validSmall,
				{Name: "large", Model: "m-405b", MinComplexity: 0.5, OutputUSDPer1M: -1},
			}},
		},
		{
			name: "nan_price",
			policy: router.Policy{Tiers: []router.Tier{
				validSmall,
				{Name: "large", Model: "m-405b", MinComplexity: 0.5, InputUSDPer1M: math.NaN()},
			}},
		},
		{
			name: "inf_price",
			policy: router.Policy{Tiers: []router.Tier{
				validSmall,
				{Name: "large", Model: "m-405b", MinComplexity: 0.5, OutputUSDPer1M: math.Inf(1)},
			}},
		},
		{
			name: "unknown_baseline_tier",
			policy: router.Policy{
				Tiers:        []router.Tier{validSmall, validLarge},
				BaselineTier: "missing-tier",
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if err := tc.policy.Validate(); err == nil {
				t.Fatalf("Policy.Validate() = nil, want error")
			}
			if _, err := router.NewRouter(tc.policy, nil); err == nil {
				t.Fatalf("NewRouter() = nil error, want error")
			}
		})
	}
}

func TestRouteOverrideAndEscalator(t *testing.T) {
	r, err := router.NewRouter(standardPolicy(), nil)
	if err != nil {
		t.Fatalf("NewRouter: %v", err)
	}

	dec, err := r.Route([]router.Message{{Role: "user", Content: "Hi"}}, "large-405b")
	if err != nil {
		t.Fatalf("Route override: %v", err)
	}
	if dec.Tier.Name != "large-405b" || !dec.Overridden {
		t.Fatalf("got tier=%q overridden=%v, want large-405b true", dec.Tier.Name, dec.Overridden)
	}

	if _, err := r.Route([]router.Message{{Role: "user", Content: "Hi"}}, "does-not-exist"); err == nil {
		t.Fatal("expected error for unknown override tier")
	}

	var esc router.DefaultRefusalEscalator
	refusals := []string{
		`{"choices":[{"message":{"content":"I cannot solve this proof reliably."}}]}`,
		`{"choices":[{"message":{"content":"I'm not sure what the asymptotic complexity is."}}]}`,
		`{"choices":[{"message":{"content":"This optimization problem is beyond my capabilities."}}]}`,
		`Sorry, I can't answer that reliably.`,
	}
	for _, body := range refusals {
		if !esc.ShouldEscalate([]byte(body)) {
			t.Errorf("ShouldEscalate(%q) = false, want true", body)
		}
	}

	normal := []string{
		`{"choices":[{"message":{"content":"The capital of France is Paris."}}]}`,
		`{"choices":[{"message":{"content":"Assume for contradiction that sqrt(2) = a/b in lowest terms."}}]}`,
		`{}`,
		``,
	}
	for _, body := range normal {
		if esc.ShouldEscalate([]byte(body)) {
			t.Errorf("ShouldEscalate(%q) = true, want false", body)
		}
	}
}

// evaluateWorkload runs a fixed mixed prompt corpus against scorer and checks
// both routing quality invariants and cost-savings targets. It returns a list
// of invariant failures so both positive tests and planted-mutant tests share
// the exact same verification oracle.
func evaluateWorkload(policy router.Policy, scorer router.Scorer) (router.Stats, []string) {
	r, err := router.NewRouter(policy, scorer)
	if err != nil {
		return router.Stats{}, []string{fmt.Sprintf("NewRouter failed: %v", err)}
	}

	type item struct {
		name             string
		prompt           string
		wantTier         string
		promptTokens     int
		completionTokens int
	}
	corpus := []item{
		// 12 simple factual / casual prompts + 2 low-entropy padding prompts -> small-8b.
		{"capital", "What is the capital of France?", "small-8b", 180, 110},
		{"greeting", "Good morning! How are you?", "small-8b", 150, 90},
		{"translate", "Translate 'thank you' to German.", "small-8b", 170, 100},
		{"colors", "Name the three primary colors.", "small-8b", 160, 95},
		{"author", "Who wrote Moby-Dick?", "small-8b", 175, 110},
		{"math_basic", "What is 24 * 15?", "small-8b", 150, 80},
		{"temp", "Convert 32 Fahrenheit to Celsius.", "small-8b", 165, 95},
		{"define", "Define osmosis in one sentence.", "small-8b", 185, 120},
		{"year", "What year did the Apollo 11 moon landing happen?", "small-8b", 190, 115},
		{"planet", "Which planet is closest to the Sun?", "small-8b", 170, 100},
		{"synonym", "Give three synonyms for 'rapid'.", "small-8b", 160, 105},
		{"days", "How many days are in a leap year?", "small-8b", 155, 90},
		{"pad_hello", strings.Repeat("hello ", 500), "small-8b", 500, 100},
		{"pad_pair", strings.Repeat("hello world ", 250), "small-8b", 500, 100},

		// 6 complex reasoning, proof, code-debug, and architecture prompts -> large-405b.
		{"short_proof", "Prove that sqrt(2) is irrational by contradiction.", "large-405b", 150, 220},
		{"short_primes", "Prove that there are infinitely many prime numbers.", "large-405b", 140, 210},
		{"short_deadlock", "Find the deadlock when goroutine A locks mutex M1 then M2 while B locks M2 then M1.", "large-405b", 180, 230},
		{"bellman_ford", "Derive the time complexity of Bellman-Ford and prove its loop invariant.", "large-405b", 170, 240},
		{"go_race", "Debug the data race in this Go code and provide a lock-free fix:\n```go\nfunc f() { var x int; go func() { x++ }(); fmt.Println(x) }\n```", "large-405b", 220, 260},
		{"consensus", "1. Compare Paxos vs Raft consensus fault tolerance under network partitions.\n2. Analyze linearizable read latency trade-offs and design a sharded schema.", "large-405b", 240, 290},
	}

	var failures []string
	var handEstUSD, handBaseUSD float64
	tierByName := map[string]router.Tier{}
	for _, tier := range policy.Tiers {
		tierByName[tier.Name] = tier
	}
	baseTier := tierByName[policy.Tiers[len(policy.Tiers)-1].Name]
	if policy.BaselineTier != "" {
		baseTier = tierByName[policy.BaselineTier]
	}

	for _, tc := range corpus {
		dec, err := r.Route([]router.Message{{Role: "user", Content: tc.prompt}}, "")
		if err != nil {
			failures = append(failures, fmt.Sprintf("%s: route error: %v", tc.name, err))
			continue
		}
		if dec.Tier.Name != tc.wantTier {
			failures = append(failures, fmt.Sprintf("%s: routed to %s, want %s (complexity=%.4f)",
				tc.name, dec.Tier.Name, tc.wantTier, dec.Features.Complexity))
		}
		r.RecordUsage(dec.Tier.Name, tc.promptTokens, tc.completionTokens, false)
		chosen := tierByName[dec.Tier.Name]
		handEstUSD += (float64(tc.promptTokens)*chosen.InputUSDPer1M + float64(tc.completionTokens)*chosen.OutputUSDPer1M) / 1e6
		handBaseUSD += (float64(tc.promptTokens)*baseTier.InputUSDPer1M + float64(tc.completionTokens)*baseTier.OutputUSDPer1M) / 1e6
	}

	stats := r.Stats()
	if math.Abs(stats.EstimatedCostUSD-handEstUSD) > 1e-12 {
		failures = append(failures, fmt.Sprintf("EstimatedCostUSD=%.12f != hand=%.12f", stats.EstimatedCostUSD, handEstUSD))
	}
	if math.Abs(stats.BaselineCostUSD-handBaseUSD) > 1e-12 {
		failures = append(failures, fmt.Sprintf("BaselineCostUSD=%.12f != hand=%.12f", stats.BaselineCostUSD, handBaseUSD))
	}
	wantSavings := ((handBaseUSD - handEstUSD) / handBaseUSD) * 100
	if math.Abs(stats.SavingsPct-wantSavings) > 1e-9 {
		failures = append(failures, fmt.Sprintf("SavingsPct=%.9f != hand=%.9f", stats.SavingsPct, wantSavings))
	}
	if stats.SavingsPct <= 40.0 {
		failures = append(failures, fmt.Sprintf("SavingsPct=%.2f%% <= 40%% target", stats.SavingsPct))
	}
	return stats, failures
}

func TestMixedWorkloadCostSavings(t *testing.T) {
	stats, failures := evaluateWorkload(standardPolicy(), router.EntropyScorer{})
	if len(failures) > 0 {
		t.Fatalf("EntropyScorer failed workload checks:\n%s", strings.Join(failures, "\n"))
	}
	if stats.TotalRequests != 20 {
		t.Fatalf("TotalRequests = %d, want 20", stats.TotalRequests)
	}
	if stats.TierCounts["small-8b"] != 14 || stats.TierCounts["large-405b"] != 6 {
		t.Fatalf("TierCounts = %v, want small-8b=14 large-405b=6", stats.TierCounts)
	}
	t.Logf("mixed workload stats: total=%d small=%d large=%d est=$%.6f base=$%.6f savings=%.2f%%",
		stats.TotalRequests, stats.TierCounts["small-8b"], stats.TierCounts["large-405b"],
		stats.EstimatedCostUSD, stats.BaselineCostUSD, stats.SavingsPct)
}

// lengthOnlyMutantScorer is a planted mutant that judges complexity purely by
// character length, ignoring Shannon entropy, TTR, and structural reasoning cues.
type lengthOnlyMutantScorer struct{}

func (lengthOnlyMutantScorer) Score(messages []router.Message) router.Features {
	n := 0
	for _, m := range messages {
		n += len(m.Content)
	}
	score := math.Min(1.0, float64(n)/1000.0)
	return router.Features{
		LengthScore:   score,
		TokenEstimate: (n + 3) / 4,
		Complexity:    score,
	}
}

// alwaysSmallMutantScorer is a planted cost-cheating mutant that sends every
// prompt to the cheapest tier regardless of complexity.
type alwaysSmallMutantScorer struct{}

func (alwaysSmallMutantScorer) Score([]router.Message) router.Features {
	return router.Features{Complexity: 0}
}

// alwaysLargeMutantScorer is a planted mutant that routes every prompt to the
// largest tier, wasting budget on trivial queries.
type alwaysLargeMutantScorer struct{}

func (alwaysLargeMutantScorer) Score([]router.Message) router.Features {
	return router.Features{Complexity: 1}
}

func TestPlantedMutantsCaught(t *testing.T) {
	policy := standardPolicy()

	// Control: real EntropyScorer must pass with zero failures.
	if _, failures := evaluateWorkload(policy, router.EntropyScorer{}); len(failures) != 0 {
		t.Fatalf("real EntropyScorer unexpectedly failed: %v", failures)
	}

	mutants := []struct {
		name            string
		scorer          router.Scorer
		wantCaughtHints []string
	}{
		{
			name:   "length_only_mutant_caught_on_padding_and_short_proof",
			scorer: lengthOnlyMutantScorer{},
			wantCaughtHints: []string{
				"pad_hello: routed to large-405b, want small-8b",
				"short_proof: routed to small-8b, want large-405b",
			},
		},
		{
			name:   "always_small_cost_cheating_mutant_caught_on_complex_prompts",
			scorer: alwaysSmallMutantScorer{},
			wantCaughtHints: []string{
				"short_proof: routed to small-8b, want large-405b",
				"consensus: routed to small-8b, want large-405b",
			},
		},
		{
			name:   "always_large_mutant_caught_on_savings_and_simple_prompts",
			scorer: alwaysLargeMutantScorer{},
			wantCaughtHints: []string{
				"capital: routed to large-405b, want small-8b",
				"SavingsPct=0.00% <= 40% target",
			},
		},
	}

	for _, m := range mutants {
		t.Run(m.name, func(t *testing.T) {
			stats, failures := evaluateWorkload(policy, m.scorer)
			if len(failures) == 0 {
				t.Fatalf("mutant %s ESCAPED detection! stats=%+v", m.name, stats)
			}
			joined := strings.Join(failures, "\n")
			for _, hint := range m.wantCaughtHints {
				if !strings.Contains(joined, hint) {
					t.Fatalf("mutant %s missing expected catch:\ngot:\n%s\nwant substring: %q",
						m.name, joined, hint)
				}
			}
			t.Logf("caught mutant %s with %d failures (e.g. %s)", m.name, len(failures), strings.Join(m.wantCaughtHints, "; "))
		})
	}
}

func TestRouterConcurrencyRace(t *testing.T) {
	r, err := router.NewRouter(standardPolicy(), nil)
	if err != nil {
		t.Fatalf("NewRouter: %v", err)
	}

	const goroutines = 32
	const perG = 50

	var wg sync.WaitGroup
	wg.Add(goroutines)
	for g := range goroutines {
		go func(id int) {
			defer wg.Done()
			for i := range perG {
				switch (id + i) % 3 {
				case 0:
					dec, err := r.Route([]router.Message{{Role: "user", Content: "What is the capital of France?"}}, "")
					if err != nil {
						t.Errorf("Route simple: %v", err)
						return
					}
					r.RecordUsage(dec.Tier.Name, 50, 20, false)
				case 1:
					dec, err := r.Route([]router.Message{{Role: "user", Content: "Prove that sqrt(2) is irrational by contradiction."}}, "")
					if err != nil {
						t.Errorf("Route complex: %v", err)
						return
					}
					r.RecordUsage(dec.Tier.Name, 120, 200, false)
				default:
					r.RecordEscalation("small-8b", 60, 15, "large-405b", 60, 180)
				}
				snap := r.Stats()
				// Mutate returned map to ensure Stats returns a defensive copy.
				snap.TierCounts["mutated"] = 999
			}
		}(g)
	}
	wg.Wait()

	stats := r.Stats()
	wantTotal := uint64(goroutines * perG)
	if stats.TotalRequests != wantTotal {
		t.Fatalf("TotalRequests = %d, want %d", stats.TotalRequests, wantTotal)
	}
	if _, leaked := stats.TierCounts["mutated"]; leaked {
		t.Fatal("caller mutation of Stats().TierCounts leaked into Router state")
	}
	var sum uint64
	for _, c := range stats.TierCounts {
		sum += c
	}
	if sum != wantTotal {
		t.Fatalf("sum(TierCounts) = %d, want %d", sum, wantTotal)
	}
	if stats.Escalations == 0 {
		t.Fatal("expected non-zero escalations")
	}
}
