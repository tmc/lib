// SPDX-License-Identifier: Apache-2.0

package semcache

import (
	"errors"
	"fmt"
	"math"
	"sync"
	"testing"
	"time"
)

// unitWithCosine returns a 2D float32 vector whose cosine similarity with
// [1, 0] is close to target (for target in (-1, 1)).
func unitWithCosine(target float64) []float32 {
	y := math.Sqrt(1 - target*target)
	return []float32{float32(target), float32(y)}
}

func TestNormalizeAndCosineSimilarity(t *testing.T) {
	t.Run("valid vectors", func(t *testing.T) {
		tests := []struct {
			name    string
			a, b    []float32
			want    float64
			wantTol float64
		}{
			{
				name:    "identical",
				a:       []float32{1, 2, 3},
				b:       []float32{1, 2, 3},
				want:    1.0,
				wantTol: 1e-12,
			},
			{
				name:    "positive scale invariant",
				a:       []float32{100, 200, 300},
				b:       []float32{0.01, 0.02, 0.03},
				want:    1.0,
				wantTol: 1e-12,
			},
			{
				name:    "opposite",
				a:       []float32{1, 0},
				b:       []float32{-1, 0},
				want:    -1.0,
				wantTol: 1e-12,
			},
			{
				name:    "orthogonal",
				a:       []float32{1, 0, 0},
				b:       []float32{0, 1, 0},
				want:    0.0,
				wantTol: 1e-12,
			},
			{
				// 49^2 + 9^2 + 3^2 + 3^2 = 2401 + 81 + 9 + 9 = 2500 = 50^2; 49/50 = 0.98 exact.
				name:    "exact 0.98",
				a:       []float32{1, 0, 0, 0},
				b:       []float32{49, 9, 3, 3},
				want:    0.98,
				wantTol: 0,
			},
			{
				name:    "near 0.992",
				a:       []float32{1, 0},
				b:       unitWithCosine(0.992),
				want:    0.992,
				wantTol: 1e-6,
			},
		}

		for _, tc := range tests {
			t.Run(tc.name, func(t *testing.T) {
				got, err := CosineSimilarity(tc.a, tc.b)
				if err != nil {
					t.Fatalf("CosineSimilarity unexpected error: %v", err)
				}
				if diff := math.Abs(got - tc.want); diff > tc.wantTol {
					t.Fatalf("CosineSimilarity = %.17g, want %.17g (diff %g > tol %g)", got, tc.want, diff, tc.wantTol)
				}
			})
		}
	})

	t.Run("normalize returns unit copy without mutating input", func(t *testing.T) {
		in := []float32{3, 4}
		u, err := Normalize(in)
		if err != nil {
			t.Fatalf("Normalize error: %v", err)
		}
		if in[0] != 3 || in[1] != 4 {
			t.Fatalf("Normalize mutated input: %v", in)
		}
		if math.Abs(l2Norm(u)-1.0) > 1e-6 {
			t.Fatalf("normalized L2 norm = %v, want 1.0", l2Norm(u))
		}
		if math.Abs(float64(u[0])-0.6) > 1e-6 || math.Abs(float64(u[1])-0.8) > 1e-6 {
			t.Fatalf("Normalize([3,4]) = %v, want [0.6 0.8]", u)
		}
	})

	t.Run("invalid vectors rejected without panic", func(t *testing.T) {
		nan32 := float32(math.NaN())
		posInf32 := float32(math.Inf(1))
		negInf32 := float32(math.Inf(-1))

		normErrs := []struct {
			name string
			v    []float32
			want error
		}{
			{"nil", nil, ErrEmptyVector},
			{"empty", []float32{}, ErrEmptyVector},
			{"zero norm", []float32{0, 0, 0}, ErrZeroNorm},
			{"nan", []float32{1, nan32}, ErrInvalidVector},
			{"pos inf", []float32{posInf32, 1}, ErrInvalidVector},
			{"neg inf", []float32{1, negInf32}, ErrInvalidVector},
		}
		for _, tc := range normErrs {
			t.Run("Normalize/"+tc.name, func(t *testing.T) {
				if _, err := Normalize(tc.v); !errors.Is(err, tc.want) {
					t.Fatalf("Normalize(%v) err = %v, want %v", tc.v, err, tc.want)
				}
			})
		}

		cosErrs := []struct {
			name string
			a, b []float32
			want error
		}{
			{"empty a", nil, []float32{1}, ErrEmptyVector},
			{"empty b", []float32{1}, []float32{}, ErrEmptyVector},
			{"dim mismatch", []float32{1, 0}, []float32{1, 0, 0}, ErrDimensionMismatch},
			{"zero a", []float32{0, 0}, []float32{1, 0}, ErrZeroNorm},
			{"zero b", []float32{1, 0}, []float32{0, 0}, ErrZeroNorm},
			{"nan in a", []float32{nan32, 1}, []float32{1, 0}, ErrInvalidVector},
			{"nan in b", []float32{1, 0}, []float32{1, nan32}, ErrInvalidVector},
			{"inf in a", []float32{posInf32, 1}, []float32{1, 0}, ErrInvalidVector},
			{"neg inf in b", []float32{1, 0}, []float32{negInf32, 1}, ErrInvalidVector},
		}
		for _, tc := range cosErrs {
			t.Run("CosineSimilarity/"+tc.name, func(t *testing.T) {
				if _, err := CosineSimilarity(tc.a, tc.b); !errors.Is(err, tc.want) {
					t.Fatalf("CosineSimilarity err = %v, want %v", err, tc.want)
				}
			})
		}
	})
}

func TestNewCacheValidation(t *testing.T) {
	c, err := NewCache(Config{MaxEntries: 8})
	if err != nil {
		t.Fatalf("NewCache default threshold error: %v", err)
	}
	if c.Threshold() != DefaultThreshold {
		t.Fatalf("default threshold = %v, want %v", c.Threshold(), DefaultThreshold)
	}

	invalid := []struct {
		name string
		cfg  Config
	}{
		{"zero max entries", Config{MaxEntries: 0}},
		{"negative max entries", Config{MaxEntries: -3}},
		{"negative threshold", Config{Threshold: -0.5, MaxEntries: 4}},
		{"threshold one", Config{Threshold: 1.0, MaxEntries: 4}},
		{"threshold above one", Config{Threshold: 1.1, MaxEntries: 4}},
		{"threshold nan", Config{Threshold: math.NaN(), MaxEntries: 4}},
		{"threshold inf", Config{Threshold: math.Inf(1), MaxEntries: 4}},
		{"negative ttl", Config{MaxEntries: 4, TTL: -time.Second}},
	}
	for _, tc := range invalid {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := NewCache(tc.cfg); err == nil {
				t.Fatalf("NewCache(%+v) succeeded, want error", tc.cfg)
			}
		})
	}
}

func TestCacheLookupHighestSimilarityAndDefensiveCopy(t *testing.T) {
	c, err := NewCache(Config{MaxEntries: 16})
	if err != nil {
		t.Fatal(err)
	}
	scope := Scope{Model: "gpt-4o", SystemHash: "sys-1"}

	if err := c.Store(scope, "p-985", unitWithCosine(0.985), []byte(`{"v":"985"}`), "application/json"); err != nil {
		t.Fatal(err)
	}
	if err := c.Store(scope, "p-996", unitWithCosine(0.996), []byte(`{"v":"996"}`), "application/json"); err != nil {
		t.Fatal(err)
	}
	if err := c.Store(scope, "p-990", unitWithCosine(0.990), []byte(`{"v":"990"}`), "application/json"); err != nil {
		t.Fatal(err)
	}

	entry, sim, hit, err := c.Lookup(scope, []float32{1, 0})
	if err != nil {
		t.Fatalf("Lookup error: %v", err)
	}
	if !hit {
		t.Fatal("expected hit, got miss")
	}
	if string(entry.Response) != `{"v":"996"}` {
		t.Fatalf("got response %q, want highest-similarity entry 996", entry.Response)
	}
	if math.Abs(sim-0.996) > 1e-4 {
		t.Fatalf("sim = %v, want ~0.996", sim)
	}
	if entry.Hits != 1 {
		t.Fatalf("entry.Hits = %d, want 1", entry.Hits)
	}

	// Mutating returned response must not corrupt cached data.
	entry.Response[0] = 'X'
	again, _, hit, err := c.Lookup(scope, []float32{1, 0})
	if err != nil || !hit {
		t.Fatalf("second lookup failed: hit=%v err=%v", hit, err)
	}
	if string(again.Response) != `{"v":"996"}` {
		t.Fatalf("cache was corrupted by caller mutation: %q", again.Response)
	}
	if again.Hits != 2 {
		t.Fatalf("again.Hits = %d, want 2", again.Hits)
	}
}

func TestCacheLRUEviction(t *testing.T) {
	c, err := NewCache(Config{MaxEntries: 2})
	if err != nil {
		t.Fatal(err)
	}
	scope := Scope{Model: "m1"}

	vecA := []float32{1, 0, 0}
	vecB := []float32{0, 1, 0}
	vecC := []float32{0, 0, 1}

	if err := c.Store(scope, "A", vecA, []byte(`"A"`), "application/json"); err != nil {
		t.Fatal(err)
	}
	if err := c.Store(scope, "B", vecB, []byte(`"B"`), "application/json"); err != nil {
		t.Fatal(err)
	}

	// Touch A so B becomes least-recently-used.
	if _, _, hit, err := c.Lookup(scope, vecA); err != nil || !hit {
		t.Fatalf("expected hit for A: hit=%v err=%v", hit, err)
	}

	// Storing C must evict B, not A.
	if err := c.Store(scope, "C", vecC, []byte(`"C"`), "application/json"); err != nil {
		t.Fatal(err)
	}

	if c.Len() != 2 {
		t.Fatalf("Len() = %d, want 2", c.Len())
	}
	if got := c.Stats().Evictions; got != 1 {
		t.Fatalf("Evictions = %d, want 1", got)
	}
	if _, _, hit, err := c.Lookup(scope, vecB); err != nil || hit {
		t.Fatalf("expected B to be evicted, got hit=%v err=%v", hit, err)
	}
	if e, _, hit, err := c.Lookup(scope, vecA); err != nil || !hit || string(e.Response) != `"A"` {
		t.Fatalf("expected A to remain cached: hit=%v resp=%q err=%v", hit, e.Response, err)
	}
	if e, _, hit, err := c.Lookup(scope, vecC); err != nil || !hit || string(e.Response) != `"C"` {
		t.Fatalf("expected C to remain cached: hit=%v resp=%q err=%v", hit, e.Response, err)
	}
}

func TestCacheTTLLazyAndSweepExpiration(t *testing.T) {
	now := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	c, err := NewCache(Config{
		MaxEntries: 4,
		TTL:        5 * time.Minute,
		Now:        func() time.Time { return now },
	})
	if err != nil {
		t.Fatal(err)
	}
	scope := Scope{Model: "m1"}

	vecA := []float32{1, 0, 0}
	vecB := []float32{0, 1, 0}

	if err := c.Store(scope, "A", vecA, []byte(`"A"`), "application/json"); err != nil {
		t.Fatal(err)
	}

	// Still valid right before TTL.
	now = now.Add(5*time.Minute - time.Nanosecond)
	if _, _, hit, err := c.Lookup(scope, vecA); err != nil || !hit {
		t.Fatalf("expected hit just before TTL: hit=%v err=%v", hit, err)
	}

	// At exactly TTL, lazy expiration on Lookup removes A.
	now = now.Add(time.Nanosecond)
	if _, _, hit, err := c.Lookup(scope, vecA); err != nil || hit {
		t.Fatalf("expected miss at TTL: hit=%v err=%v", hit, err)
	}
	if c.Len() != 0 {
		t.Fatalf("Len() after lazy expiration = %d, want 0", c.Len())
	}
	if got := c.Stats().Expirations; got != 1 {
		t.Fatalf("Expirations = %d, want 1", got)
	}

	// Explicit Sweep removes only expired entries.
	if err := c.Store(scope, "A2", vecA, []byte(`"A2"`), "application/json"); err != nil {
		t.Fatal(err)
	}
	now = now.Add(3 * time.Minute)
	if err := c.Store(scope, "B", vecB, []byte(`"B"`), "application/json"); err != nil {
		t.Fatal(err)
	}
	now = now.Add(2 * time.Minute) // A2 is at 5m (expired), B is at 2m (alive)

	if swept := c.Sweep(); swept != 1 {
		t.Fatalf("Sweep() = %d, want 1", swept)
	}
	if c.Len() != 1 {
		t.Fatalf("Len() after Sweep = %d, want 1", c.Len())
	}
	if _, _, hit, err := c.Lookup(scope, vecB); err != nil || !hit {
		t.Fatalf("expected B alive after partial sweep: hit=%v err=%v", hit, err)
	}

	// Store at capacity sweeps expired entries before evicting live entries.
	cSmall, err := NewCache(Config{
		MaxEntries: 1,
		TTL:        time.Minute,
		Now:        func() time.Time { return now },
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := cSmall.Store(scope, "old", vecA, []byte(`"old"`), "application/json"); err != nil {
		t.Fatal(err)
	}
	now = now.Add(time.Minute)
	if err := cSmall.Store(scope, "new", vecB, []byte(`"new"`), "application/json"); err != nil {
		t.Fatal(err)
	}
	stats := cSmall.Stats()
	if stats.Expirations != 1 || stats.Evictions != 0 {
		t.Fatalf("expected expiration without eviction: expirations=%d evictions=%d", stats.Expirations, stats.Evictions)
	}
}

func TestStrictThresholdBoundaryAndPlantedMutants(t *testing.T) {
	// checkDefaultBoundary verifies strict > 0.98 behavior:
	// 0.9800 and 0.9799 must miss; 0.9801 must hit.
	t.Run("default 0.98 boundary", func(t *testing.T) {
		c, err := NewCache(Config{MaxEntries: 16})
		if err != nil {
			t.Fatal(err)
		}
		scope := Scope{Model: "gpt-4o"}
		base4 := []float32{1, 0, 0, 0}
		if err := c.Store(scope, "base", base4, []byte(`"ok"`), "application/json"); err != nil {
			t.Fatal(err)
		}

		// Exact 0.9800: 49/50 = 0.98 (49^2 + 9^2 + 3^2 + 3^2 = 50^2).
		exact098 := []float32{49, 9, 3, 3}
		exactSim, err := CosineSimilarity(base4, exact098)
		if err != nil || exactSim != 0.98 {
			t.Fatalf("exact098 CosineSimilarity = %.17g (err=%v), want exact 0.98", exactSim, err)
		}
		if _, sim, hit, err := c.Lookup(scope, exact098); err != nil || hit {
			t.Fatalf("cosine 0.9800 must MISS under strict >0.98, got hit=%v sim=%.10f err=%v", hit, sim, err)
		}

		// 0.9799 must MISS.
		below := []float32{0.9799, float32(math.Sqrt(1 - 0.9799*0.9799)), 0, 0}
		if _, sim, hit, err := c.Lookup(scope, below); err != nil || hit {
			t.Fatalf("cosine 0.9799 must MISS, got hit=%v sim=%.10f err=%v", hit, sim, err)
		}

		// 0.9801 must HIT.
		above := []float32{0.9801, float32(math.Sqrt(1 - 0.9801*0.9801)), 0, 0}
		if _, sim, hit, err := c.Lookup(scope, above); err != nil || !hit {
			t.Fatalf("cosine 0.9801 must HIT, got hit=%v sim=%.10f err=%v", hit, sim, err)
		}
	})

	// Bit-exact boundary probe: 251^2 + 50^2 + 5^2 + 3^2 + 1^2 = 256^2 = 65536.
	// Every component is an exact dyadic float32, so pre-normalized dot product
	// equals Threshold = 251.0/256.0 (0.98046875) bit-for-bit.
	checkStrictComparator := func(policy lookupPolicy) error {
		const exactThresh = 251.0 / 256.0
		c, err := NewCache(Config{Threshold: exactThresh, MaxEntries: 8})
		if err != nil {
			return err
		}
		scope := Scope{Model: "gpt-4o"}
		base := []float32{1, 0, 0, 0, 0}
		if err := c.Store(scope, "base", base, []byte(`"ok"`), "application/json"); err != nil {
			return err
		}
		boundary := []float32{251.0 / 256.0, 50.0 / 256.0, 5.0 / 256.0, 3.0 / 256.0, 1.0 / 256.0}
		if sim, err := CosineSimilarity(base, boundary); err != nil || sim != exactThresh {
			return fmt.Errorf("expected exact cosine %v, got %v (err=%v)", exactThresh, sim, err)
		}
		if _, sim, hit, err := c.lookupWithPolicy(scope, boundary, policy); err != nil {
			return err
		} else if hit {
			return fmt.Errorf("strict boundary violated: sim=%.17g hit at threshold=%.17g", sim, exactThresh)
		}
		return nil
	}

	t.Run("mutant: inclusive >= comparator fails boundary test", func(t *testing.T) {
		if err := checkStrictComparator(lookupPolicy{}); err != nil {
			t.Fatalf("production strict > comparator failed boundary check: %v", err)
		}
		if err := checkStrictComparator(lookupPolicy{inclusive: true}); err == nil {
			t.Fatal("planted mutant (>= comparator) was NOT caught by strict boundary test")
		} else {
			t.Logf("caught planted >= mutant: %v", err)
		}
	})

	// Dropped-normalization check: true cosine of [0.5, 0.5] vs [2, 0] is
	// 1/sqrt(2) ≈ 0.7071 (< 0.98), but raw dot against unit stored vector is
	// 2 * 0.7071 ≈ 1.4142 (> 0.98).
	checkNormalizedScoring := func(policy lookupPolicy) error {
		c, err := NewCache(Config{MaxEntries: 8})
		if err != nil {
			return err
		}
		scope := Scope{Model: "gpt-4o"}
		if err := c.Store(scope, "base", []float32{0.5, 0.5}, []byte(`"ok"`), "application/json"); err != nil {
			return err
		}
		if _, sim, hit, err := c.lookupWithPolicy(scope, []float32{2.0, 0.0}, policy); err != nil {
			return err
		} else if hit {
			return fmt.Errorf("unnormalized scoring false hit: sim=%.6f for true cosine 0.7071", sim)
		}
		return nil
	}

	t.Run("mutant: dropped normalization fails scoring test", func(t *testing.T) {
		if err := checkNormalizedScoring(lookupPolicy{}); err != nil {
			t.Fatalf("production normalized scoring failed: %v", err)
		}
		if err := checkNormalizedScoring(lookupPolicy{rawDot: true}); err == nil {
			t.Fatal("planted mutant (rawDot) was NOT caught by normalization test")
		} else {
			t.Logf("caught planted rawDot mutant: %v", err)
		}
	})

	// Cross-scope isolation check: identical vector must miss across models and
	// across system prompt hashes.
	checkScopeIsolation := func(policy lookupPolicy) error {
		c, err := NewCache(Config{MaxEntries: 8})
		if err != nil {
			return err
		}
		vec := []float32{1, 0, 0}
		s1 := Scope{Model: "gpt-4o", SystemHash: "sys-a"}
		if err := c.Store(s1, "hello", vec, []byte(`"from-s1"`), "application/json"); err != nil {
			return err
		}
		diffModel := Scope{Model: "gpt-4o-mini", SystemHash: "sys-a"}
		if _, sim, hit, err := c.lookupWithPolicy(diffModel, vec, policy); err != nil {
			return err
		} else if hit {
			return fmt.Errorf("cross-model leak: hit with sim=%.6f", sim)
		}
		diffSys := Scope{Model: "gpt-4o", SystemHash: "sys-b"}
		if _, sim, hit, err := c.lookupWithPolicy(diffSys, vec, policy); err != nil {
			return err
		} else if hit {
			return fmt.Errorf("cross-system-prompt leak: hit with sim=%.6f", sim)
		}
		return nil
	}

	t.Run("mutant: ignored Scope fails isolation test", func(t *testing.T) {
		if err := checkScopeIsolation(lookupPolicy{}); err != nil {
			t.Fatalf("production scope isolation failed: %v", err)
		}
		if err := checkScopeIsolation(lookupPolicy{ignoreScope: true}); err == nil {
			t.Fatal("planted mutant (ignoreScope) was NOT caught by scope isolation test")
		} else {
			t.Logf("caught planted ignoreScope mutant: %v", err)
		}
	})
}

func TestCacheInvalidVectorsNeverPoisonCache(t *testing.T) {
	c, err := NewCache(Config{MaxEntries: 8})
	if err != nil {
		t.Fatal(err)
	}
	scope := Scope{Model: "gpt-4o"}
	good := []float32{1, 0, 0, 0}
	if err := c.Store(scope, "good", good, []byte(`"good"`), "application/json"); err != nil {
		t.Fatal(err)
	}

	nan32 := float32(math.NaN())
	inf32 := float32(math.Inf(1))
	badVectors := []struct {
		name string
		vec  []float32
		want error
	}{
		{"empty", nil, ErrEmptyVector},
		{"zero", []float32{0, 0, 0, 0}, ErrZeroNorm},
		{"nan", []float32{1, nan32, 0, 0}, ErrInvalidVector},
		{"inf", []float32{1, inf32, 0, 0}, ErrInvalidVector},
		{"dim mismatch", []float32{1, 0, 0}, ErrDimensionMismatch},
	}

	for _, tc := range badVectors {
		t.Run(tc.name, func(t *testing.T) {
			if err := c.Store(scope, "bad", tc.vec, []byte(`"bad"`), "application/json"); !errors.Is(err, tc.want) {
				t.Fatalf("Store(%s) err = %v, want %v", tc.name, err, tc.want)
			}
			if _, _, hit, err := c.Lookup(scope, tc.vec); !errors.Is(err, tc.want) || hit {
				t.Fatalf("Lookup(%s) hit=%v err=%v, want hit=false err=%v", tc.name, hit, err, tc.want)
			}
		})
	}

	if c.Len() != 1 {
		t.Fatalf("Len() = %d after invalid ops, want 1", c.Len())
	}
	stats := c.Stats()
	if stats.Stores != 1 || stats.Lookups != 0 || stats.Hits != 0 || stats.Misses != 0 {
		t.Fatalf("invalid ops polluted stats: %+v", stats)
	}
	if e, _, hit, err := c.Lookup(scope, good); err != nil || !hit || string(e.Response) != `"good"` {
		t.Fatalf("valid entry lost after bad ops: hit=%v resp=%q err=%v", hit, e.Response, err)
	}
}

func TestCacheConcurrentRace(t *testing.T) {
	var mu sync.Mutex
	now := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	nowFn := func() time.Time {
		mu.Lock()
		defer mu.Unlock()
		return now
	}
	advance := func(d time.Duration) {
		mu.Lock()
		now = now.Add(d)
		mu.Unlock()
	}

	c, err := NewCache(Config{
		MaxEntries: 32,
		TTL:        50 * time.Millisecond,
		Now:        nowFn,
	})
	if err != nil {
		t.Fatal(err)
	}

	const workers = 16
	const iters = 150
	var wg sync.WaitGroup
	wg.Add(workers)
	for g := range workers {
		go func(id int) {
			defer wg.Done()
			scope := Scope{Model: fmt.Sprintf("m-%d", id%3), SystemHash: fmt.Sprintf("s-%d", id%2)}
			for i := range iters {
				angle := float64((id*17+i)%64) * 0.05
				vec := []float32{float32(math.Cos(angle)), float32(math.Sin(angle)), 0.1, 0.2}
				switch i % 5 {
				case 0:
					if err := c.Store(scope, fmt.Sprintf("p-%d-%d", id, i), vec, []byte(`{"ok":true}`), "application/json"); err != nil {
						t.Errorf("Store error: %v", err)
					}
				case 1, 2:
					if _, _, _, err := c.Lookup(scope, vec); err != nil {
						t.Errorf("Lookup error: %v", err)
					}
				case 3:
					c.Sweep()
					_ = c.Stats()
					_ = c.Len()
				case 4:
					advance(time.Millisecond)
				}
			}
		}(g)
	}
	wg.Wait()

	stats := c.Stats()
	if stats.Lookups != stats.Hits+stats.Misses {
		t.Fatalf("invariant broken: Lookups(%d) != Hits(%d) + Misses(%d)", stats.Lookups, stats.Hits, stats.Misses)
	}
	if c.Len() > 32 {
		t.Fatalf("Len() = %d exceeds MaxEntries 32", c.Len())
	}
}

func BenchmarkCacheLookup(b *testing.B) {
	const (
		numEntries = 1000
		dim        = 128
	)
	c, err := NewCache(Config{MaxEntries: numEntries})
	if err != nil {
		b.Fatal(err)
	}
	scope := Scope{Model: "gpt-4o", SystemHash: "bench"}

	for i := range numEntries {
		vec := make([]float32, dim)
		// Spread entries across distinct directions so only the last matches.
		vec[i%dim] = 1.0
		vec[(i+1)%dim] = float32(i+1) * 0.001
		if err := c.Store(scope, fmt.Sprintf("prompt-%d", i), vec, []byte(`{"choices":[{"message":{"content":"ok"}}]}`), "application/json"); err != nil {
			b.Fatal(err)
		}
	}

	query := make([]float32, dim)
	query[(numEntries-1)%dim] = 1.0
	query[numEntries%dim] = float32(numEntries) * 0.001

	b.ResetTimer()
	for range b.N {
		_, _, hit, err := c.Lookup(scope, query)
		if err != nil || !hit {
			b.Fatalf("Lookup hit=%v err=%v, want hit", hit, err)
		}
	}
}
