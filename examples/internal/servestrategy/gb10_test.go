package servestrategy

import (
	"maps"
	"strings"
	"testing"
)

// The hand-chosen GB10 llama-serve settings, from github.com/tmc/ais at
// 61b6120: the cold-prefill baseline and the prefix-cache candidate.
const (
	aisBaselineFlags    = "-precision bf16 -max-seq-len 32768 -serve-slots 8"
	aisPrefixCacheFlags = "-precision bf16 -max-seq-len 32768 -serve-slots 8 -serve-prefix-cache=true"
)

// parseFlags returns the flags of a .flags line as name to value.
func parseFlags(t *testing.T, line string) map[string]string {
	t.Helper()
	m := map[string]string{}
	f := strings.Fields(line)
	for i := 0; i < len(f); i++ {
		name, ok := strings.CutPrefix(f[i], "-")
		if !ok {
			t.Fatalf("flags %q: %q is not a flag", line, f[i])
		}
		if k, v, ok := strings.Cut(name, "="); ok {
			m[k] = v
			continue
		}
		if i+1 >= len(f) {
			t.Fatalf("flags %q: %s has no value", line, name)
		}
		m[name] = f[i+1]
		i++
	}
	return m
}

func TestBaselineFlags(t *testing.T) {
	got, err := Baseline().Flags()
	if err != nil {
		t.Fatal(err)
	}
	if g, w := parseFlags(t, got), parseFlags(t, aisBaselineFlags); !maps.Equal(g, w) {
		t.Errorf("Baseline flags %v, want ais baseline %v", g, w)
	}
	s, err := Flatten(BaselineTerm())
	if err != nil {
		t.Fatal(err)
	}
	if s != Baseline() {
		t.Errorf("Flatten(BaselineTerm()) = %s, want baseline", s)
	}
}

// TestGB10Extraction is the GB10 calibration: the extracted strategy for
// Llama-3.2-1B on one GB10 under the llama-serve-gb10 workload. The
// expected result was written before the run: the hand-chosen
// prefix-cache candidate, which differs from the cold baseline in one
// setting, serve.prefix_cache. Everything the search ranks is priced by
// the L4 cost model, so the agreement is [model], not a measurement.
func TestGB10Extraction(t *testing.T) {
	if testing.Short() || raceEnabled {
		t.Skip("prices every legal strategy on the full workload, in one goroutine; run without -short and -race")
	}
	w, err := LongSessionGB10()
	if err != nil {
		t.Fatal(err)
	}
	res, err := Search(BaselineTerm(), Rules(), GB10(), w, Options{Prune: true})
	if err != nil {
		t.Fatal(err)
	}
	if res.Best == nil {
		t.Fatal("no legal priced strategy")
	}
	best := res.Best
	if g, w := parseFlags(t, best.Flags), parseFlags(t, aisPrefixCacheFlags); !maps.Equal(g, w) {
		t.Errorf("extracted %s (flags %v), want the ais prefix-cache candidate %v", best.Strategy, g, w)
	}
	if got := Diff(Baseline(), best.Strategy); len(got) != 1 || got[0].Name != "prefix" {
		t.Errorf("extracted diff from baseline %v, want prefix only", got)
	}
	if best.Tol.String() != BatchVariant.String() {
		t.Errorf("extracted tolerance %s, want batch-variant", best.Tol)
	}
	t.Logf("derivations %d, strategies %d: ranked %d, illegal %d, unpriced %d, over tolerance %d",
		res.Derivations, res.Strategies, len(res.Ranked), len(res.Illegal), len(res.Unpriced), len(res.OverTolerance))
	for i, c := range res.Ranked[:min(6, len(res.Ranked))] {
		hit, _ := c.Cost.Term("prefix_hit")
		t.Logf("%d %s goodput %.0f tok/s %s, ttft p99 %.0f ms, hit %.3f, %d extrapolated steps; gates %v",
			i, c.Strategy, c.Cost.Goodput, c.Cost.GoodputBasis, c.Cost.TTFTP99MS, hit.Value, c.Cost.ExtrapolatedSteps, c.Gates)
	}
	for _, c := range res.Ranked {
		if c.Strategy == Baseline() {
			t.Logf("baseline goodput %.0f tok/s %s, ttft p99 %.0f ms", c.Cost.Goodput, c.Cost.GoodputBasis, c.Cost.TTFTP99MS)
		}
	}
}
