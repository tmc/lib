package kernelrank_test

import (
	"fmt"
	"os"
	"sort"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/egraph/kernelrank"
)

// stockRankers are the rankers every corpus is scored with. The structural
// model is calibrated per device and declines a device the tree has no
// record of; that refusal is a result and is tallied as unknown.
func stockRankers(ds []kernelrank.Decision) []struct {
	name string
	rank kernelrank.Ranker
} {
	product := ""
	if len(ds) > 0 {
		product = ds[0].Device.Product
	}
	return []struct {
		name string
		rank kernelrank.Ranker
	}{
		{"stepplan form", stockStepplanMargin(tieMargin)},
		{"cudalower form", stockCudalower()},
		{"fewer launches", fewerLaunches()},
		{"fewer bytes", fewerBytes()},
		{"structural model", kernelrank.Calibrate(product, ds, true).Rank},
	}
}

// scoreAll tallies every stock ranker on all pairs of ds and, for each,
// logs which recorded differences separate the ordered pairs it did not
// call.
func scoreAll(t *testing.T, ds []kernelrank.Decision) (map[string]kernelrank.Tally, map[string]string) {
	t.Helper()
	tallies, seps := make(map[string]kernelrank.Tally), make(map[string]string)
	for _, r := range stockRankers(ds) {
		tally, rs := kernelrank.Score(ds, r.rank, nil)
		logResults(t, r.name, tally, rs)
		counts, pairs, none := kernelrank.Separators(ds, rs)
		var names []string
		for name := range counts {
			names = append(names, name)
		}
		sort.Slice(names, func(i, j int) bool {
			if counts[names[i]] != counts[names[j]] {
				return counts[names[i]] > counts[names[j]]
			}
			return names[i] < names[j]
		})
		var b strings.Builder
		fmt.Fprintf(&b, "%d ordered pairs not called;", pairs)
		for _, name := range names {
			fmt.Fprintf(&b, " %s %d,", name, counts[name])
		}
		fmt.Fprintf(&b, " nothing recorded %d", none)
		t.Logf("%s: %s", r.name, b.String())
		tallies[r.name], seps[r.name] = tally, b.String()
	}
	return tallies, seps
}

// TestSyntheticStandIn scores the stock rankers on invented decisions. It
// checks the accounting and nothing else: the numbers in the file are made
// up, so no tally here says anything about a model or a device.
func TestSyntheticStandIn(t *testing.T) {
	ds := readFile(t, "testdata/synthetic.jsonl")
	for _, d := range ds {
		if d.Provenance.Custody != kernelrank.SyntheticStand {
			t.Fatalf("%s: custody %q in the synthetic file", d.ID, d.Provenance.Custody)
		}
	}
	tallies, seps := scoreAll(t, ds)
	for name, want := range map[string]kernelrank.Tally{
		// More launches is priced slower: wrong where the extra launch
		// won, an overclaim where folding it back changed nothing.
		"stepplan form":  {Pairs: 10, Backwards: 1, Tied: 6, TieAgreed: 1, Overclaim: 1, Unresolved: 1},
		"fewer launches": {Pairs: 10, Backwards: 1, Tied: 6, TieAgreed: 1, Overclaim: 1, Unresolved: 1},
		"fewer bytes":    {Pairs: 10, Tied: 7, TieAgreed: 2, Unresolved: 1},
		// No ceiling and no device record for an invented device.
		"cudalower form":   {Pairs: 10, Unknown: 9, Unresolved: 1},
		"structural model": {Pairs: 10, Unknown: 9, Unresolved: 1},
	} {
		if got := tallies[name]; got != want {
			t.Errorf("%s:\n got %v\nwant %v", name, got, want)
		}
	}
	if got, want := seps["stepplan form"], "6 ordered pairs not called; staging_copy 2, barrier_rounds 1, preload 1, prologue_site 1, runtime_division 1, nothing recorded 0"; got != want {
		t.Errorf("separators:\n got %s\nwant %s", got, want)
	}
}

// Environment variables naming a corpus held outside the repository.
const (
	externalEnv = "KERNELRANK_EXTERNAL_CORPUS"  // path of a corpus file in this package's format
	requireEnv  = "KERNELRANK_REQUIRE_EXTERNAL" // non-empty: a missing corpus is a failure, not a skip
)

// TestExternalCorpus scores the stock rankers on a corpus that is not in
// the repository. Without one it does not pass: it skips, and says that
// no score on real decisions was computed.
func TestExternalCorpus(t *testing.T) {
	path := os.Getenv(externalEnv)
	if path == "" {
		msg := "NOT COMPUTED: no external corpus; the only decisions scored here are planted kernels and a synthetic stand-in. Set " + externalEnv + " to score real ones."
		if os.Getenv(requireEnv) != "" {
			t.Fatal(msg)
		}
		t.Skip(msg)
	}
	ds := readFile(t, path)
	custody := make(map[string]int)
	markings := make(map[kernelrank.Marking]int)
	var missing = make(map[string]int)
	for _, d := range ds {
		custody[d.Provenance.Custody]++
		for _, m := range d.Missing() {
			missing[m]++
		}
		for _, c := range d.Candidates {
			for _, s := range c.Samples {
				markings[s.Marking]++
			}
		}
	}
	if custody[kernelrank.SyntheticStand] > 0 {
		t.Fatalf("%s holds synthetic decisions: not an external corpus", path)
	}
	t.Logf("%d decisions; custody %v; sample markings %v; decisions short of a complete record, by requirement: %v", len(ds), custody, markings, missing)
	t.Logf("time estimates within %.1f%% of each other are called equal", 100*tieMargin)
	tallies, _ := scoreAll(t, ds)
	for name, tally := range tallies {
		if tally.Pairs == 0 {
			t.Errorf("%s scored no pair", name)
		}
	}
}
