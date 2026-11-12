package kernelrank_test

import (
	"encoding/json"
	"math"
	"os"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/egraph/kernelrank"
)

// TestCachePolicy checks that two kernels whose loads treat the caches
// differently are not called the same. With no place to record a policy
// they were identical, which is a call that nothing separates them.
func TestCachePolicy(t *testing.T) {
	dev := gb10Device(t)
	zero := 0
	no, yes := false, true
	cand := func(name, kernel string, ns int64, ps ...kernelrank.CachePolicy) kernelrank.Candidate {
		return kernelrank.Candidate{
			Name: name, Split: kernelrank.Fit,
			Launches: []kernelrank.Launch{{Kernel: kernel, Count: 1, Grid: [3]uint32{48, 1, 1}, Block: [3]uint32{128, 1, 1},
				Registers: &zero, StaticShared: &zero, FrameBytes: &zero, CachePolicy: ps}},
			Work:    kernelrank.Work{ScalarFLOPs: 1 << 20, Derivation: "test"},
			Samples: []kernelrank.Sample{{Ns: ns}, {Ns: ns}, {Ns: ns}},
		}
	}
	weights := func(l2 string) kernelrank.CachePolicy { return kernelrank.CachePolicy{Load: "weights", L2: l2} }
	silent := cand("silent", "k", 1000)
	normal := cand("normal", "k", 1000, weights(kernelrank.L2Normal))
	last := cand("last", "k", 1100, weights(kernelrank.L2EvictLast))
	first := cand("first", "k", 1000, weights(kernelrank.L2EvictFirst))
	bypass := cand("bypass", "k", 1000, kernelrank.CachePolicy{Load: "weights", L1: kernelrank.L1Bypass, L2: kernelrank.L2Normal})
	allocate := cand("allocate", "k", 1000, kernelrank.CachePolicy{Load: "weights", L1: kernelrank.L1Allocate, L2: kernelrank.L2Normal})
	state := cand("state", "k", 1000, kernelrank.CachePolicy{Load: "state", L2: kernelrank.L2Normal})
	stale := cand("stale", "k", 1000, kernelrank.CachePolicy{Load: "weights", L2: kernelrank.L2Normal, Coherent: &no})
	fresh := cand("fresh", "k", 1000, kernelrank.CachePolicy{Load: "weights", L2: kernelrank.L2Normal, Coherent: &yes})
	renamed := cand("another kernel", "k2", 1000, weights(kernelrank.L2Normal))
	another := cand("another load", "k", 1000, weights(kernelrank.L2Normal), kernelrank.CachePolicy{Load: "state", L2: kernelrank.L2EvictFirst})

	d := kernelrank.Decision{ID: "d", Experiment: "d", Device: dev, Boundary: kernelrank.Boundary{Kind: kernelrank.KernelSum}}
	rate := kernelrank.Rate{NsPerUnit: 1, Basis: kernelrank.CorpusFit, Note: "test"}
	m := &kernelrank.Model{Product: dev.Product, AllowUnverified: true, Scalar: rate, LaunchFloor: rate}

	for _, same := range [][2]kernelrank.Candidate{{silent, silent}, {normal, normal}, {last, cand("last again", "k", 1, weights(kernelrank.L2EvictLast))}} {
		if v := m.Rank(d, same[0], same[1]); v.Class != "identical" || v.Call != kernelrank.Benchmark {
			t.Errorf("%s against %s: %v class %q, want benchmark and identical", same[0].Name, same[1].Name, v.Call, v.Class)
		}
	}
	// Every way two policies can differ, and a record that states one
	// against a record that states none. With no fit pair of the class
	// the model does not call the pair at all.
	for _, other := range []kernelrank.Candidate{silent, last, first, bypass, stale, fresh, renamed, another, state} {
		for _, pair := range [][2]kernelrank.Candidate{{normal, other}, {other, normal}} {
			v := m.Rank(d, pair[0], pair[1])
			if v.Call != kernelrank.Unknown || v.Class != "scalar|scalar|policy" || v.Ratio != 1 {
				t.Errorf("%s against %s: %v ratio %g class %q (%s); want unknown, 1 and scalar|scalar|policy", pair[0].Name, pair[1].Name, v.Call, v.Ratio, v.Class, v.Reason)
			}
		}
	}
	for _, pair := range [][2]kernelrank.Candidate{{allocate, bypass}, {stale, fresh}, {first, last}} {
		if v := m.Rank(d, pair[0], pair[1]); v.Class != "scalar|scalar|policy" {
			t.Errorf("%s against %s: class %q, want scalar|scalar|policy", pair[0].Name, pair[1].Name, v.Class)
		}
	}
	// The policy has no rate, so the time predicted for a candidate
	// does not move with it.
	want, err := m.Predict(d, silent)
	if err != nil {
		t.Fatal(err)
	}
	if got, err := m.Predict(d, last); err != nil || got != want {
		t.Errorf("predicted time with a policy: %g, %v; want %g", got, err, want)
	}

	// Fit pairs that differ in policy give the class its own band, and
	// stay out of what the model learns about pairs it calls identical.
	fit := func(id string, slow int64) kernelrank.Decision {
		return kernelrank.Decision{ID: id, Experiment: id, Device: dev, Boundary: d.Boundary,
			Candidates: []kernelrank.Candidate{cand("normal", "k", 1000, weights(kernelrank.L2Normal)), cand("last", "k", slow, weights(kernelrank.L2EvictLast))}}
	}
	c := kernelrank.Calibrate(dev.Product, []kernelrank.Decision{fit("one", 1100), fit("two", 1250)}, true)
	band := c.Bands["scalar|scalar|policy"]
	if band.Pairs != 2 || math.Abs(band.Log-math.Log(1.25)) > 1e-12 || c.Blind != 0 {
		t.Errorf("bands %+v, blind %g; want 2 pairs to 1.25 in scalar|scalar|policy and no identical pair", c.Bands, c.Blind)
	}
	if v := c.Rank(d, normal, last); v.Call != kernelrank.Benchmark || v.Class != "scalar|scalar|policy" || math.Abs(v.Band-1.25) > 1e-12 {
		t.Errorf("normal against last after two fit pairs: %v class %q band %g; want benchmark within 1.25", v.Call, v.Class, v.Band)
	}

	for _, tt := range []struct {
		a, b kernelrank.Candidate
		want string
	}{
		{normal, normal, ""},
		{normal, last, "cache_policy"},
		{normal, bypass, "cache_policy"},
		{stale, fresh, "cache_policy"},
		{allocate, bypass, "cache_policy"},
		{normal, state, "cache_policy"},
		{normal, another, "cache_policy"},
		// A policy only one record states is not a known difference.
		{normal, silent, ""},
		{silent, last, ""},
	} {
		if got := strings.Join(kernelrank.Differences(kernelrank.DeviceFacts{}, tt.a, tt.b), " "); got != tt.want {
			t.Errorf("differences of %s and %s: %q, want %q", tt.a.Name, tt.b.Name, got, tt.want)
		}
	}
}

// TestCachePolicyRecord checks what a cache policy must state.
func TestCachePolicyRecord(t *testing.T) {
	b, err := os.ReadFile("testdata/synthetic.jsonl")
	if err != nil {
		t.Fatal(err)
	}
	line, _, _ := strings.Cut(string(b), "\n")
	p := func(kv ...any) map[string]any {
		m := map[string]any{}
		for i := 0; i < len(kv); i += 2 {
			m[kv[i].(string)] = kv[i+1]
		}
		return m
	}
	for _, tt := range []struct {
		name   string
		policy []any
		want   string // empty: accepted
	}{
		{"all three", []any{p("load", "weights", "l1", "bypass", "l2", "evict_last", "coherent", false)}, ""},
		{"one field", []any{p("load", "weights", "coherent", true)}, ""},
		{"two loads", []any{p("load", "weights", "l2", "normal"), p("load", "state", "l2", "evict_first")}, ""},
		{"no load", []any{p("l2", "normal")}, "names no load"},
		{"same load twice", []any{p("load", "weights", "l2", "normal"), p("load", "weights", "l2", "evict_first")}, "two cache policies"},
		{"nothing stated", []any{p("load", "weights")}, "states nothing"},
		{"bad l1", []any{p("load", "weights", "l1", "normal")}, "unknown L1 policy"},
		{"bad l2", []any{p("load", "weights", "l2", "allocate")}, "unknown L2 policy"},
	} {
		var d map[string]any
		if err := json.Unmarshal([]byte(line), &d); err != nil {
			t.Fatal(err)
		}
		d["candidates"].([]any)[0].(map[string]any)["launches"].([]any)[0].(map[string]any)["cache_policy"] = tt.policy
		out, err := json.Marshal(d)
		if err != nil {
			t.Fatal(err)
		}
		ds, err := kernelrank.Read(strings.NewReader(string(out)))
		switch {
		case tt.want == "" && err != nil:
			t.Errorf("%s: %v", tt.name, err)
		case tt.want == "" && len(ds[0].Candidates[0].Launches[0].CachePolicy) != len(tt.policy):
			t.Errorf("%s: read %d policies, want %d", tt.name, len(ds[0].Candidates[0].Launches[0].CachePolicy), len(tt.policy))
		case tt.want != "" && (err == nil || !strings.Contains(err.Error(), tt.want)):
			t.Errorf("%s: %v; want an error containing %q", tt.name, err, tt.want)
		}
	}
}
