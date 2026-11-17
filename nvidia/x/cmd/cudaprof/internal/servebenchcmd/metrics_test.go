package servebenchcmd

import (
	"encoding/json"
	"errors"
	"os"
	"strings"
	"testing"
)

// The expositions in testdata/metrics are real /metrics bodies, trimmed
// to a few families with the kept lines verbatim, from the L4 bench VM
// on 2026-11-07:
//
//	vllm-0.33.0-prefix-on.txt   vLLM 0.33.0 after a chat run (prefix caching on)
//	vllm-0.33.0-prefix-off.txt  vLLM 0.33.0 after a run with --no-enable-prefix-caching
//	sglang-0.5.23-before.txt    SGLang 0.5.23 (--enable-metrics) just after startup
//	sglang-0.5.23-after.txt     the same server after 3 completions, one prompt sent twice
//	sglang-0.5.23-models.json   its GET /v1/models
func readExposition(t *testing.T, name string) *exposition {
	t.Helper()
	f, err := os.Open("testdata/metrics/" + name)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	e, err := parseExposition(f)
	if err != nil {
		t.Fatalf("%s: %v", name, err)
	}
	return e
}

func TestParseExposition(t *testing.T) {
	tests := []struct {
		name   string
		in     string
		sum    map[string]float64
		family []string // families present beyond those in sum
		absent []string
		err    bool
	}{
		{
			name: "labels-summed-total-dropped",
			in: `# TYPE vllm:prefix_cache_hits_total counter
vllm:prefix_cache_hits_total{engine="0",model_name="m"} 120.0
vllm:prefix_cache_hits_total{engine="1",model_name="m"} 30
vllm:prefix_cache_hits_created{engine="0",model_name="m"} 1.7e+09
`,
			sum: map[string]float64{"vllm:prefix_cache_hits": 150, "vllm:prefix_cache_hits_created": 1.7e9},
		},
		{
			name: "no-labels-timestamp",
			in:   "vllm:prefix_cache_queries 50 1700000000000\n",
			sum:  map[string]float64{"vllm:prefix_cache_queries": 50},
		},
		{
			name: "label-value-with-brace-and-space",
			in:   `sglang:prompt_tokens_total{model_name="a {b} c"} 7` + "\n",
			sum:  map[string]float64{"sglang:prompt_tokens": 7},
		},
		{
			name:   "type-line-without-samples",
			in:     "# HELP sglang:cached_tokens_total Number of cached prompt tokens.\n# TYPE sglang:cached_tokens_total counter\n",
			family: []string{"sglang:cached_tokens"},
		},
		{
			name:   "help-line-is-not-a-family",
			in:     "# HELP sglang:cached_tokens_total x\n",
			absent: []string{"sglang:cached_tokens"},
		},
		{name: "bad-value", in: "vllm:prefix_cache_hits_total x\n", err: true},
		{name: "unclosed-labels", in: "vllm:prefix_cache_hits_total{a=\"b\" 1\n", err: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			e, err := parseExposition(strings.NewReader(tt.in))
			if tt.err {
				if err == nil {
					t.Fatalf("parseExposition succeeded, want error")
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			for name, want := range tt.sum {
				if e.sum[name] != want || !e.family[name] {
					t.Errorf("%s = %g (family %v), want %g", name, e.sum[name], e.family[name], want)
				}
			}
			for _, name := range tt.family {
				if !e.family[name] {
					t.Errorf("family %s missing", name)
				}
			}
			for _, name := range tt.absent {
				if e.family[name] {
					t.Errorf("family %s present", name)
				}
			}
		})
	}
}

// TestRealExpositions checks the counter names against real expositions.
func TestRealExpositions(t *testing.T) {
	tests := []struct {
		before, after string
		want          PrefixCache
	}{
		{
			// A fresh vLLM server (both counters 0.0), then one with hits.
			"vllm-0.33.0-prefix-off.txt", "vllm-0.33.0-prefix-on.txt",
			PrefixCache{Available: true, Metric: "vllm:prefix_cache_hits/vllm:prefix_cache_queries",
				Hits: 31616, Queries: 47676, HitRate: 31616.0 / 47676},
		},
		{
			// Prefix caching off: no queries, no hits.
			"vllm-0.33.0-prefix-off.txt", "vllm-0.33.0-prefix-off.txt",
			PrefixCache{Available: true, Metric: "vllm:prefix_cache_hits/vllm:prefix_cache_queries"},
		},
		{
			// sglang:cached_tokens_total is absent before the first hit.
			"sglang-0.5.23-before.txt", "sglang-0.5.23-after.txt",
			PrefixCache{Available: true, Metric: "sglang:cached_tokens/sglang:prompt_tokens",
				Hits: 91, Queries: 358, HitRate: 91.0 / 358},
		},
	}
	for _, tt := range tests {
		t.Run(tt.before+"→"+tt.after, func(t *testing.T) {
			pc := prefixCache(readExposition(t, tt.before), readExposition(t, tt.after), nil, nil)
			if *pc != tt.want {
				t.Fatalf("prefixCache = %+v, want %+v", *pc, tt.want)
			}
		})
	}
	sg := readExposition(t, "sglang-0.5.23-before.txt")
	if sg.family["sglang:cached_tokens"] {
		t.Errorf("sglang-0.5.23-before.txt has sglang:cached_tokens; the lazyHits case is untested")
	}
}

func TestPrefixCache(t *testing.T) {
	expo := func(s string) *exposition {
		e, err := parseExposition(strings.NewReader(s))
		if err != nil {
			t.Fatal(err)
		}
		return e
	}
	vllm := func(h, q string) *exposition {
		return expo("vllm:prefix_cache_hits_total " + h + "\nvllm:prefix_cache_queries_total " + q + "\n")
	}
	llama := func(h, q, r string) *exposition {
		return expo("# TYPE prefix_cache_hits_tokens counter\nprefix_cache_hits_tokens " + h + "\n# TYPE prefix_cache_total_tokens counter\nprefix_cache_total_tokens " + q + "\n# TYPE prefix_cache_hit_rate gauge\nprefix_cache_hit_rate " + r + "\n")
	}
	const vm = "vllm:prefix_cache_hits/vllm:prefix_cache_queries"
	const lm = "prefix_cache_hits_tokens/prefix_cache_total_tokens"
	tests := []struct {
		name          string
		before, after *exposition
		errBefore     error
		want          PrefixCache
	}{
		{"no-hits", vllm("10", "100"), vllm("10", "1100"), nil,
			PrefixCache{Available: true, Metric: vm, Queries: 1000}},
		{"hits", vllm("100", "1000"), vllm("690", "2000"), nil,
			PrefixCache{Available: true, Metric: vm, Hits: 590, Queries: 1000, HitRate: 0.59}},
		{"llama-prefix-cache-hits", llama("0", "160", "0"), llama("128", "320", "0.4"), nil,
			PrefixCache{Available: true, Metric: lm, Hits: 128, Queries: 160, HitRate: 0.8}},
		{"llama-prefix-cache-off", llama("0", "0", "0"), llama("0", "320", "0"), nil,
			PrefixCache{Available: true, Metric: lm, Hits: 0, Queries: 320, HitRate: 0}},
		{"vllm-hits-missing", expo("vllm:prefix_cache_queries_total 1\n"), expo("vllm:prefix_cache_queries_total 9\n"), nil,
			PrefixCache{Reason: "no prefix cache metric in /metrics"}},
		{"counter-reset", vllm("50", "500"), vllm("0", "10"), nil,
			PrefixCache{Metric: vm, Hits: -50, Queries: -490, Reason: "counters inconsistent: -50 hits of -490 queries"}},
		{"gauge-fallback", expo("sglang:cache_hit_rate 0.9\n"), expo("sglang:cache_hit_rate{tp_rank=\"0\"} 0.25\nsglang:cache_hit_rate{tp_rank=\"1\"} 0.75\n"), nil,
			PrefixCache{Available: true, Metric: "sglang:cache_hit_rate (gauge after the point)", HitRate: 0.5, Approximate: true}},
		{"absent", expo("go_goroutines 12\n"), expo("go_goroutines 12\n"), nil, PrefixCache{Reason: "no prefix cache metric in /metrics"}},
		{"scrape-failed", nil, vllm("1", "1"), errors.New("GET /metrics: 404 Not Found"), PrefixCache{Reason: "GET /metrics: 404 Not Found"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if pc := prefixCache(tt.before, tt.after, tt.errBefore, nil); *pc != tt.want {
				t.Fatalf("prefixCache = %+v, want %+v", *pc, tt.want)
			}
		})
	}
}

func TestCacheEngine(t *testing.T) {
	sgModels, err := os.ReadFile("testdata/metrics/sglang-0.5.23-models.json")
	if err != nil {
		t.Fatal(err)
	}
	vllmModels := json.RawMessage(`{"object":"list","data":[{"id":"m","object":"model","owned_by":"vllm"}]}`)
	sg := readExposition(t, "sglang-0.5.23-before.txt")
	other := &exposition{family: map[string]bool{"python_info": true}}
	tests := []struct {
		name   string
		engine string
		models json.RawMessage
		scrape *exposition
		want   string
	}{
		{"engine-vllm", "vllm", nil, nil, "-engine vllm"},
		{"engine-vllm-variant", "vllm-spec-ngram", nil, nil, "-engine vllm-spec-ngram"},
		{"engine-sglang", "SGLang", nil, nil, "-engine SGLang"},
		{"owned-by-vllm", "x", vllmModels, nil, "/v1/models owned_by vllm"},
		{"owned-by-sglang-real", "x", sgModels, nil, "/v1/models owned_by sglang"},
		{"metric-family", "x", nil, sg, "metric family sglang:"},
		{"ours", "llama-infer", json.RawMessage(`{"data":[{"owned_by":"llama-infer"}]}`), other, ""},
		{"nothing", "llama-infer", nil, nil, ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := cacheEngine(tt.engine, tt.models, tt.scrape); got != tt.want {
				t.Fatalf("cacheEngine = %q, want %q", got, tt.want)
			}
		})
	}
}

func TestCheckPrefixCache(t *testing.T) {
	tests := []struct {
		name                    string
		pc                      PrefixCache
		allowHits, allowMissing bool
		invalid                 string // "" if the point stays valid
	}{
		{"one-percent", PrefixCache{Available: true, HitRate: 0.01}, false, false, ""},
		{"hits", PrefixCache{Available: true, HitRate: 0.59, Metric: "m"}, false, false, "prefix cache hit rate 59.0% above 1% (m)"},
		{"hits-allowed", PrefixCache{Available: true, HitRate: 0.59}, true, false, ""},
		{"required-missing", PrefixCache{Required: true, RequiredBy: "-engine vllm", Reason: "r"}, false, false,
			"prefix cache metrics required (-engine vllm) but unavailable: r"},
		{"required-missing-allowed", PrefixCache{Required: true, RequiredBy: "-engine vllm", Reason: "r"}, false, true, ""},
		{"missing-not-required", PrefixCache{Reason: "r"}, false, false, ""},
		{"allow-hits-does-not-allow-missing", PrefixCache{Required: true, RequiredBy: "e", Reason: "r"}, true, false,
			"prefix cache metrics required (e) but unavailable: r"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			pc := tt.pc
			p := &Point{Valid: true, Summary: &Summary{}, PrefixCache: &pc}
			p.checkPrefixCache(tt.allowHits, tt.allowMissing)
			if p.Invalid != tt.invalid || p.Valid != (tt.invalid == "") || (p.Summary == nil) == p.Valid {
				t.Fatalf("valid=%v summary=%v invalid=%q, want invalid %q", p.Valid, p.Summary != nil, p.Invalid, tt.invalid)
			}
		})
	}
}
