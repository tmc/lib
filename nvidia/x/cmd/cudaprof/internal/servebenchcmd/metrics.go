package servebenchcmd

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"
	"time"
)

// maxPrefixHitRate is the prefix-cache hit rate above which a point is
// invalid unless -allow-prefix-hits is given.
const maxPrefixHitRate = 0.01

// A PrefixCache is the engine's prefix-cache activity during one load
// point, read from its Prometheus /metrics before and after the point.
type PrefixCache struct {
	// Required reports whether the engine is one whose prefix-cache
	// metrics must be present (vLLM or SGLang); RequiredBy says how it
	// was identified.
	Required   bool   `json:"required"`
	RequiredBy string `json:"required_by,omitempty"`
	// Available reports whether the engine exposed a prefix-cache
	// metric. When it is false, Reason says why.
	Available bool   `json:"available"`
	Reason    string `json:"reason,omitempty"`
	// Metric names the metrics HitRate comes from.
	Metric string `json:"metric,omitempty"`
	// Hits and Queries are the counter deltas across the point, in
	// tokens. They are zero for a gauge.
	Hits    float64 `json:"hits"`
	Queries float64 `json:"queries"`
	HitRate float64 `json:"hit_rate"`
	// Approximate reports that HitRate is a gauge sampled after the
	// point, not a delta across it.
	Approximate bool `json:"approximate,omitempty"`
}

// A counterPair is a hit counter and a query counter in the same unit.
// Names are without the _total suffix. If lazyHits is set, the server
// exports the hit counter only once it is nonzero, so its absence counts
// as zero.
type counterPair struct {
	hits, queries string
	lazyHits      bool
}

// cacheCounters are the prefix-cache counters servebench reads, in order
// of preference. vLLM 0.33 counts tokens looked up in the prefix cache and
// tokens found (both zero with prefix caching off). SGLang 0.5.23 counts,
// per finished request, its prompt tokens and the prompt tokens served
// from cache, by cache_source; it has no cached_tokens family until a
// request has hit the cache.
var cacheCounters = []counterPair{
	{hits: "vllm:prefix_cache_hits", queries: "vllm:prefix_cache_queries"},
	{hits: "sglang:cached_tokens", queries: "sglang:prompt_tokens", lazyHits: true},
	{hits: "prefix_cache_hits_tokens", queries: "prefix_cache_total_tokens"},
}

// cacheGauge is SGLang's recent prefix-cache hit rate, read only when no
// counters are exposed.
const cacheGauge = "sglang:cache_hit_rate"

// An exposition is one /metrics scrape. Sample values are summed over
// label sets. Names drop a _total suffix.
type exposition struct {
	family map[string]bool // named by a sample or a # TYPE line
	sum    map[string]float64
	n      map[string]int // samples
}

// scrapeMetrics reads base/metrics.
func scrapeMetrics(client *http.Client, base string) (*exposition, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, "GET", base+"/metrics", nil)
	if err != nil {
		return nil, err
	}
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("GET /metrics: %s", resp.Status)
	}
	return parseExposition(resp.Body)
}

// parseExposition reads Prometheus text exposition format.
func parseExposition(r io.Reader) (*exposition, error) {
	e := &exposition{family: map[string]bool{}, sum: map[string]float64{}, n: map[string]int{}}
	sc := bufio.NewScanner(r)
	sc.Buffer(nil, 1<<20)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		if line[0] == '#' {
			if f := strings.Fields(line); len(f) >= 4 && f[1] == "TYPE" {
				e.family[strings.TrimSuffix(f[2], "_total")] = true
			}
			continue
		}
		name, rest := line, ""
		if i := strings.IndexAny(line, "{ \t"); i >= 0 {
			name, rest = line[:i], line[i:]
		}
		if strings.HasPrefix(rest, "{") {
			j := strings.LastIndexByte(rest, '}')
			if j < 0 {
				return nil, fmt.Errorf("bad metrics line %q", line)
			}
			rest = rest[j+1:]
		}
		f := strings.Fields(rest)
		if len(f) == 0 {
			return nil, fmt.Errorf("bad metrics line %q", line)
		}
		v, err := strconv.ParseFloat(f[0], 64)
		if err != nil {
			return nil, fmt.Errorf("bad metrics line %q", line)
		}
		name = strings.TrimSuffix(name, "_total")
		e.family[name] = true
		e.sum[name] += v
		e.n[name]++
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	return e, nil
}

// hasPrefix reports whether e names a metric family starting with p.
func (e *exposition) hasPrefix(p string) bool {
	for name := range e.family {
		if strings.HasPrefix(name, p) {
			return true
		}
	}
	return false
}

// prefixCache returns the prefix-cache activity between two scrapes.
// Counters are preferred. A gauge is read from the second scrape and
// marked approximate: SGLang's sglang:cache_hit_rate covers recent
// requests, not the point.
func prefixCache(before, after *exposition, errBefore, errAfter error) *PrefixCache {
	switch {
	case errBefore != nil:
		return &PrefixCache{Reason: errBefore.Error()}
	case errAfter != nil:
		return &PrefixCache{Reason: errAfter.Error()}
	}
	for _, c := range cacheCounters {
		if !before.family[c.queries] || !after.family[c.queries] {
			continue
		}
		if !c.lazyHits && (!before.family[c.hits] || !after.family[c.hits]) {
			continue
		}
		pc := &PrefixCache{
			Metric:  c.hits + "/" + c.queries,
			Hits:    after.sum[c.hits] - before.sum[c.hits],
			Queries: after.sum[c.queries] - before.sum[c.queries],
		}
		switch {
		case pc.Hits < 0 || pc.Queries < 0 || pc.Hits > pc.Queries:
			pc.Reason = fmt.Sprintf("counters inconsistent: %g hits of %g queries", pc.Hits, pc.Queries)
		case pc.Queries == 0:
			// No lookups and no hits: the prefix cache is off.
			pc.Available = true
		default:
			pc.Available = true
			pc.HitRate = pc.Hits / pc.Queries
		}
		return pc
	}
	if n := after.n[cacheGauge]; n > 0 {
		return &PrefixCache{
			Available:   true,
			Metric:      cacheGauge + " (gauge after the point)",
			HitRate:     after.sum[cacheGauge] / float64(n),
			Approximate: true,
		}
	}
	return &PrefixCache{Reason: "no prefix cache metric in /metrics"}
}

// cacheEngine reports whether the server is vLLM or SGLang, whose
// prefix-cache metrics are then required, and how that was decided: by
// the -engine name, by owned_by in the /v1/models body, or by a metric
// family in either scrape. It returns "" for any other engine.
func cacheEngine(name string, models json.RawMessage, scrapes ...*exposition) string {
	kinds := []string{"vllm", "sglang"}
	for _, k := range kinds {
		if strings.HasPrefix(strings.ToLower(name), k) {
			return "-engine " + name
		}
	}
	var m struct {
		Data []struct {
			OwnedBy string `json:"owned_by"`
		} `json:"data"`
	}
	if json.Unmarshal(models, &m) == nil {
		for _, d := range m.Data {
			for _, k := range kinds {
				if strings.EqualFold(d.OwnedBy, k) {
					return "/v1/models owned_by " + d.OwnedBy
				}
			}
		}
	}
	for _, e := range scrapes {
		for _, k := range kinds {
			if e != nil && e.hasPrefix(k+":") {
				return "metric family " + k + ":"
			}
		}
	}
	return ""
}

// checkPrefixCache marks p invalid if its prefix-cache hit rate exceeds
// maxPrefixHitRate, unless allowHits, or if the metrics are required and
// unavailable, unless allowMissing.
func (p *Point) checkPrefixCache(allowHits, allowMissing bool) {
	pc := p.PrefixCache
	if !p.Valid || pc == nil {
		return
	}
	var why string
	switch {
	case !pc.Available && pc.Required && !allowMissing:
		why = fmt.Sprintf("prefix cache metrics required (%s) but unavailable: %s", pc.RequiredBy, pc.Reason)
	case pc.Available && pc.HitRate > maxPrefixHitRate && !allowHits:
		why = fmt.Sprintf("prefix cache hit rate %.1f%% above %g%% (%s)", pc.HitRate*100, maxPrefixHitRate*100, pc.Metric)
	default:
		return
	}
	p.Valid = false
	p.Summary = nil
	p.Invalid = why
}
