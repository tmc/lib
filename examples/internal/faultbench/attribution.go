package faultbench

import (
	"bytes"
	"encoding/json"
	"fmt"
	"sort"

	"github.com/tmc/lib/nvidia/x/cudaprof/advise"
)

// An Attribution is what one tool said about one blinded run, reduced to
// its ranked causes. Nothing in it is computed for the tool.
type Attribution struct {
	Tool string `json:"tool"`
	Run  string `json:"run"`
	// Causes are the tool's causes in its own names, most important
	// first. Empty means the tool found no cause.
	Causes []string `json:"causes"`
	// P99Change is the tool's own prediction of the fractional change in
	// ITL p99 the cause makes, or nil when the tool makes none.
	P99Change *float64 `json:"p99_change,omitempty"`
}

// FromAdvise reduces an advise report to its causes: the rules of its
// top-level findings in report order, which is advise's ranking, skipping
// findings at Context severity and findings without runtime attribution.
// A finding that holds patterns, such as kernel-patterns, contributes the
// rules of its patterns in their order. advise predicts no ITL p99 change.
func FromAdvise(run string, r *advise.Report) Attribution {
	a := Attribution{Tool: ToolAdvise, Run: run, Causes: []string{}}
	seen := make(map[string]bool)
	var add func(it advise.Item)
	add = func(it advise.Item) {
		if len(it.Patterns) > 0 {
			for _, p := range it.Patterns {
				add(p)
			}
			return
		}
		if !seen[it.Rule] {
			seen[it.Rule] = true
			a.Causes = append(a.Causes, it.Rule)
		}
	}
	for _, it := range r.Items {
		if it.NoRuntimeAttribution || it.Severity == advise.SeverityContext {
			continue
		}
		add(it)
	}
	return a
}

// ITLTail is the part of a lane 58 attribution of one servebench point
// that names causes: the share of ITL samples above p95 whose primary
// cause is each H1..H6 hypothesis.
type ITLTail struct {
	TailAboveP95 struct {
		Count           int                `json:"count"`
		PrimarySharePct map[string]float64 `json:"primary_share_pct"`
	} `json:"tail_above_p95"`
}

// FromITL reduces a lane 58 point attribution, the JSON object under a
// point's "attribution" key, to its causes ranked by tail share, ties by
// name. Causes with zero share are dropped. The classifier predicts no
// ITL p99 change.
func FromITL(run string, data []byte) (Attribution, error) {
	var t ITLTail
	if err := json.NewDecoder(bytes.NewReader(data)).Decode(&t); err != nil {
		return Attribution{}, fmt.Errorf("decode itl attribution for %s: %w", run, err)
	}
	if t.TailAboveP95.PrimarySharePct == nil {
		return Attribution{}, fmt.Errorf("itl attribution for %s: no tail_above_p95.primary_share_pct", run)
	}
	a := Attribution{Tool: ToolITL, Run: run, Causes: []string{}}
	for c, v := range t.TailAboveP95.PrimarySharePct {
		if v > 0 {
			a.Causes = append(a.Causes, c)
		}
	}
	shares := t.TailAboveP95.PrimarySharePct
	sort.Slice(a.Causes, func(i, j int) bool {
		ci, cj := a.Causes[i], a.Causes[j]
		if shares[ci] != shares[cj] {
			return shares[ci] > shares[cj]
		}
		return ci < cj
	})
	return a, nil
}
