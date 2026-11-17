package advisecheck

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
	"slices"
)

// A Verdict is one top-level finding as an invariance control compares it.
type Verdict struct {
	Rank     int // 1-based among findings with runtime attribution; 0 without
	Rule     string
	Kernel   string
	Severity advise.Severity
}

func (v Verdict) String() string {
	return fmt.Sprintf("%d %s %s %q", v.Rank, v.Rule, v.Severity, v.Kernel)
}

// Verdicts returns r's top-level findings in report order.
func Verdicts(r *advise.Report) []Verdict {
	var vs []Verdict
	rank := 0
	for _, it := range r.Items {
		v := Verdict{Rule: it.Rule, Kernel: it.Location.Kernel, Severity: it.Severity}
		if !it.NoRuntimeAttribution {
			rank++
			v.Rank = rank
		}
		vs = append(vs, v)
	}
	return vs
}

// Agreement compares replicate reports of one build against the first.
// Each count is over Replicates, the reports after the first.
type Agreement struct {
	Replicates int
	Top1       int // same rule ranked first
	Top3       int // same rule ids, in order, ranked 1 to 3
	RuleSet    int // same set of rule ids fired
	Sequence   int // same verdicts, rule, kernel, severity and rank, in order
	// Changes lists, per replicate that differs, its first differing verdict.
	Changes []string
}

// Agree compares reports[1:] with reports[0]. names label the reports in
// Changes.
func Agree(names []string, reports []*advise.Report) Agreement {
	var a Agreement
	if len(reports) == 0 {
		return a
	}
	ref := Verdicts(reports[0])
	for i, r := range reports[1:] {
		a.Replicates++
		vs := Verdicts(r)
		if slices.Equal(ranked(ref, 1), ranked(vs, 1)) {
			a.Top1++
		}
		if slices.Equal(ranked(ref, 3), ranked(vs, 3)) {
			a.Top3++
		}
		if slices.Equal(ruleSet(ref), ruleSet(vs)) {
			a.RuleSet++
		}
		if slices.Equal(ref, vs) {
			a.Sequence++
			continue
		}
		k := 0
		for k < len(ref) && k < len(vs) && ref[k] == vs[k] {
			k++
		}
		var was, now string
		if k < len(ref) {
			was = ref[k].String()
		}
		if k < len(vs) {
			now = vs[k].String()
		}
		a.Changes = append(a.Changes, fmt.Sprintf("%s: finding %d: %s -> %s", names[i+1], k+1, orNone(was), orNone(now)))
	}
	return a
}

func orNone(s string) string {
	if s == "" {
		return "(none)"
	}
	return s
}

// ranked returns the rule ids ranked 1 to n.
func ranked(vs []Verdict, n int) []string {
	var ids []string
	for _, v := range vs {
		if v.Rank > 0 && v.Rank <= n {
			ids = append(ids, v.Rule)
		}
	}
	return ids
}

func ruleSet(vs []Verdict) []string {
	set := make(map[string]bool)
	for _, v := range vs {
		set[v.Rule] = true
	}
	return sortedKeys(set)
}
