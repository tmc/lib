package cudacallgraph

import "sort"

// WorkerCoverage counts observed GPU samples by recorded process. An expected
// worker without samples is included with Observed false.
type WorkerCoverage struct {
	Process           string `json:"process"`
	Observed          bool   `json:"observed"`
	KernelSamples     int    `json:"kernel_samples"`
	AttributedSamples int    `json:"attributed_samples"`
	GraphNodeSamples  int    `json:"graph_node_samples"`
}

// Coverage returns process-level sample counts. A sampled profile may
// aggregate several launches into one sample.
func (g *Graph) Coverage(expected []string) []WorkerCoverage {
	rows := make(map[string]WorkerCoverage)
	for _, p := range expected {
		rows[p] = WorkerCoverage{Process: p}
	}
	for _, l := range g.Launches {
		row := rows[l.Process]
		row.Process = l.Process
		row.Observed = true
		row.KernelSamples++
		if l.Attribution != "" {
			row.AttributedSamples++
		}
		if l.GraphNode != "" && l.GraphNode != "0" {
			row.GraphNodeSamples++
		}
		rows[l.Process] = row
	}
	out := make([]WorkerCoverage, 0, len(rows))
	for _, r := range rows {
		out = append(out, r)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Process < out[j].Process })
	return out
}

// Scope identifies an expected NVTX range on a recorded process.
type Scope struct {
	Process string `json:"process"`
	Range   string `json:"range"`
}

// ScopeCoverage counts kernel samples whose recorded NVTX hierarchy includes
// the scope. A sample may belong to several nested scopes.
type ScopeCoverage struct {
	Scope
	KernelSamples int `json:"kernel_samples"`
}

// CountScopes matches ranges by exact process and name.
func (g *Graph) CountScopes(scopes []Scope) []ScopeCoverage {
	counts := make(map[Scope]int)
	for _, l := range g.Launches {
		seen := make(map[string]bool)
		for _, name := range l.NVTX {
			if l.Process == "" || name == "" || seen[name] {
				continue
			}
			counts[Scope{Process: l.Process, Range: name}]++
			seen[name] = true
		}
	}
	out := make([]ScopeCoverage, 0, len(scopes))
	for _, s := range scopes {
		out = append(out, ScopeCoverage{Scope: s, KernelSamples: counts[s]})
	}
	return out
}
