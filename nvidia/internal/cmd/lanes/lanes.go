package main

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"slices"
	"strings"
)

// A Graph is the contents of lanes.json.
type Graph struct {
	Lanes []*Lane `json:"lanes"`
}

// A Lane is one lane of the plan.
type Lane struct {
	ID         string   `json:"id"`
	Title      string   `json:"title,omitempty"`
	Tier       string   `json:"tier"`
	Bet        string   `json:"bet,omitempty"`
	Status     string   `json:"status"`
	StatusDate string   `json:"status_date,omitempty"`
	Evidence   []string `json:"evidence,omitempty"`
	Deps       []Dep    `json:"deps,omitempty"`
}

// A Dep is one lane's dependency on another.
type Dep struct {
	Lane string `json:"lane"`
	Kind string `json:"kind"`
	Why  string `json:"why,omitempty"`
}

var (
	tiers    = []string{"supporting", "table-stakes", "validation", "big-bet", "bigger-bet"}
	statuses = []string{"unknown", "not-started", "in-progress", "on-main", "done", "paused", "stopped"}
	kinds    = []string{"needs", "gate", "soft"}
)

func (l *Lane) isBet() bool { return l.Tier == "big-bet" || l.Tier == "bigger-bet" }

func (l *Lane) landed() bool { return l.Status == "on-main" || l.Status == "done" }

func (d Dep) hard() bool { return d.Kind == "needs" || d.Kind == "gate" }

func readGraph(path string) (*Graph, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var g Graph
	dec := json.NewDecoder(strings.NewReader(string(data)))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&g); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return &g, nil
}

func (g *Graph) write(w io.Writer) error {
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	enc.SetEscapeHTML(false)
	return enc.Encode(g)
}

// check returns every problem with g, in a stable order.
func (g *Graph) check() []string {
	var probs []string
	byID := make(map[string]*Lane)
	for _, l := range g.Lanes {
		if byID[l.ID] != nil {
			probs = append(probs, fmt.Sprintf("lane %s: listed twice", l.ID))
		}
		byID[l.ID] = l
		if !slices.Contains(tiers, l.Tier) {
			probs = append(probs, fmt.Sprintf("lane %s: unknown tier %q", l.ID, l.Tier))
		}
		if !slices.Contains(statuses, l.Status) {
			probs = append(probs, fmt.Sprintf("lane %s: unknown status %q", l.ID, l.Status))
		}
	}
	for _, l := range g.Lanes {
		for _, d := range l.Deps {
			dep := byID[d.Lane]
			switch {
			case !slices.Contains(kinds, d.Kind):
				probs = append(probs, fmt.Sprintf("lane %s: dependency on %s has unknown kind %q", l.ID, d.Lane, d.Kind))
			case dep == nil:
				probs = append(probs, fmt.Sprintf("lane %s: depends on unknown lane %s", l.ID, d.Lane))
			case d.Lane == l.ID:
				probs = append(probs, fmt.Sprintf("lane %s: depends on itself", l.ID))
			}
			if dep == nil {
				continue
			}
			if d.hard() && l.landed() && dep.Status == "not-started" {
				probs = append(probs, fmt.Sprintf("lane %s is %s, but lane %s it %s is not started", l.ID, l.Status, dep.ID, verb(d.Kind)))
			}
			if !l.isBet() && l.Tier != "validation" && dep.isBet() {
				probs = append(probs, fmt.Sprintf("lane %s (%s) depends on bet lane %s (%s)", l.ID, l.Tier, dep.ID, dep.Tier))
			}
		}
	}
	for _, c := range g.cycles(byID) {
		probs = append(probs, "cycle of needs and gate dependencies: "+strings.Join(c, " -> "))
	}
	return probs
}

func verb(kind string) string {
	if kind == "gate" {
		return "waits on the gate of"
	}
	return "needs"
}

// cycles returns each cycle of hard dependencies once, starting at its
// first lane in file order.
func (g *Graph) cycles(byID map[string]*Lane) [][]string {
	const (
		unseen = iota
		onPath
		finished
	)
	state := make(map[string]int)
	var path []string
	var found [][]string
	var visit func(l *Lane)
	visit = func(l *Lane) {
		state[l.ID] = onPath
		path = append(path, l.ID)
		for _, d := range l.Deps {
			dep := byID[d.Lane]
			if !d.hard() || dep == nil || dep == l {
				continue
			}
			switch state[dep.ID] {
			case unseen:
				visit(dep)
			case onPath:
				i := slices.Index(path, dep.ID)
				found = append(found, append(slices.Clone(path[i:]), dep.ID))
			}
		}
		path = path[:len(path)-1]
		state[l.ID] = finished
	}
	for _, l := range g.Lanes {
		if state[l.ID] == unseen {
			visit(l)
		}
	}
	return found
}
