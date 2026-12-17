package main

import (
	"cmp"
	"fmt"
	"path/filepath"
)

type summaryHistoryInput struct {
	Label    string `json:"label"`
	Commit   string `json:"commit,omitempty"`
	Manifest string `json:"manifest"`
}

type summaryCheckpoint struct {
	Label    string                  `json:"label"`
	Commit   string                  `json:"commit,omitempty"`
	Current  bool                    `json:"current,omitempty"`
	Sections []summaryHistorySection `json:"sections"`
	Unknowns []string                `json:"unknowns,omitempty"`
}

type summaryHistorySection struct {
	Name        string   `json:"name"`
	TargetMS    float64  `json:"target_ms"`
	BaseMS      float64  `json:"base_ms"`
	DeltaMS     float64  `json:"delta_ms"`
	StepDeltaMS *float64 `json:"step_delta_ms,omitempty"`
}

// history compares successive target times. An explicit list uses each
// manifest's last two columns. Otherwise the final column is the common
// base and the preceding columns are the successive targets.
func (r *summaryReader) history(dir string, inputs []summaryHistoryInput, current *summaryReport) error {
	seen := map[string]bool{current.Target(): true}
	for _, in := range inputs {
		if !validSummaryName(in.Label) || seen[in.Label] || in.Manifest == "" {
			return fmt.Errorf("invalid or duplicate history entry %q", in.Label)
		}
		seen[in.Label] = true
		path := in.Manifest
		if !filepath.IsAbs(path) {
			path = filepath.Join(dir, path)
		}
		earlier, err := r.read(path)
		if err != nil {
			return fmt.Errorf("history %q: %w", in.Label, err)
		}
		if in.Commit != "" && earlier.Commit != "" && in.Commit != earlier.Commit {
			return fmt.Errorf("history %q: commit %q disagrees with manifest commit %q", in.Label, in.Commit, earlier.Commit)
		}
		h := summaryCheckpoint{Label: in.Label, Commit: cmp.Or(earlier.Commit, in.Commit), Unknowns: earlier.Unknowns}
		sections := make(map[string]*summaryTable)
		for i := range earlier.Tables {
			t := &earlier.Tables[i]
			sections[t.Name] = t
		}
		for _, t := range current.Tables {
			prev := sections[t.Name]
			if prev == nil || len(sections) != len(current.Tables) {
				return fmt.Errorf("history %q: sections differ from the current manifest", in.Label)
			}
			h.add(prev, len(earlier.Columns)-2)
		}
		current.History = append(current.History, h)
	}
	target := len(current.Columns) - 2
	for i, name := range current.Columns[:target+1] {
		if len(inputs) > 0 && i != target {
			continue
		}
		h := summaryCheckpoint{Label: name, Current: i == target}
		if h.Current {
			h.Commit = current.Commit
		}
		for j := range current.Tables {
			h.add(&current.Tables[j], i)
		}
		current.History = append(current.History, h)
	}
	for i := 1; i < len(current.History); i++ {
		prev := current.History[i-1]
		for j := range current.History[i].Sections {
			next := &current.History[i].Sections[j]
			delta := next.TargetMS - prev.Sections[j].TargetMS
			next.StepDeltaMS = &delta
		}
	}
	return nil
}

func (h *summaryCheckpoint) add(t *summaryTable, target int) {
	ms := t.TotalKernelMS
	base := ms[len(ms)-1]
	h.Sections = append(h.Sections, summaryHistorySection{
		Name: t.Name, TargetMS: ms[target], BaseMS: base, DeltaMS: ms[target] - base,
	})
}
