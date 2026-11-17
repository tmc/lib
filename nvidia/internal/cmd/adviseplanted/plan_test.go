package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise/advisecheck"
)

func TestBuildCorpusPlanBlindAndNonCircular(t *testing.T) {
	plantedDir := filepath.Join("..", "..", "..", "x", "obs", "cudaprof", "advise", "advisecheck", "testdata", "planted")
	cfg, labels, sched := BuildCorpusPlan("/tmp/g2/src", 3, 20261109)
	if want := 183; len(cfg.Specs) != want || len(labels.Cases) != want || len(sched.Order) != want {
		t.Fatalf("plan sizes = (%d, %d, %d), want %d", len(cfg.Specs), len(labels.Cases), len(sched.Order), want)
	}

	// Verify randomized ordering: first 6 cases should not all belong to one cause.
	causes := make(map[string]bool)
	for _, c := range labels.Cases[:6] {
		causes[c.Cause] = true
	}
	if len(causes) < 3 {
		t.Fatalf("first 6 cases cover only %d cause(s); schedule is not randomized", len(causes))
	}

	rules, err := advisecheck.Rules()
	if err != nil {
		t.Fatal(err)
	}
	ruleMap := make(map[string]advisecheck.Rule, len(rules))
	for _, r := range rules {
		ruleMap[r.ID] = r
	}
	for _, l := range labels.Cases {
		for _, id := range l.Expect {
			if _, ok := ruleMap[id]; !ok {
				t.Errorf("case %s expects unknown rule %q", l.Case, id)
			}
		}
		for _, r := range rules {
			if l.Circular(r) {
				t.Errorf("case %s (%s, confirm=%q) is circular for rule %s (inputs=%q)", l.Case, l.Cause, l.Confirm, r.ID, r.Inputs)
			}
		}
	}

	// Verify zero label tokens in cfg.json, controls.json, and all planted .cu sources.
	files := make(map[string][]byte)
	cfgBytes, err := json.Marshal(cfg)
	if err != nil {
		t.Fatal(err)
	}
	files["cfg.json"] = cfgBytes
	ctrlBytes, err := json.Marshal(BuildControlSpecs("/tmp/g2/src"))
	if err != nil {
		t.Fatal(err)
	}
	files["controls.json"] = ctrlBytes

	entries, err := os.ReadDir(plantedDir)
	if err != nil {
		t.Fatal(err)
	}
	cuCount := 0
	for _, e := range entries {
		if filepath.Ext(e.Name()) != ".cu" {
			continue
		}
		b, err := os.ReadFile(filepath.Join(plantedDir, e.Name()))
		if err != nil {
			t.Fatal(err)
		}
		files[e.Name()] = b
		cuCount++
	}
	if cuCount < 14 {
		t.Fatalf("found %d .cu files, want >= 14", cuCount)
	}
	if leaks := advisecheck.CheckBlind(labels, files); len(leaks) != 0 {
		t.Fatalf("label tokens leaked into runtime config or .cu sources: %v", leaks)
	}
}
